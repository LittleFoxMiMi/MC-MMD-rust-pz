//! Clean-room VRChat `.unitypackage` loader.
//!
//! Streams `.unitypackage` (`.tar.gz`) archives directly in Rust without
//! unpacking unused source assets (e.g. `.psd`), resolves Unity `.fbx.meta`
//! (`humanDescription`, `externalObjects`, `fileIdsGeneration` 1 & 2),
//! `PrefabInstance` / nested Prefab Variant / unpacked Prefab overrides
//! (`m_IsActive`, `m_Materials`, `m_BlendShapeWeights`), `lilToon` / `Poiyomi` /
//! `MToon` / `UTS` / `Standard` materials (including `_AlphaMask` PNG
//! compositing), and `VRCAvatarDescriptor` (visemes, blink, eyes, view pos),
//! then delegates single-pass geometry loading to `fbx_loader`.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::hash::{Hash, Hasher};
use std::io::{self, BufReader, Read};
use std::path::{Path, PathBuf};

use flate2::read::GzDecoder;
use glam::{Mat4, Quat, Vec3};
use image::GenericImageView;
use serde_json::json;

use super::fbx_loader::{
    build_model_from_prefab_scene, extract_prop_fbx_meshes, extract_prop_fbx_scene,
    load_fbx_with_resolver, ExternalMaterial, ExtraBoneInput, ExtraMeshInput, FbxLoadOptions,
    FbxNodeSummary, FbxSceneSummary, PrefabNodeInput, VrcAvatarHints,
};
use super::modular_avatar::{
    analyze_modular_avatar, compute_bone_proxy_world_mat, expand_nested_prefabs,
    normalize_ma_bone_name, precollect_ma_asset_guids, strip_merge_armature_affixes,
    unity_human_body_bone_name, ModularAvatarPlan,
};
use super::runtime::MmdModel;
use super::toon_material::ToonMaterialParams;
use super::unity_ids::{hierarchy_file_id, named_asset_file_id};
use super::unity_mesh::parse_unity_yaml_mesh_file;
use super::unity_yaml::{parse_unity_documents, parse_yaml_single, UnityDocument, UnityRef, YamlValue};
use super::vrc_avatar_extras::{
    build_vrc_physics_and_constraints, build_vrc_physics_and_constraints_with_ext,
    find_vrc_descriptor_menu_and_params, parse_vrc_menu_plan, serialize_vrc_menu_json,
    ParsedVrcMenuPlan,
};
use crate::{MmdError, Result};

const MAX_TEXT_ASSET_BYTES: u64 = 32 * 1024 * 1024;
const MAX_VARIANT_DEPTH: usize = 8;

#[derive(Clone, Debug, PartialEq, Eq)]
enum PrefabMeshTarget {
    Fbx(String),
    UnityYamlMesh(Vec<String>),
    BinaryUnityMesh(String),
}

/// Public summary of a candidate avatar prefab inside a `.unitypackage`.
#[derive(Clone, Debug)]
pub struct UnityPackagePrefabInfo {
    pub guid: String,
    pub path: String,
    pub name: String,
    pub fbx_guid: String,
    pub fbx_path: String,
    pub has_vrc_descriptor: bool,
    pub shader_hint: String,
    pub score: i32,
    mesh_target: PrefabMeshTarget,
}

#[derive(Default)]
struct PackageIndex {
    guid_to_path: HashMap<String, String>,
    guid_to_meta: HashMap<String, String>,
    guid_to_text: HashMap<String, String>,
    guid_asset_size: HashMap<String, u64>,
    /// Unity YAML `!u!43 Mesh` `.asset` GUIDs (extracted on demand rather than buffered in RAM)
    yaml_mesh_guids: HashSet<String>,
    /// Binary-serialized `.asset` GUIDs (Force Binary)
    binary_asset_guids: HashSet<String>,
}

/// List candidate avatar prefabs inside a `.unitypackage` (ordered best-first).
pub fn list_unitypackage_prefabs<P: AsRef<Path>>(path: P) -> Result<Vec<UnityPackagePrefabInfo>> {
    let index = scan_package_index(path.as_ref())?;
    Ok(discover_candidate_prefabs(&index))
}

/// Serialize candidate avatar prefabs in a `.unitypackage` as JSON for Java/UI.
pub fn list_unitypackage_prefabs_json<P: AsRef<Path>>(path: P) -> Result<String> {
    let prefabs = list_unitypackage_prefabs(path)?;
    let items: Vec<serde_json::Value> = prefabs
        .iter()
        .map(|p| {
            json!({
                "guid": p.guid,
                "path": p.path,
                "name": p.name,
                "fbxPath": p.fbx_path,
                "hasVrcDescriptor": p.has_vrc_descriptor,
                "shaderHint": p.shader_hint,
                "score": p.score,
            })
        })
        .collect();
    Ok(json!({ "version": 1, "prefabs": items }).to_string())
}

/// Load a VRChat avatar from a `.unitypackage`.
///
/// If `prefab_selector` is `Some(s)` and non-empty, selects the matching prefab
/// by exact asset path, suffix, or filename (case-insensitive); otherwise picks
/// the highest-ranked avatar prefab automatically (preferring `VRCAvatarDescriptor`
/// + `lilToon` over Quest/Mobile/outfit variants).
pub fn load_unitypackage<P: AsRef<Path>>(
    path: P,
    prefab_selector: Option<&str>,
) -> Result<MmdModel> {
    use super::load_progress;
    let pkg_path = path.as_ref();
    load_progress::report(10, load_progress::STAGE_SCAN_PACKAGE, "");
    let index = scan_package_index(pkg_path)?;
    if load_progress::is_cancelled() {
        return Err(MmdError::UnityPackageParse("模型加载已取消".into()));
    }

    load_progress::report(230, load_progress::STAGE_PARSE_PREFABS, "");
    let candidates = discover_candidate_prefabs(&index);
    let chosen_prefab = select_prefab(&candidates, prefab_selector)?;

    let (mesh_target, prefab_chain_guids, display_name) = if let Some(prefab) = chosen_prefab {
        let chain = collect_prefab_variant_chain(&index, &prefab.guid);
        (prefab.mesh_target.clone(), chain, prefab.name.clone())
    } else {
        // Fallback: package without avatar prefab -> pick best humanoid (or largest) .fbx directly
        let fbx_guid = find_best_fbx_guid(&index).ok_or_else(|| {
            MmdError::UnityPackageParse("unitypackage 中未找到有效的 .fbx 或 Unity Mesh 模型资产".into())
        })?;
        let stem = index
            .guid_to_path
            .get(&fbx_guid)
            .and_then(|p| Path::new(p).file_stem())
            .and_then(|s| s.to_str())
            .unwrap_or("unitypackage_avatar")
            .to_string();
        (PrefabMeshTarget::Fbx(fbx_guid), Vec::new(), stem)
    };

    // Pre-parse all prefab documents in base -> derived order and expand nested child prefabs
    // (enables drag-and-drop Modular Avatar outfits, accessories, and gimmick prefabs).
    let raw_prefab_docs_chain: Vec<(String, Vec<UnityDocument>)> = prefab_chain_guids
        .iter()
        .filter_map(|g| {
            index
                .guid_to_text
                .get(g)
                .map(|txt| (g.clone(), parse_unity_documents(txt)))
        })
        .collect();
    let prefab_docs_chain =
        expand_nested_prefabs(&raw_prefab_docs_chain, &index.guid_to_path, &index.guid_to_text);

    match mesh_target {
        PrefabMeshTarget::BinaryUnityMesh(mesh_guid) => {
            let mp = index
                .guid_to_path
                .get(&mesh_guid)
                .map(|s| s.as_str())
                .unwrap_or("<unknown.asset>");
            return Err(MmdError::UnityPackageParse(format!(
                "Prefab '{}' 的主网格 '{}' 为 Unity 二进制序列化 Mesh (.asset)，暂仅支持 FBX 或文本 YAML (%YAML) 格式 Mesh",
                display_name, mp
            )));
        }
        PrefabMeshTarget::UnityYamlMesh(mesh_guids) => {
            return load_unitypackage_from_yaml_meshes(
                pkg_path,
                &index,
                chosen_prefab,
                candidates.len(),
                &prefab_docs_chain,
                &mesh_guids,
                &display_name,
            );
        }
        PrefabMeshTarget::Fbx(fbx_guid) => load_unitypackage_from_fbx(
            pkg_path,
            &index,
            chosen_prefab,
            candidates.len(),
            &fbx_guid,
            &prefab_docs_chain,
            &display_name,
        ),
    }
}

fn load_unitypackage_from_fbx(
    pkg_path: &Path,
    index: &PackageIndex,
    chosen_prefab: Option<&UnityPackagePrefabInfo>,
    candidate_count: usize,
    fbx_guid: &str,
    prefab_docs_chain: &[(String, Vec<UnityDocument>)],
    display_name: &str,
) -> Result<MmdModel> {
    let fbx_meta = index
        .guid_to_meta
        .get(fbx_guid)
        .map(|s| parse_fbx_meta(s))
        .unwrap_or_default();

    // Collect every material GUID referenced by `.fbx.meta` externalObjects, the prefab chain,
    // Modular Avatar `MaterialSetter`/`MaterialSwap`, and `.anim` `m_PPtrCurves`.
    let mut referenced_mat_guids: HashSet<String> = HashSet::new();
    for guid in fbx_meta.external_materials.values() {
        referenced_mat_guids.insert(guid.clone());
    }
    for (_, docs) in prefab_docs_chain {
        collect_referenced_material_guids(docs, &mut referenced_mat_guids);
    }

    let mut needed_binary_guids: HashSet<String> = HashSet::new();
    needed_binary_guids.insert(fbx_guid.to_string());

    // Pre-collect Modular Avatar assets (`MaterialSetter`/`MaterialSwap` mats, icons, `VertexFilterByMask` textures)
    let mut ma_extra_tex_guids: HashSet<String> = HashSet::new();
    precollect_ma_asset_guids(
        prefab_docs_chain,
        &index.guid_to_path,
        &index.guid_to_text,
        &mut referenced_mat_guids,
        &mut ma_extra_tex_guids,
    );
    for tg in &ma_extra_tex_guids {
        if index.guid_to_path.contains_key(tg) {
            needed_binary_guids.insert(tg.clone());
        }
    }

    // Analyze Modular Avatar once and pre-scan VRC menu for icons + `.anim` material swap GUIDs
    let (desc_root_menu, _, _, desc_param_defaults) =
        find_vrc_descriptor_menu_and_params(prefab_docs_chain, &index.guid_to_path, &index.guid_to_text);
    let ma_plan = analyze_modular_avatar(
        prefab_docs_chain,
        &index.guid_to_path,
        &index.guid_to_text,
        desc_root_menu.as_deref(),
        &desc_param_defaults,
    );
    let pre_menu_plan = parse_vrc_menu_plan(
        prefab_docs_chain,
        &index.guid_to_path,
        &index.guid_to_text,
        &HashSet::new(),
        &HashMap::new(),
        ma_plan.present.then_some(&ma_plan),
    );
    for ig in &pre_menu_plan.icon_guids {
        if index.guid_to_path.contains_key(ig) {
            needed_binary_guids.insert(ig.clone());
        }
    }
    for mg in &pre_menu_plan.material_guids {
        referenced_mat_guids.insert(mg.clone());
    }
    for mg in &ma_plan.extra_material_guids {
        referenced_mat_guids.insert(mg.clone());
    }

    // Parse all referenced `.mat` / `.asset` material files and find all referenced texture GUIDs
    let mut parsed_mats: HashMap<String, UnityMaterialRaw> = HashMap::new();

    // Also include external prop/outfit FBX / Unity YAML Mesh GUIDs referenced by
    // MeshFilters (33), SkinnedMeshRenderers (137), and nested FBX PrefabInstances (1001).
    for (_, docs) in prefab_docs_chain {
        for doc in docs {
            if doc.stripped {
                continue;
            }
            if doc.class_id == 33 || doc.class_id == 137 {
                if let Some(mref) = doc.body.get("m_Mesh").and_then(YamlValue::as_unity_ref) {
                    if let Some(ref mg) = mref.guid {
                        if mg != fbx_guid
                            && (index.yaml_mesh_guids.contains(mg)
                                || index
                                    .guid_to_path
                                    .get(mg)
                                    .map(|p| p.to_ascii_lowercase().ends_with(".fbx"))
                                    .unwrap_or(false))
                        {
                            needed_binary_guids.insert(mg.clone());
                        }
                    }
                }
            } else if doc.class_id == 1001 {
                if let Some(src) = doc
                    .body
                    .get("m_SourcePrefab")
                    .and_then(YamlValue::as_unity_ref)
                {
                    if let Some(ref sg) = src.guid {
                        if sg != fbx_guid
                            && index
                                .guid_to_path
                                .get(sg)
                                .map(|p| p.to_ascii_lowercase().ends_with(".fbx"))
                                .unwrap_or(false)
                        {
                            needed_binary_guids.insert(sg.clone());
                            if let Some(ext_meta_txt) = index.guid_to_meta.get(sg) {
                                let ext_meta = parse_fbx_meta(ext_meta_txt);
                                for mg in ext_meta.external_materials.values() {
                                    referenced_mat_guids.insert(mg.clone());
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for mat_guid in &referenced_mat_guids {
        if let Some(mat_text) = index.guid_to_text.get(mat_guid) {
            if let Some(raw) = parse_unity_material(mat_guid, mat_text, index) {
                for tex_ref in raw.textures.values() {
                    if let Some(ref tg) = tex_ref.guid {
                        if index.guid_to_path.contains_key(tg) {
                            needed_binary_guids.insert(tg.clone());
                        }
                    }
                }
                parsed_mats.insert(mat_guid.clone(), raw);
            }
        }
    }

    use super::load_progress;
    if load_progress::is_cancelled() {
        return Err(MmdError::UnityPackageParse("模型加载已取消".into()));
    }
    load_progress::report(360, load_progress::STAGE_EXTRACT_ASSETS, "");
    // Extract ONLY the chosen FBX + external prop/outfit meshes + referenced textures + menu icons
    let cache_dir = prepare_package_cache_dir(pkg_path)?;
    let extracted_paths = extract_needed_assets(pkg_path, index, &needed_binary_guids, &cache_dir)?;
    if load_progress::is_cancelled() {
        return Err(MmdError::UnityPackageParse("模型加载已取消".into()));
    }

    let fbx_disk_path = extracted_paths.get(fbx_guid).ok_or_else(|| {
        MmdError::UnityPackageParse(format!("无法从 unitypackage 提取 FBX 资产 ({})", fbx_guid))
    })?;

    load_progress::report(600, load_progress::STAGE_LOAD_MESH, "FBX");
    // Single-pass FBX load with unitypackage resolver callback
    let mut resolved_menu_plan: Option<ParsedVrcMenuPlan> = None;
    let mut resolved_mat_guid_map: HashMap<String, usize> = HashMap::new();
    let mut resolved_aug_summary: Option<FbxSceneSummary> = None;
    let mut model = load_fbx_with_resolver(fbx_disk_path, |summary| {
        if load_progress::is_cancelled() {
            return Err(MmdError::UnityPackageParse("模型加载已取消".into()));
        }
        load_progress::report(640, load_progress::STAGE_BUILD_MATERIALS, "");
        let (opts, plan, mat_map, aug_summary) = build_fbx_options_from_package(
            summary,
            index,
            fbx_guid,
            &fbx_meta,
            prefab_docs_chain,
            &ma_plan,
            &parsed_mats,
            &extracted_paths,
            &cache_dir,
            display_name,
        )?;
        resolved_menu_plan = Some(plan);
        resolved_mat_guid_map = mat_map;
        resolved_aug_summary = Some(aug_summary);
        load_progress::report(780, load_progress::STAGE_LOAD_MESH, "");
        Ok(opts)
    })?;
    if load_progress::is_cancelled() {
        return Err(MmdError::UnityPackageParse("模型加载已取消".into()));
    }
    load_progress::report(880, load_progress::STAGE_COMPILE_RUNTIME, "VRChat FX / Action");

    if let Some(ref plan) = resolved_menu_plan {
        if let Some(ref aug_summary) = resolved_aug_summary {
            let mut basis_flipped_y = false;
            for (ni, node) in aug_summary.nodes.iter().enumerate() {
                let nx = node.node_to_world.w_axis.x;
                if nx.abs() > 0.05 {
                    if let Some(bone) =
                        model.bone_manager.get_bone(ni + super::vrm_skeleton::VIRTUAL_BONE_COUNT)
                    {
                        if bone.initial_position.x * nx < -1e-3 {
                            basis_flipped_y = true;
                        }
                        break;
                    }
                }
            }
            let basis_rot = if basis_flipped_y {
                Quat::from_rotation_y(std::f32::consts::PI)
            } else {
                Quat::IDENTITY
            };
            let mut morph_lookup: HashMap<String, usize> = HashMap::new();
            for mi in 0..model.morph_manager.morph_count() {
                if let Some(m) = model.morph_manager.get_morph(mi) {
                    morph_lookup.insert(m.name.to_ascii_lowercase(), mi);
                }
            }
            model.vrc_fx_pose = super::vrc_avatar_extras::VrcFxPoseRuntime::compile(
                &plan.fx_pose_graph,
                aug_summary,
                &morph_lookup,
                super::vrm_skeleton::VIRTUAL_BONE_COUNT,
                basis_rot,
            );
            if !plan.action_sequences.is_empty() {
                let fbx_node_names: Vec<String> =
                    aug_summary.nodes.iter().map(|n| n.name.clone()).collect();
                model.vrc_action_runtime = super::vrc_action_anim::VrcActionRuntime::compile(
                    &plan.action_sequences,
                    &model.bone_manager,
                    &fbx_meta.humanoid_bones,
                    &fbx_node_names,
                    Some(aug_summary),
                    basis_rot,
                    super::vrm_skeleton::VIRTUAL_BONE_COUNT,
                    &morph_lookup,
                );
            }
            if model.vrc_fx_pose.is_some() {
                model.begin_animation();
                model.update_morph_animation();
                model.update_node_animation(false);
                model.update_node_animation(true);
            }
        }
        model.vrc_menu_json = serialize_vrc_menu_json(
            &model,
            plan,
            &resolved_mat_guid_map,
            &extracted_paths,
            &cache_dir,
        );
    }

    // Annotate VRM/FBX metadata with unitypackage provenance
    if let Ok(mut meta_val) = serde_json::from_str::<serde_json::Value>(&model.vrm_metadata) {
        if let Some(obj) = meta_val.as_object_mut() {
            obj.insert("format".into(), json!("pz-unitypackage-v1"));
            obj.insert(
                "unityPackage".into(),
                json!({
                    "fbxPath": index.guid_to_path.get(fbx_guid).cloned().unwrap_or_default(),
                    "prefabPath": chosen_prefab.map(|p| p.path.clone()).unwrap_or_default(),
                    "candidatePrefabCount": candidate_count,
                }),
            );
        }
        model.vrm_metadata = meta_val.to_string();
    }

    load_progress::report(990, load_progress::STAGE_COMPILE_RUNTIME, "");
    log::info!(
        "UnityPackage 加载完成: {} (prefab={}, 顶点:{}, 面:{}, 材质:{}, 纹理:{})",
        model.name,
        chosen_prefab.map(|p| p.path.as_str()).unwrap_or("<direct-fbx>"),
        model.vertex_count(),
        model.index_count() / 3,
        model.material_count(),
        model.texture_paths.len(),
    );

    Ok(model)
}

// ============================================================================
// Streaming .tar.gz reader (USTAR + PAX + GNU LongName, zero extra crates)
// ============================================================================

fn scan_package_index(pkg_path: &Path) -> Result<PackageIndex> {
    use super::load_progress;
    let total_bytes = std::fs::metadata(pkg_path).map(|m| m.len()).unwrap_or(0);
    let file = File::open(pkg_path)?;
    let tracked = load_progress::ProgressReader::new(
        file,
        total_bytes,
        10,
        220,
        load_progress::STAGE_SCAN_PACKAGE,
    );
    let gz = GzDecoder::new(BufReader::new(tracked));
    let mut reader = BufReader::new(gz);
    let mut index = PackageIndex::default();

    // First collect pathname + meta + small candidate text assets by GUID.
    // Note: tar entry order within `<guid>/` is not guaranteed (e.g. `asset` may appear before `pathname`),
    // so we buffer small YAML-like assets (`<= MAX_TEXT_ASSET_BYTES` starting with `%YAML` or ASCII text)
    // and filter/keep only text assets after scanning.
    let mut pending_small_assets: HashMap<String, Vec<u8>> = HashMap::new();

    for_each_tar_entry(&mut reader, |entry_name, size, entry_reader| {
        let cleaned = entry_name
            .trim_start_matches("./")
            .trim_start_matches('/');
        let mut parts = cleaned.splitn(3, '/');
        let Some(guid_raw) = parts.next() else {
            return Ok(());
        };
        let Some(kind) = parts.next() else {
            return Ok(());
        };
        let guid = guid_raw.trim().to_ascii_lowercase();
        if guid.is_empty() {
            return Ok(());
        }

        match kind {
            "pathname" => {
                if size <= 65536 {
                    let mut buf = Vec::with_capacity(size as usize);
                    entry_reader.read_to_end(&mut buf)?;
                    let text = String::from_utf8_lossy(&buf);
                    if let Some(first_line) = text.lines().next() {
                        let p = first_line.trim().replace('\\', "/");
                        if !p.is_empty() {
                            index.guid_to_path.insert(guid, p);
                        }
                    }
                }
            }
            "asset.meta" => {
                if size <= MAX_TEXT_ASSET_BYTES {
                    let mut buf = Vec::with_capacity(size as usize);
                    entry_reader.read_to_end(&mut buf)?;
                    index
                        .guid_to_meta
                        .insert(guid, String::from_utf8_lossy(&buf).into_owned());
                }
            }
            "asset" => {
                index.guid_asset_size.insert(guid.clone(), size);
                // If pathname is already known, skip obvious binaries immediately!
                let known_path = index.guid_to_path.get(&guid).map(|s| s.as_str());
                let definitely_binary = known_path.map(|p| !is_yaml_asset_path(p)).unwrap_or(false);
                if !definitely_binary && size > 0 {
                    // Peek first 256 bytes: detect Unity YAML `!u!43 Mesh` (stream-parsed from cache on load
                    // regardless of file size) vs regular small YAML assets buffered in memory.
                    let head_len = (size as usize).min(256);
                    let mut head = vec![0u8; head_len];
                    entry_reader.read_exact(&mut head)?;
                    if looks_like_unity_mesh_header(&head) {
                        index.yaml_mesh_guids.insert(guid);
                    } else if size <= MAX_TEXT_ASSET_BYTES && looks_like_unity_yaml_header(&head) {
                        let mut full = Vec::with_capacity(size as usize);
                        full.extend_from_slice(&head);
                        entry_reader.read_to_end(&mut full)?;
                        pending_small_assets.insert(guid, full);
                    }
                }
            }
            _ => {}
        }
        Ok(())
    })?;

    for (guid, bytes) in pending_small_assets {
        let keep = index
            .guid_to_path
            .get(&guid)
            .map(|p| is_yaml_asset_path(p))
            .unwrap_or(false);
        if keep {
            index
                .guid_to_text
                .insert(guid, String::from_utf8_lossy(&bytes).into_owned());
        }
    }

    // Track `.asset` files that are neither text YAML nor YAML Mesh (e.g. Force Binary serialized meshes)
    for (guid, path) in &index.guid_to_path {
        if path.to_ascii_lowercase().ends_with(".asset")
            && index.guid_asset_size.get(guid).copied().unwrap_or(0) > 0
            && !index.guid_to_text.contains_key(guid)
            && !index.yaml_mesh_guids.contains(guid)
        {
            index.binary_asset_guids.insert(guid.clone());
        }
    }

    Ok(index)
}

fn looks_like_unity_mesh_header(head: &[u8]) -> bool {
    let slice = head.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(head);
    if !looks_like_unity_yaml_header(slice) {
        return false;
    }
    let text = String::from_utf8_lossy(slice);
    text.contains("--- !u!43 ") || text.contains("\nMesh:\n") || text.contains("\r\nMesh:\r\n")
}

fn is_yaml_asset_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".prefab")
        || lower.ends_with(".mat")
        || lower.ends_with(".asset")
        || lower.ends_with(".controller")
        || lower.ends_with(".anim")
        || lower.ends_with(".shader")
}

fn looks_like_unity_yaml_header(head: &[u8]) -> bool {
    let slice = head.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(head);
    if slice.starts_with(b"%YAML") || slice.starts_with(b"---") {
        return true;
    }
    // Reject obvious binary magic headers (PNG, JPEG, Kaydara FBX, PSD, TIFF, DDS, GIF, ZIP)
    if slice.starts_with(b"\x89PNG")
        || slice.starts_with(&[0xFF, 0xD8, 0xFF])
        || slice.starts_with(b"Kaydara FBX")
        || slice.starts_with(b"8BPS")
        || slice.starts_with(b"DDS ")
        || slice.starts_with(b"II*\0")
        || slice.starts_with(b"MM\0*")
        || slice.starts_with(b"PK\x03\x04")
    {
        return false;
    }
    // No NUL bytes in first 64 bytes -> safe candidate for text YAML
    !slice.contains(&0)
}

fn extract_needed_assets(
    pkg_path: &Path,
    index: &PackageIndex,
    needed_guids: &HashSet<String>,
    cache_dir: &Path,
) -> Result<HashMap<String, PathBuf>> {
    let mut result = HashMap::new();
    let mut missing = HashSet::new();

    for guid in needed_guids {
        let ext = index
            .guid_to_path
            .get(guid)
            .and_then(|p| Path::new(p).extension())
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_else(|| "bin".to_string());
        let out_path = cache_dir.join(format!("{}.{}", guid, ext));
        if out_path.is_file() {
            let expected_size = index.guid_asset_size.get(guid).copied().unwrap_or(0);
            let actual_size = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
            if expected_size == 0 || actual_size == expected_size {
                result.insert(guid.clone(), out_path);
                continue;
            }
        }
        missing.insert(guid.clone());
    }

    if missing.is_empty() {
        super::load_progress::report(580, super::load_progress::STAGE_EXTRACT_ASSETS, "");
        return Ok(result);
    }

    let total_bytes = std::fs::metadata(pkg_path).map(|m| m.len()).unwrap_or(0);
    let file = File::open(pkg_path)?;
    let tracked = super::load_progress::ProgressReader::new(
        file,
        total_bytes,
        360,
        580,
        super::load_progress::STAGE_EXTRACT_ASSETS,
    );
    let gz = GzDecoder::new(BufReader::new(tracked));
    let mut reader = BufReader::new(gz);

    for_each_tar_entry(&mut reader, |entry_name, _size, entry_reader| {
        let cleaned = entry_name
            .trim_start_matches("./")
            .trim_start_matches('/');
        let mut parts = cleaned.splitn(3, '/');
        let Some(guid_raw) = parts.next() else {
            return Ok(());
        };
        let Some(kind) = parts.next() else {
            return Ok(());
        };
        if kind != "asset" {
            return Ok(());
        }
        let guid = guid_raw.trim().to_ascii_lowercase();
        if !missing.contains(&guid) {
            return Ok(());
        }
        let ext = index
            .guid_to_path
            .get(&guid)
            .and_then(|p| Path::new(p).extension())
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_else(|| "bin".to_string());
        let out_path = cache_dir.join(format!("{}.{}", guid, ext));
        let mut out_file = File::create(&out_path)?;
        io::copy(entry_reader, &mut out_file)?;
        result.insert(guid, out_path);
        Ok(())
    })?;

    Ok(result)
}

fn for_each_tar_entry<R, F>(reader: &mut R, mut callback: F) -> Result<()>
where
    R: Read,
    F: FnMut(&str, u64, &mut dyn Read) -> Result<()>,
{
    let mut header = [0u8; 512];
    let mut pax_path: Option<String> = None;
    let mut pax_size: Option<u64> = None;
    let mut gnu_longname: Option<String> = None;

    loop {
        if !read_exact_or_eof(reader, &mut header)? {
            break;
        }
        if header.iter().all(|&b| b == 0) {
            // Two consecutive zero blocks signal end-of-archive; stopping at first zero block is standard
            break;
        }

        let typeflag = header[156];
        let raw_size = parse_tar_size(&header[124..136])?;
        let size = pax_size.take().unwrap_or(raw_size);
        let pad = ((512 - (size % 512)) % 512) as u64;

        if typeflag == b'x' || typeflag == b'g' {
            // PAX extended header
            let mut pax_buf = vec![0u8; size as usize];
            reader.read_exact(&mut pax_buf)?;
            skip_exact(reader, pad)?;
            if typeflag == b'x' {
                parse_pax_records(&pax_buf, &mut pax_path, &mut pax_size);
            }
            continue;
        }
        if typeflag == b'L' {
            // GNU LongName
            let mut name_buf = vec![0u8; size as usize];
            reader.read_exact(&mut name_buf)?;
            skip_exact(reader, pad)?;
            let end = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
            gnu_longname = Some(String::from_utf8_lossy(&name_buf[..end]).into_owned());
            continue;
        }

        let name = if let Some(p) = pax_path.take() {
            p
        } else if let Some(g) = gnu_longname.take() {
            g
        } else {
            let base = cstr_from_slice(&header[0..100]);
            let prefix = cstr_from_slice(&header[345..500]);
            if prefix.is_empty() {
                base
            } else {
                format!("{}/{}", prefix, base)
            }
        };

        let is_regular = typeflag == 0 || typeflag == b'0';
        if is_regular {
            let mut limited = reader.take(size);
            callback(&name, size, &mut limited)?;
            // Drain any unread bytes of this entry
            let remaining = limited.limit();
            if remaining > 0 {
                skip_exact(reader, remaining)?;
            }
        } else if size > 0 {
            skip_exact(reader, size)?;
        }
        if pad > 0 {
            skip_exact(reader, pad)?;
        }
    }
    Ok(())
}

fn read_exact_or_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<bool> {
    let mut filled = 0;
    while filled < buf.len() {
        let n = reader.read(&mut buf[filled..])?;
        if n == 0 {
            return Ok(false);
        }
        filled += n;
    }
    Ok(true)
}

fn skip_exact<R: Read>(reader: &mut R, mut count: u64) -> Result<()> {
    let mut scratch = [0u8; 8192];
    while count > 0 {
        let chunk = (count as usize).min(scratch.len());
        let n = reader.read(&mut scratch[..chunk])?;
        if n == 0 {
            break;
        }
        count -= n as u64;
    }
    Ok(())
}

fn cstr_from_slice(slice: &[u8]) -> String {
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).into_owned()
}

fn parse_tar_size(field: &[u8]) -> Result<u64> {
    if field.is_empty() {
        return Ok(0);
    }
    // GNU base-256 extension
    if (field[0] & 0x80) != 0 {
        let mut val = 0u64;
        for &b in &field[1..] {
            val = (val << 8) | (b as u64);
        }
        return Ok(val);
    }
    let s = cstr_from_slice(field);
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(trimmed, 8)
        .map_err(|e| MmdError::UnityPackageParse(format!("非法 tar 大小字段 {:?}: {}", trimmed, e)))
}

fn parse_pax_records(buf: &[u8], out_path: &mut Option<String>, out_size: &mut Option<u64>) {
    let text = String::from_utf8_lossy(buf);
    for line in text.lines() {
        let Some((_len_part, rest)) = line.split_once(' ') else {
            continue;
        };
        let Some((k, v)) = rest.split_once('=') else {
            continue;
        };
        match k {
            "path" => *out_path = Some(v.to_string()),
            "size" => {
                if let Ok(sz) = v.parse::<u64>() {
                    *out_size = Some(sz);
                }
            }
            _ => {}
        }
    }
}

// ============================================================================
// Candidate Prefab Discovery & Variant Chain Resolution
// ============================================================================

fn discover_candidate_prefabs(index: &PackageIndex) -> Vec<UnityPackagePrefabInfo> {
    let mut fbx_guids: HashSet<String> = HashSet::new();
    for (g, p) in &index.guid_to_path {
        if p.to_ascii_lowercase().ends_with(".fbx") {
            fbx_guids.insert(g.clone());
        }
    }

    let mut out = Vec::new();
    for (guid, path) in &index.guid_to_path {
        if !path.to_ascii_lowercase().ends_with(".prefab") {
            continue;
        }
        let Some(text) = index.guid_to_text.get(guid) else {
            continue;
        };
        let docs = parse_unity_documents(text);
        let Some(target) = resolve_prefab_target(index, guid, &docs, &fbx_guids, 0) else {
            continue;
        };

        let has_vrc = has_vrc_avatar_descriptor_in_chain(index, guid);
        let name = Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(path)
            .to_string();
        let lower = path.to_ascii_lowercase();
        let shader_hint = if lower.contains("liltoon") || lower.contains("lil") {
            "liltoon".to_string()
        } else if lower.contains("poiyomi") || lower.contains("poi") {
            "poiyomi".to_string()
        } else if lower.contains("quest") || lower.contains("mobile") || lower.contains("android") {
            "quest".to_string()
        } else {
            "auto".to_string()
        };

        let mut score = 0i32;
        if has_vrc {
            score += 100;
        }
        if shader_hint == "liltoon" {
            score += 20;
        } else if shader_hint == "poiyomi" {
            score += 5;
        }
        if lower.contains("quest")
            || lower.contains("mobile")
            || lower.contains("android")
            || lower.contains("fallback")
            || lower.contains("impostor")
        {
            score -= 40;
        }
        if lower.contains("gimmick")
            || lower.contains("prop")
            || lower.contains("accessory")
            || lower.contains("weapon")
            || lower.contains("hair_only")
        {
            score -= 30;
        }
        // Slightly penalize reduced/stripped avatar variants (e.g. "kaguya limit", "kaguya none", "lite")
        let name_lower = name.to_ascii_lowercase();
        let is_reduced_variant = name_lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|tok| {
                matches!(
                    tok,
                    "limit" | "limited" | "lite" | "light" | "poor" | "none" | "minimal" | "empty" | "nude" | "naked"
                )
            });
        if is_reduced_variant {
            score -= 10;
        }
        // Prefer shallower paths (main avatar prefabs usually sit near the top of the folder)
        let depth = path.matches('/').count() as i32;
        score -= depth;

        let (fbx_guid, fbx_path) = match &target {
            PrefabMeshTarget::Fbx(g) => (
                g.clone(),
                index.guid_to_path.get(g).cloned().unwrap_or_default(),
            ),
            PrefabMeshTarget::UnityYamlMesh(gs) => {
                let first_path = gs
                    .first()
                    .and_then(|g| index.guid_to_path.get(g))
                    .cloned()
                    .unwrap_or_default();
                (String::new(), first_path)
            }
            PrefabMeshTarget::BinaryUnityMesh(g) => (
                String::new(),
                index.guid_to_path.get(g).cloned().unwrap_or_default(),
            ),
        };

        out.push(UnityPackagePrefabInfo {
            guid: guid.clone(),
            path: path.clone(),
            name,
            fbx_guid,
            fbx_path,
            has_vrc_descriptor: has_vrc,
            shader_hint,
            score,
            mesh_target: target,
        });
    }

    out.sort_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then_with(|| a.name.len().cmp(&b.name.len()))
            .then_with(|| a.path.cmp(&b.path))
    });
    out
}

fn fbx_has_humanoid(index: &PackageIndex, fbx_guid: &str) -> bool {
    let Some(meta) = index.guid_to_meta.get(fbx_guid) else {
        return false;
    };
    (meta.contains("humanDescription:") && meta.contains("humanName:"))
        || meta.contains("animationType: 3")
}

fn pick_best_fbx_candidate(
    index: &PackageIndex,
    counts: &HashMap<String, usize>,
) -> Option<String> {
    counts
        .iter()
        .max_by_key(|(g, &cnt)| {
            (
                fbx_has_humanoid(index, g),
                cnt,
                index.guid_asset_size.get(*g).copied().unwrap_or(0),
            )
        })
        .map(|(g, _)| g.clone())
}

fn resolve_prefab_target(
    index: &PackageIndex,
    _prefab_guid: &str,
    docs: &[UnityDocument],
    fbx_guids: &HashSet<String>,
    depth: usize,
) -> Option<PrefabMeshTarget> {
    if depth >= MAX_VARIANT_DEPTH {
        return None;
    }

    // 1. Direct PrefabInstance targeting an FBX GUID (when multiple FBXs appear, prefer Humanoid + larger)
    let mut nested_prefab_guids = Vec::new();
    let mut pi_fbx_counts: HashMap<String, usize> = HashMap::new();
    for doc in docs {
        if doc.class_id == 1001 {
            if let Some(src) = doc.body.get("m_SourcePrefab").and_then(YamlValue::as_unity_ref) {
                if let Some(ref g) = src.guid {
                    if fbx_guids.contains(g) {
                        *pi_fbx_counts.entry(g.clone()).or_insert(0) += 10;
                    } else if index.guid_to_text.contains_key(g) {
                        nested_prefab_guids.push(g.clone());
                    }
                }
            }
            if let Some(mods) = doc
                .body
                .get("m_Modification")
                .and_then(|m| m.get("m_Modifications"))
                .and_then(YamlValue::as_seq)
            {
                for m in mods {
                    if let Some(t) = m.get("target").and_then(YamlValue::as_unity_ref) {
                        if let Some(ref g) = t.guid {
                            if fbx_guids.contains(g) {
                                *pi_fbx_counts.entry(g.clone()).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(best_pi_fbx) = pick_best_fbx_candidate(index, &pi_fbx_counts) {
        return Some(PrefabMeshTarget::Fbx(best_pi_fbx));
    }

    // 2. Unpacked SkinnedMeshRenderer (class 137) strictly takes priority over static MeshFilter (class 33)
    //    so prop MeshFilters (e.g. a hat or washbasin `.fbx`) can never hijack the avatar's primary mesh.
    let mut smr_fbx_counts: HashMap<String, usize> = HashMap::new();
    let mut smr_yaml_meshes: Vec<String> = Vec::new();
    let mut smr_binary_meshes: Vec<String> = Vec::new();
    for doc in docs {
        if doc.class_id == 137 {
            if let Some(mref) = doc.body.get("m_Mesh").and_then(YamlValue::as_unity_ref) {
                if let Some(ref g) = mref.guid {
                    if fbx_guids.contains(g) {
                        *smr_fbx_counts.entry(g.clone()).or_insert(0) += 1;
                    } else if index.yaml_mesh_guids.contains(g) {
                        if !smr_yaml_meshes.contains(g) {
                            smr_yaml_meshes.push(g.clone());
                        }
                    } else if index.binary_asset_guids.contains(g) {
                        if !smr_binary_meshes.contains(g) {
                            smr_binary_meshes.push(g.clone());
                        }
                    }
                }
            }
        }
    }
    if let Some(best_smr_fbx) = pick_best_fbx_candidate(index, &smr_fbx_counts) {
        return Some(PrefabMeshTarget::Fbx(best_smr_fbx));
    }
    if !smr_yaml_meshes.is_empty() {
        return Some(PrefabMeshTarget::UnityYamlMesh(smr_yaml_meshes));
    }
    if let Some(bin_g) = smr_binary_meshes.into_iter().next() {
        return Some(PrefabMeshTarget::BinaryUnityMesh(bin_g));
    }

    // 3. Follow nested Prefab Variant source prefabs
    for nested_g in nested_prefab_guids {
        if let Some(txt) = index.guid_to_text.get(&nested_g) {
            let nested_docs = parse_unity_documents(txt);
            if let Some(found) =
                resolve_prefab_target(index, &nested_g, &nested_docs, fbx_guids, depth + 1)
            {
                return Some(found);
            }
        }
    }

    // 4. Last-resort fallback: MeshFilter (class 33) referencing an FBX ONLY if that FBX has a Humanoid rig
    let mut mf_humanoid_fbx: HashMap<String, usize> = HashMap::new();
    for doc in docs {
        if doc.class_id == 33 {
            if let Some(mref) = doc.body.get("m_Mesh").and_then(YamlValue::as_unity_ref) {
                if let Some(ref g) = mref.guid {
                    if fbx_guids.contains(g) && fbx_has_humanoid(index, g) {
                        *mf_humanoid_fbx.entry(g.clone()).or_insert(0) += 1;
                    }
                }
            }
        }
    }
    if let Some(best_mf) = pick_best_fbx_candidate(index, &mf_humanoid_fbx) {
        return Some(PrefabMeshTarget::Fbx(best_mf));
    }

    None
}

fn has_vrc_avatar_descriptor_in_chain(index: &PackageIndex, prefab_guid: &str) -> bool {
    let chain = collect_prefab_variant_chain(index, prefab_guid);
    for g in chain {
        if let Some(txt) = index.guid_to_text.get(&g) {
            if txt.contains("ViewPosition:") && txt.contains("VisemeBlendShapes:") {
                return true;
            }
        }
    }
    false
}

/// Returns prefab GUID chain ordered base -> derived (innermost parent prefab first, requested prefab last).
fn collect_prefab_variant_chain(index: &PackageIndex, leaf_guid: &str) -> Vec<String> {
    let mut rev_chain = Vec::new();
    let mut visited = HashSet::new();
    let mut cur = Some(leaf_guid.to_string());

    while let Some(g) = cur {
        if rev_chain.len() >= MAX_VARIANT_DEPTH || !visited.insert(g.clone()) {
            break;
        }
        rev_chain.push(g.clone());
        let mut parent = None;
        if let Some(txt) = index.guid_to_text.get(&g) {
            let docs = parse_unity_documents(txt);
            for doc in docs {
                if doc.class_id == 1001 {
                    // Only a root PrefabInstance (m_TransformParent == 0) is a Prefab Variant parent;
                    // non-zero m_TransformParent indicates a nested child prefab (outfit/accessory/gimmick).
                    let parent_tr_fid = doc
                        .body
                        .get("m_Modification")
                        .and_then(|m| m.get("m_TransformParent"))
                        .and_then(YamlValue::as_unity_ref)
                        .map(|r| r.file_id)
                        .unwrap_or(0);
                    if parent_tr_fid != 0 {
                        continue;
                    }
                    if let Some(src) = doc.body.get("m_SourcePrefab").and_then(YamlValue::as_unity_ref) {
                        if let Some(ref sg) = src.guid {
                            if index
                                .guid_to_path
                                .get(sg)
                                .map(|p| p.to_ascii_lowercase().ends_with(".prefab"))
                                .unwrap_or(false)
                            {
                                parent = Some(sg.clone());
                                break;
                            }
                        }
                    }
                }
            }
        }
        cur = parent;
    }

    rev_chain.reverse();
    rev_chain
}

fn select_prefab<'a>(
    candidates: &'a [UnityPackagePrefabInfo],
    selector: Option<&str>,
) -> Result<Option<&'a UnityPackagePrefabInfo>> {
    let Some(sel) = selector.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(candidates.first());
    };
    let sel_norm = sel.replace('\\', "/").to_ascii_lowercase();
    if let Some(found) = candidates.iter().find(|c| {
        let p = c.path.to_ascii_lowercase();
        let n = c.name.to_ascii_lowercase();
        p == sel_norm || n == sel_norm || p.ends_with(&format!("/{}", sel_norm)) || c.guid == sel_norm
    }) {
        return Ok(Some(found));
    }
    Err(MmdError::UnityPackageParse(format!(
        "在 unitypackage 中未找到指定的 Prefab: {}",
        sel
    )))
}

fn find_best_fbx_guid(index: &PackageIndex) -> Option<String> {
    index
        .guid_to_path
        .iter()
        .filter(|(_, p)| p.to_ascii_lowercase().ends_with(".fbx"))
        .max_by_key(|(g, _)| {
            (
                fbx_has_humanoid(index, g),
                index.guid_asset_size.get(*g).copied().unwrap_or(0),
            )
        })
        .map(|(g, _)| g.clone())
}

// ============================================================================
// .fbx.meta Parsing
// ============================================================================

#[derive(Default)]
struct FbxMetaInfo {
    file_ids_generation: i32,
    preserve_hierarchy: bool,
    humanoid_bones: HashMap<String, String>,
    external_materials: HashMap<String, String>, // FBX material name -> .mat GUID
    recycle_id_to_name: HashMap<i64, String>,    // legacy fileID -> name
}

fn parse_fbx_meta(meta_text: &str) -> FbxMetaInfo {
    let mut info = FbxMetaInfo {
        file_ids_generation: 2,
        ..Default::default()
    };
    let root = parse_yaml_single(meta_text);
    let Some(mi) = root.get("ModelImporter") else {
        return info;
    };

    if let Some(meshes) = mi.get("meshes") {
        if let Some(gen) = meshes.get_i64("fileIdsGeneration") {
            info.file_ids_generation = gen as i32;
        }
        if let Some(ph) = meshes.get_bool("preserveHierarchy") {
            info.preserve_hierarchy = ph;
        }
    }

    if let Some(ext_objs) = mi.get("externalObjects").and_then(YamlValue::as_seq) {
        for item in ext_objs {
            let first = item.get("first");
            let second = item.get("second").and_then(YamlValue::as_unity_ref);
            let is_mat = first
                .and_then(|f| f.get_str("type"))
                .map(|t| t.contains("Material"))
                .unwrap_or(false);
            if is_mat {
                if let (Some(name), Some(uref)) = (first.and_then(|f| f.get_str("name")), second) {
                    if let Some(guid) = uref.guid {
                        info.external_materials.insert(name.to_string(), guid);
                    }
                }
            }
        }
    }

    if let Some(human_list) = mi
        .get("humanDescription")
        .and_then(|hd| hd.get("human"))
        .and_then(YamlValue::as_seq)
    {
        for entry in human_list {
            if let (Some(bone), Some(human)) = (entry.get_str("boneName"), entry.get_str("humanName"))
            {
                if !bone.is_empty() && !human.is_empty() {
                    info.humanoid_bones
                        .insert(bone.to_string(), human.to_string());
                }
            }
        }
    }

    // Legacy Unity 2018 fileIDToRecycleName: { 100000: Body, 400002: Hips, ... }
    if let Some(recycle) = mi.get("fileIDToRecycleName").and_then(YamlValue::as_map) {
        for (k, v) in recycle {
            if let (Ok(fid), Some(name)) = (k.parse::<i64>(), v.as_str()) {
                info.recycle_id_to_name.insert(fid, name.to_string());
            }
        }
    }
    if let Some(table) = mi.get("internalIDToNameTable").and_then(YamlValue::as_seq) {
        for item in table {
            let name = item.get_str("second").unwrap_or("");
            if name.is_empty() {
                continue;
            }
            if let Some(first_map) = item.get("first").and_then(YamlValue::as_map) {
                for (_, v) in first_map {
                    if let Some(fid) = v.as_i64() {
                        info.recycle_id_to_name.insert(fid, name.to_string());
                    }
                }
            }
        }
    }

    info
}

// ============================================================================
// Unity .mat Parsing & Normalization (lilToon / Poiyomi / MToon / UTS / Std)
// ============================================================================

struct UnityMaterialRaw {
    guid: String,
    name: String,
    shader_path: String,
    custom_render_queue: i32,
    keywords: String,
    textures: HashMap<String, UnityRef>,
    floats: HashMap<String, f32>,
    colors: HashMap<String, [f32; 4]>,
}

fn collect_referenced_material_guids(docs: &[UnityDocument], out: &mut HashSet<String>) {
    for doc in docs {
        match doc.class_id {
            1001 => {
                if let Some(mods) = doc
                    .body
                    .get("m_Modification")
                    .and_then(|m| m.get("m_Modifications"))
                    .and_then(YamlValue::as_seq)
                {
                    for m in mods {
                        let prop = m.get_str("propertyPath").unwrap_or("");
                        if prop.starts_with("m_Materials.Array.data[") {
                            if let Some(oref) = m.get("objectReference").and_then(YamlValue::as_unity_ref) {
                                if let Some(g) = oref.guid {
                                    out.insert(g);
                                }
                            }
                        }
                    }
                }
            }
            137 | 23 => {
                if let Some(mats) = doc.body.get("m_Materials").and_then(YamlValue::as_seq) {
                    for item in mats {
                        if let Some(uref) = item.as_unity_ref() {
                            if let Some(g) = uref.guid {
                                out.insert(g);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

fn parse_unity_material(guid: &str, text: &str, index: &PackageIndex) -> Option<UnityMaterialRaw> {
    let docs = parse_unity_documents(text);
    let doc = docs
        .iter()
        .find(|d| d.class_id == 21 || d.type_name == "Material")
        .or_else(|| docs.first())?;
    let body = &doc.body;

    let name = body
        .get_str("m_Name")
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            index
                .guid_to_path
                .get(guid)
                .and_then(|p| Path::new(p).file_stem())
                .and_then(|s| s.to_str())
                .unwrap_or("UnityMaterial")
                .to_string()
        });
    let shader_guid = body
        .get("m_Shader")
        .and_then(YamlValue::as_unity_ref)
        .and_then(|r| r.guid);
    let shader_path = shader_guid
        .as_ref()
        .and_then(|g| index.guid_to_path.get(g))
        .cloned()
        .unwrap_or_default();
    let custom_render_queue = body.get_i64("m_CustomRenderQueue").unwrap_or(-1) as i32;
    let keywords = body
        .get_str("m_ShaderKeywords")
        .map(|s| s.to_string())
        .or_else(|| match body.get("m_ValidKeywords") {
            Some(YamlValue::Scalar(s)) => Some(s.clone()),
            Some(YamlValue::Seq(items)) => Some(
                items
                    .iter()
                    .filter_map(YamlValue::as_str)
                    .collect::<Vec<_>>()
                    .join(" "),
            ),
            _ => None,
        })
        .unwrap_or_default();

    let mut textures = HashMap::new();
    let mut floats = HashMap::new();
    let mut colors = HashMap::new();

    if let Some(sp) = body.get("m_SavedProperties") {
        if let Some(tex_envs) = sp.get("m_TexEnvs").and_then(YamlValue::as_seq) {
            for entry in tex_envs {
                if let Some(pairs) = entry.as_map() {
                    for (prop_name, prop_val) in pairs {
                        if let Some(tref) = prop_val.get("m_Texture").and_then(YamlValue::as_unity_ref) {
                            if !tref.is_null() && tref.guid.is_some() {
                                textures.insert(prop_name.clone(), tref);
                            }
                        }
                    }
                }
            }
        }
        for list_key in ["m_Floats", "m_Ints"] {
            if let Some(list) = sp.get(list_key).and_then(YamlValue::as_seq) {
                for entry in list {
                    if let Some(pairs) = entry.as_map() {
                        for (prop_name, prop_val) in pairs {
                            if let Some(v) = prop_val.as_f32() {
                                floats.insert(prop_name.clone(), v);
                            }
                        }
                    }
                }
            }
        }
        if let Some(list) = sp.get("m_Colors").and_then(YamlValue::as_seq) {
            for entry in list {
                if let Some(pairs) = entry.as_map() {
                    for (prop_name, prop_val) in pairs {
                        if let Some(rgba) = prop_val.as_rgba() {
                            colors.insert(prop_name.clone(), rgba);
                        }
                    }
                }
            }
        }
    }

    Some(UnityMaterialRaw {
        guid: guid.to_string(),
        name,
        shader_path,
        custom_render_queue,
        keywords,
        textures,
        floats,
        colors,
    })
}

fn detect_shader_family(raw: &UnityMaterialRaw, mat_asset_path: &str) -> &'static str {
    let sp_lower = raw.shader_path.to_ascii_lowercase();
    let mp_lower = mat_asset_path.to_ascii_lowercase();

    // Prioritize Poiyomi fingerprints BEFORE `_lilToonVersion` because Poiyomi materials
    // converted from lilToon keep stale `_lilToonVersion` floats in m_SavedProperties.
    if sp_lower.contains("poiyomi")
        || mp_lower.contains("/poiyomi/")
        || raw.floats.contains_key("_PoiVersion")
        || raw.floats.contains_key("_ShaderOptimizerEnabled")
        || raw.floats.contains_key("_MainEmissionStrength")
        || raw.textures.contains_key("_LightingShadowMask")
    {
        return "poiyomi";
    }
    if sp_lower.contains("mtoon")
        || (raw.floats.contains_key("_ShadeToony") && !raw.floats.contains_key("_ShadowBorder"))
    {
        return "mtoon";
    }
    if sp_lower.contains("liltoon")
        || mp_lower.contains("/liltoon/")
        || raw.floats.contains_key("_lilToonVersion")
        || raw.floats.contains_key("_ShadowBorder")
        || raw.colors.contains_key("_Shadow2ndColor")
    {
        return "liltoon";
    }
    if sp_lower.contains("unitychantoon")
        || raw.colors.contains_key("_1st_ShadeColor")
        || raw.floats.contains_key("_BaseColor_Step")
    {
        return "uts";
    }
    "standard"
}

fn resolve_mat_texture_path(
    raw: &UnityMaterialRaw,
    prop_names: &[&str],
    extracted_paths: &HashMap<String, PathBuf>,
    cache_dir: &Path,
) -> String {
    for &prop in prop_names {
        if let Some(uref) = raw.textures.get(prop) {
            if let Some(ref g) = uref.guid {
                if let Some(disk_path) = extracted_paths.get(g) {
                    return ensure_java_decodable_texture(disk_path, cache_dir);
                }
            }
        }
    }
    String::new()
}

/// Ensures extracted textures are decodable by Java's `ImageIO`/`STBImage` (converts DDS/etc. to PNG if needed).
fn ensure_java_decodable_texture(path: &Path, cache_dir: &Path) -> String {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "tga" | "bmp") {
        return path.to_string_lossy().replace('\\', "/");
    }
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("tex");
    let png_path = cache_dir.join(format!("{}_conv.png", stem));
    if !png_path.is_file() {
        match crate::texture::open_dynamic_image(path) {
            Ok(img) => {
                if let Err(e) = img.save(&png_path) {
                    log::warn!("Failed to cache converted texture {:?}: {}", png_path, e);
                }
            }
            Err(e) => {
                log::warn!("Failed to decode texture {:?}: {}", path, e);
            }
        }
    }
    if png_path.is_file() {
        png_path.to_string_lossy().replace('\\', "/")
    } else {
        path.to_string_lossy().replace('\\', "/")
    }
}

/// Composite Unity `lilToon` `_AlphaMask` into the base texture's alpha channel and save as cached PNG.
fn composite_alpha_mask_png(
    base_tex_path: &str,
    mask_tex_path: &str,
    mat_guid: &str,
    mode: i32,
    scale: f32,
    value: f32,
    cache_dir: &Path,
) -> Option<String> {
    if base_tex_path.is_empty() || mask_tex_path.is_empty() || mode <= 0 {
        return None;
    }
    let out_path = cache_dir.join(format!(
        "{}_am{}_{:.3}_{:.3}.png",
        mat_guid, mode, scale, value
    ));
    if out_path.is_file() {
        return Some(out_path.to_string_lossy().replace('\\', "/"));
    }

    let base_img = crate::texture::open_dynamic_image(base_tex_path).ok()?.to_rgba8();
    let mask_raw = crate::texture::open_dynamic_image(mask_tex_path).ok()?;
    let (w, h) = base_img.dimensions();
    let mask_img = if mask_raw.dimensions() != (w, h) {
        mask_raw
            .resize_exact(w, h, image::imageops::FilterType::Triangle)
            .to_rgba8()
    } else {
        mask_raw.to_rgba8()
    };

    let mut out = base_img;
    for (p, m) in out.pixels_mut().zip(mask_img.pixels()) {
        let base_a = p[3] as f32 / 255.0;
        let mask_r = m[0] as f32 / 255.0;
        let mv = (mask_r * scale + value).clamp(0.0, 1.0);
        let new_a = match mode {
            1 => mv,                          // Replace
            2 => (base_a * mv).clamp(0.0, 1.0), // Multiply
            3 => (base_a + mv).clamp(0.0, 1.0), // Add
            4 => (base_a - mv).clamp(0.0, 1.0), // Subtract
            _ => base_a,
        };
        p[3] = (new_a * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    out.save(&out_path).ok()?;
    Some(out_path.to_string_lossy().replace('\\', "/"))
}

/// Composite Unity `lilToon` `_EmissionBlendMask` into `_EmissionMap` RGB and save as cached PNG.
fn composite_emission_mask_png(
    emission_tex_path: &str,
    mask_tex_path: &str,
    mat_guid: &str,
    cache_dir: &Path,
) -> Option<String> {
    if mask_tex_path.is_empty() {
        return None;
    }
    if emission_tex_path.is_empty() {
        return Some(mask_tex_path.to_string());
    }
    let out_path = cache_dir.join(format!("{}_emmask.png", mat_guid));
    if out_path.is_file() {
        return Some(out_path.to_string_lossy().replace('\\', "/"));
    }

    let em_img = crate::texture::open_dynamic_image(emission_tex_path)
        .ok()?
        .to_rgba8();
    let mask_raw = crate::texture::open_dynamic_image(mask_tex_path).ok()?;
    let (w, h) = em_img.dimensions();
    let mask_img = if mask_raw.dimensions() != (w, h) {
        mask_raw
            .resize_exact(w, h, image::imageops::FilterType::Triangle)
            .to_rgba8()
    } else {
        mask_raw.to_rgba8()
    };

    let mut out = image::RgbImage::new(w, h);
    for (dst, (e, m)) in out
        .pixels_mut()
        .zip(em_img.pixels().zip(mask_img.pixels()))
    {
        let a = e[3] as u32;
        let mr = m[0] as u32;
        let mg = m[1] as u32;
        let mb = m[2] as u32;
        dst[0] = ((e[0] as u32 * a * mr + 32512) / (255 * 255)) as u8;
        dst[1] = ((e[1] as u32 * a * mg + 32512) / (255 * 255)) as u8;
        dst[2] = ((e[2] as u32 * a * mb + 32512) / (255 * 255)) as u8;
    }
    out.save(&out_path).ok()?;
    Some(out_path.to_string_lossy().replace('\\', "/"))
}

/// Composite Unity `lilToon` `_Main2ndTex` / `_Main3rdTex` (with optional `_Main*BlendMask` and `_Color*`)
/// onto `base_tex_path` and save as a cached PNG.
#[allow(clippy::too_many_arguments)]
fn composite_main_layer_png(
    base_tex_path: &str,
    layer_tex_path: &str,
    mask_tex_path: &str,
    color: [f32; 4],
    blend_mode: i32,
    alpha_mode: i32,
    mat_guid: &str,
    layer_idx: u8,
    cache_dir: &Path,
) -> Option<String> {
    if base_tex_path.is_empty() {
        return None;
    }
    let has_layer_tex = !layer_tex_path.is_empty();
    let has_mask_tex = !mask_tex_path.is_empty();
    let is_non_white = (color[0] - 1.0).abs() > 1e-3
        || (color[1] - 1.0).abs() > 1e-3
        || (color[2] - 1.0).abs() > 1e-3
        || (color[3] - 1.0).abs() > 1e-3;
    if !has_layer_tex && !has_mask_tex && !is_non_white {
        return None;
    }
    let c0 = color[0].clamp(0.0, 1.0);
    let c1 = color[1].clamp(0.0, 1.0);
    let c2 = color[2].clamp(0.0, 1.0);
    let c3 = color[3].clamp(0.0, 1.0);
    if c3 <= 1e-4 && alpha_mode == 0 {
        return None;
    }

    let out_path = cache_dir.join(format!(
        "{}_m{}b{}a{}_{:02x}{:02x}{:02x}{:02x}.png",
        mat_guid,
        layer_idx,
        blend_mode,
        alpha_mode,
        (c0 * 255.0).round() as u8,
        (c1 * 255.0).round() as u8,
        (c2 * 255.0).round() as u8,
        (c3 * 255.0).round() as u8,
    ));
    if out_path.is_file() {
        return Some(out_path.to_string_lossy().replace('\\', "/"));
    }

    let mut out = crate::texture::open_dynamic_image(base_tex_path)
        .ok()?
        .to_rgba8();
    let (w, h) = out.dimensions();

    let layer_img = if has_layer_tex {
        let raw = crate::texture::open_dynamic_image(layer_tex_path).ok()?;
        if raw.dimensions() != (w, h) {
            Some(
                raw.resize_exact(w, h, image::imageops::FilterType::Triangle)
                    .to_rgba8(),
            )
        } else {
            Some(raw.to_rgba8())
        }
    } else {
        None
    };

    let mask_img = if has_mask_tex {
        let raw = crate::texture::open_dynamic_image(mask_tex_path).ok()?;
        if raw.dimensions() != (w, h) {
            Some(
                raw.resize_exact(w, h, image::imageops::FilterType::Triangle)
                    .to_rgba8(),
            )
        } else {
            Some(raw.to_rgba8())
        }
    } else {
        None
    };

    let inv255 = 1.0 / 255.0;
    for y in 0..h {
        for x in 0..w {
            let p = out.get_pixel_mut(x, y);
            let br = p[0] as f32 * inv255;
            let bg = p[1] as f32 * inv255;
            let bb = p[2] as f32 * inv255;
            let ba = p[3] as f32 * inv255;

            let (tr, tg, tb, ta) = if let Some(ref li) = layer_img {
                let lp = li.get_pixel(x, y);
                (
                    lp[0] as f32 * inv255,
                    lp[1] as f32 * inv255,
                    lp[2] as f32 * inv255,
                    lp[3] as f32 * inv255,
                )
            } else {
                (1.0, 1.0, 1.0, 1.0)
            };

            let mask_r = if let Some(ref mi) = mask_img {
                mi.get_pixel(x, y)[0] as f32 * inv255
            } else {
                1.0
            };

            let lr = tr * c0;
            let lg = tg * c1;
            let lb = tb * c2;
            let a = (ta * c3 * mask_r).clamp(0.0, 1.0);

            if a > 0.0 {
                let (nr, ng, nb) = match blend_mode {
                    1 => (
                        (br + lr * a).clamp(0.0, 1.0),
                        (bg + lg * a).clamp(0.0, 1.0),
                        (bb + lb * a).clamp(0.0, 1.0),
                    ), // Add
                    2 => (
                        br + (1.0 - (1.0 - br) * (1.0 - lr) - br) * a,
                        bg + (1.0 - (1.0 - bg) * (1.0 - lg) - bg) * a,
                        bb + (1.0 - (1.0 - bb) * (1.0 - lb) - bb) * a,
                    ), // Screen
                    3 => (
                        br + (br * lr - br) * a,
                        bg + (bg * lg - bg) * a,
                        bb + (bb * lb - bb) * a,
                    ), // Multiply
                    _ => (
                        br + (lr - br) * a,
                        bg + (lg - bg) * a,
                        bb + (lb - bb) * a,
                    ), // Normal
                };
                p[0] = (nr * 255.0).round().clamp(0.0, 255.0) as u8;
                p[1] = (ng * 255.0).round().clamp(0.0, 255.0) as u8;
                p[2] = (nb * 255.0).round().clamp(0.0, 255.0) as u8;
            }

            if alpha_mode != 0 {
                let na = match alpha_mode {
                    1 => a,
                    2 => (ba * a).clamp(0.0, 1.0),
                    3 => (ba + a).clamp(0.0, 1.0),
                    4 => (ba - a).clamp(0.0, 1.0),
                    _ => ba,
                };
                p[3] = (na * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    out.save(&out_path).ok()?;
    Some(out_path.to_string_lossy().replace('\\', "/"))
}

fn normalize_unity_material(
    raw: &UnityMaterialRaw,
    mat_asset_path: &str,
    extracted_paths: &HashMap<String, PathBuf>,
    cache_dir: &Path,
) -> ExternalMaterial {
    let family = detect_shader_family(raw, mat_asset_path);
    let flt = |k: &str, def: f32| raw.floats.get(k).copied().unwrap_or(def);
    let col = |k: &str, def: [f32; 4]| raw.colors.get(k).copied().unwrap_or(def);

    let mut base_color = col("_Color", col("_BaseColor", [1.0, 1.0, 1.0, 1.0]));
    for c in &mut base_color {
        *c = c.clamp(0.0, 1.0);
    }

    let mut base_tex_path = resolve_mat_texture_path(
        raw,
        &["_MainTex", "_BaseMap", "_BaseColorMap"],
        extracted_paths,
        cache_dir,
    );

    // Composite lilToon 2nd and 3rd main color layers (`_Main2ndTex`, `_Main3rdTex`) into base texture
    if family == "liltoon" && !base_tex_path.is_empty() {
        if flt("_UseMain2ndTex", 0.0) > 0.5 {
            let tex2 = resolve_mat_texture_path(raw, &["_Main2ndTex"], extracted_paths, cache_dir);
            let mask2 =
                resolve_mat_texture_path(raw, &["_Main2ndBlendMask"], extracted_paths, cache_dir);
            let col2 = col("_Color2nd", [1.0, 1.0, 1.0, 1.0]);
            let bm2 = flt("_Main2ndTexBlendMode", 0.0).round() as i32;
            let am2 = flt("_Main2ndTexAlphaMode", 0.0).round() as i32;
            if let Some(composited) = composite_main_layer_png(
                &base_tex_path,
                &tex2,
                &mask2,
                col2,
                bm2,
                am2,
                &raw.guid,
                2,
                cache_dir,
            ) {
                base_tex_path = composited;
            }
        }
        if flt("_UseMain3rdTex", 0.0) > 0.5 {
            let tex3 = resolve_mat_texture_path(raw, &["_Main3rdTex"], extracted_paths, cache_dir);
            let mask3 =
                resolve_mat_texture_path(raw, &["_Main3rdBlendMask"], extracted_paths, cache_dir);
            let col3 = col("_Color3rd", [1.0, 1.0, 1.0, 1.0]);
            let bm3 = flt("_Main3rdTexBlendMode", 0.0).round() as i32;
            let am3 = flt("_Main3rdTexAlphaMode", 0.0).round() as i32;
            if let Some(composited) = composite_main_layer_png(
                &base_tex_path,
                &tex3,
                &mask3,
                col3,
                bm3,
                am3,
                &raw.guid,
                3,
                cache_dir,
            ) {
                base_tex_path = composited;
            }
        }
    }

    let queue = raw.custom_render_queue;
    let z_write_flt = flt("_ZWrite", 1.0);
    let src_blend = flt("_SrcBlend", 1.0) as i32;
    let dst_blend = flt("_DstBlend", 0.0) as i32;
    let transparent_mode = flt("_TransparentMode", 0.0) as i32;
    let alpha_mask_mode = flt("_AlphaMaskMode", 0.0).round() as i32;
    let cutoff = flt("_Cutoff", flt("_AlphaCutoff", 0.5)).clamp(0.0, 1.0);
    let kw_upper = raw.keywords.to_ascii_uppercase();

    // Composite lilToon `_AlphaMask` into base texture alpha if active
    let mut composited_alpha_mask = false;
    if alpha_mask_mode > 0 {
        let mask_path = resolve_mat_texture_path(raw, &["_AlphaMask", "_ClippingMask"], extracted_paths, cache_dir);
        if !mask_path.is_empty() && !base_tex_path.is_empty() {
            let am_scale = flt("_AlphaMaskScale", 1.0);
            let am_value = flt("_AlphaMaskValue", 0.0);
            if let Some(composited) = composite_alpha_mask_png(
                &base_tex_path,
                &mask_path,
                &raw.guid,
                alpha_mask_mode,
                am_scale,
                am_value,
                cache_dir,
            ) {
                base_tex_path = composited;
                composited_alpha_mask = true;
            }
        }
    }

    let has_alpha_blend_state =
        (src_blend == 5 || src_blend == 1) && (dst_blend == 10 || dst_blend == 1);
    let is_explicit_opaque_queue = queue >= 1000 && queue < 2400;
    let is_explicit_cutout_queue = queue >= 2400 && queue < 2900;
    let mtoon_blend_mode = (family == "mtoon")
        .then(|| raw.floats.get("_BlendMode").map(|v| v.round() as i32))
        .flatten();
    let (is_blend, is_mask) = match mtoon_blend_mode {
        // MToon `_BlendMode`: 0=Opaque (shader ignores `_Color.a`), 1=Cutout, 2=Transparent, 3=TransparentWithZWrite
        Some(0) => {
            base_color[3] = 1.0;
            (false, false)
        }
        Some(1) => (false, true),
        Some(2) | Some(3) => (true, false),
        _ => {
            let b = queue >= 2900
                || transparent_mode == 2
                || (src_blend == 5 && dst_blend == 10 && z_write_flt < 0.5)
                || (has_alpha_blend_state
                    && !is_explicit_opaque_queue
                    && (!is_explicit_cutout_queue || (!composited_alpha_mask && cutoff <= 0.01)))
                || base_color[3] < 0.999
                || kw_upper.contains("_ALPHABLEND_ON");
            let m = !b
                && ((queue >= 2400 && queue < 2900)
                    || transparent_mode == 1
                    || composited_alpha_mask
                    || kw_upper.contains("_ALPHATEST_ON"));
            (b, m)
        }
    };

    let alpha_mode = if is_blend {
        3
    } else if is_mask {
        2
    } else {
        1
    };
    let z_write = if is_blend { z_write_flt > 0.5 } else { true };
    let render_queue = if queue > 0 {
        queue
    } else if is_blend {
        3000
    } else if is_mask {
        2450
    } else {
        2000
    };

    // Cull: 0=Off (double-sided), 1=Front, 2=Back; anime assets often use Cull Off or thin geometry
    let cull_val = flt("_Cull", flt("_CullMode", 0.0));
    let double_sided = cull_val < 1.5;

    let mut tp = ToonMaterialParams::default();
    tp.name = raw.name.clone();
    tp.shader_family = family.to_string();
    tp.alpha_mode = alpha_mode;
    tp.alpha_cutoff = cutoff;
    tp.z_write = z_write;
    tp.render_queue = render_queue;
    tp.double_sided = double_sided;

    match family {
        "liltoon" => {
            tp.use_shadow = flt("_UseShadow", 1.0) > 0.5;
            tp.shadow_strength = flt("_ShadowStrength", 1.0).clamp(0.0, 1.0);
            let s1 = col("_ShadowColor", [0.85, 0.79, 0.82, 1.0]);
            tp.shadow_color = [s1[0].clamp(0.0, 1.0), s1[1].clamp(0.0, 1.0), s1[2].clamp(0.0, 1.0)];
            tp.shadow_border = flt("_ShadowBorder", 0.5).clamp(0.0, 1.0);
            tp.shadow_blur = flt("_ShadowBlur", 0.1).clamp(0.004, 1.0);

            let s2 = col("_Shadow2ndColor", [0.0, 0.0, 0.0, 0.0]);
            let s2_alpha = s2[3].clamp(0.0, 1.0);
            let s2_border = flt("_Shadow2ndBorder", 0.25).clamp(0.0, 1.0);
            tp.use_shadow_2nd = tp.use_shadow && s2_alpha > 0.01 && s2_border > 0.001;
            if tp.use_shadow_2nd {
                // lilToon multiplies/tints 2nd shadow over 1st shadow (`col_2nd = shadow1 * shadow2`),
                // so pre-combine s1 * lerp(1, s2.rgb, s2.a) for our 2-step ramp shader.
                let mix2 = |a: f32, b: f32| (a * (1.0 - s2_alpha + b.clamp(0.0, 1.0) * s2_alpha)).clamp(0.0, 1.0);
                tp.shadow_2nd_color = [
                    mix2(tp.shadow_color[0], s2[0]),
                    mix2(tp.shadow_color[1], s2[1]),
                    mix2(tp.shadow_color[2], s2[2]),
                ];
                tp.shadow_2nd_border = s2_border;
                tp.shadow_2nd_blur = flt("_Shadow2ndBlur", 0.1).clamp(0.004, 1.0);
            }
            tp.shadow_strength_mask =
                resolve_mat_texture_path(raw, &["_ShadowStrengthMask"], extracted_paths, cache_dir);

            if flt("_UseBumpMap", 1.0) > 0.5 {
                tp.normal_tex =
                    resolve_mat_texture_path(raw, &["_BumpMap", "_NormalMap"], extracted_paths, cache_dir);
                tp.normal_scale = flt("_BumpScale", 1.0).clamp(0.0, 4.0);
            }

            if flt("_UseEmission", 0.0) > 0.5 {
                let mut em_tex = resolve_mat_texture_path(
                    raw,
                    &["_EmissionMap", "_Emissive_Tex"],
                    extracted_paths,
                    cache_dir,
                );
                let em_mask = resolve_mat_texture_path(
                    raw,
                    &["_EmissionBlendMask"],
                    extracted_paths,
                    cache_dir,
                );
                if !em_mask.is_empty() {
                    if let Some(composited) =
                        composite_emission_mask_png(&em_tex, &em_mask, &raw.guid, cache_dir)
                    {
                        em_tex = composited;
                    }
                }
                tp.emission_tex = em_tex;
                let ec = col("_EmissionColor", [0.0, 0.0, 0.0, 1.0]);
                tp.emission_color = [ec[0].max(0.0), ec[1].max(0.0), ec[2].max(0.0)];
                tp.emission_strength = (flt("_EmissionBlend", 1.0) * ec[3].clamp(0.0, 1.0)).clamp(0.0, 4.0);
            }

            tp.use_rim = flt("_UseRim", 0.0) > 0.5;
            if tp.use_rim {
                let rc = col("_RimColor", [1.0, 1.0, 1.0, 1.0]);
                tp.rim_color = [rc[0].clamp(0.0, 1.0), rc[1].clamp(0.0, 1.0), rc[2].clamp(0.0, 1.0)];
                tp.rim_border = flt("_RimBorder", 0.5).clamp(0.0, 1.0);
                tp.rim_blur = flt("_RimBlur", 0.1).clamp(0.02, 1.0);
                tp.rim_fresnel_power = flt("_RimFresnelPower", 3.0).clamp(0.5, 32.0);
                tp.rim_strength = (rc[3].clamp(0.0, 1.0) * 0.30).clamp(0.0, 0.65);
                tp.rim_color_tex =
                    resolve_mat_texture_path(raw, &["_RimColorTex"], extracted_paths, cache_dir);
            } else {
                tp.rim_strength = 0.0;
            }

            tp.use_backlight = flt("_UseBacklight", 0.0) > 0.5;
            if tp.use_backlight {
                let bc = col("_BacklightColor", [0.85, 0.80, 0.72, 1.0]);
                tp.backlight_color = [bc[0].clamp(0.0, 1.0), bc[1].clamp(0.0, 1.0), bc[2].clamp(0.0, 1.0)];
                tp.backlight_border = flt("_BacklightBorder", 0.35).clamp(0.0, 1.0);
                tp.backlight_blur = flt("_BacklightBlur", 0.15).clamp(0.02, 1.0);
                tp.backlight_strength = (bc[3].clamp(0.0, 1.0) * 0.25).clamp(0.0, 0.6);
            }

            if flt("_UseMatCap", 0.0) > 0.5 {
                let mc_tex = resolve_mat_texture_path(raw, &["_MatCapTex"], extracted_paths, cache_dir);
                if !mc_tex.is_empty() {
                    let mc_col = col("_MatCapColor", [1.0, 1.0, 1.0, 1.0]);
                    tp.matcap_tex = mc_tex;
                    tp.matcap_color = [mc_col[0].clamp(0.0, 1.0), mc_col[1].clamp(0.0, 1.0), mc_col[2].clamp(0.0, 1.0)];
                    tp.matcap_blend = (flt("_MatCapBlend", 1.0) * mc_col[3].clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    tp.matcap_blend_mode = match flt("_MatCapBlendMode", 0.0).round() as i32 {
                        0 => 1, // Normal
                        1 => 2, // Add
                        2 => 3, // Screen
                        3 => 4, // Multiply
                        _ => 1,
                    };
                }
            }

            let ow = flt("_OutlineWidth", 0.05);
            let oc = col("_OutlineColor", [0.6, 0.5, 0.5, 1.0]);
            tp.use_outline = ow > 0.0005 && !is_blend;
            tp.outline_color = [oc[0].clamp(0.0, 1.0), oc[1].clamp(0.0, 1.0), oc[2].clamp(0.0, 1.0)];
            tp.outline_alpha = if tp.use_outline { oc[3].clamp(0.0, 1.0) } else { 0.0 };
            // lilToon default _OutlineWidth is ~0.05..0.08 -> map ~0.06 to relative scale 1.0
            tp.outline_width = if tp.use_outline {
                (ow / 0.06).clamp(0.25, 2.2)
            } else {
                0.0
            };
            tp.outline_width_mask =
                resolve_mat_texture_path(raw, &["_OutlineWidthMask"], extracted_paths, cache_dir);

            tp.as_unlit = flt("_AsUnlit", 0.0).clamp(0.0, 1.0);
            tp.light_min_limit = flt("_LightMinLimit", 0.05).clamp(0.0, 1.0);
            tp.light_max_limit = flt("_LightMaxLimit", 1.0).clamp(0.05, 4.0);
            tp.monochrome_lighting = flt("_MonochromeLighting", 0.0).clamp(0.0, 1.0);
        }
        "poiyomi" => {
            tp.use_shadow = true;
            let st = col("_ShadowTint", col("_ShadowColor", [0.85, 0.79, 0.82, 1.0]));
            tp.shadow_color = [st[0].clamp(0.0, 1.0), st[1].clamp(0.0, 1.0), st[2].clamp(0.0, 1.0)];
            tp.shadow_border = flt("_ShadowBorder", 0.45).clamp(0.0, 1.0);
            tp.shadow_blur = flt("_ShadowBlur", 0.14).clamp(0.004, 1.0);
            tp.shadow_strength_mask = resolve_mat_texture_path(
                raw,
                &["_LightingShadowMask", "_ShadowStrengthMask"],
                extracted_paths,
                cache_dir,
            );
            tp.normal_tex = resolve_mat_texture_path(raw, &["_BumpMap", "_NormalMap"], extracted_paths, cache_dir);
            tp.normal_scale = flt("_BumpScale", 1.0).clamp(0.0, 4.0);
            let em_str = flt("_EmissionStrength", flt("_MainEmissionStrength", 0.0));
            if em_str > 0.001 || flt("_EnableEmission", 0.0) > 0.5 {
                tp.emission_tex = resolve_mat_texture_path(raw, &["_EmissionMap"], extracted_paths, cache_dir);
                let ec = col("_EmissionColor", [1.0, 1.0, 1.0, 1.0]);
                tp.emission_color = [ec[0].max(0.0), ec[1].max(0.0), ec[2].max(0.0)];
                tp.emission_strength = em_str.max(0.1).clamp(0.0, 4.0);
            }
            tp.use_rim = flt("_EnableRimLighting", flt("_UseRim", 0.0)) > 0.5;
            if tp.use_rim {
                let rc = col("_RimColor", [1.0, 0.96, 0.95, 1.0]);
                tp.rim_color = [rc[0].clamp(0.0, 1.0), rc[1].clamp(0.0, 1.0), rc[2].clamp(0.0, 1.0)];
                tp.rim_strength = (flt("_RimBrighten", 0.25)).clamp(0.0, 0.5);
            } else {
                tp.rim_strength = 0.0;
            }
            let ow = flt("_LineWidth", flt("_OutlineWidth", 0.0));
            let oc = col("_LineColor", col("_OutlineColor", [0.25, 0.20, 0.22, 1.0]));
            tp.use_outline = ow > 0.0005 && !is_blend;
            tp.outline_color = [oc[0].clamp(0.0, 1.0), oc[1].clamp(0.0, 1.0), oc[2].clamp(0.0, 1.0)];
            tp.outline_alpha = if tp.use_outline { oc[3].clamp(0.0, 1.0) } else { 0.0 };
            tp.outline_width = if tp.use_outline {
                (ow / 0.1).clamp(0.25, 2.2)
            } else {
                0.0
            };
            tp.outline_width_mask = resolve_mat_texture_path(
                raw,
                &["_OutlineMask", "_OutlineWidthMask"],
                extracted_paths,
                cache_dir,
            );
        }
        "mtoon" => {
            let sc = col("_ShadeColor", [0.85, 0.79, 0.82, 1.0]);
            tp.shadow_color = [sc[0].clamp(0.0, 1.0), sc[1].clamp(0.0, 1.0), sc[2].clamp(0.0, 1.0)];
            let shift = flt("_ShadeShift", 0.0).clamp(-1.0, 1.0);
            let toony = flt("_ShadeToony", 0.9).clamp(0.0, 1.0);
            tp.shadow_border = (0.5 - shift * 0.5).clamp(0.05, 0.95);
            tp.shadow_blur = ((1.0 - toony) * 0.6 + 0.04).clamp(0.02, 0.75);
            tp.normal_tex = resolve_mat_texture_path(raw, &["_BumpMap"], extracted_paths, cache_dir);
            tp.normal_scale = flt("_BumpScale", 1.0);
            tp.emission_tex = resolve_mat_texture_path(raw, &["_EmissionMap"], extracted_paths, cache_dir);
            let ec = col("_EmissionColor", [0.0, 0.0, 0.0, 1.0]);
            tp.emission_color = [ec[0].max(0.0), ec[1].max(0.0), ec[2].max(0.0)];
            let rc = col("_RimColor", [0.0, 0.0, 0.0, 1.0]);
            tp.rim_color = [rc[0].clamp(0.0, 1.0), rc[1].clamp(0.0, 1.0), rc[2].clamp(0.0, 1.0)];
            tp.use_rim = tp.rim_color[0].max(tp.rim_color[1]).max(tp.rim_color[2]) > 0.01;
            tp.rim_strength = if tp.use_rim { 0.35 } else { 0.0 };
            tp.rim_fresnel_power = flt("_RimFresnelPower", 1.0).clamp(0.5, 32.0);
            let mc = resolve_mat_texture_path(raw, &["_SphereAdd"], extracted_paths, cache_dir);
            if !mc.is_empty() {
                tp.matcap_tex = mc;
                tp.matcap_blend_mode = 2;
                tp.matcap_blend = 1.0;
            }
            let ow = flt("_OutlineWidth", 0.0);
            tp.use_outline = ow > 0.0005 && flt("_OutlineWidthMode", 1.0) > 0.5 && !is_blend;
            let oc = col("_OutlineColor", [0.22, 0.17, 0.19, 1.0]);
            tp.outline_color = [oc[0].clamp(0.0, 1.0), oc[1].clamp(0.0, 1.0), oc[2].clamp(0.0, 1.0)];
            tp.outline_alpha = if tp.use_outline { oc[3].clamp(0.0, 1.0) } else { 0.0 };
            tp.outline_width = if tp.use_outline {
                (ow * 1.5).clamp(0.05, 2.2)
            } else {
                0.0
            };
            tp.outline_width_mask = resolve_mat_texture_path(
                raw,
                &["_OutlineWidthTexture", "_OutlineWidthMask"],
                extracted_paths,
                cache_dir,
            );
        }
        "uts" => {
            let s1 = col("_1st_ShadeColor", [0.85, 0.79, 0.82, 1.0]);
            tp.shadow_color = [s1[0].clamp(0.0, 1.0), s1[1].clamp(0.0, 1.0), s1[2].clamp(0.0, 1.0)];
            tp.shadow_border = flt("_BaseColor_Step", 0.5).clamp(0.0, 1.0);
            tp.shadow_blur = flt("_BaseShade_Feather", 0.05).clamp(0.004, 1.0);
            let s2 = col("_2nd_ShadeColor", [0.75, 0.70, 0.74, 1.0]);
            tp.use_shadow_2nd = true;
            tp.shadow_2nd_color = [s2[0].clamp(0.0, 1.0), s2[1].clamp(0.0, 1.0), s2[2].clamp(0.0, 1.0)];
            tp.shadow_2nd_border = flt("_ShadeColor_Step", 0.25).clamp(0.0, 1.0);
            tp.shadow_2nd_blur = flt("_1st2nd_Shades_Feather", 0.05).clamp(0.004, 1.0);
            tp.normal_tex = resolve_mat_texture_path(raw, &["_NormalMap", "_BumpMap"], extracted_paths, cache_dir);
            tp.emission_tex = resolve_mat_texture_path(raw, &["_Emissive_Tex", "_EmissionMap"], extracted_paths, cache_dir);
            tp.use_rim = flt("_RimLight", 0.0) > 0.5;
            tp.rim_strength = if tp.use_rim { 0.2 } else { 0.0 };
            let ow = flt("_Outline_Width", 0.0);
            let oc = col("_Outline_Color", [0.22, 0.17, 0.19, 1.0]);
            tp.use_outline = ow > 0.0005 && !is_blend;
            tp.outline_color = [oc[0].clamp(0.0, 1.0), oc[1].clamp(0.0, 1.0), oc[2].clamp(0.0, 1.0)];
            tp.outline_alpha = if tp.use_outline { oc[3].clamp(0.0, 1.0) } else { 0.0 };
            tp.outline_width = if tp.use_outline {
                (ow / 0.5).clamp(0.25, 2.2)
            } else {
                0.0
            };
        }
        _ => {
            tp.normal_tex = resolve_mat_texture_path(raw, &["_BumpMap", "_NormalMap"], extracted_paths, cache_dir);
            tp.normal_scale = flt("_BumpScale", 1.0);
            tp.emission_tex = resolve_mat_texture_path(raw, &["_EmissionMap"], extracted_paths, cache_dir);
            let ec = col("_EmissionColor", [0.0, 0.0, 0.0, 1.0]);
            tp.emission_color = [ec[0].max(0.0), ec[1].max(0.0), ec[2].max(0.0)];
            tp.use_rim = false;
            tp.rim_strength = 0.0;
        }
    }

    ExternalMaterial {
        name: raw.name.clone(),
        base_color,
        base_tex_path,
        alpha_mode,
        alpha_cutoff: cutoff,
        z_write,
        render_queue,
        double_sided,
        toon: tp,
    }
}

// ============================================================================
// FBX fileID Resolution + Prefab Modifications + VRCAvatarDescriptor
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn build_fbx_options_from_package(
    summary: &FbxSceneSummary,
    index: &PackageIndex,
    fbx_guid: &str,
    fbx_meta: &FbxMetaInfo,
    prefab_docs_chain: &[(String, Vec<UnityDocument>)],
    ma_plan: &ModularAvatarPlan,
    parsed_mats: &HashMap<String, UnityMaterialRaw>,
    extracted_paths: &HashMap<String, PathBuf>,
    cache_dir: &Path,
    display_name: &str,
) -> Result<(FbxLoadOptions, ParsedVrcMenuPlan, HashMap<String, usize>, FbxSceneSummary)> {
    // 1. Build Unity fileID -> FBX node name table
    let fid_to_node = build_fbx_file_id_table(summary, fbx_meta);

    // 2. Build normalized ExternalMaterial table & GUID -> index map
    let mut external_materials: Vec<ExternalMaterial> = Vec::new();
    let mut mat_guid_to_ext_idx: HashMap<String, usize> = HashMap::new();
    let mut ensure_mat = |mat_guid: &str| -> Option<usize> {
        if let Some(&idx) = mat_guid_to_ext_idx.get(mat_guid) {
            return Some(idx);
        }
        let raw = parsed_mats.get(mat_guid)?;
        let mat_path = index
            .guid_to_path
            .get(mat_guid)
            .map(|s| s.as_str())
            .unwrap_or("");
        let ext = normalize_unity_material(raw, mat_path, extracted_paths, cache_dir);
        let idx = external_materials.len();
        external_materials.push(ext);
        mat_guid_to_ext_idx.insert(mat_guid.to_string(), idx);
        Some(idx)
    };

    // Map `.fbx.meta` externalObjects (FBX material name -> ExternalMaterial index)
    let mut material_name_to_external: HashMap<String, usize> = HashMap::new();
    for (fbx_mat_name, mat_guid) in &fbx_meta.external_materials {
        if let Some(ext_idx) = ensure_mat(mat_guid) {
            material_name_to_external.insert(fbx_mat_name.clone(), ext_idx);
        }
    }

    // 3. Apply Prefab Variant chain (base -> derived)
    let mut node_active: HashMap<String, bool> = HashMap::new();
    let mut node_slot_materials: HashMap<String, HashMap<usize, usize>> = HashMap::new();
    let mut blendshape_overrides: HashMap<String, HashMap<usize, f32>> = HashMap::new();
    let mut local_fid_to_fbx_node: HashMap<i64, String> = HashMap::new();
    let mut vrc_hints = VrcAvatarHints::default();
    let mut humanoid_overrides = fbx_meta.humanoid_bones.clone();

    let fbx_mesh_node_names: HashSet<String> = summary
        .nodes
        .iter()
        .filter(|n| n.mesh_index.is_some())
        .map(|n| n.name.clone())
        .collect();

    for (_prefab_guid, docs) in prefab_docs_chain {
        // First map stripped docs & local GameObjects in this prefab
        let mut go_names: HashMap<i64, String> = HashMap::new();
        let mut go_active: HashMap<i64, bool> = HashMap::new();
        let mut tr_to_go: HashMap<i64, i64> = HashMap::new();

        for doc in docs {
            if doc.stripped {
                if let Some(cso) = doc
                    .body
                    .get("m_CorrespondingSourceObject")
                    .and_then(YamlValue::as_unity_ref)
                {
                    if cso.guid.as_deref() == Some(fbx_guid) {
                        if let Some(node_name) = fid_to_node.get(&cso.file_id) {
                            local_fid_to_fbx_node.insert(doc.file_id, node_name.clone());
                        }
                    } else if let Some(prev) = local_fid_to_fbx_node.get(&cso.file_id).cloned() {
                        local_fid_to_fbx_node.insert(doc.file_id, prev);
                    }
                }
                continue;
            }
            match doc.class_id {
                1 => {
                    if let Some(n) = doc.body.get_str("m_Name") {
                        go_names.insert(doc.file_id, n.to_string());
                    }
                    if let Some(act) = doc.body.get_bool("m_IsActive") {
                        go_active.insert(doc.file_id, act);
                    }
                }
                4 => {
                    if let Some(gref) = doc.body.get("m_GameObject").and_then(YamlValue::as_unity_ref)
                    {
                        tr_to_go.insert(doc.file_id, gref.file_id);
                    }
                }
                _ => {}
            }
        }

        let resolve_local_ref = |fid: i64| -> Option<String> {
            if let Some(n) = local_fid_to_fbx_node.get(&fid) {
                return Some(n.clone());
            }
            if let Some(n) = go_names.get(&fid) {
                return Some(n.clone());
            }
            if let Some(&go_id) = tr_to_go.get(&fid) {
                if let Some(n) = local_fid_to_fbx_node.get(&go_id).or_else(|| go_names.get(&go_id)) {
                    return Some(n.clone());
                }
            }
            None
        };

        // Process PrefabInstance modifications (class 1001)
        for doc in docs {
            if doc.class_id == 1001 {
                let Some(mods) = doc
                    .body
                    .get("m_Modification")
                    .and_then(|m| m.get("m_Modifications"))
                    .and_then(YamlValue::as_seq)
                else {
                    continue;
                };
                for m in mods {
                    let Some(tgt) = m.get("target").and_then(YamlValue::as_unity_ref) else {
                        continue;
                    };
                    let node_name = if tgt.guid.as_deref() == Some(fbx_guid) {
                        fid_to_node.get(&tgt.file_id).cloned()
                    } else {
                        local_fid_to_fbx_node.get(&tgt.file_id).cloned()
                    };
                    let Some(node_name) = node_name else {
                        continue;
                    };
                    if node_name == "<ROOT>" {
                        continue;
                    }
                    let prop = m.get_str("propertyPath").unwrap_or("");
                    if prop == "m_IsActive" {
                        if let Some(act) = m.get_bool("value") {
                            node_active.insert(node_name, act);
                        }
                    } else if let Some(slot) = parse_array_index(prop, "m_Materials.Array.data[") {
                        if let Some(oref) = m.get("objectReference").and_then(YamlValue::as_unity_ref) {
                            if let Some(ref mg) = oref.guid {
                                if let Some(ext_idx) = ensure_mat(mg) {
                                    node_slot_materials
                                        .entry(node_name)
                                        .or_default()
                                        .insert(slot, ext_idx);
                                }
                            }
                        }
                    } else if let Some(bs_idx) =
                        parse_array_index(prop, "m_BlendShapeWeights.Array.data[")
                    {
                        if let Some(w_pct) = m.get_f32("value") {
                            let w = (w_pct / 100.0).clamp(0.0, 1.0);
                            blendshape_overrides
                                .entry(node_name)
                                .or_default()
                                .insert(bs_idx, w);
                        }
                    }
                }
            }
        }

        // Process unpacked SkinnedMeshRenderer / MeshRenderer (class 137 / 23)
        for doc in docs {
            if doc.stripped || (doc.class_id != 137 && doc.class_id != 23) {
                continue;
            }
            let mesh_ref = doc.body.get("m_Mesh").and_then(YamlValue::as_unity_ref);
            let go_id = doc
                .body
                .get("m_GameObject")
                .and_then(YamlValue::as_unity_ref)
                .map(|r| r.file_id)
                .unwrap_or(0);
            let target_node = mesh_ref
                .as_ref()
                .filter(|r| r.guid.as_deref() == Some(fbx_guid))
                .and_then(|r| fid_to_node.get(&r.file_id).cloned())
                .or_else(|| {
                    go_names
                        .get(&go_id)
                        .filter(|n| fbx_mesh_node_names.contains(*n))
                        .cloned()
                });
            let Some(node_name) = target_node else {
                continue;
            };
            if let Some(&act) = go_active.get(&go_id) {
                node_active.insert(node_name.clone(), act);
            }
            if let Some(mats) = doc.body.get("m_Materials").and_then(YamlValue::as_seq) {
                for (slot, item) in mats.iter().enumerate() {
                    if let Some(uref) = item.as_unity_ref() {
                        if let Some(ref mg) = uref.guid {
                            if let Some(ext_idx) = ensure_mat(mg) {
                                node_slot_materials
                                    .entry(node_name.clone())
                                    .or_default()
                                    .insert(slot, ext_idx);
                            }
                        }
                    }
                }
            }
            if let Some(bs_list) = doc.body.get("m_BlendShapeWeights").and_then(YamlValue::as_seq) {
                for (bs_idx, item) in bs_list.iter().enumerate() {
                    if let Some(w_pct) = item.as_f32() {
                        if w_pct.abs() > 1e-4 {
                            blendshape_overrides
                                .entry(node_name.clone())
                                .or_default()
                                .insert(bs_idx, (w_pct / 100.0).clamp(0.0, 1.0));
                        }
                    }
                }
            }
        }

        // Process VRCAvatarDescriptor (MonoBehaviour class 114 with ViewPosition & VisemeBlendShapes)
        for doc in docs {
            if doc.stripped || doc.class_id != 114 {
                continue;
            }
            if doc.body.get("ViewPosition").is_none() || doc.body.get("VisemeBlendShapes").is_none()
            {
                continue;
            }
            if let Some(vp) = doc.body.get("ViewPosition").and_then(YamlValue::as_vec3) {
                vrc_hints.view_position = Some(vp);
            }
            if let Some(vmesh_ref) = doc
                .body
                .get("VisemeSkinnedMesh")
                .and_then(YamlValue::as_unity_ref)
            {
                if let Some(n) = resolve_local_ref(vmesh_ref.file_id) {
                    vrc_hints.viseme_mesh = Some(n);
                }
            }
            if let Some(seq) = doc.body.get("VisemeBlendShapes").and_then(YamlValue::as_seq) {
                vrc_hints.viseme_names = seq
                    .iter()
                    .map(|v| v.as_str().unwrap_or("").to_string())
                    .collect();
            }
            if let Some(eyes) = doc.body.get("customEyeLookSettings") {
                if let Some(emesh) = eyes.get("eyelidsSkinnedMesh").and_then(YamlValue::as_unity_ref) {
                    if let Some(n) = resolve_local_ref(emesh.file_id) {
                        vrc_hints.eyelids_mesh = Some(n);
                    }
                }
                if let Some(hex_str) = eyes.get_str("eyelidsBlendshapes") {
                    if let Some(indices) = decode_unity_hex_i32_array(hex_str) {
                        if let Some(&blink_idx) = indices.first() {
                            if blink_idx >= 0 {
                                vrc_hints.blink_blendshape_index = Some(blink_idx as usize);
                            }
                        }
                    }
                }
                if let Some(le) = eyes.get("leftEye").and_then(YamlValue::as_unity_ref) {
                    if let Some(bone_name) = resolve_local_ref(le.file_id) {
                        humanoid_overrides
                            .entry(bone_name)
                            .or_insert_with(|| "LeftEye".to_string());
                    }
                }
                if let Some(re) = eyes.get("rightEye").and_then(YamlValue::as_unity_ref) {
                    if let Some(bone_name) = resolve_local_ref(re.file_id) {
                        humanoid_overrides
                            .entry(bone_name)
                            .or_insert_with(|| "RightEye".to_string());
                    }
                }
            }
        }
    }

    // Apply Modular Avatar static defaults (`PlatformFilter`, `ReplaceObject`, `ObjectToggle`,
    // `ShapeChanger`, `MaterialSetter`, `MaterialSwap`, `ScaleAdjuster`, `BlendshapeSync`)
    let mut ma_hidden_go_fids: HashSet<i64> = HashSet::new();
    for &gid in &ma_plan.excluded_go_fids {
        ma_hidden_go_fids.insert(gid);
    }
    for n in &ma_plan.excluded_node_names {
        node_active.insert(n.clone(), false);
    }
    for (&gid, &act) in &ma_plan.static_go_active {
        if !act {
            ma_hidden_go_fids.insert(gid);
        }
    }
    for (name, &act) in &ma_plan.static_node_active {
        node_active.insert(name.clone(), act);
    }

    // Apply static MaterialSetter & MaterialSwap overrides
    for ((node_name, slot), mat_guid) in &ma_plan.static_material_sets {
        if let Some(ext_idx) = ensure_mat(mat_guid) {
            node_slot_materials
                .entry(node_name.clone())
                .or_default()
                .insert(*slot, ext_idx);
        }
    }
    for (root_go_opt, from_guid, to_guid) in &ma_plan.static_material_swaps {
        let Some(to_idx) = ensure_mat(to_guid) else {
            continue;
        };
        let allowed_gos: Option<HashSet<i64>> = root_go_opt.map(|rg| {
            ma_plan
                .go_subtree_fids
                .get(&rg)
                .cloned()
                .unwrap_or_else(|| vec![rg])
                .into_iter()
                .collect()
        });
        for (&rg, slots) in &ma_plan.renderer_slot_mat_guids {
            if let Some(ref allowed) = allowed_gos {
                if !allowed.contains(&rg) {
                    continue;
                }
            }
            let Some(node_name) = ma_plan.go_names.get(&rg) else {
                continue;
            };
            for (slot_idx, slot_guid_opt) in slots.iter().enumerate() {
                if slot_guid_opt.as_deref() == Some(from_guid.as_str()) {
                    node_slot_materials
                        .entry(node_name.clone())
                        .or_default()
                        .insert(slot_idx, to_idx);
                }
            }
        }
    }

    let mut inactive_nodes: HashSet<String> = node_active
        .into_iter()
        .filter_map(|(n, active)| (!active).then_some(n))
        .collect();

    let mut menu_plan = parse_vrc_menu_plan(
        prefab_docs_chain,
        &index.guid_to_path,
        &index.guid_to_text,
        &inactive_nodes,
        &blendshape_overrides,
        ma_plan.present.then_some(ma_plan),
    );

    // Apply VRC toggle default-state visibility (e.g. `kaguya aburaage` defaults to 0 with its OFF
    // clip hiding `aburaage_open`, while `keep_inactive_nodes` keeps it toggleable in the menu).
    for ctrl in &menu_plan.controls {
        if ctrl.kind != "toggle" {
            continue;
        }
        let default_on = ctrl.default_value > 0.5;
        for (node_name, on_vis, off_vis) in &ctrl.node_ops {
            let def_vis = if default_on { *on_vis } else { *off_vis };
            if !def_vis {
                inactive_nodes.insert(node_name.clone());
                if *on_vis || *off_vis {
                    menu_plan.keep_inactive_nodes.insert(node_name.clone());
                }
            }
        }
    }

    // Pre-register every alternate swap material referenced by menu controls / MA in deterministic order
    // so its runtime `material_id` is stable across launches for lock-free runtime swapping.
    let mut extra_mat_list: Vec<&String> = menu_plan
        .material_guids
        .iter()
        .chain(ma_plan.extra_material_guids.iter())
        .collect();
    extra_mat_list.sort();
    extra_mat_list.dedup();
    for mg in extra_mat_list {
        let _ = ensure_mat(mg);
    }

    // Build static blendshape_name_overrides from MA ShapeChanger + BlendshapeSync propagation
    let mut blendshape_name_overrides = ma_plan.static_shape_values.clone();
    propagate_static_blendshape_syncs(&ma_plan.blendshape_syncs, &mut blendshape_name_overrides);

    let mut bone_scale_adjusters: HashMap<String, [f32; 3]> = HashMap::new();
    for (_, bname, scale) in &ma_plan.scale_adjusters {
        if !bname.is_empty() {
            bone_scale_adjusters.insert(bname.clone(), *scale);
        }
    }

    let (extra_meshes, extra_bones, ext_fbx_fid_to_node_idx) = collect_fbx_prefab_prop_meshes(
        summary,
        index,
        fbx_guid,
        &fid_to_node,
        prefab_docs_chain,
        ma_plan,
        &humanoid_overrides,
        &ma_hidden_go_fids,
        &inactive_nodes,
        &menu_plan.keep_inactive_nodes,
        &extracted_paths,
        &mut ensure_mat,
    );

    let augmented_summary = if extra_bones.is_empty() {
        summary.clone()
    } else {
        let mut nodes = summary.nodes.clone();
        for eb in &extra_bones {
            let idx = nodes.len();
            nodes.push(FbxNodeSummary {
                index: idx,
                name: eb.name.clone(),
                parent: (eb.parent_node_index < idx).then_some(eb.parent_node_index),
                mesh_index: None,
                is_root: false,
                node_to_world: eb.node_to_world,
            });
        }
        FbxSceneSummary { nodes }
    };

    let extensions_override = build_vrc_physics_and_constraints_with_ext(
        &augmented_summary,
        prefab_docs_chain,
        fbx_guid,
        &fid_to_node,
        &ext_fbx_fid_to_node_idx,
    );

    let has_hints = vrc_hints.view_position.is_some()
        || !vrc_hints.viseme_names.is_empty()
        || vrc_hints.blink_blendshape_index.is_some();

    let opts = FbxLoadOptions {
        humanoid_bone_overrides: humanoid_overrides,
        inactive_nodes,
        keep_inactive_nodes: menu_plan.keep_inactive_nodes.clone(),
        blendshape_overrides,
        blendshape_name_overrides,
        bone_scale_adjusters,
        static_mesh_cuts: ma_plan.static_mesh_cuts.clone(),
        dynamic_mesh_cuts: ma_plan.dynamic_mesh_cuts.clone(),
        extracted_asset_paths: extracted_paths.clone(),
        toon_material_overrides: None,
        external_materials,
        material_name_to_external,
        node_slot_materials,
        vrc_avatar_hints: has_hints.then_some(vrc_hints),
        model_name_override: Some(display_name.to_string()),
        extensions_override,
        extra_meshes,
        extra_bones,
    };

    Ok((opts, menu_plan, mat_guid_to_ext_idx, augmented_summary))
}

fn propagate_static_blendshape_syncs(
    syncs: &[super::modular_avatar::MaBlendshapeSyncBinding],
    overrides: &mut HashMap<String, HashMap<String, f32>>,
) {
    if syncs.is_empty() || overrides.is_empty() {
        return;
    }
    for _pass in 0..4 {
        let mut additions: Vec<(String, String, f32)> = Vec::new();
        for b in syncs {
            let src_node = b.src_ref.reference_path.rsplit('/').next().unwrap_or("");
            if let Some(src_map) = overrides.get(src_node) {
                if let Some(&src_w) = src_map.get(&b.src_shape) {
                    let mapped = b.eval_weight_0_1(src_w);
                    let already = overrides
                        .get(&b.target_node_name)
                        .and_then(|m| m.get(&b.dst_shape))
                        .is_some();
                    if !already {
                        additions.push((b.target_node_name.clone(), b.dst_shape.clone(), mapped));
                    }
                }
            }
        }
        if additions.is_empty() {
            break;
        }
        for (node, shape, w) in additions {
            overrides.entry(node).or_default().insert(shape, w);
        }
    }
}

#[inline]
fn unity_vec3_to_rh_vec(v: [f32; 3]) -> Vec3 {
    Vec3::new(-v[0], v[1], v[2])
}

#[inline]
fn unity_quat_to_rh_quat(val: &YamlValue) -> Quat {
    let x = val.get_f32("x").unwrap_or(0.0);
    let y = val.get_f32("y").unwrap_or(0.0);
    let z = val.get_f32("z").unwrap_or(0.0);
    let w = val.get_f32("w").unwrap_or(1.0);
    let raw = Quat::from_xyzw(x, -y, -z, w);
    if raw.is_finite() && raw.length_squared() > 1e-8 {
        raw.normalize()
    } else {
        Quat::IDENTITY
    }
}

fn parse_transform_local_mat4(body: &YamlValue) -> Mat4 {
    let pos = body
        .get("m_LocalPosition")
        .and_then(YamlValue::as_vec3)
        .map(unity_vec3_to_rh_vec)
        .unwrap_or(Vec3::ZERO);
    let rot = body
        .get("m_LocalRotation")
        .map(unity_quat_to_rh_quat)
        .unwrap_or(Quat::IDENTITY);
    let scale = body
        .get("m_LocalScale")
        .and_then(YamlValue::as_vec3)
        .map(Vec3::from_array)
        .unwrap_or(Vec3::ONE);
    Mat4::from_scale_rotation_translation(scale, rot, pos)
}

/// Extract rigid bone-mounted prop `MeshFilter` meshes AND Modular Avatar `BoneProxy` / `MergeArmature`
/// outfit `SkinnedMeshRenderer` meshes (`.fbx` or Unity YAML `.asset`) for FBX-based prefabs.
#[allow(clippy::too_many_arguments)]
fn collect_fbx_prefab_prop_meshes<F>(
    summary: &FbxSceneSummary,
    index: &PackageIndex,
    primary_fbx_guid: &str,
    fid_to_node: &HashMap<i64, String>,
    prefab_docs_chain: &[(String, Vec<UnityDocument>)],
    ma_plan: &ModularAvatarPlan,
    humanoid_overrides: &HashMap<String, String>,
    ma_hidden_go_fids: &HashSet<i64>,
    inactive_nodes: &HashSet<String>,
    keep_inactive_nodes: &HashSet<String>,
    extracted_paths: &HashMap<String, PathBuf>,
    ensure_mat: &mut F,
) -> (Vec<ExtraMeshInput>, Vec<ExtraBoneInput>, HashMap<(String, i64), usize>)
where
    F: FnMut(&str) -> Option<usize>,
{
    let node_name_to_idx: HashMap<&str, usize> = summary
        .nodes
        .iter()
        .map(|n| (n.name.as_str(), n.index))
        .collect();
    let norm_name_to_idx: HashMap<String, usize> = summary
        .nodes
        .iter()
        .filter(|n| !n.is_root)
        .map(|n| (normalize_ma_bone_name(&n.name), n.index))
        .collect();
    // Humanoid bone name (e.g. "Head") -> FBX node index (for Modular Avatar `BoneProxy`)
    let mut humanoid_to_fbx_idx: HashMap<String, usize> = HashMap::new();
    for (bone_name, human_name) in humanoid_overrides {
        if let Some(&idx) = node_name_to_idx.get(bone_name.as_str()) {
            humanoid_to_fbx_idx.insert(human_name.clone(), idx);
        }
    }
    let root_fbx_idx = summary
        .nodes
        .iter()
        .find(|n| n.is_root)
        .map(|n| n.index)
        .unwrap_or(0);

    let mut local_fid_to_fbx_idx: HashMap<i64, usize> = HashMap::new();
    let mut go_name: HashMap<i64, String> = HashMap::new();
    let mut go_active: HashMap<i64, bool> = HashMap::new();
    let mut go_to_tr: HashMap<i64, i64> = HashMap::new();
    let mut tr_to_go: HashMap<i64, i64> = HashMap::new();
    let mut tr_father: HashMap<i64, i64> = HashMap::new();
    let mut tr_local: HashMap<i64, Mat4> = HashMap::new();
    let mut go_mesh_renderer: HashMap<i64, &UnityDocument> = HashMap::new();
    let mut mesh_filters: Vec<&UnityDocument> = Vec::new();
    let mut external_smrs: Vec<&UnityDocument> = Vec::new();
    let mut external_fbx_instances: Vec<(&UnityDocument, String)> = Vec::new();

    for (_, docs) in prefab_docs_chain {
        for doc in docs {
            if doc.stripped {
                if let Some(cso) = doc
                    .body
                    .get("m_CorrespondingSourceObject")
                    .and_then(YamlValue::as_unity_ref)
                {
                    if cso.guid.as_deref() == Some(primary_fbx_guid) {
                        if let Some(nn) = fid_to_node.get(&cso.file_id) {
                            if let Some(&idx) = node_name_to_idx.get(nn.as_str()) {
                                local_fid_to_fbx_idx.insert(doc.file_id, idx);
                            }
                        }
                    } else if let Some(&prev) = local_fid_to_fbx_idx.get(&cso.file_id) {
                        local_fid_to_fbx_idx.insert(doc.file_id, prev);
                    }
                }
                continue;
            }
            match doc.class_id {
                1 => {
                    if let Some(n) = doc.body.get_str("m_Name") {
                        go_name.insert(doc.file_id, n.to_string());
                        if let Some(&idx) = node_name_to_idx.get(n) {
                            local_fid_to_fbx_idx.entry(doc.file_id).or_insert(idx);
                        }
                    }
                    if let Some(act) = doc.body.get_bool("m_IsActive") {
                        go_active.insert(doc.file_id, act);
                    }
                }
                4 => {
                    if let Some(gref) = doc.body.get("m_GameObject").and_then(YamlValue::as_unity_ref) {
                        go_to_tr.insert(gref.file_id, doc.file_id);
                        tr_to_go.insert(doc.file_id, gref.file_id);
                    }
                    if let Some(fref) = doc.body.get("m_Father").and_then(YamlValue::as_unity_ref) {
                        if fref.file_id != 0 {
                            tr_father.insert(doc.file_id, fref.file_id);
                        }
                    }
                    tr_local.insert(doc.file_id, parse_transform_local_mat4(&doc.body));
                }
                23 => {
                    if let Some(gref) = doc.body.get("m_GameObject").and_then(YamlValue::as_unity_ref) {
                        go_mesh_renderer.insert(gref.file_id, doc);
                    }
                }
                33 => {
                    mesh_filters.push(doc);
                }
                137 => {
                    if let Some(mref) = doc.body.get("m_Mesh").and_then(YamlValue::as_unity_ref) {
                        if mref.guid.as_deref() != Some(primary_fbx_guid) && mref.guid.is_some() {
                            external_smrs.push(doc);
                        }
                    }
                }
                1001 => {
                    if let Some(src) = doc
                        .body
                        .get("m_SourcePrefab")
                        .and_then(YamlValue::as_unity_ref)
                    {
                        if let Some(ref sg) = src.guid {
                            if sg != primary_fbx_guid
                                && index
                                    .guid_to_path
                                    .get(sg)
                                    .map(|p| p.to_ascii_lowercase().ends_with(".fbx"))
                                    .unwrap_or(false)
                            {
                                external_fbx_instances.push((doc, sg.clone()));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if mesh_filters.is_empty() && external_smrs.is_empty() && external_fbx_instances.is_empty() {
        return (Vec::new(), Vec::new(), HashMap::new());
    }

    // Helper: resolve a `ModularAvatarBoneProxy` target to an FBX node index
    let resolve_bone_proxy_target = |bp: &super::modular_avatar::MaBoneProxyData| -> Option<usize> {
        if bp.sub_path == "$$AVATAR" {
            return Some(root_fbx_idx);
        }
        let base_idx = if let Some(hname) = unity_human_body_bone_name(bp.human_bone_id) {
            humanoid_to_fbx_idx
                .get(hname)
                .copied()
                .or_else(|| norm_name_to_idx.get(&normalize_ma_bone_name(hname)).copied())
        } else {
            Some(root_fbx_idx)
        }?;
        if bp.sub_path.is_empty() {
            return Some(base_idx);
        }
        // Walk subPath segments beneath `base_idx`
        let mut cur = base_idx;
        for seg in bp.sub_path.split('/').filter(|s| !s.is_empty()) {
            if let Some(child) = summary
                .nodes
                .iter()
                .find(|n| n.parent == Some(cur) && n.name == seg)
            {
                cur = child.index;
            } else if let Some(&by_name) = node_name_to_idx.get(seg) {
                cur = by_name;
            } else {
                return Some(base_idx);
            }
        }
        Some(cur)
    };

    // Helper: resolve a GameObject's attachment `(host_fbx_idx, world_mat, is_active)` honoring
    // `BoneProxy`, `MoveTo`, `PlatformFilter`, `ReplaceObject`, and `ObjectToggle`.
    let resolve_go_attachment = |go_id: i64| -> (Option<usize>, Mat4, bool) {
        let node_name = go_name.get(&go_id).map(|s| s.as_str()).unwrap_or("");
        if ma_plan.excluded_go_fids.contains(&go_id)
            || ma_plan.excluded_node_names.contains(node_name)
        {
            return (None, Mat4::IDENTITY, false);
        }
        let mut is_active = !ma_hidden_go_fids.contains(&go_id)
            && !inactive_nodes.contains(node_name)
            && go_active.get(&go_id).copied().unwrap_or(true);
        let mut host_fbx_idx: Option<usize> = None;
        let mut rel_mat = Mat4::IDENTITY;
        let mut orig_world = Mat4::IDENTITY;
        let mut proxy_hit: Option<(&super::modular_avatar::MaBoneProxyData, Mat4)> = None;

        if let Some(&start_tr) = go_to_tr.get(&go_id) {
            // Compute original prefab-space world transform (for BoneProxy KeepWorldPose / MoveTo)
            let mut w_tr = start_tr;
            for _ in 0..48 {
                if let Some(&lm) = tr_local.get(&w_tr) {
                    orig_world = lm * orig_world;
                }
                let Some(&pt) = tr_father.get(&w_tr) else {
                    break;
                };
                w_tr = pt;
            }

            let mut cur_tr = start_tr;
            for _ in 0..48 {
                if let Some(&gid) = tr_to_go.get(&cur_tr) {
                    if ma_plan.excluded_go_fids.contains(&gid) {
                        return (None, Mat4::IDENTITY, false);
                    }
                    if ma_hidden_go_fids.contains(&gid) || go_active.get(&gid) == Some(&false) {
                        is_active = false;
                    }
                    if proxy_hit.is_none() {
                        if let Some(bp) = ma_plan.bone_proxies.get(&gid) {
                            proxy_hit = Some((bp, rel_mat));
                        }
                    }
                    if gid != go_id {
                        if let Some(&fidx) = local_fid_to_fbx_idx.get(&gid) {
                            host_fbx_idx = Some(fidx);
                            break;
                        }
                    }
                }
                if cur_tr != start_tr {
                    if let Some(&fidx) = local_fid_to_fbx_idx.get(&cur_tr) {
                        host_fbx_idx = Some(fidx);
                        break;
                    }
                }
                if let Some(&lm) = tr_local.get(&cur_tr) {
                    rel_mat = lm * rel_mat;
                }
                let Some(&parent_tr) = tr_father.get(&cur_tr) else {
                    break;
                };
                cur_tr = parent_tr;
            }
        }

        if let Some((bp, below_proxy_mat)) = proxy_hit {
            if let Some(bp_target_idx) = resolve_bone_proxy_target(bp) {
                let target_world = summary.nodes[bp_target_idx].node_to_world;
                let proxy_world = compute_bone_proxy_world_mat(bp, orig_world, target_world);
                return (Some(bp_target_idx), proxy_world * below_proxy_mat, is_active);
            }
        }

        let mut world_mat = host_fbx_idx
            .map(|bidx| summary.nodes[bidx].node_to_world * rel_mat)
            .unwrap_or(orig_world);

        // Apply `ModularAvatarMoveTo` if attached directly to this GameObject
        if let Some(&(tgt_go, m_pos, m_rot, m_scl)) = ma_plan.move_tos.get(&go_id) {
            if let Some(&tgt_idx) = local_fid_to_fbx_idx.get(&tgt_go) {
                let (s0, r0, p0) = world_mat.to_scale_rotation_translation();
                let (st, rt, pt) = summary.nodes[tgt_idx]
                    .node_to_world
                    .to_scale_rotation_translation();
                world_mat = Mat4::from_scale_rotation_translation(
                    if m_scl { st } else { s0 },
                    if m_rot { rt } else { r0 },
                    if m_pos { pt } else { p0 },
                );
                if host_fbx_idx.is_none() {
                    host_fbx_idx = Some(tgt_idx);
                }
            }
        }

        (host_fbx_idx, world_mat, is_active)
    };

    let mut prop_fbx_cache: HashMap<String, Vec<super::fbx_loader::ExtractedPropMesh>> = HashMap::new();
    let mut out = Vec::new();
    let mut extra_bones: Vec<ExtraBoneInput> = Vec::new();
    let mut ext_fbx_fid_to_node_idx: HashMap<(String, i64), usize> = HashMap::new();

    // 1. Rigid bone-mounted prop MeshFilters
    for mf in mesh_filters {
        let Some(mref) = mf.body.get("m_Mesh").and_then(YamlValue::as_unity_ref) else {
            continue;
        };
        let Some(ref mesh_guid) = mref.guid else {
            continue;
        };
        if mesh_guid == primary_fbx_guid {
            continue;
        }
        let go_id = mf
            .body
            .get("m_GameObject")
            .and_then(YamlValue::as_unity_ref)
            .map(|r| r.file_id)
            .unwrap_or(0);
        let Some(&mr) = go_mesh_renderer.get(&go_id) else {
            continue;
        };
        if mr.body.get_bool("m_Enabled") == Some(false) {
            continue;
        }

        let node_name = go_name
            .get(&go_id)
            .cloned()
            .unwrap_or_else(|| format!("prop_{}", go_id));
        let (host_fbx_idx, world_mat, is_active) = resolve_go_attachment(go_id);
        let Some(bone_idx) = host_fbx_idx else {
            continue;
        };
        if !is_active && !keep_inactive_nodes.contains(&node_name) {
            continue;
        }

        let mat_slots = resolve_renderer_material_slots(mr, ensure_mat);

        if let Some(extra) = load_external_prop_mesh_entry(
            index,
            mesh_guid,
            mref.file_id,
            bone_idx,
            node_name,
            is_active,
            world_mat,
            &mat_slots,
            extracted_paths,
            &mut prop_fbx_cache,
        ) {
            out.push(extra);
        }
    }

    // 2. External SkinnedMeshRenderers (e.g. Modular Avatar `MergeArmature` outfits or `BoneProxy` skinned accessories)
    for smr in &external_smrs {
        if smr.body.get_bool("m_Enabled") == Some(false) {
            continue;
        }
        let Some(mref) = smr.body.get("m_Mesh").and_then(YamlValue::as_unity_ref) else {
            continue;
        };
        let Some(ref mesh_guid) = mref.guid else {
            continue;
        };
        let go_id = smr
            .body
            .get("m_GameObject")
            .and_then(YamlValue::as_unity_ref)
            .map(|r| r.file_id)
            .unwrap_or(0);
        let node_name = go_name
            .get(&go_id)
            .cloned()
            .unwrap_or_else(|| format!("outfit_{}", go_id));
        let (host_fbx_idx, world_mat, is_active) = resolve_go_attachment(go_id);
        if ma_plan.excluded_go_fids.contains(&go_id)
            || ma_plan.excluded_node_names.contains(&node_name)
        {
            continue;
        }
        if !is_active && !keep_inactive_nodes.contains(&node_name) {
            continue;
        }
        let fallback_bone_idx = host_fbx_idx.unwrap_or(root_fbx_idx);
        let mat_slots = resolve_renderer_material_slots(smr, ensure_mat);

        // Map outfit bone name -> base avatar FBX node index using MergeArmature prefix/suffix + normalized fallback
        let map_outfit_bone = |raw_name: &str| -> Option<usize> {
            for ma in &ma_plan.merge_armatures {
                if let Some(stripped) = strip_merge_armature_affixes(raw_name, &ma.prefix, &ma.suffix) {
                    if let Some(&idx) = node_name_to_idx.get(stripped) {
                        return Some(idx);
                    }
                    if let Some(&idx) = norm_name_to_idx.get(&normalize_ma_bone_name(stripped)) {
                        return Some(idx);
                    }
                }
            }
            if let Some(&idx) = node_name_to_idx.get(raw_name) {
                return Some(idx);
            }
            norm_name_to_idx.get(&normalize_ma_bone_name(raw_name)).copied()
        };

        let Some(disk_path) = extracted_paths.get(mesh_guid) else {
            continue;
        };
        if index.yaml_mesh_guids.contains(mesh_guid) {
            let Ok(parsed) = parse_unity_yaml_mesh_file(disk_path) else {
                continue;
            };
            let parts = parsed
                .submeshes
                .iter()
                .enumerate()
                .map(|(si, sm)| {
                    let m = mat_slots
                        .get(si)
                        .copied()
                        .flatten()
                        .or_else(|| mat_slots.first().copied().flatten());
                    (sm.first_index, sm.index_count, m)
                })
                .collect();
            let mut skin_bones = Vec::new();
            if let Some(bseq) = smr.body.get("m_Bones").and_then(YamlValue::as_seq) {
                for item in bseq {
                    let bi = item
                        .as_unity_ref()
                        .and_then(|r| {
                            local_fid_to_fbx_idx.get(&r.file_id).copied().or_else(|| {
                                tr_to_go
                                    .get(&r.file_id)
                                    .and_then(|gid| go_name.get(gid))
                                    .and_then(|bn| map_outfit_bone(bn))
                            })
                        })
                        .unwrap_or(fallback_bone_idx);
                    skin_bones.push(bi);
                }
            }
            let blendshapes = parsed
                .blendshapes
                .into_iter()
                .map(|bs| (bs.name, 0.0, bs.deltas))
                .collect();
            out.push(ExtraMeshInput {
                node_index: fallback_bone_idx,
                node_name,
                default_visible: is_active,
                geometry_to_world: world_mat,
                positions: parsed.positions,
                normals: parsed.normals,
                uvs: parsed.uvs,
                indices: parsed.indices,
                parts,
                skin_bones,
                skin_bind_poses: parsed.bind_poses,
                bone_indices: parsed.bone_indices,
                bone_weights: parsed.bone_weights,
                blendshapes,
            });
            continue;
        }

        // External outfit `.fbx`
        let meshes = if let Some(cached) = prop_fbx_cache.get(mesh_guid) {
            cached
        } else {
            let Ok(extracted) = extract_prop_fbx_meshes(disk_path) else {
                continue;
            };
            prop_fbx_cache.insert(mesh_guid.to_string(), extracted);
            let Some(m) = prop_fbx_cache.get(mesh_guid) else {
                continue;
            };
            m
        };
        let Some(chosen) = meshes
            .iter()
            .find(|m| {
                named_asset_file_id("Mesh", &m.mesh_name) == mref.file_id
                    || named_asset_file_id("Mesh", &m.node_name) == mref.file_id
            })
            .or_else(|| meshes.first())
        else {
            continue;
        };

        let parts = chosen
            .parts
            .iter()
            .enumerate()
            .map(|(si, &(begin, count, _))| {
                let m = mat_slots
                    .get(si)
                    .copied()
                    .flatten()
                    .or_else(|| mat_slots.first().copied().flatten());
                (begin, count, m)
            })
            .collect();
        let mut skin_bones: Vec<usize> = Vec::with_capacity(chosen.skin_bone_names.len());
        let mut skin_bind_poses: Vec<Mat4> = Vec::with_capacity(chosen.skin_bind_poses.len());
        for (ci, bn) in chosen.skin_bone_names.iter().enumerate() {
            let orig_bp = chosen.skin_bind_poses.get(ci).copied().unwrap_or(Mat4::IDENTITY);
            if let Some(idx) = map_outfit_bone(bn) {
                skin_bones.push(idx);
                skin_bind_poses.push(orig_bp);
            } else if let Some((idx, anc_inv_w)) = chosen
                .skin_bone_ancestors
                .get(ci)
                .and_then(|ancs| ancs.iter().find_map(|(an, inv_w)| map_outfit_bone(an).map(|i| (i, *inv_w))))
            {
                skin_bones.push(idx);
                skin_bind_poses.push(anc_inv_w);
            } else {
                skin_bones.push(fallback_bone_idx);
                skin_bind_poses.push(orig_bp);
            }
        }

        out.push(ExtraMeshInput {
            node_index: fallback_bone_idx,
            node_name,
            default_visible: is_active,
            geometry_to_world: world_mat,
            positions: chosen.positions.clone(),
            normals: chosen.normals.clone(),
            uvs: chosen.uvs.clone(),
            indices: chosen.indices.clone(),
            parts,
            skin_bones,
            skin_bind_poses,
            bone_indices: chosen.bone_indices.clone(),
            bone_weights: chosen.bone_weights.clone(),
            blendshapes: chosen.blendshapes.clone(),
        });
    }

    // 3. External FBX `PrefabInstance`s (class 1001) inside nested outfit/accessory/ear/tail prefabs
    //    where the FBX was never unpacked into explicit `SkinnedMeshRenderer` (class 137) docs.
    if !external_fbx_instances.is_empty() {
        let map_outfit_bone = |raw_name: &str| -> Option<usize> {
            for ma in &ma_plan.merge_armatures {
                if let Some(stripped) = strip_merge_armature_affixes(raw_name, &ma.prefix, &ma.suffix) {
                    if let Some(&idx) = node_name_to_idx.get(stripped) {
                        return Some(idx);
                    }
                    if let Some(&idx) = norm_name_to_idx.get(&normalize_ma_bone_name(stripped)) {
                        return Some(idx);
                    }
                }
            }
            if let Some(&idx) = node_name_to_idx.get(raw_name) {
                return Some(idx);
            }
            norm_name_to_idx.get(&normalize_ma_bone_name(raw_name)).copied()
        };

        let mut handled_smr_guids: HashSet<String> = HashSet::new();
        for smr in &external_smrs {
            if let Some(g) = smr
                .body
                .get("m_Mesh")
                .and_then(YamlValue::as_unity_ref)
                .and_then(|r| r.guid)
            {
                handled_smr_guids.insert(g);
            }
        }

        let mut seen_ext_fbx: HashSet<String> = HashSet::new();
        for (pi_doc, ext_fbx_guid) in external_fbx_instances {
            if handled_smr_guids.contains(&ext_fbx_guid) || !seen_ext_fbx.insert(ext_fbx_guid.clone()) {
                continue;
            }
            let Some(disk_path) = extracted_paths.get(&ext_fbx_guid) else {
                continue;
            };
            let Ok(ext_scene) = extract_prop_fbx_scene(disk_path) else {
                continue;
            };
            let meshes = &ext_scene.meshes;
            if meshes.is_empty() {
                continue;
            }

            let ext_meta = index
                .guid_to_meta
                .get(&ext_fbx_guid)
                .map(|s| parse_fbx_meta(s))
                .unwrap_or_default();

            // Build fileID -> mesh node name table for this external FBX
            let mut ext_fid_to_node: HashMap<i64, String> = HashMap::new();
            for comp in ["GameObject", "Transform", "Animator"] {
                ext_fid_to_node.insert(hierarchy_file_id(comp, &[]), "<ROOT>".to_string());
            }
            for (&fid, name) in &ext_meta.recycle_id_to_name {
                ext_fid_to_node.insert(fid, name.clone());
            }
            for m in meshes {
                let segs: Vec<&str> = m.node_path.iter().map(|s| s.as_str()).collect();
                for comp in ["GameObject", "Transform", "SkinnedMeshRenderer", "MeshRenderer"] {
                    if !segs.is_empty() {
                        ext_fid_to_node.insert(hierarchy_file_id(comp, &segs), m.node_name.clone());
                        if segs.len() > 1 {
                            ext_fid_to_node
                                .insert(hierarchy_file_id(comp, &segs[1..]), m.node_name.clone());
                        }
                    }
                    ext_fid_to_node
                        .insert(hierarchy_file_id(comp, &[m.node_name.as_str()]), m.node_name.clone());
                }
            }

            // Apply `m_Modifications` targeting `ext_fbx_guid`: inner `pi_doc` first, then outer overrides
            let mut ext_node_active: HashMap<String, bool> = HashMap::new();
            let mut ext_node_mats: HashMap<String, HashMap<usize, usize>> = HashMap::new();
            let mut apply_mods_from = |doc: &UnityDocument| {
                let Some(mods) = doc
                    .body
                    .get("m_Modification")
                    .and_then(|m| m.get("m_Modifications"))
                    .and_then(YamlValue::as_seq)
                else {
                    return;
                };
                for m in mods {
                    let Some(tgt) = m.get("target").and_then(YamlValue::as_unity_ref) else {
                        continue;
                    };
                    if tgt.guid.as_deref() != Some(ext_fbx_guid.as_str()) {
                        continue;
                    }
                    let Some(nname) = ext_fid_to_node.get(&tgt.file_id) else {
                        continue;
                    };
                    let prop = m.get_str("propertyPath").unwrap_or("");
                    if prop == "m_IsActive" || prop == "m_Enabled" {
                        if let Some(b) = m.get_bool("value") {
                            ext_node_active.insert(nname.clone(), b);
                        }
                    } else if let Some(slot_str) = prop
                        .strip_prefix("m_Materials.Array.data[")
                        .and_then(|s| s.strip_suffix(']'))
                    {
                        if let Ok(slot) = slot_str.parse::<usize>() {
                            if let Some(mat_guid) = m
                                .get("objectReference")
                                .and_then(YamlValue::as_unity_ref)
                                .and_then(|r| r.guid)
                            {
                                if let Some(ext_idx) = ensure_mat(&mat_guid) {
                                    ext_node_mats
                                        .entry(nname.clone())
                                        .or_default()
                                        .insert(slot, ext_idx);
                                }
                            }
                        }
                    }
                }
            };
            apply_mods_from(pi_doc);
            for (_, docs) in prefab_docs_chain {
                for doc in docs {
                    if !doc.stripped && doc.class_id == 1001 && !std::ptr::eq(doc, pi_doc) {
                        apply_mods_from(doc);
                    }
                }
            }

            // Check parent transform hierarchy active state & optional host bone
            let parent_tr_fid = pi_doc
                .body
                .get("m_Modification")
                .and_then(|m| m.get("m_TransformParent"))
                .and_then(YamlValue::as_unity_ref)
                .map(|r| r.file_id)
                .unwrap_or(0);
            let mut parent_active = true;
            let mut host_bone_idx = root_fbx_idx;
            let mut cur_tr = parent_tr_fid;
            for _ in 0..48 {
                if cur_tr == 0 {
                    break;
                }
                if let Some(&gid) = tr_to_go.get(&cur_tr) {
                    if ma_plan.excluded_go_fids.contains(&gid)
                        || ma_hidden_go_fids.contains(&gid)
                        || go_active.get(&gid) == Some(&false)
                    {
                        parent_active = false;
                    }
                    if host_bone_idx == root_fbx_idx {
                        if let Some(&fidx) = local_fid_to_fbx_idx.get(&gid) {
                            host_bone_idx = fidx;
                        }
                    }
                }
                if host_bone_idx == root_fbx_idx {
                    if let Some(&fidx) = local_fid_to_fbx_idx.get(&cur_tr) {
                        host_bone_idx = fidx;
                    }
                }
                let Some(&pt) = tr_father.get(&cur_tr) else {
                    break;
                };
                cur_tr = pt;
            }

            let root_active = parent_active && ext_node_active.get("<ROOT>").copied().unwrap_or(true);
            let world_mat = if host_bone_idx != root_fbx_idx {
                summary.nodes[host_bone_idx].node_to_world
            } else {
                Mat4::IDENTITY
            };

            let any_kept_mesh = meshes.iter().any(|chosen| {
                if ma_plan.excluded_node_names.contains(&chosen.node_name) {
                    return false;
                }
                let is_active = root_active
                    && ext_node_active.get(&chosen.node_name).copied().unwrap_or(true)
                    && !inactive_nodes.contains(&chosen.node_name);
                is_active || keep_inactive_nodes.contains(&chosen.node_name)
            });
            if !any_kept_mesh {
                continue;
            }

            // Map every non-mesh node in `ext_scene.nodes` to either an existing base avatar bone
            // (via `map_outfit_bone`) or a newly injected `ExtraBoneInput` under its mapped parent,
            // so tail/ear/skirt PhysBones get real spring-bone chains without colliding on duplicate names.
            let mut ext_to_avatar_node: Vec<Option<usize>> = vec![None; ext_scene.nodes.len()];
            for en in &ext_scene.nodes {
                if en.is_root || en.is_mesh {
                    continue;
                }
                if let Some(base_idx) = map_outfit_bone(&en.name) {
                    ext_to_avatar_node[en.index] = Some(base_idx);
                }
            }
            let mut progressed = true;
            while progressed {
                progressed = false;
                for en in &ext_scene.nodes {
                    if en.is_root || en.is_mesh || ext_to_avatar_node[en.index].is_some() {
                        continue;
                    }
                    let Some(p) = en.parent else {
                        continue;
                    };
                    if let Some(parent_avatar_idx) = ext_to_avatar_node.get(p).copied().flatten() {
                        let new_idx = summary.nodes.len() + extra_bones.len();
                        extra_bones.push(ExtraBoneInput {
                            name: en.name.clone(),
                            parent_node_index: parent_avatar_idx,
                            node_to_world: world_mat * en.node_to_world,
                        });
                        ext_to_avatar_node[en.index] = Some(new_idx);
                        progressed = true;
                    }
                }
            }

            // Register Unity `fileID -> avatar_node_idx` for external FBX bones so `VRCPhysBone`
            // components in nested prefabs resolve `rootTransform` / `m_GameObject` accurately.
            let mut ext_name_counts: HashMap<&str, usize> = HashMap::new();
            for en in &ext_scene.nodes {
                if !en.is_root && !en.is_mesh {
                    *ext_name_counts.entry(en.name.as_str()).or_insert(0) += 1;
                }
            }
            let mut ext_unique_name_to_avatar: HashMap<&str, usize> = HashMap::new();
            for en in &ext_scene.nodes {
                let Some(avatar_idx) = ext_to_avatar_node[en.index] else {
                    continue;
                };
                let segs: Vec<&str> = en.node_path.iter().map(|s| s.as_str()).collect();
                for comp in ["GameObject", "Transform"] {
                    if !segs.is_empty() {
                        ext_fbx_fid_to_node_idx
                            .entry((ext_fbx_guid.clone(), hierarchy_file_id(comp, &segs)))
                            .or_insert(avatar_idx);
                        if segs.len() > 1 {
                            ext_fbx_fid_to_node_idx
                                .entry((ext_fbx_guid.clone(), hierarchy_file_id(comp, &segs[1..])))
                                .or_insert(avatar_idx);
                        }
                    }
                    if ext_name_counts.get(en.name.as_str()) == Some(&1) {
                        ext_fbx_fid_to_node_idx
                            .entry((
                                ext_fbx_guid.clone(),
                                hierarchy_file_id(comp, &[en.name.as_str()]),
                            ))
                            .or_insert(avatar_idx);
                        ext_unique_name_to_avatar.insert(en.name.as_str(), avatar_idx);
                    }
                }
            }
            for (&fid, name) in &ext_meta.recycle_id_to_name {
                if let Some(&avatar_idx) = ext_unique_name_to_avatar.get(name.as_str()) {
                    ext_fbx_fid_to_node_idx
                        .entry((ext_fbx_guid.clone(), fid))
                        .or_insert(avatar_idx);
                }
            }

            for chosen in meshes {
                if ma_plan.excluded_node_names.contains(&chosen.node_name) {
                    continue;
                }
                let is_active = root_active
                    && ext_node_active.get(&chosen.node_name).copied().unwrap_or(true)
                    && !inactive_nodes.contains(&chosen.node_name);
                if !is_active && !keep_inactive_nodes.contains(&chosen.node_name) {
                    continue;
                }

                let node_mats = ext_node_mats.get(&chosen.node_name);
                let first_override_mat = node_mats.and_then(|m| m.values().next().copied());
                let parts: Vec<(u32, u32, Option<usize>)> = chosen
                    .parts
                    .iter()
                    .enumerate()
                    .map(|(si, &(begin, count, _))| {
                        let mat_idx = node_mats
                            .and_then(|m| m.get(&si).copied())
                            .or_else(|| {
                                chosen
                                    .part_material_names
                                    .get(si)
                                    .and_then(|mn| ext_meta.external_materials.get(mn))
                                    .and_then(|g| ensure_mat(g))
                            })
                            .or(first_override_mat);
                        (begin, count, mat_idx)
                    })
                    .collect();

                let mut skin_bones: Vec<usize> = Vec::with_capacity(chosen.skin_bone_names.len());
                let mut skin_bind_poses: Vec<Mat4> = Vec::with_capacity(chosen.skin_bind_poses.len());
                for (ci, bn) in chosen.skin_bone_names.iter().enumerate() {
                    let orig_bp = chosen.skin_bind_poses.get(ci).copied().unwrap_or(Mat4::IDENTITY);
                    if let Some(avatar_idx) = chosen
                        .skin_bone_node_indices
                        .get(ci)
                        .copied()
                        .flatten()
                        .and_then(|eni| ext_to_avatar_node.get(eni).copied().flatten())
                    {
                        skin_bones.push(avatar_idx);
                        skin_bind_poses.push(orig_bp);
                    } else if let Some(idx) = map_outfit_bone(bn) {
                        skin_bones.push(idx);
                        skin_bind_poses.push(orig_bp);
                    } else if let Some((idx, anc_inv_w)) = chosen
                        .skin_bone_ancestors
                        .get(ci)
                        .and_then(|ancs| {
                            ancs.iter()
                                .find_map(|(an, inv_w)| map_outfit_bone(an).map(|i| (i, *inv_w)))
                        })
                    {
                        skin_bones.push(idx);
                        skin_bind_poses.push(anc_inv_w);
                    } else {
                        skin_bones.push(host_bone_idx);
                        skin_bind_poses.push(orig_bp);
                    }
                }

                out.push(ExtraMeshInput {
                    node_index: host_bone_idx,
                    node_name: chosen.node_name.clone(),
                    default_visible: is_active,
                    geometry_to_world: world_mat,
                    positions: chosen.positions.clone(),
                    normals: chosen.normals.clone(),
                    uvs: chosen.uvs.clone(),
                    indices: chosen.indices.clone(),
                    parts,
                    skin_bones,
                    skin_bind_poses,
                    bone_indices: chosen.bone_indices.clone(),
                    bone_weights: chosen.bone_weights.clone(),
                    blendshapes: chosen.blendshapes.clone(),
                });
            }
        }
    }

    (out, extra_bones, ext_fbx_fid_to_node_idx)
}

fn resolve_renderer_material_slots<F>(renderer_doc: &UnityDocument, ensure_mat: &mut F) -> Vec<Option<usize>>
where
    F: FnMut(&str) -> Option<usize>,
{
    let mut slots = Vec::new();
    if let Some(mats) = renderer_doc.body.get("m_Materials").and_then(YamlValue::as_seq) {
        for item in mats {
            let ext_idx = item
                .as_unity_ref()
                .and_then(|r| r.guid)
                .and_then(|g| ensure_mat(&g));
            slots.push(ext_idx);
        }
    }
    slots
}

#[allow(clippy::too_many_arguments)]
fn load_external_prop_mesh_entry(
    index: &PackageIndex,
    mesh_guid: &str,
    mesh_file_id: i64,
    bone_idx: usize,
    node_name: String,
    default_visible: bool,
    geometry_to_world: Mat4,
    mat_slots: &[Option<usize>],
    extracted_paths: &HashMap<String, PathBuf>,
    prop_fbx_cache: &mut HashMap<String, Vec<super::fbx_loader::ExtractedPropMesh>>,
) -> Option<ExtraMeshInput> {
    let disk_path = extracted_paths.get(mesh_guid)?;
    if index.yaml_mesh_guids.contains(mesh_guid) {
        let parsed = parse_unity_yaml_mesh_file(disk_path).ok()?;
        let parts = parsed
            .submeshes
            .iter()
            .enumerate()
            .map(|(si, sm)| {
                let m = mat_slots.get(si).copied().flatten().or_else(|| mat_slots.first().copied().flatten());
                (sm.first_index, sm.index_count, m)
            })
            .collect();
        return Some(ExtraMeshInput {
            node_index: bone_idx,
            node_name,
            default_visible,
            geometry_to_world,
            positions: parsed.positions,
            normals: parsed.normals,
            uvs: parsed.uvs,
            indices: parsed.indices,
            parts,
            skin_bones: Vec::new(),
            skin_bind_poses: Vec::new(),
            bone_indices: Vec::new(),
            bone_weights: Vec::new(),
            blendshapes: Vec::new(),
        });
    }

    let meshes = if let Some(cached) = prop_fbx_cache.get(mesh_guid) {
        cached
    } else {
        let extracted = extract_prop_fbx_meshes(disk_path).ok()?;
        prop_fbx_cache.insert(mesh_guid.to_string(), extracted);
        prop_fbx_cache.get(mesh_guid)?
    };
    if meshes.is_empty() {
        return None;
    }

    // Match sub-mesh by Unity fileIdsGeneration:2 Mesh fileID hash if multiple meshes exist in prop FBX
    let chosen = meshes
        .iter()
        .find(|m| {
            named_asset_file_id("Mesh", &m.mesh_name) == mesh_file_id
                || named_asset_file_id("Mesh", &m.node_name) == mesh_file_id
        })
        .or_else(|| meshes.first())?;

    let parts = chosen
        .parts
        .iter()
        .enumerate()
        .map(|(si, &(begin, count, _))| {
            let m = mat_slots.get(si).copied().flatten().or_else(|| mat_slots.first().copied().flatten());
            (begin, count, m)
        })
        .collect();

    Some(ExtraMeshInput {
        node_index: bone_idx,
        node_name,
        default_visible,
        geometry_to_world,
        positions: chosen.positions.clone(),
        normals: chosen.normals.clone(),
        uvs: chosen.uvs.clone(),
        indices: chosen.indices.clone(),
        parts,
        skin_bones: Vec::new(),
        skin_bind_poses: Vec::new(),
        bone_indices: Vec::new(),
        bone_weights: Vec::new(),
        blendshapes: Vec::new(),
    })
}

/// Load a VRChat avatar `.unitypackage` whose primary geometry is serialized as Unity YAML `!u!43 Mesh` `.asset`
/// files (typical of VRoid / UniVRM / VRM Converter for VRChat packages), including full prefab skeleton,
/// materials (`.mat`/`.asset`), BlendShapes, PhysBones/Colliders/Constraints, VRC Menu, and attached prop meshes.
fn load_unitypackage_from_yaml_meshes(
    pkg_path: &Path,
    index: &PackageIndex,
    chosen_prefab: Option<&UnityPackagePrefabInfo>,
    candidate_count: usize,
    prefab_docs_chain: &[(String, Vec<UnityDocument>)],
    primary_mesh_guids: &[String],
    display_name: &str,
) -> Result<MmdModel> {
    // 1. Collect all referenced materials, meshes (YAML Mesh `.asset` + prop `.fbx`), textures, and menu icons
    let mut referenced_mat_guids: HashSet<String> = HashSet::new();
    let mut needed_binary_guids: HashSet<String> = HashSet::new();
    for g in primary_mesh_guids {
        needed_binary_guids.insert(g.clone());
    }

    for (_, docs) in prefab_docs_chain {
        collect_referenced_material_guids(docs, &mut referenced_mat_guids);
        for doc in docs {
            if !doc.stripped && (doc.class_id == 137 || doc.class_id == 33) {
                if let Some(mref) = doc.body.get("m_Mesh").and_then(YamlValue::as_unity_ref) {
                    if let Some(ref mg) = mref.guid {
                        if index.yaml_mesh_guids.contains(mg)
                            || index
                                .guid_to_path
                                .get(mg)
                                .map(|p| p.to_ascii_lowercase().ends_with(".fbx"))
                                .unwrap_or(false)
                        {
                            needed_binary_guids.insert(mg.clone());
                        }
                    }
                }
            }
        }
    }

    // Pre-collect Modular Avatar assets (`MaterialSetter`/`MaterialSwap` mats, icons, `VertexFilterByMask` textures)
    let mut ma_extra_tex_guids: HashSet<String> = HashSet::new();
    precollect_ma_asset_guids(
        prefab_docs_chain,
        &index.guid_to_path,
        &index.guid_to_text,
        &mut referenced_mat_guids,
        &mut ma_extra_tex_guids,
    );
    for tg in &ma_extra_tex_guids {
        if index.guid_to_path.contains_key(tg) {
            needed_binary_guids.insert(tg.clone());
        }
    }

    let (desc_root_menu, _, _, desc_param_defaults) =
        find_vrc_descriptor_menu_and_params(prefab_docs_chain, &index.guid_to_path, &index.guid_to_text);
    let ma_plan = analyze_modular_avatar(
        prefab_docs_chain,
        &index.guid_to_path,
        &index.guid_to_text,
        desc_root_menu.as_deref(),
        &desc_param_defaults,
    );
    let pre_menu_plan = parse_vrc_menu_plan(
        prefab_docs_chain,
        &index.guid_to_path,
        &index.guid_to_text,
        &HashSet::new(),
        &HashMap::new(),
        ma_plan.present.then_some(&ma_plan),
    );
    for ig in &pre_menu_plan.icon_guids {
        if index.guid_to_path.contains_key(ig) {
            needed_binary_guids.insert(ig.clone());
        }
    }
    for mg in &pre_menu_plan.material_guids {
        referenced_mat_guids.insert(mg.clone());
    }
    for mg in &ma_plan.extra_material_guids {
        referenced_mat_guids.insert(mg.clone());
    }

    let mut parsed_mats: HashMap<String, UnityMaterialRaw> = HashMap::new();
    for mat_guid in &referenced_mat_guids {
        if let Some(mat_text) = index.guid_to_text.get(mat_guid) {
            if let Some(raw) = parse_unity_material(mat_guid, mat_text, index) {
                for tex_ref in raw.textures.values() {
                    if let Some(ref tg) = tex_ref.guid {
                        if index.guid_to_path.contains_key(tg) {
                            needed_binary_guids.insert(tg.clone());
                        }
                    }
                }
                parsed_mats.insert(mat_guid.clone(), raw);
            }
        }
    }

    let cache_dir = prepare_package_cache_dir(pkg_path)?;
    let extracted_paths = extract_needed_assets(pkg_path, index, &needed_binary_guids, &cache_dir)?;

    // 2. Build prefab GameObject/Transform hierarchy in deterministic order
    let mut go_name: HashMap<i64, String> = HashMap::new();
    let mut go_active: HashMap<i64, bool> = HashMap::new();
    let mut tr_to_go: HashMap<i64, i64> = HashMap::new();
    let mut go_to_tr: HashMap<i64, i64> = HashMap::new();
    let mut tr_father: HashMap<i64, i64> = HashMap::new();
    let mut tr_children: HashMap<i64, Vec<i64>> = HashMap::new();
    let mut tr_local: HashMap<i64, Mat4> = HashMap::new();
    let mut all_tr_fids: Vec<i64> = Vec::new();
    let mut smr_docs: Vec<&UnityDocument> = Vec::new();
    let mut mf_docs: Vec<&UnityDocument> = Vec::new();
    let mut go_mesh_renderer: HashMap<i64, &UnityDocument> = HashMap::new();

    for (_, docs) in prefab_docs_chain {
        for doc in docs {
            if doc.stripped {
                continue;
            }
            match doc.class_id {
                1 => {
                    if let Some(n) = doc.body.get_str("m_Name") {
                        go_name.insert(doc.file_id, n.to_string());
                    }
                    if let Some(act) = doc.body.get_bool("m_IsActive") {
                        go_active.insert(doc.file_id, act);
                    }
                }
                4 => {
                    all_tr_fids.push(doc.file_id);
                    if let Some(gref) = doc.body.get("m_GameObject").and_then(YamlValue::as_unity_ref) {
                        tr_to_go.insert(doc.file_id, gref.file_id);
                        go_to_tr.insert(gref.file_id, doc.file_id);
                    }
                    if let Some(fref) = doc.body.get("m_Father").and_then(YamlValue::as_unity_ref) {
                        if fref.file_id != 0 {
                            tr_father.insert(doc.file_id, fref.file_id);
                        }
                    }
                    if let Some(ch_seq) = doc.body.get("m_Children").and_then(YamlValue::as_seq) {
                        let ch_fids: Vec<i64> = ch_seq
                            .iter()
                            .filter_map(YamlValue::as_unity_ref)
                            .map(|r| r.file_id)
                            .filter(|&id| id != 0)
                            .collect();
                        tr_children.insert(doc.file_id, ch_fids);
                    }
                    tr_local.insert(doc.file_id, parse_transform_local_mat4(&doc.body));
                }
                23 => {
                    if let Some(gref) = doc.body.get("m_GameObject").and_then(YamlValue::as_unity_ref) {
                        go_mesh_renderer.insert(gref.file_id, doc);
                    }
                }
                33 => {
                    mf_docs.push(doc);
                }
                137 => {
                    smr_docs.push(doc);
                }
                _ => {}
            }
        }
    }

    // Collect skin bone Transform fileIDs so humanoid heuristic prefers real skinning bones
    let mut skinned_bone_trs: HashSet<i64> = HashSet::new();
    let mut mesh_go_ids: HashSet<i64> = HashSet::new();
    for smr in &smr_docs {
        if let Some(gref) = smr.body.get("m_GameObject").and_then(YamlValue::as_unity_ref) {
            mesh_go_ids.insert(gref.file_id);
        }
        if let Some(bones) = smr.body.get("m_Bones").and_then(YamlValue::as_seq) {
            for b in bones {
                if let Some(bref) = b.as_unity_ref() {
                    if bref.file_id != 0 {
                        skinned_bone_trs.insert(bref.file_id);
                    }
                }
            }
        }
    }
    for mf in &mf_docs {
        if let Some(gref) = mf.body.get("m_GameObject").and_then(YamlValue::as_unity_ref) {
            mesh_go_ids.insert(gref.file_id);
        }
    }

    // Find root Transforms (`m_Father == 0`) and build parent-before-child `PrefabNodeInput` list
    let roots: Vec<i64> = all_tr_fids
        .iter()
        .copied()
        .filter(|tid| !tr_father.contains_key(tid))
        .collect();
    if roots.is_empty() {
        return Err(MmdError::UnityPackageParse(
            "Prefab 中未找到有效的根 Transform".into(),
        ));
    }

    let mut prefab_nodes: Vec<PrefabNodeInput> = Vec::with_capacity(all_tr_fids.len() + 1);
    let mut tr_fid_to_node_idx: HashMap<i64, usize> = HashMap::new();
    let mut go_fid_to_node_idx: HashMap<i64, usize> = HashMap::new();
    let mut visited_trs: HashSet<i64> = HashSet::new();

    // If there are multiple top-level root transforms, synthesize a virtual RootNode at index 0
    let synthetic_root = roots.len() > 1;
    if synthetic_root {
        prefab_nodes.push(PrefabNodeInput {
            index: 0,
            name: "RootNode".to_string(),
            parent: None,
            mesh_index: None,
            is_root: true,
            has_bone: false,
            node_to_world: Mat4::IDENTITY,
            geometry_to_world: Mat4::IDENTITY,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_prefab_tree(
        tr_fid: i64,
        parent_node_idx: Option<usize>,
        parent_world: Mat4,
        is_root: bool,
        tr_to_go: &HashMap<i64, i64>,
        go_name: &HashMap<i64, String>,
        tr_local: &HashMap<i64, Mat4>,
        tr_children: &HashMap<i64, Vec<i64>>,
        skinned_bone_trs: &HashSet<i64>,
        mesh_go_ids: &HashSet<i64>,
        visited: &mut HashSet<i64>,
        nodes: &mut Vec<PrefabNodeInput>,
        tr_fid_to_idx: &mut HashMap<i64, usize>,
        go_fid_to_idx: &mut HashMap<i64, usize>,
    ) {
        if !visited.insert(tr_fid) {
            return;
        }
        let go_id = tr_to_go.get(&tr_fid).copied().unwrap_or(0);
        let name = go_name
            .get(&go_id)
            .cloned()
            .unwrap_or_else(|| format!("node_{}", nodes.len()));
        let local = if is_root {
            Mat4::IDENTITY
        } else {
            tr_local.get(&tr_fid).copied().unwrap_or(Mat4::IDENTITY)
        };
        let world = parent_world * local;
        let idx = nodes.len();
        let has_mesh = mesh_go_ids.contains(&go_id);
        nodes.push(PrefabNodeInput {
            index: idx,
            name,
            parent: parent_node_idx,
            mesh_index: has_mesh.then_some(idx),
            is_root,
            has_bone: skinned_bone_trs.contains(&tr_fid),
            node_to_world: world,
            geometry_to_world: world,
        });
        tr_fid_to_idx.insert(tr_fid, idx);
        if go_id != 0 {
            go_fid_to_idx.insert(go_id, idx);
        }
        if let Some(children) = tr_children.get(&tr_fid) {
            for &ch in children {
                walk_prefab_tree(
                    ch,
                    Some(idx),
                    world,
                    false,
                    tr_to_go,
                    go_name,
                    tr_local,
                    tr_children,
                    skinned_bone_trs,
                    mesh_go_ids,
                    visited,
                    nodes,
                    tr_fid_to_idx,
                    go_fid_to_idx,
                );
            }
        }
    }

    for (ri, &root_tr) in roots.iter().enumerate() {
        walk_prefab_tree(
            root_tr,
            synthetic_root.then_some(0),
            Mat4::IDENTITY,
            !synthetic_root && ri == 0,
            &tr_to_go,
            &go_name,
            &tr_local,
            &tr_children,
            &skinned_bone_trs,
            &mesh_go_ids,
            &mut visited_trs,
            &mut prefab_nodes,
            &mut tr_fid_to_node_idx,
            &mut go_fid_to_node_idx,
        );
    }

    // 3. Build ExternalMaterial table on demand
    let mut external_materials: Vec<ExternalMaterial> = Vec::new();
    let mut mat_guid_to_ext_idx: HashMap<String, usize> = HashMap::new();
    let mut ensure_mat = |mat_guid: &str| -> Option<usize> {
        if let Some(&idx) = mat_guid_to_ext_idx.get(mat_guid) {
            return Some(idx);
        }
        let raw = parsed_mats.get(mat_guid)?;
        let mat_path = index
            .guid_to_path
            .get(mat_guid)
            .map(|s| s.as_str())
            .unwrap_or("");
        let ext = normalize_unity_material(raw, mat_path, &extracted_paths, &cache_dir);
        let idx = external_materials.len();
        external_materials.push(ext);
        mat_guid_to_ext_idx.insert(mat_guid.to_string(), idx);
        Some(idx)
    };

    // 4. Collect inactive nodes (`m_IsActive: 0` + Modular Avatar `PlatformFilter`/`ReplaceObject`/`ObjectToggle`)
    let mut ma_hidden_go_fids: HashSet<i64> = HashSet::new();
    for &gid in &ma_plan.excluded_go_fids {
        ma_hidden_go_fids.insert(gid);
    }
    for (&gid, &act) in &ma_plan.static_go_active {
        if !act {
            ma_hidden_go_fids.insert(gid);
        }
    }
    let mut inactive_nodes: HashSet<String> = HashSet::new();
    for (&gid, &act) in &go_active {
        if !act {
            if let Some(n) = go_name.get(&gid) {
                inactive_nodes.insert(n.clone());
            }
        }
    }
    for n in &ma_plan.excluded_node_names {
        inactive_nodes.insert(n.clone());
    }
    for (n, &act) in &ma_plan.static_node_active {
        if act {
            inactive_nodes.remove(n);
        } else {
            inactive_nodes.insert(n.clone());
        }
    }

    let is_go_active = |go_id: i64| -> bool {
        if ma_plan.excluded_go_fids.contains(&go_id) {
            return false;
        }
        if let Some(&forced) = ma_plan.static_go_active.get(&go_id) {
            if !forced {
                return false;
            }
        } else if ma_hidden_go_fids.contains(&go_id) || go_active.get(&go_id) == Some(&false) {
            return false;
        }
        let mut cur_tr = match go_to_tr.get(&go_id) {
            Some(&t) => t,
            None => return true,
        };
        for _ in 0..64 {
            if let Some(&gid) = tr_to_go.get(&cur_tr) {
                if ma_plan.excluded_go_fids.contains(&gid) {
                    return false;
                }
                if gid != go_id && (ma_hidden_go_fids.contains(&gid) || go_active.get(&gid) == Some(&false)) {
                    return false;
                }
            }
            let Some(&parent_tr) = tr_father.get(&cur_tr) else {
                break;
            };
            cur_tr = parent_tr;
        }
        true
    };

    // 5. Extract VRCAvatarDescriptor hints & humanoid eye overrides
    let mut vrc_hints = VrcAvatarHints::default();
    let mut humanoid_overrides: HashMap<String, String> = HashMap::new();
    let resolve_prefab_ref_name = |fid: i64| -> Option<String> {
        if let Some(n) = go_name.get(&fid) {
            return Some(n.clone());
        }
        if let Some(&gid) = tr_to_go.get(&fid) {
            if let Some(n) = go_name.get(&gid) {
                return Some(n.clone());
            }
        }
        None
    };

    for (_, docs) in prefab_docs_chain {
        for doc in docs {
            if doc.stripped || doc.class_id != 114 {
                continue;
            }
            if doc.body.get("ViewPosition").is_none() || doc.body.get("VisemeBlendShapes").is_none() {
                continue;
            }
            if let Some(vp) = doc.body.get("ViewPosition").and_then(YamlValue::as_vec3) {
                vrc_hints.view_position = Some(vp);
            }
            if let Some(vmesh_ref) = doc
                .body
                .get("VisemeSkinnedMesh")
                .and_then(YamlValue::as_unity_ref)
            {
                if let Some(n) = resolve_prefab_ref_name(vmesh_ref.file_id) {
                    vrc_hints.viseme_mesh = Some(n);
                }
            }
            if let Some(seq) = doc.body.get("VisemeBlendShapes").and_then(YamlValue::as_seq) {
                vrc_hints.viseme_names = seq
                    .iter()
                    .map(|v| v.as_str().unwrap_or("").to_string())
                    .collect();
            }
            if let Some(eyes) = doc.body.get("customEyeLookSettings") {
                if let Some(emesh) = eyes.get("eyelidsSkinnedMesh").and_then(YamlValue::as_unity_ref) {
                    if let Some(n) = resolve_prefab_ref_name(emesh.file_id) {
                        vrc_hints.eyelids_mesh = Some(n);
                    }
                }
                if let Some(hex_str) = eyes.get_str("eyelidsBlendshapes") {
                    if let Some(indices) = decode_unity_hex_i32_array(hex_str) {
                        if let Some(&blink_idx) = indices.first() {
                            if blink_idx >= 0 {
                                vrc_hints.blink_blendshape_index = Some(blink_idx as usize);
                            }
                        }
                    }
                }
                if let Some(le) = eyes.get("leftEye").and_then(YamlValue::as_unity_ref) {
                    if let Some(bone_name) = resolve_prefab_ref_name(le.file_id) {
                        humanoid_overrides
                            .entry(bone_name)
                            .or_insert_with(|| "LeftEye".to_string());
                    }
                }
                if let Some(re) = eyes.get("rightEye").and_then(YamlValue::as_unity_ref) {
                    if let Some(bone_name) = resolve_prefab_ref_name(re.file_id) {
                        humanoid_overrides
                            .entry(bone_name)
                            .or_insert_with(|| "RightEye".to_string());
                    }
                }
            }
        }
    }

    // 6. Parse VRC Menu plan & PhysBones / Colliders / RotationConstraints using the prefab scene summary
    let menu_plan = parse_vrc_menu_plan(
        prefab_docs_chain,
        &index.guid_to_path,
        &index.guid_to_text,
        &inactive_nodes,
        &HashMap::new(),
        ma_plan.present.then_some(&ma_plan),
    );

    // Pre-register every alternate swap material referenced by menu controls / MA in deterministic order
    // so its runtime `material_id` is stable across launches for lock-free runtime swapping.
    let mut extra_mat_list: Vec<&String> = menu_plan
        .material_guids
        .iter()
        .chain(ma_plan.extra_material_guids.iter())
        .collect();
    extra_mat_list.sort();
    extra_mat_list.dedup();
    for mg in extra_mat_list {
        let _ = ensure_mat(mg);
    }

    // Apply Modular Avatar `BoneProxy` and `MoveTo` onto `prefab_nodes` before mesh emission
    if !ma_plan.bone_proxies.is_empty() || !ma_plan.move_tos.is_empty() {
        let name_to_idx: HashMap<String, usize> = prefab_nodes
            .iter()
            .map(|n| (n.name.clone(), n.index))
            .collect();
        let norm_to_idx: HashMap<String, usize> = prefab_nodes
            .iter()
            .filter(|n| !n.is_root)
            .map(|n| (normalize_ma_bone_name(&n.name), n.index))
            .collect();
        let mut human_to_idx: HashMap<String, usize> = HashMap::new();
        for (bname, hname) in &humanoid_overrides {
            if let Some(&idx) = name_to_idx.get(bname) {
                human_to_idx.insert(hname.clone(), idx);
            }
        }
        for (&bp_go, bp) in &ma_plan.bone_proxies {
            let Some(&src_idx) = go_fid_to_node_idx.get(&bp_go) else {
                continue;
            };
            let tgt_idx = if bp.sub_path == "$$AVATAR" {
                Some(0usize)
            } else if let Some(hname) = unity_human_body_bone_name(bp.human_bone_id) {
                human_to_idx
                    .get(hname)
                    .copied()
                    .or_else(|| norm_to_idx.get(&normalize_ma_bone_name(hname)).copied())
            } else if !bp.sub_path.is_empty() {
                bp.sub_path
                    .rsplit('/')
                    .next()
                    .and_then(|t| name_to_idx.get(t).copied())
            } else {
                None
            };
            if let Some(tidx) = tgt_idx {
                let new_world = compute_bone_proxy_world_mat(
                    bp,
                    prefab_nodes[src_idx].node_to_world,
                    prefab_nodes[tidx].node_to_world,
                );
                prefab_nodes[src_idx].parent = Some(tidx);
                prefab_nodes[src_idx].node_to_world = new_world;
                prefab_nodes[src_idx].geometry_to_world = new_world;
            }
        }
        for (&mt_go, &(tgt_go, m_pos, m_rot, m_scl)) in &ma_plan.move_tos {
            if let (Some(&src_idx), Some(&tgt_idx)) = (
                go_fid_to_node_idx.get(&mt_go),
                go_fid_to_node_idx.get(&tgt_go),
            ) {
                let (s0, r0, p0) = prefab_nodes[src_idx]
                    .node_to_world
                    .to_scale_rotation_translation();
                let (st, rt, pt) = prefab_nodes[tgt_idx]
                    .node_to_world
                    .to_scale_rotation_translation();
                let nw = Mat4::from_scale_rotation_translation(
                    if m_scl { st } else { s0 },
                    if m_rot { rt } else { r0 },
                    if m_pos { pt } else { p0 },
                );
                prefab_nodes[src_idx].node_to_world = nw;
                prefab_nodes[src_idx].geometry_to_world = nw;
            }
        }
    }

    // Helper: apply MA static MaterialSetter & MaterialSwap overrides to a renderer's resolved material slots
    let apply_static_mat_overrides = |go_id: i64,
                                      node_name: &str,
                                      slots: &mut Vec<Option<usize>>,
                                      ensure_mat_fn: &mut dyn FnMut(&str) -> Option<usize>| {
        for ((tn, slot_idx), mat_guid) in &ma_plan.static_material_sets {
            if tn == node_name && *slot_idx < slots.len() {
                if let Some(ext_idx) = ensure_mat_fn(mat_guid) {
                    slots[*slot_idx] = Some(ext_idx);
                }
            }
        }
        if let Some(orig_guids) = ma_plan.renderer_slot_mat_guids.get(&go_id) {
            for (root_go_opt, from_guid, to_guid) in &ma_plan.static_material_swaps {
                if let Some(rg) = root_go_opt {
                    if let Some(sub) = ma_plan.go_subtree_fids.get(rg) {
                        if !sub.contains(&go_id) {
                            continue;
                        }
                    }
                }
                if let Some(to_idx) = ensure_mat_fn(to_guid) {
                    for (si, gopt) in orig_guids.iter().enumerate() {
                        if si < slots.len() && gopt.as_deref() == Some(from_guid.as_str()) {
                            slots[si] = Some(to_idx);
                        }
                    }
                }
            }
        }
    };

    let summary = FbxSceneSummary {
        nodes: prefab_nodes
            .iter()
            .map(|n| FbxNodeSummary {
                index: n.index,
                name: n.name.clone(),
                parent: n.parent,
                mesh_index: n.mesh_index,
                is_root: n.is_root,
                node_to_world: n.node_to_world,
            })
            .collect(),
    };
    let extensions_override = build_vrc_physics_and_constraints(
        &summary,
        prefab_docs_chain,
        "",
        &HashMap::new(),
    );

    // 7. Parse all SkinnedMeshRenderers (Unity YAML `.asset` Mesh) and bone-mounted prop MeshFilters
    let mut meshes: Vec<ExtraMeshInput> = Vec::new();
    let mut prop_fbx_cache: HashMap<String, Vec<super::fbx_loader::ExtractedPropMesh>> = HashMap::new();

    for smr in &smr_docs {
        if smr.body.get_bool("m_Enabled") == Some(false) {
            continue;
        }
        let go_id = smr
            .body
            .get("m_GameObject")
            .and_then(YamlValue::as_unity_ref)
            .map(|r| r.file_id)
            .unwrap_or(0);
        let Some(&node_idx) = go_fid_to_node_idx.get(&go_id) else {
            continue;
        };
        let node_name = prefab_nodes[node_idx].name.clone();
        let active = is_go_active(go_id);
        if !active && !menu_plan.keep_inactive_nodes.contains(&node_name) {
            continue;
        }
        let Some(mref) = smr.body.get("m_Mesh").and_then(YamlValue::as_unity_ref) else {
            continue;
        };
        let Some(ref mesh_guid) = mref.guid else {
            continue;
        };
        let Some(disk_path) = extracted_paths.get(mesh_guid) else {
            continue;
        };
        if !index.yaml_mesh_guids.contains(mesh_guid) {
            continue;
        }

        let parsed = parse_unity_yaml_mesh_file(disk_path)?;
        let mut mat_slots = resolve_renderer_material_slots(smr, &mut ensure_mat);
        apply_static_mat_overrides(go_id, &node_name, &mut mat_slots, &mut ensure_mat);
        let parts = parsed
            .submeshes
            .iter()
            .enumerate()
            .map(|(si, sm)| {
                let m = mat_slots
                    .get(si)
                    .copied()
                    .flatten()
                    .or_else(|| mat_slots.first().copied().flatten());
                (sm.first_index, sm.index_count, m)
            })
            .collect();

        let mut skin_bones = Vec::new();
        if let Some(bones_seq) = smr.body.get("m_Bones").and_then(YamlValue::as_seq) {
            skin_bones.reserve(bones_seq.len());
            for item in bones_seq {
                let bi = item
                    .as_unity_ref()
                    .and_then(|r| tr_fid_to_node_idx.get(&r.file_id).copied())
                    .unwrap_or(node_idx);
                skin_bones.push(bi);
            }
        }

        let mut bs_defaults: HashMap<usize, f32> = HashMap::new();
        if let Some(bs_seq) = smr.body.get("m_BlendShapeWeights").and_then(YamlValue::as_seq) {
            for (ci, item) in bs_seq.iter().enumerate() {
                if let Some(w_pct) = item.as_f32() {
                    if w_pct.abs() > 1e-4 {
                        bs_defaults.insert(ci, (w_pct / 100.0).clamp(0.0, 1.0));
                    }
                }
            }
        }
        let blendshapes = parsed
            .blendshapes
            .into_iter()
            .enumerate()
            .map(|(ci, bs)| {
                let w = bs_defaults.get(&ci).copied().unwrap_or(0.0);
                (bs.name, w, bs.deltas)
            })
            .collect();

        meshes.push(ExtraMeshInput {
            node_index: node_idx,
            node_name,
            default_visible: active,
            geometry_to_world: prefab_nodes[node_idx].node_to_world,
            positions: parsed.positions,
            normals: parsed.normals,
            uvs: parsed.uvs,
            indices: parsed.indices,
            parts,
            skin_bones,
            skin_bind_poses: parsed.bind_poses,
            bone_indices: parsed.bone_indices,
            bone_weights: parsed.bone_weights,
            blendshapes,
        });
    }

    // Merge active (or menu-toggled) static prop MeshFilters attached to prefab nodes
    for mf in &mf_docs {
        let go_id = mf
            .body
            .get("m_GameObject")
            .and_then(YamlValue::as_unity_ref)
            .map(|r| r.file_id)
            .unwrap_or(0);
        let Some(&mr) = go_mesh_renderer.get(&go_id) else {
            continue;
        };
        if mr.body.get_bool("m_Enabled") == Some(false) {
            continue;
        }
        let Some(&node_idx) = go_fid_to_node_idx.get(&go_id) else {
            continue;
        };
        let node_name = prefab_nodes[node_idx].name.clone();
        let active = is_go_active(go_id);
        if !active && !menu_plan.keep_inactive_nodes.contains(&node_name) {
            continue;
        }
        let Some(mref) = mf.body.get("m_Mesh").and_then(YamlValue::as_unity_ref) else {
            continue;
        };
        let Some(ref mesh_guid) = mref.guid else {
            continue;
        };
        let mut mat_slots = resolve_renderer_material_slots(mr, &mut ensure_mat);
        apply_static_mat_overrides(go_id, &node_name, &mut mat_slots, &mut ensure_mat);
        if let Some(extra) = load_external_prop_mesh_entry(
            index,
            mesh_guid,
            mref.file_id,
            node_idx,
            node_name,
            active,
            prefab_nodes[node_idx].node_to_world,
            &mat_slots,
            &extracted_paths,
            &mut prop_fbx_cache,
        ) {
            meshes.push(extra);
        }
    }

    let has_hints = vrc_hints.view_position.is_some()
        || !vrc_hints.viseme_names.is_empty()
        || vrc_hints.blink_blendshape_index.is_some();

    let mut blendshape_name_overrides = ma_plan.static_shape_values.clone();
    propagate_static_blendshape_syncs(&ma_plan.blendshape_syncs, &mut blendshape_name_overrides);
    let mut bone_scale_adjusters: HashMap<String, [f32; 3]> = HashMap::new();
    for (_, bname, scale) in &ma_plan.scale_adjusters {
        if !bname.is_empty() {
            bone_scale_adjusters.insert(bname.clone(), *scale);
        }
    }

    let opts = FbxLoadOptions {
        humanoid_bone_overrides: humanoid_overrides,
        inactive_nodes,
        keep_inactive_nodes: menu_plan.keep_inactive_nodes.clone(),
        blendshape_overrides: HashMap::new(),
        blendshape_name_overrides,
        bone_scale_adjusters,
        static_mesh_cuts: ma_plan.static_mesh_cuts.clone(),
        dynamic_mesh_cuts: ma_plan.dynamic_mesh_cuts.clone(),
        extracted_asset_paths: extracted_paths.clone(),
        toon_material_overrides: None,
        external_materials,
        material_name_to_external: HashMap::new(),
        node_slot_materials: HashMap::new(),
        vrc_avatar_hints: has_hints.then_some(vrc_hints),
        model_name_override: Some(display_name.to_string()),
        extensions_override,
        extra_meshes: Vec::new(),
        extra_bones: Vec::new(),
    };

    let mut model = build_model_from_prefab_scene(prefab_nodes, meshes, &opts, display_name)?;
    model.vrc_menu_json = serialize_vrc_menu_json(
        &model,
        &menu_plan,
        &mat_guid_to_ext_idx,
        &extracted_paths,
        &cache_dir,
    );

    if let Ok(mut meta_val) = serde_json::from_str::<serde_json::Value>(&model.vrm_metadata) {
        if let Some(obj) = meta_val.as_object_mut() {
            let primary_path = primary_mesh_guids
                .first()
                .and_then(|g| index.guid_to_path.get(g))
                .cloned()
                .unwrap_or_default();
            obj.insert(
                "unityPackage".into(),
                json!({
                    "fbxPath": primary_path,
                    "prefabPath": chosen_prefab.map(|p| p.path.clone()).unwrap_or_default(),
                    "candidatePrefabCount": candidate_count,
                }),
            );
        }
        model.vrm_metadata = meta_val.to_string();
    }

    Ok(model)
}

fn build_fbx_file_id_table(
    summary: &FbxSceneSummary,
    fbx_meta: &FbxMetaInfo,
) -> HashMap<i64, String> {
    let mut map: HashMap<i64, String> = HashMap::new();

    // Root entries
    for comp in ["GameObject", "Transform", "Animator"] {
        map.insert(hierarchy_file_id(comp, &[]), "<ROOT>".to_string());
    }

    // Legacy .meta recycle/internal ID table (Unity 2018 fileIdsGeneration: 1)
    for (&fid, name) in &fbx_meta.recycle_id_to_name {
        map.insert(fid, name.clone());
    }

    // Check if Unity folded a single top-level child into //RootNode/root
    let top_level_children: Vec<usize> = summary
        .nodes
        .iter()
        .filter(|n| !n.is_root && n.parent.map(|p| summary.nodes[p].is_root).unwrap_or(true))
        .map(|n| n.index)
        .collect();
    let fold_single_top = top_level_children.len() == 1 && !fbx_meta.preserve_hierarchy;

    for node in &summary.nodes {
        if node.is_root {
            continue;
        }
        let mut path_segs: Vec<&str> = Vec::new();
        let mut cur = Some(node.index);
        let mut guard = 0;
        while let Some(ci) = cur {
            let n = &summary.nodes[ci];
            if n.is_root {
                break;
            }
            path_segs.push(n.name.as_str());
            cur = n.parent;
            guard += 1;
            if guard > summary.nodes.len() + 2 {
                break;
            }
        }
        path_segs.reverse();

        let register_path = |map: &mut HashMap<i64, String>, segs: &[&str], node_name: &str| {
            for comp in [
                "GameObject",
                "Transform",
                "SkinnedMeshRenderer",
                "MeshRenderer",
                "MeshFilter",
                "Animator",
            ] {
                map.insert(hierarchy_file_id(comp, segs), node_name.to_string());
            }
        };

        register_path(&mut map, &path_segs, &node.name);
        if fold_single_top && !path_segs.is_empty() {
            register_path(&mut map, &path_segs[1..], &node.name);
        }

        if node.mesh_index.is_some() {
            map.insert(named_asset_file_id("Mesh", &node.name), node.name.clone());
        }
    }

    map
}

fn parse_array_index(prop: &str, prefix: &str) -> Option<usize> {
    let rest = prop.strip_prefix(prefix)?;
    let end = rest.find(']')?;
    rest[..end].parse::<usize>().ok()
}

/// Decodes Unity's packed little-endian hex int32 buffer (e.g. `eyelidsBlendshapes: 0f0000001000000011000000`).
fn decode_unity_hex_i32_array(hex: &str) -> Option<Vec<i32>> {
    let clean: String = hex.chars().filter(|c| !c.is_whitespace()).collect();
    if clean.len() < 8 || clean.len() % 8 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(clean.len() / 8);
    for chunk in clean.as_bytes().chunks_exact(8) {
        let s = std::str::from_utf8(chunk).ok()?;
        let b0 = u8::from_str_radix(&s[0..2], 16).ok()?;
        let b1 = u8::from_str_radix(&s[2..4], 16).ok()?;
        let b2 = u8::from_str_radix(&s[4..6], 16).ok()?;
        let b3 = u8::from_str_radix(&s[6..8], 16).ok()?;
        out.push(i32::from_le_bytes([b0, b1, b2, b3]));
    }
    Some(out)
}

fn prepare_package_cache_dir(path: &Path) -> Result<PathBuf> {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    path.to_string_lossy().hash(&mut hasher);
    if let Ok(meta) = std::fs::metadata(path) {
        meta.len().hash(&mut hasher);
        if let Ok(modified) = meta.modified() {
            modified
                .duration_since(std::time::UNIX_EPOCH)
                .ok()
                .map(|d| d.as_secs())
                .hash(&mut hasher);
        }
    }
    let dir = std::env::temp_dir()
        .join("pz_mmd_upkg_cache")
        .join(format!("{:016x}", hasher.finish()));
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_unity_eyelids_hex_array() {
        let decoded = decode_unity_hex_i32_array("0f0000001000000011000000").unwrap();
        assert_eq!(decoded, vec![15, 16, 17]);
    }

    #[test]
    fn shader_family_prioritizes_poiyomi_over_stale_liltoon_version() {
        let mut raw = UnityMaterialRaw {
            guid: "test".into(),
            name: "Manuka_face".into(),
            shader_path: String::new(),
            custom_render_queue: 2000,
            keywords: String::new(),
            textures: HashMap::new(),
            floats: HashMap::new(),
            colors: HashMap::new(),
        };
        raw.floats.insert("_lilToonVersion".into(), 32.0);
        raw.floats.insert("_PoiVersion".into(), 9.0);
        assert_eq!(detect_shader_family(&raw, "Assets/Materials/test.mat"), "poiyomi");
    }

    #[test]
    fn parses_array_indices_from_property_paths() {
        assert_eq!(
            parse_array_index("m_Materials.Array.data[2]", "m_Materials.Array.data["),
            Some(2)
        );
        assert_eq!(
            parse_array_index(
                "m_BlendShapeWeights.Array.data[15]",
                "m_BlendShapeWeights.Array.data["
            ),
            Some(15)
        );
        assert_eq!(parse_array_index("m_IsActive", "m_Materials.Array.data["), None);
    }

    #[test]
    fn skinned_mesh_avatar_fbx_beats_multiple_prop_mesh_filters() {
        let mut index = PackageIndex::default();
        index.guid_to_path.insert("avatar_fbx".into(), "Assets/Avatar.fbx".into());
        index.guid_to_path.insert("prop_fbx".into(), "Assets/Basin.fbx".into());
        index.guid_asset_size.insert("avatar_fbx".into(), 5_000_000);
        index.guid_asset_size.insert("prop_fbx".into(), 200_000);
        let prefab = r#"%YAML 1.1
--- !u!137 &10
SkinnedMeshRenderer:
  m_Mesh: {fileID: 1, guid: avatar_fbx, type: 3}
--- !u!33 &20
MeshFilter:
  m_Mesh: {fileID: 2, guid: prop_fbx, type: 3}
--- !u!33 &21
MeshFilter:
  m_Mesh: {fileID: 3, guid: prop_fbx, type: 3}
"#;
        let docs = parse_unity_documents(prefab);
        let fbx_guids = HashSet::from(["avatar_fbx".to_string(), "prop_fbx".to_string()]);
        let target = resolve_prefab_target(&index, "pf", &docs, &fbx_guids, 0);
        assert_eq!(target, Some(PrefabMeshTarget::Fbx("avatar_fbx".to_string())));
    }

    #[test]
    fn unity_yaml_mesh_prefab_beats_prop_fbx_mesh_filter() {
        let mut index = PackageIndex::default();
        index.guid_to_path.insert("body_mesh".into(), "Assets/Body.asset".into());
        index.guid_to_path.insert("prop_fbx".into(), "Assets/Basin.fbx".into());
        index.yaml_mesh_guids.insert("body_mesh".into());
        let prefab = r#"%YAML 1.1
--- !u!137 &10
SkinnedMeshRenderer:
  m_Mesh: {fileID: 4300000, guid: body_mesh, type: 2}
--- !u!33 &20
MeshFilter:
  m_Mesh: {fileID: 2, guid: prop_fbx, type: 3}
--- !u!33 &21
MeshFilter:
  m_Mesh: {fileID: 3, guid: prop_fbx, type: 3}
"#;
        let docs = parse_unity_documents(prefab);
        let fbx_guids = HashSet::from(["prop_fbx".to_string()]);
        let target = resolve_prefab_target(&index, "pf", &docs, &fbx_guids, 0);
        assert_eq!(
            target,
            Some(PrefabMeshTarget::UnityYamlMesh(vec!["body_mesh".to_string()]))
        );
    }

    #[test]
    fn parse_unity_material_reads_valid_keywords_sequence() {
        let index = PackageIndex::default();
        let mat_yaml = r#"%YAML 1.1
--- !u!21 &2100000
Material:
  m_Name: SkinMToon
  m_ValidKeywords:
  - MTOON_OUTLINE_WIDTH_WORLD
  - _ALPHATEST_ON
  m_CustomRenderQueue: 2450
  m_SavedProperties:
    m_Floats:
    - _ShadeToony: 0.9
"#;
        let raw = parse_unity_material("mat1", mat_yaml, &index).unwrap();
        assert!(raw.keywords.contains("_ALPHATEST_ON"));
        assert_eq!(detect_shader_family(&raw, "Assets/Skin.asset"), "mtoon");
    }

    #[test]
    fn liltoon_premultiplied_transparent_is_blend_while_cutout_hair_stays_mask() {
        let index = PackageIndex::default();
        let extracted = HashMap::new();
        let cache = std::env::temp_dir();

        // faafaa Body_Alpha.mat: lilToonTransparent with SrcBlend=1, DstBlend=10, ZWrite=1, Queue=-1
        let body_alpha_yaml = r#"%YAML 1.1
--- !u!21 &2100000
Material:
  m_Name: Body_Alpha
  m_CustomRenderQueue: -1
  m_SavedProperties:
    m_Floats:
    - _AlphaMaskMode: 0
    - _Cutoff: 0.001
    - _SrcBlend: 1
    - _DstBlend: 10
    - _TransparentMode: 0
    - _ZWrite: 1
    - _OutlineWidth: 0.08
    - _ShadowBorder: 0.5
"#;
        let raw_ba = parse_unity_material("ba", body_alpha_yaml, &index).unwrap();
        let mat_ba = normalize_unity_material(&raw_ba, "Assets/Body_Alpha.mat", &extracted, &cache);
        assert_eq!(mat_ba.alpha_mode, 3, "Body_Alpha must be BLEND");
        assert_eq!(mat_ba.render_queue, 3000);
        assert!(!mat_ba.toon.use_outline);

        // faafaa Hair_Alpha.mat: transparent bangs with Queue=2465, Src=1, Dst=10, Cutoff=-0.001
        let hair_alpha_yaml = r#"%YAML 1.1
--- !u!21 &2100000
Material:
  m_Name: Hair_Alpha
  m_CustomRenderQueue: 2465
  m_SavedProperties:
    m_Floats:
    - _AlphaMaskMode: 0
    - _Cutoff: -0.001
    - _SrcBlend: 1
    - _DstBlend: 10
    - _TransparentMode: 0
    - _ZWrite: 1
    - _ShadowBorder: 0.5
"#;
        let raw_ha = parse_unity_material("ha", hair_alpha_yaml, &index).unwrap();
        let mat_ha = normalize_unity_material(&raw_ha, "Assets/Hair_Alpha.mat", &extracted, &cache);
        assert_eq!(mat_ha.alpha_mode, 3, "Hair_Alpha must be BLEND");
        assert_eq!(mat_ha.render_queue, 2465);

        // MANUKA Manuka_hair.mat: cutout queue 2450 with Cutoff=0.5 should remain MASK
        let manuka_hair_yaml = r#"%YAML 1.1
--- !u!21 &2100000
Material:
  m_Name: Manuka_hair
  m_CustomRenderQueue: 2450
  m_SavedProperties:
    m_Floats:
    - _AlphaMaskMode: 0
    - _Cutoff: 0.5
    - _SrcBlend: 5
    - _DstBlend: 10
    - _TransparentMode: 0
    - _ZWrite: 1
    - _ShadowBorder: 0.5
"#;
        let raw_mh = parse_unity_material("mh", manuka_hair_yaml, &index).unwrap();
        let mat_mh = normalize_unity_material(&raw_mh, "Assets/Manuka_hair.mat", &extracted, &cache);
        assert_eq!(mat_mh.alpha_mode, 2, "Manuka_hair cutout queue with cutoff=0.5 must stay MASK");
    }

    #[test]
    fn mtoon_material_reads_outline_width_texture_and_preserves_thin_width() {
        let index = PackageIndex::default();
        let mut extracted = HashMap::new();
        let dummy_mask = std::env::temp_dir().join("pz_mmd_test_mtoon_outline_mask.png");
        let _ = std::fs::write(&dummy_mask, b"");
        extracted.insert("mask_guid".to_string(), dummy_mask.clone());

        let mtoon_face_yaml = r#"%YAML 1.1
--- !u!21 &2100000
Material:
  m_Name: N00_000_00_Face_00_SKIN
  m_ValidKeywords:
  - MTOON_OUTLINE_WIDTH_WORLD
  - _ALPHATEST_ON
  m_CustomRenderQueue: 2450
  m_SavedProperties:
    m_TexEnvs:
    - _OutlineWidthTexture:
        m_Texture: {fileID: 2800000, guid: mask_guid, type: 3}
    m_Floats:
    - _BlendMode: 1
    - _Cutoff: 0.5
    - _OutlineWidth: 0.06
    - _OutlineWidthMode: 1
    - _ShadeToony: 0.9
"#;
        let raw = parse_unity_material("face_mtoon", mtoon_face_yaml, &index).unwrap();
        let mat = normalize_unity_material(&raw, "Assets/Face.asset", &extracted, &std::env::temp_dir());
        let tp = &mat.toon;
        assert_eq!(tp.shader_family, "mtoon");
        assert!(tp.use_outline);
        assert!(
            tp.outline_width < 0.15,
            "thin MToon face outline should not be clamped up to 0.25, got {}",
            tp.outline_width
        );
        assert!(
            tp.outline_width_mask.ends_with("pz_mmd_test_mtoon_outline_mask.png"),
            "MToon _OutlineWidthTexture should be bound to outline_width_mask, got '{}'",
            tp.outline_width_mask
        );
        let _ = std::fs::remove_file(&dummy_mask);
    }

    #[test]
    fn mtoon_opaque_ignores_color_alpha_while_cutout_preserves_zero_alpha() {
        let index = PackageIndex::default();
        let extracted = HashMap::new();
        let cache = std::env::temp_dir();

        // Basin material: MToon _BlendMode=0 (Opaque) with _Color.a=0 -> must render opaque with alpha=1.0
        let opaque_yaml = r#"%YAML 1.1
--- !u!21 &2100000
Material:
  m_Name: Accessory_StrawHat_01_CLOTH_02
  m_CustomRenderQueue: -1
  m_SavedProperties:
    m_Floats:
    - _BlendMode: 0
    - _SrcBlend: 1
    - _DstBlend: 0
    - _ZWrite: 1
    - _ShadeToony: 0.9
    m_Colors:
    - _Color: {r: 1, g: 1, b: 1, a: 0}
"#;
        let raw_op = parse_unity_material("op", opaque_yaml, &index).unwrap();
        let mat_op = normalize_unity_material(&raw_op, "Assets/Basin.asset", &extracted, &cache);
        assert_eq!(mat_op.alpha_mode, 1, "MToon _BlendMode=0 must be OPAQUE");
        assert!((mat_op.base_color[3] - 1.0).abs() < 1e-5, "MToon Opaque must ignore _Color.a=0");

        // TopHairOff material: MToon _BlendMode=1 (Cutout) with _Color.a=0 -> stays MASK with alpha=0.0
        let cutout_yaml = r#"%YAML 1.1
--- !u!21 &2100000
Material:
  m_Name: TopHairOff
  m_CustomRenderQueue: 2450
  m_SavedProperties:
    m_Floats:
    - _BlendMode: 1
    - _Cutoff: 0.5
    - _SrcBlend: 1
    - _DstBlend: 0
    - _ZWrite: 1
    - _ShadeToony: 0.9
    m_Colors:
    - _Color: {r: 1, g: 1, b: 1, a: 0}
"#;
        let raw_co = parse_unity_material("co", cutout_yaml, &index).unwrap();
        let mat_co = normalize_unity_material(&raw_co, "Assets/TopHairOff.asset", &extracted, &cache);
        assert_eq!(mat_co.alpha_mode, 2, "MToon _BlendMode=1 must stay MASK");
        assert!(mat_co.base_color[3].abs() < 1e-5, "MToon Cutout must preserve _Color.a=0 for hide swaps");
    }

    #[test]
    fn nested_child_prefab_is_not_treated_as_variant_parent_and_base_prefab_beats_limit() {
        let mut index = PackageIndex::default();
        index.guid_to_path.insert("fbx1".into(), "Assets/Avatar/kaguya.fbx".into());
        index.guid_to_meta.insert("fbx1".into(), "humanDescription:\n  human:\n  - humanName: Hips\n".into());
        index.guid_to_path.insert("cloth".into(), "Assets/Avatar/cloth/kaguya_cloth.prefab".into());
        index.guid_to_text.insert("cloth".into(), "%YAML 1.1\n--- !u!1 &1\nGameObject:\n  m_Name: cloth\n".into());

        let main_prefab = r#"%YAML 1.1
--- !u!1001 &10
PrefabInstance:
  m_Modification:
    m_TransformParent: {fileID: 999}
  m_SourcePrefab: {fileID: 100100000, guid: cloth, type: 3}
--- !u!1001 &20
PrefabInstance:
  m_Modification:
    m_TransformParent: {fileID: 0}
  m_SourcePrefab: {fileID: 100100000, guid: fbx1, type: 3}
--- !u!114 &30
MonoBehaviour:
  ViewPosition: {x: 0, y: 1, z: 0}
  VisemeBlendShapes: []
"#;
        index.guid_to_path.insert("p_main".into(), "Assets/Avatar/kaguya.prefab".into());
        index.guid_to_text.insert("p_main".into(), main_prefab.into());
        index.guid_to_path.insert("p_limit".into(), "Assets/Avatar/kaguya limit.prefab".into());
        index.guid_to_text.insert("p_limit".into(), main_prefab.into());

        let chain = collect_prefab_variant_chain(&index, "p_main");
        assert_eq!(chain, vec!["p_main".to_string()], "child prefab with non-zero m_TransformParent must not enter variant chain");

        let candidates = discover_candidate_prefabs(&index);
        assert_eq!(candidates.first().map(|c| c.name.as_str()), Some("kaguya"));
    }

    #[test]
    #[ignore]
    fn probe_local_kaguya_unitypackage() {
        let pkg = Path::new(r"C:\Users\LittleFoxTail\Zomboid\PZ_MMD\MMD_Model\kaguya\kaguya.unitypackage");
        if !pkg.exists() {
            return;
        }
        let prefabs = list_unitypackage_prefabs(pkg).expect("list prefabs");
        println!("Top 5 prefabs:");
        for p in prefabs.iter().take(5) {
            println!("  score={} name={} path={}", p.score, p.name, p.path);
        }
        let mut model = load_unitypackage(pkg, None).expect("load kaguya");
        let meta_val: serde_json::Value = serde_json::from_str(&model.vrm_metadata).unwrap_or_default();
        println!("VRM runtime meta: {}", meta_val.get("runtime").unwrap_or(&serde_json::Value::Null));
        let dump_tail_tips = |tag: &str, m: &MmdModel| {
            println!("--- {} ---", tag);
            for i in 0..m.bone_manager.bone_count() {
                if let Some(b) = m.bone_manager.get_bone(i) {
                    if matches!(b.name.as_str(), "tail.007" | "tail.016" | "tail.025" | "tail.034" | "tail.043" | "tail.052" | "tail.061" | "tail.070" | "tail.079" | "ear_L" | "ear_R") {
                        let p = b.position();
                        println!("  bone {:12} world=({:+.3}, {:+.3}, {:+.3})", b.name, p.x, p.y, p.z);
                    }
                }
            }
        };
        dump_tail_tips("default (Vertical=-1)", &model);
        model.set_vrc_parameters(&[("kaguya tail Vertical".to_string(), 0.0)]);
        model.begin_animation();
        model.update_node_animation(false);
        model.update_node_animation(true);
        dump_tail_tips("Vertical=0 (de.anim)", &model);
        model.set_vrc_parameters(&[("kaguya tail Vertical".to_string(), 1.0)]);
        model.begin_animation();
        model.update_node_animation(false);
        model.update_node_animation(true);
        dump_tail_tips("Vertical=+1 (up.anim)", &model);
        model.set_vrc_parameters(&[("kaguya tail Vertical".to_string(), 0.0), ("kaguya tail Count".to_string(), 0.0)]);
        model.begin_animation();
        model.update_node_animation(false);
        model.update_node_animation(true);
        dump_tail_tips("Count=0", &model);

        for bs in [0.0f32, 0.5, 1.0] {
            model.set_vrc_parameters(&[("BreastSize".to_string(), bs)]);
            model.update_morph_animation();
            let active_bs: Vec<String> = (0..model.morph_manager.morph_count())
                .filter_map(|mi| {
                    let w = model.morph_manager.get_morph_weight(mi);
                    let m = model.morph_manager.get_morph(mi)?;
                    if m.name.to_ascii_lowercase().contains("breast") && w > 1e-3 {
                        Some(format!("{}={:.2}", m.name, w))
                    } else {
                        None
                    }
                })
                .collect();
            println!("BreastSize={:.1} -> active morphs ({}): {:?}", bs, active_bs.len(), active_bs);
        }
        println!("Loaded submeshes ({}):", model.submeshes.len());
        for (i, sm) in model.submeshes.iter().enumerate() {
            let mat = model.materials.get(sm.material_id as usize);
            let mat_name = mat.map(|m| m.name.as_str()).unwrap_or("<none>");
            println!("  [{}] node={:?} mat={:?} def_vis={} tris={}", i, sm.node_name, mat_name, sm.default_visible, sm.index_count / 3);
        }
        let toon_val: serde_json::Value = serde_json::from_str(&model.toon_materials_json).unwrap_or_default();
        if let Some(mats) = toon_val.get("materials").and_then(|v| v.as_array()) {
            let mut found_eyes = false;
            for m in mats {
                let name = m.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let em = m.get("emissionTex").and_then(|v| v.as_str()).unwrap_or("");
                if name.eq_ignore_ascii_case("eyes") || !em.is_empty() {
                    println!("TOON MAT {:?} emissionTex={:?}", name, em);
                }
                assert!(!em.to_ascii_lowercase().ends_with(".psd"), "raw .psd leaked into emissionTex for {}", name);
                if name.eq_ignore_ascii_case("eyes") {
                    found_eyes = true;
                    assert!(em.ends_with("_emmask.png"), "expected eyes emissionTex to be masked PNG, got {:?}", em);
                    assert!(Path::new(em).is_file(), "eyes emissionTex file missing: {:?}", em);
                }
            }
            assert!(found_eyes, "expected to find eyes toon material");
        }
        let ear_path = Path::new(r"C:\Users\LittleFoxTail\AppData\Local\Temp\pz_mmd_upkg_cache\89ef10e65c1bdbc5\8c48364de727fbb4aad3b2c7d92935ba.fbx");
        if ear_path.exists() {
            if let Ok(ms) = extract_prop_fbx_meshes(ear_path) {
                for m in &ms {
                    println!("EAR MESH node={:?} path={:?} bones={:?} ancs={:?}", m.node_name, m.node_path, m.skin_bone_names, m.skin_bone_ancestors.iter().map(|a| a.iter().map(|x| x.0.as_str()).collect::<Vec<_>>()).collect::<Vec<_>>());
                }
            }
        }
        let tail_path = Path::new(r"C:\Users\LittleFoxTail\AppData\Local\Temp\pz_mmd_upkg_cache\89ef10e65c1bdbc5\ddb4e052abc11b447a69ee5354b231e8.fbx");
        if tail_path.exists() {
            if let Ok(ms) = extract_prop_fbx_meshes(tail_path) {
                for m in &ms {
                    println!("TAIL MESH node={:?} path={:?} bones_cnt={} sample_bones={:?}", m.node_name, m.node_path, m.skin_bone_names.len(), &m.skin_bone_names[..m.skin_bone_names.len().min(10)]);
                }
            }
        }
        let menu_val: serde_json::Value = serde_json::from_str(&model.vrc_menu_json).unwrap_or_default();
        let controls = menu_val.get("controls").and_then(|v| v.as_array());
        println!("VRC menu controls ({}):", controls.map(|c| c.len()).unwrap_or(0));
        if let Some(arr) = controls {
            for c in arr {
                println!(
                    "  [{}] {} ({}) param={} submeshes={:?} morphs={}",
                    c.get("category").and_then(|v| v.as_str()).unwrap_or(""),
                    c.get("name").and_then(|v| v.as_str()).unwrap_or(""),
                    c.get("kind").and_then(|v| v.as_str()).unwrap_or(""),
                    c.get("param").and_then(|v| v.as_str()).unwrap_or(""),
                    c.get("submeshes"),
                    c.get("morphs").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0),
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn probe_local_repi_unitypackage() {
        let pkg = Path::new(r"C:\Users\LittleFoxTail\Zomboid\PZ_MMD\MMD_Model\Repi_1.01\Repi_1.01.unitypackage");
        if !pkg.exists() {
            println!("Skip: {:?} not found", pkg);
            return;
        }
        let mut model = load_unitypackage(pkg, None).expect("load Repi_1.01.unitypackage");
        println!("Repi materials ({}), morphs ({}), vrc_fx_pose={}, vrc_action_runtime={}:", model.materials.len(), model.morph_manager.morph_count(), model.vrc_fx_pose.is_some(), model.vrc_action_runtime.is_some());
        for &idx in &[27usize, 525, 604, 522, 528, 609, 417, 284, 285, 288] {
            if let Some(m) = model.morph_manager.get_morph(idx) {
                let max_d = m.vertex_offsets.iter().map(|o| o.offset.length()).fold(0.0f32, f32::max);
                println!("  morph[{}] name={:?} type={:?} v_offsets={} max_delta={:.5}", idx, m.name, m.morph_type, m.vertex_offsets.len(), max_d);
            }
        }
        if let Some(mut fx) = model.vrc_fx_pose.clone() {
            println!("  fx active_params={:?}", fx.active_params());
            let m_ov = fx.morph_overrides().to_vec();
            println!("  fx morph_overrides len={} sample={:?}", m_ov.len(), &m_ov[..m_ov.len().min(20)]);
        }
        for (i, m) in model.materials.iter().enumerate() {
            println!("  [{}] name={:?} tex_idx={}", i, m.name, m.texture_index);
        }
        let menu_val: serde_json::Value = serde_json::from_str(&model.vrc_menu_json).unwrap_or_default();
        let controls = menu_val.get("controls").and_then(|v| v.as_array());
        println!("Repi VRC menu controls ({}):", controls.map(|c| c.len()).unwrap_or(0));
        if let Some(arr) = controls {
            for c in arr {
                println!(
                    "  [{}] {} ({}) param={} val={:?} submeshes={:?} morphs={}",
                    c.get("category").and_then(|v| v.as_str()).unwrap_or(""),
                    c.get("name").and_then(|v| v.as_str()).unwrap_or(""),
                    c.get("kind").and_then(|v| v.as_str()).unwrap_or(""),
                    c.get("param").and_then(|v| v.as_str()).unwrap_or(""),
                    c.get("value"),
                    c.get("submeshes"),
                    c.get("morphOps").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0),
                );
                if c.get("param").and_then(|v| v.as_str()) == Some("SYNC_EM_EMOTE") {
                    println!("    raw={}", c);
                }
            }
            let actions: Vec<&serde_json::Value> = arr
                .iter()
                .filter(|c| c.get("kind").and_then(|v| v.as_str()) == Some("action"))
                .collect();
            println!("Repi Action controls ({}):", actions.len());
            for a in &actions {
                println!(
                    "  action id={:?} name={:?} cat={:?}",
                    a.get("id").and_then(|v| v.as_str()).unwrap_or(""),
                    a.get("name").and_then(|v| v.as_str()).unwrap_or(""),
                    a.get("category").and_then(|v| v.as_str()).unwrap_or(""),
                );
            }
            assert!(actions.len() >= 2, "Expected at least Standing AFK & Sitting AFK");
            let first_id = actions[0].get("id").and_then(|v| v.as_str()).unwrap();
            model.set_vrc_action(first_id, true);
            assert!(model.is_vrc_action_active());
            for _ in 0..30 {
                model.tick_animation_measured(0.1, false, false);
            }
            let hips_idx = model.bone_manager.find_bone_by_name("下半身").unwrap();
            let hips = model.bone_manager.get_bone(hips_idx).unwrap();
            let l_up_leg = model.bone_manager.find_bone_by_name("左足").and_then(|i| model.bone_manager.get_bone(i)).map(|b| b.position()).unwrap();
            let l_lo_leg = model.bone_manager.find_bone_by_name("左ひざ").and_then(|i| model.bone_manager.get_bone(i)).map(|b| b.position()).unwrap();
            let l_foot = model.bone_manager.find_bone_by_name("左足首").and_then(|i| model.bone_manager.get_bone(i)).map(|b| b.position()).unwrap();
            let head = model.bone_manager.find_bone_by_name("頭").and_then(|i| model.bone_manager.get_bone(i)).map(|b| b.position()).unwrap();
            let l_arm = model.bone_manager.find_bone_by_name("左腕").and_then(|i| model.bone_manager.get_bone(i)).map(|b| b.initial_position).unwrap();
            let r_arm = model.bone_manager.find_bone_by_name("右腕").and_then(|i| model.bone_manager.get_bone(i)).map(|b| b.initial_position).unwrap();
            println!(
                "  after 3.0s of {}: hips_t={:?} hips_r={:?}",
                first_id, hips.animation_translate, hips.animation_rotate
            );
            println!(
                "  init l_arm={:?} r_arm={:?} | posed l_up_leg={:?} l_knee={:?} l_foot={:?} head={:?}",
                l_arm, r_arm, l_up_leg, l_lo_leg, l_foot, head
            );
            // After pz_replacement facing (-90 deg Y), model +Z forward maps to world -X.
            let facing = glam::Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2);
            let fwd = facing * (l_arm - r_arm).cross(glam::Vec3::Y).normalize();
            let knee_fwd = (l_lo_leg - l_up_leg).dot(fwd);
            let calf_down = l_lo_leg.y - l_foot.y;
            println!("  world_fwd={:?} knee_fwd={:.3} calf_down={:.3}", fwd, knee_fwd, calf_down);
            assert!(knee_fwd > 2.5, "Expected knee in front of hip during Sitting AFK, got {:.3}", knee_fwd);
            assert!(calf_down > 2.5, "Expected foot below knee during Sitting AFK, got {:.3}", calf_down);
            // Advance further into Looping (past 5.25s Enter clip) and verify FX AFK loop keeps eyes closed
            for _ in 0..40 {
                model.tick_animation_measured(0.1, false, false);
            }
            let blink_w = (0..model.morph_manager.morph_count())
                .filter_map(|i| {
                    let m = model.morph_manager.get_morph(i)?;
                    let ml = m.name.to_ascii_lowercase();
                    if ml.contains("vrc.blink") || ml.contains("eye_close") {
                        Some((m.name.clone(), model.morph_manager.get_morph_weight(i)))
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>();
            println!("  looping AFK blink/eye_close morphs: {:?}", blink_w);
            assert!(
                blink_w.iter().any(|(_, w)| *w > 0.9),
                "Expected AFK looping phase to keep eyes closed via FX FaceEmote_AFK, got {:?}",
                blink_w
            );
            model.set_vrc_action("", false);
            assert!(!model.is_vrc_action_active());
        }
    }

    #[test]
    #[ignore]
    fn probe_local_riru_afk_physbone_toggles() {
        let path = std::path::Path::new(
            r"C:\Users\LittleFoxTail\Zomboid\PZ_MMD\MMD_Model\RIRU_v1.01\RIRU_v1.01.unitypackage",
        );
        if !path.exists() {
            println!("RIRU package not found, skipping");
            return;
        }
        let mut model = load_unitypackage(path, None).expect("load RIRU");
        let spring_data = &model.vrm_extensions.as_ref().expect("vrm_extensions").spring_bones;
        let mut saw_normal_skirt = false;
        let mut saw_normal_tail = false;
        let mut saw_afk_skirt = false;
        let mut saw_afk_tail = false;
        for (idx, s) in spring_data.springs.iter().enumerate() {
            let p = s.owner_path.as_deref().unwrap_or("<none>");
            let g0 = s.joints.first().map(|j| j.gravity_power).unwrap_or(0.0);
            if p.contains("Skirt") || p.contains("Dress") || p.contains("Tail") || p.contains("AFKPB") {
                println!(
                    "  spring[{}]: owner_path={:?} def_go={} def_comp={} joints={} g={:.3}",
                    idx, p, s.default_go_active, s.default_component_enabled, s.joints.len(), g0
                );
            }
            if p == "Armature/Hips/Gleipnir_Sailor_Dress_Root" && s.default_go_active && s.default_component_enabled {
                saw_normal_skirt = true;
            }
            if p == "Armature/Hips/RIRU_Tail_Root" && s.default_go_active && s.default_component_enabled {
                saw_normal_tail = true;
            }
            if p == "Armature/RIRU_AFKPB/Skirt_PB" && !s.default_go_active && !s.default_component_enabled && g0.abs() < 1e-4 {
                saw_afk_skirt = true;
            }
            if p == "Armature/RIRU_AFKPB/Tail_PB" && !s.default_go_active && !s.default_component_enabled && g0.abs() < 1e-4 {
                saw_afk_tail = true;
            }
        }
        assert!(saw_normal_skirt, "Missing normal Gleipnir_Sailor_Dress_Root PhysBone");
        assert!(saw_normal_tail, "Missing normal RIRU_Tail_Root PhysBone");
        assert!(saw_afk_skirt, "Missing zero-gravity AFK Skirt_PB PhysBone");
        assert!(saw_afk_tail, "Missing zero-gravity AFK Tail_PB PhysBone");

        let menu_val: serde_json::Value = serde_json::from_str(&model.vrc_menu_json).unwrap();
        let arr = menu_val.get("controls").and_then(|v| v.as_array()).expect("controls");
        let afk_id = arr
            .iter()
            .find(|c| c.get("kind").and_then(|v| v.as_str()) == Some("action"))
            .and_then(|c| c.get("id").and_then(|v| v.as_str()))
            .expect("RIRU AFK action")
            .to_string();
        model.set_vrc_action(&afk_id, true);
        for _ in 0..20 {
            model.tick_animation_measured(0.05, false, false);
        }
        let mut toggles = Vec::new();
        model.vrc_action_runtime.as_ref().unwrap().evaluate_toggles(&mut toggles);
        println!("  AFK runtime toggles ({}): {:?}", toggles.len(), toggles);
        assert!(toggles.iter().any(|&(p, is_go, v)| p == "Armature/Hips/Gleipnir_Sailor_Dress_Root" && !is_go && !v));
        assert!(toggles.iter().any(|&(p, is_go, v)| p == "Armature/Hips/RIRU_Tail_Root" && !is_go && !v));
        assert!(toggles.iter().any(|&(p, is_go, v)| p == "Armature/RIRU_AFKPB/Skirt_PB" && is_go && v));
        assert!(toggles.iter().any(|&(p, is_go, v)| p == "Armature/RIRU_AFKPB/Skirt_PB" && !is_go && v));
        assert!(toggles.iter().any(|&(p, is_go, v)| p == "Armature/RIRU_AFKPB/Tail_PB" && is_go && v));
        assert!(toggles.iter().any(|&(p, is_go, v)| p == "Armature/RIRU_AFKPB/Tail_PB" && !is_go && v));
        model.set_vrc_action("", false);
    }
}
