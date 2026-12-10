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
use image::GenericImageView;
use serde_json::json;

use super::fbx_loader::{
    load_fbx_with_resolver, ExternalMaterial, FbxLoadOptions, FbxSceneSummary, VrcAvatarHints,
};
use super::runtime::MmdModel;
use super::toon_material::ToonMaterialParams;
use super::unity_ids::{hierarchy_file_id, named_asset_file_id};
use super::unity_yaml::{parse_unity_documents, parse_yaml_single, UnityDocument, UnityRef, YamlValue};
use super::vrc_avatar_extras::{
    build_vrc_physics_and_constraints, parse_vrc_menu_plan, serialize_vrc_menu_json,
    ParsedVrcMenuPlan,
};
use crate::{MmdError, Result};

const MAX_TEXT_ASSET_BYTES: u64 = 32 * 1024 * 1024;
const MAX_VARIANT_DEPTH: usize = 8;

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
}

#[derive(Default)]
struct PackageIndex {
    guid_to_path: HashMap<String, String>,
    guid_to_meta: HashMap<String, String>,
    guid_to_text: HashMap<String, String>,
    guid_asset_size: HashMap<String, u64>,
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
    let pkg_path = path.as_ref();
    let index = scan_package_index(pkg_path)?;

    let candidates = discover_candidate_prefabs(&index);
    let chosen_prefab = select_prefab(&candidates, prefab_selector)?;

    let (fbx_guid, prefab_chain_guids, display_name) = if let Some(prefab) = chosen_prefab {
        let chain = collect_prefab_variant_chain(&index, &prefab.guid);
        (prefab.fbx_guid.clone(), chain, prefab.name.clone())
    } else {
        // Fallback: package without avatar prefab -> pick largest .fbx directly
        let fbx_guid = find_largest_fbx_guid(&index).ok_or_else(|| {
            MmdError::UnityPackageParse("unitypackage 中未找到有效的 .fbx 模型资产".into())
        })?;
        let stem = index
            .guid_to_path
            .get(&fbx_guid)
            .and_then(|p| Path::new(p).file_stem())
            .and_then(|s| s.to_str())
            .unwrap_or("unitypackage_avatar")
            .to_string();
        (fbx_guid, Vec::new(), stem)
    };

    let fbx_meta = index
        .guid_to_meta
        .get(&fbx_guid)
        .map(|s| parse_fbx_meta(s))
        .unwrap_or_default();

    // Pre-parse all prefab documents in base -> derived order
    let prefab_docs_chain: Vec<(String, Vec<UnityDocument>)> = prefab_chain_guids
        .iter()
        .filter_map(|g| {
            index
                .guid_to_text
                .get(g)
                .map(|txt| (g.clone(), parse_unity_documents(txt)))
        })
        .collect();

    // Collect every material GUID referenced by `.fbx.meta` externalObjects or the prefab chain
    let mut referenced_mat_guids: HashSet<String> = HashSet::new();
    for guid in fbx_meta.external_materials.values() {
        referenced_mat_guids.insert(guid.clone());
    }
    for (_, docs) in &prefab_docs_chain {
        collect_referenced_material_guids(docs, &mut referenced_mat_guids);
    }

    // Parse all referenced `.mat` files and find all referenced texture GUIDs
    let mut parsed_mats: HashMap<String, UnityMaterialRaw> = HashMap::new();
    let mut needed_binary_guids: HashSet<String> = HashSet::new();
    needed_binary_guids.insert(fbx_guid.clone());

    for mat_guid in &referenced_mat_guids {
        if let Some(mat_text) = index.guid_to_text.get(mat_guid) {
            if let Some(raw) = parse_unity_material(mat_guid, mat_text, &index) {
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

    // Also pre-collect any VRCExpressionsMenu icon PNG GUIDs so they extract in the same single pass
    let pre_menu_plan = parse_vrc_menu_plan(
        &prefab_docs_chain,
        &index.guid_to_path,
        &index.guid_to_text,
        &HashSet::new(),
        &HashMap::new(),
    );
    for ig in &pre_menu_plan.icon_guids {
        if index.guid_to_path.contains_key(ig) {
            needed_binary_guids.insert(ig.clone());
        }
    }

    // Extract ONLY the chosen FBX + referenced textures + menu icons into a deterministic cache folder
    let cache_dir = prepare_package_cache_dir(pkg_path)?;
    let extracted_paths = extract_needed_assets(pkg_path, &index, &needed_binary_guids, &cache_dir)?;

    let fbx_disk_path = extracted_paths.get(&fbx_guid).ok_or_else(|| {
        MmdError::UnityPackageParse(format!("无法从 unitypackage 提取 FBX 资产 ({})", fbx_guid))
    })?;

    // Single-pass FBX load with unitypackage resolver callback
    let mut resolved_menu_plan: Option<ParsedVrcMenuPlan> = None;
    let mut model = load_fbx_with_resolver(fbx_disk_path, |summary| {
        let (opts, plan) = build_fbx_options_from_package(
            summary,
            &index,
            &fbx_guid,
            &fbx_meta,
            &prefab_docs_chain,
            &parsed_mats,
            &extracted_paths,
            &cache_dir,
            &display_name,
        )?;
        resolved_menu_plan = Some(plan);
        Ok(opts)
    })?;

    if let Some(ref plan) = resolved_menu_plan {
        model.vrc_menu_json = serialize_vrc_menu_json(&model, plan, &extracted_paths, &cache_dir);
    }

    // Annotate VRM/FBX metadata with unitypackage provenance
    if let Ok(mut meta_val) = serde_json::from_str::<serde_json::Value>(&model.vrm_metadata) {
        if let Some(obj) = meta_val.as_object_mut() {
            obj.insert("format".into(), json!("pz-unitypackage-v1"));
            obj.insert(
                "unityPackage".into(),
                json!({
                    "fbxPath": index.guid_to_path.get(&fbx_guid).cloned().unwrap_or_default(),
                    "prefabPath": chosen_prefab.map(|p| p.path.clone()).unwrap_or_default(),
                    "candidatePrefabCount": candidates.len(),
                }),
            );
        }
        model.vrm_metadata = meta_val.to_string();
    }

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
    let file = File::open(pkg_path)?;
    let gz = GzDecoder::new(BufReader::new(file));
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
                if !definitely_binary && size > 0 && size <= MAX_TEXT_ASSET_BYTES {
                    // Peek first 64 bytes: Unity text assets are UTF-8 YAML (`%YAML` / `fileFormatVersion` / ASCII)
                    let head_len = (size as usize).min(64);
                    let mut head = vec![0u8; head_len];
                    entry_reader.read_exact(&mut head)?;
                    let looks_text = looks_like_unity_yaml_header(&head);
                    if looks_text {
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

    Ok(index)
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
        return Ok(result);
    }

    let file = File::open(pkg_path)?;
    let gz = GzDecoder::new(BufReader::new(file));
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
        let Some(fbx_guid) = resolve_prefab_fbx_guid(index, guid, &docs, &fbx_guids, 0) else {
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
        // Prefer shallower paths (main avatar prefabs usually sit near the top of the folder)
        let depth = path.matches('/').count() as i32;
        score -= depth;

        out.push(UnityPackagePrefabInfo {
            guid: guid.clone(),
            path: path.clone(),
            name,
            fbx_path: index.guid_to_path.get(&fbx_guid).cloned().unwrap_or_default(),
            fbx_guid,
            has_vrc_descriptor: has_vrc,
            shader_hint,
            score,
        });
    }

    out.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.path.cmp(&b.path)));
    out
}

fn resolve_prefab_fbx_guid(
    index: &PackageIndex,
    _prefab_guid: &str,
    docs: &[UnityDocument],
    fbx_guids: &HashSet<String>,
    depth: usize,
) -> Option<String> {
    if depth >= MAX_VARIANT_DEPTH {
        return None;
    }

    // 1. Direct PrefabInstance targeting an FBX GUID
    let mut nested_prefab_guids = Vec::new();
    for doc in docs {
        if doc.class_id == 1001 {
            if let Some(src) = doc.body.get("m_SourcePrefab").and_then(YamlValue::as_unity_ref) {
                if let Some(ref g) = src.guid {
                    if fbx_guids.contains(g) {
                        return Some(g.clone());
                    }
                    if index.guid_to_text.contains_key(g) {
                        nested_prefab_guids.push(g.clone());
                    }
                }
            }
            // Fallback: scan modification targets for FBX GUIDs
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
                                return Some(g.clone());
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Unpacked SkinnedMeshRenderer / MeshFilter referencing an FBX mesh
    let mut mesh_guid_counts: HashMap<String, usize> = HashMap::new();
    for doc in docs {
        if doc.class_id == 137 || doc.class_id == 33 {
            if let Some(mref) = doc.body.get("m_Mesh").and_then(YamlValue::as_unity_ref) {
                if let Some(ref g) = mref.guid {
                    if fbx_guids.contains(g) {
                        *mesh_guid_counts.entry(g.clone()).or_insert(0) += 1;
                    }
                }
            }
        }
    }
    if let Some((best_g, _)) = mesh_guid_counts.into_iter().max_by_key(|(_, c)| *c) {
        return Some(best_g);
    }

    // 3. Follow nested Prefab Variant source prefabs
    for nested_g in nested_prefab_guids {
        if let Some(txt) = index.guid_to_text.get(&nested_g) {
            let nested_docs = parse_unity_documents(txt);
            if let Some(found) =
                resolve_prefab_fbx_guid(index, &nested_g, &nested_docs, fbx_guids, depth + 1)
            {
                return Some(found);
            }
        }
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

fn find_largest_fbx_guid(index: &PackageIndex) -> Option<String> {
    index
        .guid_to_path
        .iter()
        .filter(|(_, p)| p.to_ascii_lowercase().ends_with(".fbx"))
        .max_by_key(|(g, _)| index.guid_asset_size.get(*g).copied().unwrap_or(0))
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
        .or_else(|| body.get_str("m_ValidKeywords"))
        .unwrap_or("")
        .to_string();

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
        if let Ok(img) = image::open(path) {
            let _ = img.save(&png_path);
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

    let base_img = image::open(base_tex_path).ok()?.to_rgba8();
    let mask_raw = image::open(mask_tex_path).ok()?;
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

    let is_blend = queue >= 2900
        || transparent_mode == 2
        || (src_blend == 5 && dst_blend == 10 && z_write_flt < 0.5)
        || base_color[3] < 0.999
        || kw_upper.contains("_ALPHABLEND_ON");
    let is_mask = !is_blend
        && ((queue >= 2400 && queue < 2900)
            || transparent_mode == 1
            || composited_alpha_mask
            || kw_upper.contains("_ALPHATEST_ON"));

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
                tp.emission_tex =
                    resolve_mat_texture_path(raw, &["_EmissionMap", "_Emissive_Tex"], extracted_paths, cache_dir);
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
            tp.outline_width = if tp.use_outline {
                (ow * 1.5).clamp(0.25, 2.2)
            } else {
                0.0
            };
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
            let oc = col("_Outline_Color", [0.22, 0.17, 0.19, 1.0]);
            tp.outline_color = [oc[0].clamp(0.0, 1.0), oc[1].clamp(0.0, 1.0), oc[2].clamp(0.0, 1.0)];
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
    parsed_mats: &HashMap<String, UnityMaterialRaw>,
    extracted_paths: &HashMap<String, PathBuf>,
    cache_dir: &Path,
    display_name: &str,
) -> Result<(FbxLoadOptions, ParsedVrcMenuPlan)> {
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

    let inactive_nodes: HashSet<String> = node_active
        .into_iter()
        .filter_map(|(n, active)| (!active).then_some(n))
        .collect();

    let menu_plan = parse_vrc_menu_plan(
        prefab_docs_chain,
        &index.guid_to_path,
        &index.guid_to_text,
        &inactive_nodes,
        &blendshape_overrides,
    );

    let extensions_override = build_vrc_physics_and_constraints(
        summary,
        prefab_docs_chain,
        fbx_guid,
        &fid_to_node,
    );

    let has_hints = vrc_hints.view_position.is_some()
        || !vrc_hints.viseme_names.is_empty()
        || vrc_hints.blink_blendshape_index.is_some();

    let opts = FbxLoadOptions {
        humanoid_bone_overrides: humanoid_overrides,
        inactive_nodes,
        keep_inactive_nodes: menu_plan.keep_inactive_nodes.clone(),
        blendshape_overrides,
        toon_material_overrides: None,
        external_materials,
        material_name_to_external,
        node_slot_materials,
        vrc_avatar_hints: has_hints.then_some(vrc_hints),
        model_name_override: Some(display_name.to_string()),
        extensions_override,
    };

    Ok((opts, menu_plan))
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
}
