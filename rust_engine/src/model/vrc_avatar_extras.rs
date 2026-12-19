//! Phase 3 VRChat avatar extras extracted from `.unitypackage`:
//! - `VRCPhysBone` + `VRCPhysBoneCollider` (Sphere / Capsule / Plane) -> `SpringBoneData`
//!   (MIT parameter conversion formulas adapted from `PhysBone2SpringBoneConverter.cs`).
//! - Unity `RotationConstraint` (class 1818360609) -> `NodeConstraint`.
//! - Avatar 3.0 `VRCExpressionsMenu` + `VRCExpressionParameters` + FX `AnimatorController`
//!   + `.anim` clips + downsampled `128x128` icon thumbnails -> runtime `vrc_menu_json`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use glam::{Mat4, Quat, Vec3};
use serde_json::json;

use super::fbx_loader::FbxSceneSummary;
use super::modular_avatar::{
    apply_param_remaps, classify_ma_component, propagate_blendshape_sync_ops, MaComponentKind,
    MaParamConfig, MaReactionAction, ModularAvatarPlan,
};
use super::runtime::MmdModel;
use super::unity_yaml::{parse_unity_documents, UnityDocument, YamlValue};
use super::vrm_extensions::{
    ColliderShape, FirstPersonConfig, HumanoidMapping, NodeConstraint, NodeConstraintKind,
    SpringBoneCollider, SpringBoneColliderGroup, SpringBoneData, SpringBoneJoint, SpringBoneSpring,
    VrmExpressions, VrmExtensions, VrmVersion,
};

const REFERENCE_DT: f32 = 1.0 / 60.0;
const EPSILON: f32 = 1.0e-6;
const MAX_FORCE_RATIO: f32 = 50.0;

/// Intermediate parsed VRChat menu item before final submesh/morph/material index binding.
#[derive(Clone, Debug)]
pub(crate) struct RawVrcControl {
    pub id: String,
    pub category: String,
    pub name: String,
    pub kind: String, // "toggle" | "radio" | "slider" | "expression"
    pub param: String,
    pub param_value: f32,
    pub default_value: f32,
    pub min_value: f32,
    pub max_value: f32,
    pub drives_fx: bool,
    pub icon_guid: Option<String>,
    /// (node_name, on_visible, off_visible)
    pub node_ops: Vec<(String, bool, bool)>,
    /// (node_name, blendshape_name, on_weight_0_1, off_weight_0_1)
    pub morph_ops: Vec<(String, String, f32, f32)>,
    /// (node_name, material_slot, on_mat_guid_opt, off_mat_guid_opt) — `None` means prefab default
    pub material_ops: Vec<(String, usize, Option<String>, Option<String>)>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ParsedVrcMenuPlan {
    pub controls: Vec<RawVrcControl>,
    pub icon_guids: HashSet<String>,
    /// Material GUIDs referenced by `.anim` `m_PPtrCurves` or MA `MaterialSetter`/`MaterialSwap`.
    pub material_guids: HashSet<String>,
    /// Nodes referenced with `m_IsActive == 1` in toggle anims or MA `ObjectToggle` that must stay in the mesh even if initially hidden.
    pub keep_inactive_nodes: HashSet<String>,
    /// Runtime VRChat FX / Modular Avatar BlendTree bone-pose graph (for live sliders/puppets/toggles).
    pub fx_pose_graph: VrcFxPoseGraph,
    /// Action Layer (`type == 4`) & MA `MergeAnimator(layerType == 4)` Humanoid Muscle sequences.
    pub action_sequences: Vec<super::vrc_action_anim::ActionSequenceDef>,
}

// ============================================================================
// Part A: VRCPhysBone + VRCPhysBoneCollider + RotationConstraint -> VrmExtensions
// ============================================================================

#[derive(Clone, Copy)]
struct LocalTr {
    pos: Vec3,
    rot: Quat,
    scale: Vec3,
}

impl Default for LocalTr {
    fn default() -> Self {
        Self {
            pos: Vec3::ZERO,
            rot: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

impl LocalTr {
    fn to_mat4(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rot, self.pos)
    }
}

/// Convert Unity LH local vector (+X right, +Y up, +Z forward) to RH Y-Up (+X left, +Y up, +Z forward).
#[inline]
fn unity_vec3_to_rh(v: [f32; 3]) -> Vec3 {
    Vec3::new(-v[0], v[1], v[2])
}

/// Convert Unity LH local quaternion to RH Y-Up (mirror across YZ plane).
#[inline]
fn unity_quat_to_rh(q: [f32; 4]) -> Quat {
    let raw = Quat::from_xyzw(q[0], -q[1], -q[2], q[3]);
    if raw.is_finite() && raw.length_squared() > 1e-8 {
        raw.normalize()
    } else {
        Quat::IDENTITY
    }
}

fn parse_quat(val: &YamlValue) -> [f32; 4] {
    let x = val.get_f32("x").unwrap_or(0.0);
    let y = val.get_f32("y").unwrap_or(0.0);
    let z = val.get_f32("z").unwrap_or(0.0);
    let w = val.get_f32("w").unwrap_or(1.0);
    [x, y, z, w]
}

pub(crate) fn build_vrc_physics_and_constraints(
    summary: &FbxSceneSummary,
    prefab_docs_chain: &[(String, Vec<UnityDocument>)],
    fbx_guid: &str,
    fid_to_node: &HashMap<i64, String>,
) -> Option<VrmExtensions> {
    build_vrc_physics_and_constraints_with_ext(
        summary,
        prefab_docs_chain,
        fbx_guid,
        fid_to_node,
        &HashMap::new(),
    )
}

pub(crate) fn build_vrc_physics_and_constraints_with_ext(
    summary: &FbxSceneSummary,
    prefab_docs_chain: &[(String, Vec<UnityDocument>)],
    fbx_guid: &str,
    fid_to_node: &HashMap<i64, String>,
    ext_fbx_fid_to_node_idx: &HashMap<(String, i64), usize>,
) -> Option<VrmExtensions> {
    let node_name_to_idx: HashMap<&str, usize> = summary
        .nodes
        .iter()
        .map(|n| (n.name.as_str(), n.index))
        .collect();

    // Build parent -> children adjacency list for FBX nodes
    let mut children_of: Vec<Vec<usize>> = vec![Vec::new(); summary.nodes.len()];
    for n in &summary.nodes {
        if let Some(p) = n.parent {
            if p < children_of.len() {
                children_of[p].push(n.index);
            }
        }
    }

    // Build FBX relative path -> node index (excluding root) and unique-name -> node index
    let mut fbx_path_to_idx: HashMap<String, usize> = HashMap::new();
    let mut name_counts: HashMap<&str, usize> = HashMap::new();
    for n in &summary.nodes {
        if !n.is_root {
            *name_counts.entry(n.name.as_str()).or_insert(0) += 1;
        }
    }
    let unique_name_to_idx: HashMap<&str, usize> = summary
        .nodes
        .iter()
        .filter(|n| !n.is_root && name_counts.get(n.name.as_str()) == Some(&1))
        .map(|n| (n.name.as_str(), n.index))
        .collect();

    let top_level_children: Vec<usize> = summary
        .nodes
        .iter()
        .filter(|n| !n.is_root && n.parent.map(|p| summary.nodes[p].is_root).unwrap_or(true))
        .map(|n| n.index)
        .collect();
    let fold_single_top = top_level_children.len() == 1;

    for n in &summary.nodes {
        if n.is_root {
            continue;
        }
        let mut segs: Vec<&str> = Vec::new();
        let mut cur = Some(n.index);
        let mut guard = 0usize;
        while let Some(ci) = cur {
            let node = &summary.nodes[ci];
            if node.is_root {
                break;
            }
            segs.push(node.name.as_str());
            cur = node.parent;
            guard += 1;
            if guard > summary.nodes.len() + 2 {
                break;
            }
        }
        segs.reverse();
        if !segs.is_empty() {
            fbx_path_to_idx.entry(segs.join("/")).or_insert(n.index);
            if fold_single_top && segs.len() > 1 {
                fbx_path_to_idx
                    .entry(segs[1..].join("/"))
                    .or_insert(n.index);
            }
        }
    }

    // Collect stripped mappings, unpacked GameObjects, added Transforms, PhysBones, Colliders, RotationConstraints
    let mut local_fid_to_fbx_idx: HashMap<i64, usize> = HashMap::new();
    let mut claimed_fbx_idx: HashSet<usize> = HashSet::new();
    let mut go_name: HashMap<i64, String> = HashMap::new();
    let mut go_active: HashMap<i64, bool> = HashMap::new();
    let mut go_to_tr: HashMap<i64, i64> = HashMap::new();
    let mut tr_father: HashMap<i64, i64> = HashMap::new();
    let mut tr_local: HashMap<i64, LocalTr> = HashMap::new();
    let mut tr_to_go: HashMap<i64, i64> = HashMap::new();

    let mut collider_docs: Vec<&UnityDocument> = Vec::new();
    let mut physbone_docs: Vec<&UnityDocument> = Vec::new();
    let mut rot_constraint_docs: Vec<&UnityDocument> = Vec::new();
    let mut pb_blocker_go_fids: Vec<i64> = Vec::new();
    let mut view_position: Option<[f32; 3]> = None;

    for (_, docs) in prefab_docs_chain {
        for doc in docs {
            if doc.stripped {
                if let Some(cso) = doc
                    .body
                    .get("m_CorrespondingSourceObject")
                    .and_then(YamlValue::as_unity_ref)
                {
                    if cso.guid.as_deref() == Some(fbx_guid) {
                        if let Some(node_name) = fid_to_node.get(&cso.file_id) {
                            if let Some(&idx) = node_name_to_idx.get(node_name.as_str()) {
                                local_fid_to_fbx_idx.insert(doc.file_id, idx);
                                claimed_fbx_idx.insert(idx);
                            }
                        }
                    } else if let Some(&idx) = cso
                        .guid
                        .as_ref()
                        .and_then(|cg| ext_fbx_fid_to_node_idx.get(&(cg.clone(), cso.file_id)))
                    {
                        local_fid_to_fbx_idx.insert(doc.file_id, idx);
                        claimed_fbx_idx.insert(idx);
                    } else if let Some(&prev_idx) = local_fid_to_fbx_idx.get(&cso.file_id) {
                        local_fid_to_fbx_idx.insert(doc.file_id, prev_idx);
                        claimed_fbx_idx.insert(prev_idx);
                    }
                }
                continue;
            }
            match doc.class_id {
                1 => {
                    if let Some(name) = doc.body.get_str("m_Name") {
                        if !name.is_empty() {
                            go_name.insert(doc.file_id, name.to_string());
                        }
                    }
                    if let Some(act) = doc.body.get_bool("m_IsActive") {
                        go_active.insert(doc.file_id, act);
                    }
                }
                4 => {
                    if let Some(go_ref) = doc.body.get("m_GameObject").and_then(YamlValue::as_unity_ref) {
                        go_to_tr.insert(go_ref.file_id, doc.file_id);
                        tr_to_go.insert(doc.file_id, go_ref.file_id);
                    }
                    if let Some(father) = doc.body.get("m_Father").and_then(YamlValue::as_unity_ref) {
                        if father.file_id != 0 {
                            tr_father.insert(doc.file_id, father.file_id);
                        }
                    }
                    let pos = doc
                        .body
                        .get("m_LocalPosition")
                        .and_then(YamlValue::as_vec3)
                        .map(unity_vec3_to_rh)
                        .unwrap_or(Vec3::ZERO);
                    let rot = doc
                        .body
                        .get("m_LocalRotation")
                        .map(|v| unity_quat_to_rh(parse_quat(v)))
                        .unwrap_or(Quat::IDENTITY);
                    let scale = doc
                        .body
                        .get("m_LocalScale")
                        .and_then(YamlValue::as_vec3)
                        .map(Vec3::from_array)
                        .unwrap_or(Vec3::ONE);
                    tr_local.insert(doc.file_id, LocalTr { pos, rot, scale });
                }
                114 => {
                    if classify_ma_component(doc) == Some(MaComponentKind::PBBlocker)
                        && doc.body.get_bool("m_Enabled").unwrap_or(true)
                    {
                        if let Some(gref) =
                            doc.body.get("m_GameObject").and_then(YamlValue::as_unity_ref)
                        {
                            pb_blocker_go_fids.push(gref.file_id);
                        }
                    } else if doc.body.get("pull").is_some()
                        && doc.body.get("spring").is_some()
                        && doc.body.get("stiffness").is_some()
                    {
                        physbone_docs.push(doc);
                    } else if doc.body.get("shapeType").is_some()
                        && doc.body.get("insideBounds").is_some()
                    {
                        collider_docs.push(doc);
                    } else if doc.body.get("ViewPosition").is_some()
                        && doc.body.get("VisemeBlendShapes").is_some()
                    {
                        view_position = doc.body.get("ViewPosition").and_then(YamlValue::as_vec3);
                    }
                }
                1818360609 => {
                    rot_constraint_docs.push(doc);
                }
                _ => {}
            }
        }
    }

    // Unpacked Prefabs contain full GameObject/Transform trees with `m_CorrespondingSourceObject: {fileID: 0}`
    // instead of `stripped` FBX stubs. Match them by hierarchy path first (disambiguating duplicate names and
    // preserving local offsets on added collider/helper child GameObjects), then fall back to unclaimed unique names.
    if !go_name.is_empty() {
        let mut go_fids: Vec<i64> = go_name.keys().copied().collect();
        go_fids.sort_unstable();

        // Pass 1: exact hierarchy path match from prefab root
        for &go_fid in &go_fids {
            if local_fid_to_fbx_idx.contains_key(&go_fid) {
                continue;
            }
            let Some(&start_tr) = go_to_tr.get(&go_fid) else {
                continue;
            };
            let mut segs: Vec<&str> = Vec::new();
            let mut cur_tr = start_tr;
            let mut reached_root = false;
            let mut steps = 0usize;
            while steps < 64 {
                let Some(&gid) = tr_to_go.get(&cur_tr) else {
                    break;
                };
                let Some(name) = go_name.get(&gid) else {
                    break;
                };
                segs.push(name.as_str());
                match tr_father.get(&cur_tr) {
                    Some(&parent_tr) => cur_tr = parent_tr,
                    None => {
                        reached_root = true;
                        break;
                    }
                }
                steps += 1;
            }
            if !reached_root || segs.is_empty() {
                continue;
            }
            segs.reverse();

            for k in 0..segs.len() {
                let tail_len = segs.len() - k;
                if tail_len == 1 && k > 1 {
                    continue;
                }
                let candidate = segs[k..].join("/");
                if let Some(&fbx_idx) = fbx_path_to_idx.get(&candidate) {
                    if !claimed_fbx_idx.contains(&fbx_idx) {
                        local_fid_to_fbx_idx.insert(go_fid, fbx_idx);
                        claimed_fbx_idx.insert(fbx_idx);
                    }
                    break;
                }
            }
        }

        // Pass 2: unclaimed unique-name fallback for reparented unpacked FBX bones
        for &go_fid in &go_fids {
            if local_fid_to_fbx_idx.contains_key(&go_fid) {
                continue;
            }
            let Some(name) = go_name.get(&go_fid) else {
                continue;
            };
            if let Some(&fbx_idx) = unique_name_to_idx.get(name.as_str()) {
                if !claimed_fbx_idx.contains(&fbx_idx) {
                    let parent_is_unmapped = go_to_tr
                        .get(&go_fid)
                        .and_then(|tid| tr_father.get(tid))
                        .map(|ptid| !tr_to_go.contains_key(ptid))
                        .unwrap_or(false);
                    if !parent_is_unmapped {
                        local_fid_to_fbx_idx.insert(go_fid, fbx_idx);
                        claimed_fbx_idx.insert(fbx_idx);
                    }
                }
            }
        }
    }

    // Resolve any prefab-local Transform or GameObject fileID to (fbx_node_idx, accumulated_local_mat4)
    let resolve_to_fbx = |start_fid: i64| -> Option<(usize, Mat4)> {
        if start_fid == 0 {
            return None;
        }
        if let Some(&idx) = local_fid_to_fbx_idx.get(&start_fid) {
            return Some((idx, Mat4::IDENTITY));
        }
        let mut cur_tr = if tr_local.contains_key(&start_fid) || tr_father.contains_key(&start_fid) {
            start_fid
        } else if let Some(&tid) = go_to_tr.get(&start_fid) {
            tid
        } else {
            return None;
        };
        let mut acc = Mat4::IDENTITY;
        let mut steps = 0usize;
        while steps < 16 {
            if let Some(&idx) = local_fid_to_fbx_idx.get(&cur_tr) {
                return Some((idx, acc));
            }
            if let Some(&go_id) = tr_to_go.get(&cur_tr) {
                if let Some(&idx) = local_fid_to_fbx_idx.get(&go_id) {
                    return Some((idx, acc));
                }
            }
            if let Some(&ltr) = tr_local.get(&cur_tr) {
                acc = ltr.to_mat4() * acc;
            }
            let Some(&parent_tr) = tr_father.get(&cur_tr) else {
                break;
            };
            cur_tr = parent_tr;
            steps += 1;
        }
        None
    };

    let is_go_hierarchy_active = |start_go: i64| -> bool {
        if start_go == 0 {
            return true;
        }
        if go_active.get(&start_go) == Some(&false) {
            return false;
        }
        let mut cur_tr = match go_to_tr.get(&start_go) {
            Some(&t) => t,
            None => return true,
        };
        for _ in 0..32 {
            let Some(&parent_tr) = tr_father.get(&cur_tr) else {
                break;
            };
            if let Some(&pgid) = tr_to_go.get(&parent_tr) {
                if go_active.get(&pgid) == Some(&false) {
                    return false;
                }
            }
            cur_tr = parent_tr;
        }
        true
    };

    // Resolve a GameObject fileID to its Unity animation-relative hierarchy path
    // (e.g. "Armature/Hips/Gleipnir_Sailor_Dress_Root" or "Armature/RIRU_AFKPB/Skirt_PB").
    let fbx_node_rel_path = |fbx_idx: usize| -> Vec<String> {
        let mut segs: Vec<String> = Vec::new();
        let mut cur = Some(fbx_idx);
        let mut guard = 0usize;
        while let Some(ci) = cur {
            let node = &summary.nodes[ci];
            if node.is_root {
                break;
            }
            segs.push(node.name.clone());
            cur = node.parent;
            guard += 1;
            if guard > summary.nodes.len() + 2 {
                break;
            }
        }
        segs.reverse();
        if fold_single_top && segs.len() > 1 {
            segs.remove(0);
        }
        segs
    };

    let resolve_owner_path = |owner_go: i64| -> Option<String> {
        if owner_go == 0 {
            return None;
        }
        if let Some(&fbx_idx) = local_fid_to_fbx_idx.get(&owner_go) {
            let segs = fbx_node_rel_path(fbx_idx);
            return if segs.is_empty() { None } else { Some(segs.join("/")) };
        }
        let mut tail_segs: Vec<String> = Vec::new();
        let mut cur_tr = *go_to_tr.get(&owner_go)?;
        let mut anchor_fbx: Option<usize> = None;
        for _ in 0..32 {
            if let Some(&fbx_idx) = local_fid_to_fbx_idx.get(&cur_tr) {
                anchor_fbx = Some(fbx_idx);
                break;
            }
            if let Some(&gid) = tr_to_go.get(&cur_tr) {
                if let Some(&fbx_idx) = local_fid_to_fbx_idx.get(&gid) {
                    anchor_fbx = Some(fbx_idx);
                    break;
                }
                if let Some(name) = go_name.get(&gid) {
                    tail_segs.push(name.clone());
                }
            }
            let Some(&parent_tr) = tr_father.get(&cur_tr) else {
                break;
            };
            cur_tr = parent_tr;
        }
        tail_segs.reverse();
        let mut full_segs = if let Some(fbx_idx) = anchor_fbx {
            fbx_node_rel_path(fbx_idx)
        } else {
            // Reached prefab root without hitting an FBX stub: drop the avatar root container name.
            if tail_segs.len() > 1 {
                tail_segs.remove(0);
            }
            Vec::new()
        };
        full_segs.extend(tail_segs);
        if full_segs.is_empty() {
            None
        } else {
            Some(full_segs.join("/"))
        }
    };

    // 1. Convert VRCPhysBoneColliders
    let mut colliders: Vec<SpringBoneCollider> = Vec::new();
    let mut collider_fid_to_idx: HashMap<i64, usize> = HashMap::new();

    for doc in collider_docs {
        if doc.body.get_bool("m_Enabled") == Some(false) {
            continue;
        }
        let owner_go = doc
            .body
            .get("m_GameObject")
            .and_then(YamlValue::as_unity_ref)
            .map(|r| r.file_id)
            .unwrap_or(0);
        if !is_go_hierarchy_active(owner_go) {
            continue;
        }
        if doc.body.get_bool("insideBounds") == Some(true) {
            // Inside-bounds containment colliders are inverted; skip to avoid pushing tails outward
            continue;
        }
        let root_fid = doc
            .body
            .get("rootTransform")
            .and_then(YamlValue::as_unity_ref)
            .map(|r| r.file_id)
            .filter(|&id| id != 0)
            .unwrap_or_else(|| {
                doc.body
                    .get("m_GameObject")
                    .and_then(YamlValue::as_unity_ref)
                    .map(|r| r.file_id)
                    .unwrap_or(0)
            });
        let Some((fbx_node, extra_mat)) = resolve_to_fbx(root_fid) else {
            continue;
        };

        let shape_type = doc.body.get_i64("shapeType").unwrap_or(0);
        let radius = doc.body.get_f32("radius").unwrap_or(0.05).max(0.0);
        let height = doc.body.get_f32("height").unwrap_or(0.0).max(0.0);
        let pos = doc
            .body
            .get("position")
            .and_then(YamlValue::as_vec3)
            .map(unity_vec3_to_rh)
            .unwrap_or(Vec3::ZERO);
        let rot = doc
            .body
            .get("rotation")
            .map(|v| unity_quat_to_rh(parse_quat(v)))
            .unwrap_or(Quat::IDENTITY);
        let col_mat = extra_mat * Mat4::from_rotation_translation(rot, pos);
        let extra_scale = extra_mat
            .to_scale_rotation_translation()
            .0
            .abs()
            .max_element()
            .max(0.01);

        let shape = match shape_type {
            0 => ColliderShape::Sphere {
                offset: col_mat.transform_point3(Vec3::ZERO).to_array(),
                radius: radius * extra_scale,
            },
            1 => {
                let half = ((height - 2.0 * radius).max(0.0)) * 0.5;
                let p0 = col_mat.transform_point3(Vec3::new(0.0, -half, 0.0)).to_array();
                let p1 = col_mat.transform_point3(Vec3::new(0.0, half, 0.0)).to_array();
                ColliderShape::Capsule {
                    offset: p0,
                    tail: p1,
                    radius: radius * extra_scale,
                }
            }
            2 => {
                let origin = col_mat.transform_point3(Vec3::ZERO).to_array();
                let normal = col_mat
                    .transform_vector3(Vec3::Y)
                    .normalize_or_zero()
                    .to_array();
                ColliderShape::Plane {
                    offset: origin,
                    normal,
                }
            }
            _ => continue,
        };

        let idx = colliders.len();
        colliders.push(SpringBoneCollider {
            node: fbx_node,
            shape,
        });
        collider_fid_to_idx.insert(doc.file_id, idx);
    }

    // 2. Convert VRCPhysBones -> SpringBoneSpring chains + ColliderGroups
    let mut springs: Vec<SpringBoneSpring> = Vec::new();
    let mut collider_groups: Vec<SpringBoneColliderGroup> = Vec::new();

    for doc in physbone_docs {
        let comp_enabled = doc.body.get_bool("m_Enabled").unwrap_or(true);
        let owner_go = doc
            .body
            .get("m_GameObject")
            .and_then(YamlValue::as_unity_ref)
            .map(|r| r.file_id)
            .unwrap_or(0);
        let go_active_default = is_go_hierarchy_active(owner_go);
        let owner_path = resolve_owner_path(owner_go);
        // Keep initially disabled/inactive PhysBones when they have a resolvable hierarchy path
        // so Action animations (`m_IsActive` / `m_Enabled`, e.g. AFK zero-gravity Skirt_PB) can activate them.
        if !(comp_enabled && go_active_default) && owner_path.is_none() {
            continue;
        }
        let immobile_type = doc.body.get_i64("immobileType").unwrap_or(0); // 0=AllMotion, 1=World
        let immobile = doc.body.get_f32("immobile").unwrap_or(0.0).clamp(0.0, 1.0);
        // Only `immobileType == 0 (AllMotion)` with `immobile == 1` freezes the bone completely;
        // `immobileType == 1 (World)` (used by VRM Converter for VRChat) still simulates animation/turning/gravity.
        if immobile_type == 0 && immobile >= 0.999 {
            continue;
        }
        let root_fid = doc
            .body
            .get("rootTransform")
            .and_then(YamlValue::as_unity_ref)
            .map(|r| r.file_id)
            .filter(|&id| id != 0)
            .unwrap_or_else(|| {
                doc.body
                    .get("m_GameObject")
                    .and_then(YamlValue::as_unity_ref)
                    .map(|r| r.file_id)
                    .unwrap_or(0)
            });
        let Some((root_node, _)) = resolve_to_fbx(root_fid) else {
            continue;
        };

        let mut ignore_nodes: HashSet<usize> = HashSet::new();
        if let Some(seq) = doc.body.get("ignoreTransforms").and_then(YamlValue::as_seq) {
            for item in seq {
                if let Some(uref) = item.as_unity_ref() {
                    if let Some((ign_idx, _)) = resolve_to_fbx(uref.file_id) {
                        ignore_nodes.insert(ign_idx);
                    }
                }
            }
        }
        // Modular Avatar `PBBlocker`: ignore blocked descendant bones on ancestor PhysBones,
        // while allowing a PhysBone rooted directly on the blocker node itself (`PhysboneBlockerPass.cs`).
        for &blocker_go in &pb_blocker_go_fids {
            if let Some((blocker_idx, _)) = resolve_to_fbx(blocker_go) {
                if blocker_idx != root_node {
                    ignore_nodes.insert(blocker_idx);
                }
            }
        }

        // Collect linear bone chains under root_node (honoring multiChildType: 0=Ignore, 1=First, 2=Average)
        let multi_child_type = doc.body.get_i64("multiChildType").unwrap_or(0);
        let mut chains: Vec<Vec<usize>> = Vec::new();
        let mut cur_path = Vec::new();
        let mut visited = HashSet::new();
        collect_physbone_chains(
            root_node,
            multi_child_type,
            &children_of,
            &ignore_nodes,
            &mut visited,
            &mut cur_path,
            &mut chains,
        );
        if chains.is_empty() {
            continue;
        }

        let integration_type = doc.body.get_i64("integrationType").unwrap_or(0); // 0=Simplified, 1=Advanced
        let version = doc.body.get_i64("version").unwrap_or(0); // 0=1.0, 1=1.1
        let pull_base = doc.body.get_f32("pull").unwrap_or(0.2).clamp(0.0, 1.0);
        let spring_base = doc.body.get_f32("spring").unwrap_or(0.2).clamp(0.0, 1.0);
        let stiffness_base = doc.body.get_f32("stiffness").unwrap_or(0.2).clamp(0.0, 1.0);
        let gravity_base = doc.body.get_f32("gravity").unwrap_or(0.0).clamp(-2.0, 2.0);
        let gravity_falloff_base = doc.body.get_f32("gravityFalloff").unwrap_or(0.0).clamp(0.0, 1.0);
        let radius_base = doc.body.get_f32("radius").unwrap_or(0.02).clamp(0.0, 0.25);
        let limit_type = doc.body.get_i64("limitType").unwrap_or(0); // 0=None, 1=Angle, 2=Hinge, 3=Polar
        let max_angle_x_base = doc.body.get_f32("maxAngleX").unwrap_or(45.0).clamp(0.0, 180.0);
        let max_angle_z_base = doc.body.get_f32("maxAngleZ").unwrap_or(45.0).clamp(0.0, 180.0);
        let endpoint_pos = doc
            .body
            .get("endpointPosition")
            .and_then(YamlValue::as_vec3)
            .map(Vec3::from_array)
            .unwrap_or(Vec3::ZERO);

        let pull_curve = parse_anim_curve(doc.body.get("pullCurve"));
        let spring_curve = parse_anim_curve(doc.body.get("springCurve"));
        let stiffness_curve = parse_anim_curve(doc.body.get("stiffnessCurve"));
        let gravity_curve = parse_anim_curve(doc.body.get("gravityCurve"));
        let radius_curve = parse_anim_curve(doc.body.get("radiusCurve"));
        let immobile_curve = parse_anim_curve(doc.body.get("immobileCurve"));
        let max_angle_x_curve = parse_anim_curve(doc.body.get("maxAngleXCurve"));
        let max_angle_z_curve = parse_anim_curve(doc.body.get("maxAngleZCurve"));

        // Build collider group for this PhysBone
        let mut group_colliders: Vec<usize> = Vec::new();
        if let Some(seq) = doc.body.get("colliders").and_then(YamlValue::as_seq) {
            for item in seq {
                if let Some(uref) = item.as_unity_ref() {
                    if let Some(&cidx) = collider_fid_to_idx.get(&uref.file_id) {
                        if !group_colliders.contains(&cidx) {
                            group_colliders.push(cidx);
                        }
                    }
                }
            }
        }
        let collider_group_indices = if !group_colliders.is_empty() {
            let gi = collider_groups.len();
            collider_groups.push(SpringBoneColliderGroup {
                colliders: group_colliders,
            });
            vec![gi]
        } else {
            Vec::new()
        };

        for chain in chains {
            if chain.len() == 1 && endpoint_pos.length_squared() <= 1e-6 {
                // Single bone with no children and no endpointPosition has nothing to swing
                continue;
            }
            let seg_count = chain.len().saturating_sub(1).max(1);
            let mut joints = Vec::with_capacity(chain.len());

            for (ji, &node_idx) in chain.iter().enumerate() {
                let ratio = (ji as f32 / seg_count as f32).clamp(0.0, 1.0);
                let pull = (pull_base * eval_curve(&pull_curve, ratio)).clamp(0.0, 1.0);
                let spring = (spring_base * eval_curve(&spring_curve, ratio)).clamp(0.0, 1.0);
                let source_stiffness =
                    (stiffness_base * eval_curve(&stiffness_curve, ratio)).clamp(0.0, 1.0);
                let gravity = gravity_base * eval_curve(&gravity_curve, ratio);
                let effective_gravity = gravity * (1.0 - gravity_falloff_base);
                let radius = (radius_base * eval_curve(&radius_curve, ratio)).clamp(0.0, 0.25);

                let head_pos = summary.nodes[node_idx].node_to_world.w_axis.truncate();
                let tail_pos = chain
                    .get(ji + 1)
                    .map(|&nxt| summary.nodes[nxt].node_to_world.w_axis.truncate())
                    .unwrap_or_else(|| {
                        head_pos
                            + if endpoint_pos.length_squared() > 1e-6 {
                                unity_vec3_to_rh(endpoint_pos.to_array())
                            } else {
                                Vec3::new(0.0, -0.07, 0.0)
                            }
                    });
                let length = (tail_pos - head_pos).length().max(0.015);

                // MIT PhysBone2SpringBoneConverter.cs equations (lines 864-941)
                let (momentum, rest_ratio, gravity_ratio) = if integration_type == 0 {
                    // Simplified
                    let retained_velocity = (0.99 * spring).clamp(0.0, 1.0);
                    let rest_correction = pull * (1.0 - retained_velocity);
                    let denom = (1.0 - rest_correction).max(0.02);
                    (
                        retained_velocity / denom,
                        rest_correction / denom,
                        (1.0 - retained_velocity) / denom,
                    )
                } else if version == 0 {
                    // Advanced 1.0
                    let denom = (1.0 - pull + source_stiffness).max(0.02);
                    (
                        spring * (1.0 - pull) / denom,
                        pull / denom,
                        1.0 / denom,
                    )
                } else {
                    // Advanced 1.1
                    let current_coeff =
                        (1.0 - pull) * (1.0 - source_stiffness) + source_stiffness;
                    let target_coeff = pull * (1.0 - source_stiffness);
                    let vel_coeff = spring * (1.0 - pull) * (1.0 - source_stiffness);
                    let denom = current_coeff.max(0.02);
                    (vel_coeff / denom, target_coeff / denom, 0.0)
                };

                let momentum = momentum.clamp(0.0, 0.96);
                let rest_ratio = rest_ratio.clamp(0.0, MAX_FORCE_RATIO);

                let gravity_vec = if version == 0 {
                    let dir = if effective_gravity >= 0.0 {
                        Vec3::NEG_Y
                    } else {
                        Vec3::Y
                    };
                    dir * (effective_gravity.abs() * length * gravity_ratio)
                } else if effective_gravity.abs() > EPSILON && rest_ratio > EPSILON {
                    let rest_dir = (tail_pos - head_pos).normalize_or_zero();
                    let g_dir = if effective_gravity >= 0.0 {
                        Vec3::NEG_Y
                    } else {
                        Vec3::Y
                    };
                    let target_dir = rest_dir.lerp(g_dir, effective_gravity.abs()).normalize_or_zero();
                    (target_dir - rest_dir) * (rest_ratio * length)
                } else {
                    Vec3::ZERO
                };

                let stiffness_vrm = ((rest_ratio * length) / REFERENCE_DT).clamp(0.1, 8.0);
                let gravity_power = (gravity_vec.length() / REFERENCE_DT).clamp(0.0, 4.0);
                let gravity_dir = if gravity_vec.length_squared() > EPSILON * EPSILON {
                    gravity_vec.normalize().to_array()
                } else {
                    [0.0, -1.0, 0.0]
                };
                let drag_force = (1.0 - momentum).clamp(0.08, 0.98);
                let joint_immobile = (immobile * eval_curve(&immobile_curve, ratio)).clamp(0.0, 1.0);
                let max_angle_rad = match limit_type {
                    1 | 2 => {
                        let deg = (max_angle_x_base * eval_curve(&max_angle_x_curve, ratio))
                            .clamp(1.0, 179.0);
                        Some(deg.to_radians())
                    }
                    3 => {
                        let deg_x = (max_angle_x_base * eval_curve(&max_angle_x_curve, ratio))
                            .clamp(1.0, 179.0);
                        let deg_z = (max_angle_z_base * eval_curve(&max_angle_z_curve, ratio))
                            .clamp(1.0, 179.0);
                        Some(deg_x.max(deg_z).to_radians())
                    }
                    _ => None,
                };

                joints.push(SpringBoneJoint {
                    node: node_idx,
                    hit_radius: radius,
                    stiffness: stiffness_vrm,
                    gravity_power,
                    gravity_dir,
                    drag_force,
                    max_angle_rad,
                    immobile: joint_immobile,
                });
            }

            springs.push(SpringBoneSpring {
                joints,
                collider_groups: collider_group_indices.clone(),
                center: None,
                owner_path: owner_path.clone(),
                default_go_active: go_active_default,
                default_component_enabled: comp_enabled,
            });
        }
    }

    // 3. Convert Unity RotationConstraints (class 1818360609)
    let mut node_constraints: Vec<NodeConstraint> = Vec::new();
    for doc in rot_constraint_docs {
        if doc.body.get_bool("m_Enabled") == Some(false)
            || doc.body.get_bool("m_IsContraintActive") == Some(false)
        {
            continue;
        }
        let go_fid = doc
            .body
            .get("m_GameObject")
            .and_then(YamlValue::as_unity_ref)
            .map(|r| r.file_id)
            .unwrap_or(0);
        let Some((target_node, _)) = resolve_to_fbx(go_fid) else {
            continue;
        };
        let weight = doc.body.get_f32("m_Weight").unwrap_or(1.0).clamp(0.0, 1.0);
        if weight <= 1e-4 {
            continue;
        }
        let affect_x = doc.body.get_bool("m_AffectRotationX").unwrap_or(true);
        let affect_y = doc.body.get_bool("m_AffectRotationY").unwrap_or(true);
        let affect_z = doc.body.get_bool("m_AffectRotationZ").unwrap_or(true);
        let affect_count =
            usize::from(affect_x) + usize::from(affect_y) + usize::from(affect_z);
        if affect_count == 0 {
            continue;
        }
        if let Some(sources) = doc.body.get("m_Sources").and_then(YamlValue::as_seq) {
            for src in sources {
                let Some(sref) = src.get("sourceTransform").and_then(YamlValue::as_unity_ref) else {
                    continue;
                };
                let Some((source_node, _)) = resolve_to_fbx(sref.file_id) else {
                    continue;
                };
                if source_node == target_node {
                    continue;
                }
                let sw = src.get_f32("weight").unwrap_or(1.0).clamp(0.0, 1.0);
                let combined_weight = (weight * sw).clamp(0.0, 1.0);
                let kind = if affect_count == 1 {
                    // Single-axis RotationConstraint (e.g. Unity forearm/upper-arm twist bones with
                    // m_AffectRotationX=0, Y=1, Z=0): isolate ONLY twist around the target bone's
                    // affected local axis so bending the wrist/elbow never bends the twist bone.
                    let local_axis = if affect_x {
                        [1.0, 0.0, 0.0]
                    } else if affect_y {
                        [0.0, 1.0, 0.0]
                    } else {
                        [0.0, 0.0, 1.0]
                    };
                    NodeConstraintKind::RollAxis {
                        source: source_node,
                        axis: local_axis,
                        weight: combined_weight,
                    }
                } else {
                    NodeConstraintKind::Rotation {
                        source: source_node,
                        weight: combined_weight,
                    }
                };
                node_constraints.push(NodeConstraint {
                    target: target_node,
                    kind,
                });
                break;
            }
        }
    }

    if springs.is_empty() && colliders.is_empty() && node_constraints.is_empty() && view_position.is_none()
    {
        return None;
    }

    log::info!(
        "VRChat 物理/约束解析完成: springs={}, colliders={}, colliderGroups={}, constraints={}",
        springs.len(),
        colliders.len(),
        collider_groups.len(),
        node_constraints.len()
    );

    Some(VrmExtensions {
        version: VrmVersion::V1_0,
        humanoid: HumanoidMapping::default(),
        expressions: VrmExpressions::default(),
        mtoon_materials: Vec::new(),
        spring_bones: SpringBoneData {
            springs,
            colliders,
            collider_groups,
        },
        first_person: FirstPersonConfig::default(),
        look_at: None,
        node_constraints,
    })
}

fn collect_physbone_chains(
    node: usize,
    multi_child_type: i64,
    children_of: &[Vec<usize>],
    ignore: &HashSet<usize>,
    visited: &mut HashSet<usize>,
    cur_path: &mut Vec<usize>,
    out: &mut Vec<Vec<usize>>,
) {
    if ignore.contains(&node) || !visited.insert(node) {
        return;
    }
    let valid_children: Vec<usize> = children_of[node]
        .iter()
        .copied()
        .filter(|c| !ignore.contains(c) && !visited.contains(c))
        .collect();

    if valid_children.is_empty() {
        cur_path.push(node);
        out.push(cur_path.clone());
        cur_path.pop();
    } else if valid_children.len() == 1 {
        cur_path.push(node);
        collect_physbone_chains(
            valid_children[0],
            multi_child_type,
            children_of,
            ignore,
            visited,
            cur_path,
            out,
        );
        cur_path.pop();
    } else if multi_child_type == 0 {
        // MultiChildType::Ignore: this multi-child node does not rotate as an active joint.
        // If reached from a parent chain, keep it only as the parent chain's terminal tail;
        // each child begins its own independent chain so siblings never overwrite the shared container bone.
        if !cur_path.is_empty() {
            cur_path.push(node);
            out.push(cur_path.clone());
            cur_path.pop();
        }
        for child in valid_children {
            let mut branch_path = Vec::new();
            collect_physbone_chains(
                child,
                multi_child_type,
                children_of,
                ignore,
                visited,
                &mut branch_path,
                out,
            );
        }
    } else {
        // MultiChildType::First / Average: continue the current chain into the first child
        // and split remaining children into independent chains so `node` is never driven twice.
        cur_path.push(node);
        collect_physbone_chains(
            valid_children[0],
            multi_child_type,
            children_of,
            ignore,
            visited,
            cur_path,
            out,
        );
        cur_path.pop();
        for child in &valid_children[1..] {
            let mut branch_path = Vec::new();
            collect_physbone_chains(
                *child,
                multi_child_type,
                children_of,
                ignore,
                visited,
                &mut branch_path,
                out,
            );
        }
    }
}

fn parse_anim_curve(val: Option<&YamlValue>) -> Vec<(f32, f32)> {
    let mut keys = Vec::new();
    let Some(seq) = val
        .and_then(|v| v.get("m_Curve"))
        .and_then(YamlValue::as_seq)
    else {
        return keys;
    };
    for k in seq {
        if let (Some(t), Some(v)) = (k.get_f32("time"), k.get_f32("value")) {
            keys.push((t, v));
        }
    }
    keys.sort_by(|a, b| a.0.total_cmp(&b.0));
    keys
}

fn eval_curve(keys: &[(f32, f32)], t: f32) -> f32 {
    if keys.is_empty() {
        return 1.0;
    }
    if keys.len() == 1 || t <= keys[0].0 {
        return keys[0].1;
    }
    if t >= keys[keys.len() - 1].0 {
        return keys[keys.len() - 1].1;
    }
    for w in keys.windows(2) {
        let (t0, v0) = w[0];
        let (t1, v1) = w[1];
        if t >= t0 && t <= t1 {
            let span = (t1 - t0).max(1e-6);
            let alpha = ((t - t0) / span).clamp(0.0, 1.0);
            return v0 + (v1 - v0) * alpha;
        }
    }
    keys[keys.len() - 1].1
}

// ============================================================================
// Part B: VRCExpressionsMenu + FX Controller + .anim -> RawVrcControl plan
// ============================================================================

#[derive(Clone, Debug, Default)]
struct ParsedAnimClip {
    /// node_name -> (first_val > 0.5, last_val > 0.5)
    active_ops: Vec<(String, bool, bool)>,
    /// (node_name, blendshape_name, first_0_1, last_0_1)
    bs_ops: Vec<(String, String, f32, f32)>,
    /// (node_name, material_slot, first_mat_guid, last_mat_guid)
    mat_ops: Vec<(String, usize, Option<String>, Option<String>)>,
}

/// Extract root menu & expression parameter GUIDs from `VRCAvatarDescriptor` (or fallback by path).
pub(crate) fn find_vrc_descriptor_menu_and_params(
    prefab_docs_chain: &[(String, Vec<UnityDocument>)],
    guid_to_path: &HashMap<String, String>,
    guid_to_text: &HashMap<String, String>,
) -> (Option<String>, Option<String>, Option<String>, HashMap<String, f32>) {
    let mut root_menu_guid: Option<String> = None;
    let mut params_guid: Option<String> = None;
    let mut fx_ctrl_guid: Option<String> = None;

    for (_, docs) in prefab_docs_chain {
        for doc in docs {
            if doc.stripped || doc.class_id != 114 {
                continue;
            }
            if doc.body.get("ViewPosition").is_none() || doc.body.get("VisemeBlendShapes").is_none()
            {
                continue;
            }
            if let Some(g) = doc
                .body
                .get("expressionsMenu")
                .and_then(YamlValue::as_unity_ref)
                .and_then(|r| r.guid)
            {
                root_menu_guid = Some(g);
            }
            if let Some(g) = doc
                .body
                .get("expressionParameters")
                .and_then(YamlValue::as_unity_ref)
                .and_then(|r| r.guid)
            {
                params_guid = Some(g);
            }
            if let Some(layers) = doc.body.get("baseAnimationLayers").and_then(YamlValue::as_seq) {
                for layer in layers {
                    if layer.get_i64("type") == Some(5) {
                        if let Some(g) = layer
                            .get("animatorController")
                            .and_then(YamlValue::as_unity_ref)
                            .and_then(|r| r.guid)
                        {
                            fx_ctrl_guid = Some(g);
                        }
                    }
                }
            }
        }
    }

    if root_menu_guid.is_none() {
        root_menu_guid = guid_to_path
            .iter()
            .find(|(_, p)| {
                let l = p.to_ascii_lowercase();
                l.ends_with(".asset") && l.contains("expressionsmenu")
            })
            .map(|(g, _)| g.clone());
    }
    if fx_ctrl_guid.is_none() {
        fx_ctrl_guid = guid_to_path
            .iter()
            .find(|(_, p)| {
                let l = p.to_ascii_lowercase();
                l.ends_with(".controller") && (l.contains("_fx") || l.contains("/fx"))
            })
            .map(|(g, _)| g.clone());
    }

    let mut param_defaults: HashMap<String, f32> = HashMap::new();
    if let Some(ref pg) = params_guid {
        if let Some(txt) = guid_to_text.get(pg) {
            for doc in parse_unity_documents(txt) {
                if let Some(seq) = doc.body.get("parameters").and_then(YamlValue::as_seq) {
                    for p in seq {
                        if let Some(name) = p.get_str("name") {
                            let def = p.get_f32("defaultValue").unwrap_or(0.0);
                            param_defaults.insert(name.to_string(), def);
                        }
                    }
                }
            }
        }
    }

    (root_menu_guid, params_guid, fx_ctrl_guid, param_defaults)
}

pub(crate) fn parse_vrc_menu_plan(
    prefab_docs_chain: &[(String, Vec<UnityDocument>)],
    guid_to_path: &HashMap<String, String>,
    guid_to_text: &HashMap<String, String>,
    inactive_nodes: &HashSet<String>,
    blendshape_defaults: &HashMap<String, HashMap<usize, f32>>,
    ma_plan: Option<&ModularAvatarPlan>,
) -> ParsedVrcMenuPlan {
    let mut plan = ParsedVrcMenuPlan::default();

    // 1. Locate VRCAvatarDescriptor references & base ExpressionParameters defaults
    let (root_menu_guid, _params_guid, fx_ctrl_guid, mut param_defaults) =
        find_vrc_descriptor_menu_and_params(prefab_docs_chain, guid_to_path, guid_to_text);

    if let Some(ma) = ma_plan {
        for (k, &v) in &ma.param_defaults {
            param_defaults.insert(k.clone(), v);
        }
    }

    // 1b. Build runtime FX / Modular Avatar BlendTree bone-pose graph so live sliders,
    //     2D puppets, and toggles that drive bone rotations/scales are discovered and bound.
    plan.fx_pose_graph = build_vrc_fx_pose_graph(
        prefab_docs_chain,
        ma_plan,
        guid_to_path,
        guid_to_text,
    );
    let fx_driven_params = plan.fx_pose_graph.referenced_params.clone();

    // 2. Parse FX AnimatorController + Modular Avatar `MergeAnimator` / `MergeBlendTree`
    //    Maps: (param, val_int_100) -> Option<(anim_guid, path_prefix)>
    let mut fx_state_anims: HashMap<(String, i32), Option<(String, String)>> = HashMap::new();
    let mut fx_radial_anims: HashMap<String, (String, String)> = HashMap::new();
    let mut used_anim_guids: HashSet<String> = HashSet::new();

    let fx_replaced = ma_plan
        .map(|ma| {
            ma.merged_animators
                .iter()
                .any(|m| m.layer_type == 5 && m.merge_mode == 1)
        })
        .unwrap_or(false);

    if !fx_replaced {
        if let Some(ref cg) = fx_ctrl_guid {
            if let Some(txt) = guid_to_text.get(cg) {
                parse_fx_controller(
                    txt,
                    "",
                    &[],
                    &mut fx_state_anims,
                    &mut fx_radial_anims,
                );
            }
        }
    }

    if let Some(ma) = ma_plan {
        for m in &ma.merged_animators {
            // Merge FX (5) and Gesture (3) animators (both drive facial/toggle/material clips)
            if m.layer_type != 5 && m.layer_type != 3 {
                continue;
            }
            if let Some(txt) = guid_to_text.get(&m.controller_guid) {
                parse_fx_controller(
                    txt,
                    &m.path_prefix,
                    &m.param_remaps,
                    &mut fx_state_anims,
                    &mut fx_radial_anims,
                );
            }
        }
        for bt in &ma.merged_blend_trees {
            if let Some(txt) = guid_to_text.get(&bt.motion_guid) {
                parse_merged_blend_tree(
                    txt,
                    &bt.motion_guid,
                    bt.motion_file_id,
                    &bt.path_prefix,
                    &bt.param_remaps,
                    &mut fx_state_anims,
                    &mut fx_radial_anims,
                );
            }
        }
    }

    // Cache parsed `.anim` clips on demand (keyed by `(guid, path_prefix)`)
    let mut anim_cache: HashMap<(String, String), ParsedAnimClip> = HashMap::new();
    let mut get_anim = |guid: &str, path_prefix: &str| -> ParsedAnimClip {
        let key = (guid.to_string(), path_prefix.to_string());
        if let Some(c) = anim_cache.get(&key) {
            return c.clone();
        }
        let parsed = guid_to_text
            .get(guid)
            .map(|t| parse_unity_anim(t, path_prefix))
            .unwrap_or_default();
        anim_cache.insert(key, parsed.clone());
        parsed
    };

    // 3. Unified menu items: base `VRCExpressionsMenu` + Modular Avatar `VirtualMenu`
    struct UnifiedMenuEntry {
        category: String,
        name: String,
        ctype: i64,
        param: String,
        sub_params: Vec<String>,
        val: f32,
        icon_guid: Option<String>,
        ma_comp_fid: Option<i64>,
        ma_is_default: Option<bool>,
    }

    let mut unified_items: Vec<UnifiedMenuEntry> = Vec::new();
    if let Some(ref mg) = root_menu_guid {
        let mut raw_base: Vec<(String, String, i64, String, Vec<String>, f32, Option<String>)> =
            Vec::new();
        let mut visited_menus = HashSet::new();
        collect_menu_controls(mg, "Menu", guid_to_text, &mut visited_menus, &mut raw_base);
        for (category, name, ctype, param, sub_params, val, icon_guid) in raw_base {
            unified_items.push(UnifiedMenuEntry {
                category,
                name,
                ctype,
                param,
                sub_params,
                val,
                icon_guid,
                ma_comp_fid: None,
                ma_is_default: None,
            });
        }
    }

    if let Some(ma) = ma_plan {
        for item in &ma.menu_items {
            let eff_param = if item.control_type == 203 {
                item.sub_params
                    .first()
                    .cloned()
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| item.param.clone())
            } else {
                item.param.clone()
            };
            unified_items.push(UnifiedMenuEntry {
                category: item.category.clone(),
                name: item.name.clone(),
                ctype: item.control_type,
                param: eff_param,
                sub_params: item.sub_params.clone(),
                val: item.value,
                icon_guid: item.icon_guid.clone(),
                ma_comp_fid: (item.comp_fid != 0).then_some(item.comp_fid),
                ma_is_default: (item.comp_fid != 0).then_some(item.is_default),
            });
        }
    }

    // Count how many distinct values share each parameter (to detect exclusive "radio" groups)
    let mut param_distinct_values: HashMap<String, HashSet<i32>> = HashMap::new();
    let mut menu_param_names: HashMap<(String, i32), (String, String, Option<String>)> =
        HashMap::new();
    for entry in &unified_items {
        if (entry.ctype == 101 || entry.ctype == 102) && !entry.param.is_empty() {
            param_distinct_values
                .entry(entry.param.clone())
                .or_default()
                .insert((entry.val * 100.0).round() as i32);
            menu_param_names
                .entry((entry.param.clone(), entry.val.round() as i32))
                .or_insert_with(|| {
                    (
                        entry.name.clone(),
                        entry.category.clone(),
                        entry.icon_guid.clone(),
                    )
                });
        }
    }

    let _ = blendshape_defaults; // default weights are resolved on final MmdModel

    // Deduplicate control IDs cleanly if two menus share identical category/name
    let mut used_ids: HashSet<String> = HashSet::new();
    let mut unique_id = |base: String| -> String {
        if used_ids.insert(base.clone()) {
            return base;
        }
        let mut idx = 2usize;
        loop {
            let cand = format!("{}#{}", base, idx);
            if used_ids.insert(cand.clone()) {
                return cand;
            }
            idx += 1;
        }
    };

    for entry in unified_items {
        let UnifiedMenuEntry {
            category,
            name,
            ctype,
            param,
            sub_params,
            val,
            icon_guid,
            ma_comp_fid,
            ma_is_default,
        } = entry;

        if ctype == 201 || ctype == 202 {
            // TwoAxisPuppet (201: 2 axes in -1..+1) or FourAxisPuppet (202: 4 axes in 0..1)
            let (min_v, max_v, axis_labels): (f32, f32, &[&str]) = if ctype == 201 {
                (-1.0, 1.0, &["Horizontal", "Vertical"])
            } else {
                (0.0, 1.0, &["Up", "Right", "Down", "Left"])
            };
            for (axis_i, axis_param) in sub_params.iter().enumerate() {
                if axis_param.is_empty() {
                    continue;
                }
                let drives_fx = fx_driven_params.contains(axis_param);
                let anim_pair = fx_radial_anims.get(axis_param).cloned();
                let mut morph_ops: Vec<(String, String, f32, f32)> = Vec::new();
                if let Some((ag, prefix)) = anim_pair {
                    used_anim_guids.insert(ag.clone());
                    let clip = get_anim(&ag, &prefix);
                    morph_ops = clip
                        .bs_ops
                        .into_iter()
                        .map(|(n, bs, v0, v1)| (n, bs, v1, v0))
                        .collect();
                    if let Some(ma) = ma_plan {
                        propagate_blendshape_sync_ops(&ma.blendshape_syncs, &mut morph_ops);
                    }
                }
                if !drives_fx && morph_ops.is_empty() {
                    continue;
                }
                if let Some(ref ig) = icon_guid {
                    plan.icon_guids.insert(ig.clone());
                }
                let axis_tag = axis_labels
                    .get(axis_i)
                    .copied()
                    .unwrap_or("Axis");
                let def_v = param_defaults
                    .get(axis_param)
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(min_v, max_v);
                plan.controls.push(RawVrcControl {
                    id: unique_id(format!("slider:{}/{}_{}", category, name, axis_tag)),
                    category: category.clone(),
                    name: format!("{} ({})", name, axis_tag),
                    kind: "slider".to_string(),
                    param: axis_param.clone(),
                    param_value: max_v,
                    default_value: def_v,
                    min_value: min_v,
                    max_value: max_v,
                    drives_fx,
                    icon_guid: icon_guid.clone(),
                    node_ops: Vec::new(),
                    morph_ops,
                    material_ops: Vec::new(),
                });
            }
            continue;
        }

        if ctype == 203 {
            // RadialPuppet slider (0..1)
            let drives_fx = !param.is_empty() && fx_driven_params.contains(&param);
            let anim_pair = fx_radial_anims.get(&param).cloned().or_else(|| {
                find_anim_guid_by_name(guid_to_path, &param)
                    .or_else(|| find_anim_guid_by_name(guid_to_path, &name))
                    .map(|g| (g, String::new()))
            });
            let mut morph_ops: Vec<(String, String, f32, f32)> = Vec::new();
            if let Some((ag, prefix)) = anim_pair {
                used_anim_guids.insert(ag.clone());
                let clip = get_anim(&ag, &prefix);
                morph_ops = clip
                    .bs_ops
                    .into_iter()
                    .map(|(n, bs, v0, v1)| (n, bs, v1, v0))
                    .collect();
                if let Some(ma) = ma_plan {
                    propagate_blendshape_sync_ops(&ma.blendshape_syncs, &mut morph_ops);
                }
            }
            if !drives_fx && morph_ops.is_empty() {
                continue;
            }
            if let Some(ref ig) = icon_guid {
                plan.icon_guids.insert(ig.clone());
            }
            let def_v = param_defaults.get(&param).copied().unwrap_or(0.0).clamp(0.0, 1.0);
            plan.controls.push(RawVrcControl {
                id: unique_id(format!("slider:{}/{}", category, name)),
                category,
                name,
                kind: "slider".to_string(),
                param,
                param_value: 1.0,
                default_value: def_v,
                min_value: 0.0,
                max_value: 1.0,
                drives_fx,
                icon_guid,
                node_ops: Vec::new(),
                morph_ops,
                material_ops: Vec::new(),
            });
            continue;
        }

        if ctype != 101 && ctype != 102 {
            continue;
        }

        let val_key = (val * 100.0).round() as i32;
        let on_anim_pair = fx_state_anims
            .get(&(param.clone(), val_key))
            .cloned()
            .flatten();
        let off_anim_pair = fx_state_anims
            .get(&(param.clone(), 0))
            .cloned()
            .flatten();

        let on_clip = on_anim_pair.as_ref().map(|(g, p)| {
            used_anim_guids.insert(g.clone());
            get_anim(g, p)
        });
        let off_clip = off_anim_pair.as_ref().map(|(g, p)| {
            used_anim_guids.insert(g.clone());
            get_anim(g, p)
        });

        let mut node_ops: Vec<(String, bool, bool)> = Vec::new();
        let mut morph_ops: Vec<(String, String, f32, f32)> = Vec::new();
        let mut material_ops: Vec<(String, usize, Option<String>, Option<String>)> = Vec::new();

        // 3a. Collect ops from FX `.anim` clips (base or MA `MergeAnimator` / `MergeBlendTree`)
        let mut touched_nodes: Vec<String> = Vec::new();
        let mut touched_bs: Vec<(String, String)> = Vec::new();
        let mut touched_mats: Vec<(String, usize)> = Vec::new();
        for clip_opt in [&on_clip, &off_clip] {
            if let Some(clip) = clip_opt {
                for (n, _, _) in &clip.active_ops {
                    if !touched_nodes.contains(n) {
                        touched_nodes.push(n.clone());
                    }
                }
                for (n, bs, _, _) in &clip.bs_ops {
                    let pair = (n.clone(), bs.clone());
                    if !touched_bs.contains(&pair) {
                        touched_bs.push(pair);
                    }
                }
                for (n, slot, _, _) in &clip.mat_ops {
                    let pair = (n.clone(), *slot);
                    if !touched_mats.contains(&pair) {
                        touched_mats.push(pair);
                    }
                }
            }
        }

        for n in touched_nodes {
            let prefab_default = !inactive_nodes.contains(&n);
            let on_vis = on_clip
                .as_ref()
                .and_then(|c| c.active_ops.iter().find(|(cn, _, _)| cn == &n).map(|x| x.2))
                .unwrap_or(prefab_default);
            let off_vis = off_clip
                .as_ref()
                .and_then(|c| c.active_ops.iter().find(|(cn, _, _)| cn == &n).map(|x| x.2))
                .unwrap_or(prefab_default);
            if on_vis != off_vis {
                if on_vis || off_vis {
                    if inactive_nodes.contains(&n) {
                        plan.keep_inactive_nodes.insert(n.clone());
                    }
                }
                node_ops.push((n, on_vis, off_vis));
            }
        }

        for (n, bs) in touched_bs {
            let on_w = on_clip
                .as_ref()
                .and_then(|c| {
                    c.bs_ops
                        .iter()
                        .find(|(cn, cbs, _, _)| cn == &n && cbs == &bs)
                        .map(|x| x.3)
                })
                .unwrap_or(f32::NAN);
            let off_w = off_clip
                .as_ref()
                .and_then(|c| {
                    c.bs_ops
                        .iter()
                        .find(|(cn, cbs, _, _)| cn == &n && cbs == &bs)
                        .map(|x| x.3)
                })
                .unwrap_or(f32::NAN);
            morph_ops.push((n, bs, on_w, off_w));
        }

        for (n, slot) in touched_mats {
            let on_mat = on_clip.as_ref().and_then(|c| {
                c.mat_ops
                    .iter()
                    .find(|(cn, s, _, _)| cn == &n && *s == slot)
                    .and_then(|x| x.3.clone())
            });
            let off_mat = off_clip.as_ref().and_then(|c| {
                c.mat_ops
                    .iter()
                    .find(|(cn, s, _, _)| cn == &n && *s == slot)
                    .and_then(|x| x.3.clone())
            });
            if on_mat != off_mat {
                if let Some(ref g) = on_mat {
                    plan.material_guids.insert(g.clone());
                }
                if let Some(ref g) = off_mat {
                    plan.material_guids.insert(g.clone());
                }
                material_ops.push((n, slot, on_mat, off_mat));
            }
        }

        // 3b. Collect ops from Modular Avatar ReactiveComponents bound to this MenuItem
        //     (ObjectToggle, ShapeChanger, MaterialSetter, MaterialSwap, plus 1-hop active-state triggers)
        if let (Some(ma), Some(comp_fid)) = (ma_plan, ma_comp_fid) {
            let mut toggled_go_fids: Vec<(i64, bool)> = Vec::new();

            for rule in &ma.reactions {
                if rule.controller_menu_item_fid != Some(comp_fid) || !rule.ancestors_active {
                    continue;
                }
                apply_ma_reaction_to_ops(
                    rule,
                    ma,
                    inactive_nodes,
                    &mut node_ops,
                    &mut morph_ops,
                    &mut material_ops,
                    &mut plan.keep_inactive_nodes,
                    &mut plan.material_guids,
                    &mut toggled_go_fids,
                );
            }

            // 1-hop active-state propagation: if this MenuItem toggles GameObject X active/inactive,
            // trigger any standalone ReactiveComponents living on X or its descendants.
            for (toggled_go, on_active) in toggled_go_fids {
                let subtree = ma
                    .go_subtree_fids
                    .get(&toggled_go)
                    .cloned()
                    .unwrap_or_else(|| vec![toggled_go]);
                for rule in &ma.reactions {
                    if rule.controller_menu_item_fid.is_some()
                        || !subtree.contains(&rule.host_go_fid)
                    {
                        continue;
                    }
                    // Effective inversion combines toggled direction & rule.inverted
                    let mut eff_rule = rule.clone();
                    eff_rule.inverted = if on_active {
                        rule.inverted
                    } else {
                        !rule.inverted
                    };
                    let mut ignored = Vec::new();
                    apply_ma_reaction_to_ops(
                        &eff_rule,
                        ma,
                        inactive_nodes,
                        &mut node_ops,
                        &mut morph_ops,
                        &mut material_ops,
                        &mut plan.keep_inactive_nodes,
                        &mut plan.material_guids,
                        &mut ignored,
                    );
                }
            }
        }

        // 3c. Propagate Modular Avatar `BlendshapeSync` bindings on all morph_ops
        if let Some(ma) = ma_plan {
            propagate_blendshape_sync_ops(&ma.blendshape_syncs, &mut morph_ops);
        }

        let drives_fx = !param.is_empty() && fx_driven_params.contains(&param);
        if !drives_fx && node_ops.is_empty() && morph_ops.is_empty() && material_ops.is_empty() {
            // Skip non-visual gimmicks (e.g. contact receivers)
            continue;
        }

        let is_radio = param_distinct_values
            .get(&param)
            .map(|s| s.len() > 1)
            .unwrap_or(false);
        let default_on = ma_is_default.unwrap_or_else(|| {
            let def_param = param_defaults.get(&param).copied().unwrap_or(0.0);
            (def_param - val).abs() < 0.01
        });

        if let Some(ref ig) = icon_guid {
            plan.icon_guids.insert(ig.clone());
        }

        plan.controls.push(RawVrcControl {
            id: unique_id(format!("menu:{}/{}", category, name)),
            category,
            name,
            kind: if is_radio { "radio" } else { "toggle" }.to_string(),
            param,
            param_value: val,
            default_value: if default_on { 1.0 } else { 0.0 },
            min_value: 0.0,
            max_value: 1.0,
            drives_fx,
            icon_guid,
            node_ops,
            morph_ops,
            material_ops,
        });
    }

    // 4. Discover standalone Facial expression `.anim` clips (e.g. `/Facial/Main facial/*.anim`, `/Facial/Sub facial/*.anim`)
    let mut facial_paths: Vec<(String, String)> = guid_to_path
        .iter()
        .filter(|(g, p)| {
            if used_anim_guids.contains(*g) {
                return false;
            }
            let l = p.to_ascii_lowercase();
            if !l.ends_with(".anim") {
                return false;
            }
            let is_facial = l.contains("/facial/")
                || l.contains("/facial ")
                || l.contains("/facial_")
                || l.contains("/expression/")
                || l.contains("/expressions/")
                || l.contains("/expression ")
                || l.contains("/expression_")
                || l.contains("/face/");
            let excluded = l.contains("basic")
                || l.contains("lipsync")
                || l.contains("afk")
                || l.contains("locomotion")
                || l.contains("gesture")
                || l.contains("contact")
                || l.contains("/ear/");
            is_facial && !excluded
        })
        .map(|(g, p)| (g.clone(), p.clone()))
        .collect();
    facial_paths.sort_by(|a, b| a.1.cmp(&b.1));

    for (ag, apath) in facial_paths {
        let clip = get_anim(&ag, "");
        let mut non_zero_bs: Vec<(String, String, f32, f32)> = clip
            .bs_ops
            .into_iter()
            .filter(|(_, _, _, v1)| *v1 > 0.01)
            .map(|(n, bs, _, v1)| (n, bs, v1, f32::NAN))
            .collect();
        if let Some(ma) = ma_plan {
            propagate_blendshape_sync_ops(&ma.blendshape_syncs, &mut non_zero_bs);
        }
        if non_zero_bs.is_empty() {
            continue;
        }
        let stem = Path::new(&apath)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Expression")
            .to_string();
        plan.controls.push(RawVrcControl {
            id: unique_id(format!("expr:{}", stem)),
            category: "Expressions".to_string(),
            name: stem,
            kind: "expression".to_string(),
            param: "__vrc_expression__".to_string(),
            param_value: 1.0,
            default_value: 0.0,
            min_value: 0.0,
            max_value: 1.0,
            drives_fx: false,
            icon_guid: None,
            node_ops: Vec::new(),
            morph_ops: non_zero_bs,
            material_ops: Vec::new(),
        });
    }

    // 5. Extract Action Layer (type == 4) & MA MergeAnimator (layerType == 4) Humanoid Muscle sequences
    let mut fx_ctrl_guids: Vec<String> = Vec::new();
    if let Some(ref fg) = fx_ctrl_guid {
        fx_ctrl_guids.push(fg.clone());
    }
    if let Some(ma) = ma_plan {
        for m in &ma.merged_animators {
            if m.layer_type == 5 && !m.controller_guid.is_empty() {
                if !fx_ctrl_guids.contains(&m.controller_guid) {
                    fx_ctrl_guids.push(m.controller_guid.clone());
                }
            }
        }
    }
    let action_sequences = super::vrc_action_anim::extract_action_sequences(
        prefab_docs_chain,
        ma_plan,
        &fx_ctrl_guids,
        guid_to_text,
        &menu_param_names,
    );
    for seq in &action_sequences {
        if let Some(ref ig) = seq.icon_guid {
            plan.icon_guids.insert(ig.clone());
        }
        plan.controls.push(RawVrcControl {
            id: seq.id.clone(),
            category: seq.category.clone(),
            name: seq.name.clone(),
            kind: "action".to_string(),
            param: "__vrc_action__".to_string(),
            param_value: 1.0,
            default_value: 0.0,
            min_value: 0.0,
            max_value: 1.0,
            drives_fx: false,
            icon_guid: seq.icon_guid.clone(),
            node_ops: Vec::new(),
            morph_ops: Vec::new(),
            material_ops: Vec::new(),
        });
    }
    plan.action_sequences = action_sequences;

    plan
}

#[allow(clippy::too_many_arguments)]
fn apply_ma_reaction_to_ops(
    rule: &super::modular_avatar::MaReactionRule,
    ma: &ModularAvatarPlan,
    inactive_nodes: &HashSet<String>,
    node_ops: &mut Vec<(String, bool, bool)>,
    morph_ops: &mut Vec<(String, String, f32, f32)>,
    material_ops: &mut Vec<(String, usize, Option<String>, Option<String>)>,
    keep_inactive_nodes: &mut HashSet<String>,
    material_guids: &mut HashSet<String>,
    toggled_go_fids: &mut Vec<(i64, bool)>,
) {
    match &rule.action {
        MaReactionAction::ObjectActive {
            target_go_fid,
            target_nodes,
            active,
        } => {
            // If `inverted == false`: fires when MenuItem ON -> `on_vis = *active`, `off_vis = !*active` (or base)
            // If `inverted == true`: fires when MenuItem OFF -> `off_vis = *active`, `on_vis = !*active` (base)
            let (on_vis, off_vis) = if rule.inverted {
                (!*active, *active)
            } else {
                (*active, !*active)
            };
            if *target_go_fid != 0 {
                toggled_go_fids.push((*target_go_fid, on_vis));
            }
            for n in target_nodes {
                if on_vis || off_vis {
                    if inactive_nodes.contains(n) || !off_vis {
                        keep_inactive_nodes.insert(n.clone());
                    }
                }
                if let Some(existing) = node_ops.iter_mut().find(|(cn, _, _)| cn == n) {
                    existing.1 = on_vis;
                    existing.2 = off_vis;
                } else {
                    node_ops.push((n.clone(), on_vis, off_vis));
                }
            }
        }
        MaReactionAction::ShapeSet {
            target_node,
            shape_name,
            value_0_1,
        } => {
            let (on_w, off_w) = if rule.inverted {
                (f32::NAN, *value_0_1)
            } else {
                (*value_0_1, f32::NAN)
            };
            if let Some(existing) = morph_ops
                .iter_mut()
                .find(|(cn, cs, _, _)| cn == target_node && cs == shape_name)
            {
                existing.2 = on_w;
                existing.3 = off_w;
            } else {
                morph_ops.push((target_node.clone(), shape_name.clone(), on_w, off_w));
            }
        }
        MaReactionAction::ShapeDelete {
            target_node,
            shape_name,
            cut_tag,
        } => {
            if let Some(tag) = cut_tag {
                // Dynamic triangle split submesh: reaction firing hides the cut region (`active = false`)
                let (on_vis, off_vis) = if rule.inverted {
                    (true, false)
                } else {
                    (false, true)
                };
                keep_inactive_nodes.insert(tag.clone());
                node_ops.push((tag.clone(), on_vis, off_vis));
            } else {
                // Fallback: drive shrink/delete blendshape to 1.0 when active
                let (on_w, off_w) = if rule.inverted {
                    (f32::NAN, 1.0)
                } else {
                    (1.0, f32::NAN)
                };
                morph_ops.push((target_node.clone(), shape_name.clone(), on_w, off_w));
            }
        }
        MaReactionAction::MaterialSet {
            target_node,
            slot,
            mat_guid,
        } => {
            material_guids.insert(mat_guid.clone());
            let (on_mat, off_mat) = if rule.inverted {
                (None, Some(mat_guid.clone()))
            } else {
                (Some(mat_guid.clone()), None)
            };
            if let Some(existing) = material_ops
                .iter_mut()
                .find(|(cn, s, _, _)| cn == target_node && *s == *slot)
            {
                existing.2 = on_mat;
                existing.3 = off_mat;
            } else {
                material_ops.push((target_node.clone(), *slot, on_mat, off_mat));
            }
        }
        MaReactionAction::MaterialSwap {
            root_go_fid,
            from_guid,
            to_guid,
        } => {
            material_guids.insert(to_guid.clone());
            let allowed_gos: Option<HashSet<i64>> = root_go_fid.map(|rg| {
                ma.go_subtree_fids
                    .get(&rg)
                    .cloned()
                    .unwrap_or_else(|| vec![rg])
                    .into_iter()
                    .collect()
            });
            for (&rg, slots) in &ma.renderer_slot_mat_guids {
                if let Some(ref allowed) = allowed_gos {
                    if !allowed.contains(&rg) {
                        continue;
                    }
                }
                let Some(node_name) = ma.go_names.get(&rg) else {
                    continue;
                };
                for (slot_idx, slot_guid_opt) in slots.iter().enumerate() {
                    if slot_guid_opt.as_deref() == Some(from_guid.as_str()) {
                        let (on_mat, off_mat) = if rule.inverted {
                            (None, Some(to_guid.clone()))
                        } else {
                            (Some(to_guid.clone()), None)
                        };
                        if let Some(existing) = material_ops
                            .iter_mut()
                            .find(|(cn, s, _, _)| cn == node_name && *s == slot_idx)
                        {
                            existing.2 = on_mat;
                            existing.3 = off_mat;
                        } else {
                            material_ops.push((node_name.clone(), slot_idx, on_mat, off_mat));
                        }
                    }
                }
            }
        }
        MaReactionAction::MeshCut { cut_tag } => {
            let (on_vis, off_vis) = if rule.inverted {
                (true, false)
            } else {
                (false, true)
            };
            keep_inactive_nodes.insert(cut_tag.clone());
            node_ops.push((cut_tag.clone(), on_vis, off_vis));
        }
    }
}

fn collect_menu_controls(
    menu_guid: &str,
    category: &str,
    guid_to_text: &HashMap<String, String>,
    visited: &mut HashSet<String>,
    out: &mut Vec<(String, String, i64, String, Vec<String>, f32, Option<String>)>,
) {
    if !visited.insert(menu_guid.to_string()) {
        return;
    }
    let Some(txt) = guid_to_text.get(menu_guid) else {
        return;
    };
    for doc in parse_unity_documents(txt) {
        let Some(controls) = doc.body.get("controls").and_then(YamlValue::as_seq) else {
            continue;
        };
        for ctrl in controls {
            let name = ctrl.get_str("name").unwrap_or("").trim().to_string();
            let ctype = ctrl.get_i64("type").unwrap_or(102);
            let icon_guid = ctrl
                .get("icon")
                .and_then(YamlValue::as_unity_ref)
                .filter(|r| !r.is_null())
                .and_then(|r| r.guid);

            if ctype == 103 {
                // SubMenu
                if let Some(sub_guid) = ctrl
                    .get("subMenu")
                    .and_then(YamlValue::as_unity_ref)
                    .and_then(|r| r.guid)
                {
                    let sub_cat = if name.is_empty() {
                        category.to_string()
                    } else {
                        name
                    };
                    collect_menu_controls(&sub_guid, &sub_cat, guid_to_text, visited, out);
                }
                continue;
            }

            let sub_params: Vec<String> = ctrl
                .get("subParameters")
                .and_then(YamlValue::as_seq)
                .map(|seq| {
                    seq.iter()
                        .map(|p| p.get_str("name").unwrap_or("").trim().to_string())
                        .collect()
                })
                .unwrap_or_default();
            let param = if ctype == 203 {
                sub_params
                    .first()
                    .cloned()
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        ctrl.get("parameter")
                            .and_then(|p| p.get_str("name"))
                            .map(|s| s.trim().to_string())
                    })
                    .unwrap_or_default()
            } else {
                ctrl.get("parameter")
                    .and_then(|p| p.get_str("name"))
                    .unwrap_or("")
                    .trim()
                    .to_string()
            };
            let val = ctrl.get_f32("value").unwrap_or(1.0);
            if !name.is_empty() {
                out.push((
                    category.to_string(),
                    name,
                    ctype,
                    param,
                    sub_params,
                    val,
                    icon_guid,
                ));
            }
        }
    }
}

fn parse_fx_controller(
    txt: &str,
    path_prefix: &str,
    param_remaps: &[MaParamConfig],
    state_anims: &mut HashMap<(String, i32), Option<(String, String)>>,
    radial_anims: &mut HashMap<String, (String, String)>,
) {
    let docs = parse_unity_documents(txt);
    struct StateInfo {
        motion_guid: Option<String>,
        motion_local_fid: i64,
    }
    let mut states: HashMap<i64, StateInfo> = HashMap::new();
    let mut blend_trees: HashMap<i64, &UnityDocument> = HashMap::new();

    let remap_param = |p: &str| -> String {
        if param_remaps.is_empty() {
            p.to_string()
        } else {
            apply_param_remaps(p, param_remaps, 0)
        }
    };

    for doc in &docs {
        if doc.class_id == 206 {
            blend_trees.insert(doc.file_id, doc);
        }
    }

    for doc in &docs {
        if doc.class_id == 1102 {
            let mref = doc.body.get("m_Motion").and_then(YamlValue::as_unity_ref);
            let motion_guid = mref
                .as_ref()
                .filter(|r| !r.is_null())
                .and_then(|r| r.guid.clone());
            let motion_local_fid = mref
                .as_ref()
                .filter(|r| r.guid.is_none() && r.file_id != 0)
                .map(|r| r.file_id)
                .unwrap_or(0);
            if doc.body.get_bool("m_TimeParameterActive") == Some(true) {
                if let (Some(tp), Some(ref mg)) = (
                    doc.body
                        .get_str("m_TimeParameter")
                        .map(str::trim)
                        .filter(|s| !s.is_empty()),
                    &motion_guid,
                ) {
                    let rtp = remap_param(tp);
                    radial_anims
                        .entry(rtp)
                        .or_insert_with(|| (mg.clone(), path_prefix.to_string()));
                }
            }
            if motion_local_fid != 0 && blend_trees.contains_key(&motion_local_fid) {
                extract_blend_tree_mappings(
                    motion_local_fid,
                    &blend_trees,
                    path_prefix,
                    &remap_param,
                    &mut HashSet::new(),
                    state_anims,
                    radial_anims,
                );
            }
            states.insert(
                doc.file_id,
                StateInfo {
                    motion_guid,
                    motion_local_fid,
                },
            );
        }
    }

    for doc in &docs {
        // Support both AnimatorStateTransition (1101) and AnimatorTransition (1109, used by SubStateMachine m_EntryTransitions)
        if doc.class_id != 1101 && doc.class_id != 1109 {
            continue;
        }
        let Some(dst_fid) = doc
            .body
            .get("m_DstState")
            .and_then(YamlValue::as_unity_ref)
            .map(|r| r.file_id)
        else {
            continue;
        };
        let Some(state) = states.get(&dst_fid) else {
            continue;
        };
        let _ = state.motion_local_fid;
        let Some(conds) = doc.body.get("m_Conditions").and_then(YamlValue::as_seq) else {
            continue;
        };
        if conds.len() != 1 {
            continue;
        }
        let c = &conds[0];
        let mode = c.get_i64("m_ConditionMode").unwrap_or(0);
        let Some(event) = c
            .get_str("m_ConditionEvent")
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let thresh = c.get_f32("m_EventTreshold").unwrap_or(0.0);
        let target_val_key = match mode {
            1 => Some(100),                                  // Bool true
            2 => Some(0),                                    // Bool false
            3 if thresh >= 0.0 && thresh < 1.0 => Some(100), // Float Greater (e.g. > 0.5 -> ON)
            4 if thresh > 0.0 && thresh <= 1.0 => Some(0),   // Float Less (e.g. < 0.5 -> OFF)
            6 => Some((thresh * 100.0).round() as i32),      // Equals
            _ => None,
        };
        if let Some(vk) = target_val_key {
            let key = (remap_param(event), vk);
            let pair = state
                .motion_guid
                .as_ref()
                .map(|g| (g.clone(), path_prefix.to_string()));
            match state_anims.get(&key) {
                Some(Some(_)) => {}
                _ => {
                    state_anims.insert(key, pair);
                }
            }
        }
    }
}

fn parse_merged_blend_tree(
    txt: &str,
    motion_guid: &str,
    motion_file_id: i64,
    path_prefix: &str,
    param_remaps: &[MaParamConfig],
    state_anims: &mut HashMap<(String, i32), Option<(String, String)>>,
    radial_anims: &mut HashMap<String, (String, String)>,
) {
    let docs = parse_unity_documents(txt);
    let mut blend_trees: HashMap<i64, &UnityDocument> = HashMap::new();
    for doc in &docs {
        if doc.class_id == 206 {
            blend_trees.insert(doc.file_id, doc);
        }
    }
    let remap_param = |p: &str| -> String {
        if param_remaps.is_empty() {
            p.to_string()
        } else {
            apply_param_remaps(p, param_remaps, 0)
        }
    };
    if let Some(root_fid) = if blend_trees.contains_key(&motion_file_id) {
        Some(motion_file_id)
    } else {
        blend_trees.keys().next().copied()
    } {
        extract_blend_tree_mappings(
            root_fid,
            &blend_trees,
            path_prefix,
            &remap_param,
            &mut HashSet::new(),
            state_anims,
            radial_anims,
        );
    } else {
        let _ = motion_guid;
    }
}

fn extract_blend_tree_mappings<F: Fn(&str) -> String>(
    bt_fid: i64,
    blend_trees: &HashMap<i64, &UnityDocument>,
    path_prefix: &str,
    remap_param: &F,
    visited: &mut HashSet<i64>,
    state_anims: &mut HashMap<(String, i32), Option<(String, String)>>,
    radial_anims: &mut HashMap<String, (String, String)>,
) {
    if !visited.insert(bt_fid) {
        return;
    }
    let Some(&doc) = blend_trees.get(&bt_fid) else {
        return;
    };
    let blend_type = doc.body.get_i64("m_BlendType").unwrap_or(0); // 0=Simple1D, 4=Direct
    let blend_param = doc
        .body
        .get_str("m_BlendParameter")
        .map(str::trim)
        .unwrap_or("");
    let Some(childs) = doc.body.get("m_Childs").and_then(YamlValue::as_seq) else {
        return;
    };

    if blend_type == 0 && !blend_param.is_empty() {
        let rp = remap_param(blend_param);
        for ch in childs {
            let thresh = ch.get_f32("m_Threshold").unwrap_or(0.0);
            if let Some(mref) = ch.get("m_Motion").and_then(YamlValue::as_unity_ref) {
                if let Some(mg) = mref.guid {
                    let vk = (thresh * 100.0).round() as i32;
                    state_anims
                        .entry((rp.clone(), vk))
                        .or_insert_with(|| Some((mg.clone(), path_prefix.to_string())));
                    if (thresh - 1.0).abs() < 0.05 || childs.len() == 1 {
                        radial_anims
                            .entry(rp.clone())
                            .or_insert_with(|| (mg, path_prefix.to_string()));
                    }
                } else if mref.file_id != 0 && blend_trees.contains_key(&mref.file_id) {
                    extract_blend_tree_mappings(
                        mref.file_id,
                        blend_trees,
                        path_prefix,
                        remap_param,
                        visited,
                        state_anims,
                        radial_anims,
                    );
                }
            }
        }
    } else if blend_type == 4 {
        // Direct BlendTree: each child can be driven by its own `m_DirectBlendParameter`
        for ch in childs {
            let dp = ch
                .get_str("m_DirectBlendParameter")
                .map(str::trim)
                .unwrap_or("");
            let Some(mref) = ch.get("m_Motion").and_then(YamlValue::as_unity_ref) else {
                continue;
            };
            if mref.guid.is_none() && mref.file_id != 0 && blend_trees.contains_key(&mref.file_id) {
                extract_blend_tree_mappings(
                    mref.file_id,
                    blend_trees,
                    path_prefix,
                    remap_param,
                    visited,
                    state_anims,
                    radial_anims,
                );
            } else if let Some(mg) = mref.guid {
                if !dp.is_empty() && !dp.starts_with("__ModularAvatarInternal/") {
                    let rdp = remap_param(dp);
                    state_anims
                        .entry((rdp.clone(), 100))
                        .or_insert_with(|| Some((mg.clone(), path_prefix.to_string())));
                    radial_anims
                        .entry(rdp)
                        .or_insert_with(|| (mg, path_prefix.to_string()));
                }
            }
        }
    }
}

fn find_anim_guid_by_name(guid_to_path: &HashMap<String, String>, name: &str) -> Option<String> {
    let target = name.trim().to_ascii_lowercase();
    guid_to_path
        .iter()
        .find(|(_, p)| {
            let l = p.to_ascii_lowercase();
            l.ends_with(".anim")
                && Path::new(p)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .map(|s| s.to_ascii_lowercase() == target)
                    .unwrap_or(false)
        })
        .map(|(g, _)| g.clone())
}

fn resolve_anim_node_name(path: &str, path_prefix: &str) -> String {
    if !path.is_empty() {
        return path.rsplit('/').next().unwrap_or(path).to_string();
    }
    if !path_prefix.is_empty() {
        return path_prefix
            .rsplit('/')
            .next()
            .unwrap_or(path_prefix)
            .to_string();
    }
    String::new()
}

fn parse_anim_mat_slot(attr: &str) -> Option<usize> {
    let rest = attr.strip_prefix("m_Materials.Array.data[")?;
    let end = rest.find(']')?;
    rest[..end].parse::<usize>().ok()
}

fn parse_unity_anim(txt: &str, path_prefix: &str) -> ParsedAnimClip {
    let mut out = ParsedAnimClip::default();
    let docs = parse_unity_documents(txt);
    for doc in docs {
        if doc.class_id != 74 {
            continue;
        }
        if let Some(curves) = doc.body.get("m_FloatCurves").and_then(YamlValue::as_seq) {
            for entry in curves {
                let attr = entry.get_str("attribute").unwrap_or("");
                let path = entry.get_str("path").unwrap_or("");
                if attr.is_empty() {
                    continue;
                }
                let node_name = resolve_anim_node_name(path, path_prefix);
                if node_name.is_empty() {
                    continue;
                }
                let keys = parse_anim_curve(entry.get("curve"));
                if keys.is_empty() {
                    continue;
                }
                let first_val = keys[0].1;
                let last_val = keys[keys.len() - 1].1;
                let cid = entry.get_i64("classID").unwrap_or(0);
                if attr == "m_IsActive" || (attr == "m_Enabled" && (cid == 23 || cid == 137)) {
                    out.active_ops
                        .push((node_name, first_val > 0.5, last_val > 0.5));
                } else if let Some(bs_name) = attr.strip_prefix("blendShape.") {
                    out.bs_ops.push((
                        node_name,
                        bs_name.to_string(),
                        (first_val / 100.0).clamp(0.0, 1.0),
                        (last_val / 100.0).clamp(0.0, 1.0),
                    ));
                }
            }
        }
        // Parse `m_PPtrCurves` for `m_Materials.Array.data[N]` material swap animations
        if let Some(pptr_curves) = doc.body.get("m_PPtrCurves").and_then(YamlValue::as_seq) {
            for entry in pptr_curves {
                let attr = entry.get_str("attribute").unwrap_or("");
                let Some(slot) = parse_anim_mat_slot(attr) else {
                    continue;
                };
                let path = entry.get_str("path").unwrap_or("");
                let node_name = resolve_anim_node_name(path, path_prefix);
                if node_name.is_empty() {
                    continue;
                }
                let Some(keys) = entry.get("curve").and_then(YamlValue::as_seq) else {
                    continue;
                };
                if keys.is_empty() {
                    continue;
                }
                let first_g = keys
                    .first()
                    .and_then(|k| k.get("value"))
                    .and_then(YamlValue::as_unity_ref)
                    .and_then(|r| r.guid);
                let last_g = keys
                    .last()
                    .and_then(|k| k.get("value"))
                    .and_then(YamlValue::as_unity_ref)
                    .and_then(|r| r.guid);
                if first_g.is_some() || last_g.is_some() {
                    out.mat_ops.push((node_name, slot, first_g, last_g));
                }
            }
        }
    }
    out
}

/// Static bone rest-pose override evaluated from FX / Modular Avatar default Animator states
/// (e.g. nine-tailed fox `tail_rotate*` fan-out poses stored in default BlendTrees).
/// Keyed by `(parent_segment_in_anim_path, leaf_bone_name)` so case-sensitive Unity paths
/// (such as `ear_root/ear_L` vs `Ear_root/ear_L`) never falsely collide.
#[derive(Clone, Debug, Default)]
pub(crate) struct DefaultBonePoseOverride {
    pub euler_deg: Option<[f32; 3]>,
    pub scale: Option<[f32; 3]>,
}

/// Evaluate default states of the avatar's FX AnimatorController and any Modular Avatar
/// `MergeAnimator` FX controllers (using `VRCExpressionParameters` + MA `Parameters` defaults)
/// to collect static bone local Euler rotation & scale overrides (`m_EulerCurves` / `m_ScaleCurves`).
/// Convert Unity left-handed intrinsic Z-X-Y Euler degrees into right-handed (negate-X) quaternion.
pub(crate) fn unity_euler_deg_to_rh_quat(euler_deg: [f32; 3]) -> Quat {
    let rx = euler_deg[0].to_radians();
    let ry = euler_deg[1].to_radians();
    let rz = euler_deg[2].to_radians();
    // Unity Euler(rx, ry, rz) = Ry(ry) * Rx(rx) * Rz(rz) in LH; under S = diag(-1, 1, 1) -> RH:
    // Rx stays +rx, Ry becomes -ry, Rz becomes -rz.
    Quat::from_rotation_y(-ry) * Quat::from_rotation_x(rx) * Quat::from_rotation_z(-rz)
}

#[derive(Clone, Debug)]
pub(crate) struct FxUnboundBoneClip {
    /// ((parent_name_opt, leaf_bone_name), target_local_rot_rh, target_local_scale)
    pub curves: Vec<((Option<String>, String), Option<Quat>, Option<Vec3>)>,
    /// (node_name, blendshape_name, target_weight_0_to_1)
    pub morph_curves: Vec<(String, String, f32)>,
}

#[derive(Clone, Debug)]
pub(crate) enum FxMotionNode {
    Clip(usize),
    Blend1D {
        param: String,
        children: Vec<(f32, FxMotionNode)>,
    },
    Blend2D {
        param_x: String,
        param_y: String,
        blend_type: u8,
        children: Vec<([f32; 2], FxMotionNode)>,
    },
    Direct {
        children: Vec<(String, FxMotionNode)>,
    },
    All(Vec<FxMotionNode>),
}

/// Unbound runtime VRChat FX / Modular Avatar BlendTree bone-pose graph.
#[derive(Clone, Debug, Default)]
pub(crate) struct VrcFxPoseGraph {
    pub roots: Vec<FxMotionNode>,
    pub clips: Vec<FxUnboundBoneClip>,
    pub default_params: HashMap<String, f32>,
    pub referenced_params: HashSet<String>,
}

#[derive(Clone, Copy, Debug)]
struct FxBoneBinding {
    bone_index: usize,
    parent_bind_world_rot: Quat,
    bind_local_rot: Quat,
    bind_local_scale: Vec3,
}

#[derive(Clone, Debug)]
struct FxCompiledClip {
    /// (binding_idx, target_local_rot_rh, target_local_scale)
    curves: Vec<(usize, Option<Quat>, Option<Vec3>)>,
    /// (morph_binding_idx, target_weight_0_to_1)
    morph_curves: Vec<(usize, f32)>,
}

/// Bound, zero-allocation-per-frame runtime evaluator for VRChat FX / MA BlendTree bone & morph poses.
#[derive(Clone, Debug)]
pub struct VrcFxPoseRuntime {
    roots: Vec<FxMotionNode>,
    clips: Vec<FxCompiledClip>,
    bindings: Vec<FxBoneBinding>,
    morph_bindings: Vec<usize>,
    default_params: HashMap<String, f32>,
    params: HashMap<String, f32>,
    /// Cached per-bone animation overrides: (bone_index, anim_rot_opt, anim_scale_opt)
    cached_overrides: Vec<(usize, Option<Quat>, Option<Vec3>)>,
    /// Cached per-morph weight overrides: (morph_index, weight_0_to_1)
    cached_morph_overrides: Vec<(usize, f32)>,
    dirty: bool,
}

impl VrcFxPoseRuntime {
    /// Compile an unbound `VrcFxPoseGraph` against the final `FbxSceneSummary` nodes, morphs, and `BoneSet` basis.
    pub(crate) fn compile(
        graph: &VrcFxPoseGraph,
        augmented_summary: &FbxSceneSummary,
        morph_lookup: &HashMap<String, usize>,
        virtual_bone_offset: usize,
        basis_rot: Quat,
    ) -> Option<Self> {
        if graph.roots.is_empty() || graph.clips.is_empty() {
            return None;
        }
        let n_nodes = augmented_summary.nodes.len();
        // Precompute bind world rotations & local rotations/scales in FBX right-handed space
        let mut world_rots = vec![Quat::IDENTITY; n_nodes];
        let mut world_scales = vec![Vec3::ONE; n_nodes];
        for (i, node) in augmented_summary.nodes.iter().enumerate() {
            let (s, r, _) = node.node_to_world.to_scale_rotation_translation();
            world_rots[i] = if r.is_finite() { r.normalize() } else { Quat::IDENTITY };
            world_scales[i] = if s.is_finite() { s } else { Vec3::ONE };
        }

        // Map (parent_name_opt, leaf_name) -> node_index (exact case-sensitive match!)
        let mut by_parent_leaf: HashMap<(Option<String>, String), usize> = HashMap::new();
        let mut by_leaf: HashMap<String, usize> = HashMap::new();
        for (i, node) in augmented_summary.nodes.iter().enumerate() {
            let p_name = node
                .parent
                .and_then(|pi| augmented_summary.nodes.get(pi))
                .map(|pn| pn.name.clone());
            by_parent_leaf.insert((p_name, node.name.clone()), i);
            by_leaf.entry(node.name.clone()).or_insert(i);
        }

        let mut node_to_binding: HashMap<usize, usize> = HashMap::new();
        let mut bindings: Vec<FxBoneBinding> = Vec::new();
        let mut morph_idx_to_binding: HashMap<usize, usize> = HashMap::new();
        let mut morph_bindings: Vec<usize> = Vec::new();
        let mut compiled_clips: Vec<FxCompiledClip> = Vec::with_capacity(graph.clips.len());

        for clip in &graph.clips {
            let mut curves = Vec::new();
            for ((parent_opt, leaf), rot_opt, scale_opt) in &clip.curves {
                let node_idx_opt = if parent_opt.is_some() {
                    by_parent_leaf
                        .get(&(parent_opt.clone(), leaf.clone()))
                        .copied()
                } else {
                    by_leaf.get(leaf).copied()
                };
                let Some(node_idx) = node_idx_opt else {
                    continue;
                };
                let bind_idx = *node_to_binding.entry(node_idx).or_insert_with(|| {
                    let parent_idx = augmented_summary.nodes[node_idx].parent;
                    let p_world_rot_fbx = parent_idx
                        .map(|pi| world_rots[pi])
                        .unwrap_or(Quat::IDENTITY);
                    let p_world_scale_fbx = parent_idx
                        .map(|pi| world_scales[pi])
                        .unwrap_or(Vec3::ONE);
                    let bind_local_rot = (p_world_rot_fbx.inverse() * world_rots[node_idx]).normalize();
                    let bind_local_scale = Vec3::new(
                        if p_world_scale_fbx.x.abs() > 1e-6 {
                            world_scales[node_idx].x / p_world_scale_fbx.x
                        } else {
                            1.0
                        },
                        if p_world_scale_fbx.y.abs() > 1e-6 {
                            world_scales[node_idx].y / p_world_scale_fbx.y
                        } else {
                            1.0
                        },
                        if p_world_scale_fbx.z.abs() > 1e-6 {
                            world_scales[node_idx].z / p_world_scale_fbx.z
                        } else {
                            1.0
                        },
                    );
                    let idx = bindings.len();
                    bindings.push(FxBoneBinding {
                        bone_index: node_idx + virtual_bone_offset,
                        parent_bind_world_rot: (basis_rot * p_world_rot_fbx).normalize(),
                        bind_local_rot,
                        bind_local_scale,
                    });
                    idx
                });
                curves.push((bind_idx, *rot_opt, *scale_opt));
            }

            let mut morph_curves = Vec::new();
            for (node_name, bs_name, weight) in &clip.morph_curves {
                let full_key = format!("{} [{}]", bs_name, node_name).to_ascii_lowercase();
                let Some(&morph_idx) = morph_lookup.get(&full_key) else {
                    continue;
                };
                let m_bind_idx = *morph_idx_to_binding.entry(morph_idx).or_insert_with(|| {
                    let idx = morph_bindings.len();
                    morph_bindings.push(morph_idx);
                    idx
                });
                morph_curves.push((m_bind_idx, *weight));
            }

            compiled_clips.push(FxCompiledClip {
                curves,
                morph_curves,
            });
        }

        if bindings.is_empty() && morph_bindings.is_empty() {
            return None;
        }

        let mut rt = Self {
            roots: graph.roots.clone(),
            clips: compiled_clips,
            bindings,
            morph_bindings,
            default_params: graph.default_params.clone(),
            params: graph.default_params.clone(),
            cached_overrides: Vec::new(),
            cached_morph_overrides: Vec::new(),
            dirty: true,
        };
        rt.evaluate_if_dirty();
        Some(rt)
    }

    /// Replace live user-overridden VRChat parameters (omitted parameters revert to defaults).
    pub fn set_parameters(&mut self, updates: &[(String, f32)]) {
        self.params = self.default_params.clone();
        for (k, v) in updates {
            if v.is_finite() {
                self.params.insert(k.clone(), *v);
            }
        }
        self.dirty = true;
    }

    /// Re-evaluate BlendTrees if parameters changed and return cached per-bone animation overrides.
    pub fn overrides(&mut self) -> &[(usize, Option<Quat>, Option<Vec3>)] {
        self.evaluate_if_dirty();
        &self.cached_overrides
    }

    /// Re-evaluate BlendTrees if parameters changed and return cached per-morph weight overrides.
    pub fn morph_overrides(&mut self) -> &[(usize, f32)] {
        self.evaluate_if_dirty();
        &self.cached_morph_overrides
    }

    /// Returns parameter names whose BlendTree subtrees actually bind to at least one bone or morph
    /// on the compiled avatar (excluding dead/unloaded world-gimmick props).
    pub fn active_params(&self) -> HashSet<String> {
        let mut out = HashSet::new();
        for root in &self.roots {
            collect_active_fx_params(root, &self.clips, &mut out);
        }
        out
    }

    fn evaluate_if_dirty(&mut self) {
        if !self.dirty {
            return;
        }
        self.dirty = false;
        self.cached_overrides.clear();
        self.cached_morph_overrides.clear();

        let n_bind = self.bindings.len();
        let n_morph = self.morph_bindings.len();
        // Per-binding accumulators for hemisphere-aligned quaternion nlerp and linear scale blend
        let mut rot_ref: Vec<Option<Quat>> = vec![None; n_bind];
        let mut rot_sum: Vec<[f32; 4]> = vec![[0.0; 4]; n_bind];
        let mut rot_w: Vec<f32> = vec![0.0; n_bind];
        let mut scale_sum: Vec<Vec3> = vec![Vec3::ZERO; n_bind];
        let mut scale_w: Vec<f32> = vec![0.0; n_bind];
        let mut morph_sum: Vec<f32> = vec![0.0; n_morph];
        let mut morph_w: Vec<f32> = vec![0.0; n_morph];

        let mut weighted_clips: Vec<(usize, f32)> = Vec::new();
        for root in &self.roots {
            eval_fx_motion_node(root, 1.0, &self.params, &mut weighted_clips);
        }

        for (clip_idx, weight) in weighted_clips {
            if weight <= 1e-5 {
                continue;
            }
            let Some(clip) = self.clips.get(clip_idx) else {
                continue;
            };
            for &(bind_idx, rot_opt, scale_opt) in &clip.curves {
                if let Some(q) = rot_opt {
                    let aligned = match rot_ref[bind_idx] {
                        Some(r) if r.dot(q) < 0.0 => -q,
                        Some(_) => q,
                        None => {
                            rot_ref[bind_idx] = Some(q);
                            q
                        }
                    };
                    rot_sum[bind_idx][0] += aligned.x * weight;
                    rot_sum[bind_idx][1] += aligned.y * weight;
                    rot_sum[bind_idx][2] += aligned.z * weight;
                    rot_sum[bind_idx][3] += aligned.w * weight;
                    rot_w[bind_idx] += weight;
                }
                if let Some(s) = scale_opt {
                    scale_sum[bind_idx] += s * weight;
                    scale_w[bind_idx] += weight;
                }
            }
            for &(m_bind_idx, m_val) in &clip.morph_curves {
                morph_sum[m_bind_idx] += m_val * weight;
                morph_w[m_bind_idx] += weight;
            }
        }

        for (bind_idx, b) in self.bindings.iter().enumerate() {
            let anim_rot = if rot_w[bind_idx] > 1e-5 {
                let q = Quat::from_xyzw(
                    rot_sum[bind_idx][0],
                    rot_sum[bind_idx][1],
                    rot_sum[bind_idx][2],
                    rot_sum[bind_idx][3],
                );
                if q.length_squared() > 1e-8 {
                    let l_target = q.normalize();
                    let local_delta = l_target * b.bind_local_rot.inverse();
                    let world_delta =
                        (b.parent_bind_world_rot * local_delta * b.parent_bind_world_rot.inverse())
                            .normalize();
                    Some(world_delta)
                } else {
                    None
                }
            } else {
                None
            };

            let anim_scale = if scale_w[bind_idx] > 1e-5 {
                let s_target = scale_sum[bind_idx] / scale_w[bind_idx];
                Some(Vec3::new(
                    if b.bind_local_scale.x.abs() > 1e-5 {
                        s_target.x / b.bind_local_scale.x
                    } else {
                        s_target.x
                    },
                    if b.bind_local_scale.y.abs() > 1e-5 {
                        s_target.y / b.bind_local_scale.y
                    } else {
                        s_target.y
                    },
                    if b.bind_local_scale.z.abs() > 1e-5 {
                        s_target.z / b.bind_local_scale.z
                    } else {
                        s_target.z
                    },
                ))
            } else {
                None
            };

            if anim_rot.is_some() || anim_scale.is_some() {
                self.cached_overrides.push((b.bone_index, anim_rot, anim_scale));
            }
        }

        for (m_bind_idx, &morph_idx) in self.morph_bindings.iter().enumerate() {
            if morph_w[m_bind_idx] > 1e-5 {
                let w = (morph_sum[m_bind_idx] / morph_w[m_bind_idx]).clamp(0.0, 1.0);
                self.cached_morph_overrides.push((morph_idx, w));
            }
        }
    }
}

fn collect_active_fx_params(
    node: &FxMotionNode,
    clips: &[FxCompiledClip],
    out: &mut HashSet<String>,
) -> bool {
    match node {
        FxMotionNode::Clip(idx) => clips
            .get(*idx)
            .is_some_and(|c| !c.curves.is_empty() || !c.morph_curves.is_empty()),
        FxMotionNode::All(children) => {
            let mut any = false;
            for ch in children {
                if collect_active_fx_params(ch, clips, out) {
                    any = true;
                }
            }
            any
        }
        FxMotionNode::Direct { children } => {
            let mut any = false;
            for (p, ch) in children {
                if collect_active_fx_params(ch, clips, out) {
                    any = true;
                    if !p.is_empty() {
                        out.insert(p.clone());
                    }
                }
            }
            any
        }
        FxMotionNode::Blend1D { param, children } => {
            let mut any = false;
            for (_, ch) in children {
                if collect_active_fx_params(ch, clips, out) {
                    any = true;
                }
            }
            if any && !param.is_empty() {
                out.insert(param.clone());
            }
            any
        }
        FxMotionNode::Blend2D {
            param_x,
            param_y,
            children,
            ..
        } => {
            let mut any = false;
            for (_, ch) in children {
                if collect_active_fx_params(ch, clips, out) {
                    any = true;
                }
            }
            if any {
                if !param_x.is_empty() {
                    out.insert(param_x.clone());
                }
                if !param_y.is_empty() {
                    out.insert(param_y.clone());
                }
            }
            any
        }
    }
}

fn eval_fx_motion_node(
    node: &FxMotionNode,
    weight: f32,
    params: &HashMap<String, f32>,
    out: &mut Vec<(usize, f32)>,
) {
    if weight <= 1e-5 {
        return;
    }
    match node {
        FxMotionNode::Clip(idx) => out.push((*idx, weight)),
        FxMotionNode::All(children) => {
            for ch in children {
                eval_fx_motion_node(ch, weight, params, out);
            }
        }
        FxMotionNode::Direct { children } => {
            for (p, ch) in children {
                let w = params.get(p).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                if w > 1e-5 {
                    eval_fx_motion_node(ch, weight * w, params, out);
                }
            }
        }
        FxMotionNode::Blend1D { param, children } => {
            if children.is_empty() {
                return;
            }
            if children.len() == 1 {
                eval_fx_motion_node(&children[0].1, weight, params, out);
                return;
            }
            let val = params.get(param).copied().unwrap_or(0.0);
            if val <= children[0].0 {
                eval_fx_motion_node(&children[0].1, weight, params, out);
                return;
            }
            let last = children.len() - 1;
            if val >= children[last].0 {
                eval_fx_motion_node(&children[last].1, weight, params, out);
                return;
            }
            for i in 0..last {
                let t0 = children[i].0;
                let t1 = children[i + 1].0;
                if val >= t0 && val <= t1 {
                    let span = t1 - t0;
                    if span.abs() < 1e-5 {
                        eval_fx_motion_node(&children[i].1, weight, params, out);
                    } else {
                        let a = ((val - t0) / span).clamp(0.0, 1.0);
                        eval_fx_motion_node(&children[i].1, weight * (1.0 - a), params, out);
                        eval_fx_motion_node(&children[i + 1].1, weight * a, params, out);
                    }
                    return;
                }
            }
        }
        FxMotionNode::Blend2D {
            param_x,
            param_y,
            blend_type,
            children,
        } => {
            if children.is_empty() {
                return;
            }
            let vx = params.get(param_x).copied().unwrap_or(0.0);
            let vy = params.get(param_y).copied().unwrap_or(0.0);
            let positions: Vec<[f32; 2]> = children.iter().map(|(p, _)| *p).collect();
            let weights = eval_blend_2d_weights([vx, vy], &positions, *blend_type);
            for ((_, ch), w) in children.iter().zip(weights.into_iter()) {
                if w > 1e-5 {
                    eval_fx_motion_node(ch, weight * w, params, out);
                }
            }
        }
    }
}

/// Johansen (2009) Gradient Band Interpolation matching Unity's 2D BlendTree
/// (`blend_type == 1|2`: Directional2D, `blend_type == 3`: FreeformCartesian2D).
pub(crate) fn eval_blend_2d_weights(target: [f32; 2], points: &[[f32; 2]], blend_type: u8) -> Vec<f32> {
    let n = points.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    // Exact corner snap so control points like (0, -1) or (0, 0) produce exact 1.0 weights
    for (i, p) in points.iter().enumerate() {
        let dx = target[0] - p[0];
        let dy = target[1] - p[1];
        if dx * dx + dy * dy < 1e-6 {
            let mut w = vec![0.0; n];
            w[i] = 1.0;
            return w;
        }
    }

    let mut weights = vec![0.0f32; n];
    if blend_type == 3 {
        // FreeformCartesian2D
        for i in 0..n {
            let pi = points[i];
            let mut wi = 1.0f32;
            for j in 0..n {
                if i == j {
                    continue;
                }
                let pj = points[j];
                let dij_x = pj[0] - pi[0];
                let dij_y = pj[1] - pi[1];
                let len_sq = dij_x * dij_x + dij_y * dij_y;
                if len_sq < 1e-8 {
                    continue;
                }
                let dit_x = target[0] - pi[0];
                let dit_y = target[1] - pi[1];
                let h = 1.0 - (dit_x * dij_x + dit_y * dij_y) / len_sq;
                wi = wi.min(h.clamp(0.0, 1.0));
            }
            weights[i] = wi;
        }
    } else {
        // SimpleDirectional2D (1) / FreeformDirectional2D (2) — Polar Gradient Band
        let signed_angle = |a: [f32; 2], b: [f32; 2]| -> f32 {
            let la = (a[0] * a[0] + a[1] * a[1]).sqrt();
            let lb = (b[0] * b[0] + b[1] * b[1]).sqrt();
            if la < 1e-5 || lb < 1e-5 {
                0.0
            } else {
                let cross = a[0] * b[1] - a[1] * b[0];
                let dot = a[0] * b[0] + a[1] * b[1];
                cross.atan2(dot)
            }
        };
        let rt = (target[0] * target[0] + target[1] * target[1]).sqrt();
        for i in 0..n {
            let pi = points[i];
            let ri = (pi[0] * pi[0] + pi[1] * pi[1]).sqrt();
            let mut wi = 1.0f32;
            for j in 0..n {
                if i == j {
                    continue;
                }
                let pj = points[j];
                let rj = (pj[0] * pj[0] + pj[1] * pj[1]).sqrt();
                let r_avg = ((ri + rj) * 0.5).max(1e-4);
                let (v_ij_x, v_ij_y, v_it_x, v_it_y) = if ri < 1e-5 {
                    // i is at origin: angle to j is 0, angle to target is 0 (pure radial falloff)
                    ((rj - ri) / r_avg, 0.0, (rt - ri) / r_avg, 0.0)
                } else {
                    let ang_ij = signed_angle(pi, pj) * 2.0;
                    let ang_it = if rt < 1e-5 {
                        0.0
                    } else {
                        signed_angle(pi, target) * 2.0
                    };
                    ((rj - ri) / r_avg, ang_ij, (rt - ri) / r_avg, ang_it)
                };
                let len_sq = v_ij_x * v_ij_x + v_ij_y * v_ij_y;
                if len_sq < 1e-8 {
                    continue;
                }
                let h = 1.0 - (v_it_x * v_ij_x + v_it_y * v_ij_y) / len_sq;
                wi = wi.min(h.clamp(0.0, 1.0));
            }
            weights[i] = wi;
        }
    }

    let sum: f32 = weights.iter().sum();
    if sum > 1e-6 {
        for w in &mut weights {
            *w /= sum;
        }
    } else {
        // Fallback: nearest neighbor
        let mut best_i = 0usize;
        let mut best_d = f32::MAX;
        for (i, p) in points.iter().enumerate() {
            let d = (target[0] - p[0]).powi(2) + (target[1] - p[1]).powi(2);
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        weights[best_i] = 1.0;
    }
    weights
}

/// Build a runtime-evaluatable `VrcFxPoseGraph` from FX `AnimatorController` and Modular Avatar
/// `MergeAnimator` / `MergeBlendTree` components (preserving all 1D/2D/Direct BlendTree parameters).
pub(crate) fn build_vrc_fx_pose_graph(
    prefab_docs_chain: &[(String, Vec<UnityDocument>)],
    ma_plan: Option<&ModularAvatarPlan>,
    guid_to_path: &HashMap<String, String>,
    guid_to_text: &HashMap<String, String>,
) -> VrcFxPoseGraph {
    let (_, _, fx_ctrl_guid, mut default_params) =
        find_vrc_descriptor_menu_and_params(prefab_docs_chain, guid_to_path, guid_to_text);
    if let Some(ma) = ma_plan {
        for (k, &v) in &ma.param_defaults {
            default_params.insert(k.clone(), v);
        }
    }

    let fx_replaced = ma_plan
        .map(|ma| {
            ma.merged_animators
                .iter()
                .any(|m| m.layer_type == 5 && m.merge_mode == 1)
        })
        .unwrap_or(false);

    let mut controllers: Vec<(String, Vec<super::modular_avatar::MaParamConfig>)> = Vec::new();
    if !fx_replaced {
        if let Some(g) = fx_ctrl_guid {
            controllers.push((g, Vec::new()));
        }
    }
    if let Some(ma) = ma_plan {
        for m in &ma.merged_animators {
            if m.layer_type == 5 {
                controllers.push((m.controller_guid.clone(), m.param_remaps.clone()));
            }
        }
    }

    let mut graph = VrcFxPoseGraph {
        roots: Vec::new(),
        clips: Vec::new(),
        default_params,
        referenced_params: HashSet::new(),
    };
    let mut clip_guid_to_idx: HashMap<String, Option<usize>> = HashMap::new();

    for (ctrl_guid, remaps) in controllers {
        let Some(txt) = guid_to_text.get(&ctrl_guid) else {
            continue;
        };
        let docs = parse_unity_documents(txt);
        let mut states: HashMap<i64, &UnityDocument> = HashMap::new();
        let mut state_machines: HashMap<i64, &UnityDocument> = HashMap::new();
        let mut blend_trees: HashMap<i64, &UnityDocument> = HashMap::new();
        let mut controller_doc: Option<&UnityDocument> = None;

        for doc in &docs {
            match doc.class_id {
                91 => controller_doc = Some(doc),
                1102 => {
                    states.insert(doc.file_id, doc);
                }
                1107 => {
                    state_machines.insert(doc.file_id, doc);
                }
                206 => {
                    blend_trees.insert(doc.file_id, doc);
                }
                _ => {}
            }
        }
        let Some(ctrl) = controller_doc else {
            continue;
        };

        if let Some(params) = ctrl
            .body
            .get("m_AnimatorParameters")
            .and_then(YamlValue::as_seq)
        {
            for p in params {
                let Some(raw_name) = p.get_str("m_Name").map(str::trim).filter(|s| !s.is_empty())
                else {
                    continue;
                };
                let mapped = if remaps.is_empty() {
                    raw_name.to_string()
                } else {
                    super::modular_avatar::apply_param_remaps(raw_name, &remaps, 0)
                };
                let ptype = p.get_i64("m_Type").unwrap_or(1);
                let val = match ptype {
                    1 => p.get_f32("m_DefaultFloat").unwrap_or(0.0),
                    3 => p.get_i64("m_DefaultInt").unwrap_or(0) as f32,
                    4 => {
                        if p.get_i64("m_DefaultBool").unwrap_or(0) != 0 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    _ => 0.0,
                };
                graph.default_params.entry(mapped).or_insert(val);
            }
        }

        let Some(layers) = ctrl.body.get("m_AnimatorLayers").and_then(YamlValue::as_seq) else {
            continue;
        };
        for (layer_idx, layer) in layers.iter().enumerate() {
            let weight = layer.get_f32("m_DefaultWeight").unwrap_or(0.0);
            if layer_idx > 0 && weight <= 0.01 {
                continue;
            }
            let Some(sm_fid) = layer
                .get("m_StateMachine")
                .and_then(YamlValue::as_unity_ref)
                .map(|r| r.file_id)
            else {
                continue;
            };
            let Some(sm) = state_machines.get(&sm_fid) else {
                continue;
            };
            let Some(def_state_fid) = sm
                .body
                .get("m_DefaultState")
                .and_then(YamlValue::as_unity_ref)
                .map(|r| r.file_id)
            else {
                continue;
            };
            let Some(state) = states.get(&def_state_fid) else {
                continue;
            };
            let Some(motion_ref) = state.body.get("m_Motion").and_then(YamlValue::as_unity_ref)
            else {
                continue;
            };
            let mut visited = HashSet::new();
            if let Some(node) = compile_fx_motion_ref(
                motion_ref.file_id,
                motion_ref.guid.as_deref(),
                &blend_trees,
                &remaps,
                guid_to_text,
                &mut visited,
                &mut clip_guid_to_idx,
                &mut graph.clips,
                &mut graph.referenced_params,
            ) {
                // Only parameter-driven BlendTrees belong in the continuous FX pose runtime.
                // A bare AnimationClip in m_DefaultState (e.g. FaceEmo / WD-Off "AllZero" reset
                // clip) has zero parameters and would otherwise permanently zero out facial
                // expression morphOps driven by state-machine transitions.
                if !matches!(node, FxMotionNode::Clip(_)) {
                    graph.roots.push(node);
                }
            }
        }
    }

    if let Some(ma) = ma_plan {
        for bt in &ma.merged_blend_trees {
            let mut visited = HashSet::new();
            let empty_bts = HashMap::new();
            if let Some(node) = compile_fx_motion_ref(
                bt.motion_file_id,
                Some(bt.motion_guid.as_str()),
                &empty_bts,
                &bt.param_remaps,
                guid_to_text,
                &mut visited,
                &mut clip_guid_to_idx,
                &mut graph.clips,
                &mut graph.referenced_params,
            ) {
                graph.roots.push(node);
            }
        }
    }

    graph
}

#[allow(clippy::too_many_arguments)]
fn compile_fx_motion_ref(
    file_id: i64,
    guid: Option<&str>,
    local_blend_trees: &HashMap<i64, &UnityDocument>,
    remaps: &[super::modular_avatar::MaParamConfig],
    guid_to_text: &HashMap<String, String>,
    visited: &mut HashSet<(String, i64)>,
    clip_guid_to_idx: &mut HashMap<String, Option<usize>>,
    clips: &mut Vec<FxUnboundBoneClip>,
    referenced_params: &mut HashSet<String>,
) -> Option<FxMotionNode> {
    if file_id == 0 && guid.is_none() {
        return None;
    }
    let key = (guid.unwrap_or("").to_string(), file_id);
    if !visited.insert(key.clone()) {
        return None;
    }

    let result = if let Some(g) = guid {
        if file_id == 7400000 {
            let idx_opt = *clip_guid_to_idx.entry(g.to_string()).or_insert_with(|| {
                let txt = guid_to_text.get(g)?;
                let mut raw_map = HashMap::new();
                parse_static_bone_curves_from_anim(txt, &mut raw_map);
                let morph_curves = parse_static_morph_curves_from_anim(txt);
                if raw_map.is_empty() && morph_curves.is_empty() {
                    return None;
                }
                let curves = raw_map
                    .into_iter()
                    .map(|(k, v)| {
                        (
                            k,
                            v.euler_deg.map(unity_euler_deg_to_rh_quat),
                            v.scale.map(Vec3::from_array),
                        )
                    })
                    .collect();
                let idx = clips.len();
                clips.push(FxUnboundBoneClip {
                    curves,
                    morph_curves,
                });
                Some(idx)
            });
            idx_opt.map(FxMotionNode::Clip)
        } else if let Some(txt) = guid_to_text.get(g) {
            let ext_docs = parse_unity_documents(txt);
            let mut ext_bts: HashMap<i64, &UnityDocument> = HashMap::new();
            for d in &ext_docs {
                if d.class_id == 206 {
                    ext_bts.insert(d.file_id, d);
                }
            }
            if let Some(bt_doc) = ext_bts.get(&file_id).or_else(|| ext_bts.get(&20600000)) {
                compile_fx_blend_tree(
                    bt_doc,
                    &ext_bts,
                    remaps,
                    guid_to_text,
                    visited,
                    clip_guid_to_idx,
                    clips,
                    referenced_params,
                )
            } else {
                None
            }
        } else {
            None
        }
    } else if let Some(bt_doc) = local_blend_trees.get(&file_id) {
        compile_fx_blend_tree(
            bt_doc,
            local_blend_trees,
            remaps,
            guid_to_text,
            visited,
            clip_guid_to_idx,
            clips,
            referenced_params,
        )
    } else {
        None
    };

    visited.remove(&key);
    result
}

#[allow(clippy::too_many_arguments)]
fn compile_fx_blend_tree(
    doc: &UnityDocument,
    local_blend_trees: &HashMap<i64, &UnityDocument>,
    remaps: &[super::modular_avatar::MaParamConfig],
    guid_to_text: &HashMap<String, String>,
    visited: &mut HashSet<(String, i64)>,
    clip_guid_to_idx: &mut HashMap<String, Option<usize>>,
    clips: &mut Vec<FxUnboundBoneClip>,
    referenced_params: &mut HashSet<String>,
) -> Option<FxMotionNode> {
    let blend_type = doc.body.get_i64("m_BlendType").unwrap_or(0);
    let childs = doc.body.get("m_Childs").and_then(YamlValue::as_seq)?;
    if childs.is_empty() {
        return None;
    }

    let map_param = |raw: &str| -> String {
        let trimmed = raw.trim();
        if trimmed.is_empty() || remaps.is_empty() {
            trimmed.to_string()
        } else {
            super::modular_avatar::apply_param_remaps(trimmed, remaps, 0)
        }
    };

    match blend_type {
        0 => {
            let first_t = childs[0].get_f32("m_Threshold").unwrap_or(0.0);
            let all_equal = childs.len() > 1
                && childs
                    .iter()
                    .all(|c| (c.get_f32("m_Threshold").unwrap_or(0.0) - first_t).abs() < 1e-4);
            if all_equal {
                let mut nodes = Vec::new();
                for ch in childs {
                    let Some(mref) = ch.get("m_Motion").and_then(YamlValue::as_unity_ref) else {
                        continue;
                    };
                    if let Some(n) = compile_fx_motion_ref(
                        mref.file_id,
                        mref.guid.as_deref(),
                        local_blend_trees,
                        remaps,
                        guid_to_text,
                        visited,
                        clip_guid_to_idx,
                        clips,
                        referenced_params,
                    ) {
                        nodes.push(n);
                    }
                }
                if nodes.is_empty() {
                    None
                } else {
                    Some(FxMotionNode::All(nodes))
                }
            } else {
                let param = map_param(doc.body.get_str("m_BlendParameter").unwrap_or(""));
                let mut entries: Vec<(f32, FxMotionNode)> = Vec::new();
                for ch in childs {
                    let Some(mref) = ch.get("m_Motion").and_then(YamlValue::as_unity_ref) else {
                        continue;
                    };
                    if let Some(n) = compile_fx_motion_ref(
                        mref.file_id,
                        mref.guid.as_deref(),
                        local_blend_trees,
                        remaps,
                        guid_to_text,
                        visited,
                        clip_guid_to_idx,
                        clips,
                        referenced_params,
                    ) {
                        let t = ch.get_f32("m_Threshold").unwrap_or(0.0);
                        entries.push((t, n));
                    }
                }
                if entries.is_empty() {
                    return None;
                }
                entries.sort_by(|a, b| a.0.total_cmp(&b.0));
                if !param.is_empty() {
                    referenced_params.insert(param.clone());
                }
                Some(FxMotionNode::Blend1D {
                    param,
                    children: entries,
                })
            }
        }
        1..=3 => {
            let param_x = map_param(doc.body.get_str("m_BlendParameter").unwrap_or(""));
            let param_y = map_param(doc.body.get_str("m_BlendParameterY").unwrap_or(""));
            let mut entries: Vec<([f32; 2], FxMotionNode)> = Vec::new();
            for ch in childs {
                let Some(mref) = ch.get("m_Motion").and_then(YamlValue::as_unity_ref) else {
                    continue;
                };
                if let Some(n) = compile_fx_motion_ref(
                    mref.file_id,
                    mref.guid.as_deref(),
                    local_blend_trees,
                    remaps,
                    guid_to_text,
                    visited,
                    clip_guid_to_idx,
                    clips,
                    referenced_params,
                ) {
                    let pos = ch.get("m_Position");
                    let px = pos.and_then(|v| v.get_f32("x")).unwrap_or(0.0);
                    let py = pos.and_then(|v| v.get_f32("y")).unwrap_or(0.0);
                    entries.push(([px, py], n));
                }
            }
            if entries.is_empty() {
                return None;
            }
            if !param_x.is_empty() {
                referenced_params.insert(param_x.clone());
            }
            if !param_y.is_empty() {
                referenced_params.insert(param_y.clone());
            }
            Some(FxMotionNode::Blend2D {
                param_x,
                param_y,
                blend_type: blend_type as u8,
                children: entries,
            })
        }
        4 => {
            let mut entries: Vec<(String, FxMotionNode)> = Vec::new();
            for ch in childs {
                let Some(mref) = ch.get("m_Motion").and_then(YamlValue::as_unity_ref) else {
                    continue;
                };
                let dp = map_param(ch.get_str("m_DirectBlendParameter").unwrap_or(""));
                if let Some(n) = compile_fx_motion_ref(
                    mref.file_id,
                    mref.guid.as_deref(),
                    local_blend_trees,
                    remaps,
                    guid_to_text,
                    visited,
                    clip_guid_to_idx,
                    clips,
                    referenced_params,
                ) {
                    if !dp.is_empty() {
                        referenced_params.insert(dp.clone());
                    }
                    entries.push((dp, n));
                }
            }
            if entries.is_empty() {
                None
            } else {
                Some(FxMotionNode::Direct { children: entries })
            }
        }
        _ => None,
    }
}

fn parse_static_morph_curves_from_anim(txt: &str) -> Vec<(String, String, f32)> {
    let mut out = Vec::new();
    let docs = parse_unity_documents(txt);
    for doc in &docs {
        if doc.class_id != 74 {
            continue;
        }
        let Some(float_curves) = doc.body.get("m_FloatCurves").and_then(YamlValue::as_seq) else {
            continue;
        };
        for entry in float_curves {
            let attr = entry.get_str("attribute").unwrap_or("");
            let Some(bs_name) = attr.strip_prefix("blendShape.") else {
                continue;
            };
            let path = entry.get_str("path").unwrap_or("");
            let node_name = path.rsplit('/').next().unwrap_or(path).trim();
            if node_name.is_empty() || bs_name.is_empty() {
                continue;
            }
            let keys = parse_anim_curve(entry.get("curve"));
            if keys.is_empty() {
                continue;
            }
            let first = keys[0].1;
            let last = keys[keys.len() - 1].1;
            if !first.is_finite() || !last.is_finite() || (first - last).abs() > 1.0 {
                continue;
            }
            out.push((
                node_name.to_string(),
                bs_name.to_string(),
                (first / 100.0).clamp(0.0, 1.0),
            ));
        }
    }
    out
}

fn parse_static_vec3_curve(curve_val: Option<&YamlValue>) -> Option<[f32; 3]> {
    let seq = curve_val?.get("m_Curve")?.as_seq()?;
    if seq.is_empty() {
        return None;
    }
    let first = seq.first()?.get("value")?.as_vec3()?;
    if !first.iter().all(|v| v.is_finite()) {
        return None;
    }
    if seq.len() > 1 {
        let last = seq.last()?.get("value")?.as_vec3()?;
        // Ignore dynamic looping animations where start and end values differ significantly.
        if (first[0] - last[0]).abs() > 0.5
            || (first[1] - last[1]).abs() > 0.5
            || (first[2] - last[2]).abs() > 0.5
        {
            return None;
        }
    }
    Some(first)
}

fn split_anim_parent_and_leaf(path: &str) -> Option<(Option<String>, String)> {
    let mut parts = path.rsplit('/');
    let leaf = parts.next()?.trim();
    if leaf.is_empty() {
        return None;
    }
    let parent = parts
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    Some((parent, leaf.to_string()))
}

fn parse_static_bone_curves_from_anim(
    txt: &str,
    out: &mut HashMap<(Option<String>, String), DefaultBonePoseOverride>,
) {
    let docs = parse_unity_documents(txt);
    for doc in docs {
        if doc.class_id != 74 {
            continue;
        }
        if let Some(curves) = doc.body.get("m_EulerCurves").and_then(YamlValue::as_seq) {
            for entry in curves {
                let path = entry.get_str("path").unwrap_or("");
                let Some(key) = split_anim_parent_and_leaf(path) else {
                    continue;
                };
                if let Some(euler) = parse_static_vec3_curve(entry.get("curve")) {
                    out.entry(key).or_default().euler_deg = Some(euler);
                }
            }
        }
        if let Some(curves) = doc.body.get("m_ScaleCurves").and_then(YamlValue::as_seq) {
            for entry in curves {
                let path = entry.get_str("path").unwrap_or("");
                let Some(key) = split_anim_parent_and_leaf(path) else {
                    continue;
                };
                if let Some(scale) = parse_static_vec3_curve(entry.get("curve")) {
                    out.entry(key).or_default().scale = Some(scale);
                }
            }
        }
    }
}

/// Downsample extracted icon PNGs to crisp `128x128` RGBA thumbnails in cache for low-VRAM UI rendering.
pub(crate) fn prepare_icon_thumbnail(
    src_path: &Path,
    icon_guid: &str,
    cache_dir: &Path,
) -> Option<String> {
    let out_path = cache_dir.join(format!("vrc_icon_{}_128.png", icon_guid));
    if out_path.is_file() {
        return Some(out_path.to_string_lossy().replace('\\', "/"));
    }
    let img = image::open(src_path).ok()?;
    let thumb = if img.width() > 128 || img.height() > 128 {
        img.resize_exact(128, 128, image::imageops::FilterType::Triangle)
    } else {
        img
    };
    thumb.save(&out_path).ok()?;
    Some(out_path.to_string_lossy().replace('\\', "/"))
}

/// Bind `ParsedVrcMenuPlan` to final `MmdModel` submesh, morph & material indices and serialize to `vrc_menu_json`.
pub(crate) fn serialize_vrc_menu_json(
    model: &MmdModel,
    plan: &ParsedVrcMenuPlan,
    mat_guid_to_runtime_idx: &HashMap<String, usize>,
    extracted_paths: &HashMap<String, PathBuf>,
    cache_dir: &Path,
) -> String {
    // Map node_name -> submesh indices, and (node_name, material_slot) -> submesh indices
    let mut node_to_submeshes: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut node_slot_to_submeshes: HashMap<(&str, usize), Vec<usize>> = HashMap::new();
    for (si, sm) in model.submeshes.iter().enumerate() {
        if !sm.node_name.is_empty() {
            node_to_submeshes
                .entry(sm.node_name.as_str())
                .or_default()
                .push(si);
            node_slot_to_submeshes
                .entry((sm.node_name.as_str(), sm.material_slot))
                .or_default()
                .push(si);
        }
    }

    // Map "bs_name [node_name]" -> (morph_idx, default_weight)
    let mut morph_lookup: HashMap<String, (usize, f32)> = HashMap::new();
    let morph_count = model.morph_manager.morph_count();
    for mi in 0..morph_count {
        if let Some(m) = model.morph_manager.get_morph(mi) {
            let def_w = model.morph_manager.get_morph_weight(mi);
            morph_lookup.insert(m.name.to_ascii_lowercase(), (mi, def_w));
        }
    }

    let active_fx_params: Option<HashSet<String>> =
        model.vrc_fx_pose.as_ref().map(|fx| fx.active_params());

    let mut icon_thumb_cache: HashMap<String, String> = HashMap::new();
    let mut serialized_controls = Vec::new();

    for ctrl in &plan.controls {
        let mut submesh_ops = Vec::new();
        for (node_name, on_vis, off_vis) in &ctrl.node_ops {
            if let Some(sms) = node_to_submeshes.get(node_name.as_str()) {
                for &si in sms {
                    submesh_ops.push(json!({
                        "submesh": si,
                        "on": *on_vis,
                        "off": *off_vis,
                    }));
                }
            }
        }

        let mut morph_ops = Vec::new();
        for (node_name, bs_name, on_w_raw, off_w_raw) in &ctrl.morph_ops {
            let full_key = format!("{} [{}]", bs_name, node_name).to_ascii_lowercase();
            let Some(&(mi, def_w)) = morph_lookup.get(&full_key) else {
                continue;
            };
            let on_w = if on_w_raw.is_nan() { def_w } else { *on_w_raw };
            let off_w = if off_w_raw.is_nan() { def_w } else { *off_w_raw };
            if (on_w - off_w).abs() > 1e-4 {
                morph_ops.push(json!({
                    "morph": mi,
                    "on": on_w,
                    "off": off_w,
                }));
            }
        }

        let mut material_ops = Vec::new();
        for (node_name, slot, on_guid_opt, off_guid_opt) in &ctrl.material_ops {
            let Some(sms) = node_slot_to_submeshes.get(&(node_name.as_str(), *slot)) else {
                continue;
            };
            for &si in sms {
                let def_mat = model.submeshes[si].material_id;
                let on_mat = match on_guid_opt {
                    Some(g) => mat_guid_to_runtime_idx
                        .get(g)
                        .map(|&idx| idx as i32)
                        .unwrap_or(def_mat),
                    None => def_mat,
                };
                let off_mat = match off_guid_opt {
                    Some(g) => mat_guid_to_runtime_idx
                        .get(g)
                        .map(|&idx| idx as i32)
                        .unwrap_or(def_mat),
                    None => def_mat,
                };
                if on_mat != off_mat && on_mat >= 0 && off_mat >= 0 {
                    material_ops.push(json!({
                        "submesh": si,
                        "on": on_mat,
                        "off": off_mat,
                    }));
                }
            }
        }

        let effective_drives_fx = ctrl.drives_fx
            && active_fx_params
                .as_ref()
                .is_some_and(|s| s.contains(&ctrl.param));
        if ctrl.kind != "action"
            && !effective_drives_fx
            && submesh_ops.is_empty()
            && morph_ops.is_empty()
            && material_ops.is_empty()
        {
            continue;
        }

        let icon_path = ctrl
            .icon_guid
            .as_ref()
            .and_then(|ig| {
                if let Some(cached) = icon_thumb_cache.get(ig) {
                    return Some(cached.clone());
                }
                let src = extracted_paths.get(ig)?;
                let thumb = prepare_icon_thumbnail(src, ig, cache_dir)?;
                icon_thumb_cache.insert(ig.clone(), thumb.clone());
                Some(thumb)
            })
            .unwrap_or_default();

        let mut action_stages = Vec::new();
        if ctrl.kind == "action" {
            if let Some(seq) = plan.action_sequences.iter().find(|s| s.id == ctrl.id) {
                if let Some(ref c) = seq.enter_clip {
                    action_stages.push(json!({
                        "stage": "enter",
                        "duration": c.stop_time.max(0.01),
                        "loop": c.loop_time,
                    }));
                }
                if let Some(ref c) = seq.loop_clip {
                    action_stages.push(json!({
                        "stage": "loop",
                        "duration": c.stop_time.max(0.01),
                        "loop": true,
                    }));
                }
                if let Some(ref c) = seq.exit_clip {
                    action_stages.push(json!({
                        "stage": "exit",
                        "duration": c.stop_time.max(0.01),
                        "loop": c.loop_time,
                    }));
                }
            }
        }

        serialized_controls.push(json!({
            "id": ctrl.id,
            "category": ctrl.category,
            "name": ctrl.name,
            "kind": ctrl.kind,
            "param": ctrl.param,
            "paramValue": ctrl.param_value,
            "defaultValue": ctrl.default_value,
            "minValue": ctrl.min_value,
            "maxValue": ctrl.max_value,
            "drivesFx": effective_drives_fx,
            "iconPath": icon_path,
            "submeshOps": submesh_ops,
            "morphOps": morph_ops,
            "materialOps": material_ops,
            "actionStages": action_stages,
        }));
    }

    let submesh_defaults: Vec<bool> = model.submeshes.iter().map(|s| s.default_visible).collect();
    let submesh_material_defaults: Vec<i32> = model.submeshes.iter().map(|s| s.material_id).collect();

    json!({
        "version": 1,
        "submeshDefaults": submesh_defaults,
        "submeshMaterialDefaults": submesh_material_defaults,
        "controls": serialized_controls,
    })
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::fbx_loader::FbxNodeSummary;

    fn make_node(index: usize, name: &str, parent: Option<usize>, is_root: bool, pos: Vec3) -> FbxNodeSummary {
        FbxNodeSummary {
            index,
            name: name.to_string(),
            parent,
            mesh_index: None,
            is_root,
            node_to_world: Mat4::from_translation(pos),
        }
    }

    #[test]
    fn unpacked_prefab_resolves_physbones_colliders_constraints_and_multi_child_ignore() {
        // FBX hierarchy:
        // 0: RootNode
        // 1: Armature -> 2: Head -> 3: Hair_root -> 4: Hair_A1 -> 5: Hair_A2
        //                                        -> 6: Hair_B1 -> 7: Hair_B2
        //                                        -> 8: Bang_1  -> 9: Bang_2 (ignored by Hair_root)
        //             -> 10: Forearm -> 11: Hand
        //             -> 12: ForearmTwist
        let summary = FbxSceneSummary {
            nodes: vec![
                make_node(0, "RootNode", None, true, Vec3::ZERO),
                make_node(1, "Armature", Some(0), false, Vec3::ZERO),
                make_node(2, "Head", Some(1), false, Vec3::new(0.0, 1.5, 0.0)),
                make_node(3, "Hair_root", Some(2), false, Vec3::new(0.0, 1.55, 0.0)),
                make_node(4, "Hair_A1", Some(3), false, Vec3::new(0.05, 1.5, -0.05)),
                make_node(5, "Hair_A2", Some(4), false, Vec3::new(0.05, 1.35, -0.06)),
                make_node(6, "Hair_B1", Some(3), false, Vec3::new(-0.05, 1.5, -0.05)),
                make_node(7, "Hair_B2", Some(6), false, Vec3::new(-0.05, 1.35, -0.06)),
                make_node(8, "Bang_1", Some(3), false, Vec3::new(0.0, 1.55, 0.08)),
                make_node(9, "Bang_2", Some(8), false, Vec3::new(0.0, 1.45, 0.09)),
                make_node(10, "Forearm", Some(1), false, Vec3::new(0.3, 1.2, 0.0)),
                make_node(11, "Hand", Some(10), false, Vec3::new(0.5, 1.2, 0.0)),
                make_node(12, "ForearmTwist", Some(10), false, Vec3::new(0.4, 1.2, 0.0)),
            ],
        };

        // Unpacked prefab (0 stripped docs, m_CorrespondingSourceObject: {fileID: 0})
        // Includes:
        // - Collider directly on Head (GO 102 / TR 202)
        // - Collider on an added helper child "Head" under Head (GO 199 / TR 299) with offset (0, 0.05, 0)
        // - PhysBone on Hair_root with multiChildType: 0 (Ignore), ignoring Bang_1 (TR 208), referencing both colliders
        // - PhysBone on Bang_1 (GO 108)
        // - RotationConstraint on ForearmTwist (GO 112) sourced from Hand (TR 211)
        let prefab_yaml = r#"%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!1 &100
GameObject:
  m_CorrespondingSourceObject: {fileID: 0}
  m_Name: MyUnpackedAvatar
--- !u!4 &200
Transform:
  m_GameObject: {fileID: 100}
  m_Father: {fileID: 0}
--- !u!1 &101
GameObject:
  m_CorrespondingSourceObject: {fileID: 0}
  m_Name: Armature
--- !u!4 &201
Transform:
  m_GameObject: {fileID: 101}
  m_Father: {fileID: 200}
--- !u!1 &102
GameObject:
  m_CorrespondingSourceObject: {fileID: 0}
  m_Name: Head
--- !u!4 &202
Transform:
  m_GameObject: {fileID: 102}
  m_Father: {fileID: 201}
--- !u!114 &301
MonoBehaviour:
  m_GameObject: {fileID: 102}
  m_Enabled: 1
  rootTransform: {fileID: 0}
  shapeType: 0
  insideBounds: 0
  radius: 0.08
  height: 0
  position: {x: 0, y: 0.02, z: 0}
  rotation: {x: 0, y: 0, z: 0, w: 1}
--- !u!1 &199
GameObject:
  m_CorrespondingSourceObject: {fileID: 0}
  m_Name: Head
--- !u!4 &299
Transform:
  m_GameObject: {fileID: 199}
  m_LocalPosition: {x: 0, y: 0.05, z: 0}
  m_LocalRotation: {x: 0, y: 0, z: 0, w: 1}
  m_LocalScale: {x: 1, y: 1, z: 1}
  m_Father: {fileID: 202}
--- !u!114 &302
MonoBehaviour:
  m_GameObject: {fileID: 199}
  m_Enabled: 1
  rootTransform: {fileID: 0}
  shapeType: 0
  insideBounds: 0
  radius: 0.06
  height: 0
  position: {x: 0, y: 0.01, z: 0}
  rotation: {x: 0, y: 0, z: 0, w: 1}
--- !u!1 &103
GameObject:
  m_CorrespondingSourceObject: {fileID: 0}
  m_Name: Hair_root
--- !u!4 &203
Transform:
  m_GameObject: {fileID: 103}
  m_Father: {fileID: 202}
--- !u!1 &108
GameObject:
  m_CorrespondingSourceObject: {fileID: 0}
  m_Name: Bang_1
--- !u!4 &208
Transform:
  m_GameObject: {fileID: 108}
  m_Father: {fileID: 203}
--- !u!114 &401
MonoBehaviour:
  m_GameObject: {fileID: 103}
  m_Enabled: 1
  rootTransform: {fileID: 0}
  ignoreTransforms:
  - {fileID: 208}
  endpointPosition: {x: 0, y: 0, z: 0}
  multiChildType: 0
  pull: 0.2
  spring: 0.3
  stiffness: 0.2
  gravity: 0.0
  gravityFalloff: 0.0
  immobile: 0.0
  radius: 0.02
  colliders:
  - {fileID: 301}
  - {fileID: 302}
--- !u!114 &402
MonoBehaviour:
  m_GameObject: {fileID: 108}
  m_Enabled: 1
  rootTransform: {fileID: 0}
  ignoreTransforms: []
  endpointPosition: {x: 0, y: 0, z: 0}
  multiChildType: 0
  pull: 0.2
  spring: 0.2
  stiffness: 0.0
  gravity: 0.0
  gravityFalloff: 0.0
  immobile: 0.5
  radius: 0.01
  colliders: []
--- !u!1 &110
GameObject:
  m_CorrespondingSourceObject: {fileID: 0}
  m_Name: Forearm
--- !u!4 &210
Transform:
  m_GameObject: {fileID: 110}
  m_Father: {fileID: 201}
--- !u!1 &111
GameObject:
  m_CorrespondingSourceObject: {fileID: 0}
  m_Name: Hand
--- !u!4 &211
Transform:
  m_GameObject: {fileID: 111}
  m_Father: {fileID: 210}
--- !u!1 &112
GameObject:
  m_CorrespondingSourceObject: {fileID: 0}
  m_Name: ForearmTwist
--- !u!4 &212
Transform:
  m_GameObject: {fileID: 112}
  m_Father: {fileID: 210}
--- !u!1818360609 &501
RotationConstraint:
  m_GameObject: {fileID: 112}
  m_Enabled: 1
  m_Weight: 0.5
  m_IsContraintActive: 1
  m_AffectRotationX: 0
  m_AffectRotationY: 1
  m_AffectRotationZ: 0
  m_Sources:
  - sourceTransform: {fileID: 211}
    weight: 1
"#;

        let docs = parse_unity_documents(prefab_yaml);
        let chain = vec![("prefab_guid".to_string(), docs)];
        let ext = build_vrc_physics_and_constraints(&summary, &chain, "fbx_guid", &HashMap::new())
            .expect("unpacked prefab should produce physics/constraints");

        // 2 colliders on Head (index 2): direct offset y=0.02, helper child offset y=0.05+0.01=0.06
        assert_eq!(ext.spring_bones.colliders.len(), 2);
        assert_eq!(ext.spring_bones.colliders[0].node, 2);
        assert_eq!(ext.spring_bones.colliders[1].node, 2);
        match &ext.spring_bones.colliders[1].shape {
            ColliderShape::Sphere { offset, radius } => {
                assert!((offset[1] - 0.06).abs() < 1e-5, "helper child transform must be preserved: {:?}", offset);
                assert!((radius - 0.06).abs() < 1e-5);
            }
            other => panic!("expected sphere collider, got {:?}", other),
        }

        // 3 chains total: [4, 5], [6, 7] from Hair_root (multiChildType=0 skips Hair_root=3, ignores Bang_1=8),
        // and [8, 9] from Bang_1's own PhysBone.
        assert_eq!(ext.spring_bones.springs.len(), 3);
        let chain_nodes: Vec<Vec<usize>> = ext
            .spring_bones
            .springs
            .iter()
            .map(|s| s.joints.iter().map(|j| j.node).collect())
            .collect();
        assert_eq!(chain_nodes, vec![vec![4, 5], vec![6, 7], vec![8, 9]]);
        // Hair_root chains share the 2-collider group
        assert_eq!(ext.spring_bones.collider_groups.len(), 1);
        assert_eq!(ext.spring_bones.collider_groups[0].colliders, vec![0, 1]);

        // RotationConstraint resolved on ForearmTwist(12) from Hand(11)
        assert_eq!(ext.node_constraints.len(), 1);
        assert_eq!(ext.node_constraints[0].target, 12);
        match ext.node_constraints[0].kind {
            NodeConstraintKind::RollAxis { source, axis, weight } => {
                assert_eq!(source, 11);
                assert_eq!(axis, [0.0, 1.0, 0.0]);
                assert!((weight - 0.5).abs() < 1e-5);
            }
            ref other => panic!("expected RollAxis constraint, got {:?}", other),
        }
    }

    #[test]
    fn collect_physbone_chains_honors_multi_child_ignore_and_first() {
        // Tree: 0 -> 1 -> {2 -> 3, 4 -> 5}
        let children_of = vec![
            vec![1],       // 0
            vec![2, 4],    // 1 (multi-child mid-chain)
            vec![3],       // 2
            vec![],        // 3
            vec![5],       // 4
            vec![],        // 5
        ];
        let ignore = HashSet::new();

        // multiChildType = 0 (Ignore): 0->1 terminates at 1 (1 is terminal tail), 2->3 and 4->5 are independent chains
        let mut chains_ignore = Vec::new();
        collect_physbone_chains(0, 0, &children_of, &ignore, &mut HashSet::new(), &mut Vec::new(), &mut chains_ignore);
        assert_eq!(chains_ignore, vec![vec![0, 1], vec![2, 3], vec![4, 5]]);

        // multiChildType = 1 (First): 0->1 continues into first child 2->3, second child 4->5 splits cleanly
        let mut chains_first = Vec::new();
        collect_physbone_chains(0, 1, &children_of, &ignore, &mut HashSet::new(), &mut Vec::new(), &mut chains_first);
        assert_eq!(chains_first, vec![vec![0, 1, 2, 3], vec![4, 5]]);
    }

    #[test]
    fn eval_blend_2d_weights_snaps_corners_and_interpolates_midpoints() {
        let pts = vec![
            [0.0, 0.0],
            [0.0, -1.0],
            [0.0, 1.0],
            [-1.0, 0.0],
            [1.0, 0.0],
        ];
        // Exact center snap
        let w_center = eval_blend_2d_weights([0.0, 0.0], &pts, 1);
        assert!((w_center[0] - 1.0).abs() < 1e-5);
        assert!(w_center[1..].iter().all(|&w| w.abs() < 1e-5));

        // Exact down corner snap
        let w_down = eval_blend_2d_weights([0.0, -1.0], &pts, 1);
        assert!((w_down[1] - 1.0).abs() < 1e-5);

        // Midpoint between (0,0) and (0,1)
        let w_mid = eval_blend_2d_weights([0.0, 0.5], &pts, 1);
        let sum: f32 = w_mid.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(w_mid[0] > 0.25 && w_mid[2] > 0.25, "expected positive weights at center and up: {:?}", w_mid);
    }

    #[test]
    fn vrc_fx_pose_runtime_blends_rotation_and_scale_dynamically() {
        use crate::model::fbx_loader::{FbxNodeSummary, FbxSceneSummary};

        let summary = FbxSceneSummary {
            nodes: vec![
                FbxNodeSummary {
                    index: 0,
                    parent: None,
                    name: "Hips".into(),
                    mesh_index: None,
                    is_root: true,
                    node_to_world: Mat4::IDENTITY,
                },
                FbxNodeSummary {
                    index: 1,
                    parent: Some(0),
                    name: "tail_rotate".into(),
                    mesh_index: None,
                    is_root: false,
                    node_to_world: Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0)),
                },
            ],
        };

        let clip_low = FxUnboundBoneClip {
            curves: vec![(
                (Some("Hips".to_string()), "tail_rotate".to_string()),
                Some(Quat::IDENTITY),
                Some(Vec3::splat(0.8)),
            )],
            morph_curves: vec![("Body_b".to_string(), "Breast_small".to_string(), 1.0)],
        };
        let clip_high = FxUnboundBoneClip {
            curves: vec![(
                (Some("Hips".to_string()), "tail_rotate".to_string()),
                Some(Quat::from_rotation_x(90.0_f32.to_radians())),
                Some(Vec3::splat(1.4)),
            )],
            morph_curves: vec![("Body_b".to_string(), "Breast_small".to_string(), 0.0)],
        };

        let graph = VrcFxPoseGraph {
            default_params: HashMap::from([("TailScale".to_string(), 0.0)]),
            referenced_params: HashSet::from(["TailScale".to_string()]),
            roots: vec![FxMotionNode::Blend1D {
                param: "TailScale".to_string(),
                children: vec![
                    (0.0, FxMotionNode::Clip(0)),
                    (1.0, FxMotionNode::Clip(1)),
                ],
            }],
            clips: vec![clip_low, clip_high],
        };

        let morph_lookup = HashMap::from([("breast_small [body_b]".to_string(), 42usize)]);
        let mut rt = VrcFxPoseRuntime::compile(&graph, &summary, &morph_lookup, 0, Quat::IDENTITY)
            .expect("runtime should compile");
        assert!(rt.active_params().contains("TailScale"));

        // Default param = 0.0 -> scale 0.8, angle ~0 deg, morph 1.0
        let ov0 = rt.overrides();
        assert_eq!(ov0.len(), 1);
        assert_eq!(ov0[0].0, 1);
        assert!((ov0[0].2.unwrap().x - 0.8).abs() < 1e-4);
        assert!(ov0[0].1.unwrap().angle_between(Quat::IDENTITY) < 1e-3);
        assert_eq!(rt.morph_overrides(), &[(42usize, 1.0)]);

        // Update param = 0.5 -> scale 1.1, angle ~45 deg, morph 0.5
        rt.set_parameters(&[("TailScale".to_string(), 0.5)]);
        let ov1 = rt.overrides();
        assert_eq!(ov1.len(), 1);
        assert!((ov1[0].2.unwrap().x - 1.1).abs() < 1e-4);
        let half_deg = ov1[0].1.unwrap().angle_between(Quat::IDENTITY).to_degrees();
        assert!((half_deg - 45.0).abs() < 1.0, "expected ~45 deg, got {}", half_deg);
        let mv1 = rt.morph_overrides();
        assert_eq!(mv1.len(), 1);
        assert!((mv1[0].1 - 0.5).abs() < 1e-4);
    }
}
