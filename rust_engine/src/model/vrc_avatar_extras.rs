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

    // 1. Convert VRCPhysBoneColliders
    let mut colliders: Vec<SpringBoneCollider> = Vec::new();
    let mut collider_fid_to_idx: HashMap<i64, usize> = HashMap::new();

    for doc in collider_docs {
        if doc.body.get_bool("m_Enabled") == Some(false) {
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
        if doc.body.get_bool("m_Enabled") == Some(false) {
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
                // Blend drag gently with `immobile` only for AllMotion (immobileType == 0)
                let immobile_drag_boost = if immobile_type == 0 {
                    1.0 + immobile * 0.5
                } else {
                    1.0
                };
                let drag_force = ((1.0 - momentum) * immobile_drag_boost).clamp(0.08, 0.98);

                joints.push(SpringBoneJoint {
                    node: node_idx,
                    hit_radius: radius,
                    stiffness: stiffness_vrm,
                    gravity_power,
                    gravity_dir,
                    drag_force,
                });
            }

            springs.push(SpringBoneSpring {
                joints,
                collider_groups: collider_group_indices.clone(),
                center: None,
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
        val: f32,
        icon_guid: Option<String>,
        ma_comp_fid: Option<i64>,
        ma_is_default: Option<bool>,
    }

    let mut unified_items: Vec<UnifiedMenuEntry> = Vec::new();
    if let Some(ref mg) = root_menu_guid {
        let mut raw_base: Vec<(String, String, i64, String, f32, Option<String>)> = Vec::new();
        let mut visited_menus = HashSet::new();
        collect_menu_controls(mg, "Menu", guid_to_text, &mut visited_menus, &mut raw_base);
        for (category, name, ctype, param, val, icon_guid) in raw_base {
            unified_items.push(UnifiedMenuEntry {
                category,
                name,
                ctype,
                param,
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
                val: item.value,
                icon_guid: item.icon_guid.clone(),
                ma_comp_fid: (item.comp_fid != 0).then_some(item.comp_fid),
                ma_is_default: (item.comp_fid != 0).then_some(item.is_default),
            });
        }
    }

    // Count how many distinct values share each parameter (to detect exclusive "radio" groups)
    let mut param_distinct_values: HashMap<String, HashSet<i32>> = HashMap::new();
    for entry in &unified_items {
        if (entry.ctype == 101 || entry.ctype == 102) && !entry.param.is_empty() {
            param_distinct_values
                .entry(entry.param.clone())
                .or_default()
                .insert((entry.val * 100.0).round() as i32);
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
            val,
            icon_guid,
            ma_comp_fid,
            ma_is_default,
        } = entry;

        if ctype == 203 {
            // RadialPuppet slider (0..1)
            let anim_pair = fx_radial_anims.get(&param).cloned().or_else(|| {
                find_anim_guid_by_name(guid_to_path, &param)
                    .or_else(|| find_anim_guid_by_name(guid_to_path, &name))
                    .map(|g| (g, String::new()))
            });
            let Some((ag, prefix)) = anim_pair else {
                continue;
            };
            used_anim_guids.insert(ag.clone());
            let clip = get_anim(&ag, &prefix);
            if clip.bs_ops.is_empty() {
                continue;
            }
            let mut morph_ops: Vec<(String, String, f32, f32)> = clip
                .bs_ops
                .into_iter()
                .map(|(n, bs, v0, v1)| (n, bs, v1, v0))
                .collect();
            if let Some(ma) = ma_plan {
                propagate_blendshape_sync_ops(&ma.blendshape_syncs, &mut morph_ops);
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

        if node_ops.is_empty() && morph_ops.is_empty() && material_ops.is_empty() {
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
            let is_facial =
                l.contains("/facial/") || l.contains("/expression/") || l.contains("/face/");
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
            icon_guid: None,
            node_ops: Vec::new(),
            morph_ops: non_zero_bs,
            material_ops: Vec::new(),
        });
    }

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
    out: &mut Vec<(String, String, i64, String, f32, Option<String>)>,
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

            let param = if ctype == 203 {
                ctrl.get("subParameters")
                    .and_then(YamlValue::as_seq)
                    .and_then(|s| s.first())
                    .and_then(|p| p.get_str("name"))
                    .or_else(|| ctrl.get("parameter").and_then(|p| p.get_str("name")))
                    .unwrap_or("")
                    .trim()
                    .to_string()
            } else {
                ctrl.get("parameter")
                    .and_then(|p| p.get_str("name"))
                    .unwrap_or("")
                    .trim()
                    .to_string()
            };
            let val = ctrl.get_f32("value").unwrap_or(1.0);
            if !name.is_empty() {
                out.push((category.to_string(), name, ctype, param, val, icon_guid));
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
        if doc.class_id != 1101 {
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
            1 => Some(100),                            // Bool true
            2 => Some(0),                              // Bool false
            6 => Some((thresh * 100.0).round() as i32), // Equals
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
                if attr == "m_IsActive" {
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

        if submesh_ops.is_empty() && morph_ops.is_empty() && material_ops.is_empty() {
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

        serialized_controls.push(json!({
            "id": ctrl.id,
            "category": ctrl.category,
            "name": ctrl.name,
            "kind": ctrl.kind,
            "param": ctrl.param,
            "paramValue": ctrl.param_value,
            "defaultValue": ctrl.default_value,
            "iconPath": icon_path,
            "submeshOps": submesh_ops,
            "morphOps": morph_ops,
            "materialOps": material_ops,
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
}
