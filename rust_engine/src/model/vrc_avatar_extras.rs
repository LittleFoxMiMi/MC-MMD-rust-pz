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

/// Intermediate parsed VRChat menu item before final submesh/morph index binding.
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
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ParsedVrcMenuPlan {
    pub controls: Vec<RawVrcControl>,
    pub icon_guids: HashSet<String>,
    /// Nodes referenced with `m_IsActive == 1` in toggle anims that must stay in the mesh even if initially hidden.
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

    // Collect stripped mappings, added Transforms, PhysBones, Colliders, RotationConstraints across prefab chain
    let mut local_fid_to_fbx_idx: HashMap<i64, usize> = HashMap::new();
    let mut go_to_tr: HashMap<i64, i64> = HashMap::new();
    let mut tr_father: HashMap<i64, i64> = HashMap::new();
    let mut tr_local: HashMap<i64, LocalTr> = HashMap::new();
    let mut tr_to_go: HashMap<i64, i64> = HashMap::new();

    let mut collider_docs: Vec<&UnityDocument> = Vec::new();
    let mut physbone_docs: Vec<&UnityDocument> = Vec::new();
    let mut rot_constraint_docs: Vec<&UnityDocument> = Vec::new();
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
                            }
                        }
                    } else if let Some(&prev_idx) = local_fid_to_fbx_idx.get(&cso.file_id) {
                        local_fid_to_fbx_idx.insert(doc.file_id, prev_idx);
                    }
                }
                continue;
            }
            match doc.class_id {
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
                    if doc.body.get("pull").is_some()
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
        let immobile = doc.body.get_f32("immobile").unwrap_or(0.0);
        if immobile >= 0.999 {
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

        // Collect linear bone chains under root_node (splitting branches cleanly)
        let mut chains: Vec<Vec<usize>> = Vec::new();
        let mut cur_path = Vec::new();
        let mut visited = HashSet::new();
        collect_physbone_chains(
            root_node,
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
                // Blend drag gently with immobile so high-immobile PhysBones stay calmer
                let drag_force = ((1.0 - momentum) * (1.0 + immobile * 0.5)).clamp(0.08, 0.98);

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
    children_of: &[Vec<usize>],
    ignore: &HashSet<usize>,
    visited: &mut HashSet<usize>,
    cur_path: &mut Vec<usize>,
    out: &mut Vec<Vec<usize>>,
) {
    if ignore.contains(&node) || !visited.insert(node) {
        return;
    }
    cur_path.push(node);
    let valid_children: Vec<usize> = children_of[node]
        .iter()
        .copied()
        .filter(|c| !ignore.contains(c) && !visited.contains(c))
        .collect();

    if valid_children.is_empty() {
        out.push(cur_path.clone());
    } else if valid_children.len() == 1 {
        collect_physbone_chains(valid_children[0], children_of, ignore, visited, cur_path, out);
    } else {
        // Multi-child branch: emit prefix + each child branch independently
        for child in valid_children {
            let mut branch_path = cur_path.clone();
            collect_physbone_chains(child, children_of, ignore, visited, &mut branch_path, out);
        }
    }
    cur_path.pop();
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
}

pub(crate) fn parse_vrc_menu_plan(
    prefab_docs_chain: &[(String, Vec<UnityDocument>)],
    guid_to_path: &HashMap<String, String>,
    guid_to_text: &HashMap<String, String>,
    inactive_nodes: &HashSet<String>,
    blendshape_defaults: &HashMap<String, HashMap<usize, f32>>,
) -> ParsedVrcMenuPlan {
    let mut plan = ParsedVrcMenuPlan::default();

    // 1. Locate VRCAvatarDescriptor references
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

    // Fallback: locate ExpressionsMenu / FX controller by path if descriptor omitted them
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

    // 2. Parse ExpressionParameters default values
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

    // 3. Parse FX AnimatorController -> (param, val_int_100) -> anim_guid, and radial_param -> anim_guid
    let mut fx_state_anims: HashMap<(String, i32), Option<String>> = HashMap::new();
    let mut fx_radial_anims: HashMap<String, String> = HashMap::new();
    let mut used_anim_guids: HashSet<String> = HashSet::new();

    if let Some(ref cg) = fx_ctrl_guid {
        if let Some(txt) = guid_to_text.get(cg) {
            parse_fx_controller(txt, &mut fx_state_anims, &mut fx_radial_anims);
        }
    }

    // Cache parsed `.anim` clips on demand
    let mut anim_cache: HashMap<String, ParsedAnimClip> = HashMap::new();
    let mut get_anim = |guid: &str| -> ParsedAnimClip {
        if let Some(c) = anim_cache.get(guid) {
            return c.clone();
        }
        let parsed = guid_to_text
            .get(guid)
            .map(|t| parse_unity_anim(t))
            .unwrap_or_default();
        anim_cache.insert(guid.to_string(), parsed.clone());
        parsed
    };

    // 4. Walk VRCExpressionsMenu recursively
    let mut raw_menu_items: Vec<(String, String, i64, String, f32, Option<String>)> = Vec::new();
    if let Some(ref mg) = root_menu_guid {
        let mut visited_menus = HashSet::new();
        collect_menu_controls(
            mg,
            "Menu",
            guid_to_text,
            &mut visited_menus,
            &mut raw_menu_items,
        );
    }

    // Count how many distinct non-zero values share each parameter (to detect exclusive "radio" groups)
    let mut param_distinct_values: HashMap<String, HashSet<i32>> = HashMap::new();
    for (_, _, ctype, param, val, _) in &raw_menu_items {
        if (*ctype == 101 || *ctype == 102) && !param.is_empty() {
            param_distinct_values
                .entry(param.clone())
                .or_default()
                .insert((val * 100.0).round() as i32);
        }
    }

    let _ = blendshape_defaults; // default weights are resolved on final MmdModel

    for (category, name, ctype, param, val, icon_guid) in raw_menu_items {
        if ctype == 203 {
            // RadialPuppet slider (0..1)
            let anim_guid = fx_radial_anims.get(&param).cloned().or_else(|| {
                find_anim_guid_by_name(guid_to_path, &param)
                    .or_else(|| find_anim_guid_by_name(guid_to_path, &name))
            });
            let Some(ag) = anim_guid else {
                continue;
            };
            used_anim_guids.insert(ag.clone());
            let clip = get_anim(&ag);
            if clip.bs_ops.is_empty() {
                continue;
            }
            let morph_ops: Vec<(String, String, f32, f32)> = clip
                .bs_ops
                .into_iter()
                .map(|(n, bs, v0, v1)| (n, bs, v1, v0))
                .collect();
            if let Some(ref ig) = icon_guid {
                plan.icon_guids.insert(ig.clone());
            }
            let def_v = param_defaults.get(&param).copied().unwrap_or(0.0).clamp(0.0, 1.0);
            plan.controls.push(RawVrcControl {
                id: format!("slider:{}/{}", category, name),
                category,
                name,
                kind: "slider".to_string(),
                param,
                param_value: 1.0,
                default_value: def_v,
                icon_guid,
                node_ops: Vec::new(),
                morph_ops,
            });
            continue;
        }

        if ctype != 101 && ctype != 102 {
            continue;
        }

        let val_key = (val * 100.0).round() as i32;
        let on_anim_guid = fx_state_anims
            .get(&(param.clone(), val_key))
            .cloned()
            .flatten();
        let off_anim_guid = fx_state_anims
            .get(&(param.clone(), 0))
            .cloned()
            .flatten();

        let on_clip = on_anim_guid.as_deref().map(|g| {
            used_anim_guids.insert(g.to_string());
            get_anim(g)
        });
        let off_clip = off_anim_guid.as_deref().map(|g| {
            used_anim_guids.insert(g.to_string());
            get_anim(g)
        });

        let mut node_ops: Vec<(String, bool, bool)> = Vec::new();
        let mut morph_ops: Vec<(String, String, f32, f32)> = Vec::new();

        // Collect all nodes & blendshapes touched by either ON or OFF clip
        let mut touched_nodes: Vec<String> = Vec::new();
        let mut touched_bs: Vec<(String, String)> = Vec::new();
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
            // NaN sentinel means "use model's prefab default weight" — resolved after model build!
            morph_ops.push((n, bs, on_w, off_w));
        }

        if node_ops.is_empty() && morph_ops.is_empty() {
            // Skip non-visual gimmicks (e.g. contact receivers)
            continue;
        }

        let is_radio = param_distinct_values
            .get(&param)
            .map(|s| s.len() > 1)
            .unwrap_or(false);
        let def_param = param_defaults.get(&param).copied().unwrap_or(0.0);
        let default_on = (def_param - val).abs() < 0.01;

        if let Some(ref ig) = icon_guid {
            plan.icon_guids.insert(ig.clone());
        }

        plan.controls.push(RawVrcControl {
            id: format!("menu:{}/{}", category, name),
            category,
            name,
            kind: if is_radio { "radio" } else { "toggle" }.to_string(),
            param,
            param_value: val,
            default_value: if default_on { 1.0 } else { 0.0 },
            icon_guid,
            node_ops,
            morph_ops,
        });
    }

    // 5. Discover standalone Facial expression `.anim` clips (e.g. `/Facial/Main facial/*.anim`, `/Facial/Sub facial/*.anim`)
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
            let is_facial = l.contains("/facial/") || l.contains("/expression/") || l.contains("/face/");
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
        let clip = get_anim(&ag);
        let non_zero_bs: Vec<(String, String, f32, f32)> = clip
            .bs_ops
            .into_iter()
            .filter(|(_, _, _, v1)| *v1 > 0.01)
            .map(|(n, bs, _, v1)| (n, bs, v1, f32::NAN))
            .collect();
        if non_zero_bs.is_empty() {
            continue;
        }
        let stem = Path::new(&apath)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Expression")
            .to_string();
        plan.controls.push(RawVrcControl {
            id: format!("expr:{}", stem),
            category: "Expressions".to_string(),
            name: stem,
            kind: "expression".to_string(),
            param: "__vrc_expression__".to_string(),
            param_value: 1.0,
            default_value: 0.0,
            icon_guid: None,
            node_ops: Vec::new(),
            morph_ops: non_zero_bs,
        });
    }

    plan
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
    state_anims: &mut HashMap<(String, i32), Option<String>>,
    radial_anims: &mut HashMap<String, String>,
) {
    let docs = parse_unity_documents(txt);
    struct StateInfo {
        motion_guid: Option<String>,
    }
    let mut states: HashMap<i64, StateInfo> = HashMap::new();

    for doc in &docs {
        if doc.class_id == 1102 {
            let motion_guid = doc
                .body
                .get("m_Motion")
                .and_then(YamlValue::as_unity_ref)
                .filter(|r| !r.is_null())
                .and_then(|r| r.guid);
            if doc.body.get_bool("m_TimeParameterActive") == Some(true) {
                if let (Some(tp), Some(ref mg)) = (
                    doc.body
                        .get_str("m_TimeParameter")
                        .map(str::trim)
                        .filter(|s| !s.is_empty()),
                    &motion_guid,
                ) {
                    radial_anims.entry(tp.to_string()).or_insert_with(|| mg.clone());
                }
            }
            states.insert(doc.file_id, StateInfo { motion_guid });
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
        let Some(conds) = doc.body.get("m_Conditions").and_then(YamlValue::as_seq) else {
            continue;
        };
        if conds.len() != 1 {
            continue;
        }
        let c = &conds[0];
        let mode = c.get_i64("m_ConditionMode").unwrap_or(0);
        let Some(event) = c.get_str("m_ConditionEvent").map(str::trim).filter(|s| !s.is_empty()) else {
            continue;
        };
        let thresh = c.get_f32("m_EventTreshold").unwrap_or(0.0);
        let target_val_key = match mode {
            1 => Some(100), // Bool true
            2 => Some(0),   // Bool false
            6 => Some((thresh * 100.0).round() as i32), // Equals
            _ => None,
        };
        if let Some(vk) = target_val_key {
            let key = (event.to_string(), vk);
            // Prefer non-empty motion if multiple transitions exist for the same (param, val)
            match state_anims.get(&key) {
                Some(Some(_)) => {}
                _ => {
                    state_anims.insert(key, state.motion_guid.clone());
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

fn parse_unity_anim(txt: &str) -> ParsedAnimClip {
    let mut out = ParsedAnimClip::default();
    let docs = parse_unity_documents(txt);
    for doc in docs {
        if doc.class_id != 74 {
            continue;
        }
        let Some(curves) = doc.body.get("m_FloatCurves").and_then(YamlValue::as_seq) else {
            continue;
        };
        for entry in curves {
            let attr = entry.get_str("attribute").unwrap_or("");
            let path = entry.get_str("path").unwrap_or("");
            if path.is_empty() || attr.is_empty() {
                continue;
            }
            let node_name = path.rsplit('/').next().unwrap_or(path).to_string();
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

/// Bind `ParsedVrcMenuPlan` to final `MmdModel` submesh & morph indices and serialize to `vrc_menu_json`.
pub(crate) fn serialize_vrc_menu_json(
    model: &MmdModel,
    plan: &ParsedVrcMenuPlan,
    extracted_paths: &HashMap<String, PathBuf>,
    cache_dir: &Path,
) -> String {
    // Map node_name -> submesh indices
    let mut node_to_submeshes: HashMap<&str, Vec<usize>> = HashMap::new();
    for (si, sm) in model.submeshes.iter().enumerate() {
        if !sm.node_name.is_empty() {
            node_to_submeshes
                .entry(sm.node_name.as_str())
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

        if submesh_ops.is_empty() && morph_ops.is_empty() {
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
        }));
    }

    let submesh_defaults: Vec<bool> = model.submeshes.iter().map(|s| s.default_visible).collect();

    json!({
        "version": 1,
        "submeshDefaults": submesh_defaults,
        "controls": serialized_controls,
    })
    .to_string()
}
