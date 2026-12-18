//! Spring-bone runtime adapted from UniVRM's spring-bone logic (MIT).

use std::collections::HashMap;

use glam::{Mat4, Quat, Vec3};

use crate::model::{
    ColliderShape, SpringBoneCollider, SpringBoneData, SpringBoneJoint, SpringBoneSpring,
};
use crate::skeleton::BoneManager;

#[derive(Clone, Copy, Debug)]
enum TailSpace {
    World,
    Center(usize),
}

#[derive(Clone, Copy, Debug)]
struct TailState {
    current_tail: Vec3,
    prev_tail: Vec3,
    space: TailSpace,
}

impl TailState {
    fn new(
        space: TailSpace,
        current_tail_world: Vec3,
        prev_tail_world: Vec3,
        bones: &BoneManager,
    ) -> Self {
        let current_tail = to_tail_space(space, current_tail_world, bones);
        let prev_tail = to_tail_space(space, prev_tail_world, bones);
        Self {
            current_tail,
            prev_tail,
            space,
        }
    }

    fn current_world(self, bones: &BoneManager) -> Vec3 {
        from_tail_space(self.space, self.current_tail, bones)
    }

    fn prev_world(self, bones: &BoneManager) -> Vec3 {
        from_tail_space(self.space, self.prev_tail, bones)
    }

    fn advance(&mut self, current_tail_world: Vec3, next_tail_world: Vec3, bones: &BoneManager) {
        self.prev_tail = to_tail_space(self.space, current_tail_world, bones);
        self.current_tail = to_tail_space(self.space, next_tail_world, bones);
    }
}

#[derive(Clone, Copy, Debug)]
struct SpringJointRuntime {
    bone_index: usize,
    bone_axis: Vec3,
    rest_length: f32,
    init_local_rotation: Quat,
    target_local_rotation: Quat,
    hit_radius: f32,
    stiffness: f32,
    gravity_power: f32,
    gravity_dir: Vec3,
    drag_force: f32,
    max_angle_rad: Option<f32>,
    immobile: f32,
    prev_bone_pos: Vec3,
    state: TailState,
}

#[derive(Clone, Debug)]
struct SpringChainRuntime {
    joints: Vec<SpringJointRuntime>,
    collider_indices: Vec<usize>,
    owner_path: Option<String>,
    default_go_active: bool,
    default_component_enabled: bool,
    was_enabled: bool,
}

#[derive(Clone, Debug)]
struct ResolvedCollider {
    node: usize,
    shape: ColliderShape,
}

pub struct SpringBoneRuntime {
    chains: Vec<SpringChainRuntime>,
    colliders: Vec<ResolvedCollider>,
    source: SpringBoneData,
    pending_reset: bool,
    placement: Option<Mat4>,
    terminal_tail: bool,
    /// Last local rotation written by ANY spring chain per bone index, so when
    /// one PhysBone chain is disabled and another driving the same bone is
    /// enabled (e.g. AFK zero-gravity swap), the incoming chain does not mistake
    /// the previous chain's physics output for an animated target pose.
    last_written_local_rotations: HashMap<usize, Quat>,
}

impl SpringBoneRuntime {
    pub fn new(spring_bones: SpringBoneData, bones: &BoneManager) -> Self {
        let source=spring_bones.clone();
        let SpringBoneData {
            springs,
            colliders,
            collider_groups,
        } = spring_bones;

        let colliders = colliders
            .into_iter()
            .filter_map(|collider| resolve_collider(collider, bones))
            .collect::<Vec<_>>();

        let spring_meta = SpringBoneData {
            springs: Vec::new(),
            colliders: Vec::new(),
            collider_groups,
        };

        let chains = springs
            .into_iter()
            .filter_map(|spring| resolve_chain(spring, &spring_meta, &colliders, bones))
            .collect();

        Self {
            chains,
            colliders,
            source,
            pending_reset: true,
            placement: None,
            terminal_tail: false,
            last_written_local_rotations: HashMap::new(),
        }
    }

    pub fn reset(&mut self) { self.pending_reset=true; self.placement=None; }
    pub fn set_terminal_tail(&mut self, terminal_tail:bool) { self.terminal_tail=terminal_tail; }
    pub fn place(&mut self, placement: Mat4) {
        if let Some(previous) = self.placement {
            let delta = placement.inverse() * previous;
            if delta.is_finite() {
                let jump_sq = delta.w_axis.truncate().length_squared();
                if jump_sq > 100.0 {
                    // Large teleport (>0.8m in one frame): reset spring tails instead of exploding
                    self.pending_reset = true;
                } else {
                    for chain in &mut self.chains {
                        for joint in &mut chain.joints {
                            if matches!(joint.state.space, TailSpace::World) {
                                joint.state.current_tail =
                                    delta.transform_point3(joint.state.current_tail);
                                joint.state.prev_tail =
                                    delta.transform_point3(joint.state.prev_tail);
                                joint.prev_bone_pos = delta.transform_point3(joint.prev_bone_pos);
                            }
                        }
                    }
                }
            }
        }
        self.placement = Some(placement);
    }
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn process(&mut self, bones: &mut BoneManager, delta_time: f32) {
        self.process_with_action_state(bones, delta_time, &[], &[]);
    }
    #[allow(dead_code)]
    pub fn process_with_suppressed(
        &mut self,
        bones: &mut BoneManager,
        delta_time: f32,
        suppressed_bones: &[usize],
    ) {
        self.process_with_action_state(bones, delta_time, suppressed_bones, &[]);
    }
    pub fn process_with_action_state(
        &mut self,
        bones: &mut BoneManager,
        delta_time: f32,
        suppressed_bones: &[usize],
        toggles: &[(&str, bool, bool)],
    ) {
        if self.pending_reset {
            let placement=self.placement; let terminal_tail=self.terminal_tail;
            let mut rebuilt=Self::new(self.source.clone(),bones);
            if terminal_tail {
                let tails:std::collections::HashSet<_>=rebuilt.source.springs.iter().filter_map(|s| if s.joints.len()>=2 { s.joints.last().map(|j|j.node) } else { None }).collect();
                for chain in &mut rebuilt.chains {chain.joints.retain(|j|!tails.contains(&j.bone_index));}
            }
            rebuilt.pending_reset=false; rebuilt.placement=placement; rebuilt.terminal_tail=terminal_tail;
            *self=rebuilt;
        }
        if !delta_time.is_finite() || delta_time<=0. { return; }
        let total=delta_time.min(0.1);
        let steps=(total*60.).ceil().max(1.) as usize;
        for _ in 0..steps { self.step(bones,total/steps as f32, suppressed_bones, toggles); }
    }
    fn step(
        &mut self,
        bones: &mut BoneManager,
        delta_time: f32,
        suppressed_bones: &[usize],
        toggles: &[(&str, bool, bool)],
    ) {
        if self.chains.is_empty() || delta_time <= 0.0 {
            return;
        }

        for chain in &mut self.chains {
            let enabled = is_chain_enabled(chain, toggles);
            if !enabled {
                chain.was_enabled = false;
                continue;
            }
            if !chain.was_enabled {
                resync_chain_to_live_bones(chain, bones);
                chain.was_enabled = true;
            }
            for joint in &mut chain.joints {
                let Some(transform) = bones.get_bone(joint.bone_index) else {
                    continue;
                };
                let mut current_tail = joint.state.current_world(bones);
                let mut prev_tail = joint.state.prev_world(bones);
                let bone_position = transform.position();
                let (parent_scale, parent_rotation) = transform
                    .parent_id()
                    .and_then(|index| bones.get_bone(index))
                    .map(|parent| {
                        let (ps, pr, _) = parent.global_transform().to_scale_rotation_translation();
                        (
                            if ps.is_finite() { ps } else { Vec3::ONE },
                            if pr.is_finite() { pr.normalize() } else { Quat::IDENTITY },
                        )
                    })
                    .unwrap_or((Vec3::ONE, Quat::IDENTITY));

                // Read live animated local rotation & scale from `local_transform()` (never overwritten
                // by `set_global_transform`), so runtime FX sliders/BlendTrees smoothly steer SpringBone!
                let (local_scale_raw, local_rot_raw, _) =
                    transform.local_transform().to_scale_rotation_translation();
                let local_scale = if local_scale_raw.is_finite() {
                    local_scale_raw
                } else {
                    Vec3::ONE
                };
                let world_scale = parent_scale * local_scale;
                let scale_factor =
                    (world_scale.x.abs() + world_scale.y.abs() + world_scale.z.abs()) / 3.0;
                if scale_factor <= 1e-4 {
                    // Hidden via scale=0 (e.g. VRChat tail-count BlendTree): collapse cleanly without physics
                    bones.set_global_transform(
                        joint.bone_index,
                        Mat4::from_scale_rotation_translation(Vec3::ZERO, parent_rotation, bone_position),
                    );
                    joint.prev_bone_pos = bone_position;
                    continue;
                }
                if local_rot_raw.is_finite() && local_rot_raw.length_squared() > 1e-6 {
                    let norm_local = local_rot_raw.normalize();
                    let is_spring_prev_write = self
                        .last_written_local_rotations
                        .get(&joint.bone_index)
                        .map(|prev| norm_local.dot(*prev).abs() > 0.9999)
                        .unwrap_or(false);
                    if !is_spring_prev_write {
                        joint.target_local_rotation = norm_local;
                    }
                } else {
                    joint.target_local_rotation = joint.init_local_rotation;
                }
                let target_local_rot = joint.target_local_rotation;
                let effective_rest_length = (joint.rest_length * scale_factor).max(1e-5);

                // When an active VRChat Action clip explicitly drives this bone via transform curves
                // (e.g. AFK tail-hugging pose), preserve the exact animated 3D rotation (including twist)
                // without collider repulsion, while keeping SpringBone state synced for smooth exit.
                if !suppressed_bones.is_empty() && suppressed_bones.contains(&joint.bone_index) {
                    let rest_dir =
                        (parent_rotation * target_local_rot * joint.bone_axis).normalize_or_zero();
                    let animated_tail = bone_position + rest_dir * effective_rest_length;
                    joint.prev_bone_pos = bone_position;
                    self.last_written_local_rotations.remove(&joint.bone_index);
                    joint.state =
                        TailState::new(joint.state.space, animated_tail, animated_tail, bones);
                    continue;
                }

                // VRChat PhysBones `immobile`: cancel `immobile` fraction of world/parent translation
                // before Verlet integration so brisk walking doesn't whip immobile accessories.
                let head_delta = bone_position - joint.prev_bone_pos;
                if joint.immobile > 1e-4 && head_delta.is_finite() {
                    let shift = head_delta * joint.immobile;
                    current_tail += shift;
                    prev_tail += shift;
                }
                joint.prev_bone_pos = bone_position;

                // Short-bone inertia guard: cap carried-over per-tick Verlet velocity relative to
                // `rest_length` so short ears/brooches never invert or explode during fast turns/hitches.
                let raw_vel = current_tail - prev_tail;
                let max_vel = effective_rest_length * 0.35;
                let vel = if raw_vel.length_squared() > max_vel * max_vel {
                    raw_vel.normalize_or_zero() * max_vel
                } else {
                    raw_vel
                };

                let rest_dir =
                    (parent_rotation * target_local_rot * joint.bone_axis).normalize_or_zero();
                let mut next_tail = current_tail
                    + vel * (1.0 - joint.drag_force).powf(delta_time * 60.0)
                    + rest_dir * (joint.stiffness * delta_time)
                    + joint.gravity_dir * (joint.gravity_power * delta_time);

                let direction = (next_tail - bone_position).normalize_or_zero();
                if direction.length_squared() <= 1e-6 {
                    next_tail = bone_position + rest_dir * effective_rest_length;
                } else {
                    next_tail = bone_position + direction * effective_rest_length;
                }

                for &collider_index in &chain.collider_indices {
                    let Some(collider) = self.colliders.get(collider_index) else {
                        continue;
                    };
                    if let Some(pushed_tail) =
                        collide_tail(bones, collider, joint.hit_radius * scale_factor, next_tail)
                    {
                        let corrected_dir = (pushed_tail - bone_position).normalize_or_zero();
                        if corrected_dir.length_squared() > 1e-6 {
                            next_tail = bone_position + corrected_dir * effective_rest_length;
                        }
                    }
                }

                // Cone angle limit (`VRCPhysBone` `limitType` + `maxAngleX`/`maxAngleZ`)
                if let Some(max_angle) = joint.max_angle_rad {
                    if rest_dir.length_squared() > 1e-6 {
                        let dir = (next_tail - bone_position).normalize_or_zero();
                        let cos_angle = dir.dot(rest_dir).clamp(-1.0, 1.0);
                        let cos_limit = max_angle.cos();
                        if cos_angle < cos_limit {
                            let tangent = dir - rest_dir * cos_angle;
                            let tangent_dir = if tangent.length_squared() > 1e-8 {
                                tangent.normalize()
                            } else {
                                rest_dir.any_orthonormal_vector()
                            };
                            let clamped_dir = (rest_dir * cos_limit
                                + tangent_dir * max_angle.sin())
                            .normalize();
                            next_tail = bone_position + clamped_dir * effective_rest_length;
                        }
                    }
                }

                let world_rotation = world_rotation_from_tail(
                    bones,
                    joint.bone_index,
                    target_local_rot,
                    joint.bone_axis,
                    next_tail,
                );
                bones.set_global_transform(
                    joint.bone_index,
                    Mat4::from_scale_rotation_translation(world_scale, world_rotation, bone_position),
                );
                let written_local = (parent_rotation.inverse() * world_rotation).normalize();
                if written_local.is_finite() {
                    self.last_written_local_rotations
                        .insert(joint.bone_index, written_local);
                } else {
                    self.last_written_local_rotations.remove(&joint.bone_index);
                }
                joint.state.advance(current_tail, next_tail, bones);
            }
        }
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.chains.len()
    }
}

fn resolve_collider(collider: SpringBoneCollider, bones: &BoneManager) -> Option<ResolvedCollider> {
    bones.get_bone(collider.node)?;
    Some(ResolvedCollider {
        node: collider.node,
        shape: collider.shape,
    })
}

fn resolve_chain(
    spring: SpringBoneSpring,
    data: &SpringBoneData,
    colliders: &[ResolvedCollider],
    bones: &BoneManager,
) -> Option<SpringChainRuntime> {
    let center = spring
        .center
        .filter(|index| bones.get_bone(*index).is_some());
    let space = center.map(TailSpace::Center).unwrap_or(TailSpace::World);
    let collider_indices = spring
        .collider_groups
        .iter()
        .filter_map(|index| data.collider_groups.get(*index))
        .flat_map(|group| group.colliders.iter().copied())
        .filter(|index| *index < colliders.len())
        .collect::<Vec<_>>();

    let mut joints = Vec::new();
    for (joint_index, joint) in spring.joints.iter().enumerate() {
        let Some(resolved) = resolve_joint(joint, spring.joints.get(joint_index + 1), space, bones)
        else {
            continue;
        };
        joints.push(resolved);
    }

    if joints.is_empty() {
        None
    } else {
        let default_enabled = spring.default_go_active && spring.default_component_enabled;
        Some(SpringChainRuntime {
            joints,
            collider_indices,
            owner_path: spring.owner_path,
            default_go_active: spring.default_go_active,
            default_component_enabled: spring.default_component_enabled,
            was_enabled: default_enabled,
        })
    }
}

fn is_chain_enabled(chain: &SpringChainRuntime, toggles: &[(&str, bool, bool)]) -> bool {
    let mut go_active = chain.default_go_active;
    let mut comp_enabled = chain.default_component_enabled;
    if !toggles.is_empty() {
        if let Some(ref path) = chain.owner_path {
            let mut any_go_off = false;
            let mut any_go_on = false;
            for &(t_path, is_go_active, val) in toggles {
                let exact = path.eq_ignore_ascii_case(t_path);
                let ancestor = !exact
                    && is_go_active
                    && path.len() > t_path.len()
                    && path.as_bytes()[t_path.len()] == b'/'
                    && path[..t_path.len()].eq_ignore_ascii_case(t_path);
                if is_go_active && (exact || ancestor) {
                    if val {
                        any_go_on = true;
                    } else {
                        any_go_off = true;
                    }
                } else if !is_go_active && exact {
                    comp_enabled = val;
                }
            }
            if any_go_off {
                go_active = false;
            } else if any_go_on {
                go_active = true;
            }
        }
    }
    go_active && comp_enabled
}

fn resync_chain_to_live_bones(chain: &mut SpringChainRuntime, bones: &BoneManager) {
    for joint in &mut chain.joints {
        let Some(transform) = bones.get_bone(joint.bone_index) else {
            continue;
        };
        let bone_position = transform.position();
        let (scale, world_rot, _) = transform.global_transform().to_scale_rotation_translation();
        let scale_factor = if scale.is_finite() {
            (scale.x.abs() + scale.y.abs() + scale.z.abs()) / 3.0
        } else {
            1.0
        };
        let effective_rest_length = (joint.rest_length * scale_factor).max(1e-5);
        let dir = if world_rot.is_finite() {
            (world_rot.normalize() * joint.bone_axis).normalize_or_zero()
        } else {
            joint.bone_axis
        };
        let cur_tail = bone_position + dir * effective_rest_length;
        joint.prev_bone_pos = bone_position;
        joint.state = TailState::new(joint.state.space, cur_tail, cur_tail, bones);
    }
}

fn resolve_joint(
    joint: &SpringBoneJoint,
    next_joint: Option<&SpringBoneJoint>,
    space: TailSpace,
    bones: &BoneManager,
) -> Option<SpringJointRuntime> {
    let bone = bones.get_bone(joint.node)?;
    let bone_transform = bone.global_transform();
    let next=next_joint.filter(|j| bones.get_bone(j.node).and_then(|b| b.parent_id())==Some(joint.node));
    let child_world_position = if let Some(next)=next { bones.get_bone(next.node)?.position() }
        else if let Some(child)=(0..bones.bone_count()).filter_map(|i| bones.get_bone(i)).find(|b| b.parent_id()==Some(joint.node)) { child.position() }
        else { virtual_tail_world_position(bone,bones)? };

    let local_child_position = bone_transform
        .inverse()
        .transform_point3(child_world_position);
    let rest_length = local_child_position.length();
    if rest_length <= 1e-6 {
        return None;
    }

    let init_local_rotation = bone
        .local_transform()
        .to_scale_rotation_translation()
        .1
        .normalize();
    let state = TailState::new(space, child_world_position, child_world_position, bones);

    Some(SpringJointRuntime {
        bone_index: joint.node,
        bone_axis: local_child_position.normalize(),
        rest_length,
        init_local_rotation,
        target_local_rotation: init_local_rotation,
        hit_radius: joint.hit_radius,
        stiffness: joint.stiffness,
        gravity_power: joint.gravity_power,
        gravity_dir: Vec3::from_array(joint.gravity_dir).normalize_or_zero(),
        drag_force: joint.drag_force.clamp(0.0, 1.0),
        max_angle_rad: joint.max_angle_rad.filter(|a| a.is_finite() && *a > 0.0),
        immobile: joint.immobile.clamp(0.0, 1.0),
        prev_bone_pos: bone.position(),
        state,
    })
}

fn virtual_tail_world_position(bone: &crate::skeleton::Bone, bones: &BoneManager) -> Option<Vec3> {
    let parent_position = bone
        .parent_id()
        .and_then(|index| bones.get_bone(index))
        .map(|parent| parent.position())?;
    let direction = (bone.position() - parent_position).normalize_or_zero();
    if direction.length_squared() <= 1e-6 {
        return None;
    }
    Some(bone.position() + direction * 0.875)
}

fn to_tail_space(space: TailSpace, world: Vec3, bones: &BoneManager) -> Vec3 {
    match space {
        TailSpace::World => world,
        TailSpace::Center(center_index) => bones
            .get_bone(center_index)
            .map(|center| center.global_transform().inverse().transform_point3(world))
            .unwrap_or(world),
    }
}

fn from_tail_space(space: TailSpace, value: Vec3, bones: &BoneManager) -> Vec3 {
    match space {
        TailSpace::World => value,
        TailSpace::Center(center_index) => bones
            .get_bone(center_index)
            .map(|center| center.global_transform().transform_point3(value))
            .unwrap_or(value),
    }
}

fn world_rotation_from_tail(
    bones: &BoneManager,
    bone_index: usize,
    init_local_rotation: Quat,
    bone_axis: Vec3,
    next_tail: Vec3,
) -> Quat {
    let Some(bone) = bones.get_bone(bone_index) else {
        return Quat::IDENTITY;
    };
    let parent_rotation = bone
        .parent_id()
        .and_then(|index| bones.get_bone(index))
        .map(|parent| parent.rotation())
        .unwrap_or(Quat::IDENTITY);
    let baseline_rotation = parent_rotation * init_local_rotation;
    let from = (baseline_rotation * bone_axis).normalize_or_zero();
    let to = (next_tail - bone.position()).normalize_or_zero();
    if from.length_squared() <= 1e-6 || to.length_squared() <= 1e-6 {
        baseline_rotation
    } else {
        (Quat::from_rotation_arc(from, to) * baseline_rotation).normalize()
    }
}

fn collide_tail(
    bones: &BoneManager,
    collider: &ResolvedCollider,
    hit_radius: f32,
    next_tail: Vec3,
) -> Option<Vec3> {
    let collider_transform = bones.get_bone(collider.node)?.global_transform();
    match collider.shape {
        ColliderShape::Sphere { offset, radius } => {
            let center = collider_transform.transform_point3(Vec3::from_array(offset));
            push_out_from_sphere(center, radius + hit_radius, next_tail)
        }
        ColliderShape::Capsule {
            offset,
            tail,
            radius,
        } => {
            let start = collider_transform.transform_point3(Vec3::from_array(offset));
            let end = collider_transform.transform_point3(Vec3::from_array(tail));
            let closest = closest_point_on_segment(start, end, next_tail);
            push_out_from_sphere(closest, radius + hit_radius, next_tail)
        }
        ColliderShape::Plane { offset, normal } => {
            let origin = collider_transform.transform_point3(Vec3::from_array(offset));
            let world_normal = collider_transform
                .transform_vector3(Vec3::from_array(normal))
                .normalize_or_zero();
            if world_normal.length_squared() <= 1e-6 {
                return None;
            }
            let signed = (next_tail - origin).dot(world_normal);
            if signed < hit_radius {
                Some(next_tail + world_normal * (hit_radius - signed))
            } else {
                None
            }
        }
    }
}

fn push_out_from_sphere(center: Vec3, radius: f32, point: Vec3) -> Option<Vec3> {
    let offset = point - center;
    if offset.length_squared() > radius * radius {
        return None;
    }
    let normal = if offset.length_squared() <= 1e-6 {
        Vec3::Y
    } else {
        offset.normalize()
    };
    Some(center + normal * radius)
}

fn closest_point_on_segment(start: Vec3, end: Vec3, point: Vec3) -> Vec3 {
    let segment = end - start;
    let length_squared = segment.length_squared();
    if length_squared <= 1e-6 {
        return start;
    }
    let t = ((point - start).dot(segment) / length_squared).clamp(0.0, 1.0);
    start + segment * t
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        ColliderShape, SpringBoneCollider, SpringBoneColliderGroup, SpringBoneData,
    };
    use crate::skeleton::{BoneLink, BoneManager};

    fn build_chain_bones() -> BoneManager {
        let mut bones = BoneManager::new();

        let mut root = BoneLink::new("root".to_string());
        root.initial_position = Vec3::ZERO;
        root.parent_index = -1;
        bones.add_bone(root);

        let mut bone_a = BoneLink::new("bone_a".to_string());
        bone_a.initial_position = Vec3::new(0.0, 1.0, 0.0);
        bone_a.parent_index = 0;
        bones.add_bone(bone_a);

        let mut bone_b = BoneLink::new("bone_b".to_string());
        bone_b.initial_position = Vec3::new(0.0, 2.0, 0.0);
        bone_b.parent_index = 1;
        bones.add_bone(bone_b);

        bones.build_hierarchy();
        bones
    }

    #[test]
    fn sphere_collision_should_push_tail_outside_radius() {
        let bones = build_chain_bones();
        let collider = ResolvedCollider {
            node: 0,
            shape: ColliderShape::Sphere {
                offset: [0.0, 1.0, 0.0],
                radius: 0.5,
            },
        };

        let pushed = collide_tail(&bones, &collider, 0.2, Vec3::new(0.0, 1.1, 0.0)).unwrap();
        assert!((pushed - Vec3::new(0.0, 1.0, 0.0)).length() >= 0.7 - 1e-5);
    }

    #[test]
    fn capsule_collision_should_push_from_segment() {
        let bones = build_chain_bones();
        let collider = ResolvedCollider {
            node: 0,
            shape: ColliderShape::Capsule {
                offset: [0.0, 0.5, 0.0],
                tail: [0.0, 1.5, 0.0],
                radius: 0.2,
            },
        };

        let pushed = collide_tail(&bones, &collider, 0.2, Vec3::new(0.1, 1.0, 0.0)).unwrap();
        assert!(pushed.x.abs() >= 0.39);
    }

    #[test]
    fn tail_state_should_round_trip_center_space() {
        let bones = build_chain_bones();
        let state = TailState::new(
            TailSpace::Center(1),
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
            &bones,
        );
        assert_eq!(state.current_world(&bones), Vec3::new(0.0, 2.0, 0.0));
    }

    #[test]
    fn process_should_keep_chain_initialized() {
        let mut bones = build_chain_bones();
        let runtime_data = SpringBoneData {
            springs: vec![SpringBoneSpring {
                joints: vec![
                    SpringBoneJoint {
                        node: 1,
                        hit_radius: 0.0,
                        stiffness: 1.0,
                        gravity_power: 0.0,
                        gravity_dir: [0.0, -1.0, 0.0],
                        drag_force: 0.2,
                        max_angle_rad: None,
                        immobile: 0.0,
                    },
                    SpringBoneJoint {
                        node: 2,
                        hit_radius: 0.0,
                        stiffness: 1.0,
                        gravity_power: 0.0,
                        gravity_dir: [0.0, -1.0, 0.0],
                        drag_force: 0.2,
                        max_angle_rad: None,
                        immobile: 0.0,
                    },
                ],
                collider_groups: vec![0],
                center: Some(1),
                owner_path: None,
                default_go_active: true,
                default_component_enabled: true,
            }],
            colliders: vec![SpringBoneCollider {
                node: 0,
                shape: ColliderShape::Sphere {
                    offset: [0.0, -10.0, 0.0],
                    radius: 0.1,
                },
            }],
            collider_groups: vec![SpringBoneColliderGroup { colliders: vec![0] }],
        };

        let mut runtime = SpringBoneRuntime::new(runtime_data, &bones);
        runtime.process(&mut bones, 0.016);

        assert_eq!(runtime.len(), 1);
        let bone = bones.get_bone(1).unwrap();
        assert!(bone.rotation().length_squared() > 0.0);
    }

    #[test]
    fn cone_angle_limit_should_clamp_swing_within_max_angle() {
        let mut bones = build_chain_bones();
        let max_rad = 20.0_f32.to_radians();
        let runtime_data = SpringBoneData {
            springs: vec![SpringBoneSpring {
                joints: vec![SpringBoneJoint {
                    node: 1,
                    hit_radius: 0.0,
                    stiffness: 0.1,
                    gravity_power: 100.0,
                    gravity_dir: [1.0, 0.0, 0.0],
                    drag_force: 0.1,
                    max_angle_rad: Some(max_rad),
                    immobile: 0.0,
                }],
                collider_groups: Vec::new(),
                center: None,
                owner_path: None,
                default_go_active: true,
                default_component_enabled: true,
            }],
            colliders: Vec::new(),
            collider_groups: Vec::new(),
        };

        let mut runtime = SpringBoneRuntime::new(runtime_data, &bones);
        for _ in 0..30 {
            runtime.process(&mut bones, 1.0 / 60.0);
        }
        let dir = (bones.get_bone(2).unwrap().position() - bones.get_bone(1).unwrap().position())
            .normalize();
        let angle = dir.dot(Vec3::Y).clamp(-1.0, 1.0).acos();
        assert!(
            angle <= max_rad + 1e-3,
            "angle {:.3} rad exceeded limit {:.3} rad",
            angle,
            max_rad
        );
    }

    #[test]
    fn immobile_should_cancel_world_translation_inertia() {
        let mut bones_immobile = build_chain_bones();
        let mut bones_free = build_chain_bones();
        let make_data = |immobile: f32| SpringBoneData {
            springs: vec![SpringBoneSpring {
                joints: vec![SpringBoneJoint {
                    node: 1,
                    hit_radius: 0.0,
                    stiffness: 0.2,
                    gravity_power: 0.0,
                    gravity_dir: [0.0, -1.0, 0.0],
                    drag_force: 0.1,
                    max_angle_rad: None,
                    immobile,
                }],
                collider_groups: Vec::new(),
                center: None,
                owner_path: None,
                default_go_active: true,
                default_component_enabled: true,
            }],
            colliders: Vec::new(),
            collider_groups: Vec::new(),
        };

        let mut rt_immobile = SpringBoneRuntime::new(make_data(1.0), &bones_immobile);
        let mut rt_free = SpringBoneRuntime::new(make_data(0.0), &bones_free);

        rt_immobile.place(Mat4::IDENTITY);
        rt_immobile.process(&mut bones_immobile, 1.0 / 60.0);
        rt_free.place(Mat4::IDENTITY);
        rt_free.process(&mut bones_free, 1.0 / 60.0);

        let moved = Mat4::from_translation(Vec3::new(0.5, 0.0, 0.0));
        rt_immobile.place(moved);
        rt_immobile.process(&mut bones_immobile, 1.0 / 60.0);
        rt_free.place(moved);
        rt_free.process(&mut bones_free, 1.0 / 60.0);

        let dir_imm = (bones_immobile.get_bone(2).unwrap().position()
            - bones_immobile.get_bone(1).unwrap().position())
        .normalize();
        let dir_free = (bones_free.get_bone(2).unwrap().position()
            - bones_free.get_bone(1).unwrap().position())
        .normalize();
        let ang_imm = dir_imm.dot(Vec3::Y).clamp(-1.0, 1.0).acos();
        let ang_free = dir_free.dot(Vec3::Y).clamp(-1.0, 1.0).acos();
        assert!(ang_imm < 1e-3, "immobile=1.0 should not deflect on walk, got {}", ang_imm);
        assert!(ang_free > 0.1, "immobile=0.0 should deflect on walk, got {}", ang_free);
    }

    #[test]
    fn dynamic_action_toggles_should_switch_gravity_config_cleanly() {
        let mut bones = build_chain_bones();
        let runtime_data = SpringBoneData {
            springs: vec![
                // Normal gravity chain (active by default)
                SpringBoneSpring {
                    joints: vec![SpringBoneJoint {
                        node: 1,
                        hit_radius: 0.0,
                        stiffness: 0.2,
                        gravity_power: 50.0,
                        gravity_dir: [1.0, 0.0, 0.0],
                        drag_force: 0.2,
                        max_angle_rad: None,
                        immobile: 0.0,
                    }],
                    collider_groups: Vec::new(),
                    center: None,
                    owner_path: Some("Armature/Hips/Tail_Root".to_string()),
                    default_go_active: true,
                    default_component_enabled: true,
                },
                // Zero-gravity AFK chain (disabled by default, same bone)
                SpringBoneSpring {
                    joints: vec![SpringBoneJoint {
                        node: 1,
                        hit_radius: 0.0,
                        stiffness: 15.0,
                        gravity_power: 0.0,
                        gravity_dir: [0.0, -1.0, 0.0],
                        drag_force: 0.4,
                        max_angle_rad: None,
                        immobile: 0.0,
                    }],
                    collider_groups: Vec::new(),
                    center: None,
                    owner_path: Some("Armature/RIRU_AFKPB/Tail_PB".to_string()),
                    default_go_active: false,
                    default_component_enabled: false,
                },
            ],
            colliders: Vec::new(),
            collider_groups: Vec::new(),
        };

        let mut runtime = SpringBoneRuntime::new(runtime_data, &bones);

        // Phase 1: Normal state (no toggles) -> gravity pulls chain toward +X
        for _ in 0..30 {
            runtime.process_with_action_state(&mut bones, 1.0 / 60.0, &[], &[]);
        }
        let dir_normal = (bones.get_bone(2).unwrap().position()
            - bones.get_bone(1).unwrap().position())
        .normalize();
        assert!(
            dir_normal.x > 0.5,
            "normal gravity chain should deflect toward +X, got {:?}",
            dir_normal
        );

        // Phase 2: Action animation disables normal chain and enables AFK zero-gravity chain
        let afk_toggles = [
            ("Armature/Hips/Tail_Root", false, false),
            ("Armature/RIRU_AFKPB/Tail_PB", true, true),
            ("Armature/RIRU_AFKPB/Tail_PB", false, true),
        ];
        for _ in 0..60 {
            runtime.process_with_action_state(&mut bones, 1.0 / 60.0, &[], &afk_toggles);
        }
        let dir_afk = (bones.get_bone(2).unwrap().position()
            - bones.get_bone(1).unwrap().position())
        .normalize();
        assert!(
            dir_afk.y > 0.9,
            "AFK zero-gravity chain should return bone toward rest +Y, got {:?}",
            dir_afk
        );

        // Phase 3: Ancestor m_IsActive=false should also disable an active chain
        let ancestor_off = [("Armature/Hips", true, false)];
        let prev_dir = dir_afk;
        runtime.process_with_action_state(&mut bones, 1.0 / 60.0, &[], &ancestor_off);
        let dir_after_ancestor_off = (bones.get_bone(2).unwrap().position()
            - bones.get_bone(1).unwrap().position())
        .normalize();
        assert!(
            (dir_after_ancestor_off - prev_dir).length() < 1e-4,
            "ancestor m_IsActive=false should disable child PhysBone chain"
        );
    }
}
