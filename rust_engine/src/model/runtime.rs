//! MMD 运行时模型

use crate::animation::{AnimationLayerManager, VmdAnimation};
use crate::morph::MorphManager;
use crate::physics::MMDPhysics;
use crate::skeleton::BoneManager;
use crate::vr::{VrDebugState, VrIkSolver, VrTrackingFrame};
use crate::vrm_runtime::{
    pmx_controller_hand_tracking_calibration, resolve_java_tracking_frame_for_model,
    resolve_tracking_frame_for_model, vivecraft_body_tracking_calibration,
    vrm_controller_hand_tracking_calibration, ArmIkCalibration, BodyTrackingCalibration,
    HandTrackingCalibration, TrackedPose, VrmModelRuntimeState, VrmRuntimeInput, VrmRuntimeOutput,
    VrmTrackingInput,
};
use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use super::VrmExtensions;
use super::{MmdMaterial, RuntimeVertex, SubMesh, VertexWeight};

thread_local! {
    /// 线程局部 PRNG 状态（xorshift32），避免多线程竞态
    static PRNG_STATE: std::cell::Cell<u32> = std::cell::Cell::new(0);
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ModelVrDebugSnapshot {
    pub head_local_model: Vec3,
    pub body_anchor_model: Vec3,
    pub left_palm_target_model: Vec3,
    pub right_palm_target_model: Vec3,
    pub left_auto_wrist_offset_model: Vec3,
    pub right_auto_wrist_offset_model: Vec3,
    pub left_wrist_solved_model: Vec3,
    pub right_wrist_solved_model: Vec3,
    pub left_wrist_error_cm: f32,
    pub right_wrist_error_cm: f32,
}

struct WindowGeometrySource {
    vertices: Arc<Vec<RuntimeVertex>>,
    weights: Arc<Vec<VertexWeight>>,
    vrm_skin: Arc<super::vrm_mesh::VrmSkinLookup>,
    morphs: Vec<Arc<Vec<crate::morph::VertexMorphOffset>>>,
    normal_morphs: Vec<Arc<Vec<crate::morph::VertexMorphOffset>>>,
}

/// Owns every input to a secondary view. Evaluation never locks a live model.
pub struct WindowGeometryFrame {
    source: Arc<WindowGeometrySource>,
    pub matrices: Vec<Mat4>,
    effective: Vec<f32>,
    normals: Vec<Vec3>,
}

impl WindowGeometryFrame {
    /// Small render-time subset; preserve native BDEF/SDEF/QDEF and vertex morphs.
    /// Inputs are immutable, so this never waits on the worker's model mutex.
    pub fn evaluate_late_arms(&self, previous: &Self, alpha: f32, indices: &[i32],
        matrices: &[Mat4], output: &mut [f32]) -> bool {
        if output.len()!=indices.len()*6 || matrices.len()!=self.matrices.len()
            || !Arc::ptr_eq(&self.source,&previous.source) || indices.windows(2).any(|p|p[0]>=p[1])
            || indices.iter().any(|&i|i<0||i as usize>=self.vertex_count()) {return false;}
        let mut active_morphs: Vec<(usize, f32)> = Vec::new();
        for (morph, offsets) in self.source.morphs.iter().enumerate() {
            if offsets.is_empty() { continue; }
            let a = previous.effective.get(morph).copied().unwrap_or(0.0);
            let b = self.effective.get(morph).copied().unwrap_or(0.0);
            let weight = a + (b - a) * alpha;
            if weight != 0.0 { active_morphs.push((morph, weight)); }
        }
        let morphed_positions: Option<Vec<Vec3>> = if active_morphs.is_empty() {
            None
        } else {
            let mut positions: Vec<Vec3> = indices.iter().map(|&i| self.source.vertices[i as usize].position).collect();
            let first = indices.first().copied().unwrap_or(0);
            let last = indices.last().copied().unwrap_or(-1);
            for (morph, weight) in active_morphs {
                for entry in self.source.morphs[morph].iter() {
                    let vi = entry.vertex_index as i32;
                    if vi < first || vi > last { continue; }
                    if let Ok(slot) = indices.binary_search(&vi) {
                        positions[slot] += entry.offset * weight;
                    }
                }
            }
            Some(positions)
        };
        let mut vrm_palette = Vec::new();
        self.source.vrm_skin.prepare_into(matrices, &mut vrm_palette);
        let vrm_slots = if self.source.vrm_skin.has_vrm_weights {
            Some(self.source.vrm_skin.vertex_slots.as_slice())
        } else {
            None
        };
        let vrm_pal_ref = if vrm_palette.is_empty() { None } else { Some(vrm_palette.as_slice()) };
        let vertices = &self.source.vertices;
        let weights = &self.source.weights;
        let normals = &self.normals;
        let morphed_ref = morphed_positions.as_deref();
        let skin_one = |(slot, out_chunk): (usize, &mut [f32])| {
            let index = indices[slot] as usize;
            let base_pos = morphed_ref.map_or_else(|| vertices[index].position, |m| m[slot]);
            let base_norm = normals.get(index).copied().unwrap_or(vertices[index].normal);
            let (p, n) = compute_vertex_skinning_cached(
                base_pos,
                base_norm,
                &weights[index],
                index,
                matrices,
                vrm_slots,
                vrm_pal_ref,
            );
            // Java render space reflects X. Interleaved vec3 position + normal.
            out_chunk[0] = -p.x;
            out_chunk[1] = p.y;
            out_chunk[2] = p.z;
            out_chunk[3] = -n.x;
            out_chunk[4] = n.y;
            out_chunk[5] = n.z;
        };
        if indices.len() >= 1024 {
            output.par_chunks_exact_mut(6).enumerate().for_each(skin_one);
        } else {
            output.chunks_exact_mut(6).enumerate().for_each(skin_one);
        }
        true
    }
    pub fn vertex_count(&self) -> usize { self.source.vertices.len() }
    pub fn evaluate(&self, output: &mut [f32]) -> bool {
        let source = &self.source;
        let count = source.vertices.len();
        if output.len() != count * 6 { return false; }
        let has_active_morph = source.morphs.iter().zip(&self.effective)
            .any(|(offsets, &weight)| weight != 0.0 && !offsets.is_empty());
        let morphed_positions: Option<Vec<Vec3>> = if has_active_morph {
            let mut positions: Vec<Vec3> = source.vertices.iter().map(|v| v.position).collect();
            for (offsets, &weight) in source.morphs.iter().zip(&self.effective) {
                if weight == 0.0 { continue; }
                for entry in offsets.iter() {
                    if let Some(p) = positions.get_mut(entry.vertex_index as usize) { *p += entry.offset * weight; }
                }
            }
            Some(positions)
        } else {
            None
        };
        let mut vrm_palette = Vec::new();
        source.vrm_skin.prepare_into(&self.matrices, &mut vrm_palette);
        let vrm_slots = if source.vrm_skin.has_vrm_weights {
            Some(source.vrm_skin.vertex_slots.as_slice())
        } else {
            None
        };
        let vrm_pal_ref = if vrm_palette.is_empty() { None } else { Some(vrm_palette.as_slice()) };
        let morphed_ref = morphed_positions.as_deref();
        let (pos, norm) = output.split_at_mut(count * 3);
        pos.par_chunks_mut(3).zip(norm.par_chunks_mut(3)).enumerate().for_each(|(i,(p,n))| {
            let base_pos = morphed_ref.map_or_else(|| source.vertices[i].position, |m| m[i]);
            let (position, normal) = compute_vertex_skinning_cached(
                base_pos,
                self.normals.get(i).copied().unwrap_or(source.vertices[i].normal),
                &source.weights[i],
                i,
                &self.matrices,
                vrm_slots,
                vrm_pal_ref,
            );
            p.copy_from_slice(&position.to_array()); n.copy_from_slice(&normal.to_array());
        });
        true
    }
}

/// 线程安全的伪随机数生成（0.0 - 1.0），使用 xorshift32
fn rand_float() -> f32 {
    PRNG_STATE.with(|cell| {
        let mut s = cell.get();
        if s == 0 {
            s = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .subsec_nanos()
                | 1;
        }
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        cell.set(s);
        (s as f32) / (u32::MAX as f32)
    })
}

/// MMD 运行时模型
pub struct MmdModel {
    // 静态数据
    pub name: String,
    pub vrm_metadata: String,
    pub toon_materials_json: String,
    pub vrc_menu_json: String,
    pub vrc_fx_pose: Option<super::vrc_avatar_extras::VrcFxPoseRuntime>,
    pub(crate) vrc_action_runtime: Option<super::vrc_action_anim::VrcActionRuntime>,
    pub(crate) vrm_material_render_states: Vec<i32>,
    pub(crate) vrm_expression_morphs: HashSet<usize>,
    pub vertices: Arc<Vec<RuntimeVertex>>,
    pub indices: Arc<Vec<u32>>,
    pub weights: Arc<Vec<VertexWeight>>,
    pub vertex_edge_scales: Arc<Vec<f32>>,
    pub materials: Arc<Vec<MmdMaterial>>,
    pub submeshes: Arc<Vec<SubMesh>>,
    pub texture_paths: Arc<Vec<String>>,
    pub rigid_bodies: Arc<Vec<mmd::pmx::rigid_body::RigidBody>>,
    pub joints: Arc<Vec<mmd::pmx::joint::Joint>>,

    // 运行时数据
    pub update_positions: Vec<Vec3>,
    pub update_normals: Vec<Vec3>,
    pub update_uvs: Vec<Vec2>,
    /// JNI/渲染用平铺缓冲区（避免 Vec3/Vec2 内存对齐导致错位）
    pub update_positions_raw: Vec<f32>,
    pub update_normals_raw: Vec<f32>,
    pub update_uvs_raw: Vec<f32>,

    // 子系统
    pub bone_manager: BoneManager,
    pub morph_manager: MorphManager,

    // 动画层系统（支持多轨并行动画）
    animation_layer_manager: AnimationLayerManager,

    // 头部旋转
    head_angle_x: f32,
    head_angle_y: f32,
    head_angle_z: f32,
    neck_angle_x: f32,
    look_neck_bone_cached: Option<usize>,
    head_bone_cached: Option<usize>, // 缓存头部骨骼索引（避免每帧查找）
    head_bone_searched: bool,        // 是否已搜索过头部骨骼

    // 眼球追踪（看向摄像头）
    eye_angle_x: f32,
    eye_angle_y: f32,
    eye_tracking_enabled: bool,
    eye_bone_left: Option<usize>,  // 缓存左眼骨骼索引
    eye_bone_right: Option<usize>, // 缓存右眼骨骼索引
    eye_max_angle: f32,            // 最大眼球角度（弧度）

    // 自动眨眼
    auto_blink_enabled: bool,
    blink_timer: f32,                 // 当前计时器
    blink_interval: f32,              // 眨眼间隔（秒）
    blink_duration: f32,              // 眨眼持续时间（秒）
    blink_phase: f32,                 // 眨眼进度 0-1（0=督开, 0.5=闭眼, 1=督开）
    is_blinking: bool,                // 是否正在眨眼
    blink_morph_index: Option<usize>, // 缓存眨眼 Morph 索引

    debug_logged: bool,

    /// VRM 模型标志（影响坐标系处理）
    is_vrm: bool,
    vrm_runtime_state: Option<Box<VrmModelRuntimeState>>,
    vrm_vmd_rest: Option<Arc<super::vrm_vmd::RestBasis>>,
    pub(crate) vrm_extensions: Option<Arc<VrmExtensions>>,

    // 模型全局变换
    model_transform: Mat4,
    pz_vehicle_motion: Option<crate::physics::VehicleMotion>,
    pz_weapon_transform: Option<Mat4>,

    // 物理系统
    physics: Option<MMDPhysics>,
    async_physics: Option<crate::physics::AsyncPhysics>,
    physics_enabled: bool,
    /// 骨骼变换缓冲区（避免每帧堆分配）
    physics_bone_transforms_buf: Vec<Mat4>,

    // 材质可见性控制（用于脱外套等功能）
    material_visible: Vec<bool>,
    user_material_visible: Vec<bool>,

    // GPU 蒙皮数据缓冲区
    /// 骨骼索引（ivec4 格式，每顶点 4 个索引）
    bone_indices: Vec<i32>,
    /// 骨骼权重（vec4 格式，每顶点 4 个权重）
    bone_weights: Vec<f32>,
    /// 原始顶点位置（未蒙皮，用于 GPU 蒙皮）
    original_positions: Vec<f32>,
    /// 原始法线（未蒙皮，用于 GPU 蒙皮）
    original_normals: Vec<f32>,

    // GPU Morph 数据缓冲区
    /// 顶点 Morph 偏移数据（密集格式：morph_count * vertex_count * 3）
    gpu_morph_offsets: Vec<f32>,
    /// Morph 权重数组（用于 GPU）
    gpu_morph_weights: Vec<f32>,
    /// 顶点 Morph 索引映射（GPU Morph 索引 -> MorphManager 索引）
    vertex_morph_indices: Vec<usize>,
    /// 顶点 Morph 数量
    vertex_morph_count: usize,
    /// GPU Morph 数据是否已初始化
    gpu_morph_initialized: bool,

    // GPU UV Morph 数据缓冲区
    /// UV Morph 偏移数据（密集格式：uv_morph_count * vertex_count * 2）
    gpu_uv_morph_offsets: Vec<f32>,
    /// UV Morph 权重数组（用于 GPU）
    gpu_uv_morph_weights: Vec<f32>,
    /// UV Morph 索引映射（GPU UV Morph 索引 -> MorphManager 索引）
    uv_morph_indices: Vec<usize>,
    /// UV Morph 数量
    uv_morph_count: usize,
    /// GPU UV Morph 数据是否已初始化
    gpu_uv_morph_initialized: bool,

    /// Group/Flip Morph 递归展开后的有效权重缓冲区（每帧复用，避免分配）
    effective_weights_buf: Vec<f32>,

    /// 材质 Morph 结果展平缓存（避免每帧分配）
    material_morph_results_flat_cache: Vec<f32>,

    // VPD 骨骼姿势覆盖（骨骼索引 -> (位移, 旋转)）
    vpd_bone_overrides: HashMap<usize, (Vec3, Quat)>,

    // 每帧外部姿态的加算旋转。调用方在下一次 tick 前整体替换，
    // 由动画评估后应用，避免把上一帧的旋转重复乘到当前帧。
    additive_bone_rotations: HashMap<usize, Quat>,

    // 每帧外部姿态的完整 QPS 加算（平移、旋转、缩放）。
    additive_bone_transforms: HashMap<usize, (Vec3, Quat, Vec3)>,
    additive_grant_exclusions: HashSet<usize>,
    pub pz_vmd_layers: Vec<(Arc<VmdAnimation>, f32, bool)>,
    /// PZ drives ordinary FK legs. Replacement VMDs retain their own IK policy.
    pub pz_suppress_leg_ik: bool,
    pub pz_action_turns: Vec<(usize, Vec3, Quat, Vec3)>,
    pub pz_manual_morphs: Vec<(usize, f32)>,
    /// Explicit menu/wheel playback keeps the user's Morph baseline on replacement.
    pub pz_preserve_manual_morphs: bool,
    pub pz_playback_ik: bool,
    pub pz_expression_morphs: Vec<(usize, f32)>,
    /// Opt-in PZ placement policy; upstream and calibration retain normal Morphs.
    pz_root_morph_root: Option<usize>,
    pub pz_root_morph_height: f32,

    // ======== 第一人称模式 ========
    /// 第一人称模式是否启用
    first_person_enabled: bool,
    // PZ render-only policy. Never shrink the physics skeleton or camera anchor.
    pz_first_person_active: bool,
    pz_hide_head: bool,
    pz_head_target: Option<(Quat, Quat)>,
    pz_original_skinning: Vec<Mat4>,
    pz_camera_skinning: Vec<Mat4>,
    window_geometry_source: Option<Arc<WindowGeometrySource>>,
    vrm_skin_lookup: Option<Arc<super::vrm_mesh::VrmSkinLookup>>,
    vrm_skin_palette_buf: Vec<super::vrm_mesh::SkinTransform>,
    pz_gpu_skin_cache: Option<Arc<super::gpu_skin::GpuSkinCache>>,
    /// 头部骨骼索引缓存（模型加载后计算一次）
    head_bone_index: Option<usize>,
    /// 每个子网格是否属于头部（基于顶点位置自动检测）
    head_submesh_flags: Vec<bool>,
    /// 头部检测是否已初始化
    head_detection_initialized: bool,
    /// 用户设置的材质可见性备份（进入第一人称前保存，退出时恢复）
    /// 眼睛骨骼索引缓存（両目 > 目 > 左目/右目 > 头部 fallback）
    eye_bone_index: Option<usize>,
    /// 左/右目的索引（用于取中点）
    eye_bone_pair: Option<(usize, usize)>,

    // ======== VR 手部模式 ========
    /// VR 手部渲染模式：0=全身, 1=仅左手, 2=仅右手
    vr_hand_mode: u8,
    /// 每个子网格的手部归属标记：0=身体, 1=左手, 2=右手
    hand_submesh_flags: Vec<u8>,
    /// 手部检测是否已初始化
    hand_detection_initialized: bool,
    /// 进入手部模式前的材质可见性备份

    // ======== VR 联动 ========
    /// VR 模式是否启用
    vr_enabled: bool,
    /// VR 追踪数据（3 追踪点 × 7 float = 21）
    vr_tracking_data: [f32; 21],
    /// 结构化 VR 追踪帧（共享 runtime 主通道）
    vr_tracking_frame: Option<VrTrackingFrame>,
    /// VR 手臂 IK 强度 (0.0~1.0)
    vr_ik_strength: f32,
    /// VR IK 求解器（缓存骨骼索引）
    vr_ik_solver: VrIkSolver,
    /// 最新一帧 VR 调试遥测
    vr_debug_state: VrDebugState,

    // ======== 矩阵插值过渡 ========
    /// 缓存的蒙皮矩阵（过渡开始时的状态）
    transition_matrices: Vec<Mat4>,
    /// 过渡进度（0.0 - 1.0）
    transition_progress: f32,
    /// 过渡时长（秒）
    transition_duration: f32,
    /// 是否正在过渡
    is_transitioning: bool,
}

impl MmdModel {
    /// 创建空模型
    pub fn new() -> Self {
        Self {
            name: String::new(),
            vertices: Arc::default(),
            indices: Arc::default(),
            weights: Arc::default(),
            vertex_edge_scales: Arc::default(),
            materials: Arc::default(),
            submeshes: Arc::default(),
            texture_paths: Arc::default(),
            rigid_bodies: Arc::default(),
            joints: Arc::default(),
            update_positions: Vec::new(),
            update_normals: Vec::new(),
            update_uvs: Vec::new(),
            update_positions_raw: Vec::new(),
            update_normals_raw: Vec::new(),
            update_uvs_raw: Vec::new(),
            bone_manager: BoneManager::new(),
            morph_manager: MorphManager::new(),
            animation_layer_manager: AnimationLayerManager::new(4), // 默认4层
            head_angle_x: 0.0,
            head_angle_y: 0.0,
            head_angle_z: 0.0,
            neck_angle_x: 0.0,
            look_neck_bone_cached: None,
            head_bone_cached: None,
            head_bone_searched: false,
            eye_angle_x: 0.0,
            eye_angle_y: 0.0,
            eye_tracking_enabled: false,
            eye_bone_left: None,
            eye_bone_right: None,
            eye_max_angle: 0.35, // 默认约 20 度
            auto_blink_enabled: false,
            blink_timer: 0.0,
            blink_interval: 4.0,  // 默认 4 秒眨一次
            blink_duration: 0.15, // 眨眼持续 0.15 秒
            blink_phase: 0.0,
            is_blinking: false,
            blink_morph_index: None,
            debug_logged: false,
            is_vrm: false,
            vrm_runtime_state: None,
            vrm_vmd_rest: None,
            vrm_extensions: None,
            vrm_metadata: String::new(),
            toon_materials_json: String::new(),
            vrc_menu_json: String::new(),
            vrc_fx_pose: None,
            vrc_action_runtime: None,
            vrm_material_render_states: Vec::new(),
            vrm_expression_morphs: HashSet::new(),
            model_transform: Mat4::IDENTITY,
            pz_vehicle_motion: None,
            pz_weapon_transform: None,
            physics: None,
            async_physics: None,
            physics_enabled: false,
            physics_bone_transforms_buf: Vec::new(),
            material_visible: Vec::new(),
            user_material_visible: Vec::new(),
            bone_indices: Vec::new(),
            bone_weights: Vec::new(),
            original_positions: Vec::new(),
            original_normals: Vec::new(),
            gpu_morph_offsets: Vec::new(),
            gpu_morph_weights: Vec::new(),
            vertex_morph_indices: Vec::new(),
            vertex_morph_count: 0,
            gpu_morph_initialized: false,
            gpu_uv_morph_offsets: Vec::new(),
            gpu_uv_morph_weights: Vec::new(),
            uv_morph_indices: Vec::new(),
            uv_morph_count: 0,
            gpu_uv_morph_initialized: false,
            effective_weights_buf: Vec::new(),
            material_morph_results_flat_cache: Vec::new(),
            vpd_bone_overrides: HashMap::new(),
            additive_bone_rotations: HashMap::new(),
            additive_bone_transforms: HashMap::new(),
            additive_grant_exclusions: HashSet::new(),
            pz_vmd_layers: Vec::new(),
            pz_suppress_leg_ik: false,
            pz_action_turns: Vec::new(),
            pz_manual_morphs: Vec::new(),
            pz_preserve_manual_morphs: false,
            pz_playback_ik: true,
            pz_expression_morphs: Vec::new(),
            pz_root_morph_root: None,
            pz_root_morph_height: 0.0,
            vr_hand_mode: 0,
            hand_submesh_flags: Vec::new(),
            hand_detection_initialized: false,
            vr_enabled: false,
            vr_tracking_data: [0.0; 21],
            vr_tracking_frame: None,
            vr_ik_strength: 1.0,
            vr_ik_solver: VrIkSolver::new(),
            vr_debug_state: VrDebugState::default(),
            transition_matrices: Vec::new(),
            transition_progress: 0.0,
            transition_duration: 0.0,
            is_transitioning: false,
            first_person_enabled: false,
            pz_first_person_active: false,
            pz_hide_head: false,
            pz_head_target: None,
            pz_original_skinning: Vec::new(),
            pz_camera_skinning: Vec::new(),
            window_geometry_source: None,
            vrm_skin_lookup: None,
            vrm_skin_palette_buf: Vec::new(),
            pz_gpu_skin_cache: None,
            head_bone_index: None,
            head_submesh_flags: Vec::new(),
            head_detection_initialized: false,
            eye_bone_index: None,
            eye_bone_pair: None,
        }
    }

    /// 获取顶点数量
    /// Fresh animation, morph weights and physics using the loaded immutable assets.
    pub(crate) fn fork_idle_pose(&self) -> Self {
        let mut pose = Self::new();
        pose.name = self.name.clone();
        pose.set_vrm(self.is_vrm);
        pose.vrm_metadata = self.vrm_metadata.clone();
        pose.toon_materials_json = self.toon_materials_json.clone();
        pose.vrc_menu_json = self.vrc_menu_json.clone();
        pose.vrc_fx_pose = self.vrc_fx_pose.clone();
        pose.vrc_action_runtime = self.vrc_action_runtime.clone();
        pose.vrm_material_render_states = self.vrm_material_render_states.clone();
        pose.vrm_expression_morphs = self.vrm_expression_morphs.clone();
        pose.window_geometry_source = self.window_geometry_source.clone();
        pose.vrm_skin_lookup = self.vrm_skin_lookup.clone();
        pose.pz_gpu_skin_cache = self.pz_gpu_skin_cache.clone();
        pose.vertices = Arc::clone(&self.vertices);
        pose.weights = Arc::clone(&self.weights);
        pose.vertex_edge_scales = Arc::clone(&self.vertex_edge_scales);
        pose.indices = Arc::clone(&self.indices);
        pose.materials = Arc::clone(&self.materials);
        pose.submeshes = Arc::clone(&self.submeshes);
        pose.texture_paths = Arc::clone(&self.texture_paths);
        pose.rigid_bodies = Arc::clone(&self.rigid_bodies);
        pose.joints = Arc::clone(&self.joints);
        pose.bone_manager = self.bone_manager.clone();
        pose.morph_manager = self.morph_manager.clone();
        pose.vrm_extensions = self.vrm_extensions.clone();
        pose.vrm_vmd_rest = self.vrm_vmd_rest.clone();
        pose
    }

    /// Allocate per-pose buffers and VRM simulation after releasing the source lock.
    pub(crate) fn finish_idle_pose(mut self) -> Self {
        let pose = &mut self;
        pose.morph_manager.set_vertex_count(pose.vertices.len());
        pose.morph_manager.set_material_count(pose.materials.len());
        pose.update_positions = pose.vertices.iter().map(|vertex| vertex.position).collect();
        pose.update_normals = pose.vertices.iter().map(|vertex| vertex.normal).collect();
        pose.update_uvs = pose.vertices.iter().map(|vertex| vertex.uv).collect();
        pose.init_material_visibility();
        pose.initialize_animation();
        pose.bone_manager.clear_physics_bone_indices();
        pose.bone_manager.reset_all_ik_enabled();
        pose.bone_manager.update_transforms(false);
        pose.bone_manager.update_transforms(true);
        pose.bone_manager.end_update();
        if let Some(extensions) = &pose.vrm_extensions {
            let extensions = extensions.as_ref().clone();
            let mut runtime = VrmModelRuntimeState::new(pose, extensions);
            runtime.initialize_output(pose);
            pose.vrm_runtime_state = Some(Box::new(runtime));
        }
        pose.update();
        self
    }

    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// 获取索引数量
    pub fn index_count(&self) -> usize {
        self.indices.len()
    }

    /// 获取材质数量
    pub fn material_count(&self) -> usize {
        self.materials.len()
    }

    /// 获取子网格数量
    pub fn submesh_count(&self) -> usize {
        self.submeshes.len()
    }

    pub(crate) fn tracked_head_bone_index(&self) -> Option<usize> {
        self.head_bone_index
    }

    pub(crate) fn replace_material_visibility(&mut self, visible: Vec<bool>) {
        self.material_visible = visible;
    }

    pub(crate) fn user_material_visibility_snapshot(&self) -> Vec<bool> {
        normalized_material_visibility(&self.user_material_visible, self.material_count())
    }

    fn refresh_effective_material_visibility(&mut self) {
        let user_visible = self.user_material_visibility_snapshot();
        self.replace_material_visibility(user_visible);

        if self.first_person_enabled {
            self.apply_first_person_material_mask();
        }
        if self.vr_hand_mode != 0 {
            self.apply_vr_hand_material_mask();
        }
    }

    fn set_user_material_visibility(&mut self, visible: Vec<bool>) {
        self.user_material_visible =
            normalized_material_visibility(&visible, self.material_count());
        self.refresh_effective_material_visibility();
    }

    pub(crate) fn build_first_person_heuristic_masks(
        &mut self,
        baseline_visible: &[bool],
    ) -> (Vec<bool>, Vec<bool>) {
        let (head_materials, body_materials) = self.classify_head_materials();
        let mut mirror_visible_materials = baseline_visible.to_vec();
        if mirror_visible_materials.len() != self.material_count() {
            mirror_visible_materials = vec![true; self.material_count()];
        }

        let mut hmd_visible_materials = mirror_visible_materials.clone();
        for material_id in head_materials {
            if !body_materials.contains(&material_id) && material_id < hmd_visible_materials.len() {
                hmd_visible_materials[material_id] = false;
            }
        }

        (hmd_visible_materials, mirror_visible_materials)
    }

    fn apply_first_person_material_mask(&mut self) {
        let (head_materials, body_materials) = self.classify_head_materials();
        let mut hidden_count = 0;
        for material_id in head_materials {
            if body_materials.contains(&material_id) || material_id >= self.material_visible.len() {
                continue;
            }
            self.material_visible[material_id] = false;
            hidden_count += 1;
        }
        log::info!(
            "First person material mask applied: hidden_materials={}, head_submeshes={}",
            hidden_count,
            self.head_submesh_flags.iter().filter(|&&x| x).count()
        );
    }

    fn apply_vr_hand_material_mask(&mut self) {
        if self.vr_hand_mode == 0 {
            return;
        }

        if !self.hand_detection_initialized {
            self.init_hand_detection();
        }

        let mut hand_mat_ids = std::collections::HashSet::new();
        for (i, &flag) in self.hand_submesh_flags.iter().enumerate() {
            if flag == self.vr_hand_mode && i < self.submeshes.len() {
                hand_mat_ids.insert(self.submeshes[i].material_id as usize);
            }
        }

        for (i, vis) in self.material_visible.iter_mut().enumerate() {
            *vis = *vis && hand_mat_ids.contains(&i);
        }
    }

    pub(crate) fn classify_head_materials(&mut self) -> (HashSet<usize>, HashSet<usize>) {
        if !self.head_detection_initialized {
            self.init_head_detection();
        }

        let mut head_materials = HashSet::new();
        let mut body_materials = HashSet::new();
        for (index, submesh) in self.submeshes.iter().enumerate() {
            let material_id = submesh.material_id.max(0) as usize;
            if index < self.head_submesh_flags.len() && self.head_submesh_flags[index] {
                head_materials.insert(material_id);
            } else {
                body_materials.insert(material_id);
            }
        }

        (head_materials, body_materials)
    }

    pub fn initialize_vrm_runtime(&mut self, extensions: VrmExtensions) {
        if !self.is_vrm {
            return;
        }

        self.vrm_vmd_rest = Some(Arc::new(super::vrm_vmd::RestBasis::from_bind(&self.bone_manager)));
        self.vrm_extensions = Some(Arc::new(extensions.clone()));
        let mut runtime_state = VrmModelRuntimeState::new(self, extensions);
        runtime_state.initialize_output(self);
        self.vrm_runtime_state = Some(Box::new(runtime_state));
    }

    pub fn set_vrm_runtime_input(&mut self, input: VrmRuntimeInput) {
        self.first_person_enabled = input.first_person;
        if let Some(runtime_state) = self.vrm_runtime_state.as_mut() {
            runtime_state.input = input;
        }
    }

    pub fn vrm_runtime_output(&self) -> Option<&VrmRuntimeOutput> {
        self.vrm_runtime_state
            .as_deref()
            .map(|runtime_state| &runtime_state.output)
    }

    fn with_vrm_runtime_state<R>(
        &mut self,
        f: impl FnOnce(&mut Self, &mut VrmModelRuntimeState) -> R,
    ) -> Option<R> {
        let mut runtime_state = self.vrm_runtime_state.take()?;
        let result = f(self, &mut runtime_state);
        self.vrm_runtime_state = Some(runtime_state);
        Some(result)
    }

    pub fn apply_vr_tracking_input(
        &mut self,
        tracking: Option<VrmTrackingInput>,
        hand_calibration: HandTrackingCalibration,
        arm_ik_calibration: ArmIkCalibration,
        body_calibration: BodyTrackingCalibration,
    ) {
        let Some(frame) = resolve_tracking_frame_for_model(
            self,
            tracking,
            hand_calibration,
            arm_ik_calibration,
            body_calibration,
        ) else {
            self.set_vr_enabled(false);
            self.set_vr_tracking_frame(None);
            return;
        };

        self.set_vr_enabled(true);
        self.set_vr_tracking_frame(Some(frame));
    }

    pub fn apply_java_vr_tracking_input_packet(&mut self, tracking_packet: &[f32]) {
        if tracking_packet.len() != 21 {
            return;
        }

        let mut packet = [0.0f32; 21];
        packet.copy_from_slice(tracking_packet);

        let current_strength = self.vr_ik_strength;
        let hand_calibration = if self.is_vrm {
            vrm_controller_hand_tracking_calibration()
        } else {
            pmx_controller_hand_tracking_calibration()
        };
        let tracking = java_tracking_input_from_packet(&packet);
        let Some(mut frame) = resolve_java_tracking_frame_for_model(
            self,
            Some(tracking),
            hand_calibration,
            ArmIkCalibration::default(),
            BodyTrackingCalibration::default(),
        ) else {
            self.set_vr_enabled(false);
            self.set_vr_tracking_frame(None);
            return;
        };

        let defaults = frame.body_calibration;
        let calibration = vivecraft_body_tracking_calibration();
        frame.body_calibration = BodyTrackingCalibration {
            head_rest_anchor_model: defaults.head_rest_anchor_model,
            shoulder_width_model: defaults.shoulder_width_model,
            shoulder_depth_model: defaults.shoulder_depth_model,
            body_yaw_follow_gain: calibration.body_yaw_follow_gain,
            horizontal_translation_follow_gain: calibration.horizontal_translation_follow_gain,
            vertical_translation_follow_gain: calibration.vertical_translation_follow_gain,
            body_translation_clamp_model: calibration.body_translation_clamp_model,
            shoulder_follow_gain: calibration.shoulder_follow_gain,
        };

        self.set_vr_enabled(true);
        self.set_vr_tracking_frame(Some(frame));
        self.set_vr_ik_strength(current_strength);
    }

    // ========== 材质可见性控制 ==========

    /// 初始化材质可见性（默认全部可见）
    pub fn init_material_visibility(&mut self) {
        let visible = vec![true; self.materials.len()];
        self.user_material_visible = visible.clone();
        self.material_visible = visible;
    }

    /// 获取材质是否可见
    pub fn is_material_visible(&self, index: usize) -> bool {
        self.material_visible.get(index).copied().unwrap_or(true)
    }

    /// 设置材质可见性
    pub fn set_material_visible(&mut self, index: usize, visible: bool) {
        self.user_material_visible =
            normalized_material_visibility(&self.user_material_visible, self.material_count());
        if index < self.user_material_visible.len() {
            self.user_material_visible[index] = visible;
            self.refresh_effective_material_visibility();
        }
    }

    /// 根据材质名称设置可见性（支持部分匹配）
    pub fn set_material_visible_by_name(&mut self, name: &str, visible: bool) -> usize {
        let mut count = 0;
        self.user_material_visible =
            normalized_material_visibility(&self.user_material_visible, self.material_count());
        for (i, mat) in self.materials.iter().enumerate() {
            if mat.name.contains(name) {
                if i < self.user_material_visible.len() {
                    self.user_material_visible[i] = visible;
                    count += 1;
                }
            }
        }
        if count > 0 {
            self.refresh_effective_material_visibility();
        }
        count
    }

    /// 设置所有材质可见性
    pub fn set_all_materials_visible(&mut self, visible: bool) {
        self.set_user_material_visibility(vec![visible; self.material_count()]);
    }

    /// 获取材质名称
    pub fn get_material_name(&self, index: usize) -> Option<&str> {
        self.materials.get(index).map(|m| m.name.as_str())
    }

    /// 获取所有材质名称列表
    pub fn get_material_names(&self) -> Vec<String> {
        self.materials.iter().map(|m| m.name.clone()).collect()
    }

    // ========== 第一人称模式 ==========

    /// 初始化头部检测（模型加载后调用一次）
    /// 基于顶点位置判断：颈部骨骼 Y 坐标以上的子网格标记为头部
    pub fn init_head_detection(&mut self) {
        if self.head_detection_initialized {
            return;
        }
        self.head_detection_initialized = true;

        // 1. 查找头部骨骼（眼睛骨骼 fallback 用）
        let head_names = ["頭", "head", "Head", "あたま"];
        self.head_bone_index = None;
        for name in &head_names {
            if let Some(idx) = self.bone_manager.find_bone_by_name(name) {
                self.head_bone_index = Some(idx);
                break;
            }
        }

        // 2. 确定颈部分界线 Y 坐标（优先颈部骨骼，fallback 到头部骨骼）
        let neck_names = ["首", "neck", "Neck"];
        let mut neck_y: Option<f32> = None;
        for name in &neck_names {
            if let Some(idx) = self.bone_manager.find_bone_by_name(name) {
                if let Some(bone) = self.bone_manager.get_bone(idx) {
                    neck_y = Some(bone.initial_position.y);
                    log::info!(
                        "第一人称分界线: 使用颈部骨骼 '{}' Y={:.2}",
                        name,
                        bone.initial_position.y
                    );
                }
                break;
            }
        }
        if neck_y.is_none() {
            if let Some(idx) = self.head_bone_index {
                if let Some(bone) = self.bone_manager.get_bone(idx) {
                    neck_y = Some(bone.initial_position.y);
                    log::info!(
                        "第一人称分界线: 颈部骨骼未找到，fallback 到头部骨骼 Y={:.2}",
                        bone.initial_position.y
                    );
                }
            }
        }

        let cutoff_y = match neck_y {
            Some(y) => y,
            None => {
                log::warn!("颈部/头部骨骼均未找到，第一人称头部隐藏不可用");
                self.head_submesh_flags = vec![false; self.submeshes.len()];
                return;
            }
        };

        // 3. 对每个子网格，按顶点位置判断是否在脖子以上
        self.head_submesh_flags = Vec::with_capacity(self.submeshes.len());

        for submesh in self.submeshes.iter() {
            let begin = submesh.begin_index as usize;
            let count = submesh.index_count as usize;

            if count == 0 {
                self.head_submesh_flags.push(false);
                continue;
            }

            let mut above_count: usize = 0;
            let mut total_count: usize = 0;

            for idx_offset in 0..count {
                let index_pos = begin + idx_offset;
                if index_pos >= self.indices.len() {
                    break;
                }
                let vertex_idx = self.indices[index_pos] as usize;
                if vertex_idx >= self.vertices.len() {
                    continue;
                }

                total_count += 1;
                if self.vertices[vertex_idx].position.y >= cutoff_y {
                    above_count += 1;
                }
            }

            let ratio = if total_count > 0 {
                above_count as f32 / total_count as f32
            } else {
                0.0
            };
            let is_head = ratio > 0.5;
            self.head_submesh_flags.push(is_head);

            let mat_name = self
                .materials
                .get(submesh.material_id as usize)
                .map(|m| m.name.as_str())
                .unwrap_or("?");
            if is_head {
                log::info!(
                    "  [HEAD] submesh={}, material={}, 脖子以上顶点={:.1}%",
                    self.head_submesh_flags.len() - 1,
                    mat_name,
                    ratio * 100.0
                );
            } else if ratio > 0.1 {
                log::info!(
                    "  [BODY] submesh={}, material={}, 脖子以上顶点={:.1}%",
                    self.head_submesh_flags.len() - 1,
                    mat_name,
                    ratio * 100.0
                );
            }
        }

        // 4. 查找眼睛骨骼（用于第一人称相机位置）
        //    优先级：両目 > 目 > 左目+右目中点
        let single_eye_names = ["両目", "目", "eye", "Eye", "Eyes", "eyes"];
        self.eye_bone_index = None;
        self.eye_bone_pair = None;

        for name in &single_eye_names {
            if let Some(idx) = self.bone_manager.find_bone_by_name(name) {
                self.eye_bone_index = Some(idx);
                log::info!("眼睛骨骼检测: 使用 '{}' (索引={})", name, idx);
                break;
            }
        }

        if self.eye_bone_index.is_none() {
            // 尝试左目+右目
            let left_names = ["左目", "eye_L", "Eye_L", "LeftEye"];
            let right_names = ["右目", "eye_R", "Eye_R", "RightEye"];
            let mut left_idx = None;
            let mut right_idx = None;
            for name in &left_names {
                if let Some(idx) = self.bone_manager.find_bone_by_name(name) {
                    left_idx = Some(idx);
                    break;
                }
            }
            for name in &right_names {
                if let Some(idx) = self.bone_manager.find_bone_by_name(name) {
                    right_idx = Some(idx);
                    break;
                }
            }
            if let (Some(l), Some(r)) = (left_idx, right_idx) {
                self.eye_bone_pair = Some((l, r));
                log::info!("眼睛骨骼检测: 使用左目({})+右目({})中点", l, r);
            } else if let Some(l) = left_idx {
                self.eye_bone_index = Some(l);
                log::info!("眼睛骨骼检测: 仅找到左目({})", l);
            } else if let Some(r) = right_idx {
                self.eye_bone_index = Some(r);
                log::info!("眼睛骨骼检测: 仅找到右目({})", r);
            } else {
                log::info!("眼睛骨骼检测: 未找到可用眼睛骨骼");
            }
        }
    }

    /// 设置第一人称模式
    /// 启用时只生成临时有效遮罩，用户材质配置不被覆盖。
    pub fn set_first_person_mode(&mut self, enabled: bool) {
        if self.first_person_enabled == enabled {
            return;
        }

        self.first_person_enabled = enabled;
        if let Some(mut runtime_state) = self.vrm_runtime_state.take() {
            runtime_state.input.first_person = enabled;
            runtime_state.refresh_output(self);
            self.vrm_runtime_state = Some(runtime_state);
            return;
        }

        self.refresh_effective_material_visibility();
    }

    /// 获取第一人称模式是否启用
    pub fn is_first_person_enabled(&self) -> bool {
        self.first_person_enabled
    }

    pub fn set_first_person_presentation(&mut self, active: bool, hide_head: bool) {
        self.set_pz_first_person(active, hide_head, None);
    }

    pub fn set_first_person_head_target(&mut self, hide_head: bool, neck_pitch: f32, bind_yaw: f32, target: Quat) {
        let bind = Quat::from_rotation_y(bind_yaw);
        let neck = bind * Quat::from_rotation_x(neck_pitch) * bind.conjugate();
        let head = target.normalize() * bind.conjugate();
        self.set_pz_first_person(true, hide_head, Some((neck, head)));
    }

    fn set_pz_first_person(&mut self, active: bool, hide_head: bool, target: Option<(Quat, Quat)>) {
        self.set_first_person_mode(false);
        if self.pz_first_person_active == active && self.pz_hide_head == hide_head && self.pz_head_target == target {
            return;
        }
        self.restore_first_person_skinning();
        self.pz_first_person_active = active;
        self.pz_hide_head = hide_head;
        self.pz_head_target = target;
        self.apply_first_person_presentation();
        // CPU vertices are refreshed by the next normal animation tick. Calling
        // update() here would skin its already-skinned input a second time.
    }

    fn restore_first_person_skinning(&mut self) {
        for (index, matrix) in self.pz_original_skinning.drain(..).enumerate() {
            self.bone_manager.set_skinning_matrix(index, matrix);
        }
        self.pz_camera_skinning.clear();
    }

    pub fn camera_skinning_matrices(&self) -> &[Mat4] {
        if self.pz_camera_skinning.is_empty() {
            self.bone_manager.get_skinning_matrices()
        } else {
            &self.pz_camera_skinning
        }
    }

    fn ensure_vrm_skin_lookup(&mut self) -> Arc<super::vrm_mesh::VrmSkinLookup> {
        let weights = &self.weights;
        self.vrm_skin_lookup
            .get_or_insert_with(|| Arc::new(super::vrm_mesh::VrmSkinLookup::build(weights)))
            .clone()
    }

    /// A second view of the evaluated frame, before head collapse. Never ticks
    /// animation/IK/physics or changes the primary view's matrices and vertices.
    /// Layout: all positions (3 floats/vertex), then all normals.
    pub fn copy_character_window_geometry(&self, output: &mut [f32]) -> bool {
        let count = self.vertices.len();
        if output.len() != count * 6 || self.weights.len() != count { return false; }
        let mut effective = vec![0.0; self.morph_manager.morph_count()];
        self.morph_manager.compute_effective_weights_into(&mut effective);
        let has_vertex_morph = effective.iter().copied().enumerate().any(|(index, weight)| {
            weight != 0.0
                && self.morph_manager.get_morph(index).is_some_and(|m| {
                    m.morph_type == crate::morph::MorphType::Vertex && !m.vertex_offsets.is_empty()
                })
        });
        let morphed_positions: Option<Vec<Vec3>> = if has_vertex_morph {
            let mut positions: Vec<Vec3> = self.vertices.iter().map(|v| v.position).collect();
            for (index, weight) in effective.iter().copied().enumerate() {
                if weight == 0.0 { continue; }
                let Some(morph) = self.morph_manager.get_morph(index) else { continue; };
                if morph.morph_type != crate::morph::MorphType::Vertex { continue; }
                for offset in morph.vertex_offsets.iter() {
                    if let Some(position) = positions.get_mut(offset.vertex_index as usize) {
                        *position += offset.offset * weight;
                    }
                }
            }
            Some(positions)
        } else {
            None
        };
        let matrices = self.camera_skinning_matrices();
        let normals = self.morphed_normals();
        let vertices = &self.vertices;
        let weights = &self.weights;
        let mut vrm_palette = Vec::new();
        let vrm_slots = if let Some(ref lookup) = self.vrm_skin_lookup {
            if lookup.has_vrm_weights {
                lookup.prepare_into(matrices, &mut vrm_palette);
                Some(lookup.vertex_slots.as_slice())
            } else {
                None
            }
        } else {
            None
        };
        let vrm_pal_ref = if vrm_palette.is_empty() { None } else { Some(vrm_palette.as_slice()) };
        let morphed_ref = morphed_positions.as_deref();
        let (pos, norm) = output.split_at_mut(count * 3);
        pos.par_chunks_mut(3).zip(norm.par_chunks_mut(3)).enumerate()
            .for_each(|(index, (p, n))| {
                let base_pos = morphed_ref.map_or_else(|| vertices[index].position, |m| m[index]);
                let (position, normal) = compute_vertex_skinning_cached(
                    base_pos,
                    normals.get(index).copied().unwrap_or(vertices[index].normal),
                    &weights[index],
                    index,
                    matrices,
                    vrm_slots,
                    vrm_pal_ref,
                );
                p.copy_from_slice(&position.to_array());
                n.copy_from_slice(&normal.to_array());
            });
        true
    }

    pub fn capture_window_geometry_frame(&mut self) -> WindowGeometryFrame {
        let vrm_skin = self.ensure_vrm_skin_lookup();
        let source = self.window_geometry_source.get_or_insert_with(|| {
            let morphs = (0..self.morph_manager.morph_count()).map(|i| {
                self.morph_manager.get_morph(i).filter(|m| m.morph_type == crate::morph::MorphType::Vertex)
                    .map(|m| m.vertex_offsets.clone())
                    .unwrap_or_default()
            }).collect();
            let normal_morphs=(0..self.morph_manager.morph_count()).map(|i| self.morph_manager.get_morph(i).unwrap().normal_offsets.clone()).collect();
            Arc::new(WindowGeometrySource { vertices: self.vertices.clone(), weights: self.weights.clone(), vrm_skin, morphs, normal_morphs })
        }).clone();
        let mut effective = vec![0.0; self.morph_manager.morph_count()];
        self.morph_manager.compute_effective_weights_into(&mut effective);
        let has_normal_morph = self.is_vrm
            && source.normal_morphs.iter().zip(&effective).any(|(offsets, &w)| w != 0.0 && !offsets.is_empty());
        let mut normals: Vec<Vec3> = if has_normal_morph {
            source.vertices.iter().map(|v| v.normal).collect()
        } else {
            Vec::new()
        };
        if has_normal_morph {
            for (offsets, &w) in source.normal_morphs.iter().zip(&effective) {
                if w != 0.0 {
                    for entry in offsets.iter() {
                        if let Some(dst) = normals.get_mut(entry.vertex_index as usize) {
                            *dst += entry.offset * w;
                        }
                    }
                }
            }
        }
        WindowGeometryFrame { source, matrices: self.camera_skinning_matrices().to_vec(), effective, normals }
    }

    /// Eye-tail anchor from the view-following pose before render-only head scaling.
    pub fn camera_eye_tail_midpoint(&self) -> Vec3 {
        let matrices = self.camera_skinning_matrices();
        let point = |index: usize| -> Option<Vec3> {
            let bone = self.bone_manager.get_bone(index)?;
            Some(matrices.get(index)?.transform_point3(bone.initial_position))
        };
        let mut sum = Vec3::ZERO;
        let mut count = 0;
        for aliases in [["目.L", "左目", "Eye_L", "eye.L", "目L"],
                ["目.R", "右目", "Eye_R", "eye.R", "目R"]] {
            let Some(index) = aliases.iter().find_map(|n| self.bone_manager.find_bone_by_name(n)) else { continue; };
            let Some(start) = point(index) else { continue; };
            let tail = self.bone_manager.children_of(index).first().and_then(|child| point(*child))
                .unwrap_or(start + Vec3::new(0.0, 0.0, -0.05));
            sum += (start + tail) * 0.5;
            count += 1;
        }
        if count > 0 { sum / count as f32 }
        else { self.head_bone_cached.and_then(point).unwrap_or(Vec3::ZERO) }
    }

    // Final overlay: animation pitch filtering, view following, camera capture, neck collapse.
    // Physics/global bone transforms and all non-descendant bones remain untouched.
    fn apply_first_person_presentation(&mut self) {
        if !self.pz_first_person_active { return; }
        self.init_look_bones();
        let Some(head) = self.head_bone_cached else { return; };
        self.pz_original_skinning.extend_from_slice(self.bone_manager.get_skinning_matrices());
        if let Some((neck_rotation, head_rotation)) = self.pz_head_target {
            self.apply_first_person_head_target(head, neck_rotation, head_rotation);
        } else {
            self.apply_first_person_additive_look(head);
        }
        self.pz_camera_skinning.extend_from_slice(self.bone_manager.get_skinning_matrices());
        if self.pz_hide_head {
            let root = self.look_neck_bone_cached.unwrap_or(head);
            let rest = self.bone_manager.get_bone(root).unwrap().initial_position;
            let pivot = self.bone_manager.get_skinning_matrices()[root].transform_point3(rest);
            let collapse = Mat4::from_translation(pivot) * Mat4::from_scale(Vec3::splat(0.0001))
                * Mat4::from_translation(-pivot);
            if self.pz_head_target.is_some() {
                self.transform_head_chain(root, head, collapse);
            } else {
                self.transform_skinning_subtree(root, collapse);
            }
        }
    }

    fn apply_first_person_additive_look(&mut self, head: usize) {
        let roots = self.look_neck_bone_cached.into_iter().chain(Some(head));
        for root in roots {
            let bone = self.bone_manager.get_bone(root).unwrap();
            let global = self.bone_manager.get_skinning_matrices()[root]
                * Mat4::from_translation(bone.initial_position);
            let parent = if bone.parent_index >= 0 {
                let p = bone.parent_index as usize;
                let rest = self.bone_manager.get_bone(p).unwrap().initial_position;
                self.bone_manager.get_skinning_matrices()[p] * Mat4::from_translation(rest)
            } else { Mat4::IDENTITY };
            let (scale, rotation, translation) = (parent.inverse() * global).to_scale_rotation_translation();
            // YXZ keeps heading and roll while removing the local look-up/down component.
            let (yaw, _, roll) = rotation.normalize().to_euler(glam::EulerRot::YXZ);
            let corrected = parent * Mat4::from_scale_rotation_translation(scale,
                Quat::from_euler(glam::EulerRot::YXZ, yaw, 0.0, roll), translation);
            self.transform_skinning_subtree(root, corrected * global.inverse());
        }
        // Keep camera and face together when optional view following is enabled.
        // Animation pitch stays removed; mouse pitch is shared between neck/head.
        let head_pitch = if let Some(neck) = self.look_neck_bone_cached {
            self.rotate_skinning_subtree(neck, Quat::from_rotation_x(self.neck_angle_x));
            self.head_angle_x
        } else { self.head_angle_x + self.neck_angle_x };
        self.rotate_skinning_subtree(head, Quat::from_euler(glam::EulerRot::XYZ,
            head_pitch, self.head_angle_y, self.head_angle_z));
    }

    fn apply_first_person_head_target(&mut self, head: usize, neck_rotation: Quat, head_rotation: Quat) {
        if let Some(neck) = self.look_neck_bone_cached {
            let bone = self.bone_manager.get_bone(neck).unwrap();
            let global = self.bone_manager.get_skinning_matrices()[neck] * Mat4::from_translation(bone.initial_position);
            let parent = self.bone_manager.get_bone(bone.parent_index as usize).map_or(Mat4::IDENTITY, |parent| {
                self.bone_manager.get_skinning_matrices()[bone.parent_index as usize] * Mat4::from_translation(parent.initial_position)
            });
            let (scale, _, position) = (parent.inverse() * global).to_scale_rotation_translation();
            let corrected = parent * Mat4::from_scale_rotation_translation(scale, neck_rotation, position);
            self.transform_head_chain(neck, head, corrected * global.inverse());
        }
        let rest = self.bone_manager.get_bone(head).unwrap().initial_position;
        let global = self.bone_manager.get_skinning_matrices()[head] * Mat4::from_translation(rest);
        let (scale, _, position) = global.to_scale_rotation_translation();
        let corrected = Mat4::from_scale_rotation_translation(scale, head_rotation, position);
        self.transform_skinning_subtree(head, corrected * global.inverse());
    }

    /// Neck side branches may contain the clavicles. Only move the head subtree
    /// and its direct chain back to the neck, preserving the solved arm pose.
    fn transform_head_chain(&mut self, neck: usize, head: usize, delta: Mat4) {
        self.transform_skinning_subtree(head, delta);
        let mut current = head;
        while current != neck {
            current = self.bone_manager.get_bone(current).unwrap().parent_index as usize;
            let matrix = self.bone_manager.get_skinning_matrices()[current];
            self.bone_manager.set_skinning_matrix(current, delta * matrix);
        }
    }

    fn transform_skinning_subtree(&mut self, root: usize, delta: Mat4) {
        for index in self.bone_manager.collect_descendants(root) {
            let matrix = self.bone_manager.get_skinning_matrices()[index];
            self.bone_manager.set_skinning_matrix(index, delta * matrix);
        }
    }

    fn rotate_skinning_subtree(&mut self, root: usize, rotation: Quat) {
        let rest = self.bone_manager.get_bone(root).unwrap().initial_position;
        let global = self.bone_manager.get_skinning_matrices()[root] * Mat4::from_translation(rest);
        self.transform_skinning_subtree(root, global * Mat4::from_quat(rotation) * global.inverse());
    }

    /// 获取头部骨骼的初始 Y 坐标（静态休息姿势，用于相机高度）
    /// 返回值为模型局部空间的 Y 坐标
    pub fn get_head_bone_rest_position_y(&mut self) -> f32 {
        // 确保头部检测已初始化
        if !self.head_detection_initialized {
            self.init_head_detection();
        }

        match self.head_bone_index {
            Some(idx) => {
                if let Some(bone) = self.bone_manager.get_bone(idx) {
                    bone.initial_position.y
                } else {
                    0.0
                }
            }
            None => 0.0,
        }
    }

    /// 获取眼睛骨骼的当前动画位置（模型局部空间）
    /// 每帧调用，返回经过动画/物理更新后的实时位置 [x, y, z]
    /// 用于第一人称模式下的相机跟踪
    pub fn get_eye_bone_animated_position(&mut self) -> Vec3 {
        if !self.head_detection_initialized {
            self.init_head_detection();
        }

        // 优先使用左右眼中点
        if let Some((left, right)) = self.eye_bone_pair {
            let left_pos = self
                .bone_manager
                .get_bone(left)
                .map(|b| b.position())
                .unwrap_or(Vec3::ZERO);
            let right_pos = self
                .bone_manager
                .get_bone(right)
                .map(|b| b.position())
                .unwrap_or(Vec3::ZERO);
            return (left_pos + right_pos) * 0.5;
        }

        // 单一眼睛骨骼
        if let Some(idx) = self.eye_bone_index {
            return self
                .bone_manager
                .get_bone(idx)
                .map(|b| b.position())
                .unwrap_or(Vec3::ZERO);
        }

        Vec3::ZERO
    }

    pub fn current_head_rotation(&mut self) -> Quat {
        if !self.head_detection_initialized {
            self.init_head_detection();
        }

        self.head_bone_index
            .map(|index| Quat::from_mat4(&self.bone_manager.get_global_transform(index)))
            .map(|rotation| {
                if rotation.length_squared() > 1e-6 {
                    rotation.normalize()
                } else {
                    Quat::IDENTITY
                }
            })
            .unwrap_or(Quat::IDENTITY)
    }

    /// 初始化动画状态
    pub fn initialize_animation(&mut self) {
        self.bone_manager.reset_all_transforms();
        self.morph_manager.reset_all_weights();
    }

    /// 开始动画帧
    pub fn begin_animation(&mut self) {
        self.restore_first_person_skinning();
        self.bone_manager.begin_update();
    }

    /// 结束动画帧
    pub fn end_animation(&mut self) {
        self.bone_manager.end_update();
    }

    /// Accept only a unique top-level root governing the complete rig.
    /// Names are irrelevant; disconnected rigs/cycles are deliberately excluded.
    pub fn set_pz_root_morph_placement(&mut self, enabled: bool) -> bool {
        self.pz_root_morph_root = None;
        self.pz_root_morph_height = 0.0;
        if !enabled { return false; }
        let count = self.bone_manager.bone_count();
        let roots: Vec<_> = (0..count).filter(|&i|
            self.bone_manager.get_bone(i).unwrap().parent_index < 0).collect();
        if roots.len() != 1 { return false; }
        let root = roots[0];
        let bone = self.bone_manager.get_bone(root).unwrap();
        if bone.append_config.is_some() || bone.ik_config.is_some()
            || bone.rest_rotation.dot(Quat::IDENTITY).abs() < 1.0 - 1e-6 { return false; }
        for i in 0..count {
            let link = self.bone_manager.get_bone(i).unwrap();
            if link.is_append_translate() && link.append_config.as_ref().is_some_and(|a|
                a.parent == root as i32 && a.rate != 0.0) { return false; }
            let mut at = i;
            let mut reached = false;
            for _ in 0..=count {
                if at == root { reached = true; break; }
                let parent = self.bone_manager.get_bone(at).unwrap().parent_index;
                if parent < 0 || parent as usize >= count { break; }
                at = parent as usize;
            }
            if !reached { return false; }
        }
        self.pz_root_morph_root = Some(root);
        true
    }

    pub fn predict_pz_root_morph_height(&self, weights: &[f32]) -> f32 {
        self.pz_root_morph_root.map_or(0.0, |root|
            self.morph_manager.root_vertical_offset(root, Some(weights)))
    }

    fn apply_vrc_fx_morph_weights(&mut self) {
        let Some(ref mut fx) = self.vrc_fx_pose else {
            return;
        };
        let overrides = fx.morph_overrides();
        for &(morph_idx, weight) in overrides {
            // begin_animation() + pz_manual_morphs already establish the frame baseline (0.0 for
            // untouched morphs, non-zero for active VRC expression morphOps / manual sliders / VMD).
            // Never let a 0.0 FX BlendTree morph override clobber an active facial expression.
            if weight > 1e-5 {
                let current = self.morph_manager.get_morph_weight(morph_idx);
                if weight > current {
                    self.morph_manager.set_morph_weight(morph_idx, weight);
                }
            }
        }
    }

    /// 更新 Morph 动画
    pub fn update_morph_animation(&mut self) {
        self.apply_vrc_fx_morph_weights();
        if let Some(ref rt) = self.vrc_action_runtime {
            if rt.is_active() {
                rt.evaluate_morphs(&mut self.morph_manager);
            }
        }
        // 先将 update_positions 重置为原始顶点位置（因为 apply_morphs 是累加操作）
        for (i, vertex) in self.vertices.iter().enumerate() {
            if i < self.update_positions.len() {
                self.update_positions[i] = vertex.position;
            }
        }
        // 应用所有 Morph 变形（顶点/骨骼/材质/UV/Group）
        self.pz_root_morph_height = self.pz_root_morph_root.map_or(0.0, |root|
            self.morph_manager.root_vertical_offset(root, None));
        self.morph_manager
            .apply_morphs(&mut self.bone_manager, &mut self.update_positions);
        if let Some(root) = self.pz_root_morph_root {
            // Remove only the Morph contribution. PZ/VMD root motion survives.
            self.bone_manager.get_bone_mut(root).unwrap().animation_translate.y -= self.pz_root_morph_height;
        }

        // 将 UV Morph 偏移应用到 UV 缓冲区
        let uv_deltas = self.morph_manager.get_uv_morph_deltas();
        if !uv_deltas.is_empty() {
            for (i, vertex) in self.vertices.iter().enumerate() {
                if i < self.update_uvs.len() && i < uv_deltas.len() {
                    self.update_uvs[i] = vertex.uv + uv_deltas[i];
                }
            }
        }
    }

    /// GPU 蒙皮/Morph 模式下的轻量 Morph 更新：跳过顶点/UV 的 CPU 遍历，仅更新骨骼/材质 Morph 与有效权重缓存
    pub fn update_morph_animation_gpu(&mut self) {
        self.apply_vrc_fx_morph_weights();
        if let Some(ref rt) = self.vrc_action_runtime {
            if rt.is_active() {
                rt.evaluate_morphs(&mut self.morph_manager);
            }
        }
        self.compute_and_cache_effective_weights();
        self.pz_root_morph_height = self.pz_root_morph_root.map_or(0.0, |root| {
            self.morph_manager
                .root_vertical_offset(root, Some(&self.effective_weights_buf))
        });
        let effective = std::mem::take(&mut self.effective_weights_buf);
        self.morph_manager
            .apply_non_vertex_morphs(&mut self.bone_manager, &effective);
        self.effective_weights_buf = effective;
        if let Some(root) = self.pz_root_morph_root {
            if let Some(bone) = self.bone_manager.get_bone_mut(root) {
                bone.animation_translate.y -= self.pz_root_morph_height;
            }
        }
    }

    /// 构建或返回共享的统一 GPU 蒙皮 + CSR 稀疏 Morph 缓存
    pub fn ensure_gpu_skin_cache(&mut self) -> Arc<super::gpu_skin::GpuSkinCache> {
        let vertices = &self.vertices;
        let weights = &self.weights;
        let bone_count = self.bone_manager.bone_count();
        let morph_manager = &self.morph_manager;
        let is_vrm = self.is_vrm;
        self.pz_gpu_skin_cache
            .get_or_insert_with(|| {
                Arc::new(super::gpu_skin::GpuSkinCache::build(
                    vertices,
                    weights,
                    bone_count,
                    morph_manager,
                    is_vrm,
                ))
            })
            .clone()
    }

    /// 导出当帧紧凑 GPU Morph 有效权重（长度 = `cache.gpu_morph_count()`）
    pub fn copy_pz_gpu_morph_weights(&mut self, out: &mut [f32]) -> usize {
        let cache = self.ensure_gpu_skin_cache();
        let count = cache.gpu_morph_count();
        if count == 0 || out.len() < count {
            return 0;
        }
        if self.effective_weights_buf.len() != self.morph_manager.morph_count() {
            self.compute_and_cache_effective_weights();
        }
        for (dst_idx, &morph_idx) in cache.gpu_morph_indices.iter().enumerate() {
            out[dst_idx] = self
                .effective_weights_buf
                .get(morph_idx)
                .copied()
                .unwrap_or(0.0);
        }
        count
    }

    /// 导出当帧 X 镜像统一调色板（每槽 6 vec4：3x4 位置 + 3x3 逆转置法线）及可选保守包围盒
    pub fn copy_pz_gpu_skin_palette(
        &mut self,
        camera_uncollapsed: bool,
        out: &mut [f32],
        bounds_out: Option<&mut [f32; 6]>,
    ) -> usize {
        let cache = self.ensure_gpu_skin_cache();
        let slots = cache.palette_slot_count();
        let needed = slots * super::gpu_skin::GPU_PALETTE_FLOATS_PER_SLOT;
        if slots == 0 || out.len() < needed {
            return 0;
        }
        let matrices = if camera_uncollapsed {
            self.camera_skinning_matrices()
        } else {
            self.bone_manager.get_skinning_matrices()
        };
        cache.pack_palette_mirrored(matrices, &mut out[..needed], bounds_out);
        slots
    }

    /// 更新 VRChat FX / Modular Avatar 运行时参数（供滑条、2D Puppet、姿态开关实时驱动骨骼 BlendTree）
    pub fn set_vrc_parameters(&mut self, updates: &[(String, f32)]) {
        if let Some(ref mut fx) = self.vrc_fx_pose {
            fx.set_parameters(updates);
        }
    }

    /// 触发或停止 VRChat Action Layer 动作序列
    pub fn set_vrc_action(&mut self, action_id: &str, graceful: bool) {
        if let Some(ref mut rt) = self.vrc_action_runtime {
            rt.set_action(action_id, graceful);
        }
    }

    /// 锁定 VRChat Action Layer 动作的指定阶段与时间点（用于假人模特时间轴拖动/定格/循环/烘焙）
    pub fn set_vrc_action_stage_time(&mut self, action_id: &str, stage: &str, time_sec: f32) {
        if let Some(ref mut rt) = self.vrc_action_runtime {
            rt.set_action_stage_time(action_id, stage, time_sec);
        }
    }

    /// 查询 VRChat Action Layer 动作是否处于活跃状态（含 Entering/Looping/Exiting）
    pub fn is_vrc_action_active(&self) -> bool {
        self.vrc_action_runtime
            .as_ref()
            .is_some_and(|rt| rt.is_active())
    }

    fn apply_vrc_fx_bone_poses(&mut self) {
        let Some(ref mut fx) = self.vrc_fx_pose else {
            return;
        };
        let action_driven: &[usize] = self
            .vrc_action_runtime
            .as_ref()
            .map(|rt| rt.active_animated_bone_indices())
            .unwrap_or(&[]);
        let overrides = fx.overrides();
        for &(bone_idx, rot_opt, scale_opt) in overrides {
            if let Some(bone) = self.bone_manager.get_bone_mut(bone_idx) {
                if let Some(rot) = rot_opt {
                    if !action_driven.contains(&bone_idx) {
                        bone.animation_rotate = bone.animation_rotate * rot;
                    }
                }
                if let Some(scale) = scale_opt {
                    bone.animation_scale *= scale;
                }
            }
        }
    }

    /// 更新骨骼动画（物理前/后）
    pub fn update_node_animation(&mut self, after_physics: bool) {
        if !after_physics {
            self.apply_vrc_fx_bone_poses();
        }
        self.bone_manager.update_transforms(after_physics);
    }

    fn morphed_normals(&self) -> Vec<Vec3> {
        if !self.is_vrm { return Vec::new(); }
        let mut effective = vec![0.0; self.morph_manager.morph_count()];
        self.morph_manager.compute_effective_weights_into(&mut effective);
        let has_normal_morph = effective.iter().enumerate().any(|(i, &w)| {
            w != 0.0 && self.morph_manager.get_morph(i).is_some_and(|m| !m.normal_offsets.is_empty())
        });
        if !has_normal_morph { return Vec::new(); }
        let mut normals: Vec<_> = self.vertices.iter().map(|v| v.normal).collect();
        for (i, w) in effective.into_iter().enumerate() {
            if w == 0.0 { continue; }
            for o in self.morph_manager.get_morph(i).unwrap().normal_offsets.iter() {
                if let Some(dst) = normals.get_mut(o.vertex_index as usize) {
                    *dst += o.offset * w;
                }
            }
        }
        normals
    }
    /// 更新顶点（蒙皮计算）- 使用 rayon 并行加速
    pub fn update(&mut self) {
        let morph_normals=self.morphed_normals();
        let vrm_lookup = self.ensure_vrm_skin_lookup();
        let bone_matrices = self.bone_manager.get_skinning_matrices();
        vrm_lookup.prepare_into(bone_matrices, &mut self.vrm_skin_palette_buf);
        let vertex_count = self.vertices.len();
        let raw_len = vertex_count * 3;

        if self.update_positions_raw.len() != raw_len {
            self.update_positions_raw.resize(raw_len, 0.0);
        }
        if self.update_normals_raw.len() != raw_len {
            self.update_normals_raw.resize(raw_len, 0.0);
        }
        if self.update_uvs_raw.len() != self.update_uvs.len() * 2 {
            self.update_uvs_raw.resize(self.update_uvs.len() * 2, 0.0);
        }

        // UV 拷贝（并行）
        self.update_uvs_raw
            .par_chunks_mut(2)
            .zip(self.update_uvs.par_iter())
            .for_each(|(chunk, uv)| {
                chunk[0] = uv.x;
                chunk[1] = uv.y;
            });

        // 并行蒙皮计算
        let weights = &self.weights;
        let vertices = &self.vertices;
        let vrm_slots = if vrm_lookup.has_vrm_weights {
            Some(vrm_lookup.vertex_slots.as_slice())
        } else {
            None
        };
        let vrm_pal = if self.vrm_skin_palette_buf.is_empty() {
            None
        } else {
            Some(self.vrm_skin_palette_buf.as_slice())
        };

        // 将输出切片分块，每个顶点对应 3 个 f32
        let pos_raw = &mut self.update_positions_raw;
        let norm_raw = &mut self.update_normals_raw;
        let positions = &mut self.update_positions;
        let normals = &mut self.update_normals;

        // 并行计算所有顶点（使用已应用 Morph 的 update_positions）
        positions
            .par_iter_mut()
            .zip(normals.par_iter_mut())
            .zip(pos_raw.par_chunks_mut(3))
            .zip(norm_raw.par_chunks_mut(3))
            .zip(vertices.par_iter().enumerate())
            .zip(weights.par_iter())
            .for_each(
                |(((((pos_out, norm_out), pos_chunk), norm_chunk), (i,vertex)), weight)| {
                    // 使用 pos_out（即 update_positions，已应用 Morph）作为蒙皮输入
                    let morph_position = *pos_out;
                    let (pos, norm) = compute_vertex_skinning_cached(
                        morph_position, // 使用已应用 Morph 的位置
                        morph_normals.get(i).copied().unwrap_or(vertex.normal),
                        weight,
                        i,
                        bone_matrices,
                        vrm_slots,
                        vrm_pal,
                    );

                    *pos_out = pos;
                    *norm_out = norm;

                    pos_chunk[0] = pos.x;
                    pos_chunk[1] = pos.y;
                    pos_chunk[2] = pos.z;
                    norm_chunk[0] = norm.x;
                    norm_chunk[1] = norm.y;
                    norm_chunk[2] = norm.z;
                },
            );

        // 调试日志（只在首次执行）
        if !self.debug_logged {
            self.debug_logged = true;
            log::info!(
                "MMD Debug: vertex_count={}, pos_raw_len={}, uv_raw_len={} (rayon并行蒙皮)",
                vertex_count,
                self.update_positions_raw.len(),
                self.update_uvs_raw.len(),
            );
        }
    }

    /// 完整动画更新流程
    pub fn update_all_animation(&mut self, vmd: Option<&VmdAnimation>, frame: f32, _elapsed: f32) {
        self.begin_animation();

        if let Some(animation) = vmd {
            animation.evaluate(frame, &mut self.bone_manager, &mut self.morph_manager);
        }

        // 应用头部旋转
        self.apply_head_rotation();

        self.update_morph_animation();
        self.update_node_animation(false);
        self.update_node_animation(true);

        self.end_animation();
        self.apply_first_person_presentation();
        self.update();
    }

    /// 设置指定层的动画（新版多动画层接口）
    pub fn set_layer_animation(&mut self, layer_id: usize, animation: Option<Arc<VmdAnimation>>) {
        // 如果这是第一个层且设置了动画，先评估第一帧
        // 避免骨骼瞬间回到 T-pose 导致物理系统异常
        if layer_id == 0 {
            if let Some(ref anim) = animation {
                self.initialize_animation();
                anim.evaluate(0.0, &mut self.bone_manager, &mut self.morph_manager);
                self.begin_animation();
                self.update_node_animation(false);
                self.update_node_animation(true);
                self.end_animation();
            }
        }

        self.animation_layer_manager
            .set_layer_animation(layer_id, animation);
    }

    /// 播放指定层的动画
    pub fn play_layer(&mut self, layer_id: usize) {
        self.animation_layer_manager.play_layer(layer_id);
    }

    /// 停止指定层的动画
    pub fn stop_layer(&mut self, layer_id: usize) {
        self.animation_layer_manager.stop_layer(layer_id);
    }

    /// 暂停指定层的动画
    pub fn pause_layer(&mut self, layer_id: usize) {
        self.animation_layer_manager.pause_layer(layer_id);
    }

    /// 恢复指定层的动画
    pub fn resume_layer(&mut self, layer_id: usize) {
        self.animation_layer_manager.resume_layer(layer_id);
    }

    /// 设置层权重
    pub fn set_layer_weight(&mut self, layer_id: usize, weight: f32) {
        self.animation_layer_manager
            .set_layer_weight(layer_id, weight);
    }

    /// 设置层播放速度
    pub fn set_layer_speed(&mut self, layer_id: usize, speed: f32) {
        self.animation_layer_manager
            .set_layer_speed(layer_id, speed);
    }

    /// 设置层是否循环播放
    pub fn set_layer_loop(&mut self, layer_id: usize, loop_play: bool) {
        self.animation_layer_manager
            .set_layer_loop(layer_id, loop_play);
    }

    /// 跳转到指定帧
    pub fn seek_layer(&mut self, layer_id: usize, frame: f32) {
        self.animation_layer_manager.seek_layer(layer_id, frame);
    }

    /// 设置层淡入淡出时间
    pub fn set_layer_fade_times(&mut self, layer_id: usize, fade_in: f32, fade_out: f32) {
        self.animation_layer_manager
            .set_layer_fade_times(layer_id, fade_in, fade_out);
    }

    /// 带过渡地切换层动画（矩阵插值过渡）
    ///
    /// 从当前骨骼姿态平滑过渡到新动画的第一帧，避免动作切换时的突兀感。
    ///
    /// # 参数
    /// - `layer_id`: 层 ID
    /// - `animation`: 新动画
    /// - `transition_time`: 过渡时间（秒），推荐 0.2 ~ 0.5 秒
    pub fn transition_layer_to(
        &mut self,
        layer_id: usize,
        animation: Option<Arc<VmdAnimation>>,
        transition_time: f32,
    ) {
        if transition_time > 0.0 {
            self.transition_matrices = if self.pz_original_skinning.is_empty() {
                self.bone_manager.get_skinning_matrices().to_vec()
            } else { self.pz_original_skinning.clone() };
            self.transition_duration = transition_time;
            self.transition_progress = 0.0;
            self.is_transitioning = true;
        }

        self.animation_layer_manager
            .set_layer_animation(layer_id, animation);
        self.animation_layer_manager.play_layer(layer_id);
    }

    /// 获取指定层的最大帧数
    pub fn get_layer_max_frame(&self, layer_id: usize) -> u32 {
        self.animation_layer_manager
            .get_layer(layer_id)
            .map(|l| l.max_frame())
            .unwrap_or(0)
    }

    /// 检测层动画是否播放完毕
    pub fn is_layer_finished(&self, layer_id: usize) -> bool {
        self.animation_layer_manager.is_layer_finished(layer_id)
    }

    /// 按根骨骼名设置层的骨骼遮罩（仅影响该骨骼及其子孙）
    pub fn set_layer_bone_mask_by_name(
        &mut self,
        layer_id: usize,
        root_bone_name: Option<&str>,
    ) -> bool {
        let mask = match root_bone_name {
            Some(name) => {
                if let Some(idx) = self.bone_manager.find_bone_by_name(name) {
                    Some(self.bone_manager.collect_descendants(idx))
                } else {
                    return false;
                }
            }
            None => None,
        };
        if let Some(layer) = self.animation_layer_manager.get_layer_mut(layer_id) {
            layer.set_bone_mask(mask);
            true
        } else {
            false
        }
    }

    /// 按根骨骼名设置层的骨骼排除集（该骨骼及其子孙不受动画影响）
    pub fn set_layer_bone_exclude_by_name(
        &mut self,
        layer_id: usize,
        root_bone_name: Option<&str>,
    ) -> bool {
        let exclude = match root_bone_name {
            Some(name) => {
                if let Some(idx) = self.bone_manager.find_bone_by_name(name) {
                    Some(self.bone_manager.collect_descendants(idx))
                } else {
                    return false;
                }
            }
            None => None,
        };
        if let Some(layer) = self.animation_layer_manager.get_layer_mut(layer_id) {
            layer.set_bone_exclude(exclude);
            true
        } else {
            false
        }
    }

    /// 获取所有活跃层中的最大帧数
    pub fn get_max_frame(&self) -> u32 {
        (0..self.animation_layer_manager.layer_count())
            .map(|i| self.get_layer_max_frame(i))
            .max()
            .unwrap_or(0)
    }

    /// 更新动画（每帧调用）- 多动画层版本（CPU蒙皮模式）
    #[allow(unreachable_code)]
    pub fn tick_animation(&mut self, elapsed: f32) {
        self.tick_animation_internal(elapsed, true);
        return;
        // 更新所有动画层
        self.animation_layer_manager.update(elapsed);

        // 执行动画更新
        self.begin_animation();

        // 评估所有层并混合结果
        self.animation_layer_manager
            .evaluate_normalized(&mut self.bone_manager, &mut self.morph_manager);

        // 应用 VPD 骨骼姿势覆盖（在动画评估后）
        self.apply_vpd_bone_overrides();

        // 自动眨眼
        self.update_auto_blink(elapsed);

        // VR 模式下跳过普通头部旋转，由 VR IK 接管
        if !self.vr_enabled {
            self.apply_head_rotation();
        }
        self.update_morph_animation();

        // 骨骼更新（物理前）— 先计算当前帧全局变换
        self.update_node_animation(false);

        // VR IK 求解（在全局变换计算之后，确保用当前帧的骨骼位置）
        if self.vr_enabled {
            let strength = self.vr_ik_strength;
            if let Some(frame) = self.vr_tracking_frame {
                self.vr_debug_state = self.vr_ik_solver.solve_tracking_frame(
                    &mut self.bone_manager,
                    &frame,
                    strength,
                );
            } else {
                let tracking = self.vr_tracking_data;
                self.vr_ik_solver
                    .solve(&mut self.bone_manager, &tracking, strength);
                self.vr_debug_state = VrDebugState::default();
            }
        }

        // 物理更新
        self.update_physics(elapsed);

        // 骨骼更新（物理后）
        self.update_node_animation(true);

        // 清除物理骨骼保护（允许下一帧重新计算）
        self.end_physics_update();

        self.end_animation();

        // 应用矩阵插值过渡
        self.apply_transition_blend(elapsed);

        self.update();
    }

    /// 应用矩阵插值过渡
    fn apply_transition_blend(&mut self, elapsed: f32) {
        if !self.is_transitioning {
            return;
        }

        // 检查过渡矩阵是否有效
        if self.transition_matrices.is_empty() {
            self.is_transitioning = false;
            return;
        }

        // 除零保护：duration <= 0 时直接结束过渡
        if self.transition_duration <= 0.0 {
            self.is_transitioning = false;
            self.transition_matrices.clear();
            return;
        }

        // 更新过渡进度
        self.transition_progress += elapsed / self.transition_duration;

        if self.transition_progress >= 1.0 {
            // 过渡完成，不再修改矩阵
            self.transition_progress = 1.0;
            self.is_transitioning = false;
            self.transition_matrices.clear();
            return;
        }

        // 平滑过渡曲线 (smoothstep)
        let t = self.transition_progress;
        let smooth_t = t * t * (3.0 - 2.0 * t);

        // 先复制当前蒙皮矩阵（避免借用冲突）
        let new_matrices: Vec<Mat4> = self.bone_manager.get_skinning_matrices().to_vec();
        let bone_count = self.transition_matrices.len().min(new_matrices.len());

        for i in 0..bone_count {
            let old_mat = self.transition_matrices[i];
            let new_mat = new_matrices[i];

            // 简单的矩阵线性插值（LERP），避免分解失败导致的拉扯
            // 对于蒙皮矩阵，直接插值通常比分解更稳定
            let blended_mat = Self::lerp_matrix(old_mat, new_mat, smooth_t);
            self.bone_manager.set_skinning_matrix(i, blended_mat);
        }
    }

    /// 矩阵线性插值
    fn lerp_matrix(a: Mat4, b: Mat4, t: f32) -> Mat4 {
        // 分量线性插值
        let cols_a = a.to_cols_array();
        let cols_b = b.to_cols_array();
        let mut result = [0.0f32; 16];
        for i in 0..16 {
            result[i] = cols_a[i] * (1.0 - t) + cols_b[i] * t;
        }
        Mat4::from_cols_array(&result)
    }

    /// 设置头部角度
    pub fn set_head_angle(&mut self, x: f32, y: f32, z: f32) {
        self.set_look_angles(0.0, x, y, z);
    }

    /// Independent first-person neck/head pitch; existing head-only API resets it.
    pub fn set_neck_head_angle(&mut self, neck_pitch: f32, head_pitch: f32, head_yaw: f32) {
        self.set_look_angles(neck_pitch, head_pitch, head_yaw, 0.0);
    }

    fn set_look_angles(&mut self, neck: f32, pitch: f32, yaw: f32, roll: f32) {
        let changed = self.neck_angle_x != neck || self.head_angle_x != pitch
            || self.head_angle_y != yaw || self.head_angle_z != roll;
        self.neck_angle_x = neck;
        self.head_angle_x = pitch;
        self.head_angle_y = yaw;
        self.head_angle_z = roll;
        if changed && self.pz_first_person_active && self.pz_head_target.is_none() {
            // Camera is queried immediately on the game thread, before the next
            // normal animation tick. Refresh both poses without ticking physics.
            self.restore_first_person_skinning();
            self.apply_first_person_presentation();
        }
    }

    fn init_look_bones(&mut self) {
        // 延迟搜索 + 缓存头部骨骼索引（只搜索一次）
        if !self.head_bone_searched {
            self.head_bone_searched = true;
            let head_names = ["頭", "head", "Head", "あたま"];
            for name in &head_names {
                if let Some(idx) = self.bone_manager.find_bone_by_name(name) {
                    self.head_bone_cached = Some(idx);
                    break;
                }
            }
            // Only use a neck that actually parents the head (helpers allowed).
            // A missing/unrelated neck falls back to the full pitch on the head.
            let neck = ["首", "neck", "Neck"].iter()
                .find_map(|name| self.bone_manager.find_bone_by_name(name));
            let mut parent = self.head_bone_cached
                .and_then(|index| self.bone_manager.get_bone(index))
                .map(|bone| bone.parent_index).unwrap_or(-1);
            for _ in 0..self.bone_manager.bone_count() {
                if parent < 0 { break; }
                let index = parent as usize;
                if Some(index) == neck {
                    self.look_neck_bone_cached = neck;
                    break;
                }
                parent = self.bone_manager.get_bone(index)
                    .map(|bone| bone.parent_index).unwrap_or(-1);
            }
        }

    }

    /// 应用头部旋转到骨骼
    fn apply_head_rotation(&mut self) {
        self.init_look_bones();
        if self.pz_first_person_active {
            // PZ view pitch/yaw is applied by the final render/camera overlay.
            self.apply_eye_rotation();
            return;
        }
        if let Some(bone_idx) = self.head_bone_cached {
            let head_pitch = if let Some(neck_idx) = self.look_neck_bone_cached {
                self.bone_manager.add_bone_rotation(neck_idx,
                    Quat::from_rotation_x(self.neck_angle_x));
                self.head_angle_x
            } else {
                self.head_angle_x + self.neck_angle_x
            };
            let rotation = glam::Quat::from_euler(
                glam::EulerRot::XYZ,
                head_pitch,
                self.head_angle_y,
                self.head_angle_z,
            );
            self.bone_manager.add_bone_rotation(bone_idx, rotation);
        }

        // 应用眼球追踪
        self.apply_eye_rotation();
    }

    /// 设置眼球追踪角度（会自动限制在最大角度内）
    pub fn set_eye_angle(&mut self, x: f32, y: f32) {
        // 限制在最大角度范围内
        self.eye_angle_x = x.clamp(-self.eye_max_angle, self.eye_max_angle);
        self.eye_angle_y = y.clamp(-self.eye_max_angle, self.eye_max_angle);
    }

    /// 设置眼球最大转动角度（弧度）
    pub fn set_eye_max_angle(&mut self, max_angle: f32) {
        self.eye_max_angle = max_angle.clamp(0.1, 1.0); // 约 5.7° - 57°
    }

    /// 启用/禁用眼球追踪
    pub fn set_eye_tracking_enabled(&mut self, enabled: bool) {
        self.eye_tracking_enabled = enabled;
        if enabled && self.eye_bone_left.is_none() {
            // 首次启用时查找眼睛骨骼
            self.find_eye_bones();
        }
    }

    /// 获取眼球追踪是否启用
    pub fn is_eye_tracking_enabled(&self) -> bool {
        self.eye_tracking_enabled
    }

    /// 查找眼睛骨骼并缓存索引
    fn find_eye_bones(&mut self) {
        // 扩展的眼睛骨骼名称列表
        let left_eye_names = [
            "左目", "eye_L", "Eye_L", "LeftEye", "left_eye", "Left_Eye", "eyeL", "EyeL", "左眼",
            "L_Eye", "eye.L", "Eye.L",
        ];
        let right_eye_names = [
            "右目",
            "eye_R",
            "Eye_R",
            "RightEye",
            "right_eye",
            "Right_Eye",
            "eyeR",
            "EyeR",
            "右眼",
            "R_Eye",
            "eye.R",
            "Eye.R",
        ];

        // 查找左眼
        self.eye_bone_left = None;
        for name in &left_eye_names {
            if let Some(idx) = self.bone_manager.find_bone_by_name(name) {
                self.eye_bone_left = Some(idx);
                break;
            }
        }

        // 查找右眼
        self.eye_bone_right = None;
        for name in &right_eye_names {
            if let Some(idx) = self.bone_manager.find_bone_by_name(name) {
                self.eye_bone_right = Some(idx);
                break;
            }
        }
    }

    /// 应用眼球旋转到骨骼（左目、右目）
    fn apply_eye_rotation(&mut self) {
        if !self.eye_tracking_enabled {
            return;
        }

        // 使用缓存的骨骼索引
        let left_idx = self.eye_bone_left;
        let right_idx = self.eye_bone_right;

        if left_idx.is_none() && right_idx.is_none() {
            return;
        }

        // 眼球旋转（上下左右看）
        // 直接使用眼球追踪角度覆盖动画旋转，确保实时响应
        let rotation =
            glam::Quat::from_euler(glam::EulerRot::XYZ, self.eye_angle_x, self.eye_angle_y, 0.0);

        // 在动画旋转基础上叠加眼球追踪旋转
        if let Some(idx) = left_idx {
            self.bone_manager.add_bone_rotation(idx, rotation);
        }

        // 应用到右眼
        if let Some(idx) = right_idx {
            self.bone_manager.add_bone_rotation(idx, rotation);
        }
    }

    // ========== 自动眨眼 ==========

    /// 启用/禁用自动眨眼
    pub fn set_auto_blink_enabled(&mut self, enabled: bool) {
        self.auto_blink_enabled = enabled;
        if enabled {
            // 初始化眨眼 Morph 索引缓存
            self.find_blink_morph();
            // 随机初始计时器，避免所有模型同时眨眼
            self.blink_timer = rand_float() * self.blink_interval;
        }
    }

    /// 获取自动眨眼是否启用
    pub fn is_auto_blink_enabled(&self) -> bool {
        self.auto_blink_enabled
    }

    /// 设置眨眼参数
    pub fn set_blink_params(&mut self, interval: f32, duration: f32) {
        self.blink_interval = interval.max(0.5); // 最小 0.5 秒间隔
        self.blink_duration = duration.clamp(0.05, 0.5); // 0.05-0.5 秒
    }

    /// 查找眨眼 Morph 索引
    fn find_blink_morph(&mut self) {
        // 常见眨眼 Morph 名称
        let blink_names = [
            "まばたき",
            "眨眼",
            "blink",
            "Blink",
            "まばたき両目",
            "ウィンク",
            "wink",
        ];

        for name in &blink_names {
            if let Some(idx) = self.morph_manager.find_morph_by_name(name) {
                self.blink_morph_index = Some(idx);
                return;
            }
        }
        self.blink_morph_index = None;
    }

    /// 更新自动眨眼（每帧调用）
    /// 返回是否需要同步 GPU Morph 权重
    fn update_auto_blink(&mut self, delta_time: f32) -> bool {
        if !self.auto_blink_enabled {
            return false;
        }

        let morph_idx = match self.blink_morph_index {
            Some(idx) => idx,
            None => return false,
        };

        let mut needs_sync = false;

        if self.is_blinking {
            // 正在眨眼，更新进度
            self.blink_phase += delta_time / self.blink_duration;

            if self.blink_phase >= 1.0 {
                // 眨眼结束
                self.is_blinking = false;
                self.blink_phase = 0.0;
                self.morph_manager.set_morph_weight(morph_idx, 0.0);
                // 添加随机变化到下次眨眼间隔
                self.blink_timer = self.blink_interval * (0.7 + rand_float() * 0.6);
                needs_sync = true;
            } else {
                // 计算眨眼权重：0 -> 1 -> 0 (使用 sin 曲线)
                let weight = (self.blink_phase * std::f32::consts::PI).sin();
                self.morph_manager.set_morph_weight(morph_idx, weight);
                needs_sync = true;
            }
        } else {
            // 等待下次眨眼
            self.blink_timer -= delta_time;

            if self.blink_timer <= 0.0 {
                // 开始眨眼
                self.is_blinking = true;
                self.blink_phase = 0.0;
            }
        }

        needs_sync
    }

    /// 设置模型全局变换
    pub fn set_model_transform(&mut self, transform: Mat4) {
        self.model_transform = transform;
    }

    pub fn set_pz_vehicle_motion(&mut self, motion: Option<crate::physics::VehicleMotion>) {
        self.pz_vehicle_motion = motion;
    }

    pub fn set_pz_weapon_transform(&mut self, transform: Mat4) {
        self.pz_weapon_transform = Some(transform);
    }

    /// 设置模型位置和朝向（用于惯性计算）
    pub fn set_model_position_and_yaw(&mut self, x: f32, y: f32, z: f32, yaw: f32) {
        let cos_y = yaw.cos();
        let sin_y = yaw.sin();
        self.model_transform = Mat4::from_cols(
            Vec4::new(cos_y, 0.0, sin_y, 0.0),
            Vec4::new(0.0, 1.0, 0.0, 0.0),
            Vec4::new(-sin_y, 0.0, cos_y, 0.0),
            Vec4::new(x, y, z, 1.0),
        );
    }

    /// 获取模型全局变换
    pub fn model_transform(&self) -> Mat4 {
        self.model_transform
    }

    /// 设置 VRM 模型标志
    pub fn set_vrm(&mut self, is_vrm: bool) {
        self.is_vrm = is_vrm;
    }

    /// 是否为 VRM 模型
    pub fn is_vrm(&self) -> bool {
        self.is_vrm
    }

    /// 获取右手矩阵
    pub fn get_right_hand_matrix(&self) -> Mat4 {
        let names = ["右手首", "右腕", "right_hand", "RightHand"];
        for name in &names {
            if let Some(idx) = self.bone_manager.find_bone_by_name(name) {
                return self.bone_manager.get_global_transform(idx);
            }
        }
        Mat4::IDENTITY
    }

    /// 获取左手矩阵
    pub fn get_left_hand_matrix(&self) -> Mat4 {
        let names = ["左手首", "左腕", "left_hand", "LeftHand"];
        for name in &names {
            if let Some(idx) = self.bone_manager.find_bone_by_name(name) {
                return self.bone_manager.get_global_transform(idx);
            }
        }
        Mat4::IDENTITY
    }

    /// 获取更新后的顶点位置数据指针
    pub fn get_positions_ptr(&self) -> *const f32 {
        self.update_positions_raw.as_ptr()
    }

    /// 获取更新后的法线数据指针
    pub fn get_normals_ptr(&self) -> *const f32 {
        self.update_normals_raw.as_ptr()
    }

    /// 获取 UV 数据指针
    pub fn get_uvs_ptr(&self) -> *const f32 {
        self.update_uvs_raw.as_ptr()
    }

    /// 获取索引数据指针
    pub fn get_indices_ptr(&self) -> *const u32 {
        self.indices.as_ptr()
    }

    // ========== 批量子网格元数据（G3 优化）==========

    /// 批量获取所有子网格的渲染元数据，避免 Java 侧逐子网格 JNI 调用
    ///
    /// 输出布局（每子网格 20 字节）：
    /// - offset  0: i32 materialID
    /// - offset  4: i32 beginIndex
    /// - offset  8: i32 vertexCount
    /// - offset 12: f32 alpha（基础材质 alpha，Java 侧再叠加 morph）
    /// - offset 16: u8  isVisible (0/1)
    /// - offset 17: u8  bothFace  (0/1)
    /// - offset 18: u16 padding
    ///
    /// 返回写入的子网格数量
    pub fn batch_get_sub_mesh_data(&self, output: &mut [u8]) -> usize {
        const STRIDE: usize = 20;
        let count = self.submeshes.len();
        if output.len() < count * STRIDE {
            return 0;
        }

        for (i, submesh) in self.submeshes.iter().enumerate() {
            let mat_id = submesh.material_id as i32;
            let begin = submesh.begin_index as i32;
            let vert_count = submesh.index_count as i32;
            let alpha = self
                .materials
                .get(submesh.material_id as usize)
                .map(|m| m.diffuse.w)
                .unwrap_or(1.0f32);
            let visible: u8 = if self.is_material_visible(submesh.material_id as usize) {
                1
            } else {
                0
            };
            let both_face: u8 = self
                .materials
                .get(submesh.material_id as usize)
                .map(|m| if m.is_double_sided() { 1u8 } else { 0u8 })
                .unwrap_or(0u8);

            unsafe {
                let p = output.as_mut_ptr().add(i * STRIDE);
                (p as *mut i32).write_unaligned(mat_id);
                (p.add(4) as *mut i32).write_unaligned(begin);
                (p.add(8) as *mut i32).write_unaligned(vert_count);
                (p.add(12) as *mut f32).write_unaligned(alpha);
                *p.add(16) = visible;
                *p.add(17) = both_face;
                // padding bytes 18-19 left as-is
            }
        }

        count
    }

    // ========== GPU 蒙皮相关方法 ==========

    /// 初始化 GPU 蒙皮数据（模型加载后调用）
    pub fn init_gpu_skinning_data(&mut self) {
        let vertex_count = self.vertices.len();

        // 初始化骨骼索引和权重缓冲区（每顶点 4 个）
        self.bone_indices = vec![-1; vertex_count * 4];
        self.bone_weights = vec![0.0; vertex_count * 4];

        // 从权重数据填充
        for (i, weight) in self.weights.iter().enumerate() {
            let base = i * 4;
            match weight {
                VertexWeight::Bdef1 { bone } => {
                    self.bone_indices[base] = *bone;
                    self.bone_weights[base] = 1.0;
                }
                VertexWeight::Bdef2 { bones, weight } => {
                    self.bone_indices[base] = bones[0];
                    self.bone_indices[base + 1] = bones[1];
                    self.bone_weights[base] = *weight;
                    self.bone_weights[base + 1] = 1.0 - *weight;
                }
                VertexWeight::Bdef4 { bones, weights } | VertexWeight::VrmBdef4 { bones, weights, .. } => {
                    for j in 0..4 {
                        self.bone_indices[base + j] = bones[j];
                        self.bone_weights[base + j] = weights[j];
                    }
                }
                VertexWeight::Sdef { bones, weight, .. } => {
                    // SDEF 退化为 BDEF2
                    self.bone_indices[base] = bones[0];
                    self.bone_indices[base + 1] = bones[1];
                    self.bone_weights[base] = *weight;
                    self.bone_weights[base + 1] = 1.0 - *weight;
                }
                VertexWeight::Qdef { bones, weights } => {
                    for j in 0..4 {
                        self.bone_indices[base + j] = bones[j];
                        self.bone_weights[base + j] = weights[j];
                    }
                }
            }
        }

        // 初始化原始顶点数据（未蒙皮）
        self.original_positions = Vec::with_capacity(vertex_count * 3);
        self.original_normals = Vec::with_capacity(vertex_count * 3);

        for vertex in self.vertices.iter() {
            self.original_positions.push(vertex.position.x);
            self.original_positions.push(vertex.position.y);
            self.original_positions.push(vertex.position.z);
            self.original_normals.push(vertex.normal.x);
            self.original_normals.push(vertex.normal.y);
            self.original_normals.push(vertex.normal.z);
        }

        // 调试：检查骨骼索引范围和权重
        let bone_count = self.bone_manager.bone_count();
        let mut max_bone_idx = -1i32;
        let mut invalid_idx_count = 0usize;
        let mut zero_weight_count = 0usize;

        for i in 0..vertex_count {
            let base = i * 4;
            let mut total_weight = 0.0f32;
            let mut valid_bones = 0;

            for j in 0..4 {
                let idx = self.bone_indices[base + j];
                let weight = self.bone_weights[base + j];

                if idx > max_bone_idx {
                    max_bone_idx = idx;
                }
                if idx >= 0 && idx < bone_count as i32 {
                    valid_bones += 1;
                    total_weight += weight;
                } else if idx >= bone_count as i32 {
                    invalid_idx_count += 1;
                }
            }

            if valid_bones > 0 && total_weight < 0.001 {
                zero_weight_count += 1;
            }
        }

        if invalid_idx_count > 0 {
            log::warn!(
                "GPU 蒙皮: 发现 {} 个无效骨骼索引 (>= {})",
                invalid_idx_count,
                bone_count
            );
        }
        if zero_weight_count > 0 {
            log::warn!("GPU 蒙皮: 发现 {} 个顶点权重为0", zero_weight_count);
        }

        log::info!(
            "GPU 蒙皮数据初始化完成: {} 顶点, {} 骨骼, 最大骨骼索引: {}",
            vertex_count,
            bone_count,
            max_bone_idx
        );
    }

    /// 获取骨骼索引数据指针
    pub fn get_bone_indices_ptr(&self) -> *const i32 {
        self.bone_indices.as_ptr()
    }

    /// 获取骨骼索引数据引用
    pub fn get_bone_indices(&self) -> &[i32] {
        &self.bone_indices
    }

    /// 获取骨骼权重数据指针
    pub fn get_bone_weights_ptr(&self) -> *const f32 {
        self.bone_weights.as_ptr()
    }

    /// 获取骨骼权重数据引用
    pub fn get_bone_weights(&self) -> &[f32] {
        &self.bone_weights
    }

    /// 获取物理系统动态骨骼数量
    pub fn get_dynamic_bone_count(&self) -> usize {
        if let Some(ref physics) = self.physics {
            physics.get_dynamic_bone_indices().len()
        } else {
            0
        }
    }

    /// 获取原始顶点位置数据指针
    pub fn get_original_positions_ptr(&self) -> *const f32 {
        self.original_positions.as_ptr()
    }

    /// 获取原始法线数据指针
    pub fn get_original_normals_ptr(&self) -> *const f32 {
        self.original_normals.as_ptr()
    }

    // ========== GPU Morph ==========

    /// 初始化 GPU 顶点 Morph 数据（稀疏→密集格式）
    pub fn init_gpu_morph_data(&mut self) {
        if self.gpu_morph_initialized {
            return;
        }

        let vertex_count = self.vertices.len();

        // 收集所有顶点类型的 Morph 索引
        self.vertex_morph_indices = (0..self.morph_manager.morph_count())
            .filter_map(|i| {
                let morph = self.morph_manager.get_morph(i)?;
                if morph.morph_type == crate::morph::MorphType::Vertex
                    && !morph.vertex_offsets.is_empty()
                {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();

        self.vertex_morph_count = self.vertex_morph_indices.len();

        if self.vertex_morph_count == 0 {
            log::info!("模型没有顶点 Morph，跳过 GPU Morph 初始化");
            self.gpu_morph_initialized = true;
            return;
        }

        // 分配密集格式的偏移数据：morph_count * vertex_count * 3 (xyz)
        let total_floats = self.vertex_morph_count * vertex_count * 3;
        self.gpu_morph_offsets = vec![0.0f32; total_floats];
        self.gpu_morph_weights = vec![0.0f32; self.vertex_morph_count];

        // 填充稀疏数据到密集格式
        for (morph_idx, &global_morph_idx) in self.vertex_morph_indices.iter().enumerate() {
            if let Some(morph) = self.morph_manager.get_morph(global_morph_idx) {
                let base_offset = morph_idx * vertex_count * 3;
                for offset in morph.vertex_offsets.iter() {
                    let vid = offset.vertex_index as usize;
                    if vid < vertex_count {
                        let idx = base_offset + vid * 3;
                        self.gpu_morph_offsets[idx] = offset.offset.x;
                        self.gpu_morph_offsets[idx + 1] = offset.offset.y;
                        self.gpu_morph_offsets[idx + 2] = offset.offset.z;
                    }
                }
            }
        }

        self.gpu_morph_initialized = true;
        log::info!(
            "GPU Morph 数据初始化完成: {} 个顶点 Morph, 数据大小 {:.2} MB",
            self.vertex_morph_count,
            (total_floats * 4) as f64 / 1024.0 / 1024.0
        );
    }

    /// 计算并缓存所有 Morph 的有效权重（递归展开 Group/Flip）
    fn compute_and_cache_effective_weights(&mut self) {
        let morph_count = self.morph_manager.morph_count();
        if morph_count == 0 {
            return;
        }
        self.effective_weights_buf.resize(morph_count, 0.0);
        for w in self.effective_weights_buf.iter_mut() {
            *w = 0.0;
        }
        self.morph_manager
            .compute_effective_weights_into(&mut self.effective_weights_buf);
    }

    /// 同步 GPU Morph 权重（公共接口，供 JNI 调用）
    pub fn sync_gpu_morph_weights(&mut self) {
        self.compute_and_cache_effective_weights();
        self.sync_gpu_morph_weights_from_cache();
        self.sync_gpu_uv_morph_weights_from_cache();
    }

    /// 同步 GPU 顶点 Morph 有效权重（从已缓存的有效权重读取）
    fn sync_gpu_morph_weights_from_cache(&mut self) {
        if !self.gpu_morph_initialized || self.vertex_morph_count == 0 {
            return;
        }
        for (gpu_idx, &morph_idx) in self.vertex_morph_indices.iter().enumerate() {
            if gpu_idx < self.gpu_morph_weights.len()
                && morph_idx < self.effective_weights_buf.len()
            {
                self.gpu_morph_weights[gpu_idx] = self.effective_weights_buf[morph_idx];
            }
        }
    }

    pub fn get_vertex_morph_count(&self) -> usize {
        self.vertex_morph_count
    }

    pub fn get_gpu_morph_offsets_ptr(&self) -> *const f32 {
        self.gpu_morph_offsets.as_ptr()
    }

    pub fn get_gpu_morph_offsets_size(&self) -> usize {
        self.gpu_morph_offsets.len() * 4
    }

    pub fn get_gpu_morph_weights_ptr(&self) -> *const f32 {
        self.gpu_morph_weights.as_ptr()
    }

    pub fn is_gpu_morph_initialized(&self) -> bool {
        self.gpu_morph_initialized
    }

    // ========== GPU UV Morph ==========

    /// 初始化 GPU UV Morph 数据（稀疏→密集格式）
    pub fn init_gpu_uv_morph_data(&mut self) {
        if self.gpu_uv_morph_initialized {
            return;
        }

        let vertex_count = self.vertices.len();

        // 收集所有 UV 类型的 Morph 索引
        self.uv_morph_indices = (0..self.morph_manager.morph_count())
            .filter_map(|i| {
                let morph = self.morph_manager.get_morph(i)?;
                if (morph.morph_type == crate::morph::MorphType::Uv
                    || morph.morph_type == crate::morph::MorphType::AdditionalUv1)
                    && !morph.uv_offsets.is_empty()
                {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();

        self.uv_morph_count = self.uv_morph_indices.len();

        if self.uv_morph_count == 0 {
            log::info!("模型没有 UV Morph，跳过 GPU UV Morph 初始化");
            self.gpu_uv_morph_initialized = true;
            return;
        }

        // 分配密集格式的偏移数据：uv_morph_count * vertex_count * 2 (uv)
        let total_floats = self.uv_morph_count * vertex_count * 2;
        self.gpu_uv_morph_offsets = vec![0.0f32; total_floats];
        self.gpu_uv_morph_weights = vec![0.0f32; self.uv_morph_count];

        // 填充稀疏数据到密集格式
        for (morph_idx, &global_morph_idx) in self.uv_morph_indices.iter().enumerate() {
            if let Some(morph) = self.morph_manager.get_morph(global_morph_idx) {
                let base_offset = morph_idx * vertex_count * 2;
                for offset in morph.uv_offsets.iter() {
                    let vid = offset.vertex_index as usize;
                    if vid < vertex_count {
                        let idx = base_offset + vid * 2;
                        self.gpu_uv_morph_offsets[idx] = offset.offset.x;
                        self.gpu_uv_morph_offsets[idx + 1] = offset.offset.y;
                    }
                }
            }
        }

        self.gpu_uv_morph_initialized = true;
        log::info!(
            "GPU UV Morph 数据初始化完成: {} 个 UV Morph, 数据大小 {:.2} KB",
            self.uv_morph_count,
            (total_floats * 4) as f64 / 1024.0
        );
    }

    /// 同步 GPU UV Morph 有效权重（从已缓存的有效权重读取）
    fn sync_gpu_uv_morph_weights_from_cache(&mut self) {
        if !self.gpu_uv_morph_initialized || self.uv_morph_count == 0 {
            return;
        }
        for (gpu_idx, &morph_idx) in self.uv_morph_indices.iter().enumerate() {
            if gpu_idx < self.gpu_uv_morph_weights.len()
                && morph_idx < self.effective_weights_buf.len()
            {
                self.gpu_uv_morph_weights[gpu_idx] = self.effective_weights_buf[morph_idx];
            }
        }
    }

    /// 获取 UV Morph 数量
    pub fn get_uv_morph_count(&self) -> usize {
        self.uv_morph_count
    }

    /// 获取 GPU UV Morph 偏移数据指针
    pub fn get_gpu_uv_morph_offsets_ptr(&self) -> *const f32 {
        self.gpu_uv_morph_offsets.as_ptr()
    }

    /// 获取 GPU UV Morph 偏移数据大小（字节）
    pub fn get_gpu_uv_morph_offsets_size(&self) -> usize {
        self.gpu_uv_morph_offsets.len() * 4
    }

    /// 获取 GPU UV Morph 权重数据指针
    pub fn get_gpu_uv_morph_weights_ptr(&self) -> *const f32 {
        self.gpu_uv_morph_weights.as_ptr()
    }

    /// GPU UV Morph 是否已初始化
    pub fn is_gpu_uv_morph_initialized(&self) -> bool {
        self.gpu_uv_morph_initialized
    }

    // ========== 材质 Morph 结果访问 ==========

    /// 获取材质 Morph 结果数量
    pub fn get_material_morph_result_count(&self) -> usize {
        self.morph_manager.get_material_morph_results().len()
    }

    /// 获取材质 Morph 结果展平数据（每材质 56 个 float）
    /// 布局：mul[diffuse(4) + specular(3) + specular_strength(1) +
    ///        ambient(3) + edge_color(4) + edge_size(1) + texture_tint(4) +
    ///        environment_tint(4) + toon_tint(4)] = 28 floats
    ///     + add[同上布局] = 28 floats
    /// 渲染时：final = base * mul + add
    pub fn get_material_morph_results_flat(&mut self) -> &[f32] {
        let results = self.morph_manager.get_material_morph_results();
        let expected_len = results.len() * 56;
        self.material_morph_results_flat_cache.clear();
        self.material_morph_results_flat_cache.reserve(expected_len);
        for r in results {
            // 乘算部分 (28 floats)
            self.material_morph_results_flat_cache.extend_from_slice(&[
                r.mul.diffuse.x,
                r.mul.diffuse.y,
                r.mul.diffuse.z,
                r.mul.diffuse.w,
            ]);
            self.material_morph_results_flat_cache.extend_from_slice(&[
                r.mul.specular.x,
                r.mul.specular.y,
                r.mul.specular.z,
            ]);
            self.material_morph_results_flat_cache
                .push(r.mul.specular_strength);
            self.material_morph_results_flat_cache.extend_from_slice(&[
                r.mul.ambient.x,
                r.mul.ambient.y,
                r.mul.ambient.z,
            ]);
            self.material_morph_results_flat_cache.extend_from_slice(&[
                r.mul.edge_color.x,
                r.mul.edge_color.y,
                r.mul.edge_color.z,
                r.mul.edge_color.w,
            ]);
            self.material_morph_results_flat_cache.push(r.mul.edge_size);
            self.material_morph_results_flat_cache.extend_from_slice(&[
                r.mul.texture_tint.x,
                r.mul.texture_tint.y,
                r.mul.texture_tint.z,
                r.mul.texture_tint.w,
            ]);
            self.material_morph_results_flat_cache.extend_from_slice(&[
                r.mul.environment_tint.x,
                r.mul.environment_tint.y,
                r.mul.environment_tint.z,
                r.mul.environment_tint.w,
            ]);
            self.material_morph_results_flat_cache.extend_from_slice(&[
                r.mul.toon_tint.x,
                r.mul.toon_tint.y,
                r.mul.toon_tint.z,
                r.mul.toon_tint.w,
            ]);
            // 加算部分 (28 floats)
            self.material_morph_results_flat_cache.extend_from_slice(&[
                r.add.diffuse.x,
                r.add.diffuse.y,
                r.add.diffuse.z,
                r.add.diffuse.w,
            ]);
            self.material_morph_results_flat_cache.extend_from_slice(&[
                r.add.specular.x,
                r.add.specular.y,
                r.add.specular.z,
            ]);
            self.material_morph_results_flat_cache
                .push(r.add.specular_strength);
            self.material_morph_results_flat_cache.extend_from_slice(&[
                r.add.ambient.x,
                r.add.ambient.y,
                r.add.ambient.z,
            ]);
            self.material_morph_results_flat_cache.extend_from_slice(&[
                r.add.edge_color.x,
                r.add.edge_color.y,
                r.add.edge_color.z,
                r.add.edge_color.w,
            ]);
            self.material_morph_results_flat_cache.push(r.add.edge_size);
            self.material_morph_results_flat_cache.extend_from_slice(&[
                r.add.texture_tint.x,
                r.add.texture_tint.y,
                r.add.texture_tint.z,
                r.add.texture_tint.w,
            ]);
            self.material_morph_results_flat_cache.extend_from_slice(&[
                r.add.environment_tint.x,
                r.add.environment_tint.y,
                r.add.environment_tint.z,
                r.add.environment_tint.w,
            ]);
            self.material_morph_results_flat_cache.extend_from_slice(&[
                r.add.toon_tint.x,
                r.add.toon_tint.y,
                r.add.toon_tint.z,
                r.add.toon_tint.w,
            ]);
        }
        &self.material_morph_results_flat_cache
    }

    // ========== VPD 骨骼姿势覆盖 ==========

    /// 设置 VPD 骨骼姿势覆盖
    pub fn set_vpd_bone_override(&mut self, bone_index: usize, translation: Vec3, rotation: Quat) {
        self.vpd_bone_overrides
            .insert(bone_index, (translation, rotation));
    }

    /// 清除所有 VPD 骨骼姿势覆盖
    pub fn clear_vpd_bone_overrides(&mut self) {
        self.vpd_bone_overrides.clear();
    }

    /// 应用 VPD 骨骼姿势覆盖到 BoneManager
    fn apply_vpd_bone_overrides(&mut self) {
        for (&bone_index, &(translation, rotation)) in &self.vpd_bone_overrides {
            let t = self.bone_manager.convert_vmd_translation(translation);
            let r = self.bone_manager.convert_vmd_rotation(rotation);
            self.bone_manager.set_bone_translation(bone_index, t);
            self.bone_manager.set_bone_rotation(bone_index, r);
        }
    }

    /// 替换下一帧要应用的外部加算旋转。
    pub fn replace_additive_bone_rotations(&mut self, rotations: HashMap<usize, Quat>) {
        self.additive_bone_rotations = rotations;
    }

    /// 清除外部加算旋转。
    pub fn clear_additive_bone_rotations(&mut self) {
        self.additive_bone_rotations.clear();
    }

    fn apply_additive_bone_rotations(&mut self) {
        for (&bone_index, &rotation) in &self.additive_bone_rotations {
            self.bone_manager.add_bone_rotation(bone_index, rotation);
        }
    }

    /// 替换下一帧要应用的外部完整 QPS 加算。
    pub fn replace_additive_bone_transforms(
        &mut self,
        transforms: HashMap<usize, (Vec3, Quat, Vec3)>,
    ) {
        self.additive_bone_transforms = transforms;
    }

    pub fn clear_additive_bone_transforms(&mut self) {
        self.additive_bone_transforms.clear();
        self.additive_grant_exclusions.clear();
    }

    pub fn replace_additive_grant_exclusions(&mut self, indices: HashSet<usize>) {
        self.additive_grant_exclusions = indices;
    }

    fn apply_additive_bone_transforms(&mut self) {
        for (&bone_index, &(translation, rotation, scale)) in &self.additive_bone_transforms {
            if self.additive_grant_exclusions.contains(&bone_index) {
                self.bone_manager.suppress_append_rotation(bone_index);
            }
            self.bone_manager.add_bone_translation(bone_index, translation);
            self.bone_manager.add_bone_rotation(bone_index, rotation);
            self.bone_manager.add_bone_scale(bone_index, scale);
        }
    }

    /// 仅更新动画（不执行 CPU 蒙皮，用于 GPU 蒙皮模式）
    #[allow(unreachable_code)]
    pub fn tick_animation_no_skinning(&mut self, elapsed: f32) {
        self.tick_animation_internal(elapsed, false);
        return;
        self.animation_layer_manager.update(elapsed);
        self.begin_animation();

        self.animation_layer_manager
            .evaluate_normalized(&mut self.bone_manager, &mut self.morph_manager);

        // 应用 VPD 骨骼姿势覆盖（在动画评估后）
        self.apply_vpd_bone_overrides();

        // 自动眨眼
        self.update_auto_blink(elapsed);

        // VR 模式下跳过普通头部旋转，由 VR IK 接管
        if !self.vr_enabled {
            self.apply_head_rotation();
        }
        self.update_morph_animation();

        // 一次性计算所有 Morph 有效权重，供顶点和 UV Morph 同步使用
        self.compute_and_cache_effective_weights();
        self.sync_gpu_morph_weights_from_cache();
        self.sync_gpu_uv_morph_weights_from_cache();

        // 骨骼更新（物理前）— 先计算当前帧全局变换
        self.update_node_animation(false);

        // VR IK 求解（在全局变换计算之后，确保用当前帧的骨骼位置）
        if self.vr_enabled {
            let strength = self.vr_ik_strength;
            if let Some(frame) = self.vr_tracking_frame {
                self.vr_debug_state = self.vr_ik_solver.solve_tracking_frame(
                    &mut self.bone_manager,
                    &frame,
                    strength,
                );
            } else {
                let tracking = self.vr_tracking_data;
                self.vr_ik_solver
                    .solve(&mut self.bone_manager, &tracking, strength);
                self.vr_debug_state = VrDebugState::default();
            }
        } else {
            self.vr_debug_state = VrDebugState::default();
        }

        // 记录物理更新前的动态骨骼数量
        let physics_enabled = self.is_physics_enabled();

        self.update_physics(elapsed);
        self.update_node_animation(true);
        self.end_physics_update();
        self.end_animation();

        // 应用矩阵插值过渡（GPU蒙皮模式也需要）
        self.apply_transition_blend(elapsed);

        // 调试日志（仅首次）
        if !self.debug_logged && physics_enabled {
            self.debug_logged = true;
            if let Some(ref physics) = self.physics {
                let dynamic_count = physics.get_dynamic_bone_indices().len();
                log::info!("GPU蒙皮物理调试: 物理已启用, {} 个动态骨骼", dynamic_count);
            }
        }
        // 注意：不调用 self.update()，跳过 CPU 蒙皮
    }

    // ========== 物理系统方法 ==========

    /// 初始化物理系统（Bullet3）
    fn tick_animation_internal(&mut self, elapsed: f32, cpu_skinning: bool) {
        self.tick_animation_measured(elapsed, cpu_skinning, false);
    }

    /// Same evaluation order as the normal tick. Clocks are used only by the PZ Debug API.
    pub fn tick_animation_measured(&mut self, elapsed: f32, cpu_skinning: bool, profile: bool) -> [u64; 3] {
        let started = profile.then(std::time::Instant::now);
        let mut physics_ns = 0;
        self.with_vrm_runtime_state(|model, runtime_state| {
            runtime_state.apply_inputs(model);
        });

        self.animation_layer_manager.update(elapsed);
        self.begin_animation();
        self.bone_manager.reset_all_ik_enabled();

        self.animation_layer_manager
            .evaluate_normalized(&mut self.bone_manager, &mut self.morph_manager);

        self.apply_vpd_bone_overrides();
        self.apply_additive_bone_rotations();
        self.apply_additive_bone_transforms();
        self.update_auto_blink(elapsed);

        if !self.vr_enabled {
            self.apply_head_rotation();
        }

        self.with_vrm_runtime_state(|model, runtime_state| {
            runtime_state.process_expressions(model);
        });

        for &(index, weight) in &self.pz_manual_morphs {
            if self.is_vrm && self.vrm_expression_morphs.contains(&index) {continue;}
            self.morph_manager.set_morph_weight(index, weight);
        }
        let mut pz_replacement = false;
        let vrm_facial_baseline = if self.is_vrm && self.pz_vmd_layers.iter().any(|(_, _, add)| !add) {
            super::vrm_vmd::facial_baseline(&self.morph_manager)
        } else { Vec::new() };
        for (animation, frame, additive) in &self.pz_vmd_layers {
            if self.is_vrm {
                if !additive {
                    pz_replacement = true;
                    self.bone_manager.reset_all_transforms();
                    self.bone_manager.reset_all_ik_enabled();
                    for &(index, weight) in &vrm_facial_baseline {
                        self.morph_manager.set_morph_weight(index, weight);
                    }
                }
                super::vrm_vmd::evaluate(animation, *frame, *additive, self.vrm_vmd_rest.as_deref(),
                    &mut self.bone_manager, &mut self.morph_manager);
            } else if *additive {
                animation.evaluate_additive(*frame, &mut self.bone_manager, &mut self.morph_manager);
            } else {
                pz_replacement = true;
                self.bone_manager.reset_all_transforms();
                self.bone_manager.reset_all_ik_enabled();
                self.morph_manager.reset_all_weights();
                if self.pz_preserve_manual_morphs {
                    // Restore the baseline, not the preceding layer's expressions.
                    // The VMD then replaces only the Morph names it actually owns.
                    for &(index, weight) in &self.pz_manual_morphs {
                        self.morph_manager.set_morph_weight(index, weight);
                    }
                }
                animation.evaluate(*frame, &mut self.bone_manager, &mut self.morph_manager);
            }
        }
        let mut vrc_action_active = false;
        if !pz_replacement {
            if let Some(mut rt) = self.vrc_action_runtime.take() {
                if rt.is_active() {
                    rt.advance(elapsed);
                    if rt.is_active() {
                        pz_replacement = true;
                        vrc_action_active = true;
                        self.bone_manager.reset_all_transforms();
                        self.bone_manager.reset_all_ik_enabled();
                        // Clear any automatic additive VMD morphs (e.g. looping blink VMD) while
                        // preserving explicit user/VRC menu morphs before overlaying Action facials.
                        self.morph_manager.reset_all_weights();
                        for &(index, weight) in &self.pz_manual_morphs {
                            self.morph_manager.set_morph_weight(index, weight);
                        }
                        rt.evaluate_pose(&mut self.bone_manager);
                    }
                }
                self.vrc_action_runtime = Some(rt);
            }
        }
        if pz_replacement {
            // Replacement clears PZ's retargeted root, including its fixed
            // left quarter-turn. Restore only that facing, in native space,
            // after all VMD layers so a root track cannot overwrite it.
            // Rotate root motion too; preserve the PMX root's bind pivot.
            if let Some(index) = self.bone_manager.find_bone_by_name("全ての親") {
                if let Some(root) = self.bone_manager.get_bone_mut(index) {
                    let facing = Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2);
                    root.animation_translate = facing * root.animation_translate;
                    root.animation_rotate = (facing * root.animation_rotate).normalize();
                }
            }
            // Frame-local native turn deltas are normalized against the PZ
            // neutral pose by Java. Apply them after the fixed VMD facing.
            for &(index, translation, rotation, scale) in &self.pz_action_turns {
                if let Some(bone) = self.bone_manager.get_bone_mut(index) {
                    bone.animation_translate = translation + rotation * (scale * bone.animation_translate);
                    bone.animation_rotate = (rotation * bone.animation_rotate).normalize();
                    bone.animation_scale *= scale;
                }
            }
        }

        // Apply after all VMD layers, before either pre/post-physics IK pass.
        // Additive clips never own IK state; the last replacement does.
        // Humanoid Muscle actions directly drive leg FK joints, so suppress MMD foot IK while active.
        if vrc_action_active || (self.pz_suppress_leg_ik && !pz_replacement) {
            for name in ["左足ＩＫ", "右足ＩＫ", "左足IK", "右足IK",
                "左つま先ＩＫ", "右つま先ＩＫ", "左つま先IK", "右つま先IK"] {
                self.bone_manager.set_ik_enabled_by_name(name, false);
            }
        }
        for &(index, weight) in &self.pz_expression_morphs {
            if self.is_vrm && !self.morph_manager.get_morph(index)
                .is_some_and(|m| super::is_standard_vmd_expression(&m.name)) { continue; }
            self.morph_manager.set_morph_weight(index, weight);
        }
        if !self.pz_playback_ik {
            self.bone_manager.disable_all_ik();
        }
        if cpu_skinning {
            self.update_morph_animation();
        } else {
            self.update_morph_animation_gpu();
            self.sync_gpu_morph_weights_from_cache();
            self.sync_gpu_uv_morph_weights_from_cache();
        }

        self.update_node_animation(false);

        if self.vr_enabled {
            let strength = self.vr_ik_strength;
            if let Some(frame) = self.vr_tracking_frame {
                self.vr_debug_state = self.vr_ik_solver.solve_tracking_frame(
                    &mut self.bone_manager,
                    &frame,
                    strength,
                );
            } else {
                let tracking = self.vr_tracking_data;
                self.vr_ik_solver
                    .solve(&mut self.bone_manager, &tracking, strength);
                self.vr_debug_state = VrDebugState::default();
            }
        } else {
            self.vr_debug_state = VrDebugState::default();
        }

        self.with_vrm_runtime_state(|model, runtime_state| {
            runtime_state.process_post_ik(model, elapsed);
        });

        let physics_enabled = !self.is_vrm && self.is_physics_enabled();
        if physics_enabled {
            let physics_started = profile.then(std::time::Instant::now);
            self.update_physics(elapsed);
            self.update_node_animation(true);
            self.end_physics_update();
            physics_ns = physics_started.map_or(0, |t| t.elapsed().as_nanos() as u64);
        }

        self.end_animation();

        self.with_vrm_runtime_state(|model, runtime_state| {
            runtime_state.refresh_output(model);
        });

        self.apply_transition_blend(elapsed);

        self.apply_first_person_presentation();
        let before_skinning = started.map_or(0, |t| t.elapsed().as_nanos() as u64);
        if cpu_skinning {
            self.update();
        } else if !self.debug_logged && physics_enabled {
            self.debug_logged = true;
            if let Some(ref physics) = self.physics {
                let dynamic_count = physics.get_dynamic_bone_indices().len();
                log::info!(
                    "GPU skinning physics debug: {} dynamic bones",
                    dynamic_count
                );
            }
            /*
            if let Some(ref physics) = self.physics {
                let dynamic_count = physics.get_dynamic_bone_indices().len();
                log::info!("GPU钂欑毊鐗╃悊璋冭瘯: 鐗╃悊宸插惎鐢? {} 涓姩鎬侀楠?, dynamic_count);
            }
            */
        }
        let total = started.map_or(0, |t| t.elapsed().as_nanos() as u64);
        [before_skinning.saturating_sub(physics_ns), physics_ns, total.saturating_sub(before_skinning)]
    }

    pub fn init_physics(&mut self) -> bool {
        if self.is_vrm { self.physics_enabled=true; self.reset_physics(); return true; }
        self.set_async_physics(false);
        if self.rigid_bodies.is_empty() {
            log::debug!("模型没有刚体数据，跳过物理初始化");
            return false;
        }

        let mut physics = match MMDPhysics::new() {
            Some(p) => p,
            None => {
                log::error!("[Bullet3] 物理世界创建失败，跳过物理初始化");
                return false;
            }
        };

        // 收集骨骼变换（复用缓冲区）
        let bone_count = self.bone_manager.bone_count();
        self.physics_bone_transforms_buf
            .resize(bone_count, Mat4::IDENTITY);
        for i in 0..bone_count {
            self.physics_bone_transforms_buf[i] = self.bone_manager.get_global_transform(i);
        }

        physics.build_physics(
            &self.rigid_bodies,
            &self.joints,
            &self.physics_bone_transforms_buf,
        );
        // bind 姿态只用于建立刚体偏移；动态体在首帧动画完成后再对齐。

        self.physics = Some(physics);
        self.physics_enabled = true;
        true
    }

    /// 重置物理系统
    pub(crate) fn physics_placement(&self) -> Mat4 { self.model_transform }
    pub fn reset_physics(&mut self) {
        if let Some(runtime)=self.vrm_runtime_state.as_mut() { runtime.spring_bone.reset(); }
        if let Some(ref worker) = self.async_physics { worker.reset(); }
        if let Some(ref mut physics) = self.physics {
            physics.reset();
        }
    }

    /// 启用/禁用物理
    pub fn set_physics_enabled(&mut self, enabled: bool) {
        if enabled && !self.physics_enabled {
            self.reset_physics();
        }
        self.physics_enabled = enabled;
    }

    /// 获取物理是否启用
    pub fn is_physics_enabled(&self) -> bool {
        self.physics_enabled && self.has_physics()
    }

    /// 获取物理系统是否已初始化
    pub fn has_physics(&self) -> bool {
        self.is_vrm || self.physics.is_some() || self.async_physics.is_some()
    }

    pub fn set_async_physics(&mut self, enabled: bool) {
        let enabled = enabled && !self.is_vrm && self.pz_weapon_transform.is_none();
        if enabled && self.async_physics.is_none() {
            if let Some(physics) = self.physics.take() { self.async_physics = Some(crate::physics::AsyncPhysics::new(physics)); }
        } else if !enabled {
            if let Some(worker) = self.async_physics.take() {
                let mut physics = worker.finish(); physics.reset(); self.physics = Some(physics);
            }
        }
    }
    pub fn async_physics_stats(&self) -> [i64;4] { self.async_physics.as_ref().map_or([0;4],|w| w.stats()) }

    /// 更新物理模拟（Bullet3）
    ///
    /// 流程：sync_bodies → stepSimulation → sync_bones
    /// 所有中间数据复用预分配缓冲区，零堆分配。
    pub fn update_physics(&mut self, delta_time: f32) {
        let config = crate::physics::config::get_config();

        // 全局开关 + per-model 开关双重检查
        if !config.enabled || !self.physics_enabled || !self.has_physics() {
            self.reset_physics();
            return;
        }

        // 收集骨骼变换（复用缓冲区，resize + 索引赋值避免 push 分支开销）
        let bone_count = self.bone_manager.bone_count();
        self.physics_bone_transforms_buf
            .resize(bone_count, Mat4::IDENTITY);
        for i in 0..bone_count {
            self.physics_bone_transforms_buf[i] = self.bone_manager.get_global_transform(i);
        }

        let model_transform = self.model_transform;

        if let Some(ref worker) = self.async_physics {
            if let Some(frame) = worker.submit_with_vehicle_motion(&self.physics_bone_transforms_buf,model_transform,delta_time,config,self.pz_vehicle_motion) {
                self.bone_manager.set_physics_bone_indices(&frame.indices);
                self.bone_manager.apply_physics_transforms(&frame.transforms,&frame.rotation_only);
            }
            return;
        }

        // 拆分借用：先取出 physics 避免同时借用 self
        let mut physics = self.physics.take().unwrap();

        if let Some(frame) = self.pz_weapon_transform {
            // A weapon can rotate on every axis. Simulate its complete original
            // rig in a small world-space Bullet frame, then return results to
            // model space; gravity and joint anchors therefore remain coherent.
            // This Bullet frame already contains the complete weapon rotation.
            // Gravity is a world vector; never rotate it by the mount or rig.
            physics.set_gravity(0.0, config.gravity_y, 0.0);
            physics.simulate_weapon(&self.physics_bone_transforms_buf, frame, delta_time, &config);
            physics.sync_weapon_bones(&mut self.bone_manager, frame.inverse());
            self.physics = Some(physics);
            return;
        }

        // 1. 同步运动学刚体
        if let Some(motion) = self.pz_vehicle_motion {
            physics.sync_bodies_with_vehicle_velocity(&self.physics_bone_transforms_buf,delta_time,motion,&config);
        } else { physics.sync_bodies_with_model_velocity(
            &self.physics_bone_transforms_buf,
            delta_time,
            model_transform,
            &config,
        ); }

        // 2. Bullet3 步进（传入 config 避免内部重复 get_config）
        physics.step_simulation(delta_time, &config);

        // 3. 同步物理结果回骨骼（复用内部缓冲区）
        physics.sync_bones(&mut self.bone_manager);

        // 归还所有权
        self.physics = Some(physics);
    }

    /// 结束物理更新，清除物理骨骼保护
    /// 在 tick_animation 结束时调用
    fn end_physics_update(&mut self) {
        self.bone_manager.clear_physics_bone_indices();
    }

    /// 获取物理调试信息（JSON 格式）
    pub fn get_physics_debug_info(&self) -> String {
        use crate::physics::PhysicsMode;

        if let Some(ref worker) = self.async_physics {
            let [submitted, completed, replaced, worker_ns] = worker.stats();
            return format!("{{\"async\":true,\"stats\":{{\"total_rb\":{},\"joints\":{}}},\"submitted\":{},\"completed\":{},\"replaced\":{},\"worker_ns\":{}}}",
                self.rigid_bodies.len(),self.joints.len(),submitted,completed,replaced,worker_ns);
        }

        if let Some(ref physics) = self.physics {
            let mut info = String::from("{\n");

            // 刚体信息
            info.push_str("  \"rigid_bodies\": [\n");
            for (i, rb) in physics.rigid_bodies.iter().enumerate() {
                let type_str = match rb.physics_mode {
                    PhysicsMode::FollowBone => "FollowBone",
                    PhysicsMode::Physics => "Physics",
                    PhysicsMode::PhysicsWithBone => "PhysicsWithBone",
                };
                let escaped_name = rb.name.replace('\\', "\\\\").replace('"', "\\\"");
                info.push_str(&format!(
                    "    {{\"index\": {}, \"name\": \"{}\", \"type\": \"{}\", \"bone\": {}, \"mass\": {:.3}}}",
                    i, escaped_name, type_str, rb.bone_index, rb.mass
                ));
                if i < physics.rigid_bodies.len() - 1 {
                    info.push_str(",\n");
                } else {
                    info.push_str("\n");
                }
            }
            info.push_str("  ],\n");

            // 统计信息
            let kinematic_count = physics
                .rigid_bodies
                .iter()
                .filter(|rb| rb.physics_mode == PhysicsMode::FollowBone)
                .count();
            let dynamic_count = physics
                .rigid_bodies
                .iter()
                .filter(|rb| rb.physics_mode == PhysicsMode::Physics)
                .count();
            let dynamic_bone_count = physics
                .rigid_bodies
                .iter()
                .filter(|rb| rb.physics_mode == PhysicsMode::PhysicsWithBone)
                .count();

            info.push_str(&format!(
                "  \"stats\": {{\"total_rb\": {}, \"kinematic\": {}, \"dynamic\": {}, \"dynamic_bone\": {}, \"joints\": {}}}\n",
                physics.rigid_bodies.len(), kinematic_count, dynamic_count, dynamic_bone_count, physics.joint_count()
            ));

            info.push_str("}");
            info
        } else {
            String::from("{\"error\": \"no physics\"}")
        }
    }

    // ======== VR 联动 ========

    pub fn set_vr_enabled(&mut self, enabled: bool) {
        self.vr_enabled = enabled;
    }

    pub fn is_vr_enabled(&self) -> bool {
        self.vr_enabled
    }

    pub(crate) fn set_vr_tracking_frame(&mut self, frame: Option<VrTrackingFrame>) {
        self.vr_tracking_frame = frame;
        if let Some(frame) = frame {
            self.vr_tracking_data = frame.to_tracking_packet();
        } else {
            self.vr_tracking_data = [0.0; 21];
        }
    }

    /// 设置 VR 追踪数据（长度必须为 21）
    pub fn set_vr_tracking_data(&mut self, data: &[f32]) {
        if data.len() == 21 {
            self.vr_tracking_data.copy_from_slice(data);
            let arm_ik_calibration = self
                .vr_tracking_frame
                .map(|frame| frame.arm_ik_calibration)
                .unwrap_or_else(ArmIkCalibration::default);
            let body_calibration = self
                .vr_tracking_frame
                .map(|frame| frame.body_calibration)
                .unwrap_or_default();
            self.vr_tracking_frame = Some(VrTrackingFrame::from_tracking_packet(
                &self.vr_tracking_data,
                arm_ik_calibration,
                body_calibration,
            ));
        }
    }

    pub fn set_vr_ik_strength(&mut self, strength: f32) {
        self.vr_ik_strength = strength.clamp(0.0, 1.0);
    }

    pub fn vr_tracking_data(&self) -> &[f32; 21] {
        &self.vr_tracking_data
    }

    pub fn vr_ik_strength(&self) -> f32 {
        self.vr_ik_strength
    }

    pub fn vr_debug_snapshot(&self) -> ModelVrDebugSnapshot {
        ModelVrDebugSnapshot {
            head_local_model: self.vr_debug_state.head_local_model,
            body_anchor_model: self.vr_debug_state.body_anchor_model,
            left_palm_target_model: self.vr_debug_state.left_palm_target_model,
            right_palm_target_model: self.vr_debug_state.right_palm_target_model,
            left_auto_wrist_offset_model: self.vr_debug_state.left_auto_wrist_offset_model,
            right_auto_wrist_offset_model: self.vr_debug_state.right_auto_wrist_offset_model,
            left_wrist_solved_model: self.vr_debug_state.left_wrist_solved_model,
            right_wrist_solved_model: self.vr_debug_state.right_wrist_solved_model,
            left_wrist_error_cm: self.vr_debug_state.left_wrist_error_cm,
            right_wrist_error_cm: self.vr_debug_state.right_wrist_error_cm,
        }
    }

    pub(crate) fn vr_debug_state(&self) -> VrDebugState {
        self.vr_debug_state
    }

    // ======== VR 手部模式 ========

    /// 初始化手部子网格检测（基于骨骼权重判断左/右手归属）
    fn init_hand_detection(&mut self) {
        if self.hand_detection_initialized {
            return;
        }
        self.hand_detection_initialized = true;

        // 收集左/右手骨骼索引
        let left_names = [
            "左腕",
            "左手首",
            "左親指０",
            "左親指１",
            "左親指２",
            "左人指１",
            "左人指２",
            "左人指３",
            "左中指１",
            "左中指２",
            "左中指３",
            "左薬指１",
            "左薬指２",
            "左薬指３",
            "左小指１",
            "左小指２",
            "左小指３",
        ];
        let right_names = [
            "右腕",
            "右手首",
            "右親指０",
            "右親指１",
            "右親指２",
            "右人指１",
            "右人指２",
            "右人指３",
            "右中指１",
            "右中指２",
            "右中指３",
            "右薬指１",
            "右薬指２",
            "右薬指３",
            "右小指１",
            "右小指２",
            "右小指３",
        ];

        let mut left_bones = std::collections::HashSet::new();
        let mut right_bones = std::collections::HashSet::new();

        for name in &left_names {
            if let Some(idx) = self.bone_manager.find_bone_by_name(name) {
                left_bones.insert(idx as i32);
            }
        }
        for name in &right_names {
            if let Some(idx) = self.bone_manager.find_bone_by_name(name) {
                right_bones.insert(idx as i32);
            }
        }

        log::info!(
            "VR 手部检测: 左手骨骼={}, 右手骨骼={}",
            left_bones.len(),
            right_bones.len()
        );

        if left_bones.is_empty() && right_bones.is_empty() {
            self.hand_submesh_flags = vec![0u8; self.submeshes.len()];
            log::warn!("未找到手部骨骼，手部模式不可用");
            return;
        }

        // 对每个子网格，统计顶点的骨骼权重归属
        self.hand_submesh_flags = Vec::with_capacity(self.submeshes.len());

        for submesh in self.submeshes.iter() {
            let begin = submesh.begin_index as usize;
            let count = submesh.index_count as usize;
            let mut left_weight_sum = 0.0f32;
            let mut right_weight_sum = 0.0f32;
            let mut total_weight_sum = 0.0f32;

            for idx_offset in 0..count {
                let index_pos = begin + idx_offset;
                if index_pos >= self.indices.len() {
                    break;
                }
                let vi = self.indices[index_pos] as usize;
                if vi >= self.weights.len() {
                    continue;
                }

                // 提取该顶点的骨骼索引和权重
                let pairs: Vec<(i32, f32)> = match &self.weights[vi] {
                    VertexWeight::Bdef1 { bone } => vec![(*bone, 1.0)],
                    VertexWeight::Bdef2 { bones, weight } => {
                        vec![(bones[0], *weight), (bones[1], 1.0 - *weight)]
                    }
                    VertexWeight::Bdef4 { bones, weights } | VertexWeight::VrmBdef4 { bones, weights, .. } => {
                        (0..4).map(|j| (bones[j], weights[j])).collect()
                    }
                    VertexWeight::Sdef { bones, weight, .. } => {
                        vec![(bones[0], *weight), (bones[1], 1.0 - *weight)]
                    }
                    VertexWeight::Qdef { bones, weights } => {
                        (0..4).map(|j| (bones[j], weights[j])).collect()
                    }
                };

                for (bone_id, w) in &pairs {
                    total_weight_sum += w;
                    if left_bones.contains(bone_id) {
                        left_weight_sum += w;
                    }
                    if right_bones.contains(bone_id) {
                        right_weight_sum += w;
                    }
                }
            }

            // 阈值：超过 60% 权重属于某只手则标记
            let flag = if total_weight_sum > 0.0 {
                let left_ratio = left_weight_sum / total_weight_sum;
                let right_ratio = right_weight_sum / total_weight_sum;
                if left_ratio > 0.6 {
                    1u8
                } else if right_ratio > 0.6 {
                    2u8
                } else {
                    0u8
                }
            } else {
                0u8
            };

            self.hand_submesh_flags.push(flag);

            if flag != 0 {
                let mat_name = self
                    .materials
                    .get(submesh.material_id as usize)
                    .map(|m| m.name.as_str())
                    .unwrap_or("?");
                let side = if flag == 1 { "左手" } else { "右手" };
                log::info!(
                    "  [{}] submesh={}, material={}",
                    side,
                    self.hand_submesh_flags.len() - 1,
                    mat_name
                );
            }
        }
    }

    /// 设置 VR 手部渲染模式
    /// mode: 0=全身（恢复）, 1=仅左手, 2=仅右手
    pub fn set_vr_hand_mode(&mut self, mode: u8) {
        if !self.hand_detection_initialized {
            self.init_hand_detection();
        }

        let old_mode = self.vr_hand_mode;
        self.vr_hand_mode = mode;

        if mode == old_mode {
            return;
        }

        self.refresh_effective_material_visibility();
    }

    pub fn memory_usage(&self) -> u64 {
        use std::mem::size_of;
        let mut total: u64 = 0;

        // 静态数据
        total += (self.vertices.capacity() * size_of::<RuntimeVertex>()) as u64;
        total += (self.indices.capacity() * size_of::<u32>()) as u64;
        total += (self.weights.capacity() * size_of::<VertexWeight>()) as u64;
        total += (self.materials.capacity() * size_of::<MmdMaterial>()) as u64;
        total += (self.submeshes.capacity() * size_of::<SubMesh>()) as u64;
        // texture_paths: 每个 String 有堆分配
        for s in self.texture_paths.iter() {
            total += s.capacity() as u64;
        }
        total += (self.texture_paths.capacity() * size_of::<String>()) as u64;

        // PMX 原始数据（刚体/关节）
        total +=
            (self.rigid_bodies.capacity() * size_of::<mmd::pmx::rigid_body::RigidBody>()) as u64;
        total += (self.joints.capacity() * size_of::<mmd::pmx::joint::Joint>()) as u64;

        // 运行时更新缓冲区
        total += (self.update_positions.capacity() * size_of::<Vec3>()) as u64;
        total += (self.update_normals.capacity() * size_of::<Vec3>()) as u64;
        total += (self.update_uvs.capacity() * size_of::<Vec2>()) as u64;
        total += (self.update_positions_raw.capacity() * size_of::<f32>()) as u64;
        total += (self.update_normals_raw.capacity() * size_of::<f32>()) as u64;
        total += (self.update_uvs_raw.capacity() * size_of::<f32>()) as u64;

        // GPU 蒙皮缓冲区
        total += (self.bone_indices.capacity() * size_of::<i32>()) as u64;
        total += (self.bone_weights.capacity() * size_of::<f32>()) as u64;
        total += (self.original_positions.capacity() * size_of::<f32>()) as u64;
        total += (self.original_normals.capacity() * size_of::<f32>()) as u64;

        // GPU Morph 缓冲区（可能非常大）
        total += (self.gpu_morph_offsets.capacity() * size_of::<f32>()) as u64;
        total += (self.gpu_morph_weights.capacity() * size_of::<f32>()) as u64;
        total += (self.vertex_morph_indices.capacity() * size_of::<usize>()) as u64;

        // GPU UV Morph 缓冲区
        total += (self.gpu_uv_morph_offsets.capacity() * size_of::<f32>()) as u64;
        total += (self.gpu_uv_morph_weights.capacity() * size_of::<f32>()) as u64;
        total += (self.uv_morph_indices.capacity() * size_of::<usize>()) as u64;

        // 材质 Morph 结果缓存
        total += (self.material_morph_results_flat_cache.capacity() * size_of::<f32>()) as u64;

        // 物理缓冲区
        total += (self.physics_bone_transforms_buf.capacity() * size_of::<Mat4>()) as u64;
        total += (self.transition_matrices.capacity() * size_of::<Mat4>()) as u64;
        total += ((self.pz_original_skinning.capacity() + self.pz_camera_skinning.capacity()) * size_of::<Mat4>()) as u64;

        // 材质可见性
        total += (self.material_visible.capacity() * size_of::<bool>()) as u64;
        total += (self.head_submesh_flags.capacity() * size_of::<bool>()) as u64;

        // 子系统估算
        total += self.bone_manager.memory_usage();
        total += self.morph_manager.memory_usage();

        // VPD 骨骼覆盖
        total += (self.vpd_bone_overrides.capacity()
            * (size_of::<usize>() + size_of::<(Vec3, Quat)>())) as u64;
        total += (self.additive_bone_transforms.capacity()
            * (size_of::<usize>() + size_of::<(Vec3, Quat, Vec3)>())) as u64;

        total
    }
}

fn java_tracking_input_from_packet(packet: &[f32; 21]) -> VrmTrackingInput {
    VrmTrackingInput {
        head: java_tracked_pose_from_slice(&packet[0..7]),
        right_hand: java_tracked_pose_from_slice(&packet[7..14]),
        left_hand: java_tracked_pose_from_slice(&packet[14..21]),
    }
}

fn java_tracked_pose_from_slice(values: &[f32]) -> TrackedPose {
    let rotation = Quat::from_xyzw(values[3], values[4], values[5], values[6]);
    let valid = rotation.length_squared() > 1e-6;

    TrackedPose {
        position: Vec3::new(values[0], values[1], values[2]),
        orientation: if valid {
            rotation.normalize()
        } else {
            Quat::IDENTITY
        },
        valid,
    }
}

impl Default for MmdModel {
    fn default() -> Self {
        Self::new()
    }
}

fn normalized_material_visibility(source: &[bool], material_count: usize) -> Vec<bool> {
    if source.len() == material_count {
        return source.to_vec();
    }

    let mut visible = vec![true; material_count];
    for (index, value) in source.iter().copied().enumerate().take(material_count) {
        visible[index] = value;
    }
    visible
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skeleton::BoneLink;
    use crate::vr::{VrTrackedPose, XR_TO_MODEL_SCALE};
    use crate::vrm_runtime::{ArmIkHandCalibration, BodyTrackingCalibration};

    fn root_morph_model() -> MmdModel {
        use crate::morph::{Morph, MorphType, BoneMorphOffset, GroupMorphOffset};
        let mut model = MmdModel::new();
        model.bone_manager.add_bone(BoneLink::new("root-with-any-name".into()));
        let mut child = BoneLink::new("child".into());
        child.parent_index = 0;child.initial_position = Vec3::Y;
        model.bone_manager.add_bone(child);model.bone_manager.build_hierarchy();
        for (name, bone, y) in [("height", 0, 0.64), ("local", 1, 0.3)] {
            let mut morph = Morph::new(name.into(), MorphType::Bone);
            morph.bone_offsets.push(BoneMorphOffset {bone_index: bone,
                translation: Vec3::Y*y, rotation: glam::Vec4::W});
            model.morph_manager.add_morph(morph);
        }
        let mut group = Morph::new("group".into(),MorphType::Group);
        group.group_offsets.push(GroupMorphOffset {morph_index: 0,influence: 0.5});
        model.morph_manager.add_morph(group);
        let mut flip = Morph::new("flip".into(),MorphType::Flip);
        flip.group_offsets.push(GroupMorphOffset {morph_index: 2,influence: 0.4});
        flip.group_offsets.push(GroupMorphOffset {morph_index: 0,influence: 0.75});
        model.morph_manager.add_morph(flip);
        model
    }

    #[test]
    fn idle_pose_shares_assets_and_owns_animation_state() {
        let mut source = MmdModel::new();
        source.vertices = vec![RuntimeVertex {position: Vec3::ZERO, normal: Vec3::Y, uv: Vec2::ZERO}].into();
        source.weights = vec![VertexWeight::Bdef1 {bone: -1}].into();
        source.indices = vec![0, 0, 0].into();
        source.materials = vec![MmdMaterial::default()].into();
        source.texture_paths = vec!["texture.png".to_owned()].into();
        let mut morph = crate::morph::Morph::new("expression".to_owned(), crate::morph::MorphType::Vertex);
        morph.vertex_offsets = vec![crate::morph::VertexMorphOffset { vertex_index: 0, offset: Vec3::X }].into();
        morph.set_weight(0.5);
        source.morph_manager.add_morph(morph);
        let mut idle = source.fork_idle_pose().finish_idle_pose();
        assert!(Arc::ptr_eq(&source.vertices, &idle.vertices));
        assert!(Arc::ptr_eq(&source.weights, &idle.weights));
        assert!(Arc::ptr_eq(&source.indices, &idle.indices));
        assert!(Arc::ptr_eq(&source.materials, &idle.materials));
        assert!(Arc::ptr_eq(&source.texture_paths, &idle.texture_paths));
        assert!(Arc::ptr_eq(&source.morph_manager.get_morph(0).unwrap().vertex_offsets,
                           &idle.morph_manager.get_morph(0).unwrap().vertex_offsets));
        assert_eq!(idle.morph_manager.get_morph_weight(0), 0.0);
        idle.morph_manager.set_morph_weight(0, 1.0);
        assert_eq!(source.morph_manager.get_morph_weight(0), 0.5);
        drop(source);
        idle.update();
        assert_eq!(idle.vertex_count(), 1);
    }

    #[test]
    fn pz_root_morph_group_flip_and_animation_motion() {
        let mut model = root_morph_model();
        assert!(model.set_pz_root_morph_placement(true));
        for (weights, expected) in [([0.0,0.0,0.5,0.0],0.16),
            ([0.25,0.0,1.0,0.0],0.48),([0.0,1.0,0.0,0.25],0.128),
            ([0.0,0.0,0.0,0.75],0.48),([0.0;4],0.0),([0.0005,0.0,0.0,0.0],0.0)] {
            assert!((model.predict_pz_root_morph_height(&weights)-expected).abs()<1e-6);
            model.begin_animation();model.morph_manager.reset_all_weights();
            for (i,w) in weights.iter().enumerate(){model.morph_manager.set_morph_weight(i,*w);}
            // Real root animation and local bone Morph must survive extraction.
            model.bone_manager.get_bone_mut(0).unwrap().animation_translate = Vec3::new(2.0,3.0,-4.0);
            model.update_morph_animation();
            assert!((model.pz_root_morph_height-expected).abs()<1e-6);
            assert!((model.bone_manager.get_bone(0).unwrap().animation_translate-Vec3::new(2.0,3.0,-4.0)).length()<1e-6);
            assert!((model.bone_manager.get_bone(1).unwrap().animation_translate.y-0.3*weights[1]).abs()<1e-6);
        }
        // Opt-in only: callers using upstream behavior retain the root Morph.
        model.set_pz_root_morph_placement(false);model.begin_animation();
        model.morph_manager.set_morph_weight(0,1.0);model.update_morph_animation();
        assert!((model.bone_manager.get_bone(0).unwrap().animation_translate.y-0.64).abs()<1e-6);
    }

    #[test]
    fn pz_root_morph_mixed_or_disconnected_rigs_stay_native() {
        let mut model = root_morph_model();assert!(model.set_pz_root_morph_placement(true));
        let weights = [1.0,0.0,0.0,0.0];
        model.morph_manager.get_morph_mut(0).unwrap().bone_offsets[0].translation.x = 0.1;
        assert_eq!(model.predict_pz_root_morph_height(&weights),0.0);
        model.morph_manager.get_morph_mut(0).unwrap().bone_offsets[0].translation.x = 0.0;
        model.morph_manager.get_morph_mut(0).unwrap().bone_offsets[0].rotation = glam::Vec4::from_array(Quat::from_rotation_x(0.1).to_array());
        assert_eq!(model.predict_pz_root_morph_height(&weights),0.0);
        // A separate root must never be moved with the rest of the model.
        model.bone_manager.add_bone(BoneLink::new("disconnected".into()));
        assert!(!model.set_pz_root_morph_placement(true));
        assert_eq!(model.predict_pz_root_morph_height(&weights),0.0);
        let mut model = root_morph_model();
        model.bone_manager.get_bone_mut(1).unwrap().parent_index=1;
        assert!(!model.set_pz_root_morph_placement(true));
        let mut model = root_morph_model();
        let child = model.bone_manager.get_bone_mut(1).unwrap();
        child.flags.insert(crate::skeleton::BoneFlags::APPEND_TRANSLATE);
        child.append_config=Some(crate::skeleton::AppendConfig {parent:0,rate:0.5});
        assert!(!model.set_pz_root_morph_placement(true));
    }

    #[test]
    fn pz_root_morph_vmd_replacement_additive_preserves_root_motion() {
        use crate::animation::{Motion,BoneKeyframe,MorphKeyframe};
        let mut model = root_morph_model();assert!(model.set_pz_root_morph_placement(true));
        let mut motion = Motion::new();
        motion.insert_bone_keyframe("root-with-any-name",BoneKeyframe::with_transform(0,Vec3::new(1.0,2.0,3.0),Quat::IDENTITY));
        motion.insert_morph_keyframe("group",MorphKeyframe::new(0,0.5));
        let clip = Arc::new(VmdAnimation::from_motion(motion));
        model.pz_manual_morphs = vec![(0,1.0),(2,0.0)];
        model.pz_vmd_layers = vec![(clip.clone(),0.0,false)];
        model.tick_animation_measured(0.0,false,false);
        assert!((model.pz_root_morph_height-0.16).abs()<1e-6);
        assert!((model.bone_manager.get_bone(0).unwrap().animation_translate.y-2.0).abs()<1e-6);
        model.pz_vmd_layers = vec![(clip,0.0,true)];
        model.tick_animation_measured(0.0,false,false);
        assert!((model.pz_root_morph_height-0.8).abs()<1e-6);
        assert!((model.bone_manager.get_bone(0).unwrap().animation_translate.y-2.0).abs()<1e-6);
    }

    #[test]
    fn pz_manual_playback_morph_baseline_sparse_tracks_and_policy_reset() {
        use crate::animation::{Motion, BoneKeyframe, MorphKeyframe};
        let mut model = root_morph_model();assert!(model.set_pz_root_morph_placement(true));
        model.pz_manual_morphs = vec![(0,0.25),(1,0.1),(2,0.6),(3,0.0)];
        let mut earlier = Motion::new();
        earlier.insert_morph_keyframe("flip",MorphKeyframe::new(0,1.0));
        let earlier = Arc::new(VmdAnimation::from_motion(earlier));
        let mut last = Motion::new();
        last.insert_bone_keyframe("root-with-any-name",BoneKeyframe::with_transform(0,Vec3::Y*2.0,Quat::IDENTITY));
        last.insert_morph_keyframe("local",MorphKeyframe::new(0,0.4));
        let last = Arc::new(VmdAnimation::from_motion(last));
        let mut additive = Motion::new();
        additive.insert_morph_keyframe("group",MorphKeyframe::new(0,0.5));
        let additive = Arc::new(VmdAnimation::from_motion(additive));
        // Alternate explicit playback and the original automatic/action policy on one model.
        for preserve in [false,true,true,false,true,false] {
            model.pz_preserve_manual_morphs=preserve;
            model.pz_vmd_layers=vec![(earlier.clone(),0.0,false),(last.clone(),0.0,false),(additive.clone(),0.0,true)];
            for _ in 0..3 {
                model.tick_animation_measured(0.0,false,false);
                assert!((model.pz_root_morph_height-if preserve {0.48} else {0.16}).abs()<1e-6);
                assert!((model.morph_manager.get_morph_weight(1)-0.4).abs()<1e-6); // same name belongs to VMD
                assert_eq!(model.morph_manager.get_morph_weight(3),0.0); // previous replacement cannot leak
                assert!((model.bone_manager.get_bone(0).unwrap().animation_translate.y-2.0).abs()<1e-6);
            }
        }
        model.pz_vmd_layers.clear();model.pz_preserve_manual_morphs=false;
        model.tick_animation_measured(0.0,false,false);
        assert!((model.pz_root_morph_height-0.352).abs()<1e-6);
        assert!((model.morph_manager.get_morph_weight(1)-0.1).abs()<1e-6);
    }

    fn leg_ik_policy_model() -> (MmdModel, Vec<usize>) {
        use crate::skeleton::{BoneFlags, IkConfig, IkLink};
        let mut model = MmdModel::new();
        let mut joints = Vec::new();
        // Every spelling, both sides, and an unrelated IK. Include post-physics IK.
        for (n, name) in ["左足ＩＫ", "右足ＩＫ", "左つま先ＩＫ", "右つま先ＩＫ",
            "左足IK", "右足IK", "左つま先IK", "右つま先IK", "腕IK"].iter().enumerate() {
            let at = model.bone_manager.bone_count();
            joints.push(at);
            let origin = Vec3::new(n as f32 * 4.0, 0.0, 0.0);
            let mut joint = BoneLink::new(format!("joint{n}"));
            joint.initial_position = origin;
            if n % 2 != 0 { joint.flags.insert(BoneFlags::DEFORM_AFTER_PHYSICS); }
            model.bone_manager.add_bone(joint);
            let mut end = BoneLink::new(format!("end{n}"));
            end.parent_index = at as i32;
            end.initial_position = origin + Vec3::Y;
            if n % 2 != 0 { end.flags.insert(BoneFlags::DEFORM_AFTER_PHYSICS); }
            model.bone_manager.add_bone(end);
            let mut controller = BoneLink::new(name.to_string());
            controller.initial_position = origin + Vec3::X;
            controller.flags.insert(BoneFlags::IK);
            if n % 2 != 0 { controller.flags.insert(BoneFlags::DEFORM_AFTER_PHYSICS); }
            controller.ik_config = Some(IkConfig { target_bone: (at + 1) as i32,
                iterations: 20, limit_angle: std::f32::consts::PI,
                links: vec![IkLink { bone_index: at as i32, has_limits: false,
                    limit_min: Vec3::ZERO, limit_max: Vec3::ZERO }] });
            model.bone_manager.add_bone(controller);
        }
        model.bone_manager.build_hierarchy();
        (model, joints)
    }

    fn ik_switch_animation(name: &str, enabled: bool) -> Arc<VmdAnimation> {
        // Exercise the real VMD IK reader instead of constructing private keyframes.
        let mut bytes = vec![0u8; 50];
        bytes[..25].copy_from_slice(b"Vocaloid Motion Data 0002");
        for _ in 0..5 { bytes.extend_from_slice(&0u32.to_le_bytes()); }
        let (encoded, _, _) = encoding_rs::SHIFT_JIS.encode(name);
        let mut field = [0u8; 20];
        field[..encoded.len()].copy_from_slice(&encoded);
        bytes.extend_from_slice(&3u32.to_le_bytes());
        for (frame, state) in [(0u32, enabled), (10u32, !enabled), (20u32, enabled)] {
            bytes.extend_from_slice(&frame.to_le_bytes());
            bytes.push(1); // visible
            bytes.extend_from_slice(&1u32.to_le_bytes());
            bytes.extend_from_slice(&field);
            bytes.push(u8::from(state));
        }
        Arc::new(VmdAnimation::from_vmd_file(crate::animation::VmdFile::load_from_bytes(&bytes).unwrap()))
    }

    #[test]
    fn pz_fk_leg_ik_policy_replacement_additive_and_calibration() {
        let (mut model, joints) = leg_ik_policy_model();
        let empty = Arc::new(VmdAnimation::from_motion(crate::animation::Motion::new()));
        let off = ik_switch_animation("左足ＩＫ", false);
        let on = ik_switch_animation("左足ＩＫ", true);
        // Reuse the same model to catch stale IK rotations and per-frame reset bugs.
        for (suppressed, layers, expected) in [
            (false, vec![], true), // upstream/calibration
            (true, vec![], false),
            (true, vec![(on.clone(), 0.0, true)], false),
            (true, vec![(empty.clone(), 0.0, false)], true),
            (true, vec![(off.clone(), 0.0, false), (on.clone(), 0.0, true)], true),
            (true, vec![], false), // stop/end/wait restores FK without residue
            (false, vec![], true), // calibration remains possible after playback
        ] {
            model.pz_suppress_leg_ik = suppressed;
            let explicit_off = layers.iter().any(|(clip, _, add)| !add && Arc::ptr_eq(clip, &off));
            model.pz_vmd_layers = layers;
            for _ in 0..2 {
                model.tick_animation_internal(0.0, false);
                // Model without Bullet still exercises post-physics solving explicitly.
                model.update_node_animation(true);
                for (n, &index) in joints.iter().enumerate() {
                    let q = model.bone_manager.get_bone(index).unwrap().ik_rotate;
                    let moved = q.dot(Quat::IDENTITY).abs() < 0.999;
                    assert_eq!(moved, n == 8 || expected && !(n == 0 && explicit_off), "joint {n}");
                }
            }
        }
        for (frame, enabled) in [(0.0, false), (10.0, true), (20.0, false), (10.0, true)] {
            model.pz_suppress_leg_ik = true;
            model.pz_vmd_layers = vec![(off.clone(), frame, false), (on.clone(), frame, true)];
            model.tick_animation_internal(0.0, false);
            let moved = model.bone_manager.get_bone(joints[0]).unwrap().ik_rotate.dot(Quat::IDENTITY).abs() < 0.999;
            assert_eq!(moved, enabled, "replacement IK keyframe at {frame}");
        }
        // The last replacement restores defaults; earlier replacement switches cannot leak.
        model.pz_vmd_layers = vec![(off, 0.0, false), (empty, 0.0, false)];
        model.tick_animation_internal(0.0, true);
        assert!(model.bone_manager.get_bone(joints[0]).unwrap().ik_rotate.dot(Quat::IDENTITY).abs() < 0.999);
    }

    #[test]
    fn character_window_geometry_preserves_primary_pose_and_group_vertex_morphs() {
        use crate::morph::{Morph, MorphType, VertexMorphOffset, GroupMorphOffset};
        let mut model = make_neck_head_test_model("Neck", 0);
        model.vertices = vec![RuntimeVertex {position: Vec3::new(0.1,1.8,0.2),normal: Vec3::Z,uv: Vec2::ZERO}].into();
        model.weights = vec![VertexWeight::Bdef1{bone:1}].into();
        model.update_positions = vec![Vec3::ZERO];model.update_normals=vec![Vec3::ZERO];model.update_uvs=vec![Vec2::ZERO];
        let mut vertex = Morph::new("face".into(),MorphType::Vertex);
        Arc::make_mut(&mut vertex.vertex_offsets).push(VertexMorphOffset{vertex_index:0,offset:Vec3::new(0.1,0.2,0.3)});
        vertex.weight=0.25;
        model.morph_manager.add_morph(vertex);
        let mut group = Morph::new("group".into(),MorphType::Group);
        group.group_offsets.push(GroupMorphOffset{morph_index:0,influence:0.5});group.weight=0.5;
        model.morph_manager.add_morph(group);
        model.begin_animation();model.update_morph_animation();model.update_node_animation(false);model.update_node_animation(true);model.end_animation();
        model.set_first_person_presentation(true,true);model.update();
        let primary=model.update_positions_raw.clone();
        let matrices=model.bone_manager.get_skinning_matrices().to_vec();
        let mut secondary=vec![0.0;6];assert!(model.copy_character_window_geometry(&mut secondary));
        let expected=model.camera_skinning_matrices()[1].transform_point3(Vec3::new(0.15,1.9,0.35));
        assert!(Vec3::from_slice(&secondary[..3]).abs_diff_eq(expected,1e-6));
        assert!(Vec3::from_slice(&secondary[3..]).abs_diff_eq(Vec3::Z,1e-6));
        assert!(!Vec3::from_slice(&primary).abs_diff_eq(expected,0.01));
        assert_eq!(primary,model.update_positions_raw);assert_eq!(matrices,model.bone_manager.get_skinning_matrices());
        assert!(!model.copy_character_window_geometry(&mut [0.0;5]));
        let repeat=secondary.clone();assert!(model.copy_character_window_geometry(&mut secondary));assert_eq!(repeat,secondary);
        let frozen=model.capture_window_geometry_frame();
        assert_eq!(frozen.vertex_count(),1);assert!(!frozen.evaluate(&mut [0.0;5]));
        let mut background=vec![0.0;6];assert!(frozen.evaluate(&mut background));assert_eq!(background,secondary);
        model.morph_manager.get_morph_mut(0).unwrap().weight=0.0;
        model.set_first_person_presentation(false,false);model.update();drop(model);
        let result=std::thread::spawn(move||{let mut result=vec![0.0;6];assert!(frozen.evaluate(&mut result));result}).join().unwrap();
        assert_eq!(result,secondary);
    }

    #[test]
    fn late_arm_subset_uses_current_palette_and_interpolated_morphs_without_live_model() {
        let weights=vec![VertexWeight::Bdef1{bone:0},
            VertexWeight::Bdef2{bones:[0,1],weight:0.35},
            VertexWeight::Bdef4{bones:[0,1,0,1],weights:[0.1,0.2,0.3,0.4]},
            VertexWeight::Sdef{bones:[0,1],weight:0.4,c:Vec3::new(0.1,0.2,0.3),r0:Vec3::X,r1:Vec3::Y},
            VertexWeight::Qdef{bones:[0,1,0,1],weights:[0.1,0.2,0.3,0.4]}];
        let vrm_skin = Arc::new(crate::model::vrm_mesh::VrmSkinLookup::build(&weights));
        let source=Arc::new(WindowGeometrySource{
            vertices:(0..5).map(|i|RuntimeVertex{position:Vec3::new(i as f32,1.0,0.2),normal:Vec3::Y,uv:Vec2::ZERO}).collect::<Vec<_>>().into(),
            weights:weights.into(),vrm_skin,normal_morphs:vec![],morphs:vec![vec![(1,Vec3::X),(3,Vec3::Z),(4,Vec3::Y)].into_iter()
                .map(|(vertex_index,offset)| crate::morph::VertexMorphOffset {vertex_index,offset}).collect::<Vec<_>>().into()]});
        let a=WindowGeometryFrame{source:source.clone(),matrices:vec![Mat4::IDENTITY;2],effective:vec![0.2],normals:vec![Vec3::Y;5]};
        let b=WindowGeometryFrame{source:source.clone(),matrices:vec![Mat4::IDENTITY;2],effective:vec![0.8],normals:vec![Vec3::Y;5]};
        let live=vec![Mat4::from_rotation_translation(Quat::from_rotation_z(0.8),Vec3::X),
            Mat4::from_rotation_translation(Quat::from_rotation_y(-0.5),Vec3::Z)];
        let ids=[0,1,3,4];let mut result=[0.0;24];
        assert!(b.evaluate_late_arms(&a,0.25,&ids,&live,&mut result));
        for (slot,&id) in ids.iter().enumerate(){
            let mut position=source.vertices[id as usize].position;
            for entry in source.morphs[0].iter(){if entry.vertex_index==id as u32{position+=entry.offset*0.35;}}
            let (p,n)=compute_vertex_skinning(position,Vec3::Y,&source.weights[id as usize],&live);
            assert!(Vec3::from_slice(&result[slot*6..]).abs_diff_eq(Vec3::new(-p.x,p.y,p.z),1e-6));
            assert!(Vec3::from_slice(&result[slot*6+3..]).abs_diff_eq(Vec3::new(-n.x,n.y,n.z),1e-6));
        }
        assert!(!b.evaluate_late_arms(&a,0.25,&[1,0,3,4],&live,&mut result));
        assert!(!b.evaluate_late_arms(&a,0.25,&[0,1,3,7],&live,&mut result));
        assert_eq!(b.matrices,vec![Mat4::IDENTITY;2]);
    }

    fn make_neck_head_test_model(neck_name: &str, head_parent: i32) -> MmdModel {
        let mut model = MmdModel::new();
        let mut neck = BoneLink::new(neck_name.to_string());
        neck.initial_position = Vec3::new(0.0, 1.5, 0.0);
        model.bone_manager.add_bone(neck);
        let mut head = BoneLink::new("Head".to_string());
        head.initial_position = Vec3::new(0.0, 1.7, 0.0);
        head.parent_index = head_parent;
        model.bone_manager.add_bone(head);
        model.bone_manager.build_hierarchy();
        model
    }

    #[test]
    fn first_person_presentation_keeps_camera_physics_and_restores_render_pose() {
        let mut model = make_neck_head_test_model("Neck", 0);
        let mut eye = BoneLink::new("Eye_L".to_string());
        eye.parent_index = 1;
        eye.initial_position = Vec3::new(-0.05, 1.75, 0.1);
        model.bone_manager.add_bone(eye);
        let mut arm = BoneLink::new("Arm".to_string());
        arm.initial_position = Vec3::new(0.3, 1.4, 0.0);
        model.bone_manager.add_bone(arm);
        model.bone_manager.build_hierarchy();
        model.begin_animation();
        model.bone_manager.set_bone_rotation(0, Quat::from_euler(glam::EulerRot::YXZ, 0.2, -0.6, 0.1));
        model.bone_manager.set_bone_rotation(1, Quat::from_euler(glam::EulerRot::YXZ, -0.1, 0.4, -0.05));
        model.update_node_animation(false);
        model.update_node_animation(true);
        let original = model.bone_manager.get_skinning_matrices().to_vec();
        let physics_head = model.bone_manager.get_global_transform(1);
        model.set_first_person_presentation(true, false);
        let eye_position = model.camera_eye_tail_midpoint();
        let visible = model.bone_manager.get_skinning_matrices().to_vec();
        for root in [0, 1] {
            let global = visible[root] * Mat4::from_translation(model.bone_manager.get_bone(root).unwrap().initial_position);
            let local = if root == 1 {
                (visible[0] * Mat4::from_translation(Vec3::new(0.0, 1.5, 0.0))).inverse() * global
            } else { global };
            let (_, rotation, _) = local.to_scale_rotation_translation();
            assert!(rotation.to_euler(glam::EulerRot::YXZ).1.abs() < 1e-6);
        }
        assert!(model.bone_manager.get_global_transform(1).abs_diff_eq(physics_head, 1e-6));
        model.set_head_angle(1.0, 0.5, 0.3); // Explicit view pitch remains after animation filtering.
        let following_eye = model.camera_eye_tail_midpoint();
        assert!(following_eye.distance(eye_position) > 0.01);
        model.set_first_person_presentation(true, true);
        assert!(model.camera_eye_tail_midpoint().abs_diff_eq(following_eye, 1e-6));
        assert!(model.bone_manager.get_skinning_matrices()[3].abs_diff_eq(original[3], 1e-6));
        let neck_matrix = model.bone_manager.get_skinning_matrices()[0];
        let pivot = visible[0].transform_point3(Vec3::new(0.0, 1.5, 0.0));
        let delta = Mat4::from_translation(pivot) * Mat4::from_scale(Vec3::splat(0.0001)) * Mat4::from_translation(-pivot);
        assert!(neck_matrix.abs_diff_eq(delta * visible[0], 1e-6));
        let (vertex, normal) = compute_vertex_skinning(Vec3::new(0.1, 1.8, 0.1), Vec3::Y,
            &VertexWeight::Bdef1 { bone: 1 }, model.bone_manager.get_skinning_matrices());
        assert!(vertex.distance(pivot) < 0.0001 && normal.is_finite());
        model.set_first_person_presentation(false, false);
        for (actual, expected) in model.bone_manager.get_skinning_matrices().iter().zip(original) {
            assert!(actual.abs_diff_eq(expected, 1e-6));
        }
    }

    #[test]
    fn first_person_head_target_preserves_animated_neck_side_branches() {
        let mut model = make_neck_head_test_model("Neck", 0);
        let mut arm = BoneLink::new("Clavicle".into());
        arm.parent_index = 0;
        arm.initial_position = Vec3::new(0.25, 1.4, 0.0);
        model.bone_manager.add_bone(arm);
        let mut hand = BoneLink::new("Hand".into());
        hand.parent_index = 2;
        hand.initial_position = Vec3::new(0.6, 1.25, 0.4);
        model.bone_manager.add_bone(hand);
        let mut eye = BoneLink::new("Eye_L".into());
        eye.parent_index = 1;
        eye.initial_position = Vec3::new(-0.05, 1.75, 0.1);
        model.bone_manager.add_bone(eye);
        model.bone_manager.build_hierarchy();
        model.begin_animation();
        model.bone_manager.set_bone_rotation(0, Quat::from_euler(glam::EulerRot::YXZ, 0.8, -0.6, 0.1));
        model.bone_manager.set_bone_rotation(1, Quat::from_euler(glam::EulerRot::YXZ, -0.3, 0.4, -0.2));
        model.bone_manager.set_bone_rotation(2, Quat::from_rotation_z(0.5));
        model.update_node_animation(false);
        model.update_node_animation(true);
        let original = model.bone_manager.get_skinning_matrices().to_vec();
        let physics_head = model.bone_manager.get_global_transform(1);
        let bind_yaw = 0.1;
        let bind_forward = Quat::from_rotation_y(bind_yaw) * Vec3::Z;
        for target in [Quat::IDENTITY, Quat::from_euler(glam::EulerRot::YXZ, -2.1, 1.2, 0.0)] {
            model.set_first_person_head_target(false, 0.3, bind_yaw, target);
            let visible = model.camera_skinning_matrices().to_vec();
            let eye = model.camera_eye_tail_midpoint();
            assert!(visible[1].transform_vector3(bind_forward).normalize().abs_diff_eq(target * Vec3::Z, 1e-5));
            assert!(!visible[4].abs_diff_eq(original[4], 1e-3));
            assert_eq!(model.bone_manager.get_global_transform(1), physics_head);
            for index in [2, 3] { assert_eq!(visible[index], original[index]); }
            model.set_first_person_head_target(true, 0.3, bind_yaw, target);
            let hidden = model.bone_manager.get_skinning_matrices();
            assert!(hidden[1].x_axis.length() < 0.001);
            assert!(hidden[4].x_axis.length() < 0.001);
            for index in [2, 3] { assert_eq!(hidden[index], original[index]); }
            assert!(model.camera_eye_tail_midpoint().abs_diff_eq(eye, 1e-6));
        }
        model.set_first_person_presentation(true, false);
        assert!(model.pz_head_target.is_none());
        model.set_first_person_presentation(false, false);
        assert_eq!(model.bone_manager.get_skinning_matrices(), original);
    }

    #[test]
    fn first_person_presentation_preserves_view_pitch_after_removing_animation_pitch() {
        for (neck_name, parent) in [("Neck", 0), ("Root", 0), ("Neck", -1)] {
            let mut model = make_neck_head_test_model(neck_name, parent);
            model.begin_animation();
            model.bone_manager.set_bone_rotation(0, Quat::from_rotation_x(-0.6));
            model.bone_manager.set_bone_rotation(1, Quat::from_rotation_x(0.4));
            model.update_node_animation(false);
            model.update_node_animation(true);
            model.set_first_person_presentation(true, false);
            let filtered = model.bone_manager.get_skinning_matrices().to_vec();
            model.set_first_person_presentation(false, false);
            model.set_neck_head_angle(25_f32.to_radians(), 25_f32.to_radians(), 0.2);
            model.set_first_person_presentation(true, false);
            let (neck_angle, head_angle) = if neck_name == "Neck" && parent == 0 {
                (25_f32.to_radians(), 25_f32.to_radians())
            } else { (0.0, 50_f32.to_radians()) };
            let neck_global = filtered[0] * Mat4::from_translation(Vec3::new(0.0, 1.5, 0.0));
            let delta = neck_global * Mat4::from_rotation_x(neck_angle) * neck_global.inverse();
            let head_global = delta * filtered[1] * Mat4::from_translation(Vec3::new(0.0, 1.7, 0.0));
            let head_delta = head_global * Mat4::from_quat(Quat::from_euler(glam::EulerRot::XYZ,
                head_angle, 0.2, 0.0)) * head_global.inverse();
            assert!(model.bone_manager.get_skinning_matrices()[0].abs_diff_eq(delta * filtered[0], 1e-6));
            assert!(model.bone_manager.get_skinning_matrices()[1].abs_diff_eq(head_delta * delta * filtered[1], 1e-6));
            assert!(model.camera_skinning_matrices()[1].abs_diff_eq(head_delta * delta * filtered[1], 1e-6));
        }
    }

    #[test]
    fn first_person_presentation_falls_back_to_head_and_never_accumulates_scale() {
        for (name, parent) in [("Root", 0), ("Neck", -1)] {
            let mut model = make_neck_head_test_model(name, parent);
            model.set_first_person_presentation(true, true);
            for _ in 0..4 {
                model.tick_animation_no_skinning(0.0);
                let m = model.bone_manager.get_skinning_matrices();
                assert!((m[1].x_axis.truncate().length() - 0.0001).abs() < 1e-8);
                assert!(m[0].abs_diff_eq(Mat4::IDENTITY, 1e-6));
                assert!(model.camera_skinning_matrices()[1].abs_diff_eq(Mat4::IDENTITY, 1e-6));
            }
            model.transition_layer_to(0, None, 0.2);
            assert!(model.transition_matrices[1].abs_diff_eq(Mat4::IDENTITY, 1e-6));
            model.tick_animation_no_skinning(0.1);
            assert!((model.bone_manager.get_skinning_matrices()[1].x_axis.truncate().length() - 0.0001).abs() < 1e-8);
            model.set_first_person_presentation(false, false);
            assert!(model.bone_manager.get_skinning_matrices()[1].abs_diff_eq(Mat4::IDENTITY, 1e-6));
        }
        let mut model = MmdModel::new();
        model.set_first_person_presentation(true, true);
        model.tick_animation_no_skinning(0.0);
        assert_eq!(model.camera_eye_tail_midpoint(), Vec3::ZERO);
    }

    #[test]
    fn neck_head_split_preserves_animation_and_resets_with_head_only_api() {
        let mut model = make_neck_head_test_model("Neck", 0);
        let neck_base = Quat::from_rotation_z(0.12);
        let head_base = Quat::from_rotation_y(-0.15);
        for _ in 0..3 {
            model.begin_animation();
            model.bone_manager.set_bone_rotation(0, neck_base);
            model.bone_manager.set_bone_rotation(1, head_base);
            model.set_neck_head_angle(-30_f32.to_radians(), -40_f32.to_radians(), 0.2);
            model.apply_head_rotation();
            let neck = model.bone_manager.get_bone(0).unwrap().animation_rotate;
            let head = model.bone_manager.get_bone(1).unwrap().animation_rotate;
            assert!(neck.abs_diff_eq(neck_base * Quat::from_rotation_x(-30_f32.to_radians()), 1e-6));
            assert!(head.abs_diff_eq(head_base * Quat::from_euler(glam::EulerRot::XYZ,
                -40_f32.to_radians(), 0.2, 0.0), 1e-6));
        }
        model.begin_animation();
        model.set_head_angle(0.0, 0.0, 0.0);
        model.apply_head_rotation();
        assert!(model.bone_manager.get_bone(0).unwrap().animation_rotate.abs_diff_eq(Quat::IDENTITY, 1e-6));
        assert!(model.bone_manager.get_bone(1).unwrap().animation_rotate.abs_diff_eq(Quat::IDENTITY, 1e-6));
    }

    #[test]
    fn neck_head_missing_or_unrelated_neck_uses_full_pitch_on_head() {
        for (name, parent) in [("Root", 0), ("Neck", -1)] {
            let mut model = make_neck_head_test_model(name, parent);
            model.begin_animation();
            model.set_neck_head_angle(30_f32.to_radians(), 40_f32.to_radians(), 0.0);
            model.apply_head_rotation();
            assert!(model.bone_manager.get_bone(0).unwrap().animation_rotate.abs_diff_eq(Quat::IDENTITY, 1e-6));
            assert!(model.bone_manager.get_bone(1).unwrap().animation_rotate
                .abs_diff_eq(Quat::from_rotation_x(70_f32.to_radians()), 1e-6));
        }
    }

    #[test]
    fn set_first_person_mode_should_restore_user_material_visibility() {
        let mut model = make_material_visibility_test_model();
        model.set_material_visible(2, false);

        model.set_first_person_mode(true);

        assert!(model.is_material_visible(0));
        assert!(!model.is_material_visible(1));
        assert!(!model.is_material_visible(2));
        assert_eq!(
            model.user_material_visibility_snapshot(),
            vec![true, true, false]
        );

        model.set_first_person_mode(false);

        assert!(model.is_material_visible(0));
        assert!(model.is_material_visible(1));
        assert!(!model.is_material_visible(2));
        assert_eq!(
            model.user_material_visibility_snapshot(),
            vec![true, true, false]
        );
    }

    #[test]
    fn set_vr_tracking_data_should_preserve_arm_and_body_calibration() {
        let mut model = MmdModel::new();
        let arm_ik_calibration = ArmIkCalibration {
            left: ArmIkHandCalibration {
                wrist_offset_model: Vec3::new(1.0, 2.0, 3.0),
                wrist_rotation_offset_model: Quat::from_rotation_z(0.1),
            },
            right: ArmIkHandCalibration {
                wrist_offset_model: Vec3::new(-1.0, -2.0, -3.0),
                wrist_rotation_offset_model: Quat::from_rotation_z(-0.2),
            },
            forearm_twist_ratio: 0.75,
            hand_face_flip: false,
        };
        let body_calibration = BodyTrackingCalibration {
            head_rest_anchor_model: Vec3::new(0.0, 17.0, 0.0),
            shoulder_width_model: XR_TO_MODEL_SCALE * 0.3,
            shoulder_depth_model: XR_TO_MODEL_SCALE * 0.08,
            body_yaw_follow_gain: 0.65,
            horizontal_translation_follow_gain: 0.9,
            vertical_translation_follow_gain: 0.95,
            body_translation_clamp_model: 2.0,
            shoulder_follow_gain: 0.45,
        };
        model.set_vr_tracking_frame(Some(VrTrackingFrame {
            head: VrTrackedPose::default(),
            right_palm: VrTrackedPose::default(),
            left_palm: VrTrackedPose::default(),
            arm_ik_calibration,
            body_calibration,
        }));

        model.set_vr_tracking_data(&[0.0; 21]);

        let frame = model
            .vr_tracking_frame
            .expect("tracking frame should exist");
        assert_eq!(
            frame.arm_ik_calibration.left.wrist_offset_model,
            arm_ik_calibration.left.wrist_offset_model
        );
        assert_eq!(
            frame.arm_ik_calibration.right.wrist_offset_model,
            arm_ik_calibration.right.wrist_offset_model
        );
        let left_similarity = frame
            .arm_ik_calibration
            .left
            .wrist_rotation_offset_model
            .dot(arm_ik_calibration.left.wrist_rotation_offset_model)
            .abs();
        assert!(left_similarity > 1.0 - 1e-6);
        let right_similarity = frame
            .arm_ik_calibration
            .right
            .wrist_rotation_offset_model
            .dot(arm_ik_calibration.right.wrist_rotation_offset_model)
            .abs();
        assert!(right_similarity > 1.0 - 1e-6);
        assert_eq!(
            frame.arm_ik_calibration.forearm_twist_ratio,
            arm_ik_calibration.forearm_twist_ratio
        );
        assert_eq!(
            frame.body_calibration.head_rest_anchor_model,
            body_calibration.head_rest_anchor_model
        );
        assert_eq!(
            frame.body_calibration.shoulder_width_model,
            body_calibration.shoulder_width_model
        );
    }

    fn make_material_visibility_test_model() -> MmdModel {
        let mut model = MmdModel::new();
        model.materials = vec![
            MmdMaterial::default(),
            MmdMaterial::default(),
            MmdMaterial::default(),
        ].into();
        model.submeshes = vec![
            SubMesh::new(0, 3, 0),
            SubMesh::new(3, 3, 1),
            SubMesh::new(6, 3, 2),
        ].into();
        model.head_submesh_flags = vec![false, true, false];
        model.head_detection_initialized = true;
        model
            .bone_manager
            .add_bone(BoneLink::new("Head".to_string()));
        model.init_material_visibility();
        model
    }

    #[test]
    fn vrm_skin_lookup_matches_direct_and_parallel_late_arms() {
        let mut model = MmdModel::new();
        model.set_vrm(true);
        for i in 0..3 {
            let mut b = BoneLink::new(format!("b{i}"));
            b.initial_position = Vec3::new(i as f32 * 0.3, i as f32 * 0.5, 0.0);
            if i > 0 { b.parent_index = (i - 1) as i32; }
            model.bone_manager.add_bone(b);
        }
        let bind_a = Arc::new(vec![
            Mat4::from_scale_rotation_translation(Vec3::new(1.0, 1.2, 0.8), Quat::from_rotation_y(0.3), Vec3::new(0.1, -0.2, 0.05)),
            Mat4::from_scale_rotation_translation(Vec3::new(0.9, 1.0, 1.1), Quat::from_rotation_z(-0.2), Vec3::new(-0.05, 0.1, 0.2)),
            Mat4::IDENTITY,
        ]);
        // Identical bind_b should deduplicate with bind_a.
        let bind_b = Arc::new((*bind_a).clone());
        let n = 1500usize;
        let mut vertices = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 * 0.01;
            vertices.push(RuntimeVertex {
                position: Vec3::new(t.sin(), t.cos(), (t * 0.5).sin()),
                normal: Vec3::new(0.3, 0.8, -0.5).normalize(),
                uv: Vec2::new(0.25, 0.75),
            });
            let binds = if i % 2 == 0 { bind_a.clone() } else { bind_b.clone() };
            weights.push(VertexWeight::VrmBdef4 {
                bones: [0, 1, 2, 0],
                weights: [0.5, 0.3, 0.2, 0.0],
                joints: [0, 1, 2, 0],
                binds,
            });
        }
        model.vertices = Arc::new(vertices);
        model.weights = Arc::new(weights);
        model.update_positions = model.vertices.iter().map(|v| v.position).collect();
        model.update_normals = model.vertices.iter().map(|v| v.normal).collect();
        model.update_uvs = model.vertices.iter().map(|v| v.uv).collect();

        let mats = vec![
            Mat4::from_scale_rotation_translation(Vec3::new(1.1, 0.9, 1.0), Quat::from_rotation_x(0.4), Vec3::new(0.2, 0.3, -0.1)),
            Mat4::from_scale_rotation_translation(Vec3::new(1.0, 1.3, 0.85), Quat::from_rotation_y(-0.6), Vec3::new(-0.1, 0.4, 0.2)),
            Mat4::from_rotation_translation(Quat::from_rotation_z(0.5), Vec3::new(0.0, -0.2, 0.3)),
        ];
        let lookup = model.ensure_vrm_skin_lookup();
        assert!(lookup.has_vrm_weights);
        assert_eq!(lookup.entries.len(), 3, "identical (bone, bind) pairs across skins should deduplicate");
        let mut palette = Vec::new();
        lookup.prepare_into(&mats, &mut palette);
        for i in 0..n {
            let v = &model.vertices[i];
            let expected = compute_vertex_skinning(v.position, v.normal, &model.weights[i], &mats);
            let actual = compute_vertex_skinning_cached(
                v.position,
                v.normal,
                &model.weights[i],
                i,
                &mats,
                Some(lookup.vertex_slots.as_slice()),
                Some(palette.as_slice()),
            );
            assert!((expected.0 - actual.0).length() < 1e-5);
            assert!((expected.1 - actual.1).length() < 1e-5);
        }

        // Verify parallel evaluate_late_arms (>= 1024 vertices) matches direct skinning.
        model.bone_manager.build_hierarchy();
        model.begin_animation();
        model.update_node_animation(false);
        model.end_animation();
        model.update();
        let f1 = model.capture_window_geometry_frame();
        let f2 = model.capture_window_geometry_frame();
        let ids: Vec<i32> = (0..n as i32).collect();
        let mut out = vec![0.0f32; n * 6];
        assert!(f2.evaluate_late_arms(&f1, 0.5, &ids, &mats, &mut out));
        for i in 0..n {
            let v = &model.vertices[i];
            let (ep, en) = compute_vertex_skinning(v.position, v.normal, &model.weights[i], &mats);
            let got_p = Vec3::new(-out[i * 6], out[i * 6 + 1], out[i * 6 + 2]);
            let got_n = Vec3::new(-out[i * 6 + 3], out[i * 6 + 4], out[i * 6 + 5]);
            assert!((ep - got_p).length() < 1e-5);
            assert!((en - got_n).length() < 1e-5);
        }
    }
}

/// 计算单个顶点的蒙皮（优先使用预计算的 VRM/VRC 蒙皮矩阵缓存）
#[inline(always)]
fn compute_vertex_skinning_cached(
    position: Vec3,
    normal: Vec3,
    weight: &VertexWeight,
    vertex_index: usize,
    matrices: &[Mat4],
    vrm_slots: Option<&[[u32; 4]]>,
    vrm_palette: Option<&[super::vrm_mesh::SkinTransform]>,
) -> (Vec3, Vec3) {
    if let VertexWeight::VrmBdef4 { weights, .. } = weight {
        if let (Some(slots), Some(palette)) = (vrm_slots, vrm_palette) {
            if let Some(v_slots) = slots.get(vertex_index) {
                return super::vrm_mesh::skin_vertex_cached(position, normal, weights, v_slots, palette);
            }
        }
    }
    compute_vertex_skinning(position, normal, weight, matrices)
}

/// 计算单个顶点的蒙皮
fn compute_vertex_skinning(
    position: Vec3,
    normal: Vec3,
    weight: &VertexWeight,
    matrices: &[Mat4],
) -> (Vec3, Vec3) {
    if let VertexWeight::VrmBdef4 { bones, weights, joints, binds } = weight {
        return super::vrm_mesh::skin_vertex(position, normal, bones, weights, joints, binds, matrices);
    }
    match weight {
        VertexWeight::Bdef1 { bone } => {
            let m = matrices
                .get(*bone as usize)
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let pos = m.transform_point3(position);
            let norm = m.transform_vector3(normal).normalize_or_zero();
            (pos, norm)
        }
        VertexWeight::Bdef2 { bones, weight } => {
            let m0 = matrices
                .get(bones[0] as usize)
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let m1 = matrices
                .get(bones[1] as usize)
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let w0 = *weight;
            let w1 = 1.0 - w0;

            let pos = m0.transform_point3(position) * w0 + m1.transform_point3(position) * w1;
            let norm = (m0.transform_vector3(normal) * w0 + m1.transform_vector3(normal) * w1)
                .normalize_or_zero();
            (pos, norm)
        }
        VertexWeight::Bdef4 { bones, weights } => {
            let mut pos = Vec3::ZERO;
            let mut norm = Vec3::ZERO;

            for i in 0..4 {
                let m = matrices
                    .get(bones[i] as usize)
                    .copied()
                    .unwrap_or(Mat4::IDENTITY);
                let w = weights[i];
                pos += m.transform_point3(position) * w;
                norm += m.transform_vector3(normal) * w;
            }

            (pos, norm.normalize_or_zero())
        }
        VertexWeight::VrmBdef4 { .. } => unreachable!(),
        VertexWeight::Sdef {
            bones,
            weight,
            c: _,
            r0: _,
            r1: _,
        } => {
            // SDEF 球面变形
            let m0 = matrices
                .get(bones[0] as usize)
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let m1 = matrices
                .get(bones[1] as usize)
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let w0 = *weight;
            let w1 = 1.0 - w0;

            // 简化实现：退化为 BDEF2
            let pos = m0.transform_point3(position) * w0 + m1.transform_point3(position) * w1;
            let norm = (m0.transform_vector3(normal) * w0 + m1.transform_vector3(normal) * w1)
                .normalize_or_zero();
            (pos, norm)
        }
        VertexWeight::Qdef { bones, weights } => {
            // QDEF 与 BDEF4 相同处理
            let mut pos = Vec3::ZERO;
            let mut norm = Vec3::ZERO;

            for i in 0..4 {
                let m = matrices
                    .get(bones[i] as usize)
                    .copied()
                    .unwrap_or(Mat4::IDENTITY);
                let w = weights[i];
                pos += m.transform_point3(position) * w;
                norm += m.transform_vector3(normal) * w;
            }

            (pos, norm.normalize_or_zero())
        }
    }
}
