//! MMD 模型运行时管理

pub mod load_progress;
mod loader;
mod material;
mod runtime;
mod submesh;

mod bone_mapping;
mod fbx_loader;
pub(crate) mod gpu_skin;
mod modular_avatar;
mod toon_material;
mod unity_ids;
mod unity_mesh;
mod unity_yaml;
mod unitypackage_loader;
mod vrc_action_anim;
mod vrc_avatar_extras;
mod vrm_extensions;
mod vrm_loader;
mod vrm_material;
mod vrm_mesh;
mod vrm_morph;
mod vrm_skeleton;
mod vrm_vmd;

pub use fbx_loader::{load_fbx, load_fbx_with_options, ExternalMaterial, FbxLoadOptions, VrcAvatarHints};
pub use loader::load_pmx;
pub use material::MmdMaterial;
pub use runtime::{MmdModel, ModelVrDebugSnapshot, WindowGeometryFrame};
pub use submesh::SubMesh;
pub use toon_material::ToonMaterialParams;
pub use unitypackage_loader::{
    list_unitypackage_prefabs, list_unitypackage_prefabs_json, load_unitypackage,
    UnityPackagePrefabInfo,
};
pub use vrm_extensions::{
    ColliderShape, ConstraintAxis, ExpressionOverride, FirstPersonConfig,
    FirstPersonMeshAnnotation, FirstPersonType, LookAtConfig, LookAtRangeMap, LookAtType,
    NodeConstraint, NodeConstraintKind, SpringBoneCollider, SpringBoneColliderGroup,
    SpringBoneData, SpringBoneJoint, SpringBoneSpring, VrmExpressionClip, VrmExpressions,
    VrmExtensions, VrmVersion,
};
pub use vrm_loader::{load_vrm, load_vrm_with_extensions, LoadedVrmModel};
pub(crate) use vrm_morph::vrm_expression_to_mmd;
pub(crate) use vrm_morph::is_standard_vmd_expression;
pub(crate) use vrm_mesh::skin_vertex as skin_vrm_vertex;

use glam::{Vec2, Vec3};

/// 运行时顶点数据
#[derive(Clone, Debug)]
pub struct RuntimeVertex {
    pub position: Vec3,
    pub normal: Vec3,
    pub uv: Vec2,
}

/// 模型顶点骨骼权重
#[derive(Clone, Debug)]
pub enum VertexWeight {
    Bdef1 {
        bone: i32,
    },
    Bdef2 {
        bones: [i32; 2],
        weight: f32,
    },
    Bdef4 {
        bones: [i32; 4],
        weights: [f32; 4],
    },
    /// Per-skin inverse binds, expressed in the canonical model frame.
    VrmBdef4 {
        bones: [i32; 4], weights: [f32; 4], joints: [u16; 4],
        binds: std::sync::Arc<Vec<glam::Mat4>>,
    },
    Sdef {
        bones: [i32; 2],
        weight: f32,
        c: Vec3,
        r0: Vec3,
        r1: Vec3,
    },
    Qdef {
        bones: [i32; 4],
        weights: [f32; 4],
    },
}

impl Default for VertexWeight {
    fn default() -> Self {
        VertexWeight::Bdef1 { bone: 0 }
    }
}
