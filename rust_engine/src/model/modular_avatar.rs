//! Clean-room Modular Avatar compatibility engine for `.unitypackage` VRChat avatars.
//!
//! References component schemas and build semantics from `reference/modular-avatar`
//! (MIT licensed by bd_ / nadena.dev) and compiles them directly into PZ-MMD's
//! load-time scene transforms, static mesh/material/blendshape overrides, physics
//! blockers, and runtime VRChat menu controls (`submeshOps`, `morphOps`, `materialOps`).
//!
//! Supported Modular Avatar components:
//! - Menu & Parameters: `MenuInstaller`, `MenuItem`, `MenuGroup`, `MenuInstallTarget`, `Parameters`
//! - Reactive Objects: `ObjectToggle`, `ShapeChanger` (Set & Delete), `MaterialSetter`,
//!   `MaterialSwap`, `MeshCutter` (+ all 5 `VertexFilterBy*`: Shape, Axis, Bone, Mask, UVTile)
//! - Animators: `MergeAnimator` (Append/Replace, Relative/Absolute), `MergeBlendTree`
//! - Hierarchy / Skeleton / Outfit / Physics: `PlatformFilter`, `ReplaceObject`, `BoneProxy`,
//!   `MoveTo`, `MergeArmature`, `ScaleAdjuster`, `BlendshapeSync` (with `RemapCurve`),
//!   `PBBlocker`, `VisibleHeadAccessory`

use std::collections::{HashMap, HashSet};
use std::path::Path;

use glam::{Mat4, Quat, Vec3};

use super::unity_yaml::{parse_unity_documents, UnityDocument, YamlValue};

// ============================================================================
// Official Modular Avatar MonoScript GUIDs (from reference/modular-avatar/Runtime/*.cs.meta)
// ============================================================================

pub(crate) const GUID_MENU_ITEM: &str = "3b29d45007c5493d926d2cd45a489529";
pub(crate) const GUID_MENU_INSTALLER: &str = "7ef83cb0c23d4d7c9d41021e544a1978";
pub(crate) const GUID_MENU_GROUP: &str = "97e46a47dd8a425eb4ce9411defe313d";
pub(crate) const GUID_MENU_INSTALL_TARGET: &str = "1fad1419b52a42ae89b0df52eb861e47";
pub(crate) const GUID_PARAMETERS: &str = "71a96d4ea0c344f39e277d82035bf9bd";
pub(crate) const GUID_OBJECT_TOGGLE: &str = "a162bb8ec7e24a5abcf457887f1df3fa";
pub(crate) const GUID_SHAPE_CHANGER: &str = "2db441f589c3407bb6fb5f02ff8ab541";
pub(crate) const GUID_MATERIAL_SETTER: &str = "0adf335711644e34b6c635e94ae61fa7";
pub(crate) const GUID_MATERIAL_SWAP: &str = "b259b73280ead4e4fbbdafc5e29175d1";
pub(crate) const GUID_MESH_CUTTER: &str = "762726b8618cac7419e39bdc2b572b3d";
pub(crate) const GUID_VF_SHAPE: &str = "da7788c69fae9ff4abae088a0dc92c5b";
pub(crate) const GUID_VF_AXIS: &str = "660848d04d7443b5b6fcfb627e6be5ea";
pub(crate) const GUID_VF_BONE: &str = "f8e2c9a1b3d44c6d9a7e5f2c1b8d3e4f";
pub(crate) const GUID_VF_MASK: &str = "96a7b00b1dae4a02b61b29bf02241063";
pub(crate) const GUID_VF_UVTILE: &str = "8c38d6a064dbe9b91f24ee30e85c3c4f";
pub(crate) const GUID_MERGE_ANIMATOR: &str = "1bb122659f724ebf85fe095ac02dc339";
pub(crate) const GUID_MERGE_BLEND_TREE: &str = "229dd561ca024a6588e388160921a70f";
pub(crate) const GUID_MERGE_ARMATURE: &str = "2df373bf91cf30b4bbd495e11cb1a2ec";
pub(crate) const GUID_BONE_PROXY: &str = "42581d8044b64899834d3d515ab3a144";
pub(crate) const GUID_BLENDSHAPE_SYNC: &str = "6fd7cab7d93b403280f2f9da978d8a4f";
pub(crate) const GUID_SCALE_ADJUSTER: &str = "09a660aa9d4e47d992adcac5a05dd808";
pub(crate) const GUID_REPLACE_OBJECT: &str = "7e949680c0864ee7b441d9b2c93b890b";
pub(crate) const GUID_MOVE_TO: &str = "4e6bb6a99e499d2489ccf296662fa3cd";
pub(crate) const GUID_PB_BLOCKER: &str = "a5bf908a199a4648845ebe2fd3b5a4bd";
pub(crate) const GUID_PLATFORM_FILTER: &str = "8c8a67d5c01849629fa90c3b2eded93f";
pub(crate) const GUID_VISIBLE_HEAD_ACCESSORY: &str = "33dac8cfeaeb4c399ddd90597f849f70";

const AVATAR_ROOT_TOKEN: &str = "$$$AVATAR_ROOT$$$";
const VRCHAT_PC_PLATFORM: &str = "nadena.dev.ndmf.vrchat.vrc3";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MaComponentKind {
    MenuItem,
    MenuInstaller,
    MenuGroup,
    MenuInstallTarget,
    Parameters,
    ObjectToggle,
    ShapeChanger,
    MaterialSetter,
    MaterialSwap,
    MeshCutter,
    VertexFilterByShape,
    VertexFilterByAxis,
    VertexFilterByBone,
    VertexFilterByMask,
    VertexFilterByUVTile,
    MergeAnimator,
    MergeBlendTree,
    MergeArmature,
    BoneProxy,
    BlendshapeSync,
    ScaleAdjuster,
    ReplaceObject,
    MoveTo,
    PBBlocker,
    PlatformFilter,
    VisibleHeadAccessory,
}

/// Identify a Modular Avatar component by canonical `m_Script.guid`, with structural
/// fallback for forked/re-GUIDed packages carrying `_modularAvatarVersionTag`.
pub(crate) fn classify_ma_component(doc: &UnityDocument) -> Option<MaComponentKind> {
    if doc.stripped || doc.class_id != 114 {
        return None;
    }
    if let Some(script_guid) = doc
        .body
        .get("m_Script")
        .and_then(YamlValue::as_unity_ref)
        .and_then(|r| r.guid)
    {
        match script_guid.as_str() {
            GUID_MENU_ITEM => return Some(MaComponentKind::MenuItem),
            GUID_MENU_INSTALLER => return Some(MaComponentKind::MenuInstaller),
            GUID_MENU_GROUP => return Some(MaComponentKind::MenuGroup),
            GUID_MENU_INSTALL_TARGET => return Some(MaComponentKind::MenuInstallTarget),
            GUID_PARAMETERS => return Some(MaComponentKind::Parameters),
            GUID_OBJECT_TOGGLE => return Some(MaComponentKind::ObjectToggle),
            GUID_SHAPE_CHANGER => return Some(MaComponentKind::ShapeChanger),
            GUID_MATERIAL_SETTER => return Some(MaComponentKind::MaterialSetter),
            GUID_MATERIAL_SWAP => return Some(MaComponentKind::MaterialSwap),
            GUID_MESH_CUTTER => return Some(MaComponentKind::MeshCutter),
            GUID_VF_SHAPE => return Some(MaComponentKind::VertexFilterByShape),
            GUID_VF_AXIS => return Some(MaComponentKind::VertexFilterByAxis),
            GUID_VF_BONE => return Some(MaComponentKind::VertexFilterByBone),
            GUID_VF_MASK => return Some(MaComponentKind::VertexFilterByMask),
            GUID_VF_UVTILE => return Some(MaComponentKind::VertexFilterByUVTile),
            GUID_MERGE_ANIMATOR => return Some(MaComponentKind::MergeAnimator),
            GUID_MERGE_BLEND_TREE => return Some(MaComponentKind::MergeBlendTree),
            GUID_MERGE_ARMATURE => return Some(MaComponentKind::MergeArmature),
            GUID_BONE_PROXY => return Some(MaComponentKind::BoneProxy),
            GUID_BLENDSHAPE_SYNC => return Some(MaComponentKind::BlendshapeSync),
            GUID_SCALE_ADJUSTER => return Some(MaComponentKind::ScaleAdjuster),
            GUID_REPLACE_OBJECT => return Some(MaComponentKind::ReplaceObject),
            GUID_MOVE_TO => return Some(MaComponentKind::MoveTo),
            GUID_PB_BLOCKER => return Some(MaComponentKind::PBBlocker),
            GUID_PLATFORM_FILTER => return Some(MaComponentKind::PlatformFilter),
            GUID_VISIBLE_HEAD_ACCESSORY => return Some(MaComponentKind::VisibleHeadAccessory),
            _ => {}
        }
    }

    // Structural fallback when `_modularAvatarVersionTag` is present
    if doc.body.get("_modularAvatarVersionTag").is_none() {
        return None;
    }
    if doc.body.get("Control").is_some() && doc.body.get("MenuSource").is_some() {
        return Some(MaComponentKind::MenuItem);
    }
    if doc.body.get("menuToAppend").is_some() && doc.body.get("installTargetMenu").is_some() {
        return Some(MaComponentKind::MenuInstaller);
    }
    if doc.body.get("m_shapes").is_some() && doc.body.get("m_inverted").is_some() {
        return Some(MaComponentKind::ShapeChanger);
    }
    if doc.body.get("m_swaps").is_some() && doc.body.get("m_inverted").is_some() {
        return Some(MaComponentKind::MaterialSwap);
    }
    if doc.body.get("m_objects").is_some() && doc.body.get("m_inverted").is_some() {
        if let Some(first) = doc
            .body
            .get("m_objects")
            .and_then(YamlValue::as_seq)
            .and_then(|s| s.first())
        {
            if first.get("MaterialIndex").is_some() {
                return Some(MaComponentKind::MaterialSetter);
            }
            if first.get("Active").is_some() {
                return Some(MaComponentKind::ObjectToggle);
            }
        }
    }
    if doc.body.get("m_multiMode").is_some() && doc.body.get("m_object").is_some() {
        return Some(MaComponentKind::MeshCutter);
    }
    if doc.body.get("mergeTarget").is_some() && doc.body.get("prefix").is_some() {
        return Some(MaComponentKind::MergeArmature);
    }
    if doc.body.get("boneReference").is_some() && doc.body.get("attachmentMode").is_some() {
        return Some(MaComponentKind::BoneProxy);
    }
    if doc.body.get("animator").is_some() && doc.body.get("layerType").is_some() {
        return Some(MaComponentKind::MergeAnimator);
    }
    if doc.body.get("BlendTree").is_some() && doc.body.get("PathMode").is_some() {
        return Some(MaComponentKind::MergeBlendTree);
    }
    if doc.body.get("Bindings").is_some() {
        return Some(MaComponentKind::BlendshapeSync);
    }
    if doc.body.get("m_Scale").is_some() {
        return Some(MaComponentKind::ScaleAdjuster);
    }
    if doc.body.get("parameters").is_some() {
        return Some(MaComponentKind::Parameters);
    }
    None
}

/// Unity `HumanBodyBones` enum integer -> Unity Humanoid bone name (matches `bone_mapping.rs`).
pub(crate) fn unity_human_body_bone_name(enum_id: i64) -> Option<&'static str> {
    match enum_id {
        0 => Some("Hips"),
        1 => Some("LeftUpperLeg"),
        2 => Some("RightUpperLeg"),
        3 => Some("LeftLowerLeg"),
        4 => Some("RightLowerLeg"),
        5 => Some("LeftFoot"),
        6 => Some("RightFoot"),
        7 => Some("Spine"),
        8 => Some("Chest"),
        9 => Some("Neck"),
        10 => Some("Head"),
        11 => Some("LeftShoulder"),
        12 => Some("RightShoulder"),
        13 => Some("LeftUpperArm"),
        14 => Some("RightUpperArm"),
        15 => Some("LeftLowerArm"),
        16 => Some("RightLowerArm"),
        17 => Some("LeftHand"),
        18 => Some("RightHand"),
        19 => Some("LeftToes"),
        20 => Some("RightToes"),
        21 => Some("LeftEye"),
        22 => Some("RightEye"),
        23 => Some("Jaw"),
        24 => Some("LeftThumbProximal"),
        25 => Some("LeftThumbIntermediate"),
        26 => Some("LeftThumbDistal"),
        27 => Some("LeftIndexProximal"),
        28 => Some("LeftIndexIntermediate"),
        29 => Some("LeftIndexDistal"),
        30 => Some("LeftMiddleProximal"),
        31 => Some("LeftMiddleIntermediate"),
        32 => Some("LeftMiddleDistal"),
        33 => Some("LeftRingProximal"),
        34 => Some("LeftRingIntermediate"),
        35 => Some("LeftRingDistal"),
        36 => Some("LeftLittleProximal"),
        37 => Some("LeftLittleIntermediate"),
        38 => Some("LeftLittleDistal"),
        39 => Some("RightThumbProximal"),
        40 => Some("RightThumbIntermediate"),
        41 => Some("RightThumbDistal"),
        42 => Some("RightIndexProximal"),
        43 => Some("RightIndexIntermediate"),
        44 => Some("RightIndexDistal"),
        45 => Some("RightMiddleProximal"),
        46 => Some("RightMiddleIntermediate"),
        47 => Some("RightMiddleDistal"),
        48 => Some("RightRingProximal"),
        49 => Some("RightRingIntermediate"),
        50 => Some("RightRingDistal"),
        51 => Some("RightLittleProximal"),
        52 => Some("RightLittleIntermediate"),
        53 => Some("RightLittleDistal"),
        54 => Some("UpperChest"),
        _ => None, // 55 = LastBone
    }
}

// ============================================================================
// Data Structures for Compiled Modular Avatar Artifacts
// ============================================================================

#[derive(Clone, Debug)]
pub(crate) struct MaObjectRef {
    pub reference_path: String,
    pub target_go_fid: i64,
}

impl MaObjectRef {
    pub fn parse(val: Option<&YamlValue>) -> Self {
        let Some(v) = val else {
            return Self {
                reference_path: String::new(),
                target_go_fid: 0,
            };
        };
        let reference_path = v
            .get_str("referencePath")
            .unwrap_or("")
            .trim()
            .replace('\\', "/");
        let target_go_fid = v
            .get("targetObject")
            .and_then(YamlValue::as_unity_ref)
            .map(|r| r.file_id)
            .unwrap_or(0);
        Self {
            reference_path,
            target_go_fid,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.reference_path.is_empty() && self.target_go_fid == 0
    }
}

#[derive(Clone, Debug)]
pub(crate) struct MaParamConfig {
    pub name_or_prefix: String,
    pub remap_to: String,
    pub internal_parameter: bool,
    pub is_prefix: bool,
    pub default_value: f32,
    pub has_explicit_default: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct MaMenuItemData {
    pub comp_fid: i64,
    pub go_fid: i64,
    pub enabled: bool,
    pub label: String,
    pub control_type: i64, // 101=Button, 102=Toggle, 103=SubMenu, 203=RadialPuppet, 201=TwoAxis, 202=FourAxis
    pub parameter: String,
    pub sub_parameters: Vec<String>,
    pub value: f32,
    pub icon_guid: Option<String>,
    pub sub_menu_guid: Option<String>,
    pub menu_source: i64, // 0=MenuAsset, 1=Children
    pub other_children_go_fid: i64,
    pub is_default: bool,
    pub automatic_value: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct MaMenuInstallerData {
    pub comp_fid: i64,
    pub go_fid: i64,
    pub enabled: bool,
    pub menu_to_append_guid: Option<String>,
    pub install_target_guid: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct MaMenuGroupData {
    pub go_fid: i64,
    pub enabled: bool,
    pub target_go_fid: i64,
}

#[derive(Clone, Debug)]
pub(crate) struct MaMenuInstallTargetData {
    pub go_fid: i64,
    pub enabled: bool,
    pub installer_comp_fid: i64,
}

#[derive(Clone, Debug)]
pub(crate) struct MaMergeAnimatorData {
    pub go_fid: i64,
    pub enabled: bool,
    pub controller_guid: String,
    pub layer_type: i64, // 5 = FX, 3 = Gesture, etc.
    pub path_mode: i64,  // 0 = Relative, 1 = Absolute
    pub relative_root: MaObjectRef,
    pub merge_mode: i64, // 0 = Append, 1 = Replace
    pub layer_priority: i64,
}

#[derive(Clone, Debug)]
pub(crate) struct MaMergeBlendTreeData {
    pub go_fid: i64,
    pub enabled: bool,
    pub motion_guid: String,
    pub motion_file_id: i64,
    pub path_mode: i64, // 0 = Relative, 1 = Absolute
    pub relative_root: MaObjectRef,
}

#[derive(Clone, Debug)]
pub(crate) struct MaBoneProxyData {
    pub go_fid: i64,
    pub enabled: bool,
    pub human_bone_id: i64, // 0..54, 55=LastBone
    pub sub_path: String,
    pub attachment_mode: i64, // 0=Unset, 1=AsChildAtRoot, 2=AsChildKeepWorldPose, 3=AsChildKeepRotation, 4=AsChildKeepPosition
    pub match_scale: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct MaMergeArmatureData {
    pub go_fid: i64,
    pub enabled: bool,
    pub merge_target: MaObjectRef,
    pub prefix: String,
    pub suffix: String,
}

#[derive(Clone, Debug)]
pub(crate) struct MaMoveToData {
    pub go_fid: i64,
    pub enabled: bool,
    pub target: MaObjectRef,
    pub match_position: bool,
    pub match_rotation: bool,
    pub match_scale: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct MaReplaceObjectData {
    pub go_fid: i64,
    pub enabled: bool,
    pub target: MaObjectRef,
}

#[derive(Clone, Debug)]
pub(crate) struct MaScaleAdjusterData {
    pub go_fid: i64,
    pub enabled: bool,
    pub scale: [f32; 3],
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct MaBlendshapeSyncBinding {
    pub target_go_fid: i64,
    pub target_node_name: String,
    pub src_ref: MaObjectRef,
    pub src_shape: String,
    pub dst_shape: String,
    /// Piecewise-linear remap curve keys `(input_0_100, output_0_100)`.
    pub remap_keys: Vec<(f32, f32)>,
}

impl MaBlendshapeSyncBinding {
    /// Evaluate `RemapCurve` on normalized `[0, 1]` weight, returning normalized `[0, 1]`.
    pub fn eval_weight_0_1(&self, src_w_0_1: f32) -> f32 {
        if self.remap_keys.len() < 2 {
            return src_w_0_1.clamp(0.0, 1.0);
        }
        let x = src_w_0_1 * 100.0;
        let out = eval_piecewise_linear(&self.remap_keys, x);
        (out / 100.0).clamp(0.0, 1.0)
    }
}

fn eval_piecewise_linear(keys: &[(f32, f32)], x: f32) -> f32 {
    if keys.is_empty() {
        return x;
    }
    if keys.len() == 1 {
        return keys[0].1;
    }
    if x <= keys[0].0 {
        let (x0, y0) = keys[0];
        let (x1, y1) = keys[1];
        let dx = x1 - x0;
        if dx.abs() < 1e-6 {
            return y0;
        }
        return y0 + (y1 - y0) * ((x - x0) / dx);
    }
    for w in keys.windows(2) {
        let (x0, y0) = w[0];
        let (x1, y1) = w[1];
        if x <= x1 {
            let dx = x1 - x0;
            if dx.abs() < 1e-6 {
                return y0;
            }
            return y0 + (y1 - y0) * ((x - x0) / dx);
        }
    }
    let (x0, y0) = keys[keys.len() - 2];
    let (x1, y1) = keys[keys.len() - 1];
    let dx = x1 - x0;
    if dx.abs() < 1e-6 {
        return y1;
    }
    y0 + (y1 - y0) * ((x - x0) / dx)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MaSelectionMode {
    AnyVertex = 0,
    AllVertices = 1,
    Centroid = 2,
}

impl MaSelectionMode {
    fn from_i64(v: i64) -> Self {
        match v {
            1 => Self::AllVertices,
            2 => Self::Centroid,
            _ => Self::AnyVertex,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum MaVertexFilter {
    ByShape {
        shapes: Vec<String>,
        threshold: f32,
        selection_mode: MaSelectionMode,
    },
    ByAxis {
        center: [f32; 3], // Unity LH local space -> converted on apply
        axis: [f32; 3],   // Unity LH local space -> converted on apply
        selection_mode: MaSelectionMode,
    },
    ByBone {
        bone_name: String,
        threshold: f32,
        selection_mode: MaSelectionMode,
    },
    ByMask {
        material_index: i32,
        mask_tex_guid: String,
        delete_white: bool, // 0 = DeleteBlack, 1 = DeleteWhite
        selection_mode: MaSelectionMode,
    },
    ByUVTile {
        use_u_min: bool,
        u_min_inc: bool,
        u_min: f32,
        use_u_max: bool,
        u_max_inc: bool,
        u_max: f32,
        use_v_min: bool,
        v_min_inc: bool,
        v_min: f32,
        use_v_max: bool,
        v_max_inc: bool,
        v_max: f32,
        invert: bool,
        selection_mode: MaSelectionMode,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct MaMeshCutSpec {
    pub target_node_name: String,
    pub union_mode: bool, // true = VertexUnion (0), false = VertexIntersection (1)
    pub filters: Vec<MaVertexFilter>,
}

/// A single reactive effect produced by `ObjectToggle`, `ShapeChanger`, `MaterialSetter`,
/// `MaterialSwap`, or `MeshCutter`.
#[derive(Clone, Debug)]
pub(crate) enum MaReactionAction {
    ObjectActive {
        target_go_fid: i64,
        target_nodes: Vec<String>,
        active: bool,
    },
    ShapeSet {
        target_node: String,
        shape_name: String,
        value_0_1: f32,
    },
    ShapeDelete {
        target_node: String,
        shape_name: String,
        cut_tag: Option<String>,
    },
    MaterialSet {
        target_node: String,
        slot: usize,
        mat_guid: String,
    },
    MaterialSwap {
        root_go_fid: Option<i64>,
        from_guid: String,
        to_guid: String,
    },
    MeshCut {
        cut_tag: String,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct MaReactionRule {
    pub host_go_fid: i64,
    pub inverted: bool,
    /// Closest ancestor controlling `MenuItem` component fileID (if any).
    pub controller_menu_item_fid: Option<i64>,
    /// Whether all ancestor GameObjects of `host_go_fid` are active in the prefab.
    pub ancestors_active: bool,
    pub action: MaReactionAction,
}

/// Complete compiled Modular Avatar plan extracted from a prefab chain (including nested prefabs).
#[derive(Clone, Debug, Default)]
pub(crate) struct ModularAvatarPlan {
    pub present: bool,
    /// GameObjects excluded by `ModularAvatarPlatformFilter` (non-PC platforms) or replaced by `ReplaceObject`.
    pub excluded_go_fids: HashSet<i64>,
    pub excluded_node_names: HashSet<String>,
    /// Static (always-active) object visibility overrides (node_name -> visible, go_fid -> visible).
    pub static_node_active: HashMap<String, bool>,
    pub static_go_active: HashMap<i64, bool>,
    /// Static (always-active) blendshape weight overrides: node_name -> (shape_name -> weight_0_1).
    pub static_shape_values: HashMap<String, HashMap<String, f32>>,
    /// Static (always-active) material overrides: (node_name, slot) -> mat_guid.
    pub static_material_sets: HashMap<(String, usize), String>,
    /// Static (always-active) material swaps: (root_go_fid_opt, from_guid, to_guid).
    pub static_material_swaps: Vec<(Option<i64>, String, String)>,
    /// Static (always-active) mesh cuts (from `MeshCutter` and `ShapeChanger(Delete)`).
    pub static_mesh_cuts: Vec<MaMeshCutSpec>,
    /// Dynamic (menu-toggled) mesh cuts: `(cut_tag_node_name, default_visible, spec)`.
    /// Triangles matching `spec` are split into a toggleable companion submesh named `cut_tag_node_name`.
    pub dynamic_mesh_cuts: Vec<(String, bool, MaMeshCutSpec)>,
    /// Menu items resolved via `VirtualMenu` + `ParameterAssignerPass`.
    pub menu_items: Vec<ResolvedMaMenuItem>,
    /// Parameter default values contributed by `ModularAvatarParameters` and `MenuItem.isDefault`.
    pub param_defaults: HashMap<String, f32>,
    /// Additional FX/Gesture `AnimatorController`s from `MergeAnimator`.
    pub merged_animators: Vec<ResolvedMaMergeAnimator>,
    /// Additional `BlendTree` / `Motion` entries from `MergeBlendTree`.
    pub merged_blend_trees: Vec<ResolvedMaMergeBlendTree>,
    /// `BoneProxy` reparent directives (go_fid -> proxy info).
    pub bone_proxies: HashMap<i64, MaBoneProxyData>,
    /// `MoveTo` transform alignment directives (go_fid -> target go_fid + flags).
    pub move_tos: HashMap<i64, (i64, bool, bool, bool)>,
    /// `MergeArmature` entries (outfit armature -> base avatar mergeTarget).
    pub merge_armatures: Vec<ResolvedMaMergeArmature>,
    /// `ScaleAdjuster` bone scale overrides: (go_fid, node_name, scale).
    pub scale_adjusters: Vec<(i64, String, [f32; 3])>,
    /// `BlendshapeSync` bindings (already resolved to node names).
    pub blendshape_syncs: Vec<MaBlendshapeSyncBinding>,
    /// `PBBlocker` GameObject fileIDs (and names) to inject into ancestor PhysBones' `ignoreTransforms`.
    pub pb_blocker_go_fids: HashSet<i64>,
    pub pb_blocker_names: HashSet<String>,
    /// Extra referenced material GUIDs (from `MaterialSetter` / `MaterialSwap`) that must be parsed & extracted.
    pub extra_material_guids: HashSet<String>,
    /// Extra referenced texture GUIDs (from `MenuItem` icons and `VertexFilterByMask`).
    pub extra_texture_guids: HashSet<String>,
    /// All reaction rules (for binding menu-controlled reactions to controls).
    pub reactions: Vec<MaReactionRule>,
    /// Map from `go_fid` -> all descendant mesh-bearing or named GameObject names (for container toggles).
    pub go_descendant_names: HashMap<i64, Vec<String>>,
    /// Map from `go_fid` -> GameObject name.
    pub go_names: HashMap<i64, String>,
    /// Map from `go_fid` -> renderer material slot GUIDs (for resolving `MaterialSwap` From -> To).
    pub renderer_slot_mat_guids: HashMap<i64, Vec<Option<String>>>,
    /// Map from `go_fid` -> all descendant `go_fid`s (including self).
    pub go_subtree_fids: HashMap<i64, Vec<i64>>,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct ResolvedMaMenuItem {
    pub comp_fid: i64,
    pub go_fid: i64,
    pub category: String,
    pub name: String,
    pub control_type: i64,
    pub param: String,
    pub sub_params: Vec<String>,
    pub value: f32,
    pub is_default: bool,
    pub icon_guid: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct ResolvedMaMergeAnimator {
    pub controller_guid: String,
    pub layer_type: i64,
    pub merge_mode: i64, // 0=Append, 1=Replace
    pub path_prefix: String,
    pub param_remaps: Vec<MaParamConfig>,
}

#[derive(Clone, Debug)]
pub(crate) struct ResolvedMaMergeBlendTree {
    pub motion_guid: String,
    pub motion_file_id: i64,
    pub path_prefix: String,
    pub param_remaps: Vec<MaParamConfig>,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct ResolvedMaMergeArmature {
    pub source_go_fid: i64,
    pub source_root_name: String,
    pub target_go_fid: i64,
    pub target_root_name: String,
    pub prefix: String,
    pub suffix: String,
}

// ============================================================================
// Nested Prefab Expansion (supports drag-and-drop MA outfits / gimmicks)
// ============================================================================

/// Expand nested child `.prefab` `PrefabInstance`s (those with non-zero `m_TransformParent`)
/// into flat, uniquely-ID'd `UnityDocument`s so Modular Avatar components placed inside nested
/// outfit/gimmick prefabs are discovered identically to unpacked prefabs.
pub(crate) fn expand_nested_prefabs(
    prefab_docs_chain: &[(String, Vec<UnityDocument>)],
    guid_to_path: &HashMap<String, String>,
    guid_to_text: &HashMap<String, String>,
) -> Vec<(String, Vec<UnityDocument>)> {
    let mut result = prefab_docs_chain.to_vec();
    let mut visited_guids: HashSet<String> = prefab_docs_chain.iter().map(|(g, _)| g.clone()).collect();
    let mut expanded_batches: Vec<(String, Vec<UnityDocument>)> = Vec::new();

    for (_, docs) in prefab_docs_chain {
        for doc in docs {
            if doc.stripped || doc.class_id != 1001 {
                continue;
            }
            let Some(src) = doc
                .body
                .get("m_SourcePrefab")
                .and_then(YamlValue::as_unity_ref)
            else {
                continue;
            };
            let Some(ref src_guid) = src.guid else {
                continue;
            };
            if visited_guids.contains(src_guid) {
                continue;
            }
            let is_prefab = guid_to_path
                .get(src_guid)
                .map(|p| p.to_ascii_lowercase().ends_with(".prefab"))
                .unwrap_or(false);
            if !is_prefab {
                continue;
            }
            let parent_tr_fid = doc
                .body
                .get("m_Modification")
                .and_then(|m| m.get("m_TransformParent"))
                .and_then(YamlValue::as_unity_ref)
                .map(|r| r.file_id)
                .unwrap_or(0);
            if parent_tr_fid == 0 {
                continue;
            }
            let Some(child_txt) = guid_to_text.get(src_guid) else {
                continue;
            };

            let salt = doc.file_id.wrapping_mul(0x517C_C1B7_2722_0A95_u64 as i64);
            let child_docs = parse_unity_documents(child_txt);
            if child_docs.is_empty() {
                continue;
            }

            // Collect stripped alias mapping in parent prefab pointing into this PrefabInstance
            let mut src_fid_to_parent_stripped: HashMap<i64, i64> = HashMap::new();
            for pdoc in docs {
                if !pdoc.stripped {
                    continue;
                }
                let pi_ref = pdoc
                    .body
                    .get("m_PrefabInstance")
                    .and_then(YamlValue::as_unity_ref)
                    .map(|r| r.file_id)
                    .unwrap_or(0);
                if pi_ref != doc.file_id {
                    continue;
                }
                if let Some(cso) = pdoc
                    .body
                    .get("m_CorrespondingSourceObject")
                    .and_then(YamlValue::as_unity_ref)
                {
                    if cso.guid.as_deref() == Some(src_guid.as_str()) {
                        src_fid_to_parent_stripped.insert(cso.file_id, pdoc.file_id);
                    }
                }
            }

            let remap_fid = |fid: i64| -> i64 {
                if fid == 0 {
                    return 0;
                }
                if let Some(&stripped_fid) = src_fid_to_parent_stripped.get(&fid) {
                    return stripped_fid;
                }
                fid ^ salt
            };

            // Collect simple property modifications targeting this nested prefab
            let mut mod_overrides: HashMap<(i64, String), YamlValue> = HashMap::new();
            if let Some(mods) = doc
                .body
                .get("m_Modification")
                .and_then(|m| m.get("m_Modifications"))
                .and_then(YamlValue::as_seq)
            {
                for m in mods {
                    let Some(tgt) = m.get("target").and_then(YamlValue::as_unity_ref) else {
                        continue;
                    };
                    if tgt.guid.as_deref() != Some(src_guid.as_str()) {
                        continue;
                    }
                    let prop = m.get_str("propertyPath").unwrap_or("").to_string();
                    if prop.is_empty() {
                        continue;
                    }
                    if let Some(oref) = m.get("objectReference") {
                        if let Some(ur) = oref.as_unity_ref() {
                            if !ur.is_null() {
                                mod_overrides.insert((tgt.file_id, prop), oref.clone());
                                continue;
                            }
                        }
                    }
                    if let Some(val) = m.get("value") {
                        mod_overrides.insert((tgt.file_id, prop), val.clone());
                    }
                }
            }

            let mut remapped_docs = Vec::with_capacity(child_docs.len());
            for mut cdoc in child_docs {
                if cdoc.stripped {
                    // Preserve stripped stubs pointing to external assets (e.g. external `.fbx`
                    // bones inside nested ear/tail/outfit prefabs) with their local `file_id`
                    // remapped so `VRCPhysBone` `rootTransform` / `m_GameObject` resolve cleanly.
                    let has_ext_cso = cdoc
                        .body
                        .get("m_CorrespondingSourceObject")
                        .and_then(YamlValue::as_unity_ref)
                        .and_then(|r| r.guid)
                        .is_some();
                    if !has_ext_cso {
                        continue;
                    }
                    cdoc.file_id = remap_fid(cdoc.file_id);
                    remapped_docs.push(cdoc);
                    continue;
                }
                let orig_fid = cdoc.file_id;
                cdoc.file_id = remap_fid(orig_fid);
                remap_local_refs_in_yaml(&mut cdoc.body, &remap_fid);

                // Attach nested prefab root Transform to `m_TransformParent`
                if cdoc.class_id == 4 {
                    let cur_father = cdoc
                        .body
                        .get("m_Father")
                        .and_then(YamlValue::as_unity_ref)
                        .map(|r| r.file_id)
                        .unwrap_or(0);
                    if cur_father == 0 {
                        set_yaml_map_key(
                            &mut cdoc.body,
                            "m_Father",
                            YamlValue::Map(vec![(
                                "fileID".to_string(),
                                YamlValue::Scalar(parent_tr_fid.to_string()),
                            )]),
                        );
                    }
                }

                // Apply top-level scalar/ref overrides from `m_Modifications`
                for ((tfid, prop), val) in &mod_overrides {
                    if *tfid == orig_fid && !prop.contains('.') {
                        set_yaml_map_key(&mut cdoc.body, prop, val.clone());
                    }
                }
                remapped_docs.push(cdoc);
            }

            if !remapped_docs.is_empty() {
                visited_guids.insert(src_guid.clone());
                expanded_batches.push((src_guid.clone(), remapped_docs));
            }
        }
    }

    result.extend(expanded_batches);
    result
}

fn remap_local_refs_in_yaml<F: Fn(i64) -> i64>(val: &mut YamlValue, remap: &F) {
    match val {
        YamlValue::Seq(items) => {
            for item in items {
                remap_local_refs_in_yaml(item, remap);
            }
        }
        YamlValue::Map(entries) => {
            // Check if this map is a local UnityRef `{fileID: N}` without `guid`
            let has_guid = entries.iter().any(|(k, _)| k == "guid");
            let is_ref_shape = !has_guid
                && entries.len() <= 2
                && entries.iter().any(|(k, _)| k == "fileID");
            if is_ref_shape {
                for (k, v) in entries.iter_mut() {
                    if k == "fileID" {
                        if let Some(fid) = v.as_i64() {
                            if fid != 0 {
                                *v = YamlValue::Scalar(remap(fid).to_string());
                            }
                        }
                    }
                }
            } else {
                for (_, v) in entries.iter_mut() {
                    remap_local_refs_in_yaml(v, remap);
                }
            }
        }
        _ => {}
    }
}

fn set_yaml_map_key(body: &mut YamlValue, key: &str, value: YamlValue) {
    if let YamlValue::Map(entries) = body {
        if let Some((_, existing)) = entries.iter_mut().find(|(k, _)| k == key) {
            *existing = value;
        } else {
            entries.push((key.to_string(), value));
        }
    }
}

// ============================================================================
// Core Analyzer: Prefab Chain -> ModularAvatarPlan
// ============================================================================

/// Pre-scan material and texture GUIDs referenced by Modular Avatar components
/// (`MaterialSetter`, `MaterialSwap`, `MenuItem` icons, `VertexFilterByMask`) so the
/// streaming `.unitypackage` extractor pulls them in the single extraction pass.
pub(crate) fn precollect_ma_asset_guids(
    prefab_docs_chain: &[(String, Vec<UnityDocument>)],
    guid_to_path: &HashMap<String, String>,
    guid_to_text: &HashMap<String, String>,
    out_material_guids: &mut HashSet<String>,
    out_texture_guids: &mut HashSet<String>,
) {
    let expanded = expand_nested_prefabs(prefab_docs_chain, guid_to_path, guid_to_text);
    for (_, docs) in &expanded {
        for doc in docs {
            let Some(kind) = classify_ma_component(doc) else {
                continue;
            };
            if doc.body.get_bool("m_Enabled") == Some(false) {
                continue;
            }
            match kind {
                MaComponentKind::MaterialSetter => {
                    if let Some(objs) = doc.body.get("m_objects").and_then(YamlValue::as_seq) {
                        for o in objs {
                            if let Some(g) = o
                                .get("Material")
                                .and_then(YamlValue::as_unity_ref)
                                .and_then(|r| r.guid)
                            {
                                out_material_guids.insert(g);
                            }
                        }
                    }
                }
                MaComponentKind::MaterialSwap => {
                    if let Some(swaps) = doc.body.get("m_swaps").and_then(YamlValue::as_seq) {
                        for s in swaps {
                            if let Some(g) = s
                                .get("To")
                                .and_then(YamlValue::as_unity_ref)
                                .and_then(|r| r.guid)
                            {
                                out_material_guids.insert(g);
                            }
                            if let Some(g) = s
                                .get("From")
                                .and_then(YamlValue::as_unity_ref)
                                .and_then(|r| r.guid)
                            {
                                out_material_guids.insert(g);
                            }
                        }
                    }
                }
                MaComponentKind::MenuItem => {
                    if let Some(g) = doc
                        .body
                        .get("Control")
                        .and_then(|c| c.get("icon"))
                        .and_then(YamlValue::as_unity_ref)
                        .and_then(|r| r.guid)
                    {
                        out_texture_guids.insert(g);
                    }
                }
                MaComponentKind::MenuInstaller => {
                    if let Some(mg) = doc
                        .body
                        .get("menuToAppend")
                        .and_then(YamlValue::as_unity_ref)
                        .and_then(|r| r.guid)
                    {
                        collect_menu_asset_icons(&mg, guid_to_text, &mut HashSet::new(), out_texture_guids);
                    }
                }
                MaComponentKind::VertexFilterByMask => {
                    if let Some(g) = doc
                        .body
                        .get("m_maskTexture")
                        .and_then(YamlValue::as_unity_ref)
                        .and_then(|r| r.guid)
                    {
                        out_texture_guids.insert(g);
                    }
                }
                _ => {}
            }
        }
    }
}

fn collect_menu_asset_icons(
    menu_guid: &str,
    guid_to_text: &HashMap<String, String>,
    visited: &mut HashSet<String>,
    out_icons: &mut HashSet<String>,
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
            if let Some(g) = ctrl
                .get("icon")
                .and_then(YamlValue::as_unity_ref)
                .filter(|r| !r.is_null())
                .and_then(|r| r.guid)
            {
                out_icons.insert(g);
            }
            if ctrl.get_i64("type") == Some(103) {
                if let Some(sg) = ctrl
                    .get("subMenu")
                    .and_then(YamlValue::as_unity_ref)
                    .and_then(|r| r.guid)
                {
                    collect_menu_asset_icons(&sg, guid_to_text, visited, out_icons);
                }
            }
        }
    }
}

/// Analyze all Modular Avatar components across the prefab chain (with nested prefabs expanded)
/// and compile them into a unified `ModularAvatarPlan`.
pub(crate) fn analyze_modular_avatar(
    prefab_docs_chain: &[(String, Vec<UnityDocument>)],
    guid_to_path: &HashMap<String, String>,
    guid_to_text: &HashMap<String, String>,
    root_menu_guid: Option<&str>,
    base_param_defaults: &HashMap<String, f32>,
) -> ModularAvatarPlan {
    let expanded = expand_nested_prefabs(prefab_docs_chain, guid_to_path, guid_to_text);
    let mut plan = ModularAvatarPlan::default();

    // 1. Build GameObject / Transform hierarchy & renderer material slot tables
    let mut go_names: HashMap<i64, String> = HashMap::new();
    let mut go_active: HashMap<i64, bool> = HashMap::new();
    let mut go_to_tr: HashMap<i64, i64> = HashMap::new();
    let mut tr_to_go: HashMap<i64, i64> = HashMap::new();
    let mut tr_father: HashMap<i64, i64> = HashMap::new();
    let mut tr_children: HashMap<i64, Vec<i64>> = HashMap::new();
    let mut renderer_slot_mat_guids: HashMap<i64, Vec<Option<String>>> = HashMap::new();
    let mut renderer_go_fids: HashSet<i64> = HashSet::new();

    // Collected raw MA components
    let mut menu_items: Vec<MaMenuItemData> = Vec::new();
    let mut menu_installers: Vec<MaMenuInstallerData> = Vec::new();
    let mut menu_groups: Vec<MaMenuGroupData> = Vec::new();
    let mut menu_install_targets: Vec<MaMenuInstallTargetData> = Vec::new();
    let mut params_by_go: HashMap<i64, Vec<MaParamConfig>> = HashMap::new();
    let mut merge_animators: Vec<MaMergeAnimatorData> = Vec::new();
    let mut merge_blend_trees: Vec<MaMergeBlendTreeData> = Vec::new();
    let mut bone_proxies: Vec<MaBoneProxyData> = Vec::new();
    let mut merge_armatures: Vec<MaMergeArmatureData> = Vec::new();
    let mut move_tos: Vec<MaMoveToData> = Vec::new();
    let mut replace_objects: Vec<MaReplaceObjectData> = Vec::new();
    let mut scale_adjusters: Vec<MaScaleAdjusterData> = Vec::new();
    let mut pb_blockers: Vec<i64> = Vec::new();
    let mut platform_filters: HashMap<i64, Vec<(bool, String)>> = HashMap::new();

    // Raw reactive components (processed after hierarchy + menu param allocation)
    struct RawObjectToggle {
        go_fid: i64,
        inverted: bool,
        entries: Vec<(MaObjectRef, bool)>,
    }
    struct RawShapeChanger {
        go_fid: i64,
        inverted: bool,
        threshold: f32,
        entries: Vec<(MaObjectRef, String, i64, f32)>,
    }
    struct RawMaterialSetter {
        go_fid: i64,
        inverted: bool,
        entries: Vec<(MaObjectRef, usize, String)>,
    }
    struct RawMaterialSwap {
        go_fid: i64,
        inverted: bool,
        root_ref: MaObjectRef,
        swaps: Vec<(String, String)>,
    }
    struct RawMeshCutter {
        go_fid: i64,
        inverted: bool,
        target_ref: MaObjectRef,
        multi_mode: i64, // 0 = VertexUnion, 1 = VertexIntersection
    }
    struct RawBlendshapeSync {
        go_fid: i64,
        bindings: Vec<(MaObjectRef, String, String, Vec<(f32, f32)>)>,
    }

    let mut raw_object_toggles: Vec<RawObjectToggle> = Vec::new();
    let mut raw_shape_changers: Vec<RawShapeChanger> = Vec::new();
    let mut raw_material_setters: Vec<RawMaterialSetter> = Vec::new();
    let mut raw_material_swaps: Vec<RawMaterialSwap> = Vec::new();
    let mut raw_mesh_cutters: Vec<RawMeshCutter> = Vec::new();
    let mut vertex_filters_by_go: HashMap<i64, Vec<MaVertexFilter>> = HashMap::new();
    let mut raw_blendshape_syncs: Vec<RawBlendshapeSync> = Vec::new();

    // First pass: collect hierarchy, renderers, and MA components
    for (_, docs) in &expanded {
        for doc in docs {
            if doc.stripped {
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
                    if let Some(gref) = doc.body.get("m_GameObject").and_then(YamlValue::as_unity_ref) {
                        go_to_tr.insert(gref.file_id, doc.file_id);
                        tr_to_go.insert(doc.file_id, gref.file_id);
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
                        tr_children
                            .entry(doc.file_id)
                            .or_default()
                            .extend(ch_fids);
                    }
                }
                23 | 137 => {
                    if let Some(gref) = doc.body.get("m_GameObject").and_then(YamlValue::as_unity_ref) {
                        renderer_go_fids.insert(gref.file_id);
                        if let Some(mats) = doc.body.get("m_Materials").and_then(YamlValue::as_seq) {
                            let slots: Vec<Option<String>> = mats
                                .iter()
                                .map(|m| m.as_unity_ref().and_then(|r| r.guid))
                                .collect();
                            renderer_slot_mat_guids.insert(gref.file_id, slots);
                        }
                    }
                }
                114 => {
                    let Some(kind) = classify_ma_component(doc) else {
                        continue;
                    };
                    plan.present = true;
                    let enabled = doc.body.get_bool("m_Enabled").unwrap_or(true);
                    let go_fid = doc
                        .body
                        .get("m_GameObject")
                        .and_then(YamlValue::as_unity_ref)
                        .map(|r| r.file_id)
                        .unwrap_or(0);
                    let inverted = doc.body.get_bool("m_inverted").unwrap_or(false);

                    match kind {
                        MaComponentKind::MenuItem => {
                            let ctrl = doc.body.get("Control");
                            let control_type = ctrl.and_then(|c| c.get_i64("type")).unwrap_or(102);
                            let parameter = ctrl
                                .and_then(|c| c.get("parameter"))
                                .and_then(|p| p.get_str("name"))
                                .unwrap_or("")
                                .trim()
                                .to_string();
                            let sub_parameters = ctrl
                                .and_then(|c| c.get("subParameters"))
                                .and_then(YamlValue::as_seq)
                                .map(|seq| {
                                    seq.iter()
                                        .filter_map(|p| p.get_str("name"))
                                        .map(|s| s.trim().to_string())
                                        .collect()
                                })
                                .unwrap_or_default();
                            let value = ctrl.and_then(|c| c.get_f32("value")).unwrap_or(1.0);
                            let icon_guid = ctrl
                                .and_then(|c| c.get("icon"))
                                .and_then(YamlValue::as_unity_ref)
                                .filter(|r| !r.is_null())
                                .and_then(|r| r.guid);
                            if let Some(ref ig) = icon_guid {
                                plan.extra_texture_guids.insert(ig.clone());
                            }
                            let sub_menu_guid = ctrl
                                .and_then(|c| c.get("subMenu"))
                                .and_then(YamlValue::as_unity_ref)
                                .filter(|r| !r.is_null())
                                .and_then(|r| r.guid);
                            let label = doc.body.get_str("label").unwrap_or("").trim().to_string();
                            let menu_source = doc.body.get_i64("MenuSource").unwrap_or(0);
                            let other_children_go_fid = doc
                                .body
                                .get("menuSource_otherObjectChildren")
                                .and_then(YamlValue::as_unity_ref)
                                .map(|r| r.file_id)
                                .unwrap_or(0);
                            let is_default = doc.body.get_bool("isDefault").unwrap_or(false);
                            let automatic_value = doc.body.get_bool("automaticValue").unwrap_or(false);
                            menu_items.push(MaMenuItemData {
                                comp_fid: doc.file_id,
                                go_fid,
                                enabled,
                                label,
                                control_type,
                                parameter,
                                sub_parameters,
                                value,
                                icon_guid,
                                sub_menu_guid,
                                menu_source,
                                other_children_go_fid,
                                is_default,
                                automatic_value,
                            });
                        }
                        MaComponentKind::MenuInstaller => {
                            let menu_to_append_guid = doc
                                .body
                                .get("menuToAppend")
                                .and_then(YamlValue::as_unity_ref)
                                .filter(|r| !r.is_null())
                                .and_then(|r| r.guid);
                            let install_target_guid = doc
                                .body
                                .get("installTargetMenu")
                                .and_then(YamlValue::as_unity_ref)
                                .filter(|r| !r.is_null())
                                .and_then(|r| r.guid);
                            menu_installers.push(MaMenuInstallerData {
                                comp_fid: doc.file_id,
                                go_fid,
                                enabled,
                                menu_to_append_guid,
                                install_target_guid,
                            });
                        }
                        MaComponentKind::MenuGroup => {
                            let target_go_fid = doc
                                .body
                                .get("targetObject")
                                .and_then(YamlValue::as_unity_ref)
                                .map(|r| r.file_id)
                                .unwrap_or(0);
                            menu_groups.push(MaMenuGroupData {
                                go_fid,
                                enabled,
                                target_go_fid,
                            });
                        }
                        MaComponentKind::MenuInstallTarget => {
                            let installer_comp_fid = doc
                                .body
                                .get("installer")
                                .and_then(YamlValue::as_unity_ref)
                                .map(|r| r.file_id)
                                .unwrap_or(0);
                            menu_install_targets.push(MaMenuInstallTargetData {
                                go_fid,
                                enabled,
                                installer_comp_fid,
                            });
                        }
                        MaComponentKind::Parameters => {
                            if !enabled {
                                continue;
                            }
                            if let Some(seq) = doc.body.get("parameters").and_then(YamlValue::as_seq) {
                                let list = params_by_go.entry(go_fid).or_default();
                                for p in seq {
                                    let name_or_prefix =
                                        p.get_str("nameOrPrefix").unwrap_or("").trim().to_string();
                                    if name_or_prefix.is_empty() {
                                        continue;
                                    }
                                    let remap_to =
                                        p.get_str("remapTo").unwrap_or("").trim().to_string();
                                    let internal_parameter =
                                        p.get_bool("internalParameter").unwrap_or(false);
                                    let is_prefix = p.get_bool("isPrefix").unwrap_or(false);
                                    let default_value = p.get_f32("defaultValue").unwrap_or(0.0);
                                    let has_explicit_default = p
                                        .get_bool("hasExplicitDefaultValue")
                                        .unwrap_or(false)
                                        || default_value.abs() > 1e-6;
                                    list.push(MaParamConfig {
                                        name_or_prefix,
                                        remap_to,
                                        internal_parameter,
                                        is_prefix,
                                        default_value,
                                        has_explicit_default,
                                    });
                                }
                            }
                        }
                        MaComponentKind::ObjectToggle => {
                            if !enabled {
                                continue;
                            }
                            let mut entries = Vec::new();
                            if let Some(objs) = doc.body.get("m_objects").and_then(YamlValue::as_seq) {
                                for o in objs {
                                    let oref = MaObjectRef::parse(o.get("Object"));
                                    if !oref.is_empty() {
                                        let active = o.get_bool("Active").unwrap_or(true);
                                        entries.push((oref, active));
                                    }
                                }
                            }
                            if !entries.is_empty() {
                                raw_object_toggles.push(RawObjectToggle {
                                    go_fid,
                                    inverted,
                                    entries,
                                });
                            }
                        }
                        MaComponentKind::ShapeChanger => {
                            if !enabled {
                                continue;
                            }
                            let threshold = doc.body.get_f32("m_threshold").unwrap_or(0.01);
                            let mut entries = Vec::new();
                            let shapes_seq = doc
                                .body
                                .get("m_shapes")
                                .or_else(|| doc.body.get("Shapes"))
                                .and_then(YamlValue::as_seq);
                            if let Some(seq) = shapes_seq {
                                for s in seq {
                                    let oref = MaObjectRef::parse(s.get("Object"));
                                    let sname =
                                        s.get_str("ShapeName").unwrap_or("").trim().to_string();
                                    let ctype = s.get_i64("ChangeType").unwrap_or(1); // 0=Delete, 1=Set
                                    let val = s.get_f32("Value").unwrap_or(100.0);
                                    if !oref.is_empty() && !sname.is_empty() {
                                        entries.push((oref, sname, ctype, val));
                                    }
                                }
                            }
                            if !entries.is_empty() {
                                raw_shape_changers.push(RawShapeChanger {
                                    go_fid,
                                    inverted,
                                    threshold,
                                    entries,
                                });
                            }
                        }
                        MaComponentKind::MaterialSetter => {
                            if !enabled {
                                continue;
                            }
                            let mut entries = Vec::new();
                            if let Some(objs) = doc.body.get("m_objects").and_then(YamlValue::as_seq) {
                                for o in objs {
                                    let oref = MaObjectRef::parse(o.get("Object"));
                                    let slot = o.get_i64("MaterialIndex").unwrap_or(-1);
                                    let mat_guid = o
                                        .get("Material")
                                        .and_then(YamlValue::as_unity_ref)
                                        .and_then(|r| r.guid);
                                    if !oref.is_empty() && slot >= 0 {
                                        if let Some(mg) = mat_guid {
                                            plan.extra_material_guids.insert(mg.clone());
                                            entries.push((oref, slot as usize, mg));
                                        }
                                    }
                                }
                            }
                            if !entries.is_empty() {
                                raw_material_setters.push(RawMaterialSetter {
                                    go_fid,
                                    inverted,
                                    entries,
                                });
                            }
                        }
                        MaComponentKind::MaterialSwap => {
                            if !enabled {
                                continue;
                            }
                            let root_ref = MaObjectRef::parse(doc.body.get("m_root"));
                            let mut swaps = Vec::new();
                            if let Some(seq) = doc.body.get("m_swaps").and_then(YamlValue::as_seq) {
                                for s in seq {
                                    let from_g = s
                                        .get("From")
                                        .and_then(YamlValue::as_unity_ref)
                                        .and_then(|r| r.guid);
                                    let to_g = s
                                        .get("To")
                                        .and_then(YamlValue::as_unity_ref)
                                        .and_then(|r| r.guid);
                                    if let (Some(fg), Some(tg)) = (from_g, to_g) {
                                        plan.extra_material_guids.insert(fg.clone());
                                        plan.extra_material_guids.insert(tg.clone());
                                        swaps.push((fg, tg));
                                    }
                                }
                            }
                            if !swaps.is_empty() {
                                raw_material_swaps.push(RawMaterialSwap {
                                    go_fid,
                                    inverted,
                                    root_ref,
                                    swaps,
                                });
                            }
                        }
                        MaComponentKind::MeshCutter => {
                            if !enabled {
                                continue;
                            }
                            let target_ref = MaObjectRef::parse(doc.body.get("m_object"));
                            let multi_mode = doc.body.get_i64("m_multiMode").unwrap_or(1);
                            if !target_ref.is_empty() {
                                raw_mesh_cutters.push(RawMeshCutter {
                                    go_fid,
                                    inverted,
                                    target_ref,
                                    multi_mode,
                                });
                            }
                        }
                        MaComponentKind::VertexFilterByShape => {
                            if !enabled {
                                continue;
                            }
                            let shapes: Vec<String> = doc
                                .body
                                .get("m_shapes")
                                .and_then(YamlValue::as_seq)
                                .map(|seq| {
                                    seq.iter()
                                        .filter_map(YamlValue::as_str)
                                        .map(|s| s.trim().to_string())
                                        .filter(|s| !s.is_empty())
                                        .collect()
                                })
                                .unwrap_or_default();
                            if !shapes.is_empty() {
                                vertex_filters_by_go.entry(go_fid).or_default().push(
                                    MaVertexFilter::ByShape {
                                        shapes,
                                        threshold: doc.body.get_f32("m_threshold").unwrap_or(0.001),
                                        selection_mode: MaSelectionMode::from_i64(
                                            doc.body.get_i64("m_selectionMode").unwrap_or(0),
                                        ),
                                    },
                                );
                            }
                        }
                        MaComponentKind::VertexFilterByAxis => {
                            if !enabled {
                                continue;
                            }
                            let center = doc
                                .body
                                .get("m_center")
                                .and_then(YamlValue::as_vec3)
                                .unwrap_or([0.0, 0.0, 0.0]);
                            let axis = doc
                                .body
                                .get("m_axis")
                                .and_then(YamlValue::as_vec3)
                                .unwrap_or([-1.0, 0.0, 0.0]);
                            vertex_filters_by_go.entry(go_fid).or_default().push(
                                MaVertexFilter::ByAxis {
                                    center,
                                    axis,
                                    selection_mode: MaSelectionMode::from_i64(
                                        doc.body.get_i64("m_selectionMode").unwrap_or(0),
                                    ),
                                },
                            );
                        }
                        MaComponentKind::VertexFilterByBone => {
                            if !enabled {
                                continue;
                            }
                            let bone_ref = MaObjectRef::parse(doc.body.get("m_bone"));
                            let bone_name = bone_ref
                                .reference_path
                                .rsplit('/')
                                .next()
                                .unwrap_or("")
                                .to_string();
                            if !bone_name.is_empty() || bone_ref.target_go_fid != 0 {
                                // Store raw ref tail (will resolve via go_names below if empty)
                                let fallback = if bone_name.is_empty() {
                                    format!("__fid:{}", bone_ref.target_go_fid)
                                } else {
                                    bone_name
                                };
                                vertex_filters_by_go.entry(go_fid).or_default().push(
                                    MaVertexFilter::ByBone {
                                        bone_name: fallback,
                                        threshold: doc.body.get_f32("m_threshold").unwrap_or(0.01),
                                        selection_mode: MaSelectionMode::from_i64(
                                            doc.body.get_i64("m_selectionMode").unwrap_or(0),
                                        ),
                                    },
                                );
                            }
                        }
                        MaComponentKind::VertexFilterByMask => {
                            if !enabled {
                                continue;
                            }
                            if let Some(tg) = doc
                                .body
                                .get("m_maskTexture")
                                .and_then(YamlValue::as_unity_ref)
                                .and_then(|r| r.guid)
                            {
                                plan.extra_texture_guids.insert(tg.clone());
                                vertex_filters_by_go.entry(go_fid).or_default().push(
                                    MaVertexFilter::ByMask {
                                        material_index: doc
                                            .body
                                            .get_i64("m_materialIndex")
                                            .unwrap_or(0)
                                            as i32,
                                        mask_tex_guid: tg,
                                        delete_white: doc.body.get_i64("m_deleteMode").unwrap_or(0)
                                            == 1,
                                        selection_mode: MaSelectionMode::from_i64(
                                            doc.body.get_i64("m_selectionMode").unwrap_or(0),
                                        ),
                                    },
                                );
                            }
                        }
                        MaComponentKind::VertexFilterByUVTile => {
                            if !enabled {
                                continue;
                            }
                            vertex_filters_by_go.entry(go_fid).or_default().push(
                                MaVertexFilter::ByUVTile {
                                    use_u_min: doc.body.get_bool("m_useUMin").unwrap_or(false),
                                    u_min_inc: doc.body.get_bool("m_uMinInclusive").unwrap_or(true),
                                    u_min: doc.body.get_f32("m_uMin").unwrap_or(0.0),
                                    use_u_max: doc.body.get_bool("m_useUMax").unwrap_or(false),
                                    u_max_inc: doc.body.get_bool("m_uMaxInclusive").unwrap_or(true),
                                    u_max: doc.body.get_f32("m_uMax").unwrap_or(1.0),
                                    use_v_min: doc.body.get_bool("m_useVMin").unwrap_or(false),
                                    v_min_inc: doc.body.get_bool("m_vMinInclusive").unwrap_or(true),
                                    v_min: doc.body.get_f32("m_vMin").unwrap_or(0.0),
                                    use_v_max: doc.body.get_bool("m_useVMax").unwrap_or(false),
                                    v_max_inc: doc.body.get_bool("m_vMaxInclusive").unwrap_or(true),
                                    v_max: doc.body.get_f32("m_vMax").unwrap_or(1.0),
                                    invert: doc.body.get_bool("m_invert").unwrap_or(false),
                                    selection_mode: MaSelectionMode::from_i64(
                                        doc.body.get_i64("m_selectionMode").unwrap_or(0),
                                    ),
                                },
                            );
                        }
                        MaComponentKind::MergeAnimator => {
                            if let Some(cg) = doc
                                .body
                                .get("animator")
                                .and_then(YamlValue::as_unity_ref)
                                .and_then(|r| r.guid)
                            {
                                merge_animators.push(MaMergeAnimatorData {
                                    go_fid,
                                    enabled,
                                    controller_guid: cg,
                                    layer_type: doc.body.get_i64("layerType").unwrap_or(5),
                                    path_mode: doc.body.get_i64("pathMode").unwrap_or(0),
                                    relative_root: MaObjectRef::parse(
                                        doc.body.get("relativePathRoot"),
                                    ),
                                    merge_mode: doc.body.get_i64("mergeAnimatorMode").unwrap_or(0),
                                    layer_priority: doc.body.get_i64("layerPriority").unwrap_or(0),
                                });
                            }
                        }
                        MaComponentKind::MergeBlendTree => {
                            if let Some(mref) = doc
                                .body
                                .get("BlendTree")
                                .and_then(YamlValue::as_unity_ref)
                            {
                                if let Some(mg) = mref.guid {
                                    merge_blend_trees.push(MaMergeBlendTreeData {
                                        go_fid,
                                        enabled,
                                        motion_guid: mg,
                                        motion_file_id: mref.file_id,
                                        path_mode: doc.body.get_i64("PathMode").unwrap_or(0),
                                        relative_root: MaObjectRef::parse(
                                            doc.body.get("RelativePathRoot"),
                                        ),
                                    });
                                }
                            }
                        }
                        MaComponentKind::MergeArmature => {
                            merge_armatures.push(MaMergeArmatureData {
                                go_fid,
                                enabled,
                                merge_target: MaObjectRef::parse(doc.body.get("mergeTarget")),
                                prefix: doc.body.get_str("prefix").unwrap_or("").to_string(),
                                suffix: doc.body.get_str("suffix").unwrap_or("").to_string(),
                            });
                        }
                        MaComponentKind::BoneProxy => {
                            bone_proxies.push(MaBoneProxyData {
                                go_fid,
                                enabled,
                                human_bone_id: doc.body.get_i64("boneReference").unwrap_or(55),
                                sub_path: doc
                                    .body
                                    .get_str("subPath")
                                    .unwrap_or("")
                                    .trim()
                                    .replace('\\', "/"),
                                attachment_mode: doc.body.get_i64("attachmentMode").unwrap_or(0),
                                match_scale: doc.body.get_bool("matchScale").unwrap_or(false),
                            });
                        }
                        MaComponentKind::BlendshapeSync => {
                            if !enabled {
                                continue;
                            }
                            let mut bindings = Vec::new();
                            if let Some(seq) = doc.body.get("Bindings").and_then(YamlValue::as_seq) {
                                for b in seq {
                                    let sref = MaObjectRef::parse(b.get("ReferenceMesh"));
                                    let src_bs =
                                        b.get_str("Blendshape").unwrap_or("").trim().to_string();
                                    let local_bs_raw = b
                                        .get_str("LocalBlendshape")
                                        .unwrap_or("")
                                        .trim()
                                        .to_string();
                                    let dst_bs = if local_bs_raw.is_empty() {
                                        src_bs.clone()
                                    } else {
                                        local_bs_raw
                                    };
                                    let keys = if b.get_bool("RemapCurveIsValid").unwrap_or(false)
                                        || b.get("RemapCurve").is_some()
                                    {
                                        parse_curve_keys(b.get("RemapCurve"))
                                    } else {
                                        Vec::new()
                                    };
                                    if !sref.is_empty() && !src_bs.is_empty() {
                                        bindings.push((sref, src_bs, dst_bs, keys));
                                    }
                                }
                            }
                            if !bindings.is_empty() {
                                raw_blendshape_syncs.push(RawBlendshapeSync { go_fid, bindings });
                            }
                        }
                        MaComponentKind::ScaleAdjuster => {
                            let scale = doc
                                .body
                                .get("m_Scale")
                                .and_then(YamlValue::as_vec3)
                                .unwrap_or([1.0, 1.0, 1.0]);
                            scale_adjusters.push(MaScaleAdjusterData {
                                go_fid,
                                enabled,
                                scale,
                            });
                        }
                        MaComponentKind::ReplaceObject => {
                            replace_objects.push(MaReplaceObjectData {
                                go_fid,
                                enabled,
                                target: MaObjectRef::parse(doc.body.get("targetObject")),
                            });
                        }
                        MaComponentKind::MoveTo => {
                            move_tos.push(MaMoveToData {
                                go_fid,
                                enabled,
                                target: MaObjectRef::parse(doc.body.get("target")),
                                match_position: doc.body.get_bool("matchPosition").unwrap_or(true),
                                match_rotation: doc.body.get_bool("matchRotation").unwrap_or(true),
                                match_scale: doc.body.get_bool("matchScale").unwrap_or(false),
                            });
                        }
                        MaComponentKind::PBBlocker => {
                            if enabled && go_fid != 0 {
                                pb_blockers.push(go_fid);
                            }
                        }
                        MaComponentKind::PlatformFilter => {
                            if enabled && go_fid != 0 {
                                let exclude = doc.body.get_bool("m_excludePlatform").unwrap_or(true);
                                let plat =
                                    doc.body.get_str("m_platform").unwrap_or("").trim().to_string();
                                platform_filters
                                    .entry(go_fid)
                                    .or_default()
                                    .push((exclude, plat));
                            }
                        }
                        MaComponentKind::VisibleHeadAccessory => {}
                    }
                }
                _ => {}
            }
        }
    }

    if !plan.present {
        return plan;
    }

    // Also synthesize parent->children from `tr_father` in case nested prefabs added children
    for (&child_tr, &parent_tr) in &tr_father {
        let entry = tr_children.entry(parent_tr).or_default();
        if !entry.contains(&child_tr) {
            entry.push(child_tr);
        }
    }

    // Identify avatar root GameObject (transform with no father; prefer one with children)
    let avatar_root_tr = go_to_tr
        .values()
        .copied()
        .filter(|tid| !tr_father.contains_key(tid))
        .max_by_key(|tid| tr_children.get(tid).map(|v| v.len()).unwrap_or(0))
        .unwrap_or(0);
    let avatar_root_go = tr_to_go.get(&avatar_root_tr).copied().unwrap_or(0);

    // Build relative path from avatar root -> go_fid (and go_fid -> rel_path)
    let mut path_to_go: HashMap<String, i64> = HashMap::new();
    let mut go_to_path: HashMap<i64, String> = HashMap::new();

    #[allow(clippy::too_many_arguments)]
    fn build_paths(
        tr_fid: i64,
        prefix: &str,
        is_root: bool,
        tr_to_go: &HashMap<i64, i64>,
        go_names: &HashMap<i64, String>,
        tr_children: &HashMap<i64, Vec<i64>>,
        visited: &mut HashSet<i64>,
        path_to_go: &mut HashMap<String, i64>,
        go_to_path: &mut HashMap<i64, String>,
    ) {
        if !visited.insert(tr_fid) {
            return;
        }
        let go_fid = tr_to_go.get(&tr_fid).copied().unwrap_or(0);
        let rel = if is_root {
            String::new()
        } else {
            let name = go_names.get(&go_fid).map(|s| s.as_str()).unwrap_or("");
            if prefix.is_empty() {
                name.to_string()
            } else {
                format!("{}/{}", prefix, name)
            }
        };
        if go_fid != 0 {
            go_to_path.insert(go_fid, rel.clone());
            if !rel.is_empty() {
                // Modular Avatar issue #308 safeguard: if multiple "Armature" siblings exist, prefer the one with children
                let should_insert = match path_to_go.get(&rel) {
                    None => true,
                    Some(&existing_go) => {
                        go_names.get(&go_fid).map(|s| s.as_str()) == Some("Armature")
                            && tr_children
                                .get(&tr_fid)
                                .map(|c| !c.is_empty())
                                .unwrap_or(false)
                            && existing_go != go_fid
                    }
                };
                if should_insert {
                    path_to_go.insert(rel.clone(), go_fid);
                }
            }
        }
        if let Some(children) = tr_children.get(&tr_fid) {
            for &ch in children {
                build_paths(
                    ch,
                    &rel,
                    false,
                    tr_to_go,
                    go_names,
                    tr_children,
                    visited,
                    path_to_go,
                    go_to_path,
                );
            }
        }
    }

    if avatar_root_tr != 0 {
        build_paths(
            avatar_root_tr,
            "",
            true,
            &tr_to_go,
            &go_names,
            &tr_children,
            &mut HashSet::new(),
            &mut path_to_go,
            &mut go_to_path,
        );
    }

    // Helper: resolve AvatarObjectReference -> go_fid
    let resolve_obj_ref = |oref: &MaObjectRef| -> Option<i64> {
        if oref.target_go_fid != 0 && go_names.contains_key(&oref.target_go_fid) {
            return Some(oref.target_go_fid);
        }
        if oref.reference_path == AVATAR_ROOT_TOKEN {
            return (avatar_root_go != 0).then_some(avatar_root_go);
        }
        if !oref.reference_path.is_empty() {
            if let Some(&gid) = path_to_go.get(&oref.reference_path) {
                return Some(gid);
            }
            // Fallback: tail name match if unique or exists in go_names
            if let Some(tail) = oref.reference_path.rsplit('/').next() {
                if let Some((&gid, _)) = go_names.iter().find(|(_, n)| n.as_str() == tail) {
                    return Some(gid);
                }
            }
        }
        None
    };

    // Helper: collect subtree go_fids & descendant names for any go_fid
    let collect_subtree = |root_go: i64| -> (Vec<i64>, Vec<String>) {
        let mut fids = Vec::new();
        let mut names = Vec::new();
        let mut stack = Vec::new();
        if let Some(&tr) = go_to_tr.get(&root_go) {
            stack.push(tr);
        } else if root_go != 0 {
            fids.push(root_go);
            if let Some(n) = go_names.get(&root_go) {
                names.push(n.clone());
            }
            return (fids, names);
        }
        let mut seen = HashSet::new();
        while let Some(tr) = stack.pop() {
            if !seen.insert(tr) {
                continue;
            }
            if let Some(&gid) = tr_to_go.get(&tr) {
                fids.push(gid);
                if let Some(n) = go_names.get(&gid) {
                    if !n.is_empty() && !names.contains(n) {
                        names.push(n.clone());
                    }
                }
            }
            if let Some(ch) = tr_children.get(&tr) {
                for &c in ch.iter().rev() {
                    stack.push(c);
                }
            }
        }
        (fids, names)
    };

    // Helper: parent go_fid of a go_fid
    let parent_go_of = |go_fid: i64| -> Option<i64> {
        let tr = *go_to_tr.get(&go_fid)?;
        let ptr = *tr_father.get(&tr)?;
        tr_to_go.get(&ptr).copied()
    };

    // 2. Evaluate `ModularAvatarPlatformFilter` (PC VRChat target)
    for (&go_fid, filters) in &platform_filters {
        let has_includes = filters.iter().any(|(ex, _)| !*ex);
        let is_included = filters
            .iter()
            .any(|(ex, p)| !*ex && (p == VRCHAT_PC_PLATFORM || p.contains("vrchat")));
        let is_excluded = filters
            .iter()
            .any(|(ex, p)| *ex && (p == VRCHAT_PC_PLATFORM || p.is_empty()));
        if (has_includes && !is_included) || is_excluded {
            let (sub_fids, sub_names) = collect_subtree(go_fid);
            for fid in sub_fids {
                plan.excluded_go_fids.insert(fid);
            }
            for n in sub_names {
                plan.excluded_node_names.insert(n);
            }
        }
    }

    // 3. Evaluate `ModularAvatarReplaceObject`
    for ro in &replace_objects {
        if !ro.enabled || plan.excluded_go_fids.contains(&ro.go_fid) {
            continue;
        }
        if let Some(target_go) = resolve_obj_ref(&ro.target) {
            if target_go != ro.go_fid {
                plan.excluded_go_fids.insert(target_go);
                if let Some(n) = go_names.get(&target_go) {
                    plan.excluded_node_names.insert(n.clone());
                }
            }
        }
    }

    // Helper: check if `go_fid` and all its ancestors are active (and not platform-excluded)
    let is_hierarchy_active = |go_fid: i64| -> bool {
        let mut cur = Some(go_fid);
        let mut steps = 0usize;
        while let Some(g) = cur {
            if plan.excluded_go_fids.contains(&g) || go_active.get(&g) == Some(&false) {
                return false;
            }
            if g == avatar_root_go || steps > 64 {
                break;
            }
            cur = parent_go_of(g);
            steps += 1;
        }
        true
    };

    // Helper: collect scoped `ModularAvatarParameters` along ancestor chain (root -> go_fid)
    let collect_scoped_params = |go_fid: i64| -> Vec<MaParamConfig> {
        let mut chain = Vec::new();
        let mut cur = Some(go_fid);
        let mut steps = 0usize;
        while let Some(g) = cur {
            chain.push(g);
            if g == avatar_root_go || steps > 64 {
                break;
            }
            cur = parent_go_of(g);
            steps += 1;
        }
        chain.reverse(); // outer -> inner
        let mut out = Vec::new();
        for g in chain {
            if let Some(list) = params_by_go.get(&g) {
                out.extend(list.iter().cloned());
            }
        }
        out
    };

    // Apply `ModularAvatarParameters` default values into `plan.param_defaults`
    plan.param_defaults = base_param_defaults.clone();
    for (&go_fid, plist) in &params_by_go {
        if plan.excluded_go_fids.contains(&go_fid) {
            continue;
        }
        let scope = collect_scoped_params(go_fid);
        for pc in plist {
            if pc.is_prefix {
                continue;
            }
            let effective_name = apply_param_remaps(&pc.name_or_prefix, &scope, go_fid);
            if pc.has_explicit_default {
                plan.param_defaults
                    .insert(effective_name, pc.default_value);
            }
        }
    }

    // 4. Collect structural modifiers: BoneProxy, MoveTo, MergeArmature, ScaleAdjuster, PBBlocker, BlendshapeSync
    for bp in bone_proxies {
        if bp.enabled && !plan.excluded_go_fids.contains(&bp.go_fid) {
            plan.bone_proxies.insert(bp.go_fid, bp);
        }
    }

    for mt in move_tos {
        if mt.enabled && !plan.excluded_go_fids.contains(&mt.go_fid) {
            if let Some(tgt_go) = resolve_obj_ref(&mt.target) {
                plan.move_tos.insert(
                    mt.go_fid,
                    (tgt_go, mt.match_position, mt.match_rotation, mt.match_scale),
                );
            }
        }
    }

    for ma in merge_armatures {
        if !ma.enabled || plan.excluded_go_fids.contains(&ma.go_fid) {
            continue;
        }
        let source_root_name = go_names.get(&ma.go_fid).cloned().unwrap_or_default();
        let (target_go_fid, target_root_name) = if let Some(tgt_go) = resolve_obj_ref(&ma.merge_target)
        {
            (tgt_go, go_names.get(&tgt_go).cloned().unwrap_or_default())
        } else if !ma.merge_target.reference_path.is_empty()
            || !ma.prefix.is_empty()
            || !ma.suffix.is_empty()
        {
            (0, ma.merge_target.reference_path.clone())
        } else {
            continue;
        };
        plan.merge_armatures.push(ResolvedMaMergeArmature {
            source_go_fid: ma.go_fid,
            source_root_name,
            target_go_fid,
            target_root_name,
            prefix: ma.prefix,
            suffix: ma.suffix,
        });
    }

    for sa in scale_adjusters {
        if sa.enabled && !plan.excluded_go_fids.contains(&sa.go_fid) {
            if (sa.scale[0] - 1.0).abs() > 1e-4
                || (sa.scale[1] - 1.0).abs() > 1e-4
                || (sa.scale[2] - 1.0).abs() > 1e-4
            {
                let name = go_names.get(&sa.go_fid).cloned().unwrap_or_default();
                plan.scale_adjusters.push((sa.go_fid, name, sa.scale));
            }
        }
    }

    for pb_go in pb_blockers {
        if !plan.excluded_go_fids.contains(&pb_go) {
            plan.pb_blocker_go_fids.insert(pb_go);
            if let Some(n) = go_names.get(&pb_go) {
                plan.pb_blocker_names.insert(n.clone());
            }
        }
    }

    for bss in raw_blendshape_syncs {
        if plan.excluded_go_fids.contains(&bss.go_fid) {
            continue;
        }
        let target_node_name = go_names.get(&bss.go_fid).cloned().unwrap_or_default();
        if target_node_name.is_empty() {
            continue;
        }
        for (src_ref, src_shape, dst_shape, remap_keys) in bss.bindings {
            // Resolve src_ref to node name if possible
            let mut resolved_ref = src_ref;
            if let Some(src_go) = resolve_obj_ref(&resolved_ref) {
                if let Some(sn) = go_names.get(&src_go) {
                    resolved_ref.reference_path = sn.clone();
                }
                resolved_ref.target_go_fid = src_go;
            }
            plan.blendshape_syncs.push(MaBlendshapeSyncBinding {
                target_go_fid: bss.go_fid,
                target_node_name: target_node_name.clone(),
                src_ref: resolved_ref,
                src_shape,
                dst_shape,
                remap_keys,
            });
        }
    }

    // Resolve MergeAnimator & MergeBlendTree relative path prefixes + scoped parameter remaps
    let resolve_motion_base_path = |go_fid: i64, path_mode: i64, rel_root: &MaObjectRef| -> String {
        if path_mode == 1 {
            return String::new(); // Absolute
        }
        let target_go = resolve_obj_ref(rel_root).unwrap_or(go_fid);
        go_to_path.get(&target_go).cloned().unwrap_or_default()
    };

    merge_animators.sort_by_key(|m| (m.merge_mode == 0, m.layer_priority));
    for ma in merge_animators {
        if !ma.enabled || plan.excluded_go_fids.contains(&ma.go_fid) {
            continue;
        }
        let path_prefix = resolve_motion_base_path(ma.go_fid, ma.path_mode, &ma.relative_root);
        let param_remaps = collect_scoped_params(ma.go_fid);
        plan.merged_animators.push(ResolvedMaMergeAnimator {
            controller_guid: ma.controller_guid,
            layer_type: ma.layer_type,
            merge_mode: ma.merge_mode,
            path_prefix,
            param_remaps,
        });
    }

    for mbt in merge_blend_trees {
        if !mbt.enabled || plan.excluded_go_fids.contains(&mbt.go_fid) {
            continue;
        }
        let path_prefix = resolve_motion_base_path(mbt.go_fid, mbt.path_mode, &mbt.relative_root);
        let param_remaps = collect_scoped_params(mbt.go_fid);
        plan.merged_blend_trees.push(ResolvedMaMergeBlendTree {
            motion_guid: mbt.motion_guid,
            motion_file_id: mbt.motion_file_id,
            path_prefix,
            param_remaps,
        });
    }

    // 5. Index MenuItems by GameObject so we can find closest ancestor controlling MenuItem
    //    (matching `ReactiveObjectAnalyzer.BuildConditions` + `ParameterAssignerPass.ShouldAssignParametersToMami`)
    let mut menu_item_by_go: HashMap<i64, usize> = HashMap::new();
    for (idx, mi) in menu_items.iter().enumerate() {
        if mi.enabled && !plan.excluded_go_fids.contains(&mi.go_fid) {
            menu_item_by_go.entry(mi.go_fid).or_insert(idx);
        }
    }

    let find_closest_menu_item = |start_go: i64| -> Option<usize> {
        let mut cur = Some(start_go);
        let mut steps = 0usize;
        while let Some(g) = cur {
            if let Some(&idx) = menu_item_by_go.get(&g) {
                return Some(idx);
            }
            if g == avatar_root_go || steps > 64 {
                break;
            }
            cur = parent_go_of(g);
            steps += 1;
        }
        None
    };

    // Track which MenuItems actually drive at least one ReactiveComponent (for empty-param allocation)
    let mut menu_items_with_reactions: HashSet<usize> = HashSet::new();
    let mark_reactive_go = |go_fid: i64, set: &mut HashSet<usize>| {
        if let Some(mi_idx) = find_closest_menu_item(go_fid) {
            let ct = menu_items[mi_idx].control_type;
            if ct == 101 || ct == 102 {
                set.insert(mi_idx);
            }
        }
    };
    for r in &raw_object_toggles {
        mark_reactive_go(r.go_fid, &mut menu_items_with_reactions);
    }
    for r in &raw_shape_changers {
        mark_reactive_go(r.go_fid, &mut menu_items_with_reactions);
    }
    for r in &raw_material_setters {
        mark_reactive_go(r.go_fid, &mut menu_items_with_reactions);
    }
    for r in &raw_material_swaps {
        mark_reactive_go(r.go_fid, &mut menu_items_with_reactions);
    }
    for r in &raw_mesh_cutters {
        mark_reactive_go(r.go_fid, &mut menu_items_with_reactions);
    }

    // 6. Parameter Assigner Pass (`ParameterAssignerPass.cs` + `MenuItemParameterAllocator.cs`)
    //    Resolve effective parameter names (applying scoped `ModularAvatarParameters` remaps & auto params)
    let mut menu_item_eff_param: Vec<String> = vec![String::new(); menu_items.len()];
    let mut menu_item_eff_val: Vec<f32> = menu_items.iter().map(|m| m.value).collect();
    let mut menu_item_eff_default: Vec<bool> = menu_items.iter().map(|m| m.is_default).collect();

    let mut items_by_param: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, mi) in menu_items.iter().enumerate() {
        if !mi.enabled || plan.excluded_go_fids.contains(&mi.go_fid) {
            continue;
        }
        let scope = collect_scoped_params(mi.go_fid);
        let eff_param = if !mi.parameter.is_empty() {
            apply_param_remaps(&mi.parameter, &scope, mi.go_fid)
        } else if (mi.control_type == 101 || mi.control_type == 102)
            && menu_items_with_reactions.contains(&idx)
        {
            format!("__MA/AutoParam/{}", mi.comp_fid)
        } else {
            String::new()
        };
        if !eff_param.is_empty() {
            menu_item_eff_param[idx] = eff_param.clone();
            if mi.control_type == 101 || mi.control_type == 102 {
                items_by_param.entry(eff_param).or_default().push(idx);
            }
        }
    }

    // Allocate automatic values per parameter group (matching `MenuItemParameterAllocator.Allocate`)
    for (param_name, indices) in &items_by_param {
        let declared_default = plan.param_defaults.get(param_name).copied();
        let mut selected_val: Option<i32> = None;
        if let Some(def) = declared_default {
            if def.abs() > 1e-4 {
                selected_val = Some(def.round() as i32);
            }
        }
        if selected_val.is_none() {
            if let Some(&manual_def_idx) = indices
                .iter()
                .find(|&&i| menu_items[i].is_default && !menu_items[i].automatic_value)
            {
                selected_val = Some(menu_items[manual_def_idx].value.round() as i32);
            } else if indices.len() == 1
                && menu_items[indices[0]].is_default
                && menu_items[indices[0]].automatic_value
            {
                selected_val = Some(1);
            }
        }

        let mut used_vals: HashSet<i32> = HashSet::new();
        if let Some(sv) = selected_val {
            used_vals.insert(sv);
        }
        for &i in indices {
            if !menu_items[i].automatic_value {
                let iv = menu_items[i].value.round() as i32;
                used_vals.insert(iv);
                if let Some(sv) = selected_val {
                    menu_item_eff_default[i] = iv == sv;
                }
            }
        }

        let mut next_pos = 1i32;
        if selected_val.is_none() {
            selected_val = Some(if used_vals.insert(0) {
                0
            } else {
                while !used_vals.insert(next_pos) {
                    next_pos += 1;
                }
                let v = next_pos;
                next_pos += 1;
                v
            });
        }

        let sv = selected_val.unwrap_or(0);
        for &i in indices {
            if menu_items[i].automatic_value {
                if menu_items[i].is_default {
                    menu_item_eff_val[i] = sv as f32;
                    menu_item_eff_default[i] = true;
                } else {
                    while !used_vals.insert(next_pos) {
                        next_pos += 1;
                    }
                    let v = next_pos;
                    next_pos += 1;
                    menu_item_eff_val[i] = v as f32;
                    menu_item_eff_default[i] = false;
                }
            }
        }

        // Record parameter default value if any item is default or auto-allocated
        if indices.iter().any(|&i| menu_item_eff_default[i]) {
            plan.param_defaults.insert(param_name.clone(), sv as f32);
        } else {
            plan.param_defaults.entry(param_name.clone()).or_insert(0.0);
        }
    }

    // 7. Walk Virtual Menu Tree (`VirtualMenu.cs` + `MenuInstallHook.cs`)
    //    Collect all installed MenuItems (and menus installed via `MenuInstaller.menuToAppend`)
    //    with their exact category / submenu hierarchy!
    let mut installers_targeted_by_install_target: HashSet<i64> = HashSet::new();
    let mut install_target_by_go: HashMap<i64, Vec<i64>> = HashMap::new();
    for mit in &menu_install_targets {
        if mit.installer_comp_fid != 0 {
            // Note from ModularAvatarMenuInstallTarget.cs: even a disabled MenuInstallTarget suppresses
            // the targeted installer's default `installTargetMenu` placement!
            installers_targeted_by_install_target.insert(mit.installer_comp_fid);
            if mit.enabled && !plan.excluded_go_fids.contains(&mit.go_fid) {
                install_target_by_go
                    .entry(mit.go_fid)
                    .or_default()
                    .push(mit.installer_comp_fid);
            }
        }
    }

    let installer_by_comp_fid: HashMap<i64, usize> = menu_installers
        .iter()
        .enumerate()
        .map(|(i, inst)| (inst.comp_fid, i))
        .collect();
    let menu_group_by_go: HashMap<i64, usize> = menu_groups
        .iter()
        .enumerate()
        .filter(|(_, g)| g.enabled && !plan.excluded_go_fids.contains(&g.go_fid))
        .map(|(i, g)| (g.go_fid, i))
        .collect();

    // Map target VRCExpressionsMenu asset GUID -> submenu name (so installers targeting a submenu land in that category!)
    let mut asset_menu_category: HashMap<String, String> = HashMap::new();
    if let Some(rmg) = root_menu_guid {
        asset_menu_category.insert(rmg.to_string(), "Menu".to_string());
        discover_asset_submenu_categories(rmg, "Menu", guid_to_text, &mut asset_menu_category);
    }

    // Also group installers by target menu GUID (`None` = root menu)
    let mut visited_menu_gos: HashSet<i64> = HashSet::new();
    let mut visited_installers: HashSet<i64> = HashSet::new();

    #[allow(clippy::too_many_arguments)]
    fn visit_menu_object(
        go_fid: i64,
        category: &str,
        menu_item_by_go: &HashMap<i64, usize>,
        menu_items: &[MaMenuItemData],
        menu_item_eff_param: &[String],
        menu_item_eff_val: &[f32],
        menu_item_eff_default: &[bool],
        menu_group_by_go: &HashMap<i64, usize>,
        menu_groups: &[MaMenuGroupData],
        install_target_by_go: &HashMap<i64, Vec<i64>>,
        installer_by_comp_fid: &HashMap<i64, usize>,
        menu_installers: &[MaMenuInstallerData],
        go_names: &HashMap<i64, String>,
        go_to_tr: &HashMap<i64, i64>,
        tr_children: &HashMap<i64, Vec<i64>>,
        tr_to_go: &HashMap<i64, i64>,
        excluded_gos: &HashSet<i64>,
        guid_to_text: &HashMap<String, String>,
        collect_scoped_params: &dyn Fn(i64) -> Vec<MaParamConfig>,
        visited_gos: &mut HashSet<i64>,
        visited_installers: &mut HashSet<i64>,
        out_items: &mut Vec<ResolvedMaMenuItem>,
    ) {
        if go_fid == 0 || excluded_gos.contains(&go_fid) || !visited_gos.insert(go_fid) {
            return;
        }

        // 1. MenuGroup: inline children of targetObject (or self) directly under `category`
        if let Some(&mg_idx) = menu_group_by_go.get(&go_fid) {
            let mg = &menu_groups[mg_idx];
            let children_root = if mg.target_go_fid != 0 {
                mg.target_go_fid
            } else {
                go_fid
            };
            if let Some(&tr) = go_to_tr.get(&children_root) {
                if let Some(ch_trs) = tr_children.get(&tr) {
                    for &ch_tr in ch_trs {
                        if let Some(&ch_go) = tr_to_go.get(&ch_tr) {
                            visit_menu_object(
                                ch_go,
                                category,
                                menu_item_by_go,
                                menu_items,
                                menu_item_eff_param,
                                menu_item_eff_val,
                                menu_item_eff_default,
                                menu_group_by_go,
                                menu_groups,
                                install_target_by_go,
                                installer_by_comp_fid,
                                menu_installers,
                                go_names,
                                go_to_tr,
                                tr_children,
                                tr_to_go,
                                excluded_gos,
                                guid_to_text,
                                collect_scoped_params,
                                visited_gos,
                                visited_installers,
                                out_items,
                            );
                        }
                    }
                }
            }
        }

        // 2. MenuInstallTarget: inline targeted MenuInstaller(s) right here
        if let Some(inst_fids) = install_target_by_go.get(&go_fid) {
            for &ifid in inst_fids {
                if let Some(&inst_idx) = installer_by_comp_fid.get(&ifid) {
                    visit_installer(
                        inst_idx,
                        category,
                        menu_item_by_go,
                        menu_items,
                        menu_item_eff_param,
                        menu_item_eff_val,
                        menu_item_eff_default,
                        menu_group_by_go,
                        menu_groups,
                        install_target_by_go,
                        installer_by_comp_fid,
                        menu_installers,
                        go_names,
                        go_to_tr,
                        tr_children,
                        tr_to_go,
                        excluded_gos,
                        guid_to_text,
                        collect_scoped_params,
                        visited_gos,
                        visited_installers,
                        out_items,
                    );
                }
            }
        }

        // 3. MenuItem
        if let Some(&mi_idx) = menu_item_by_go.get(&go_fid) {
            let mi = &menu_items[mi_idx];
            let display_name = if !mi.label.is_empty() {
                mi.label.clone()
            } else {
                go_names
                    .get(&go_fid)
                    .cloned()
                    .unwrap_or_else(|| "MenuItem".to_string())
            };

            if mi.control_type == 103 {
                // SubMenu!
                let sub_cat = if display_name.is_empty() {
                    category.to_string()
                } else {
                    display_name
                };
                if mi.menu_source == 0 {
                    // SubmenuSource.MenuAsset
                    if let Some(ref smg) = mi.sub_menu_guid {
                        let scope = collect_scoped_params(go_fid);
                        collect_asset_menu_items(
                            smg,
                            &sub_cat,
                            go_fid,
                            &scope,
                            guid_to_text,
                            &mut HashSet::new(),
                            out_items,
                        );
                    }
                } else {
                    // SubmenuSource.Children
                    let children_root = if mi.other_children_go_fid != 0 {
                        mi.other_children_go_fid
                    } else {
                        go_fid
                    };
                    if let Some(&tr) = go_to_tr.get(&children_root) {
                        if let Some(ch_trs) = tr_children.get(&tr) {
                            for &ch_tr in ch_trs {
                                if let Some(&ch_go) = tr_to_go.get(&ch_tr) {
                                    visit_menu_object(
                                        ch_go,
                                        &sub_cat,
                                        menu_item_by_go,
                                        menu_items,
                                        menu_item_eff_param,
                                        menu_item_eff_val,
                                        menu_item_eff_default,
                                        menu_group_by_go,
                                        menu_groups,
                                        install_target_by_go,
                                        installer_by_comp_fid,
                                        menu_installers,
                                        go_names,
                                        go_to_tr,
                                        tr_children,
                                        tr_to_go,
                                        excluded_gos,
                                        guid_to_text,
                                        collect_scoped_params,
                                        visited_gos,
                                        visited_installers,
                                        out_items,
                                    );
                                }
                            }
                        }
                    }
                }
            } else {
                let scope = collect_scoped_params(go_fid);
                let sub_params: Vec<String> = mi
                    .sub_parameters
                    .iter()
                    .filter(|s| !s.is_empty())
                    .map(|s| apply_param_remaps(s, &scope, go_fid))
                    .collect();
                out_items.push(ResolvedMaMenuItem {
                    comp_fid: mi.comp_fid,
                    go_fid,
                    category: category.to_string(),
                    name: display_name,
                    control_type: mi.control_type,
                    param: menu_item_eff_param[mi_idx].clone(),
                    sub_params,
                    value: menu_item_eff_val[mi_idx],
                    is_default: menu_item_eff_default[mi_idx],
                    icon_guid: mi.icon_guid.clone(),
                });
            }
        }

        visited_gos.remove(&go_fid);
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_installer(
        inst_idx: usize,
        category: &str,
        menu_item_by_go: &HashMap<i64, usize>,
        menu_items: &[MaMenuItemData],
        menu_item_eff_param: &[String],
        menu_item_eff_val: &[f32],
        menu_item_eff_default: &[bool],
        menu_group_by_go: &HashMap<i64, usize>,
        menu_groups: &[MaMenuGroupData],
        install_target_by_go: &HashMap<i64, Vec<i64>>,
        installer_by_comp_fid: &HashMap<i64, usize>,
        menu_installers: &[MaMenuInstallerData],
        go_names: &HashMap<i64, String>,
        go_to_tr: &HashMap<i64, i64>,
        tr_children: &HashMap<i64, Vec<i64>>,
        tr_to_go: &HashMap<i64, i64>,
        excluded_gos: &HashSet<i64>,
        guid_to_text: &HashMap<String, String>,
        collect_scoped_params: &dyn Fn(i64) -> Vec<MaParamConfig>,
        visited_gos: &mut HashSet<i64>,
        visited_installers: &mut HashSet<i64>,
        out_items: &mut Vec<ResolvedMaMenuItem>,
    ) {
        let inst = &menu_installers[inst_idx];
        if !inst.enabled
            || excluded_gos.contains(&inst.go_fid)
            || !visited_installers.insert(inst.comp_fid)
        {
            return;
        }
        let has_menu_source = menu_item_by_go.contains_key(&inst.go_fid)
            || menu_group_by_go.contains_key(&inst.go_fid)
            || install_target_by_go.contains_key(&inst.go_fid);
        if has_menu_source {
            visit_menu_object(
                inst.go_fid,
                category,
                menu_item_by_go,
                menu_items,
                menu_item_eff_param,
                menu_item_eff_val,
                menu_item_eff_default,
                menu_group_by_go,
                menu_groups,
                install_target_by_go,
                installer_by_comp_fid,
                menu_installers,
                go_names,
                go_to_tr,
                tr_children,
                tr_to_go,
                excluded_gos,
                guid_to_text,
                collect_scoped_params,
                visited_gos,
                visited_installers,
                out_items,
            );
        } else if let Some(ref mta_guid) = inst.menu_to_append_guid {
            let scope = collect_scoped_params(inst.go_fid);
            collect_asset_menu_items(
                mta_guid,
                category,
                inst.go_fid,
                &scope,
                guid_to_text,
                &mut HashSet::new(),
                out_items,
            );
        }
        visited_installers.remove(&inst.comp_fid);
    }

    // Visit all root-level / target-menu installers (skipping those claimed by a `MenuInstallTarget`)
    for (inst_idx, inst) in menu_installers.iter().enumerate() {
        if !inst.enabled || plan.excluded_go_fids.contains(&inst.go_fid) {
            continue;
        }
        if installers_targeted_by_install_target.contains(&inst.comp_fid) {
            continue;
        }
        let target_cat = inst
            .install_target_guid
            .as_ref()
            .and_then(|g| asset_menu_category.get(g))
            .map(|s| s.as_str())
            .unwrap_or("Menu");
        visit_installer(
            inst_idx,
            target_cat,
            &menu_item_by_go,
            &menu_items,
            &menu_item_eff_param,
            &menu_item_eff_val,
            &menu_item_eff_default,
            &menu_group_by_go,
            &menu_groups,
            &install_target_by_go,
            &installer_by_comp_fid,
            &menu_installers,
            &go_names,
            &go_to_tr,
            &tr_children,
            &tr_to_go,
            &plan.excluded_go_fids,
            guid_to_text,
            &collect_scoped_params,
            &mut visited_menu_gos,
            &mut visited_installers,
            &mut plan.menu_items,
        );
    }

    // Fallback: if an avatar has `MenuItem`s with reactive components that weren't reached by any
    // `MenuInstaller` (rare, e.g. author forgot MenuInstaller or relied on direct children), include them cleanly
    let visited_mi_fids: HashSet<i64> = plan.menu_items.iter().map(|m| m.comp_fid).collect();
    for (idx, mi) in menu_items.iter().enumerate() {
        if !mi.enabled
            || plan.excluded_go_fids.contains(&mi.go_fid)
            || mi.control_type == 103
            || visited_mi_fids.contains(&mi.comp_fid)
            || !menu_items_with_reactions.contains(&idx)
        {
            continue;
        }
        let display_name = if !mi.label.is_empty() {
            mi.label.clone()
        } else {
            go_names
                .get(&mi.go_fid)
                .cloned()
                .unwrap_or_else(|| "MenuItem".to_string())
        };
        let parent_cat = parent_go_of(mi.go_fid)
            .and_then(|pg| go_names.get(&pg))
            .filter(|n| !n.is_empty() && parent_go_of(mi.go_fid) != Some(avatar_root_go))
            .cloned()
            .unwrap_or_else(|| "Menu".to_string());
        plan.menu_items.push(ResolvedMaMenuItem {
            comp_fid: mi.comp_fid,
            go_fid: mi.go_fid,
            category: parent_cat,
            name: display_name,
            control_type: mi.control_type,
            param: menu_item_eff_param[idx].clone(),
            sub_params: Vec::new(),
            value: menu_item_eff_val[idx],
            is_default: menu_item_eff_default[idx],
            icon_guid: mi.icon_guid.clone(),
        });
    }

    // 8. Compile all ReactiveComponents into `plan.reactions` + static default overrides
    let menu_item_comp_for_go = |go_fid: i64| -> Option<i64> {
        let idx = find_closest_menu_item(go_fid)?;
        let ct = menu_items[idx].control_type;
        if ct == 101 || ct == 102 {
            Some(menu_items[idx].comp_fid)
        } else {
            None
        }
    };

    // Map comp_fid -> whether that MenuItem is ON by default
    let menu_item_default_on: HashMap<i64, bool> = menu_items
        .iter()
        .enumerate()
        .map(|(i, m)| (m.comp_fid, menu_item_eff_default[i]))
        .collect();

    // Helper: is a reaction rule active at the avatar's initial default state?
    let is_rule_active_at_default = |ctrl_fid: Option<i64>, ancestors_active: bool, inverted: bool| -> bool {
        let cond = match ctrl_fid {
            Some(cf) => ancestors_active && menu_item_default_on.get(&cf).copied().unwrap_or(false),
            None => ancestors_active,
        };
        if inverted { !cond } else { cond }
    };

    // 8a. ObjectToggle
    for ot in raw_object_toggles {
        if plan.excluded_go_fids.contains(&ot.go_fid) {
            continue;
        }
        let ctrl_fid = menu_item_comp_for_go(ot.go_fid);
        let anc_active = is_hierarchy_active(ot.go_fid);
        let active_at_default = is_rule_active_at_default(ctrl_fid, anc_active, ot.inverted);

        for (oref, target_active) in ot.entries {
            let target_go = resolve_obj_ref(&oref).unwrap_or(0);
            let (sub_fids, sub_names) = if target_go != 0 {
                let res = collect_subtree(target_go);
                plan.go_subtree_fids.insert(target_go, res.0.clone());
                plan.go_descendant_names.insert(target_go, res.1.clone());
                res
            } else {
                let tail = oref
                    .reference_path
                    .rsplit('/')
                    .next()
                    .filter(|s| !s.is_empty())
                    .map(|s| vec![s.to_string()])
                    .unwrap_or_default();
                (Vec::new(), tail)
            };
            if sub_names.is_empty() && sub_fids.is_empty() {
                continue;
            }
            if active_at_default {
                for &fid in &sub_fids {
                    plan.static_go_active.insert(fid, target_active);
                }
                for n in &sub_names {
                    plan.static_node_active.insert(n.clone(), target_active);
                }
            }
            plan.reactions.push(MaReactionRule {
                host_go_fid: ot.go_fid,
                inverted: ot.inverted,
                controller_menu_item_fid: ctrl_fid,
                ancestors_active: anc_active,
                action: MaReactionAction::ObjectActive {
                    target_go_fid: target_go,
                    target_nodes: sub_names,
                    active: target_active,
                },
            });
        }
    }

    // 8b. ShapeChanger (Set & Delete)
    for sc in raw_shape_changers {
        if plan.excluded_go_fids.contains(&sc.go_fid) {
            continue;
        }
        let ctrl_fid = menu_item_comp_for_go(sc.go_fid);
        let anc_active = is_hierarchy_active(sc.go_fid);
        let active_at_default = is_rule_active_at_default(ctrl_fid, anc_active, sc.inverted);

        for (oref, shape_name, ctype, val_pct) in sc.entries {
            let target_node = resolve_obj_ref(&oref)
                .and_then(|g| go_names.get(&g).cloned())
                .or_else(|| {
                    oref.reference_path
                        .rsplit('/')
                        .next()
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string())
                });
            let Some(target_node) = target_node else {
                continue;
            };
            if ctype == 0 {
                // ShapeChangeType.Delete
                let spec = MaMeshCutSpec {
                    target_node_name: target_node.clone(),
                    union_mode: true,
                    filters: vec![MaVertexFilter::ByShape {
                        shapes: vec![shape_name.clone()],
                        threshold: sc.threshold,
                        selection_mode: MaSelectionMode::AnyVertex,
                    }],
                };
                let cut_tag = if ctrl_fid.is_none() {
                    if active_at_default {
                        plan.static_mesh_cuts.push(spec);
                    }
                    None
                } else {
                    let tag = format!("__ma_cut_{}", plan.dynamic_mesh_cuts.len());
                    plan.dynamic_mesh_cuts
                        .push((tag.clone(), !active_at_default, spec));
                    Some(tag)
                };
                plan.reactions.push(MaReactionRule {
                    host_go_fid: sc.go_fid,
                    inverted: sc.inverted,
                    controller_menu_item_fid: ctrl_fid,
                    ancestors_active: anc_active,
                    action: MaReactionAction::ShapeDelete {
                        target_node,
                        shape_name,
                        cut_tag,
                    },
                });
            } else {
                // ShapeChangeType.Set
                let w = (val_pct / 100.0).clamp(0.0, 1.0);
                if active_at_default {
                    plan.static_shape_values
                        .entry(target_node.clone())
                        .or_default()
                        .insert(shape_name.clone(), w);
                }
                plan.reactions.push(MaReactionRule {
                    host_go_fid: sc.go_fid,
                    inverted: sc.inverted,
                    controller_menu_item_fid: ctrl_fid,
                    ancestors_active: anc_active,
                    action: MaReactionAction::ShapeSet {
                        target_node,
                        shape_name,
                        value_0_1: w,
                    },
                });
            }
        }
    }

    // 8c. MaterialSetter
    for ms in raw_material_setters {
        if plan.excluded_go_fids.contains(&ms.go_fid) {
            continue;
        }
        let ctrl_fid = menu_item_comp_for_go(ms.go_fid);
        let anc_active = is_hierarchy_active(ms.go_fid);
        let active_at_default = is_rule_active_at_default(ctrl_fid, anc_active, ms.inverted);

        for (oref, slot, mat_guid) in ms.entries {
            let target_node = resolve_obj_ref(&oref)
                .and_then(|g| go_names.get(&g).cloned())
                .or_else(|| {
                    oref.reference_path
                        .rsplit('/')
                        .next()
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string())
                });
            let Some(target_node) = target_node else {
                continue;
            };
            if active_at_default {
                plan.static_material_sets
                    .insert((target_node.clone(), slot), mat_guid.clone());
            }
            plan.reactions.push(MaReactionRule {
                host_go_fid: ms.go_fid,
                inverted: ms.inverted,
                controller_menu_item_fid: ctrl_fid,
                ancestors_active: anc_active,
                action: MaReactionAction::MaterialSet {
                    target_node,
                    slot,
                    mat_guid,
                },
            });
        }
    }

    // 8d. MaterialSwap
    for msw in raw_material_swaps {
        if plan.excluded_go_fids.contains(&msw.go_fid) {
            continue;
        }
        let ctrl_fid = menu_item_comp_for_go(msw.go_fid);
        let anc_active = is_hierarchy_active(msw.go_fid);
        let active_at_default = is_rule_active_at_default(ctrl_fid, anc_active, msw.inverted);
        let root_go = if msw.root_ref.is_empty() {
            None
        } else {
            resolve_obj_ref(&msw.root_ref)
        };
        if let Some(rg) = root_go {
            let (sub_fids, sub_names) = collect_subtree(rg);
            plan.go_subtree_fids.insert(rg, sub_fids);
            plan.go_descendant_names.insert(rg, sub_names);
        }

        for (from_guid, to_guid) in msw.swaps {
            if active_at_default {
                plan.static_material_swaps
                    .push((root_go, from_guid.clone(), to_guid.clone()));
            }
            plan.reactions.push(MaReactionRule {
                host_go_fid: msw.go_fid,
                inverted: msw.inverted,
                controller_menu_item_fid: ctrl_fid,
                ancestors_active: anc_active,
                action: MaReactionAction::MaterialSwap {
                    root_go_fid: root_go,
                    from_guid,
                    to_guid,
                },
            });
        }
    }

    // 8e. MeshCutter + VertexFilters
    for mc in raw_mesh_cutters {
        if plan.excluded_go_fids.contains(&mc.go_fid) {
            continue;
        }
        let Some(mut filters) = vertex_filters_by_go.get(&mc.go_fid).cloned() else {
            continue;
        };
        if filters.is_empty() {
            continue;
        }
        // Resolve any `__fid:N` bone names in VertexFilterByBone
        for f in &mut filters {
            if let MaVertexFilter::ByBone { bone_name, .. } = f {
                if let Some(fid_str) = bone_name.strip_prefix("__fid:") {
                    if let Ok(fid) = fid_str.parse::<i64>() {
                        if let Some(n) = go_names.get(&fid) {
                            *bone_name = n.clone();
                        }
                    }
                }
            }
        }
        let target_node = resolve_obj_ref(&mc.target_ref)
            .and_then(|g| go_names.get(&g).cloned())
            .or_else(|| {
                mc.target_ref
                    .reference_path
                    .rsplit('/')
                    .next()
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
            });
        let Some(target_node) = target_node else {
            continue;
        };
        let ctrl_fid = menu_item_comp_for_go(mc.go_fid);
        let anc_active = is_hierarchy_active(mc.go_fid);
        let active_at_default = is_rule_active_at_default(ctrl_fid, anc_active, mc.inverted);

        let spec = MaMeshCutSpec {
            target_node_name: target_node,
            union_mode: mc.multi_mode == 0,
            filters,
        };
        if ctrl_fid.is_none() {
            if active_at_default {
                plan.static_mesh_cuts.push(spec);
            }
        } else {
            let cut_tag = format!("__ma_cut_{}", plan.dynamic_mesh_cuts.len());
            plan.dynamic_mesh_cuts
                .push((cut_tag.clone(), !active_at_default, spec));
            plan.reactions.push(MaReactionRule {
                host_go_fid: mc.go_fid,
                inverted: mc.inverted,
                controller_menu_item_fid: ctrl_fid,
                ancestors_active: anc_active,
                action: MaReactionAction::MeshCut { cut_tag },
            });
        }
    }

    // Store renderer/hierarchy maps for downstream MaterialSwap & BlendshapeSync resolution
    for &rg in &renderer_go_fids {
        let (fids, names) = collect_subtree(rg);
        plan.go_subtree_fids.entry(rg).or_insert(fids);
        plan.go_descendant_names.entry(rg).or_insert(names);
    }
    plan.go_names = go_names;
    plan.renderer_slot_mat_guids = renderer_slot_mat_guids;

    log::info!(
        "Modular Avatar 解析完成: menuItems={}, reactions={}, mergeAnimators={}, mergeBlendTrees={}, boneProxies={}, mergeArmatures={}, blendshapeSyncs={}, scaleAdjusters={}, pbBlockers={}, staticCuts={}",
        plan.menu_items.len(),
        plan.reactions.len(),
        plan.merged_animators.len(),
        plan.merged_blend_trees.len(),
        plan.bone_proxies.len(),
        plan.merge_armatures.len(),
        plan.blendshape_syncs.len(),
        plan.scale_adjusters.len(),
        plan.pb_blocker_go_fids.len(),
        plan.static_mesh_cuts.len(),
    );

    plan
}

fn discover_asset_submenu_categories(
    menu_guid: &str,
    cur_cat: &str,
    guid_to_text: &HashMap<String, String>,
    out: &mut HashMap<String, String>,
) {
    let Some(txt) = guid_to_text.get(menu_guid) else {
        return;
    };
    for doc in parse_unity_documents(txt) {
        let Some(controls) = doc.body.get("controls").and_then(YamlValue::as_seq) else {
            continue;
        };
        for ctrl in controls {
            if ctrl.get_i64("type") == Some(103) {
                let name = ctrl.get_str("name").unwrap_or("").trim();
                let sub_cat = if name.is_empty() { cur_cat } else { name };
                if let Some(sg) = ctrl
                    .get("subMenu")
                    .and_then(YamlValue::as_unity_ref)
                    .and_then(|r| r.guid)
                {
                    if !out.contains_key(&sg) {
                        out.insert(sg.clone(), sub_cat.to_string());
                        discover_asset_submenu_categories(&sg, sub_cat, guid_to_text, out);
                    }
                }
            }
        }
    }
}

fn collect_asset_menu_items(
    menu_guid: &str,
    category: &str,
    installer_go_fid: i64,
    scope: &[MaParamConfig],
    guid_to_text: &HashMap<String, String>,
    visited: &mut HashSet<String>,
    out: &mut Vec<ResolvedMaMenuItem>,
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
                if let Some(sg) = ctrl
                    .get("subMenu")
                    .and_then(YamlValue::as_unity_ref)
                    .and_then(|r| r.guid)
                {
                    let sub_cat = if name.is_empty() {
                        category.to_string()
                    } else {
                        name
                    };
                    collect_asset_menu_items(
                        &sg,
                        &sub_cat,
                        installer_go_fid,
                        scope,
                        guid_to_text,
                        visited,
                        out,
                    );
                }
                continue;
            }
            if name.is_empty() {
                continue;
            }
            let raw_param = ctrl
                .get("parameter")
                .and_then(|p| p.get_str("name"))
                .unwrap_or("")
                .trim()
                .to_string();
            let param = if raw_param.is_empty() {
                String::new()
            } else {
                apply_param_remaps(&raw_param, scope, installer_go_fid)
            };
            let sub_params: Vec<String> = ctrl
                .get("subParameters")
                .and_then(YamlValue::as_seq)
                .map(|seq| {
                    seq.iter()
                        .filter_map(|p| p.get_str("name"))
                        .map(|s| s.trim())
                        .filter(|s| !s.is_empty())
                        .map(|s| apply_param_remaps(s, scope, installer_go_fid))
                        .collect()
                })
                .unwrap_or_default();
            let value = ctrl.get_f32("value").unwrap_or(1.0);
            out.push(ResolvedMaMenuItem {
                comp_fid: 0,
                go_fid: installer_go_fid,
                category: category.to_string(),
                name,
                control_type: ctype,
                param,
                sub_params,
                value,
                is_default: false,
                icon_guid,
            });
        }
    }
}

/// Apply scoped `ModularAvatarParameters` remappings (inner -> outer, matching `RenameParametersHook`).
pub(crate) fn apply_param_remaps(
    raw_name: &str,
    scope_outer_to_inner: &[MaParamConfig],
    go_fid: i64,
) -> String {
    let mut name = raw_name.to_string();
    // Apply from innermost scope outward so nested prefixes/remaps compose naturally
    for pc in scope_outer_to_inner.iter().rev() {
        if pc.is_prefix {
            if let Some(rest) = name.strip_prefix(&pc.name_or_prefix) {
                if !pc.remap_to.is_empty() {
                    name = format!("{}{}", pc.remap_to, rest);
                } else if pc.internal_parameter {
                    name = format!("{}${:x}{}", pc.name_or_prefix, go_fid as u64, rest);
                }
            }
        } else if name == pc.name_or_prefix {
            if !pc.remap_to.is_empty() {
                name = pc.remap_to.clone();
            } else if pc.internal_parameter {
                name = format!("{}${:x}", name, go_fid as u64);
            }
        }
    }
    name
}

fn parse_curve_keys(val: Option<&YamlValue>) -> Vec<(f32, f32)> {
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

// ============================================================================
// BoneProxy World Transform Math & MergeArmature Bone Matching
// ============================================================================

/// Compute the effective world transform of a GameObject with `ModularAvatarBoneProxy`
/// attached to `target_world` (`BoneProxyProcessor.cs` lines 81-127).
pub(crate) fn compute_bone_proxy_world_mat(
    proxy: &MaBoneProxyData,
    orig_world: Mat4,
    target_world: Mat4,
) -> Mat4 {
    let (orig_scale, orig_rot, orig_pos) = orig_world.to_scale_rotation_translation();
    let (tgt_scale, tgt_rot, tgt_pos) = target_world.to_scale_rotation_translation();

    let (keep_pos, keep_rot) = match proxy.attachment_mode {
        2 => (true, true),   // AsChildKeepWorldPose
        4 => (true, false),  // AsChildKeepPosition
        3 => (false, true),  // AsChildKeepRotation
        _ => (false, false), // Unset / AsChildAtRoot
    };

    let final_pos = if keep_pos { orig_pos } else { tgt_pos };
    let final_rot = if keep_rot { orig_rot } else { tgt_rot };
    let final_scale = if proxy.match_scale {
        tgt_scale
    } else {
        orig_scale
    };

    Mat4::from_scale_rotation_translation(final_scale, final_rot, final_pos)
}

/// Strip `prefix` and `suffix` from an outfit bone name according to `ModularAvatarMergeArmature`.
pub(crate) fn strip_merge_armature_affixes<'a>(
    bone_name: &'a str,
    prefix: &str,
    suffix: &str,
) -> Option<&'a str> {
    let s = bone_name.strip_prefix(prefix)?;
    let s = s.strip_suffix(suffix)?;
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

/// Normalize bone names for heuristic matching (mirrors `HeuristicBoneMapper.NormalizeName`).
pub(crate) fn normalize_ma_bone_name(name: &str) -> String {
    name.chars()
        .filter(|c| c.is_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Propagate blendshape weight overrides through `ModularAvatarBlendshapeSync` bindings
/// (transitive & cycle-safe, matching `ReactiveObjectAnalyzer.LocateBlendshapeSyncs`).
pub(crate) fn propagate_blendshape_sync_ops(
    syncs: &[MaBlendshapeSyncBinding],
    morph_ops: &mut Vec<(String, String, f32, f32)>,
) {
    if syncs.is_empty() || morph_ops.is_empty() {
        return;
    }
    let mut visited: HashSet<(String, String)> = morph_ops
        .iter()
        .map(|(n, bs, _, _)| (n.to_ascii_lowercase(), bs.to_ascii_lowercase()))
        .collect();
    let mut queue: Vec<(String, String, f32, f32)> = morph_ops.clone();

    while let Some((src_node, src_bs, on_w, off_w)) = queue.pop() {
        for binding in syncs {
            let bind_src_node = binding
                .src_ref
                .reference_path
                .rsplit('/')
                .next()
                .unwrap_or("");
            if !bind_src_node.eq_ignore_ascii_case(&src_node)
                || binding.src_shape != src_bs
            {
                continue;
            }
            let key = (
                binding.target_node_name.to_ascii_lowercase(),
                binding.dst_shape.to_ascii_lowercase(),
            );
            if !visited.insert(key) {
                continue;
            }
            let mapped_on = if on_w.is_nan() {
                f32::NAN
            } else {
                binding.eval_weight_0_1(on_w)
            };
            let mapped_off = if off_w.is_nan() {
                f32::NAN
            } else {
                binding.eval_weight_0_1(off_w)
            };
            let next = (
                binding.target_node_name.clone(),
                binding.dst_shape.clone(),
                mapped_on,
                mapped_off,
            );
            morph_ops.push(next.clone());
            queue.push(next);
        }
    }
}

/// Evaluate a `MaMeshCutSpec` against a mesh's vertices/indices/blendshapes/weights/UVs and
/// return a per-triangle boolean mask (`true` = remove/cut this triangle).
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_mesh_cut_triangle_mask(
    spec: &MaMeshCutSpec,
    positions: &[Vec3],
    uvs: &[glam::Vec2],
    indices: &[u32],
    submesh_ranges: &[(u32, u32)], // (first_index, index_count) per material slot
    blendshapes: &[(String, f32, Vec<(u32, Vec3)>)],
    bone_names: &[String],
    skin_bones: &[usize],
    bone_indices: &[[u16; 4]],
    bone_weights: &[[f32; 4]],
    extracted_paths: &HashMap<String, std::path::PathBuf>,
) -> Vec<bool> {
    let tri_count = indices.len() / 3;
    if tri_count == 0 || spec.filters.is_empty() {
        return vec![false; tri_count];
    }

    // Build per-triangle material slot lookup (for VertexFilterByMask)
    let mut tri_slot = vec![0i32; tri_count];
    for (slot_idx, &(first, count)) in submesh_ranges.iter().enumerate() {
        let start_tri = (first as usize) / 3;
        let end_tri = ((first + count) as usize / 3).min(tri_count);
        for s in &mut tri_slot[start_tri..end_tri] {
            *s = slot_idx as i32;
        }
    }

    // Preload any mask textures
    let mut mask_images: HashMap<String, image::RgbaImage> = HashMap::new();
    for f in &spec.filters {
        if let MaVertexFilter::ByMask { mask_tex_guid, .. } = f {
            if !mask_images.contains_key(mask_tex_guid) {
                if let Some(p) = extracted_paths.get(mask_tex_guid) {
                    if let Ok(img) = image::open(p) {
                        mask_images.insert(mask_tex_guid.clone(), img.to_rgba8());
                    }
                }
            }
        }
    }

    // Evaluate each filter into a per-triangle boolean mask
    let mut filter_masks: Vec<Vec<bool>> = Vec::with_capacity(spec.filters.len());

    for filter in &spec.filters {
        let mut tmask = vec![false; tri_count];
        match filter {
            MaVertexFilter::ByShape {
                shapes,
                threshold,
                selection_mode,
            } => {
                let mut v_sel = vec![false; positions.len()];
                let thr_sq = threshold * threshold;
                for sname in shapes {
                    if let Some((_, _, deltas)) =
                        blendshapes.iter().find(|(n, _, _)| n == sname)
                    {
                        for &(vi, d) in deltas {
                            if (vi as usize) < v_sel.len() && d.length_squared() > thr_sq {
                                v_sel[vi as usize] = true;
                            }
                        }
                    }
                }
                apply_vertex_sel_to_tris(&v_sel, indices, *selection_mode, &mut tmask);
            }
            MaVertexFilter::ByAxis {
                center,
                axis,
                selection_mode,
            } => {
                // Convert Unity LH -> RH Y-up (-X)
                let c = Vec3::new(-center[0], center[1], center[2]);
                let a = Vec3::new(-axis[0], axis[1], axis[2]);
                if *selection_mode == MaSelectionMode::Centroid {
                    for ti in 0..tri_count {
                        let i0 = indices[ti * 3] as usize;
                        let i1 = indices[ti * 3 + 1] as usize;
                        let i2 = indices[ti * 3 + 2] as usize;
                        if i0 < positions.len() && i1 < positions.len() && i2 < positions.len() {
                            let mid = (positions[i0] + positions[i1] + positions[i2]) / 3.0;
                            tmask[ti] = (mid - c).dot(a) > 0.0;
                        }
                    }
                } else {
                    let v_sel: Vec<bool> = positions
                        .iter()
                        .map(|&p| (p - c).dot(a) > 0.0)
                        .collect();
                    apply_vertex_sel_to_tris(&v_sel, indices, *selection_mode, &mut tmask);
                }
            }
            MaVertexFilter::ByBone {
                bone_name,
                threshold,
                selection_mode,
            } => {
                // Match skin_bones indices whose bone_names[node_idx] == bone_name
                let mut target_skin_slots: HashSet<u16> = HashSet::new();
                for (slot, &node_idx) in skin_bones.iter().enumerate() {
                    if let Some(bn) = bone_names.get(node_idx) {
                        if bn == bone_name {
                            target_skin_slots.insert(slot as u16);
                        }
                    }
                }
                if !target_skin_slots.is_empty() && bone_indices.len() == positions.len() {
                    let mut v_sel = vec![false; positions.len()];
                    for vi in 0..positions.len() {
                        let mut sum = 0.0f32;
                        for k in 0..4 {
                            if target_skin_slots.contains(&bone_indices[vi][k]) {
                                sum += bone_weights[vi][k];
                            }
                        }
                        v_sel[vi] = sum >= *threshold;
                    }
                    apply_vertex_sel_to_tris(&v_sel, indices, *selection_mode, &mut tmask);
                }
            }
            MaVertexFilter::ByMask {
                material_index,
                mask_tex_guid,
                delete_white,
                selection_mode,
            } => {
                if let Some(img) = mask_images.get(mask_tex_guid) {
                    let (w, h) = img.dimensions();
                    if w > 0 && h > 0 {
                        let sample_selected = |uv: glam::Vec2| -> bool {
                            let u = uv.x.rem_euclid(1.0);
                            let v = uv.y.rem_euclid(1.0);
                            let px = ((u * (w - 1) as f32).round() as u32).min(w - 1);
                            // OpenGL bottom-left UV (v=0 bottom) -> image top-down (y=0 top)
                            let py = (((1.0 - v) * (h - 1) as f32).round() as u32).min(h - 1);
                            let lum = img.get_pixel(px, py)[0] as f32 / 255.0;
                            if *delete_white { lum > 0.5 } else { lum < 0.5 }
                        };
                        for ti in 0..tri_count {
                            if tri_slot[ti] != *material_index {
                                continue;
                            }
                            let i0 = indices[ti * 3] as usize;
                            let i1 = indices[ti * 3 + 1] as usize;
                            let i2 = indices[ti * 3 + 2] as usize;
                            if i0 >= uvs.len() || i1 >= uvs.len() || i2 >= uvs.len() {
                                continue;
                            }
                            tmask[ti] = match *selection_mode {
                                MaSelectionMode::AnyVertex => {
                                    sample_selected(uvs[i0])
                                        || sample_selected(uvs[i1])
                                        || sample_selected(uvs[i2])
                                }
                                MaSelectionMode::AllVertices => {
                                    sample_selected(uvs[i0])
                                        && sample_selected(uvs[i1])
                                        && sample_selected(uvs[i2])
                                }
                                MaSelectionMode::Centroid => {
                                    sample_selected((uvs[i0] + uvs[i1] + uvs[i2]) / 3.0)
                                }
                            };
                        }
                    }
                }
            }
            MaVertexFilter::ByUVTile {
                use_u_min,
                u_min_inc,
                u_min,
                use_u_max,
                u_max_inc,
                u_max,
                use_v_min,
                v_min_inc,
                v_min,
                use_v_max,
                v_max_inc,
                v_max,
                invert,
                selection_mode,
            } => {
                let test_uv = |uv: glam::Vec2| -> bool {
                    let mut ok = true;
                    if *use_u_min {
                        ok &= if *u_min_inc { uv.x >= *u_min } else { uv.x > *u_min };
                    }
                    if *use_u_max {
                        ok &= if *u_max_inc { uv.x <= *u_max } else { uv.x < *u_max };
                    }
                    if *use_v_min {
                        ok &= if *v_min_inc { uv.y >= *v_min } else { uv.y > *v_min };
                    }
                    if *use_v_max {
                        ok &= if *v_max_inc { uv.y <= *v_max } else { uv.y < *v_max };
                    }
                    if *invert { !ok } else { ok }
                };
                if *selection_mode == MaSelectionMode::Centroid {
                    for ti in 0..tri_count {
                        let i0 = indices[ti * 3] as usize;
                        let i1 = indices[ti * 3 + 1] as usize;
                        let i2 = indices[ti * 3 + 2] as usize;
                        if i0 < uvs.len() && i1 < uvs.len() && i2 < uvs.len() {
                            tmask[ti] = test_uv((uvs[i0] + uvs[i1] + uvs[i2]) / 3.0);
                        }
                    }
                } else {
                    let v_sel: Vec<bool> = uvs.iter().map(|&uv| test_uv(uv)).collect();
                    apply_vertex_sel_to_tris(&v_sel, indices, *selection_mode, &mut tmask);
                }
            }
        }
        filter_masks.push(tmask);
    }

    let mut combined = vec![false; tri_count];
    for ti in 0..tri_count {
        combined[ti] = if spec.union_mode {
            filter_masks.iter().any(|m| m[ti])
        } else {
            filter_masks.iter().all(|m| m[ti])
        };
    }
    combined
}

fn apply_vertex_sel_to_tris(
    v_sel: &[bool],
    indices: &[u32],
    mode: MaSelectionMode,
    tmask: &mut [bool],
) {
    let tri_count = indices.len() / 3;
    for ti in 0..tri_count {
        let i0 = indices[ti * 3] as usize;
        let i1 = indices[ti * 3 + 1] as usize;
        let i2 = indices[ti * 3 + 2] as usize;
        let s0 = v_sel.get(i0).copied().unwrap_or(false);
        let s1 = v_sel.get(i1).copied().unwrap_or(false);
        let s2 = v_sel.get(i2).copied().unwrap_or(false);
        tmask[ti] = match mode {
            MaSelectionMode::AllVertices => s0 && s1 && s2,
            MaSelectionMode::AnyVertex | MaSelectionMode::Centroid => s0 || s1 || s2,
        };
    }
}

/// Helper to read a Unity `Quaternion` YAML map into RH `Quat`.
#[allow(dead_code)]
pub(crate) fn unity_quat_rh(v: &YamlValue) -> Quat {
    let q = Quat::from_xyzw(
        v.get_f32("x").unwrap_or(0.0),
        -v.get_f32("y").unwrap_or(0.0),
        -v.get_f32("z").unwrap_or(0.0),
        v.get_f32("w").unwrap_or(1.0),
    );
    if q.is_finite() && q.length_squared() > 1e-8 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

/// Helper to extract file stem from a Unity asset path.
#[allow(dead_code)]
pub(crate) fn asset_stem(path: &str) -> String {
    Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::fbx_loader::{FbxNodeSummary, FbxSceneSummary};
    use crate::model::vrc_avatar_extras::{
        build_vrc_physics_and_constraints, parse_vrc_menu_plan,
    };

    #[test]
    fn ma_menu_reactive_toggles_radio_shape_material_and_parameters() {
        let prefab_yaml = format!(
            r#"%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!1 &100
GameObject:
  m_Name: AvatarRoot
  m_IsActive: 1
--- !u!4 &200
Transform:
  m_GameObject: {{fileID: 100}}
  m_Father: {{fileID: 0}}
  m_Children:
  - {{fileID: 201}}
  - {{fileID: 202}}
  - {{fileID: 210}}
  - {{fileID: 220}}
  - {{fileID: 230}}
--- !u!1 &101
GameObject:
  m_Name: Body
  m_IsActive: 1
--- !u!4 &201
Transform:
  m_GameObject: {{fileID: 101}}
  m_Father: {{fileID: 200}}
--- !u!137 &301
SkinnedMeshRenderer:
  m_GameObject: {{fileID: 101}}
  m_Materials:
  - {{fileID: 2100000, guid: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa, type: 2}}
  - {{fileID: 2100000, guid: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb, type: 2}}
--- !u!1 &102
GameObject:
  m_Name: Hat
  m_IsActive: 1
--- !u!4 &202
Transform:
  m_GameObject: {{fileID: 102}}
  m_Father: {{fileID: 200}}
--- !u!1 &110
GameObject:
  m_Name: Expressions
  m_IsActive: 1
--- !u!4 &210
Transform:
  m_GameObject: {{fileID: 110}}
  m_Father: {{fileID: 200}}
  m_Children:
  - {{fileID: 211}}
  - {{fileID: 212}}
--- !u!114 &410
MonoBehaviour:
  m_GameObject: {{fileID: 110}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {guid_inst}, type: 3}}
  menuToAppend: {{fileID: 0}}
  installTargetMenu: {{fileID: 0}}
--- !u!114 &411
MonoBehaviour:
  m_GameObject: {{fileID: 110}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {guid_mi}, type: 3}}
  Control:
    name: New Toggle
    type: 103
    parameter:
      name: 
    value: 1
  MenuSource: 1
  isDefault: 0
  automaticValue: 1
  label: FaceSub
--- !u!1 &111
GameObject:
  m_Name: Happy
  m_IsActive: 1
--- !u!4 &211
Transform:
  m_GameObject: {{fileID: 111}}
  m_Father: {{fileID: 210}}
--- !u!114 &412
MonoBehaviour:
  m_GameObject: {{fileID: 111}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {guid_mi}, type: 3}}
  Control:
    name: New Toggle
    type: 102
    parameter:
      name: 
    value: 1
  MenuSource: 1
  isDefault: 0
  automaticValue: 1
  label: 
--- !u!114 &413
MonoBehaviour:
  m_GameObject: {{fileID: 111}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {guid_sc}, type: 3}}
  m_inverted: 0
  m_shapes:
  - Object:
      referencePath: Body
      targetObject: {{fileID: 101}}
    ShapeName: Smile
    ChangeType: 1
    Value: 100
--- !u!1 &112
GameObject:
  m_Name: HatToggle
  m_IsActive: 1
--- !u!4 &212
Transform:
  m_GameObject: {{fileID: 112}}
  m_Father: {{fileID: 210}}
--- !u!114 &414
MonoBehaviour:
  m_GameObject: {{fileID: 112}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {guid_mi}, type: 3}}
  Control:
    name: New Toggle
    type: 102
    parameter:
      name: 
    value: 1
  MenuSource: 1
  isDefault: 0
  automaticValue: 1
  label: 
--- !u!114 &415
MonoBehaviour:
  m_GameObject: {{fileID: 112}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {guid_ot}, type: 3}}
  m_inverted: 1
  m_objects:
  - Object:
      referencePath: Hat
      targetObject: {{fileID: 102}}
    Active: 0
--- !u!114 &416
MonoBehaviour:
  m_GameObject: {{fileID: 112}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {guid_ms}, type: 3}}
  m_inverted: 0
  m_objects:
  - Object:
      referencePath: Body
      targetObject: {{fileID: 101}}
    Material: {{fileID: 2100000, guid: cccccccccccccccccccccccccccccccc, type: 2}}
    MaterialIndex: 1
--- !u!1 &120
GameObject:
  m_Name: ColorGroup
  m_IsActive: 1
--- !u!4 &220
Transform:
  m_GameObject: {{fileID: 120}}
  m_Father: {{fileID: 200}}
  m_Children:
  - {{fileID: 221}}
  - {{fileID: 222}}
--- !u!114 &420
MonoBehaviour:
  m_GameObject: {{fileID: 120}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {guid_inst}, type: 3}}
--- !u!114 &421
MonoBehaviour:
  m_GameObject: {{fileID: 120}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {guid_mg}, type: 3}}
  targetObject: {{fileID: 0}}
--- !u!114 &422
MonoBehaviour:
  m_GameObject: {{fileID: 120}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {guid_params}, type: 3}}
  parameters:
  - nameOrPrefix: ColorMode
    remapTo: AvatarColorMode
    internalParameter: 0
    isPrefix: 0
    defaultValue: 0
    hasExplicitDefaultValue: 0
--- !u!1 &121
GameObject:
  m_Name: DefaultBlue
  m_IsActive: 1
--- !u!4 &221
Transform:
  m_GameObject: {{fileID: 121}}
  m_Father: {{fileID: 220}}
--- !u!114 &423
MonoBehaviour:
  m_GameObject: {{fileID: 121}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {guid_mi}, type: 3}}
  Control:
    type: 102
    parameter:
      name: ColorMode
    value: 1
  isDefault: 1
  automaticValue: 1
--- !u!114 &424
MonoBehaviour:
  m_GameObject: {{fileID: 121}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {guid_msw}, type: 3}}
  m_inverted: 0
  m_root:
    referencePath: 
    targetObject: {{fileID: 0}}
  m_swaps:
  - From: {{fileID: 2100000, guid: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa, type: 2}}
    To: {{fileID: 2100000, guid: dddddddddddddddddddddddddddddddd, type: 2}}
--- !u!1 &122
GameObject:
  m_Name: AltRed
  m_IsActive: 1
--- !u!4 &222
Transform:
  m_GameObject: {{fileID: 122}}
  m_Father: {{fileID: 220}}
--- !u!114 &425
MonoBehaviour:
  m_GameObject: {{fileID: 122}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {guid_mi}, type: 3}}
  Control:
    type: 102
    parameter:
      name: ColorMode
    value: 1
  isDefault: 0
  automaticValue: 1
--- !u!114 &426
MonoBehaviour:
  m_GameObject: {{fileID: 122}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {guid_msw}, type: 3}}
  m_inverted: 0
  m_root:
    referencePath: 
    targetObject: {{fileID: 0}}
  m_swaps:
  - From: {{fileID: 2100000, guid: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa, type: 2}}
    To: {{fileID: 2100000, guid: eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee, type: 2}}
--- !u!1 &130
GameObject:
  m_Name: QuestOnlyObj
  m_IsActive: 1
--- !u!4 &230
Transform:
  m_GameObject: {{fileID: 130}}
  m_Father: {{fileID: 200}}
--- !u!114 &430
MonoBehaviour:
  m_GameObject: {{fileID: 130}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {guid_pf}, type: 3}}
  m_excludePlatform: 1
  m_platform: nadena.dev.ndmf.vrchat.vrc3
"#,
            guid_inst = GUID_MENU_INSTALLER,
            guid_mi = GUID_MENU_ITEM,
            guid_sc = GUID_SHAPE_CHANGER,
            guid_ot = GUID_OBJECT_TOGGLE,
            guid_ms = GUID_MATERIAL_SETTER,
            guid_mg = GUID_MENU_GROUP,
            guid_params = GUID_PARAMETERS,
            guid_msw = GUID_MATERIAL_SWAP,
            guid_pf = GUID_PLATFORM_FILTER,
        );

        let docs = parse_unity_documents(&prefab_yaml);
        let chain = vec![("prefab".to_string(), docs)];
        let ma = analyze_modular_avatar(&chain, &HashMap::new(), &HashMap::new(), None, &HashMap::new());
        assert!(ma.present);
        // PlatformFilter excludes QuestOnlyObj on PC VRChat
        assert!(ma.excluded_node_names.contains("QuestOnlyObj"));
        // Inverted ObjectToggle hides Hat by default
        assert_eq!(ma.static_node_active.get("Hat"), Some(&false));
        // MenuInstaller + MenuItem + MenuGroup resolved 4 leaf items (Happy, HatToggle, DefaultBlue, AltRed)
        assert_eq!(ma.menu_items.len(), 4);
        assert_eq!(ma.menu_items[0].category, "FaceSub");
        assert_eq!(ma.menu_items[0].name, "Happy");
        assert_eq!(ma.menu_items[1].name, "HatToggle");
        // Parameters remapped ColorMode -> AvatarColorMode and auto-allocated distinct values 0 & 1
        assert_eq!(ma.menu_items[2].param, "AvatarColorMode");
        assert_eq!(ma.menu_items[3].param, "AvatarColorMode");
        assert_ne!(ma.menu_items[2].value, ma.menu_items[3].value);
        assert!(ma.menu_items[2].is_default);
        assert!(!ma.menu_items[3].is_default);

        // Compile full VRC menu plan
        let mut inactive = HashSet::new();
        inactive.insert("Hat".to_string());
        let menu = parse_vrc_menu_plan(
            &chain,
            &HashMap::new(),
            &HashMap::new(),
            &inactive,
            &HashMap::new(),
            Some(&ma),
        );
        assert_eq!(menu.controls.len(), 4);
        assert!(menu.keep_inactive_nodes.contains("Hat"));
        let hat_ctrl = menu.controls.iter().find(|c| c.name == "HatToggle").unwrap();
        assert_eq!(hat_ctrl.kind, "toggle");
        assert_eq!(hat_ctrl.node_ops, vec![("Hat".to_string(), true, false)]);
        assert_eq!(hat_ctrl.material_ops.len(), 1);
        assert_eq!(hat_ctrl.material_ops[0].1, 1);
        assert_eq!(
            hat_ctrl.material_ops[0].2.as_deref(),
            Some("cccccccccccccccccccccccccccccccc")
        );
        // DefaultBlue & AltRed share remapped parameter -> detected as radio group!
        let red_ctrl = menu.controls.iter().find(|c| c.name == "AltRed").unwrap();
        assert_eq!(red_ctrl.kind, "radio");
        assert_eq!(red_ctrl.material_ops.len(), 1);
        assert_eq!(
            red_ctrl.material_ops[0].2.as_deref(),
            Some("eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee")
        );
    }

    #[test]
    fn ma_merge_animator_blend_tree_and_pptr_material_anim() {
        let prefab_yaml = format!(
            r#"%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!1 &100
GameObject:
  m_Name: AvatarRoot
  m_IsActive: 1
--- !u!4 &200
Transform:
  m_GameObject: {{fileID: 100}}
  m_Father: {{fileID: 0}}
  m_Children:
  - {{fileID: 201}}
--- !u!1 &101
GameObject:
  m_Name: OutfitRoot
  m_IsActive: 1
--- !u!4 &201
Transform:
  m_GameObject: {{fileID: 101}}
  m_Father: {{fileID: 200}}
--- !u!114 &301
MonoBehaviour:
  m_GameObject: {{fileID: 101}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {guid_ma}, type: 3}}
  animator: {{fileID: 9100000, guid: 11111111111111111111111111111111, type: 2}}
  layerType: 5
  pathMode: 0
  relativePathRoot:
    referencePath: 
    targetObject: {{fileID: 0}}
  mergeAnimatorMode: 0
--- !u!114 &302
MonoBehaviour:
  m_GameObject: {{fileID: 101}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {guid_mbt}, type: 3}}
  BlendTree: {{fileID: 20600000, guid: 22222222222222222222222222222222, type: 2}}
  PathMode: 0
  RelativePathRoot:
    referencePath: 
    targetObject: {{fileID: 0}}
--- !u!114 &303
MonoBehaviour:
  m_GameObject: {{fileID: 101}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {guid_inst}, type: 3}}
  menuToAppend: {{fileID: 11400000, guid: 33333333333333333333333333333333, type: 2}}
  installTargetMenu: {{fileID: 0}}
"#,
            guid_ma = GUID_MERGE_ANIMATOR,
            guid_mbt = GUID_MERGE_BLEND_TREE,
            guid_inst = GUID_MENU_INSTALLER,
        );

        let menu_asset = r#"%YAML 1.1
--- !u!114 &11400000
MonoBehaviour:
  controls:
  - name: GlowCoat
    type: 102
    parameter:
      name: CoatGlow
    value: 1
  - name: SkirtLen
    type: 203
    subParameters:
    - name: SkirtSlider
"#;

        let ctrl_yaml = r#"%YAML 1.1
--- !u!1102 &10
AnimatorState:
  m_Motion: {fileID: 7400000, guid: 44444444444444444444444444444444, type: 2}
--- !u!1101 &11
AnimatorStateTransition:
  m_Conditions:
  - m_ConditionMode: 1
    m_ConditionEvent: CoatGlow
    m_EventTreshold: 0
  m_DstState: {fileID: 10}
"#;

        let bt_yaml = r#"%YAML 1.1
--- !u!206 &20600000
BlendTree:
  m_BlendType: 0
  m_BlendParameter: SkirtSlider
  m_Childs:
  - m_Motion: {fileID: 7400000, guid: 55555555555555555555555555555555, type: 2}
    m_Threshold: 1
"#;

        let mat_anim = r#"%YAML 1.1
--- !u!74 &7400000
AnimationClip:
  m_PPtrCurves:
  - curve:
    - time: 0
      value: {fileID: 2100000, guid: 66666666666666666666666666666666, type: 2}
    attribute: m_Materials.Array.data[0]
    path: 
"#;

        let slider_anim = r#"%YAML 1.1
--- !u!74 &7400000
AnimationClip:
  m_FloatCurves:
  - curve:
      m_Curve:
      - time: 0
        value: 0
      - time: 1
        value: 100
    attribute: blendShape.ShortSkirt
    path: SkirtMesh
"#;

        let mut guid_to_text = HashMap::new();
        guid_to_text.insert("11111111111111111111111111111111".into(), ctrl_yaml.into());
        guid_to_text.insert("22222222222222222222222222222222".into(), bt_yaml.into());
        guid_to_text.insert("33333333333333333333333333333333".into(), menu_asset.into());
        guid_to_text.insert("44444444444444444444444444444444".into(), mat_anim.into());
        guid_to_text.insert("55555555555555555555555555555555".into(), slider_anim.into());

        let chain = vec![("prefab".into(), parse_unity_documents(&prefab_yaml))];
        let ma = analyze_modular_avatar(&chain, &HashMap::new(), &guid_to_text, None, &HashMap::new());
        let menu = parse_vrc_menu_plan(
            &chain,
            &HashMap::new(),
            &guid_to_text,
            &HashSet::new(),
            &HashMap::new(),
            Some(&ma),
        );

        let glow = menu.controls.iter().find(|c| c.name == "GlowCoat").expect("GlowCoat control");
        assert_eq!(glow.material_ops.len(), 1);
        // Empty path in relative MergeAnimator resolves to path_prefix leaf "OutfitRoot"!
        assert_eq!(glow.material_ops[0].0, "OutfitRoot");
        assert_eq!(
            glow.material_ops[0].2.as_deref(),
            Some("66666666666666666666666666666666")
        );

        let slider = menu.controls.iter().find(|c| c.name == "SkirtLen").expect("SkirtLen slider");
        assert_eq!(slider.kind, "slider");
        assert_eq!(slider.morph_ops.len(), 1);
        assert_eq!(slider.morph_ops[0].0, "SkirtMesh");
        assert_eq!(slider.morph_ops[0].1, "ShortSkirt");
    }

    #[test]
    fn ma_blendshape_sync_remap_curve_and_mesh_cutter_filters() {
        // 1. BlendshapeSync with piecewise linear RemapCurve (0->0, 50->100, 100->100)
        let syncs = vec![MaBlendshapeSyncBinding {
            target_go_fid: 2,
            target_node_name: "Shirt".into(),
            src_ref: MaObjectRef {
                reference_path: "Body".into(),
                target_go_fid: 1,
            },
            src_shape: "ChestSize".into(),
            dst_shape: "ShirtChest".into(),
            remap_keys: vec![(0.0, 0.0), (50.0, 100.0), (100.0, 100.0)],
        }];
        let mut ops = vec![("Body".into(), "ChestSize".into(), 0.25, 0.0)];
        propagate_blendshape_sync_ops(&syncs, &mut ops);
        assert_eq!(ops.len(), 2);
        assert_eq!(ops[1].0, "Shirt");
        assert_eq!(ops[1].1, "ShirtChest");
        assert!((ops[1].2 - 0.5).abs() < 1e-4, "25% input should remap to 50%: {}", ops[1].2);

        // 2. MeshCutter with VertexFilterByShape + VertexFilterByAxis + VertexFilterByBone + VertexFilterByUVTile
        let positions = vec![
            Vec3::new(0.1, 0.0, 0.0),
            Vec3::new(0.2, 0.1, 0.0),
            Vec3::new(0.1, 0.2, 0.0),
            Vec3::new(-0.5, 0.0, 0.0),
            Vec3::new(-0.4, 0.1, 0.0),
            Vec3::new(-0.5, 0.2, 0.0),
        ];
        let uvs = vec![
            glam::Vec2::new(0.1, 0.1),
            glam::Vec2::new(0.2, 0.1),
            glam::Vec2::new(0.1, 0.2),
            glam::Vec2::new(0.8, 0.8),
            glam::Vec2::new(0.9, 0.8),
            glam::Vec2::new(0.8, 0.9),
        ];
        let indices = vec![0, 1, 2, 3, 4, 5];
        let blendshapes = vec![(
            "ShrinkTorso".into(),
            0.0,
            vec![(0, Vec3::new(0.0, 0.05, 0.0))],
        )];
        let bone_names = vec!["Hips".into(), "Chest".into()];
        let skin_bones = vec![0, 1];
        let bone_indices = vec![[1, 0, 0, 0]; 6];
        let bone_weights = vec![
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ];
        let spec = MaMeshCutSpec {
            target_node_name: "Body".into(),
            union_mode: false, // VertexIntersection
            filters: vec![
                MaVertexFilter::ByShape {
                    shapes: vec!["ShrinkTorso".into()],
                    threshold: 0.01,
                    selection_mode: MaSelectionMode::AnyVertex,
                },
                MaVertexFilter::ByBone {
                    bone_name: "Chest".into(),
                    threshold: 0.5,
                    selection_mode: MaSelectionMode::AllVertices,
                },
                MaVertexFilter::ByUVTile {
                    use_u_min: true,
                    u_min_inc: true,
                    u_min: 0.0,
                    use_u_max: true,
                    u_max_inc: true,
                    u_max: 0.5,
                    use_v_min: false,
                    v_min_inc: true,
                    v_min: 0.0,
                    use_v_max: false,
                    v_max_inc: true,
                    v_max: 1.0,
                    invert: false,
                    selection_mode: MaSelectionMode::Centroid,
                },
            ],
        };
        let mask = evaluate_mesh_cut_triangle_mask(
            &spec,
            &positions,
            &uvs,
            &indices,
            &[(0, 6)],
            &blendshapes,
            &bone_names,
            &skin_bones,
            &bone_indices,
            &bone_weights,
            &HashMap::new(),
        );
        assert_eq!(mask, vec![true, false]);
    }

    #[test]
    fn ma_pb_blocker_and_bone_proxy_and_merge_armature_helpers() {
        // 1. BoneProxy transform math
        let bp = MaBoneProxyData {
            go_fid: 10,
            enabled: true,
            human_bone_id: 10, // Head
            sub_path: String::new(),
            attachment_mode: 1, // AsChildAtRoot
            match_scale: true,
        };
        let target_w = Mat4::from_scale_rotation_translation(
            Vec3::splat(2.0),
            Quat::IDENTITY,
            Vec3::new(0.0, 1.5, 0.0),
        );
        let orig_w = Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0));
        let res = compute_bone_proxy_world_mat(&bp, orig_w, target_w);
        let (s, _, p) = res.to_scale_rotation_translation();
        assert!((p - Vec3::new(0.0, 1.5, 0.0)).length() < 1e-5);
        assert!((s - Vec3::splat(2.0)).length() < 1e-5);

        // 2. MergeArmature affix stripping
        assert_eq!(strip_merge_armature_affixes("Coat_Hips_01", "Coat_", "_01"), Some("Hips"));
        assert_eq!(strip_merge_armature_affixes("Other_Hips", "Coat_", ""), None);

        // 3. PBBlocker stops ancestor PhysBone chain at blocked child while preserving direct PhysBone
        let summary = FbxSceneSummary {
            nodes: vec![
                FbxNodeSummary {
                    index: 0,
                    name: "RootNode".into(),
                    parent: None,
                    mesh_index: None,
                    is_root: true,
                    node_to_world: Mat4::IDENTITY,
                },
                FbxNodeSummary {
                    index: 1,
                    name: "HairRoot".into(),
                    parent: Some(0),
                    mesh_index: None,
                    is_root: false,
                    node_to_world: Mat4::from_translation(Vec3::new(0.0, 1.5, 0.0)),
                },
                FbxNodeSummary {
                    index: 2,
                    name: "HairTip".into(),
                    parent: Some(1),
                    mesh_index: None,
                    is_root: false,
                    node_to_world: Mat4::from_translation(Vec3::new(0.0, 1.3, 0.0)),
                },
                FbxNodeSummary {
                    index: 3,
                    name: "BlockedAccessory".into(),
                    parent: Some(1),
                    mesh_index: None,
                    is_root: false,
                    node_to_world: Mat4::from_translation(Vec3::new(0.1, 1.5, 0.0)),
                },
            ],
        };
        let prefab_yaml = format!(
            r#"%YAML 1.1
--- !u!1 &100
GameObject:
  m_Name: RootNode
--- !u!4 &200
Transform:
  m_GameObject: {{fileID: 100}}
  m_Father: {{fileID: 0}}
--- !u!1 &101
GameObject:
  m_Name: HairRoot
--- !u!4 &201
Transform:
  m_GameObject: {{fileID: 101}}
  m_Father: {{fileID: 200}}
--- !u!1 &102
GameObject:
  m_Name: HairTip
--- !u!4 &202
Transform:
  m_GameObject: {{fileID: 102}}
  m_Father: {{fileID: 201}}
--- !u!1 &103
GameObject:
  m_Name: BlockedAccessory
--- !u!4 &203
Transform:
  m_GameObject: {{fileID: 103}}
  m_Father: {{fileID: 201}}
--- !u!114 &301
MonoBehaviour:
  m_GameObject: {{fileID: 101}}
  m_Enabled: 1
  pull: 0.2
  spring: 0.2
  stiffness: 0.2
  multiChildType: 0
  endpointPosition: {{x: 0, y: 0, z: 0}}
--- !u!114 &302
MonoBehaviour:
  m_GameObject: {{fileID: 103}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {guid_pbb}, type: 3}}
"#,
            guid_pbb = GUID_PB_BLOCKER
        );
        let chain = vec![("prefab".into(), parse_unity_documents(&prefab_yaml))];
        let ext = build_vrc_physics_and_constraints(&summary, &chain, "", &HashMap::new())
            .expect("should build spring bones");
        // BlockedAccessory (node 3) must be excluded, leaving only [1, 2]!
        assert_eq!(ext.spring_bones.springs.len(), 1);
        let nodes: Vec<usize> = ext.spring_bones.springs[0]
            .joints
            .iter()
            .map(|j| j.node)
            .collect();
        assert_eq!(nodes, vec![1, 2]);
    }
}
