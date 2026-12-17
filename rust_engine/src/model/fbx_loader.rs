//! FBX 模型加载器（基于 MIT/Public Domain `ufbx` 单文件 C99 库）
//!
//! 将 FBX 网格、多 skin 逆绑定、Top-4 蒙皮权重、稀疏 BlendShape、贴图与人形骨骼
//! 转换为与 VRM 一致的 `MmdModel` + `VrmExtensions` + `ToonMaterialParams` 运行时结构。

use glam::{Mat4, Vec2, Vec3, Vec4};
use std::collections::{HashMap, HashSet};
use std::ffi::{c_char, c_void, CString};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::modular_avatar::{evaluate_mesh_cut_triangle_mask, MaMeshCutSpec};
use super::runtime::MmdModel;
use super::toon_material::ToonMaterialParams;
use super::vrm_extensions::{
    HumanoidMapping, VrmExpressionClip, VrmExpressions, VrmExtensions, VrmVersion,
};
use super::vrm_mesh::MorphTargetData;
use super::{bone_mapping, vrm_morph, vrm_skeleton, MmdMaterial, RuntimeVertex, SubMesh, VertexWeight};
use crate::skeleton::{BoneFlags, BoneLink, BoneSet};
use crate::{MmdError, Result};

#[repr(C)]
#[derive(Clone, Copy)]
struct UfbxStr {
    data: *const c_char,
    length: usize,
}

impl UfbxStr {
    fn as_string(self) -> String {
        if self.data.is_null() || self.length == 0 {
            return String::new();
        }
        let bytes = unsafe { std::slice::from_raw_parts(self.data as *const u8, self.length) };
        String::from_utf8_lossy(bytes).into_owned()
    }
}

#[repr(C)]
struct UfbxNodeInfo {
    name: UfbxStr,
    parent_index: i32,
    mesh_index: i32,
    is_root: u8,
    has_bone: u8,
    has_geometry_transform: u8,
    _pad: u8,
    node_to_world: [f32; 16],
    geometry_to_world: [f32; 16],
    local_translation: [f32; 3],
    local_rotation: [f32; 4],
    local_scale: [f32; 3],
}

#[repr(C)]
struct UfbxMaterialInfo {
    name: UfbxStr,
    base_color: [f32; 4],
    emission_color: [f32; 3],
    emission_factor: f32,
    specular_color: [f32; 3],
    specular_factor: f32,
    roughness: f32,
    metallic: f32,
    opacity: f32,
    base_tex_index: i32,
    normal_tex_index: i32,
    emission_tex_index: i32,
    double_sided: u8,
    _pad: [u8; 3],
}

#[repr(C)]
struct UfbxTextureInfo {
    name: UfbxStr,
    filename: UfbxStr,
    relative_filename: UfbxStr,
    content_data: *const u8,
    content_size: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UfbxVertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    control_point: u32,
    joints: [u16; 4],
    weights: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UfbxPart {
    begin_index: u32,
    index_count: u32,
    material_index: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UfbxCluster {
    bone_node_index: i32,
    geometry_to_bone: [f32; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UfbxBlendChannel {
    name: UfbxStr,
    default_weight: f32,
    offset_count: u32,
    offset_control_points: *const u32,
    position_offsets: *const f32,
    normal_offsets: *const f32,
}

#[repr(C)]
struct UfbxMeshData {
    name: UfbxStr,
    has_skin: u8,
    _pad: [u8; 3],
    vertex_count: u32,
    vertices: *const UfbxVertex,
    index_count: u32,
    indices: *const u32,
    part_count: u32,
    parts: *const UfbxPart,
    cluster_count: u32,
    clusters: *const UfbxCluster,
    blend_channel_count: u32,
    blend_channels: *const UfbxBlendChannel,
    _internal: *mut c_void,
}

extern "C" {
    fn ufbx_bridge_load_file(
        path: *const c_char,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    fn ufbx_bridge_free_scene(scene: *mut c_void);
    fn ufbx_bridge_version(scene: *const c_void) -> u32;
    fn ufbx_bridge_is_ascii(scene: *const c_void) -> u8;
    fn ufbx_bridge_creator(scene: *const c_void) -> UfbxStr;
    fn ufbx_bridge_original_unit_meters(scene: *const c_void) -> f64;
    fn ufbx_bridge_node_count(scene: *const c_void) -> usize;
    fn ufbx_bridge_material_count(scene: *const c_void) -> usize;
    fn ufbx_bridge_texture_count(scene: *const c_void) -> usize;
    fn ufbx_bridge_get_node(
        scene: *const c_void,
        index: usize,
        out: *mut UfbxNodeInfo,
    ) -> i32;
    fn ufbx_bridge_get_material(
        scene: *const c_void,
        index: usize,
        out: *mut UfbxMaterialInfo,
    ) -> i32;
    fn ufbx_bridge_get_texture(
        scene: *const c_void,
        index: usize,
        out: *mut UfbxTextureInfo,
    ) -> i32;
    fn ufbx_bridge_extract_node_mesh(
        scene: *const c_void,
        node_index: usize,
        out: *mut UfbxMeshData,
    ) -> i32;
    fn ufbx_bridge_free_mesh(data: *mut UfbxMeshData);
}

struct BridgeScene {
    ptr: *mut c_void,
}

impl BridgeScene {
    fn load(path: &Path) -> Result<Self> {
        let path_str = path.to_string_lossy();
        let c_path = CString::new(path_str.as_ref())
            .map_err(|_| MmdError::FbxParse("FBX 路径包含非法空字节".into()))?;
        let mut err_buf = vec![0u8; 512];
        let ptr = unsafe {
            ufbx_bridge_load_file(
                c_path.as_ptr(),
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            )
        };
        if ptr.is_null() {
            let end = err_buf.iter().position(|&b| b == 0).unwrap_or(err_buf.len());
            let msg = String::from_utf8_lossy(&err_buf[..end]).into_owned();
            return Err(MmdError::FbxParse(format!("ufbx 加载失败: {}", msg)));
        }
        Ok(Self { ptr })
    }
}

impl Drop for BridgeScene {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ufbx_bridge_free_scene(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

struct BridgeMesh {
    raw: UfbxMeshData,
}

impl Drop for BridgeMesh {
    fn drop(&mut self) {
        unsafe { ufbx_bridge_free_mesh(&mut self.raw) };
    }
}

/// 外部材质定义（供 `.unitypackage` 解析 Unity `.mat` 注入）
#[derive(Clone, Debug)]
pub struct ExternalMaterial {
    pub name: String,
    pub base_color: [f32; 4],
    pub base_tex_path: String,
    pub alpha_mode: i32,
    pub alpha_cutoff: f32,
    pub z_write: bool,
    pub render_queue: i32,
    pub double_sided: bool,
    pub toon: ToonMaterialParams,
}

/// 来自 `VRCAvatarDescriptor` 的精确口型/眨眼/视角信息
#[derive(Clone, Debug, Default)]
pub struct VrcAvatarHints {
    pub viseme_mesh: Option<String>,
    pub viseme_names: Vec<String>,
    pub eyelids_mesh: Option<String>,
    pub blink_blendshape_index: Option<usize>,
    pub view_position: Option<[f32; 3]>,
}

/// FBX 场景轻量级摘要（用于在单次 ufbx 解析中计算 Unity fileID 与 Prefab 映射）
#[derive(Clone, Debug)]
pub(crate) struct FbxNodeSummary {
    pub index: usize,
    pub name: String,
    pub parent: Option<usize>,
    pub mesh_index: Option<usize>,
    pub is_root: bool,
    pub node_to_world: Mat4,
}

#[derive(Clone, Debug)]
pub(crate) struct FbxSceneSummary {
    pub nodes: Vec<FbxNodeSummary>,
}

/// 外部附加网格（用于 Unity YAML `!u!43 Mesh` `.asset` 主网格，或 Prefab 挂载在骨骼上的道具网格）
#[derive(Clone, Debug)]
pub(crate) struct ExtraMeshInput {
    pub node_index: usize,
    pub node_name: String,
    pub default_visible: bool,
    pub geometry_to_world: Mat4,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    /// `(begin_index, index_count, optional external_materials index)`
    pub parts: Vec<(u32, u32, Option<usize>)>,
    /// Non-empty for skinned meshes: maps local skin bone index -> `nodes` index
    pub skin_bones: Vec<usize>,
    /// `geometry_to_bone` in RH meters (matches `skin_bones.len()`)
    pub skin_bind_poses: Vec<Mat4>,
    pub bone_indices: Vec<[u16; 4]>,
    pub bone_weights: Vec<[f32; 4]>,
    /// `(source_name, default_weight, deltas: (vertex_index, rh_pos_delta, rh_nrm_delta))`
    pub blendshapes: Vec<(String, f32, Vec<(u32, [f32; 3], [f32; 3])>)>,
}

/// 从 Prefab 重建的节点输入（用于无主 FBX 的 Unity YAML Mesh 角色）
#[derive(Clone, Debug)]
pub(crate) struct PrefabNodeInput {
    pub index: usize,
    pub name: String,
    pub parent: Option<usize>,
    pub mesh_index: Option<usize>,
    pub is_root: bool,
    pub has_bone: bool,
    pub node_to_world: Mat4,
    pub geometry_to_world: Mat4,
}

/// 外部附加骨骼节点（用于 MergeArmature 服装/尾巴/兽耳的独立物理骨骼链）
#[derive(Clone, Debug)]
pub(crate) struct ExtraBoneInput {
    pub name: String,
    pub parent_node_index: usize,
    pub node_to_world: Mat4,
}

/// 从外部 `.fbx` 提取的节点层级（用于注入尾巴/兽耳/裙摆骨骼并解析 PhysBone `rootTransform`）
#[derive(Clone, Debug)]
pub(crate) struct ExtractedPropNode {
    pub index: usize,
    pub name: String,
    pub parent: Option<usize>,
    pub is_root: bool,
    pub is_mesh: bool,
    pub node_to_world: Mat4,
    pub node_path: Vec<String>,
}

/// 从外部 `.fbx` 提取的完整场景（节点树 + 网格列表）
#[derive(Clone, Debug)]
pub(crate) struct ExtractedPropScene {
    pub nodes: Vec<ExtractedPropNode>,
    pub meshes: Vec<ExtractedPropMesh>,
}

/// 从外部道具/服装 `.fbx` 提取的网格片段（支持刚性挂骨 `MeshFilter` 及 `MergeArmature` 蒙皮服装 `SkinnedMeshRenderer`）
#[derive(Clone, Debug)]
pub(crate) struct ExtractedPropMesh {
    pub node_name: String,
    pub node_path: Vec<String>,
    pub mesh_name: String,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub parts: Vec<(u32, u32, i32)>,
    pub part_material_names: Vec<String>,
    /// Skinned cluster bone names (in source FBX) & geometry-to-bone bind poses (after baking `g2w`)
    pub skin_bone_names: Vec<String>,
    /// Source FBX node index for each skin cluster (disambiguates duplicate bone names like 9-tail chains)
    pub skin_bone_node_indices: Vec<Option<usize>>,
    /// Ancestor chain `(bone_name, inv_node_to_world)` from parent up to root for each skin bone,
    /// used when a physics/skirt/hair/tail bone isn't present in the base avatar skeleton.
    pub skin_bone_ancestors: Vec<Vec<(String, Mat4)>>,
    pub skin_bind_poses: Vec<Mat4>,
    pub bone_indices: Vec<[u16; 4]>,
    pub bone_weights: Vec<[f32; 4]>,
    /// BlendShapes: `(name, default_weight_0_1, sparse deltas: (vert_idx, dp, dn))`
    pub blendshapes: Vec<(String, f32, Vec<(u32, [f32; 3], [f32; 3])>)>,
}

/// 提取独立 `.fbx` 道具/服装文件中的所有网格（在 RH 米单位局部空间，支持刚性挂骨与蒙皮重映射）
pub(crate) fn extract_prop_fbx_meshes(path: &Path) -> Result<Vec<ExtractedPropMesh>> {
    Ok(extract_prop_fbx_scene(path)?.meshes)
}

/// 提取独立 `.fbx` 道具/服装文件的完整节点层级与网格
pub(crate) fn extract_prop_fbx_scene(path: &Path) -> Result<ExtractedPropScene> {
    let scene = BridgeScene::load(path)?;
    let node_count = unsafe { ufbx_bridge_node_count(scene.ptr) };
    let mut node_names: Vec<String> = Vec::with_capacity(node_count);
    let mut node_parents: Vec<Option<usize>> = Vec::with_capacity(node_count);
    let mut node_is_root: Vec<bool> = Vec::with_capacity(node_count);
    let mut node_is_mesh: Vec<bool> = Vec::with_capacity(node_count);
    let mut node_worlds: Vec<Mat4> = Vec::with_capacity(node_count);
    for i in 0..node_count {
        let mut info = unsafe { std::mem::zeroed::<UfbxNodeInfo>() };
        if unsafe { ufbx_bridge_get_node(scene.ptr, i, &mut info) } != 0 {
            node_names.push(info.name.as_string());
            node_parents.push(if info.parent_index >= 0 {
                Some(info.parent_index as usize)
            } else {
                None
            });
            node_is_root.push(info.is_root != 0);
            node_is_mesh.push(info.mesh_index >= 0);
            node_worlds.push(Mat4::from_cols_array(&info.node_to_world));
        } else {
            node_names.push(String::new());
            node_parents.push(None);
            node_is_root.push(false);
            node_is_mesh.push(false);
            node_worlds.push(Mat4::IDENTITY);
        }
    }
    let mut prop_nodes: Vec<ExtractedPropNode> = Vec::with_capacity(node_count);
    for i in 0..node_count {
        let mut path_segs = Vec::new();
        let mut cur = Some(i);
        let mut guard = 0;
        while let Some(ci) = cur {
            if ci >= node_names.len() || node_is_root[ci] || guard > 64 {
                break;
            }
            path_segs.push(node_names[ci].clone());
            cur = node_parents[ci];
            guard += 1;
        }
        path_segs.reverse();
        prop_nodes.push(ExtractedPropNode {
            index: i,
            name: node_names[i].clone(),
            parent: node_parents[i],
            is_root: node_is_root[i],
            is_mesh: node_is_mesh[i],
            node_to_world: node_worlds[i],
            node_path: path_segs,
        });
    }
    let mat_count = unsafe { ufbx_bridge_material_count(scene.ptr) };
    let mut fbx_material_names: Vec<String> = Vec::with_capacity(mat_count);
    for mi in 0..mat_count {
        let mut minfo = unsafe { std::mem::zeroed::<UfbxMaterialInfo>() };
        if unsafe { ufbx_bridge_get_material(scene.ptr, mi, &mut minfo) } != 0 {
            fbx_material_names.push(minfo.name.as_string());
        } else {
            fbx_material_names.push(String::new());
        }
    }
    let mut out = Vec::new();
    for i in 0..node_count {
        let mut info = unsafe { std::mem::zeroed::<UfbxNodeInfo>() };
        if unsafe { ufbx_bridge_get_node(scene.ptr, i, &mut info) } == 0 {
            continue;
        }
        if info.mesh_index < 0 {
            continue;
        }
        let mut raw_mesh = unsafe { std::mem::zeroed::<UfbxMeshData>() };
        if unsafe { ufbx_bridge_extract_node_mesh(scene.ptr, i, &mut raw_mesh) } == 0 {
            continue;
        }
        let mesh = BridgeMesh { raw: raw_mesh };
        if mesh.raw.vertex_count == 0 || mesh.raw.index_count == 0 {
            continue;
        }
        let raw_verts = unsafe {
            std::slice::from_raw_parts(mesh.raw.vertices, mesh.raw.vertex_count as usize)
        };
        let raw_indices = unsafe {
            std::slice::from_raw_parts(mesh.raw.indices, mesh.raw.index_count as usize)
        };
        let raw_parts = unsafe {
            std::slice::from_raw_parts(mesh.raw.parts, mesh.raw.part_count as usize)
        };
        let g2w = Mat4::from_cols_array(&info.geometry_to_world);
        let inv_g2w = if g2w.determinant().abs() > 1e-12 {
            g2w.inverse()
        } else {
            Mat4::IDENTITY
        };
        let flip_winding = g2w.determinant() < 0.0;
        let normal_mat = if g2w.determinant().abs() > 1e-12 {
            inv_g2w.transpose()
        } else {
            Mat4::IDENTITY
        };
        let mut positions = Vec::with_capacity(raw_verts.len());
        let mut normals = Vec::with_capacity(raw_verts.len());
        let mut uvs = Vec::with_capacity(raw_verts.len());
        let mut bone_indices = Vec::new();
        let mut bone_weights = Vec::new();
        let has_skin = mesh.raw.cluster_count > 0 && !mesh.raw.clusters.is_null();
        if has_skin {
            bone_indices.reserve(raw_verts.len());
            bone_weights.reserve(raw_verts.len());
        }
        let mut cp_to_verts: HashMap<u32, Vec<u32>> = HashMap::new();
        for (vi, rv) in raw_verts.iter().enumerate() {
            positions.push(g2w.transform_point3(Vec3::from_array(rv.position)).to_array());
            normals.push(
                normal_mat
                    .transform_vector3(Vec3::from_array(rv.normal))
                    .normalize_or_zero()
                    .to_array(),
            );
            uvs.push(rv.uv);
            if has_skin {
                bone_indices.push(rv.joints);
                bone_weights.push(rv.weights);
            }
            cp_to_verts.entry(rv.control_point).or_default().push(vi as u32);
        }
        let mut skin_bone_names = Vec::new();
        let mut skin_bone_node_indices = Vec::new();
        let mut skin_bone_ancestors = Vec::new();
        let mut skin_bind_poses = Vec::new();
        if has_skin {
            let raw_clusters = unsafe {
                std::slice::from_raw_parts(mesh.raw.clusters, mesh.raw.cluster_count as usize)
            };
            skin_bone_names.reserve(raw_clusters.len());
            skin_bone_node_indices.reserve(raw_clusters.len());
            skin_bone_ancestors.reserve(raw_clusters.len());
            skin_bind_poses.reserve(raw_clusters.len());
            for cl in raw_clusters {
                let bidx_opt = if cl.bone_node_index >= 0
                    && (cl.bone_node_index as usize) < node_names.len()
                {
                    Some(cl.bone_node_index as usize)
                } else {
                    None
                };
                let bname = bidx_opt
                    .map(|bi| node_names[bi].clone())
                    .unwrap_or_default();
                let mut ancestors = Vec::new();
                if let Some(bi) = bidx_opt {
                    let mut cur = node_parents[bi];
                    let mut guard = 0;
                    while let Some(pi) = cur {
                        if pi >= node_names.len() || node_is_root[pi] || guard > 64 {
                            break;
                        }
                        let inv_w = if node_worlds[pi].determinant().abs() > 1e-12 {
                            node_worlds[pi].inverse()
                        } else {
                            Mat4::IDENTITY
                        };
                        ancestors.push((node_names[pi].clone(), inv_w));
                        cur = node_parents[pi];
                        guard += 1;
                    }
                }
                // Positions are already baked by `g2w`, so `baked_pos -> bone` is `geometry_to_bone * inv(g2w)`.
                let g2b = Mat4::from_cols_array(&cl.geometry_to_bone) * inv_g2w;
                skin_bone_names.push(bname);
                skin_bone_node_indices.push(bidx_opt);
                skin_bone_ancestors.push(ancestors);
                skin_bind_poses.push(g2b);
            }
        }
        let mut blendshapes = Vec::new();
        if mesh.raw.blend_channel_count > 0 && !mesh.raw.blend_channels.is_null() {
            let channels = unsafe {
                std::slice::from_raw_parts(
                    mesh.raw.blend_channels,
                    mesh.raw.blend_channel_count as usize,
                )
            };
            for (ci, ch) in channels.iter().enumerate() {
                if ch.offset_count == 0
                    || ch.offset_control_points.is_null()
                    || ch.position_offsets.is_null()
                {
                    continue;
                }
                let cps = unsafe {
                    std::slice::from_raw_parts(ch.offset_control_points, ch.offset_count as usize)
                };
                let pos_off = unsafe {
                    std::slice::from_raw_parts(ch.position_offsets, ch.offset_count as usize * 3)
                };
                let nrm_off = if !ch.normal_offsets.is_null() {
                    Some(unsafe {
                        std::slice::from_raw_parts(ch.normal_offsets, ch.offset_count as usize * 3)
                    })
                } else {
                    None
                };
                let mut deltas = Vec::new();
                for k in 0..cps.len() {
                    let Some(vs) = cp_to_verts.get(&cps[k]) else {
                        continue;
                    };
                    let dp = g2w
                        .transform_vector3(Vec3::new(
                            pos_off[k * 3],
                            pos_off[k * 3 + 1],
                            pos_off[k * 3 + 2],
                        ))
                        .to_array();
                    let dn = nrm_off
                        .map(|no| {
                            normal_mat
                                .transform_vector3(Vec3::new(
                                    no[k * 3],
                                    no[k * 3 + 1],
                                    no[k * 3 + 2],
                                ))
                                .to_array()
                        })
                        .unwrap_or([0.0, 0.0, 0.0]);
                    if dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2] > 1e-12 {
                        for &vi in vs {
                            deltas.push((vi, dp, dn));
                        }
                    }
                }
                if !deltas.is_empty() {
                    let cname = ch.name.as_string();
                    let sname = if cname.is_empty() {
                        format!("morph_{}", ci)
                    } else {
                        cname
                    };
                    blendshapes.push((sname, ch.default_weight.clamp(0.0, 1.0), deltas));
                }
            }
        }
        let mut indices = Vec::with_capacity(raw_indices.len());
        if flip_winding {
            for tri in raw_indices.chunks_exact(3) {
                indices.push(tri[0]);
                indices.push(tri[2]);
                indices.push(tri[1]);
            }
        } else {
            indices.extend_from_slice(raw_indices);
        }
        let parts: Vec<(u32, u32, i32)> = raw_parts
            .iter()
            .map(|p| (p.begin_index, p.index_count, p.material_index))
            .collect();
        let part_material_names: Vec<String> = raw_parts
            .iter()
            .map(|p| {
                if p.material_index >= 0 && (p.material_index as usize) < fbx_material_names.len() {
                    fbx_material_names[p.material_index as usize].clone()
                } else {
                    String::new()
                }
            })
            .collect();
        let mut node_path = Vec::new();
        let mut cur = Some(i);
        let mut guard = 0;
        while let Some(ci) = cur {
            if ci >= node_names.len() || node_is_root[ci] || guard > 64 {
                break;
            }
            node_path.push(node_names[ci].clone());
            cur = node_parents[ci];
            guard += 1;
        }
        node_path.reverse();
        out.push(ExtractedPropMesh {
            node_name: info.name.as_string(),
            node_path,
            mesh_name: mesh.raw.name.as_string(),
            positions,
            normals,
            uvs,
            indices,
            parts,
            part_material_names,
            skin_bone_names,
            skin_bone_node_indices,
            skin_bone_ancestors,
            skin_bind_poses,
            bone_indices,
            bone_weights,
            blendshapes,
        });
    }
    Ok(ExtractedPropScene {
        nodes: prop_nodes,
        meshes: out,
    })
}

/// 可选覆盖项（供独立 `.fbx` 与 `.unitypackage` 共用）
#[derive(Clone, Debug, Default)]
pub struct FbxLoadOptions {
    /// 外部显式人形骨骼映射（Unity `humanDescription.human`: bone_name -> VRM humanoid key）
    pub humanoid_bone_overrides: HashMap<String, String>,
    /// 外部隐藏的节点名称或路径（Unity Prefab `m_IsActive: 0`）
    pub inactive_nodes: HashSet<String>,
    /// 默认隐藏但会被 VRChat 开关重新激活的节点（保留进网格并标记 `default_visible = false`）
    pub keep_inactive_nodes: HashSet<String>,
    /// 外部默认形态键覆盖（node_name -> (blendshape_index -> weight 0..1)）
    pub blendshape_overrides: HashMap<String, HashMap<usize, f32>>,
    /// 按形态键名覆盖默认权重（供 Modular Avatar `ShapeChanger` / `BlendshapeSync` 静态默认值使用）
    pub blendshape_name_overrides: HashMap<String, HashMap<String, f32>>,
    /// 骨骼局部非传播缩放（供 Modular Avatar `ScaleAdjuster` 使用：bone_name -> [sx, sy, sz]）
    pub bone_scale_adjusters: HashMap<String, [f32; 3]>,
    /// 静态网格裁剪规格（供 Modular Avatar `MeshCutter` / `ShapeChanger(Delete)` 使用）
    pub(crate) static_mesh_cuts: Vec<MaMeshCutSpec>,
    /// 动态（菜单开关控制）网格裁剪规格：`(cut_tag_node_name, default_visible, spec)`
    pub(crate) dynamic_mesh_cuts: Vec<(String, bool, MaMeshCutSpec)>,
    /// 已提取资产路径表（供 `VertexFilterByMask` 采样遮罩贴图）
    pub(crate) extracted_asset_paths: HashMap<String, PathBuf>,
    /// 外部自定义材质协议覆盖（按 FBX 材质槽覆盖）
    pub toon_material_overrides: Option<Vec<ToonMaterialParams>>,
    /// 外部完整材质表（Unity `.mat`）
    pub external_materials: Vec<ExternalMaterial>,
    /// FBX 材质名 -> `external_materials` 索引（来自 `.fbx.meta` `externalObjects`）
    pub material_name_to_external: HashMap<String, usize>,
    /// FBX 网格节点名 -> (子网格槽位 -> `external_materials` 索引)（来自 Prefab `m_Materials`）
    pub node_slot_materials: HashMap<String, HashMap<usize, usize>>,
    /// 来自 `VRCAvatarDescriptor` 的口型/眨眼提示
    pub vrc_avatar_hints: Option<VrcAvatarHints>,
    /// 可选模型显示名称覆盖（如 Prefab 名）
    pub model_name_override: Option<String>,
    /// 外部预构建的 VrmExtensions（如 PhysBone→SpringBone、RotationConstraint、ViewPosition）
    pub extensions_override: Option<VrmExtensions>,
    /// 附加在 Prefab 骨骼节点上的外部网格（如独立 `.fbx` 道具或 `.asset` 网格）
    pub(crate) extra_meshes: Vec<ExtraMeshInput>,
    /// 外部附加骨骼节点（如 MergeArmature 尾巴/兽耳/裙摆骨骼链）
    pub(crate) extra_bones: Vec<ExtraBoneInput>,
}

struct ParsedNode {
    index: usize,
    name: String,
    parent: Option<usize>,
    mesh_index: Option<usize>,
    is_root: bool,
    has_bone: bool,
    node_to_world: Mat4,
    geometry_to_world: Mat4,
}

/// 加载独立 `.fbx` 模型，复用 VRM 运行时与统一 VRC-Toon 材质协议
pub fn load_fbx<P: AsRef<Path>>(path: P) -> Result<MmdModel> {
    load_fbx_with_options(path, &FbxLoadOptions::default())
}

/// 带可选外部覆盖项加载 FBX 模型（供独立 `.fbx` 与 `.unitypackage` 共用）
pub fn load_fbx_with_options<P: AsRef<Path>>(
    path: P,
    options: &FbxLoadOptions,
) -> Result<MmdModel> {
    load_fbx_with_resolver(path, |_| Ok(options.clone()))
}

/// 单次解析 FBX 并在读取节点层级后调用外部解析器生成 `FbxLoadOptions`
pub(crate) fn load_fbx_with_resolver<P, F>(path: P, resolver: F) -> Result<MmdModel>
where
    P: AsRef<Path>,
    F: FnOnce(&FbxSceneSummary) -> Result<FbxLoadOptions>,
{
    let path = path.as_ref();
    let scene = BridgeScene::load(path)?;

    let version = unsafe { ufbx_bridge_version(scene.ptr) };
    let is_ascii = unsafe { ufbx_bridge_is_ascii(scene.ptr) } != 0;
    let creator = unsafe { ufbx_bridge_creator(scene.ptr) }.as_string();
    let original_unit = unsafe { ufbx_bridge_original_unit_meters(scene.ptr) };

    // 1. 读取所有节点
    let node_count = unsafe { ufbx_bridge_node_count(scene.ptr) };
    if node_count == 0 {
        return Err(MmdError::FbxParse("FBX 不包含任何节点".into()));
    }
    let mut nodes = Vec::with_capacity(node_count);
    for i in 0..node_count {
        let mut info = unsafe { std::mem::zeroed::<UfbxNodeInfo>() };
        if unsafe { ufbx_bridge_get_node(scene.ptr, i, &mut info) } == 0 {
            return Err(MmdError::FbxParse(format!("读取 FBX 节点 {} 失败", i)));
        }
        let n2w = Mat4::from_cols_array(&info.node_to_world);
        let g2w = Mat4::from_cols_array(&info.geometry_to_world);
        if !n2w.is_finite() || !g2w.is_finite() {
            return Err(MmdError::FbxParse("FBX 包含非有限节点变换矩阵".into()));
        }
        nodes.push(ParsedNode {
            index: i,
            name: info.name.as_string(),
            parent: (info.parent_index >= 0 && (info.parent_index as usize) < node_count)
                .then_some(info.parent_index as usize),
            mesh_index: (info.mesh_index >= 0).then_some(info.mesh_index as usize),
            is_root: info.is_root != 0,
            has_bone: info.has_bone != 0,
            node_to_world: n2w,
            geometry_to_world: g2w,
        });
    }

    let mat_count = unsafe { ufbx_bridge_material_count(scene.ptr) };
    let mut fbx_material_names = Vec::with_capacity(mat_count);
    for mi in 0..mat_count {
        let mut info = unsafe { std::mem::zeroed::<UfbxMaterialInfo>() };
        if unsafe { ufbx_bridge_get_material(scene.ptr, mi, &mut info) } != 0 {
            fbx_material_names.push(info.name.as_string());
        } else {
            fbx_material_names.push(String::new());
        }
    }

    let summary = FbxSceneSummary {
        nodes: nodes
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
    let options = resolver(&summary)?;

    // 1b. 注入来自外部 MergeArmature FBX（尾巴/兽耳/裙摆等）的附加物理骨骼节点
    for eb in &options.extra_bones {
        let idx = nodes.len();
        let parent = (eb.parent_node_index < idx).then_some(eb.parent_node_index);
        nodes.push(ParsedNode {
            index: idx,
            name: eb.name.clone(),
            parent,
            mesh_index: None,
            is_root: false,
            has_bone: true,
            node_to_world: eb.node_to_world,
            geometry_to_world: eb.node_to_world,
        });
    }

    // 2. 人形骨骼映射（优先使用外部覆盖，其次启发式匹配）
    let humanoid = build_humanoid_mapping(&nodes, &options.humanoid_bone_overrides);

    // 3. 检测模型面向方向，决定 basis 缩放矩阵（1.0m -> 12.5 MMD 单位）
    let basis = detect_facing_basis(&nodes, &humanoid);

    // 4. 构建 BoneSet（与 VRM 完全一致的虚拟骨 + 节点骨 + 足/脚尖 IK 布局）
    let bone_manager = build_skeleton(&nodes, &humanoid, basis);

    // 5. 提取/解析纹理与材质（含独立 FBX 同目录/子目录贴图自动兜底 & 外部 Unity 材质注入）
    let model_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let cache_dir = prepare_cache_dir(path)?;
    let (mut texture_paths, fbx_tex_indices) = extract_fbx_textures(&scene, model_dir, &cache_dir);
    let sibling_images = if options.external_materials.is_empty() {
        scan_sibling_images(model_dir)
    } else {
        Vec::new()
    };

    let mut materials = Vec::with_capacity(mat_count.max(options.external_materials.len()).max(1));
    let mut toon_materials = Vec::with_capacity(materials.capacity());
    let mut render_states = Vec::with_capacity(materials.capacity() * 4);

    // 5a. 先注册外部材质（来自 `.unitypackage` `.mat`），保持材质列表精简准确
    let has_external_materials = !options.external_materials.is_empty();
    let mut ext_to_runtime_mat: Vec<i32> = Vec::with_capacity(options.external_materials.len());
    for ext in &options.external_materials {
        let base_tex_idx = if !ext.base_tex_path.is_empty() {
            intern_texture_path(&mut texture_paths, ext.base_tex_path.clone())
        } else {
            -1
        };
        let cutoff_bits = if ext.alpha_mode == 2 {
            ext.alpha_cutoff.to_bits() as i32
        } else {
            0
        };
        render_states.extend_from_slice(&[
            ext.alpha_mode,
            i32::from(ext.z_write),
            ext.render_queue,
            cutoff_bits,
        ]);
        let mut draw_flags: u8 = if ext.double_sided { 0x01 } else { 0x00 };
        if ext.toon.use_outline && ext.toon.outline_width > 0.001 && ext.toon.outline_alpha > 0.01 {
            draw_flags |= 0x10;
        }
        let diffuse = Vec4::new(
            ext.base_color[0].clamp(0.0, 1.0),
            ext.base_color[1].clamp(0.0, 1.0),
            ext.base_color[2].clamp(0.0, 1.0),
            ext.base_color[3].clamp(0.0, 1.0),
        );
        // Java 渲染端计算 tint = clamp(ambient + 0.6 * diffuse)，设置 ambient = 0.4 * diffuse
        // 可令 tint 精确还原 Unity 材质的 _Color RGB。
        let ambient = Vec3::new(diffuse.x * 0.4, diffuse.y * 0.4, diffuse.z * 0.4);
        let oc = ext.toon.outline_color;
        let idx = materials.len() as i32;
        materials.push(MmdMaterial {
            name: ext.name.clone(),
            diffuse,
            specular: Vec3::from_array(ext.toon.specular_color),
            specular_strength: if ext.toon.specular_strength > 0.001 {
                ext.toon.specular_power
            } else {
                0.0
            },
            ambient,
            edge_color: Vec4::new(oc[0], oc[1], oc[2], ext.toon.outline_alpha.clamp(0.0, 1.0)),
            edge_scale: ext.toon.outline_width,
            texture_index: base_tex_idx,
            environment_index: -1,
            environment_blend_mode: 0,
            toon_index: -1,
            draw_flags,
        });
        toon_materials.push(ext.toon.clone());
        ext_to_runtime_mat.push(idx);
    }

    // 5b. 无外部材质时（独立 `.fbx`），直接转换 FBX 内置材质并做同目录贴图兜底；
    // 有外部材质时，仅对未被外部材质覆盖的 FBX 材质按需延迟追加。
    let mut fbx_to_runtime_mat: Vec<i32> = vec![-1; mat_count];
    if !has_external_materials {
        for mi in 0..mat_count {
            let mut info = unsafe { std::mem::zeroed::<UfbxMaterialInfo>() };
            if unsafe { ufbx_bridge_get_material(scene.ptr, mi, &mut info) } == 0 {
                continue;
            }
            let runtime_idx = push_fbx_material(
                &info,
                &fbx_tex_indices,
                &sibling_images,
                &mut texture_paths,
                &mut materials,
                &mut render_states,
                &mut toon_materials,
            );
            fbx_to_runtime_mat[mi] = runtime_idx;
        }
    }

    if let Some(ref overrides) = options.toon_material_overrides {
        toon_materials = overrides.clone();
    }

    // 6. 合并激活网格、蒙皮与 BlendShapes
    let mut vertices: Vec<RuntimeVertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut weights: Vec<VertexWeight> = Vec::new();
    let mut submeshes: Vec<SubMesh> = Vec::new();
    let mut morph_targets: Vec<MorphTargetData> = Vec::new();
    let mut skin_count = 0usize;
    let mut needs_fallback_material = false;

    for node in &nodes {
        let Some(mesh_idx) = node.mesh_index else {
            continue;
        };
        let node_inactive = is_node_inactive(node.index, &nodes, &options.inactive_nodes);
        if node_inactive && !options.keep_inactive_nodes.contains(&node.name) {
            continue;
        }
        let default_visible = !node_inactive;

        let mut raw_mesh = unsafe { std::mem::zeroed::<UfbxMeshData>() };
        if unsafe { ufbx_bridge_extract_node_mesh(scene.ptr, node.index, &mut raw_mesh) } == 0 {
            continue;
        }
        let mesh = BridgeMesh { raw: raw_mesh };
        if mesh.raw.vertex_count == 0 || mesh.raw.index_count == 0 {
            continue;
        }

        let transform = basis * node.geometry_to_world;
        if transform.determinant().abs() < 1e-12 {
            log::warn!("跳过奇异变换网格节点: {}", node.name);
            continue;
        }
        let normal_transform = transform.inverse().transpose();
        let flip_winding = transform.determinant() < 0.0;

        let raw_verts = unsafe {
            std::slice::from_raw_parts(mesh.raw.vertices, mesh.raw.vertex_count as usize)
        };
        let raw_indices = unsafe {
            std::slice::from_raw_parts(mesh.raw.indices, mesh.raw.index_count as usize)
        };
        let raw_parts = unsafe {
            std::slice::from_raw_parts(mesh.raw.parts, mesh.raw.part_count as usize)
        };

        let has_skin = mesh.raw.has_skin != 0 && mesh.raw.cluster_count > 0;
        let (cluster_bones, binds): (Vec<i32>, Arc<Vec<Mat4>>) = if has_skin {
            skin_count += 1;
            let raw_clusters = unsafe {
                std::slice::from_raw_parts(mesh.raw.clusters, mesh.raw.cluster_count as usize)
            };
            let inv_transform = transform.inverse();
            let mut cb = Vec::with_capacity(raw_clusters.len());
            let mut bm = Vec::with_capacity(raw_clusters.len());
            for cl in raw_clusters {
                let bone_node = if cl.bone_node_index >= 0
                    && (cl.bone_node_index as usize) < nodes.len()
                {
                    cl.bone_node_index as usize
                } else {
                    node.index
                };
                let g2b = Mat4::from_cols_array(&cl.geometry_to_bone);
                let scale_mat = options
                    .bone_scale_adjusters
                    .get(&nodes[bone_node].name)
                    .map(|&s| Mat4::from_scale(Vec3::from_array(s)))
                    .unwrap_or(Mat4::IDENTITY);
                let bind = basis * nodes[bone_node].node_to_world * scale_mat * g2b * inv_transform;
                cb.push((bone_node + vrm_skeleton::VIRTUAL_BONE_COUNT) as i32);
                bm.push(if bind.is_finite() { bind } else { Mat4::IDENTITY });
            }
            (cb, Arc::new(bm))
        } else {
            (Vec::new(), Arc::new(Vec::new()))
        };

        let vertex_offset = vertices.len();
        let vcount = raw_verts.len();
        let mut cp_to_local_verts: HashMap<u32, Vec<usize>> = HashMap::new();
        let mut raw_normals_len = Vec::with_capacity(vcount);

        for (local_vi, rv) in raw_verts.iter().enumerate() {
            let pos = transform.transform_point3(Vec3::from_array(rv.position));
            let n_transformed = normal_transform.transform_vector3(Vec3::from_array(rv.normal));
            raw_normals_len.push(n_transformed.length().max(1e-8));
            // ufbx 的 uv.y 已采用 OpenGL 左下角原点，与 PZ MMD 运行时一致，切勿再做 1.0 - v
            vertices.push(RuntimeVertex {
                position: pos,
                normal: n_transformed.normalize_or_zero(),
                uv: Vec2::new(rv.uv[0], rv.uv[1]),
            });

            if has_skin {
                let mut bones = [0i32; 4];
                for k in 0..4 {
                    let ci = rv.joints[k] as usize;
                    bones[k] = cluster_bones
                        .get(ci)
                        .copied()
                        .unwrap_or((node.index + vrm_skeleton::VIRTUAL_BONE_COUNT) as i32);
                }
                weights.push(VertexWeight::VrmBdef4 {
                    bones,
                    weights: rv.weights,
                    joints: rv.joints,
                    binds: binds.clone(),
                });
            } else {
                weights.push(VertexWeight::Bdef1 {
                    bone: (node.index + vrm_skeleton::VIRTUAL_BONE_COUNT) as i32,
                });
            }

            cp_to_local_verts
                .entry(rv.control_point)
                .or_default()
                .push(local_vi);
        }

        let index_base = indices.len();
        if flip_winding {
            for tri in raw_indices.chunks_exact(3) {
                indices.push(tri[0] + vertex_offset as u32);
                indices.push(tri[2] + vertex_offset as u32);
                indices.push(tri[1] + vertex_offset as u32);
            }
        } else {
            for &ix in raw_indices {
                indices.push(ix + vertex_offset as u32);
            }
        }

        let node_slots = options.node_slot_materials.get(&node.name);
        for (slot_idx, part) in raw_parts.iter().enumerate() {
            if part.index_count == 0 {
                continue;
            }
            // 材质优先级：Prefab 节点槽位覆盖 > `.fbx.meta` externalObjects > FBX 内置材质 > 兜底默认材质
            let mut resolved_mat: Option<i32> = node_slots
                .and_then(|slots| slots.get(&slot_idx))
                .and_then(|&ext_idx| ext_to_runtime_mat.get(ext_idx).copied());

            if resolved_mat.is_none() && part.material_index >= 0 {
                let fbx_mi = part.material_index as usize;
                if let Some(fbx_name) = fbx_material_names.get(fbx_mi) {
                    if let Some(&ext_idx) = options.material_name_to_external.get(fbx_name) {
                        resolved_mat = ext_to_runtime_mat.get(ext_idx).copied();
                    }
                }
                if resolved_mat.is_none() && fbx_mi < fbx_to_runtime_mat.len() {
                    if fbx_to_runtime_mat[fbx_mi] < 0 {
                        let mut info = unsafe { std::mem::zeroed::<UfbxMaterialInfo>() };
                        if unsafe { ufbx_bridge_get_material(scene.ptr, fbx_mi, &mut info) } != 0 {
                            fbx_to_runtime_mat[fbx_mi] = push_fbx_material(
                                &info,
                                &fbx_tex_indices,
                                &sibling_images,
                                &mut texture_paths,
                                &mut materials,
                                &mut render_states,
                                &mut toon_materials,
                            );
                        }
                    }
                    if fbx_to_runtime_mat[fbx_mi] >= 0 {
                        resolved_mat = Some(fbx_to_runtime_mat[fbx_mi]);
                    }
                }
            }

            let mat_id = match resolved_mat {
                Some(id) if (id as usize) < materials.len() => id,
                _ => {
                    needs_fallback_material = true;
                    materials.len() as i32
                }
            };
            submeshes.push(SubMesh::with_node_and_slot(
                index_base as u32 + part.begin_index,
                part.index_count,
                mat_id,
                node.name.clone(),
                default_visible,
                slot_idx,
            ));
        }

        // 映射稀疏 BlendShape 控制点偏移到拆分后的 GPU 顶点
        if mesh.raw.blend_channel_count > 0 && !mesh.raw.blend_channels.is_null() {
            let channels = unsafe {
                std::slice::from_raw_parts(
                    mesh.raw.blend_channels,
                    mesh.raw.blend_channel_count as usize,
                )
            };
            let node_bs_overrides = options.blendshape_overrides.get(&node.name);
            for (ci, ch) in channels.iter().enumerate() {
                if ch.offset_count == 0
                    || ch.offset_control_points.is_null()
                    || ch.position_offsets.is_null()
                {
                    continue;
                }
                let ch_name = ch.name.as_string();
                let source_name = if ch_name.is_empty() {
                    format!("morph_{}", ci)
                } else {
                    ch_name
                };
                let cps = unsafe {
                    std::slice::from_raw_parts(ch.offset_control_points, ch.offset_count as usize)
                };
                let pos_off = unsafe {
                    std::slice::from_raw_parts(ch.position_offsets, ch.offset_count as usize * 3)
                };
                let nrm_off = if !ch.normal_offsets.is_null() {
                    Some(unsafe {
                        std::slice::from_raw_parts(ch.normal_offsets, ch.offset_count as usize * 3)
                    })
                } else {
                    None
                };

                let mut pos_vec = vec![Vec3::ZERO; vcount];
                let mut nrm_vec = if nrm_off.is_some() {
                    vec![Vec3::ZERO; vcount]
                } else {
                    Vec::new()
                };
                let mut any_nonzero = false;

                for k in 0..cps.len() {
                    let Some(local_verts) = cp_to_local_verts.get(&cps[k]) else {
                        continue;
                    };
                    let dp = transform.transform_vector3(Vec3::new(
                        pos_off[k * 3],
                        pos_off[k * 3 + 1],
                        pos_off[k * 3 + 2],
                    ));
                    if dp.length_squared() > 1e-12 {
                        any_nonzero = true;
                        for &lv in local_verts {
                            pos_vec[lv] = dp;
                        }
                    }
                    if let Some(noff) = nrm_off {
                        let dn_raw = normal_transform.transform_vector3(Vec3::new(
                            noff[k * 3],
                            noff[k * 3 + 1],
                            noff[k * 3 + 2],
                        ));
                        if dn_raw.length_squared() > 1e-12 {
                            for &lv in local_verts {
                                nrm_vec[lv] = dn_raw / raw_normals_len[lv];
                            }
                        }
                    }
                }
                if !any_nonzero {
                    continue;
                }

                let default_weight = options
                    .blendshape_name_overrides
                    .get(&node.name)
                    .and_then(|m| m.get(&source_name).copied())
                    .or_else(|| node_bs_overrides.and_then(|m| m.get(&ci).copied()))
                    .unwrap_or(ch.default_weight)
                    .clamp(0.0, 1.0);

                morph_targets.push(MorphTargetData {
                    name: format!("{} [{}]", source_name, node.name),
                    source_name,
                    node: node.index,
                    mesh: mesh_idx,
                    target: ci,
                    vertex_offset,
                    default_weight,
                    position_offsets: pos_vec,
                    normal_offsets: nrm_vec,
                });
            }
        }
    }

    // 6b. 合并 Prefab 附加的外部网格（如挂在骨骼上的独立道具 FBX 或 .asset 网格）
    for (extra_mi, extra) in options.extra_meshes.iter().enumerate() {
        append_extra_mesh(
            extra,
            extra_mi + 10000,
            &nodes,
            basis,
            &options,
            &ext_to_runtime_mat,
            materials.len(),
            &mut vertices,
            &mut indices,
            &mut weights,
            &mut submeshes,
            &mut morph_targets,
            &mut skin_count,
            &mut needs_fallback_material,
        );
    }

    if !options.static_mesh_cuts.is_empty() || !options.dynamic_mesh_cuts.is_empty() {
        apply_mesh_cuts(
            &options.static_mesh_cuts,
            &options.dynamic_mesh_cuts,
            &nodes,
            &vertices,
            &weights,
            &mut indices,
            &mut submeshes,
            &morph_targets,
            &options.extracted_asset_paths,
        );
    }

    if vertices.is_empty() || indices.is_empty() {
        return Err(MmdError::FbxParse("FBX 不包含有效可渲染网格".into()));
    }

    if needs_fallback_material || materials.is_empty() {
        materials.push(MmdMaterial::default());
        render_states.extend_from_slice(&[1, 1, 2000, 0]);
        toon_materials.push(ToonMaterialParams::default());
    }

    // 7. 构建 VrmExtensions（自动推断 VRChat 口型/眨眼表情 + 映射外部 PhysBone/Constraint 骨骼与单位）
    let mut vrm_ext = match options.extensions_override.clone() {
        Some(ext) => remap_fbx_extensions_to_runtime_bones(ext, &nodes, basis),
        None => VrmExtensions {
            version: VrmVersion::V1_0,
            humanoid: HumanoidMapping::default(),
            expressions: VrmExpressions::default(),
            mtoon_materials: Vec::new(),
            spring_bones: super::vrm_extensions::SpringBoneData::default(),
            first_person: super::vrm_extensions::FirstPersonConfig::default(),
            look_at: None,
            node_constraints: Vec::new(),
        },
    };
    vrm_ext.version = VrmVersion::V1_0;
    vrm_ext.humanoid = humanoid.clone();
    if vrm_ext.expressions.map.is_empty() {
        vrm_ext.expressions = if let Some(ref hints) = options.vrc_avatar_hints {
            build_vrc_expressions_with_hints(&nodes, &morph_targets, hints)
        } else {
            infer_vrc_expressions(&morph_targets)
        };
    }

    let morph_manager = vrm_morph::convert_morph_targets(
        &morph_targets,
        &vrm_ext.expressions,
        vertices.len(),
        materials.len(),
    );

    let toon_materials_json = ToonMaterialParams::serialize_list(&toon_materials);

    let metadata = serde_json::json!({
        "format": "pz-fbx-v1",
        "fbxVersion": version,
        "ascii": is_ascii,
        "creator": creator,
        "originalUnitMeters": original_unit,
        "runtime": {
            "nodes": nodes.len(),
            "skins": skin_count,
            "humanoidBones": humanoid.map.len(),
            "colliders": vrm_ext.spring_bones.colliders.len(),
            "springs": vrm_ext.spring_bones.springs.len(),
            "morphTargets": morph_targets.len(),
        },
        "texturePaths": texture_paths,
        "toonMaterials": serde_json::from_str::<serde_json::Value>(&toon_materials_json).unwrap_or(serde_json::Value::Null),
    })
    .to_string();

    let name = options
        .model_name_override
        .clone()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("fbx_model")
                .to_string()
        });

    let update_positions: Vec<Vec3> = vertices.iter().map(|v| v.position).collect();
    let update_normals: Vec<Vec3> = vertices.iter().map(|v| v.normal).collect();
    let update_uvs: Vec<Vec2> = vertices.iter().map(|v| v.uv).collect();

    let mut model = MmdModel::new();
    model.name = name;
    model.vrm_metadata = metadata;
    model.toon_materials_json = toon_materials_json;
    model.vrm_material_render_states = render_states;
    model.set_vrm(true);
    model.vertices = vertices.into();
    model.indices = indices.into();
    model.weights = weights.into();
    model.materials = materials.into();
    model.submeshes = submeshes.into();
    model.texture_paths = texture_paths.into();
    model.rigid_bodies = Vec::new().into();
    model.joints = Vec::new().into();
    model.update_positions = update_positions;
    model.update_normals = update_normals;
    model.update_uvs = update_uvs;
    model.bone_manager = bone_manager;
    model.morph_manager = morph_manager;

    model.morph_manager.set_material_count(model.materials.len());
    model.morph_manager.set_vertex_count(model.vertices.len());
    model.init_material_visibility();
    model.initialize_animation();
    for (i, target) in morph_targets.iter().enumerate() {
        model.morph_manager.set_morph_weight(i, target.default_weight);
    }
    model.vrm_expression_morphs = vrm_ext
        .expressions
        .map
        .keys()
        .filter_map(|n| model.morph_manager.find_morph_by_name(vrm_morph::vrm_expression_to_mmd(n)))
        .collect();
    model.tick_animation(0.0);
    model.initialize_vrm_runtime(vrm_ext);

    log::info!(
        "FBX 加载完成: {} (顶点:{}, 面:{}, 材质:{}, 骨骼:{}, 人形:{}, 形态键:{}, 纹理:{})",
        model.name,
        model.vertex_count(),
        model.index_count() / 3,
        model.material_count(),
        model.bone_manager.bone_count(),
        humanoid.map.len(),
        model.morph_manager.morph_count(),
        model.texture_paths.len(),
    );

    Ok(model)
}

/// 从 Prefab 节点树与已解析网格列表（Unity YAML `!u!43 Mesh` `.asset` 及挂骨道具网格）构建完整 `MmdModel`
pub(crate) fn build_model_from_prefab_scene(
    prefab_nodes: Vec<PrefabNodeInput>,
    meshes: Vec<ExtraMeshInput>,
    options: &FbxLoadOptions,
    display_name: &str,
) -> Result<MmdModel> {
    if prefab_nodes.is_empty() {
        return Err(MmdError::UnityPackageParse("Prefab 不包含有效节点".into()));
    }
    let nodes: Vec<ParsedNode> = prefab_nodes
        .into_iter()
        .map(|n| ParsedNode {
            index: n.index,
            name: n.name,
            parent: n.parent,
            mesh_index: n.mesh_index,
            is_root: n.is_root,
            has_bone: n.has_bone,
            node_to_world: n.node_to_world,
            geometry_to_world: n.geometry_to_world,
        })
        .collect();

    let humanoid = build_humanoid_mapping(&nodes, &options.humanoid_bone_overrides);
    let basis = detect_facing_basis(&nodes, &humanoid);
    let bone_manager = build_skeleton(&nodes, &humanoid, basis);

    let mut texture_paths: Vec<String> = Vec::new();
    let mut materials = Vec::with_capacity(options.external_materials.len().max(1));
    let mut toon_materials = Vec::with_capacity(options.external_materials.len().max(1));
    let mut render_states = Vec::with_capacity(options.external_materials.len().max(1) * 4);
    let mut ext_to_runtime_mat: Vec<i32> = Vec::with_capacity(options.external_materials.len());

    for ext in &options.external_materials {
        let base_tex_idx = if !ext.base_tex_path.is_empty() {
            intern_texture_path(&mut texture_paths, ext.base_tex_path.clone())
        } else {
            -1
        };
        let cutoff_bits = if ext.alpha_mode == 2 {
            ext.alpha_cutoff.to_bits() as i32
        } else {
            0
        };
        render_states.extend_from_slice(&[
            ext.alpha_mode,
            i32::from(ext.z_write),
            ext.render_queue,
            cutoff_bits,
        ]);
        let mut draw_flags: u8 = if ext.double_sided { 0x01 } else { 0x00 };
        if ext.toon.use_outline && ext.toon.outline_width > 0.001 && ext.toon.outline_alpha > 0.01 {
            draw_flags |= 0x10;
        }
        let diffuse = Vec4::new(
            ext.base_color[0].clamp(0.0, 1.0),
            ext.base_color[1].clamp(0.0, 1.0),
            ext.base_color[2].clamp(0.0, 1.0),
            ext.base_color[3].clamp(0.0, 1.0),
        );
        let ambient = Vec3::new(diffuse.x * 0.4, diffuse.y * 0.4, diffuse.z * 0.4);
        let oc = ext.toon.outline_color;
        let idx = materials.len() as i32;
        materials.push(MmdMaterial {
            name: ext.name.clone(),
            diffuse,
            specular: Vec3::from_array(ext.toon.specular_color),
            specular_strength: if ext.toon.specular_strength > 0.001 {
                ext.toon.specular_power
            } else {
                0.0
            },
            ambient,
            edge_color: Vec4::new(oc[0], oc[1], oc[2], ext.toon.outline_alpha.clamp(0.0, 1.0)),
            edge_scale: ext.toon.outline_width,
            texture_index: base_tex_idx,
            environment_index: -1,
            environment_blend_mode: 0,
            toon_index: -1,
            draw_flags,
        });
        toon_materials.push(ext.toon.clone());
        ext_to_runtime_mat.push(idx);
    }

    let mut vertices: Vec<RuntimeVertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut weights: Vec<VertexWeight> = Vec::new();
    let mut submeshes: Vec<SubMesh> = Vec::new();
    let mut morph_targets: Vec<MorphTargetData> = Vec::new();
    let mut skin_count = 0usize;
    let mut needs_fallback_material = false;

    for (mi, mesh) in meshes.iter().enumerate() {
        append_extra_mesh(
            mesh,
            mi,
            &nodes,
            basis,
            options,
            &ext_to_runtime_mat,
            materials.len(),
            &mut vertices,
            &mut indices,
            &mut weights,
            &mut submeshes,
            &mut morph_targets,
            &mut skin_count,
            &mut needs_fallback_material,
        );
    }

    if !options.static_mesh_cuts.is_empty() || !options.dynamic_mesh_cuts.is_empty() {
        apply_mesh_cuts(
            &options.static_mesh_cuts,
            &options.dynamic_mesh_cuts,
            &nodes,
            &vertices,
            &weights,
            &mut indices,
            &mut submeshes,
            &morph_targets,
            &options.extracted_asset_paths,
        );
    }

    if vertices.is_empty() || indices.is_empty() {
        return Err(MmdError::UnityPackageParse(
            "Prefab 中未包含有效可渲染网格".into(),
        ));
    }

    if needs_fallback_material || materials.is_empty() {
        materials.push(MmdMaterial::default());
        render_states.extend_from_slice(&[1, 1, 2000, 0]);
        toon_materials.push(ToonMaterialParams::default());
    }

    let mut vrm_ext = match options.extensions_override.clone() {
        Some(ext) => remap_fbx_extensions_to_runtime_bones(ext, &nodes, basis),
        None => VrmExtensions {
            version: VrmVersion::V1_0,
            humanoid: HumanoidMapping::default(),
            expressions: VrmExpressions::default(),
            mtoon_materials: Vec::new(),
            spring_bones: super::vrm_extensions::SpringBoneData::default(),
            first_person: super::vrm_extensions::FirstPersonConfig::default(),
            look_at: None,
            node_constraints: Vec::new(),
        },
    };
    vrm_ext.version = VrmVersion::V1_0;
    vrm_ext.humanoid = humanoid.clone();
    if vrm_ext.expressions.map.is_empty() {
        vrm_ext.expressions = if let Some(ref hints) = options.vrc_avatar_hints {
            build_vrc_expressions_with_hints(&nodes, &morph_targets, hints)
        } else {
            infer_vrc_expressions(&morph_targets)
        };
    }

    let morph_manager = vrm_morph::convert_morph_targets(
        &morph_targets,
        &vrm_ext.expressions,
        vertices.len(),
        materials.len(),
    );

    let toon_materials_json = ToonMaterialParams::serialize_list(&toon_materials);

    let metadata = serde_json::json!({
        "format": "pz-unitypackage-v1",
        "meshSource": "unity-yaml-mesh",
        "originalUnitMeters": 1.0,
        "runtime": {
            "nodes": nodes.len(),
            "skins": skin_count,
            "humanoidBones": humanoid.map.len(),
            "colliders": vrm_ext.spring_bones.colliders.len(),
            "springs": vrm_ext.spring_bones.springs.len(),
            "morphTargets": morph_targets.len(),
        },
        "texturePaths": texture_paths,
        "toonMaterials": serde_json::from_str::<serde_json::Value>(&toon_materials_json).unwrap_or(serde_json::Value::Null),
    })
    .to_string();

    let update_positions: Vec<Vec3> = vertices.iter().map(|v| v.position).collect();
    let update_normals: Vec<Vec3> = vertices.iter().map(|v| v.normal).collect();
    let update_uvs: Vec<Vec2> = vertices.iter().map(|v| v.uv).collect();

    let mut model = MmdModel::new();
    model.name = display_name.to_string();
    model.vrm_metadata = metadata;
    model.toon_materials_json = toon_materials_json;
    model.vrm_material_render_states = render_states;
    model.set_vrm(true);
    model.vertices = vertices.into();
    model.indices = indices.into();
    model.weights = weights.into();
    model.materials = materials.into();
    model.submeshes = submeshes.into();
    model.texture_paths = texture_paths.into();
    model.rigid_bodies = Vec::new().into();
    model.joints = Vec::new().into();
    model.update_positions = update_positions;
    model.update_normals = update_normals;
    model.update_uvs = update_uvs;
    model.bone_manager = bone_manager;
    model.morph_manager = morph_manager;

    model.morph_manager.set_material_count(model.materials.len());
    model.morph_manager.set_vertex_count(model.vertices.len());
    model.init_material_visibility();
    model.initialize_animation();
    for (i, target) in morph_targets.iter().enumerate() {
        model.morph_manager.set_morph_weight(i, target.default_weight);
    }
    model.vrm_expression_morphs = vrm_ext
        .expressions
        .map
        .keys()
        .filter_map(|n| model.morph_manager.find_morph_by_name(vrm_morph::vrm_expression_to_mmd(n)))
        .collect();
    model.tick_animation(0.0);
    model.initialize_vrm_runtime(vrm_ext);

    log::info!(
        "Unity Prefab/Mesh 加载完成: {} (顶点:{}, 面:{}, 材质:{}, 骨骼:{}, 人形:{}, 形态键:{}, 纹理:{})",
        model.name,
        model.vertex_count(),
        model.index_count() / 3,
        model.material_count(),
        model.bone_manager.bone_count(),
        humanoid.map.len(),
        model.morph_manager.morph_count(),
        model.texture_paths.len(),
    );

    Ok(model)
}

#[allow(clippy::too_many_arguments)]
fn append_extra_mesh(
    extra: &ExtraMeshInput,
    mesh_id: usize,
    nodes: &[ParsedNode],
    basis: Mat4,
    options: &FbxLoadOptions,
    ext_to_runtime_mat: &[i32],
    fallback_mat_id: usize,
    vertices: &mut Vec<RuntimeVertex>,
    indices: &mut Vec<u32>,
    weights: &mut Vec<VertexWeight>,
    submeshes: &mut Vec<SubMesh>,
    morph_targets: &mut Vec<MorphTargetData>,
    skin_count: &mut usize,
    needs_fallback_material: &mut bool,
) {
    if extra.positions.is_empty() || extra.indices.is_empty() {
        return;
    }
    let transform = basis * extra.geometry_to_world;
    if transform.determinant().abs() < 1e-12 {
        return;
    }
    let normal_transform = transform.inverse().transpose();
    let flip_winding = transform.determinant() < 0.0;

    let has_skin = !extra.skin_bones.is_empty()
        && extra.bone_indices.len() == extra.positions.len()
        && extra.bone_weights.len() == extra.positions.len();

    let (cluster_bones, binds): (Vec<i32>, Arc<Vec<Mat4>>) = if has_skin {
        *skin_count += 1;
        let inv_transform = transform.inverse();
        let mut cb = Vec::with_capacity(extra.skin_bones.len());
        let mut bm = Vec::with_capacity(extra.skin_bones.len());
        for (bi, &bone_node) in extra.skin_bones.iter().enumerate() {
            let safe_node = if bone_node < nodes.len() {
                bone_node
            } else {
                extra.node_index.min(nodes.len().saturating_sub(1))
            };
            let g2b = extra
                .skin_bind_poses
                .get(bi)
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let scale_mat = options
                .bone_scale_adjusters
                .get(&nodes[safe_node].name)
                .map(|&s| Mat4::from_scale(Vec3::from_array(s)))
                .unwrap_or(Mat4::IDENTITY);
            let bind = basis * nodes[safe_node].node_to_world * scale_mat * g2b * inv_transform;
            cb.push((safe_node + vrm_skeleton::VIRTUAL_BONE_COUNT) as i32);
            bm.push(if bind.is_finite() { bind } else { Mat4::IDENTITY });
        }
        (cb, Arc::new(bm))
    } else {
        (Vec::new(), Arc::new(Vec::new()))
    };

    let vertex_offset = vertices.len();
    let vcount = extra.positions.len();
    let mut raw_normals_len = Vec::with_capacity(vcount);
    let fallback_bone = (extra.node_index.min(nodes.len().saturating_sub(1))
        + vrm_skeleton::VIRTUAL_BONE_COUNT) as i32;

    for vi in 0..vcount {
        let pos = transform.transform_point3(Vec3::from_array(extra.positions[vi]));
        let raw_n = extra.normals.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
        let n_transformed = normal_transform.transform_vector3(Vec3::from_array(raw_n));
        raw_normals_len.push(n_transformed.length().max(1e-8));
        let uv = extra.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
        vertices.push(RuntimeVertex {
            position: pos,
            normal: n_transformed.normalize_or_zero(),
            uv: Vec2::new(uv[0], uv[1]),
        });

        if has_skin {
            let j = extra.bone_indices[vi];
            let mut bones = [fallback_bone; 4];
            for k in 0..4 {
                if let Some(&rb) = cluster_bones.get(j[k] as usize) {
                    bones[k] = rb;
                }
            }
            weights.push(VertexWeight::VrmBdef4 {
                bones,
                weights: extra.bone_weights[vi],
                joints: j,
                binds: binds.clone(),
            });
        } else {
            weights.push(VertexWeight::Bdef1 {
                bone: fallback_bone,
            });
        }
    }

    let index_base = indices.len();
    if flip_winding {
        for tri in extra.indices.chunks_exact(3) {
            indices.push(tri[0] + vertex_offset as u32);
            indices.push(tri[2] + vertex_offset as u32);
            indices.push(tri[1] + vertex_offset as u32);
        }
    } else {
        for &ix in &extra.indices {
            indices.push(ix + vertex_offset as u32);
        }
    }

    for (slot_idx, &(begin_index, index_count, ext_mat_opt)) in extra.parts.iter().enumerate() {
        if index_count == 0 {
            continue;
        }
        let resolved_mat = ext_mat_opt.and_then(|ei| ext_to_runtime_mat.get(ei).copied());
        let mat_id = match resolved_mat {
            Some(id) if id >= 0 => id,
            _ => {
                *needs_fallback_material = true;
                fallback_mat_id as i32
            }
        };
        submeshes.push(SubMesh::with_node_and_slot(
            index_base as u32 + begin_index,
            index_count,
            mat_id,
            extra.node_name.clone(),
            extra.default_visible,
            slot_idx,
        ));
    }

    for (ci, (source_name, default_weight, deltas)) in extra.blendshapes.iter().enumerate() {
        if deltas.is_empty() {
            continue;
        }
        let mut pos_vec = vec![Vec3::ZERO; vcount];
        let mut nrm_vec: Vec<Vec3> = Vec::new();
        let mut any_nonzero = false;

        for &(vi, dp_arr, dn_arr) in deltas {
            let lv = vi as usize;
            if lv >= vcount {
                continue;
            }
            let dp = transform.transform_vector3(Vec3::from_array(dp_arr));
            if dp.length_squared() > 1e-12 {
                any_nonzero = true;
                pos_vec[lv] = dp;
            }
            if dn_arr[0] != 0.0 || dn_arr[1] != 0.0 || dn_arr[2] != 0.0 {
                let dn_raw = normal_transform.transform_vector3(Vec3::from_array(dn_arr));
                if dn_raw.length_squared() > 1e-12 {
                    if nrm_vec.is_empty() {
                        nrm_vec = vec![Vec3::ZERO; vcount];
                    }
                    nrm_vec[lv] = dn_raw / raw_normals_len[lv];
                }
            }
        }
        if !any_nonzero {
            continue;
        }
        let clean_name = if source_name.is_empty() {
            format!("morph_{}", ci)
        } else {
            source_name.clone()
        };
        let final_weight = options
            .blendshape_name_overrides
            .get(&extra.node_name)
            .and_then(|m| m.get(&clean_name).copied())
            .unwrap_or(*default_weight)
            .clamp(0.0, 1.0);
        morph_targets.push(MorphTargetData {
            name: format!("{} [{}]", clean_name, extra.node_name),
            source_name: clean_name,
            node: extra.node_index,
            mesh: mesh_id,
            target: ci,
            vertex_offset,
            default_weight: final_weight,
            position_offsets: pos_vec,
            normal_offsets: nrm_vec,
        });
    }
}

/// Apply Modular Avatar static & dynamic (menu-toggled) `MeshCutter` / `ShapeChanger(Delete)`
/// triangle filtering directly onto the assembled index buffer while preserving vertex indices,
/// skinning weights, and morph targets.
#[allow(clippy::too_many_arguments)]
fn apply_mesh_cuts(
    static_cuts: &[MaMeshCutSpec],
    dynamic_cuts: &[(String, bool, MaMeshCutSpec)],
    nodes: &[ParsedNode],
    vertices: &[RuntimeVertex],
    weights: &[VertexWeight],
    indices: &mut Vec<u32>,
    submeshes: &mut Vec<SubMesh>,
    morph_targets: &[MorphTargetData],
    extracted_asset_paths: &HashMap<String, PathBuf>,
) {
    if (static_cuts.is_empty() && dynamic_cuts.is_empty())
        || submeshes.is_empty()
        || indices.is_empty()
    {
        return;
    }

    let positions: Vec<Vec3> = vertices.iter().map(|v| v.position).collect();
    let uvs: Vec<Vec2> = vertices.iter().map(|v| v.uv).collect();
    let bone_names: Vec<String> = nodes.iter().map(|n| n.name.clone()).collect();

    let mut all_bone_indices: Vec<[u16; 4]> = Vec::with_capacity(weights.len());
    let mut all_bone_weights: Vec<[f32; 4]> = Vec::with_capacity(weights.len());
    let skin_bones: Vec<usize> = (0..nodes.len()).collect();
    for w in weights {
        match w {
            VertexWeight::VrmBdef4 { bones, weights, .. } => {
                let mut bi = [0u16; 4];
                for k in 0..4 {
                    let ni = (bones[k] - vrm_skeleton::VIRTUAL_BONE_COUNT as i32)
                        .clamp(0, nodes.len().saturating_sub(1) as i32)
                        as u16;
                    bi[k] = ni;
                }
                all_bone_indices.push(bi);
                all_bone_weights.push(*weights);
            }
            VertexWeight::Bdef1 { bone } => {
                let ni = (*bone - vrm_skeleton::VIRTUAL_BONE_COUNT as i32)
                    .clamp(0, nodes.len().saturating_sub(1) as i32) as u16;
                all_bone_indices.push([ni, 0, 0, 0]);
                all_bone_weights.push([1.0, 0.0, 0.0, 0.0]);
            }
            _ => {
                all_bone_indices.push([0; 4]);
                all_bone_weights.push([0.0; 4]);
            }
        }
    }

    // Collect every unique target node referenced by either static or dynamic cuts
    let mut target_nodes: HashSet<&str> = HashSet::new();
    for c in static_cuts {
        target_nodes.insert(c.target_node_name.as_str());
    }
    for (_, _, c) in dynamic_cuts {
        target_nodes.insert(c.target_node_name.as_str());
    }

    let mut tri_removed = vec![false; indices.len() / 3];
    // For dynamic cuts: map global triangle index -> dynamic cut index (last wins if overlapping)
    let mut tri_dynamic_group: Vec<Option<usize>> = vec![None; indices.len() / 3];
    let mut touched_any = false;

    for target_node in target_nodes {
        let mut node_blendshapes: Vec<(String, f32, Vec<(u32, Vec3)>)> = Vec::new();
        for mt in morph_targets {
            let suffix = format!(" [{}]", target_node);
            if !mt.name.ends_with(&suffix) {
                continue;
            }
            let mut deltas = Vec::new();
            for (lv, &dp) in mt.position_offsets.iter().enumerate() {
                if dp.length_squared() > 1e-12 {
                    deltas.push(((mt.vertex_offset + lv) as u32, dp));
                }
            }
            if !deltas.is_empty() {
                node_blendshapes.push((mt.source_name.clone(), mt.default_weight, deltas));
            }
        }

        let mut node_submesh_indices: Vec<u32> = Vec::new();
        let mut node_tri_to_global_tri: Vec<usize> = Vec::new();
        let mut max_slot = 0usize;
        for sm in submeshes.iter() {
            if sm.node_name == target_node {
                max_slot = max_slot.max(sm.material_slot + 1);
            }
        }
        let mut slot_ranges: Vec<(u32, u32)> = vec![(0, 0); max_slot.max(1)];
        for sm in submeshes.iter() {
            if sm.node_name != target_node || sm.index_count == 0 {
                continue;
            }
            let begin = node_submesh_indices.len() as u32;
            let start = sm.begin_index as usize;
            let end = (start + sm.index_count as usize).min(indices.len());
            let mut cursor = start;
            while cursor + 2 < end {
                node_submesh_indices.push(indices[cursor]);
                node_submesh_indices.push(indices[cursor + 1]);
                node_submesh_indices.push(indices[cursor + 2]);
                node_tri_to_global_tri.push(cursor / 3);
                cursor += 3;
            }
            let count = node_submesh_indices.len() as u32 - begin;
            if sm.material_slot < slot_ranges.len() {
                slot_ranges[sm.material_slot] = (begin, count);
            }
        }
        if node_submesh_indices.is_empty() {
            continue;
        }

        for spec in static_cuts
            .iter()
            .filter(|c| c.target_node_name == target_node)
        {
            let mask = evaluate_mesh_cut_triangle_mask(
                spec,
                &positions,
                &uvs,
                &node_submesh_indices,
                &slot_ranges,
                &node_blendshapes,
                &bone_names,
                &skin_bones,
                &all_bone_indices,
                &all_bone_weights,
                extracted_asset_paths,
            );
            for (local_ti, &cut) in mask.iter().enumerate() {
                if cut {
                    if let Some(&g_ti) = node_tri_to_global_tri.get(local_ti) {
                        if g_ti < tri_removed.len() {
                            tri_removed[g_ti] = true;
                            touched_any = true;
                        }
                    }
                }
            }
        }

        for (dyn_idx, (_, _, spec)) in dynamic_cuts.iter().enumerate() {
            if spec.target_node_name != target_node {
                continue;
            }
            let mask = evaluate_mesh_cut_triangle_mask(
                spec,
                &positions,
                &uvs,
                &node_submesh_indices,
                &slot_ranges,
                &node_blendshapes,
                &bone_names,
                &skin_bones,
                &all_bone_indices,
                &all_bone_weights,
                extracted_asset_paths,
            );
            for (local_ti, &cut) in mask.iter().enumerate() {
                if cut {
                    if let Some(&g_ti) = node_tri_to_global_tri.get(local_ti) {
                        if g_ti < tri_dynamic_group.len() && !tri_removed[g_ti] {
                            tri_dynamic_group[g_ti] = Some(dyn_idx);
                            touched_any = true;
                        }
                    }
                }
            }
        }
    }

    if !touched_any {
        return;
    }

    let mut new_indices = Vec::with_capacity(indices.len());
    let mut new_submeshes: Vec<SubMesh> = Vec::with_capacity(submeshes.len() + dynamic_cuts.len());

    for sm in submeshes.iter() {
        let start = sm.begin_index as usize;
        let end = (start + sm.index_count as usize).min(indices.len());
        let mut kept_tris: Vec<u32> = Vec::new();
        let mut split_buckets: HashMap<usize, Vec<u32>> = HashMap::new();
        let mut cursor = start;
        while cursor + 2 < end {
            let g_ti = cursor / 3;
            if !tri_removed.get(g_ti).copied().unwrap_or(false) {
                if let Some(dyn_idx) = tri_dynamic_group.get(g_ti).copied().flatten() {
                    let b = split_buckets.entry(dyn_idx).or_default();
                    b.push(indices[cursor]);
                    b.push(indices[cursor + 1]);
                    b.push(indices[cursor + 2]);
                } else {
                    kept_tris.push(indices[cursor]);
                    kept_tris.push(indices[cursor + 1]);
                    kept_tris.push(indices[cursor + 2]);
                }
            }
            cursor += 3;
        }
        let begin_kept = new_indices.len() as u32;
        new_indices.extend_from_slice(&kept_tris);
        new_submeshes.push(SubMesh::with_node_and_slot(
            begin_kept,
            kept_tris.len() as u32,
            sm.material_id,
            sm.node_name.clone(),
            sm.default_visible,
            sm.material_slot,
        ));
        let mut dyn_keys: Vec<usize> = split_buckets.keys().copied().collect();
        dyn_keys.sort_unstable();
        for dyn_idx in dyn_keys {
            if let Some(bucket) = split_buckets.get(&dyn_idx) {
                if bucket.is_empty() {
                    continue;
                }
                let (ref cut_tag, def_vis, _) = dynamic_cuts[dyn_idx];
                let begin_split = new_indices.len() as u32;
                new_indices.extend_from_slice(bucket);
                new_submeshes.push(SubMesh::with_node_and_slot(
                    begin_split,
                    bucket.len() as u32,
                    sm.material_id,
                    cut_tag.clone(),
                    sm.default_visible && def_vis,
                    sm.material_slot,
                ));
            }
        }
    }

    if !new_indices.is_empty() {
        *indices = new_indices;
        *submeshes = new_submeshes;
    }
}

fn remap_fbx_extensions_to_runtime_bones(
    mut ext: VrmExtensions,
    nodes: &[ParsedNode],
    basis: Mat4,
) -> VrmExtensions {
    let count = nodes.len();
    let remap = |i: usize| (i < count).then_some(i + vrm_skeleton::VIRTUAL_BONE_COUNT);

    // Collider offsets/tails/normals & spring joint params are passed in FBX node-local meters
    // (RH Y-Up). Transform them into runtime BoneSet space (12.5x MMD units, bone local frame).
    // Note: BoneManager::set_global_transform uses identity rest rotation for each bone,
    // so bone_world_transform_at_rest has pure translation (no rotation) — matching vrm_loader.rs
    // which pre-rotates collider offsets by `basis * node_to_world`!
    let world_vec = |node: usize, v: [f32; 3]| -> [f32; 3] {
        if node < count {
            basis
                .transform_vector3(nodes[node].node_to_world.transform_vector3(Vec3::from_array(v)))
                .to_array()
        } else {
            (basis.transform_vector3(Vec3::from_array(v))).to_array()
        }
    };

    if let Some(node) = ext.first_person.bone {
        ext.first_person.bone_offset = world_vec(node, ext.first_person.bone_offset);
        ext.first_person.bone = remap(node);
    }

    let mut valid_collider_remap: Vec<Option<usize>> = vec![None; ext.spring_bones.colliders.len()];
    let mut new_colliders = Vec::with_capacity(ext.spring_bones.colliders.len());
    for (ci, mut c) in ext.spring_bones.colliders.into_iter().enumerate() {
        let Some(runtime_node) = remap(c.node) else {
            continue;
        };
        let scale = (basis * nodes[c.node].node_to_world)
            .to_scale_rotation_translation()
            .0
            .abs()
            .max_element();
        let scale = if scale.is_finite() && scale > 1e-4 {
            scale
        } else {
            12.5
        };
        c.shape = match c.shape {
            super::vrm_extensions::ColliderShape::Sphere { offset, radius } => {
                super::vrm_extensions::ColliderShape::Sphere {
                    offset: world_vec(c.node, offset),
                    radius: (radius * scale).max(0.0),
                }
            }
            super::vrm_extensions::ColliderShape::Capsule {
                offset,
                tail,
                radius,
            } => super::vrm_extensions::ColliderShape::Capsule {
                offset: world_vec(c.node, offset),
                tail: world_vec(c.node, tail),
                radius: (radius * scale).max(0.0),
            },
            super::vrm_extensions::ColliderShape::Plane { offset, normal } => {
                super::vrm_extensions::ColliderShape::Plane {
                    offset: world_vec(c.node, offset),
                    normal: Vec3::from_array(world_vec(c.node, normal))
                        .normalize_or_zero()
                        .to_array(),
                }
            }
        };
        c.node = runtime_node;
        valid_collider_remap[ci] = Some(new_colliders.len());
        new_colliders.push(c);
    }
    ext.spring_bones.colliders = new_colliders;

    for group in &mut ext.spring_bones.collider_groups {
        group.colliders = group
            .colliders
            .iter()
            .filter_map(|&ci| valid_collider_remap.get(ci).and_then(|&x| x))
            .collect();
    }

    ext.spring_bones.springs.retain_mut(|spring| {
        spring.center = spring.center.and_then(remap);
        spring.joints.retain_mut(|joint| {
            let Some(runtime_node) = remap(joint.node) else {
                return false;
            };
            let scale = (basis * nodes[joint.node].node_to_world)
                .to_scale_rotation_translation()
                .0
                .abs()
                .max_element();
            let scale = if scale.is_finite() && scale > 1e-4 {
                scale
            } else {
                12.5
            };
            joint.node = runtime_node;
            joint.hit_radius = (joint.hit_radius * scale).max(0.0);
            joint.gravity_dir = basis
                .transform_vector3(Vec3::from_array(joint.gravity_dir))
                .normalize_or_zero()
                .to_array();
            joint.gravity_power *= 12.5;
            joint.stiffness *= 12.5;
            true
        });
        !spring.joints.is_empty()
    });

    ext.node_constraints.retain_mut(|c| {
        let orig_target = c.target;
        let Some(target) = remap(orig_target) else {
            return false;
        };
        c.target = target;
        match &mut c.kind {
            super::vrm_extensions::NodeConstraintKind::RollAxis { source, axis, .. } => {
                let Some(src) = remap(*source) else {
                    return false;
                };
                let world_axis =
                    Vec3::from_array(world_vec(orig_target, *axis)).normalize_or_zero();
                if world_axis.length_squared() <= 1e-6 {
                    return false;
                }
                *axis = world_axis.to_array();
                *source = src;
            }
            super::vrm_extensions::NodeConstraintKind::Roll { source, .. }
            | super::vrm_extensions::NodeConstraintKind::Aim { source, .. }
            | super::vrm_extensions::NodeConstraintKind::Rotation { source, .. } => {
                let Some(src) = remap(*source) else {
                    return false;
                };
                *source = src;
            }
        }
        true
    });

    ext
}

fn is_node_inactive(index: usize, nodes: &[ParsedNode], inactive: &HashSet<String>) -> bool {
    if inactive.is_empty() {
        return false;
    }
    let mut cur = Some(index);
    while let Some(i) = cur {
        if inactive.contains(&nodes[i].name) {
            return true;
        }
        cur = nodes[i].parent;
    }
    false
}

/// 根据左右上臂（或左右大腿）世界坐标 X 判断 FBX 在 RH Y-Up 下朝向 +Z 还是 -Z
fn detect_facing_basis(nodes: &[ParsedNode], humanoid: &HumanoidMapping) -> Mat4 {
    let find_x = |bone: &str| -> Option<f32> {
        humanoid
            .map
            .iter()
            .find(|(_, v)| v.as_str() == bone)
            .map(|(&idx, _)| nodes[idx].node_to_world.w_axis.x)
    };
    let lr_dx = find_x("leftUpperArm")
        .zip(find_x("rightUpperArm"))
        .or_else(|| find_x("leftUpperLeg").zip(find_x("rightUpperLeg")))
        .or_else(|| find_x("leftShoulder").zip(find_x("rightShoulder")));
    if let Some((lx, rx)) = lr_dx {
        if lx < rx {
            // 面向 -Z（与 VRM 0.x 一致）：绕 Y 旋转 180 度
            return Mat4::from_scale(Vec3::new(-12.5, 12.5, -12.5));
        }
    }
    // 面向 +Z（标准 Unity/Blender/VRM 1.0）
    Mat4::from_scale(Vec3::splat(12.5))
}

fn build_skeleton(nodes: &[ParsedNode], humanoid: &HumanoidMapping, basis: Mat4) -> BoneSet {
    let hips = humanoid
        .map
        .iter()
        .find(|(_, n)| *n == "hips")
        .map(|(&i, _)| i);
    let hips_pos = hips
        .map(|i| basis.transform_point3(nodes[i].node_to_world.w_axis.truncate()))
        .unwrap_or(Vec3::ZERO);

    let mut bone_set = BoneSet::new();
    vrm_skeleton::inject_virtual_bones(&mut bone_set, hips_pos);

    let mut used_names = HashSet::from([
        "全ての親".to_string(),
        "センター".to_string(),
        "グルーブ".to_string(),
    ]);
    for v in humanoid.map.values() {
        used_names.insert(bone_mapping::vrm_to_mmd_bone_name(v).to_string());
    }

    for node in nodes {
        let i = node.index;
        let mut name = humanoid
            .map
            .get(&i)
            .map(|n| bone_mapping::vrm_to_mmd_bone_name(n).to_string())
            .unwrap_or_else(|| {
                if node.name.is_empty() {
                    format!("node_{}", i)
                } else {
                    node.name.clone()
                }
            });
        if !humanoid.map.contains_key(&i) && !used_names.insert(name.clone()) {
            name = format!("{}#{}", name, i);
            used_names.insert(name.clone());
        }

        let mut bone = BoneLink::new(name);
        bone.initial_position = basis.transform_point3(node.node_to_world.w_axis.truncate());
        bone.parent_index = if Some(i) == hips {
            2
        } else {
            node.parent
                .map(|p| (p + vrm_skeleton::VIRTUAL_BONE_COUNT) as i32)
                .unwrap_or(0)
        };
        let mut depth = 3;
        let mut cur = i;
        while let Some(parent) = nodes[cur].parent {
            depth += 1;
            cur = parent;
            if depth > nodes.len() + 4 {
                break;
            }
        }
        bone.transform_level = depth as i32;
        bone.flags = BoneFlags::ROTATABLE | BoneFlags::MOVABLE;
        bone_set.add_bone(bone);
    }

    vrm_skeleton::inject_ik_bones(&mut bone_set);
    bone_set.build_hierarchy();
    bone_set
}

fn build_humanoid_mapping(
    nodes: &[ParsedNode],
    overrides: &HashMap<String, String>,
) -> HumanoidMapping {
    let mut map: HashMap<usize, String> = HashMap::new();
    let mut assigned_roles: HashSet<String> = HashSet::new();

    // 1. 显式覆盖优先（如 Unity `.fbx.meta` 的 `humanDescription.human`）
    if !overrides.is_empty() {
        for node in nodes {
            if let Some(role) = overrides.get(&node.name) {
                let canonical = normalize_unity_human_name(role);
                if assigned_roles.insert(canonical.clone()) {
                    map.insert(node.index, canonical);
                }
            }
        }
        // Only return early if explicit overrides provided a full humanoid rig (e.g. `.fbx.meta`
        // `humanDescription`); partial overrides like VRCAvatarDescriptor `LeftEye`/`RightEye`
        // should fall through so the heuristic fills in the remaining body bones.
        if map.len() >= 15 {
            return HumanoidMapping { map };
        }
    }

    // 2. 启发式映射（优先选择带 has_bone 标记的骨骼节点，再兜底普通非网格节点）
    for pass in 0..2 {
        for node in nodes {
            if node.is_root || node.mesh_index.is_some() {
                continue;
            }
            if pass == 0 && !node.has_bone {
                continue;
            }
            if map.contains_key(&node.index) {
                continue;
            }
            if let Some(role) = infer_humanoid_bone_role(&node.name) {
                if assigned_roles.insert(role.to_string()) {
                    map.insert(node.index, role.to_string());
                }
            }
        }
    }

    HumanoidMapping { map }
}

/// 将 Unity `humanDescription` 名称（如 `"Left Thumb Proximal"`、`"LeftUpperArm"`）规范化为 VRM 1.0 键名
pub(crate) fn normalize_unity_human_name(name: &str) -> String {
    let compact: String = name
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '_' && *c != '-')
        .collect::<String>()
        .to_ascii_lowercase();
    match compact.as_str() {
        "hips" => "hips",
        "spine" => "spine",
        "chest" => "chest",
        "upperchest" => "upperChest",
        "neck" => "neck",
        "head" => "head",
        "lefteye" => "leftEye",
        "righteye" => "rightEye",
        "jaw" => "jaw",
        "leftshoulder" => "leftShoulder",
        "rightshoulder" => "rightShoulder",
        "leftupperarm" => "leftUpperArm",
        "rightupperarm" => "rightUpperArm",
        "leftlowerarm" => "leftLowerArm",
        "rightlowerarm" => "rightLowerArm",
        "lefthand" => "leftHand",
        "righthand" => "rightHand",
        "leftupperleg" => "leftUpperLeg",
        "rightupperleg" => "rightUpperLeg",
        "leftlowerleg" => "leftLowerLeg",
        "rightlowerleg" => "rightLowerLeg",
        "leftfoot" => "leftFoot",
        "rightfoot" => "rightFoot",
        "lefttoes" => "leftToes",
        "righttoes" => "rightToes",
        // Unity Humanoid / VRM0 拇指（Proximal/Intermediate/Distal）→ VRM1（Metacarpal/Proximal/Distal）
        "leftthumbproximal" | "leftthumbmetacarpal" => "leftThumbMetacarpal",
        "leftthumbintermediate" => "leftThumbProximal",
        "leftthumbdistal" => "leftThumbDistal",
        "rightthumbproximal" | "rightthumbmetacarpal" => "rightThumbMetacarpal",
        "rightthumbintermediate" => "rightThumbProximal",
        "rightthumbdistal" => "rightThumbDistal",
        "leftindexproximal" => "leftIndexProximal",
        "leftindexintermediate" => "leftIndexIntermediate",
        "leftindexdistal" => "leftIndexDistal",
        "leftmiddleproximal" => "leftMiddleProximal",
        "leftmiddleintermediate" => "leftMiddleIntermediate",
        "leftmiddledistal" => "leftMiddleDistal",
        "leftringproximal" => "leftRingProximal",
        "leftringintermediate" => "leftRingIntermediate",
        "leftringdistal" => "leftRingDistal",
        "leftlittleproximal" => "leftLittleProximal",
        "leftlittleintermediate" => "leftLittleIntermediate",
        "leftlittledistal" => "leftLittleDistal",
        "rightindexproximal" => "rightIndexProximal",
        "rightindexintermediate" => "rightIndexIntermediate",
        "rightindexdistal" => "rightIndexDistal",
        "rightmiddleproximal" => "rightMiddleProximal",
        "rightmiddleintermediate" => "rightMiddleIntermediate",
        "rightmiddledistal" => "rightMiddleDistal",
        "rightringproximal" => "rightRingProximal",
        "rightringintermediate" => "rightRingIntermediate",
        "rightringdistal" => "rightRingDistal",
        "rightlittleproximal" => "rightLittleProximal",
        "rightlittleintermediate" => "rightLittleIntermediate",
        "rightlittledistal" => "rightLittleDistal",
        _ => return name.to_string(),
    }
    .to_string()
}

/// 启发式人形骨骼识别（支持 Unity/VRChat、Mixamo、Unreal Mannequin、MMD 日文骨名）
pub(crate) fn infer_humanoid_bone_role(raw_name: &str) -> Option<&'static str> {
    let trimmed = raw_name.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. 直接匹配 MMD 日文标准骨名
    if let Some(vrm) = bone_mapping::mmd_to_vrm_bone_name(trimmed) {
        if trimmed != "センター" {
            return Some(vrm);
        }
    }

    // 2. 去掉常见前缀（mixamorig:, ValveBiped., Bip01_, J_Bip_）
    let mut s = trimmed;
    for prefix in [
        "mixamorig:",
        "mixamorig_",
        "ValveBiped.Bip01_",
        "ValveBiped.",
        "Bip01_",
        "Bip001_",
        "J_Bip_C_",
        "J_Bip_L_",
        "J_Bip_R_",
        "J_Adj_L_",
        "J_Adj_R_",
        "DEF-",
        "ORG-",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            if prefix.contains("_L_") {
                return infer_sided_role(rest, true);
            } else if prefix.contains("_R_") {
                return infer_sided_role(rest, false);
            }
            s = rest;
            break;
        }
    }

    // 排除明显的辅助骨 / 物理骨 / 扭转骨 / 末端骨（按词边界分词，避免误伤 forearm 中的 ear）
    let lower = s.to_ascii_lowercase();
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();
    for tok in &tokens {
        if matches!(
            *tok,
            "twist" | "roll" | "helper" | "dummy" | "end" | "nub" | "collider"
                | "c1" | "c2" | "breast" | "boob" | "bust" | "butt" | "skirt"
                | "hair" | "ear" | "ears" | "tail" | "ribbon" | "apron" | "tie"
                | "cheek" | "ik" | "target" | "pole" | "phys" | "physbone"
        ) {
            return None;
        }
    }
    if lower.contains("twist") || lower.contains("collider") || lower.contains("physbone") {
        return None;
    }

    // 3. 检测左右侧（前缀 Left/Right 或后缀 _L/_R/.L/.R/-L/-R）
    let (side, core) = split_side(&lower);
    if let Some(is_left) = side {
        return infer_sided_role(core, is_left);
    }

    // 4. 中轴骨骼
    let compact: String = lower
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    match compact.as_str() {
        "hips" | "pelvis" | "hip" => Some("hips"),
        "spine" | "spine01" | "spine1" => Some("spine"),
        "chest" | "spine02" | "spine2" => Some("chest"),
        "upperchest" | "spine03" | "spine3" => Some("upperChest"),
        "neck" | "neck01" | "neck1" => Some("neck"),
        "head" => Some("head"),
        "jaw" => Some("jaw"),
        _ => None,
    }
}

fn split_side(lower: &str) -> (Option<bool>, &str) {
    if let Some(rest) = lower.strip_prefix("left") {
        return (Some(true), rest.trim_start_matches(['_', '.', '-', ' ']));
    }
    if let Some(rest) = lower.strip_prefix("right") {
        return (Some(false), rest.trim_start_matches(['_', '.', '-', ' ']));
    }
    if let Some(rest) = lower.strip_prefix("l_").or_else(|| lower.strip_prefix("l.")) {
        return (Some(true), rest);
    }
    if let Some(rest) = lower.strip_prefix("r_").or_else(|| lower.strip_prefix("r.")) {
        return (Some(false), rest);
    }
    for suf in ["_l", ".l", "-l", " l", "_left", ".left", "-left"] {
        if let Some(rest) = lower.strip_suffix(suf) {
            return (Some(true), rest);
        }
    }
    for suf in ["_r", ".r", "-r", " r", "_right", ".right", "-right"] {
        if let Some(rest) = lower.strip_suffix(suf) {
            return (Some(false), rest);
        }
    }
    (None, lower)
}

fn infer_sided_role(core: &str, left: bool) -> Option<&'static str> {
    let c: String = core
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .map(|ch| ch.to_ascii_lowercase())
        .collect();
    match (left, c.as_str()) {
        (true, "shoulder" | "clavicle") => Some("leftShoulder"),
        (false, "shoulder" | "clavicle") => Some("rightShoulder"),
        (true, "upperarm" | "arm" | "uparm") => Some("leftUpperArm"),
        (false, "upperarm" | "arm" | "uparm") => Some("rightUpperArm"),
        (true, "lowerarm" | "forearm" | "elbow") => Some("leftLowerArm"),
        (false, "lowerarm" | "forearm" | "elbow") => Some("rightLowerArm"),
        (true, "hand" | "wrist") => Some("leftHand"),
        (false, "hand" | "wrist") => Some("rightHand"),
        (true, "upperleg" | "upleg" | "thigh" | "leg") => Some("leftUpperLeg"),
        (false, "upperleg" | "upleg" | "thigh" | "leg") => Some("rightUpperLeg"),
        (true, "lowerleg" | "shin" | "calf" | "knee") => Some("leftLowerLeg"),
        (false, "lowerleg" | "shin" | "calf" | "knee") => Some("rightLowerLeg"),
        (true, "foot" | "ankle") => Some("leftFoot"),
        (false, "foot" | "ankle") => Some("rightFoot"),
        (true, "toe" | "toes" | "toebase" | "ball") => Some("leftToes"),
        (false, "toe" | "toes" | "toebase" | "ball") => Some("rightToes"),
        (true, "eye" | "faceeye") => Some("leftEye"),
        (false, "eye" | "faceeye") => Some("rightEye"),

        // 手指（支持 Unity Proximal/Intermediate/Distal、Mixamo Hand*1/2/3、UE/VRoid *1/2/3）
        (true, "thumbproximal" | "thumbmetacarpal" | "handthumb1" | "thumb1" | "thumb01" | "thumb0") => Some("leftThumbMetacarpal"),
        (true, "thumbintermediate" | "handthumb2" | "thumb2" | "thumb02") => Some("leftThumbProximal"),
        (true, "thumbdistal" | "handthumb3" | "thumb3" | "thumb03") => Some("leftThumbDistal"),
        (false, "thumbproximal" | "thumbmetacarpal" | "handthumb1" | "thumb1" | "thumb01" | "thumb0") => Some("rightThumbMetacarpal"),
        (false, "thumbintermediate" | "handthumb2" | "thumb2" | "thumb02") => Some("rightThumbProximal"),
        (false, "thumbdistal" | "handthumb3" | "thumb3" | "thumb03") => Some("rightThumbDistal"),

        (true, "indexproximal" | "handindex1" | "index1" | "index01") => Some("leftIndexProximal"),
        (true, "indexintermediate" | "handindex2" | "index2" | "index02") => Some("leftIndexIntermediate"),
        (true, "indexdistal" | "handindex3" | "index3" | "index03") => Some("leftIndexDistal"),
        (false, "indexproximal" | "handindex1" | "index1" | "index01") => Some("rightIndexProximal"),
        (false, "indexintermediate" | "handindex2" | "index2" | "index02") => Some("rightIndexIntermediate"),
        (false, "indexdistal" | "handindex3" | "index3" | "index03") => Some("rightIndexDistal"),

        (true, "middleproximal" | "handmiddle1" | "middle1" | "middle01") => Some("leftMiddleProximal"),
        (true, "middleintermediate" | "handmiddle2" | "middle2" | "middle02") => Some("leftMiddleIntermediate"),
        (true, "middledistal" | "handmiddle3" | "middle3" | "middle03") => Some("leftMiddleDistal"),
        (false, "middleproximal" | "handmiddle1" | "middle1" | "middle01") => Some("rightMiddleProximal"),
        (false, "middleintermediate" | "handmiddle2" | "middle2" | "middle02") => Some("rightMiddleIntermediate"),
        (false, "middledistal" | "handmiddle3" | "middle3" | "middle03") => Some("rightMiddleDistal"),

        (true, "ringproximal" | "handring1" | "ring1" | "ring01") => Some("leftRingProximal"),
        (true, "ringintermediate" | "handring2" | "ring2" | "ring02") => Some("leftRingIntermediate"),
        (true, "ringdistal" | "handring3" | "ring3" | "ring03") => Some("leftRingDistal"),
        (false, "ringproximal" | "handring1" | "ring1" | "ring01") => Some("rightRingProximal"),
        (false, "ringintermediate" | "handring2" | "ring2" | "ring02") => Some("rightRingIntermediate"),
        (false, "ringdistal" | "handring3" | "ring3" | "ring03") => Some("rightRingDistal"),

        (true, "littleproximal" | "pinkyproximal" | "handpinky1" | "pinky1" | "pinky01" | "little1" | "little01") => Some("leftLittleProximal"),
        (true, "littleintermediate" | "pinkyintermediate" | "handpinky2" | "pinky2" | "pinky02" | "little2" | "little02") => Some("leftLittleIntermediate"),
        (true, "littledistal" | "pinkydistal" | "handpinky3" | "pinky3" | "pinky03" | "little3" | "little03") => Some("leftLittleDistal"),
        (false, "littleproximal" | "pinkyproximal" | "handpinky1" | "pinky1" | "pinky01" | "little1" | "little01") => Some("rightLittleProximal"),
        (false, "littleintermediate" | "pinkyintermediate" | "handpinky2" | "pinky2" | "pinky02" | "little2" | "little02") => Some("rightLittleIntermediate"),
        (false, "littledistal" | "pinkydistal" | "handpinky3" | "pinky3" | "pinky03" | "little3" | "little03") => Some("rightLittleDistal"),

        _ => None,
    }
}

fn push_fbx_material(
    info: &UfbxMaterialInfo,
    fbx_tex_indices: &[i32],
    sibling_images: &[(String, String)],
    texture_paths: &mut Vec<String>,
    materials: &mut Vec<MmdMaterial>,
    render_states: &mut Vec<i32>,
    toon_materials: &mut Vec<ToonMaterialParams>,
) -> i32 {
    let mat_name = info.name.as_string();
    let mut base_tex_idx = if info.base_tex_index >= 0 {
        fbx_tex_indices
            .get(info.base_tex_index as usize)
            .copied()
            .unwrap_or(-1)
    } else {
        -1
    };

    let mut normal_tex_path = if info.normal_tex_index >= 0 {
        fbx_tex_indices
            .get(info.normal_tex_index as usize)
            .and_then(|&idx| (idx >= 0).then(|| texture_paths[idx as usize].clone()))
            .unwrap_or_default()
    } else {
        String::new()
    };

    let mut emission_tex_path = if info.emission_tex_index >= 0 {
        fbx_tex_indices
            .get(info.emission_tex_index as usize)
            .and_then(|&idx| (idx >= 0).then(|| texture_paths[idx as usize].clone()))
            .unwrap_or_default()
    } else {
        String::new()
    };

    // 独立 FBX 无内嵌/引用贴图时，按材质名在同级及 PNG/Texture(s) 目录自动兜底匹配
    if base_tex_idx < 0 && !mat_name.is_empty() {
        if let Some(found) = find_fallback_texture(sibling_images, &mat_name, TextureRole::Base) {
            base_tex_idx = intern_texture_path(texture_paths, found);
        }
    }
    if normal_tex_path.is_empty() && !mat_name.is_empty() {
        if let Some(found) = find_fallback_texture(sibling_images, &mat_name, TextureRole::Normal) {
            normal_tex_path = found;
        }
    }
    if emission_tex_path.is_empty() && !mat_name.is_empty() {
        if let Some(found) = find_fallback_texture(sibling_images, &mat_name, TextureRole::Emission) {
            emission_tex_path = found;
        }
    }

    let is_blend = info.opacity < 0.999;
    let alpha_mode = if is_blend { 3 } else { 1 };
    let z_write = !is_blend;
    let render_queue = if is_blend { 3000 } else { 2000 };
    render_states.extend_from_slice(&[alpha_mode, i32::from(z_write), render_queue, 0]);

    let double_sided = true;
    let draw_flags: u8 = if double_sided { 0x01 } else { 0x00 };

    let diffuse = Vec4::new(
        info.base_color[0].clamp(0.0, 1.0),
        info.base_color[1].clamp(0.0, 1.0),
        info.base_color[2].clamp(0.0, 1.0),
        info.opacity.clamp(0.0, 1.0),
    );
    let diffuse = if base_tex_idx >= 0
        && diffuse.x < 0.01
        && diffuse.y < 0.01
        && diffuse.z < 0.01
    {
        Vec4::new(1.0, 1.0, 1.0, diffuse.w)
    } else {
        diffuse
    };

    let idx = materials.len() as i32;
    materials.push(MmdMaterial {
        name: mat_name.clone(),
        diffuse,
        specular: Vec3::from_array(info.specular_color),
        specular_strength: if info.specular_factor > 0.01 {
            ((1.0 - info.roughness.clamp(0.05, 1.0)) * 64.0).max(8.0)
        } else {
            0.0
        },
        ambient: Vec3::new(diffuse.x * 0.4, diffuse.y * 0.4, diffuse.z * 0.4),
        edge_color: Vec4::ZERO,
        edge_scale: 0.0,
        texture_index: base_tex_idx,
        environment_index: -1,
        environment_blend_mode: 0,
        toon_index: -1,
        draw_flags,
    });

    let mut tp = ToonMaterialParams::default();
    tp.name = mat_name;
    tp.shader_family = "fbx".to_string();
    tp.alpha_mode = alpha_mode;
    tp.z_write = z_write;
    tp.render_queue = render_queue;
    tp.double_sided = double_sided;
    tp.normal_tex = normal_tex_path;
    tp.normal_scale = 0.75;
    tp.emission_tex = emission_tex_path;
    if !tp.emission_tex.is_empty() && info.emission_factor <= 0.001 {
        tp.emission_color = [0.2, 0.2, 0.2];
        tp.emission_strength = 1.0;
    } else {
        tp.emission_color = [
            info.emission_color[0].clamp(0.0, 4.0),
            info.emission_color[1].clamp(0.0, 4.0),
            info.emission_color[2].clamp(0.0, 4.0),
        ];
        tp.emission_strength = info.emission_factor.clamp(0.0, 4.0);
    }
    tp.use_shadow_2nd = true;
    tp.shadow_color = [0.90, 0.82, 0.83];
    tp.shadow_border = 0.42;
    tp.shadow_blur = 0.16;
    tp.shadow_2nd_color = [0.83, 0.74, 0.77];
    tp.shadow_2nd_border = 0.26;
    tp.shadow_2nd_blur = 0.14;
    tp.use_rim = true;
    tp.rim_color = [0.92, 0.84, 0.82];
    tp.rim_border = 0.66;
    tp.rim_blur = 0.52;
    tp.rim_fresnel_power = 2.8;
    tp.rim_strength = 0.16;
    toon_materials.push(tp);
    idx
}

/// 结合 `VRCAvatarDescriptor` 的精确 viseme/blink 索引和启发式规则构建 VRM 表情映射
fn build_vrc_expressions_with_hints(
    nodes: &[ParsedNode],
    targets: &[MorphTargetData],
    hints: &VrcAvatarHints,
) -> VrmExpressions {
    let mut exprs = infer_vrc_expressions(targets);

    // 1. VRCAvatarDescriptor VisemeBlendShapes (index 10=aa, 11=E, 12=ih, 13=oh, 14=ou)
    let viseme_slots: &[(usize, &str)] = &[(10, "aa"), (11, "ee"), (12, "ih"), (13, "oh"), (14, "ou")];
    for &(slot, expr_key) in viseme_slots {
        let Some(bs_name) = hints.viseme_names.get(slot).map(|s| s.trim()).filter(|s| !s.is_empty()) else {
            continue;
        };
        let found = targets.iter().enumerate().find(|(_, t)| {
            let mesh_ok = hints
                .viseme_mesh
                .as_deref()
                .map(|m| nodes.get(t.node).map(|n| n.name == m).unwrap_or(false))
                .unwrap_or(true);
            mesh_ok && t.source_name.trim().eq_ignore_ascii_case(bs_name)
        });
        if let Some((idx, _)) = found {
            let mut clip = VrmExpressionClip::default();
            clip.morph_target_binds.push((idx, 1.0));
            exprs.map.insert(expr_key.to_string(), clip);
        }
    }

    // 2. VRCAvatarDescriptor eyelidsBlendshapes[0] (blink)
    if let Some(blink_bs_idx) = hints.blink_blendshape_index {
        let found = targets.iter().enumerate().find(|(_, t)| {
            let mesh_ok = hints
                .eyelids_mesh
                .as_deref()
                .or(hints.viseme_mesh.as_deref())
                .map(|m| nodes.get(t.node).map(|n| n.name == m).unwrap_or(false))
                .unwrap_or(true);
            mesh_ok && t.target == blink_bs_idx
        });
        if let Some((idx, _)) = found {
            let mut clip = VrmExpressionClip::default();
            clip.morph_target_binds.push((idx, 1.0));
            exprs.map.insert("blink".to_string(), clip);
        }
    }

    exprs
}

/// 为独立 FBX 自动绑定 VRChat 常见口型/眨眼形态键（vrc.v_* / vrc.blink / eye_close）
fn infer_vrc_expressions(targets: &[MorphTargetData]) -> VrmExpressions {
    let mut map: HashMap<String, VrmExpressionClip> = HashMap::new();
    let rules: &[(&str, &[&str])] = &[
        ("blink", &["vrc.blink", "vrc.blink (3.0)", "blink", "eye_close", "まばたき"]),
        ("blinkleft", &["eye_close_l", "wink_l", "blink_l", "ウィンク"]),
        ("blinkright", &["eye_close_r", "wink_r", "blink_r", "ウィンク右"]),
        ("aa", &["vrc.v_aa", "a", "aa", "あ"]),
        ("ih", &["vrc.v_ih", "i", "ih", "い"]),
        ("ou", &["vrc.v_ou", "u", "ou", "う"]),
        ("ee", &["vrc.v_e", "vrc.v_ee", "e", "ee", "え"]),
        ("oh", &["vrc.v_oh", "o", "oh", "お"]),
    ];
    for &(expr_key, candidates) in rules {
        'cand: for &cand in candidates {
            for (idx, t) in targets.iter().enumerate() {
                if t.source_name.trim().eq_ignore_ascii_case(cand) {
                    let mut clip = VrmExpressionClip::default();
                    clip.morph_target_binds.push((idx, 1.0));
                    map.insert(expr_key.to_string(), clip);
                    break 'cand;
                }
            }
        }
    }
    VrmExpressions { map }
}

fn prepare_cache_dir(path: &Path) -> Result<PathBuf> {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    path.canonicalize()
        .unwrap_or_else(|_| path.to_path_buf())
        .hash(&mut hasher);
    if let Ok(m) = path.metadata() {
        m.len().hash(&mut hasher);
        m.modified().ok().hash(&mut hasher);
    }
    let dir = std::env::temp_dir()
        .join("pz_mmd-fbx-textures-v1")
        .join(format!("{:016x}", hasher.finish()));
    std::fs::create_dir_all(&dir).map_err(|e| MmdError::FbxParse(e.to_string()))?;
    Ok(dir)
}

fn extract_fbx_textures(
    scene: &BridgeScene,
    model_dir: &Path,
    cache_dir: &Path,
) -> (Vec<String>, Vec<i32>) {
    let tex_count = unsafe { ufbx_bridge_texture_count(scene.ptr) };
    let mut paths: Vec<String> = Vec::new();
    let mut index_map = vec![-1i32; tex_count];

    for ti in 0..tex_count {
        let mut info = unsafe { std::mem::zeroed::<UfbxTextureInfo>() };
        if unsafe { ufbx_bridge_get_texture(scene.ptr, ti, &mut info) } == 0 {
            continue;
        }
        // 1. 内嵌贴图数据优先写入临时缓存
        if !info.content_data.is_null() && info.content_size > 0 {
            let bytes = unsafe { std::slice::from_raw_parts(info.content_data, info.content_size) };
            let orig = info.relative_filename.as_string();
            let ext = Path::new(&orig)
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("png");
            let out_path = cache_dir.join(format!("fbx_tex_{}.{}", ti, ext));
            if !out_path.is_file() {
                if let Err(e) = std::fs::write(&out_path, bytes) {
                    log::warn!("FBX 内嵌贴图写入失败 {}: {}", out_path.display(), e);
                    continue;
                }
            }
            index_map[ti] = intern_texture_path(&mut paths, normalize_path(&out_path));
            continue;
        }

        // 2. 外部相对/绝对贴图路径
        let rel = info.relative_filename.as_string();
        let abs = info.filename.as_string();
        let resolved = resolve_external_texture(model_dir, &rel, &abs);
        if let Some(p) = resolved {
            index_map[ti] = intern_texture_path(&mut paths, normalize_path(&p));
        }
    }

    (paths, index_map)
}

fn resolve_external_texture(model_dir: &Path, rel: &str, abs: &str) -> Option<PathBuf> {
    if !rel.is_empty() {
        let cleaned = rel.replace('\\', "/");
        let candidate = model_dir.join(&cleaned);
        if candidate.is_file() {
            return Some(candidate);
        }
        if let Some(fname) = Path::new(&cleaned).file_name() {
            for sub in ["", "PNG", "Texture", "Textures", "tex", "../PNG", "../Textures"] {
                let p = if sub.is_empty() {
                    model_dir.join(fname)
                } else {
                    model_dir.join(sub).join(fname)
                };
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    if !abs.is_empty() {
        let p = PathBuf::from(abs);
        if p.is_file() {
            return Some(p);
        }
        if let Some(fname) = p.file_name() {
            let local = model_dir.join(fname);
            if local.is_file() {
                return Some(local);
            }
        }
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TextureRole {
    Base,
    Normal,
    Emission,
}

fn scan_sibling_images(model_dir: &Path) -> Vec<(String, String)> {
    let mut found = Vec::new();
    let mut dirs = vec![model_dir.to_path_buf()];
    for sub in [
        "PNG",
        "PNG/Normal",
        "PNG/Mask",
        "Texture",
        "Texture/Normal",
        "Texture/Mask",
        "Textures",
        "Textures/Normal",
        "Textures/Mask",
        "tex",
        "../PNG",
        "../PNG/Normal",
        "../PNG/Mask",
        "../Texture",
        "../Textures",
    ] {
        let d = model_dir.join(sub);
        if d.is_dir() {
            dirs.push(d);
        }
    }
    let mut seen = HashSet::new();
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let Some(ext) = p.extension().and_then(|e| e.to_str()) else {
                continue;
            };
            if !matches!(
                ext.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "tga" | "bmp" | "dds"
            ) {
                continue;
            }
            let norm = normalize_path(&p);
            if !seen.insert(norm.clone()) {
                continue;
            }
            let stem = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if !stem.is_empty() {
                found.push((stem, norm));
            }
        }
    }
    found
}

fn find_fallback_texture(
    images: &[(String, String)],
    mat_name: &str,
    role: TextureRole,
) -> Option<String> {
    let base = mat_name
        .trim()
        .to_ascii_lowercase()
        .trim_end_matches(".mat")
        .to_string();
    let stripped = base
        .strip_suffix("_mat")
        .or_else(|| base.strip_suffix("_mtoon"))
        .or_else(|| base.strip_suffix("_liltoon"))
        .unwrap_or(&base);

    match role {
        TextureRole::Base => {
            for target in [
                base.as_str(),
                stripped,
                &format!("{}_base", stripped),
                &format!("{}_albedo", stripped),
                &format!("{}_diffuse", stripped),
                &format!("{}_col", stripped),
                &format!("{}_color", stripped),
            ] {
                if let Some((_, p)) = images.iter().find(|(stem, _)| stem == target) {
                    return Some(p.clone());
                }
            }
            None
        }
        TextureRole::Normal => {
            for target in [
                format!("{}_normal", stripped),
                format!("{}_nrm", stripped),
                format!("{}_bump", stripped),
            ] {
                if let Some((_, p)) = images.iter().find(|(stem, _)| stem == &target) {
                    return Some(p.clone());
                }
            }
            None
        }
        TextureRole::Emission => {
            for target in [
                format!("{}_emi", stripped),
                format!("{}_emission", stripped),
                format!("{}_emissive", stripped),
            ] {
                if let Some((_, p)) = images.iter().find(|(stem, _)| stem == &target) {
                    return Some(p.clone());
                }
            }
            None
        }
    }
}

fn intern_texture_path(paths: &mut Vec<String>, path: String) -> i32 {
    if let Some(pos) = paths.iter().position(|p| p == &path) {
        return pos as i32;
    }
    let idx = paths.len() as i32;
    paths.push(path);
    idx
}

fn normalize_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heuristic_humanoid_maps_vrchat_and_rejects_twist_bones() {
        assert_eq!(infer_humanoid_bone_role("Hips"), Some("hips"));
        assert_eq!(infer_humanoid_bone_role("UpperArm_L"), Some("leftUpperArm"));
        assert_eq!(infer_humanoid_bone_role("LowerArm_R"), Some("rightLowerArm"));
        assert_eq!(infer_humanoid_bone_role("ThumbProximal_L"), Some("leftThumbMetacarpal"));
        assert_eq!(infer_humanoid_bone_role("ThumbIntermediate_L"), Some("leftThumbProximal"));
        assert_eq!(infer_humanoid_bone_role("ThumbDistal_L"), Some("leftThumbDistal"));
        assert_eq!(infer_humanoid_bone_role("mixamorig:LeftForeArm"), Some("leftLowerArm"));
        assert_eq!(infer_humanoid_bone_role("thigh_r"), Some("rightUpperLeg"));
        assert_eq!(infer_humanoid_bone_role("左腕"), Some("leftUpperArm"));
        // Twist / physics helper bones must NOT steal humanoid slots
        assert_eq!(infer_humanoid_bone_role("UpperArm_twist_L"), None);
        assert_eq!(infer_humanoid_bone_role("LowerArm_twist_R"), None);
        assert_eq!(infer_humanoid_bone_role("Breast_L"), None);
        assert_eq!(infer_humanoid_bone_role("Chest_C1"), None);
    }
}
