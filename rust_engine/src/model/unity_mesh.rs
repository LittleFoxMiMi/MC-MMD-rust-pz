//! Streaming parser for Unity YAML `!u!43 Mesh` (`.asset`) files.
//!
//! VRoid / UniVRM / VRM Converter for VRChat `.unitypackage` archives commonly
//! serialize character geometry directly as Unity YAML `Mesh` `.asset` files
//! (often 10–40 MB / 500k+ lines due to BlendShape vertex lists and hex buffers)
//! rather than `.fbx`. Parsing line-by-line avoids constructing a massive YAML DOM
//! while converting Unity left-handed (`+X right, +Y up, +Z forward`) vertices,
//! normals, triangle winding, bind poses, and BlendShape deltas into our canonical
//! right-handed Y-Up (`+X left, +Y up, +Z forward`) frame.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use glam::Mat4;

use crate::{MmdError, Result};

#[derive(Clone, Debug)]
pub(crate) struct UnityMeshSubMesh {
    pub first_index: u32,
    pub index_count: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct UnityMeshBlendShape {
    pub name: String,
    /// `(vertex_index, rh_position_delta, rh_normal_delta)`
    pub deltas: Vec<(u32, [f32; 3], [f32; 3])>,
}

#[derive(Clone, Debug)]
pub(crate) struct UnityYamlMesh {
    #[allow(dead_code)]
    pub name: String,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub bone_indices: Vec<[u16; 4]>,
    pub bone_weights: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
    pub submeshes: Vec<UnityMeshSubMesh>,
    /// Bind poses converted from Unity LH (`bone.worldToLocal * mesh.localToWorld`) to RH (`S * M * S`).
    pub bind_poses: Vec<Mat4>,
    pub blendshapes: Vec<UnityMeshBlendShape>,
}

#[derive(Clone, Copy, Debug, Default)]
struct RawSubMesh {
    first_byte: usize,
    index_count: usize,
    topology: i32,
    base_vertex: u32,
}

#[derive(Clone, Copy, Debug, Default)]
struct RawShapeVertex {
    vertex: [f32; 3],
    normal: [f32; 3],
    index: u32,
}

#[derive(Clone, Copy, Debug, Default)]
struct RawShapeFrame {
    first_vertex: usize,
    vertex_count: usize,
    has_normals: bool,
}

#[derive(Clone, Debug, Default)]
struct RawShapeChannel {
    name: String,
    frame_index: usize,
    frame_count: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct RawChannel {
    stream: u8,
    offset: u16,
    format: u8,
    dimension: u8,
}

#[derive(Clone, Copy, Debug, Default)]
struct RawSkinWeight {
    weights: [f32; 4],
    indices: [u16; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Section {
    Root,
    SubMeshes,
    ShapesVertices,
    ShapesFrames,
    ShapesChannels,
    ShapesOther,
    BindPose,
    IndexBufferHex,
    Skin,
    VertexData,
    VertexChannels,
    VertexDataHex,
    Skip,
}

/// Parse a Unity YAML `!u!43 Mesh` `.asset` file from disk.
pub(crate) fn parse_unity_yaml_mesh_file(path: &Path) -> Result<UnityYamlMesh> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(256 * 1024, file);
    parse_unity_yaml_mesh_reader(reader)
}

/// Parse a Unity YAML `!u!43 Mesh` `.asset` from any buffered reader.
pub(crate) fn parse_unity_yaml_mesh_reader<R: BufRead>(mut reader: R) -> Result<UnityYamlMesh> {
    let mut name = String::new();
    let mut submeshes_raw: Vec<RawSubMesh> = Vec::new();
    let mut shape_vertices: Vec<RawShapeVertex> = Vec::new();
    let mut shape_frames: Vec<RawShapeFrame> = Vec::new();
    let mut shape_channels: Vec<RawShapeChannel> = Vec::new();
    let mut bind_poses_raw: Vec<[f32; 16]> = Vec::new();
    let mut legacy_skin: Vec<RawSkinWeight> = Vec::new();

    let mut mesh_compression: i32 = 0;
    let mut index_format: i32 = 0;
    let mut index_buffer_bytes: Vec<u8> = Vec::new();

    let mut vertex_data_version: i32 = 3;
    let mut vertex_count: usize = 0;
    let mut channels: Vec<RawChannel> = Vec::new();
    let mut vertex_bytes: Vec<u8> = Vec::new();

    let mut section = Section::Root;
    let mut saw_mesh_doc = false;
    let mut in_mesh_body = false;

    let mut line_buf = String::with_capacity(4096);
    loop {
        line_buf.clear();
        let bytes_read = reader.read_line(&mut line_buf)?;
        if bytes_read == 0 {
            break;
        }
        let raw_line = line_buf.trim_end_matches(['\r', '\n']);

        if raw_line.starts_with("---") {
            if saw_mesh_doc {
                // Only parse the first Mesh document in the asset
                break;
            }
            if raw_line.contains("!u!43") {
                saw_mesh_doc = true;
            }
            continue;
        }
        if raw_line.starts_with('%') || raw_line.trim().is_empty() {
            continue;
        }

        let indent = raw_line.bytes().take_while(|&b| b == b' ').count();
        let trimmed = &raw_line[indent..];

        if indent == 0 {
            if trimmed == "Mesh:" {
                saw_mesh_doc = true;
                in_mesh_body = true;
                section = Section::Root;
            } else if saw_mesh_doc {
                break;
            }
            continue;
        }
        if !in_mesh_body {
            continue;
        }

        // Top-level keys inside `Mesh:` sit at indent == 2
        if indent == 2 {
            if !trimmed.starts_with('-') {
                if let Some((k, rest)) = split_kv(trimmed) {
                    match k {
                        "m_Name" => {
                            name = unquote_simple(rest);
                            section = Section::Root;
                        }
                        "m_SubMeshes" => {
                            section = Section::SubMeshes;
                        }
                        "m_Shapes" => {
                            section = Section::ShapesOther;
                        }
                        "m_BindPose" => {
                            section = Section::BindPose;
                        }
                        "m_MeshCompression" => {
                            mesh_compression = rest.parse().unwrap_or(0);
                            section = Section::Root;
                        }
                        "m_IndexFormat" => {
                            index_format = rest.parse().unwrap_or(0);
                            section = Section::Root;
                        }
                        "m_IndexBuffer" => {
                            decode_hex_into(rest, &mut index_buffer_bytes);
                            section = Section::IndexBufferHex;
                        }
                        "m_Skin" => {
                            section = Section::Skin;
                        }
                        "m_VertexData" => {
                            section = Section::VertexData;
                        }
                        _ => {
                            section = Section::Skip;
                        }
                    }
                    continue;
                }
            }
            // Zero-indent sequence item directly under top-level key (`  - ...`)
            if let Some(after_dash) = strip_dash(trimmed) {
                match section {
                    Section::SubMeshes => {
                        submeshes_raw.push(RawSubMesh::default());
                        if let Some(sm) = submeshes_raw.last_mut() {
                            parse_submesh_kv(after_dash, sm);
                        }
                    }
                    Section::BindPose => {
                        bind_poses_raw.push([
                            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                            0.0, 1.0,
                        ]);
                        if let Some(m) = bind_poses_raw.last_mut() {
                            parse_matrix_kv(after_dash, m);
                        }
                    }
                    Section::Skin => {
                        legacy_skin.push(RawSkinWeight::default());
                        if let Some(sk) = legacy_skin.last_mut() {
                            parse_skin_kv(after_dash, sk);
                        }
                    }
                    _ => {}
                }
                continue;
            }
        }

        // Handle wrapped hex continuation lines first (can appear at indent >= 4)
        if section == Section::IndexBufferHex {
            if trimmed.contains(':') || trimmed.starts_with('-') {
                section = Section::Skip;
            } else {
                decode_hex_into(trimmed, &mut index_buffer_bytes);
                continue;
            }
        } else if section == Section::VertexDataHex {
            if trimmed.contains(':') || trimmed.starts_with('-') {
                section = Section::VertexData;
            } else {
                decode_hex_into(trimmed, &mut vertex_bytes);
                continue;
            }
        }

        // Sub-sections at indent >= 4
        match section {
            Section::SubMeshes => {
                if let Some(after_dash) = strip_dash(trimmed) {
                    submeshes_raw.push(RawSubMesh::default());
                    if let Some(sm) = submeshes_raw.last_mut() {
                        parse_submesh_kv(after_dash, sm);
                    }
                } else if let Some(sm) = submeshes_raw.last_mut() {
                    parse_submesh_kv(trimmed, sm);
                }
            }
            Section::BindPose => {
                if let Some(after_dash) = strip_dash(trimmed) {
                    bind_poses_raw.push([
                        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
                        1.0,
                    ]);
                    if let Some(m) = bind_poses_raw.last_mut() {
                        parse_matrix_kv(after_dash, m);
                    }
                } else if let Some(m) = bind_poses_raw.last_mut() {
                    parse_matrix_kv(trimmed, m);
                }
            }
            Section::Skin => {
                if let Some(after_dash) = strip_dash(trimmed) {
                    legacy_skin.push(RawSkinWeight::default());
                    if let Some(sk) = legacy_skin.last_mut() {
                        parse_skin_kv(after_dash, sk);
                    }
                } else if let Some(sk) = legacy_skin.last_mut() {
                    parse_skin_kv(trimmed, sk);
                }
            }
            Section::ShapesOther
            | Section::ShapesVertices
            | Section::ShapesFrames
            | Section::ShapesChannels => {
                if indent == 4 && !trimmed.starts_with('-') {
                    if let Some((k, _)) = split_kv(trimmed) {
                        section = match k {
                            "vertices" => Section::ShapesVertices,
                            "shapes" => Section::ShapesFrames,
                            "channels" => Section::ShapesChannels,
                            _ => Section::ShapesOther,
                        };
                        continue;
                    }
                }
                match section {
                    Section::ShapesVertices => {
                        if let Some(after_dash) = strip_dash(trimmed) {
                            shape_vertices.push(RawShapeVertex::default());
                            if let Some(sv) = shape_vertices.last_mut() {
                                parse_shape_vertex_kv(after_dash, sv);
                            }
                        } else if let Some(sv) = shape_vertices.last_mut() {
                            parse_shape_vertex_kv(trimmed, sv);
                        }
                    }
                    Section::ShapesFrames => {
                        if let Some(after_dash) = strip_dash(trimmed) {
                            shape_frames.push(RawShapeFrame::default());
                            if let Some(sf) = shape_frames.last_mut() {
                                parse_shape_frame_kv(after_dash, sf);
                            }
                        } else if let Some(sf) = shape_frames.last_mut() {
                            parse_shape_frame_kv(trimmed, sf);
                        }
                    }
                    Section::ShapesChannels => {
                        if let Some(after_dash) = strip_dash(trimmed) {
                            shape_channels.push(RawShapeChannel::default());
                            if let Some(sc) = shape_channels.last_mut() {
                                parse_shape_channel_kv(after_dash, sc);
                            }
                        } else if let Some(sc) = shape_channels.last_mut() {
                            parse_shape_channel_kv(trimmed, sc);
                        }
                    }
                    _ => {}
                }
            }
            Section::VertexData | Section::VertexChannels => {
                if indent == 4 && !trimmed.starts_with('-') {
                    if let Some((k, rest)) = split_kv(trimmed) {
                        match k {
                            "serializedVersion" => {
                                vertex_data_version = rest.parse().unwrap_or(3);
                                section = Section::VertexData;
                            }
                            "m_VertexCount" => {
                                vertex_count = rest.parse().unwrap_or(0);
                                section = Section::VertexData;
                            }
                            "m_Channels" => {
                                section = Section::VertexChannels;
                            }
                            "m_DataSize" => {
                                if let Ok(sz) = rest.parse::<usize>() {
                                    vertex_bytes.reserve(sz);
                                }
                                section = Section::VertexData;
                            }
                            "_typelessdata" => {
                                decode_hex_into(rest, &mut vertex_bytes);
                                section = Section::VertexDataHex;
                            }
                            _ => {
                                section = Section::VertexData;
                            }
                        }
                        continue;
                    }
                }
                if section == Section::VertexChannels {
                    if let Some(after_dash) = strip_dash(trimmed) {
                        channels.push(RawChannel::default());
                        if let Some(ch) = channels.last_mut() {
                            parse_channel_kv(after_dash, ch);
                        }
                    } else if let Some(ch) = channels.last_mut() {
                        parse_channel_kv(trimmed, ch);
                    }
                }
            }
            Section::Root | Section::Skip | Section::IndexBufferHex | Section::VertexDataHex => {}
        }
    }

    if !saw_mesh_doc {
        return Err(MmdError::UnityPackageParse(
            "Unity Mesh .asset 不是有效的文本 YAML (!u!43 Mesh) 文件".into(),
        ));
    }
    if mesh_compression != 0 {
        return Err(MmdError::UnityPackageParse(format!(
            "Unity Mesh '{}' 启用了不支持的压缩模式 (m_MeshCompression={})",
            name, mesh_compression
        )));
    }
    if vertex_count == 0 || vertex_bytes.is_empty() {
        return Err(MmdError::UnityPackageParse(format!(
            "Unity Mesh '{}' 不包含有效的顶点数据",
            name
        )));
    }

    // Decode multi-stream vertex channels
    let (positions, normals, uvs, mut bone_indices, mut bone_weights) = decode_vertex_streams(
        vertex_count,
        vertex_data_version,
        &channels,
        &vertex_bytes,
    )?;

    // Legacy m_Skin fallback (Unity 2017/2018 serializedVersion <= 2)
    if bone_indices.is_empty() && legacy_skin.len() == vertex_count {
        bone_indices = legacy_skin.iter().map(|s| s.indices).collect();
        bone_weights = legacy_skin
            .iter()
            .map(|s| normalize_weights(s.weights))
            .collect();
    }

    // Decode index buffer + submeshes with RH winding swap (i0, i1, i2) -> (i0, i2, i1)
    let index_stride = if index_format == 1 { 4usize } else { 2usize };
    let mut indices = Vec::with_capacity(index_buffer_bytes.len() / index_stride);
    let mut submeshes = Vec::with_capacity(submeshes_raw.len().max(1));

    if submeshes_raw.is_empty() {
        let total_idx = index_buffer_bytes.len() / index_stride;
        append_submesh_indices(
            &index_buffer_bytes,
            0,
            total_idx,
            0,
            index_format,
            vertex_count as u32,
            &mut indices,
        );
        if !indices.is_empty() {
            submeshes.push(UnityMeshSubMesh {
                first_index: 0,
                index_count: indices.len() as u32,
            });
        }
    } else {
        for sm in &submeshes_raw {
            if sm.topology != 0 || sm.index_count == 0 {
                // Non-triangle submesh (lines/points) or empty slot: push empty entry to preserve material slot alignment
                submeshes.push(UnityMeshSubMesh {
                    first_index: indices.len() as u32,
                    index_count: 0,
                });
                continue;
            }
            let start = indices.len() as u32;
            append_submesh_indices(
                &index_buffer_bytes,
                sm.first_byte,
                sm.index_count,
                sm.base_vertex,
                index_format,
                vertex_count as u32,
                &mut indices,
            );
            let added = indices.len() as u32 - start;
            submeshes.push(UnityMeshSubMesh {
                first_index: start,
                index_count: added,
            });
        }
    }

    if indices.is_empty() {
        return Err(MmdError::UnityPackageParse(format!(
            "Unity Mesh '{}' 不包含有效的三角形索引",
            name
        )));
    }

    // Convert Unity LH bind poses to RH (`S * M_lh * S`, where S = diag(-1, 1, 1))
    let bind_poses: Vec<Mat4> = bind_poses_raw
        .into_iter()
        .map(unity_lh_row_major_to_rh_mat4)
        .collect();

    // Assemble BlendShape channels (LH -> RH delta mirror on X)
    let mut blendshapes = Vec::with_capacity(shape_channels.len());
    for ch in shape_channels {
        if ch.frame_count == 0 {
            continue;
        }
        let frame_idx = ch.frame_index + ch.frame_count - 1;
        let Some(&frame) = shape_frames.get(frame_idx) else {
            continue;
        };
        let end = frame.first_vertex.saturating_add(frame.vertex_count);
        let Some(slice) = shape_vertices.get(frame.first_vertex..end) else {
            continue;
        };
        let mut deltas = Vec::with_capacity(slice.len());
        for sv in slice {
            if (sv.index as usize) >= vertex_count {
                continue;
            }
            let dp = [-sv.vertex[0], sv.vertex[1], sv.vertex[2]];
            let dn = if frame.has_normals {
                [-sv.normal[0], sv.normal[1], sv.normal[2]]
            } else {
                [0.0, 0.0, 0.0]
            };
            deltas.push((sv.index, dp, dn));
        }
        blendshapes.push(UnityMeshBlendShape {
            name: ch.name,
            deltas,
        });
    }

    Ok(UnityYamlMesh {
        name,
        positions,
        normals,
        uvs,
        bone_indices,
        bone_weights,
        indices,
        submeshes,
        bind_poses,
        blendshapes,
    })
}

fn append_submesh_indices(
    buf: &[u8],
    first_byte: usize,
    index_count: usize,
    base_vertex: u32,
    index_format: i32,
    vertex_count: u32,
    out: &mut Vec<u32>,
) {
    let stride = if index_format == 1 { 4usize } else { 2usize };
    let tri_count = index_count / 3;
    let needed_end = first_byte.saturating_add(tri_count * 3 * stride);
    if needed_end > buf.len() {
        return;
    }
    out.reserve(tri_count * 3);
    for t in 0..tri_count {
        let base = first_byte + t * 3 * stride;
        let (mut i0, mut i1, mut i2) = if index_format == 1 {
            (
                u32::from_le_bytes([buf[base], buf[base + 1], buf[base + 2], buf[base + 3]]),
                u32::from_le_bytes([
                    buf[base + 4],
                    buf[base + 5],
                    buf[base + 6],
                    buf[base + 7],
                ]),
                u32::from_le_bytes([
                    buf[base + 8],
                    buf[base + 9],
                    buf[base + 10],
                    buf[base + 11],
                ]),
            )
        } else {
            (
                u16::from_le_bytes([buf[base], buf[base + 1]]) as u32,
                u16::from_le_bytes([buf[base + 2], buf[base + 3]]) as u32,
                u16::from_le_bytes([buf[base + 4], buf[base + 5]]) as u32,
            )
        };
        i0 = i0.saturating_add(base_vertex);
        i1 = i1.saturating_add(base_vertex);
        i2 = i2.saturating_add(base_vertex);
        if i0 >= vertex_count || i1 >= vertex_count || i2 >= vertex_count {
            continue;
        }
        // Mirroring X from Unity LH to RH flips triangle orientation; swap (i1, i2) to restore RH CCW.
        out.push(i0);
        out.push(i2);
        out.push(i1);
    }
}

#[allow(clippy::type_complexity)]
fn decode_vertex_streams(
    vertex_count: usize,
    version: i32,
    channels: &[RawChannel],
    data: &[u8],
) -> Result<(
    Vec<[f32; 3]>,
    Vec<[f32; 3]>,
    Vec<[f32; 2]>,
    Vec<[u16; 4]>,
    Vec<[f32; 4]>,
)> {
    // Unity 2018.1+ (serializedVersion >= 3, 14 channels):
    //   0=Pos, 1=Normal, 2=Tangent, 3=Color, 4=UV0, ..., 12=BlendWeight, 13=BlendIndices
    // Legacy Unity (8 channels):
    //   0=Pos, 1=Normal, 2=Color, 3=UV0, ..., 7=Tangent
    let is_modern = version >= 3 || channels.len() >= 12;
    let pos_idx = 0usize;
    let nrm_idx = 1usize;
    let uv0_idx = if is_modern { 4usize } else { 3usize };
    let weight_idx = if is_modern { Some(12usize) } else { None };
    let bone_idx = if is_modern { Some(13usize) } else { None };

    let mut max_stream = 0usize;
    for ch in channels {
        if (ch.dimension & 0x0F) > 0 {
            max_stream = max_stream.max(ch.stream as usize);
        }
    }
    let num_streams = max_stream + 1;
    let mut stream_strides = vec![0usize; num_streams];
    for ch in channels {
        let dim = (ch.dimension & 0x0F) as usize;
        if dim == 0 {
            continue;
        }
        let elem_sz = format_byte_size(ch.format, is_modern);
        let end = (ch.offset as usize) + elem_sz * dim;
        let s = ch.stream as usize;
        if end > stream_strides[s] {
            stream_strides[s] = end;
        }
    }

    // Unity pads each stream start to 16-byte alignment in multi-stream VertexData.
    // Check aligned total first; if buffer is tightly packed, fall back to tight offsets.
    let mut stream_offsets = vec![0usize; num_streams];
    let mut aligned_cursor = 0usize;
    for s in 0..num_streams {
        stream_offsets[s] = aligned_cursor;
        aligned_cursor = aligned_cursor.saturating_add(stream_strides[s] * vertex_count);
        if s + 1 < num_streams {
            aligned_cursor = (aligned_cursor + 15) & !15;
        }
    }
    if aligned_cursor > data.len() {
        let mut tight_cursor = 0usize;
        for s in 0..num_streams {
            stream_offsets[s] = tight_cursor;
            tight_cursor = tight_cursor.saturating_add(stream_strides[s] * vertex_count);
        }
        if tight_cursor > data.len() {
            return Err(MmdError::UnityPackageParse(format!(
                "Unity Mesh 顶点流尺寸不足: 需要 {} 字节，实际 {} 字节",
                tight_cursor,
                data.len()
            )));
        }
    }

    let get_ch = |idx: usize| -> Option<RawChannel> {
        channels
            .get(idx)
            .copied()
            .filter(|c| (c.dimension & 0x0F) > 0)
    };

    let Some(pos_ch) = get_ch(pos_idx) else {
        return Err(MmdError::UnityPackageParse(
            "Unity Mesh 缺少位置通道 (channel 0)".into(),
        ));
    };
    let nrm_ch = get_ch(nrm_idx);
    let uv0_ch = get_ch(uv0_idx);
    let w_ch = weight_idx.and_then(get_ch);
    let b_ch = bone_idx.and_then(get_ch);

    let mut positions = Vec::with_capacity(vertex_count);
    let mut normals = Vec::with_capacity(vertex_count);
    let mut uvs = Vec::with_capacity(vertex_count);
    let has_skin_streams = w_ch.is_some() && b_ch.is_some();
    let mut bone_indices = Vec::with_capacity(if has_skin_streams { vertex_count } else { 0 });
    let mut bone_weights = Vec::with_capacity(if has_skin_streams { vertex_count } else { 0 });

    let read_f = |ch: RawChannel, vi: usize, comp: usize| -> f32 {
        let dim = (ch.dimension & 0x0F) as usize;
        if comp >= dim {
            return 0.0;
        }
        let s = ch.stream as usize;
        let elem_sz = format_byte_size(ch.format, is_modern);
        let off = stream_offsets[s] + vi * stream_strides[s] + (ch.offset as usize) + comp * elem_sz;
        read_channel_f32(data, off, ch.format, is_modern)
    };
    let read_u = |ch: RawChannel, vi: usize, comp: usize| -> u16 {
        let dim = (ch.dimension & 0x0F) as usize;
        if comp >= dim {
            return 0;
        }
        let s = ch.stream as usize;
        let elem_sz = format_byte_size(ch.format, is_modern);
        let off = stream_offsets[s] + vi * stream_strides[s] + (ch.offset as usize) + comp * elem_sz;
        read_channel_u32(data, off, ch.format, is_modern).min(u16::MAX as u32) as u16
    };

    for vi in 0..vertex_count {
        let px = read_f(pos_ch, vi, 0);
        let py = read_f(pos_ch, vi, 1);
        let pz = read_f(pos_ch, vi, 2);
        positions.push([-px, py, pz]);

        if let Some(nc) = nrm_ch {
            let nx = read_f(nc, vi, 0);
            let ny = read_f(nc, vi, 1);
            let nz = read_f(nc, vi, 2);
            normals.push([-nx, ny, nz]);
        } else {
            normals.push([0.0, 1.0, 0.0]);
        }

        if let Some(uc) = uv0_ch {
            uvs.push([read_f(uc, vi, 0), read_f(uc, vi, 1)]);
        } else {
            uvs.push([0.0, 0.0]);
        }

        if let (Some(wc), Some(bc)) = (w_ch, b_ch) {
            let ws = [
                read_f(wc, vi, 0),
                read_f(wc, vi, 1),
                read_f(wc, vi, 2),
                read_f(wc, vi, 3),
            ];
            let bis = [
                read_u(bc, vi, 0),
                read_u(bc, vi, 1),
                read_u(bc, vi, 2),
                read_u(bc, vi, 3),
            ];
            bone_weights.push(normalize_weights(ws));
            bone_indices.push(bis);
        }
    }

    Ok((positions, normals, uvs, bone_indices, bone_weights))
}

#[inline]
fn normalize_weights(mut w: [f32; 4]) -> [f32; 4] {
    let mut sum = 0.0f32;
    for v in &mut w {
        if !v.is_finite() || *v < 0.0 {
            *v = 0.0;
        }
        sum += *v;
    }
    if sum > 1e-6 {
        let inv = 1.0 / sum;
        for v in &mut w {
            *v *= inv;
        }
        w
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

#[inline]
fn format_byte_size(format: u8, is_modern: bool) -> usize {
    if is_modern {
        // Unity 2018.1+ VertexAttributeFormat
        match format {
            0 => 4,       // Float32
            1 => 2,       // Float16
            2 | 3 => 1,   // UNorm8 / SNorm8
            4 | 5 => 2,   // UNorm16 / SNorm16
            6 | 7 => 1,   // UInt8 / SInt8
            8 | 9 => 2,   // UInt16 / SInt16
            10 | 11 => 4, // UInt32 / SInt32
            _ => 4,
        }
    } else {
        // Legacy Unity VertexFormat
        match format {
            0 => 4, // Float
            1 => 2, // Float16
            2 => 1, // Color / UNorm8
            _ => 4,
        }
    }
}

#[inline]
fn read_channel_f32(data: &[u8], off: usize, format: u8, is_modern: bool) -> f32 {
    if !is_modern {
        return match format {
            0 => read_f32_le(data, off),
            1 => f16_to_f32(read_u16_le(data, off)),
            2 => data.get(off).copied().unwrap_or(0) as f32 / 255.0,
            _ => read_f32_le(data, off),
        };
    }
    match format {
        0 => read_f32_le(data, off),
        1 => f16_to_f32(read_u16_le(data, off)),
        2 => data.get(off).copied().unwrap_or(0) as f32 / 255.0,
        3 => (data.get(off).copied().unwrap_or(0) as i8 as f32 / 127.0).clamp(-1.0, 1.0),
        4 => read_u16_le(data, off) as f32 / 65535.0,
        5 => (read_u16_le(data, off) as i16 as f32 / 32767.0).clamp(-1.0, 1.0),
        6 => data.get(off).copied().unwrap_or(0) as f32,
        7 => data.get(off).copied().unwrap_or(0) as i8 as f32,
        8 => read_u16_le(data, off) as f32,
        9 => read_u16_le(data, off) as i16 as f32,
        10 => read_u32_le(data, off) as f32,
        11 => read_u32_le(data, off) as i32 as f32,
        _ => read_f32_le(data, off),
    }
}

#[inline]
fn read_channel_u32(data: &[u8], off: usize, format: u8, is_modern: bool) -> u32 {
    if !is_modern {
        return read_u32_le(data, off);
    }
    match format {
        6 => data.get(off).copied().unwrap_or(0) as u32,
        7 => (data.get(off).copied().unwrap_or(0) as i8).max(0) as u32,
        8 => read_u16_le(data, off) as u32,
        9 => (read_u16_le(data, off) as i16).max(0) as u32,
        10 => read_u32_le(data, off),
        11 => (read_u32_le(data, off) as i32).max(0) as u32,
        0 => read_f32_le(data, off).max(0.0).round() as u32,
        _ => read_u32_le(data, off),
    }
}

#[inline]
fn read_u16_le(data: &[u8], off: usize) -> u16 {
    if off + 2 <= data.len() {
        u16::from_le_bytes([data[off], data[off + 1]])
    } else {
        0
    }
}

#[inline]
fn read_u32_le(data: &[u8], off: usize) -> u32 {
    if off + 4 <= data.len() {
        u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
    } else {
        0
    }
}

#[inline]
fn read_f32_le(data: &[u8], off: usize) -> f32 {
    let v = f32::from_bits(read_u32_le(data, off));
    if v.is_finite() { v } else { 0.0 }
}

/// Convert IEEE-754 binary16 (half-precision float) to f32.
#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        // Inf / NaN -> clamp to 0 for safety
        return 0.0;
    } else {
        sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
    };
    let v = f32::from_bits(out_bits);
    if v.is_finite() { v } else { 0.0 }
}

/// Convert Unity row-major `e00..e33` LH matrix into RH column-major `Mat4` via `S * M_lh * S` (`S = diag(-1, 1, 1)`).
fn unity_lh_row_major_to_rh_mat4(e: [f32; 16]) -> Mat4 {
    // Row 0: [e00, e01, e02, e03], Row 1: [e10, e11, e12, e13], ...
    // Conjugate by S = diag(-1, 1, 1, 1): negate (0,1), (0,2), (0,3), (1,0), (2,0), (3,0).
    let cols = [
        e[0], -e[4], -e[8], -e[12], // col 0
        -e[1], e[5], e[9], e[13],   // col 1
        -e[2], e[6], e[10], e[14],  // col 2
        -e[3], e[7], e[11], e[15],  // col 3
    ];
    let m = Mat4::from_cols_array(&cols);
    if m.is_finite() { m } else { Mat4::IDENTITY }
}

#[inline]
fn split_kv(s: &str) -> Option<(&str, &str)> {
    let idx = s.find(':')?;
    let k = s[..idx].trim();
    let v = s[idx + 1..].trim();
    Some((k, v))
}

#[inline]
fn strip_dash(s: &str) -> Option<&str> {
    if let Some(rest) = s.strip_prefix("- ") {
        Some(rest.trim_start())
    } else if s == "-" {
        Some("")
    } else {
        None
    }
}

fn unquote_simple(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2 && t.starts_with('"') && t.ends_with('"') {
        t[1..t.len() - 1].to_string()
    } else if t.len() >= 2 && t.starts_with('\'') && t.ends_with('\'') {
        t[1..t.len() - 1].replace("''", "'")
    } else {
        t.to_string()
    }
}

fn parse_submesh_kv(s: &str, sm: &mut RawSubMesh) {
    let Some((k, v)) = split_kv(s) else { return };
    match k {
        "firstByte" => {
            if let Ok(x) = v.parse() {
                sm.first_byte = x;
            }
        }
        "indexCount" => {
            if let Ok(x) = v.parse() {
                sm.index_count = x;
            }
        }
        "topology" => {
            if let Ok(x) = v.parse() {
                sm.topology = x;
            }
        }
        "baseVertex" => {
            if let Ok(x) = v.parse() {
                sm.base_vertex = x;
            }
        }
        _ => {}
    }
}

fn parse_matrix_kv(s: &str, m: &mut [f32; 16]) {
    let Some((k, v)) = split_kv(s) else { return };
    let idx = match k {
        "e00" => 0,
        "e01" => 1,
        "e02" => 2,
        "e03" => 3,
        "e10" => 4,
        "e11" => 5,
        "e12" => 6,
        "e13" => 7,
        "e20" => 8,
        "e21" => 9,
        "e22" => 10,
        "e23" => 11,
        "e30" => 12,
        "e31" => 13,
        "e32" => 14,
        "e33" => 15,
        _ => return,
    };
    if let Ok(val) = v.parse::<f32>() {
        if val.is_finite() {
            m[idx] = val;
        }
    }
}

fn parse_skin_kv(s: &str, sk: &mut RawSkinWeight) {
    let Some((k, v)) = split_kv(s) else { return };
    match k {
        "weight[0]" => sk.weights[0] = v.parse().unwrap_or(0.0),
        "weight[1]" => sk.weights[1] = v.parse().unwrap_or(0.0),
        "weight[2]" => sk.weights[2] = v.parse().unwrap_or(0.0),
        "weight[3]" => sk.weights[3] = v.parse().unwrap_or(0.0),
        "boneIndex[0]" => sk.indices[0] = v.parse::<i32>().unwrap_or(0).max(0) as u16,
        "boneIndex[1]" => sk.indices[1] = v.parse::<i32>().unwrap_or(0).max(0) as u16,
        "boneIndex[2]" => sk.indices[2] = v.parse::<i32>().unwrap_or(0).max(0) as u16,
        "boneIndex[3]" => sk.indices[3] = v.parse::<i32>().unwrap_or(0).max(0) as u16,
        _ => {}
    }
}

fn parse_inline_vec3(s: &str) -> Option<[f32; 3]> {
    let inner = s.trim().strip_prefix('{')?.strip_suffix('}')?;
    let mut x = 0.0f32;
    let mut y = 0.0f32;
    let mut z = 0.0f32;
    for part in inner.split(',') {
        let Some((k, v)) = split_kv(part.trim()) else {
            continue;
        };
        let Ok(val) = v.parse::<f32>() else { continue };
        let val = if val.is_finite() { val } else { 0.0 };
        match k {
            "x" => x = val,
            "y" => y = val,
            "z" => z = val,
            _ => {}
        }
    }
    Some([x, y, z])
}

fn parse_shape_vertex_kv(s: &str, sv: &mut RawShapeVertex) {
    let Some((k, v)) = split_kv(s) else { return };
    match k {
        "vertex" => {
            if let Some(vec) = parse_inline_vec3(v) {
                sv.vertex = vec;
            }
        }
        "normal" => {
            if let Some(vec) = parse_inline_vec3(v) {
                sv.normal = vec;
            }
        }
        "index" => {
            if let Ok(i) = v.parse() {
                sv.index = i;
            }
        }
        _ => {}
    }
}

fn parse_shape_frame_kv(s: &str, sf: &mut RawShapeFrame) {
    let Some((k, v)) = split_kv(s) else { return };
    match k {
        "firstVertex" => {
            if let Ok(x) = v.parse() {
                sf.first_vertex = x;
            }
        }
        "vertexCount" => {
            if let Ok(x) = v.parse() {
                sf.vertex_count = x;
            }
        }
        "hasNormals" => {
            sf.has_normals = v == "1" || v.eq_ignore_ascii_case("true");
        }
        _ => {}
    }
}

fn parse_shape_channel_kv(s: &str, sc: &mut RawShapeChannel) {
    let Some((k, v)) = split_kv(s) else { return };
    match k {
        "name" => sc.name = unquote_simple(v),
        "frameIndex" => {
            if let Ok(x) = v.parse() {
                sc.frame_index = x;
            }
        }
        "frameCount" => {
            if let Ok(x) = v.parse() {
                sc.frame_count = x;
            }
        }
        _ => {}
    }
}

fn parse_channel_kv(s: &str, ch: &mut RawChannel) {
    let Some((k, v)) = split_kv(s) else { return };
    match k {
        "stream" => ch.stream = v.parse().unwrap_or(0),
        "offset" => ch.offset = v.parse().unwrap_or(0),
        "format" => ch.format = v.parse().unwrap_or(0),
        "dimension" => ch.dimension = v.parse().unwrap_or(0),
        _ => {}
    }
}

fn decode_hex_into(s: &str, out: &mut Vec<u8>) {
    let bytes = s.as_bytes();
    out.reserve(bytes.len() / 2);
    let mut hi: Option<u8> = None;
    for &b in bytes {
        let nib = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            b' ' | b'\t' | b'\r' | b'\n' => continue,
            _ => continue,
        };
        if let Some(h) = hi.take() {
            out.push((h << 4) | nib);
        } else {
            hi = Some(nib);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn bytes_to_hex(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            use std::fmt::Write;
            let _ = write!(&mut s, "{:02x}", b);
        }
        s
    }

    #[test]
    fn parses_modern_multistream_unity_yaml_mesh_with_skin_and_blendshape() {
        // 3 vertices forming a single triangle facing +Z in Unity LH:
        // v0=(0,0,0), v1=(1,0,0), v2=(0,1,0), normal=(0,0,1)
        let mut stream0 = Vec::new();
        for (p, n) in [
            ([0.0f32, 0.0, 0.0], [0.0f32, 0.0, 1.0]),
            ([1.0f32, 0.0, 0.0], [0.0f32, 0.0, 1.0]),
            ([0.0f32, 1.0, 0.0], [0.0f32, 0.0, 1.0]),
        ] {
            for f in p {
                stream0.extend_from_slice(&f.to_le_bytes());
            }
            for f in n {
                stream0.extend_from_slice(&f.to_le_bytes());
            }
        }
        // Pad stream0 to 16 bytes: 3 * 24 = 72 -> 80 bytes
        stream0.resize(80, 0);

        let mut stream1 = Vec::new();
        for uv in [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0]] {
            for f in uv {
                stream1.extend_from_slice(&f.to_le_bytes());
            }
        }
        // 3 * 8 = 24 -> pad to 32 bytes
        stream1.resize(32, 0);

        let mut stream2 = Vec::new();
        for bi in [0u32, 1, 2] {
            for w in [0.75f32, 0.25, 0.0, 0.0] {
                stream2.extend_from_slice(&w.to_le_bytes());
            }
            for idx in [bi, 0u32, 0, 0] {
                stream2.extend_from_slice(&idx.to_le_bytes());
            }
        }

        let mut vdata = Vec::new();
        vdata.extend_from_slice(&stream0);
        vdata.extend_from_slice(&stream1);
        vdata.extend_from_slice(&stream2);

        let mut ib = Vec::new();
        for ix in [0u16, 1, 2] {
            ib.extend_from_slice(&ix.to_le_bytes());
        }

        let yaml = format!(
            r#"%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!43 &4300000
Mesh:
  m_Name: TestBody
  m_SubMeshes:
  - serializedVersion: 2
    firstByte: 0
    indexCount: 3
    topology: 0
    baseVertex: 0
    firstVertex: 0
    vertexCount: 3
  m_Shapes:
    vertices:
    - vertex: {{x: 0.1, y: 0.2, z: -0.3}}
      normal: {{x: 0, y: 0, z: 0}}
      tangent: {{x: 0, y: 0, z: 0}}
      index: 1
    shapes:
    - firstVertex: 0
      vertexCount: 1
      hasNormals: 0
      hasTangents: 0
    channels:
    - name: Smile
      nameHash: 123
      frameIndex: 0
      frameCount: 1
  m_BindPose:
  - e00: 1
    e01: 0
    e02: 0
    e03: 0.5
    e10: 0
    e11: 1
    e12: 0
    e13: -0.75
    e20: 0
    e21: 0
    e22: 1
    e23: 0.25
    e30: 0
    e31: 0
    e32: 0
    e33: 1
  m_MeshCompression: 0
  m_IndexFormat: 0
  m_IndexBuffer: {}
  m_VertexData:
    serializedVersion: 3
    m_VertexCount: 3
    m_Channels:
    - stream: 0
      offset: 0
      format: 0
      dimension: 3
    - stream: 0
      offset: 12
      format: 0
      dimension: 3
    - stream: 0
      offset: 0
      format: 0
      dimension: 0
    - stream: 0
      offset: 0
      format: 0
      dimension: 0
    - stream: 1
      offset: 0
      format: 0
      dimension: 2
    - stream: 0
      offset: 0
      format: 0
      dimension: 0
    - stream: 0
      offset: 0
      format: 0
      dimension: 0
    - stream: 0
      offset: 0
      format: 0
      dimension: 0
    - stream: 0
      offset: 0
      format: 0
      dimension: 0
    - stream: 0
      offset: 0
      format: 0
      dimension: 0
    - stream: 0
      offset: 0
      format: 0
      dimension: 0
    - stream: 0
      offset: 0
      format: 0
      dimension: 0
    - stream: 2
      offset: 0
      format: 0
      dimension: 4
    - stream: 2
      offset: 16
      format: 10
      dimension: 4
    m_DataSize: {}
    _typelessdata: {}
"#,
            bytes_to_hex(&ib),
            vdata.len(),
            bytes_to_hex(&vdata)
        );

        let mesh = parse_unity_yaml_mesh_reader(Cursor::new(yaml.as_bytes())).unwrap();
        assert_eq!(mesh.name, "TestBody");
        assert_eq!(mesh.positions.len(), 3);
        // X mirrored from Unity LH -> RH
        assert_eq!(mesh.positions[1], [-1.0, 0.0, 0.0]);
        assert_eq!(mesh.uvs[1], [1.0, 0.0]);
        // Triangle winding swapped (0, 1, 2) -> (0, 2, 1) so RH cross(p2-p0, p1-p0) = (0,0,+1) matches normal
        assert_eq!(mesh.indices, vec![0, 2, 1]);
        assert_eq!(mesh.bone_indices[2], [2, 0, 0, 0]);
        assert!((mesh.bone_weights[2][0] - 0.75).abs() < 1e-6);
        assert_eq!(mesh.bind_poses.len(), 1);
        assert!((mesh.bind_poses[0].w_axis.x - (-0.5)).abs() < 1e-6);
        assert!((mesh.bind_poses[0].w_axis.y - (-0.75)).abs() < 1e-6);
        assert!((mesh.bind_poses[0].w_axis.z - 0.25).abs() < 1e-6);
        assert_eq!(mesh.blendshapes.len(), 1);
        assert_eq!(mesh.blendshapes[0].name, "Smile");
        assert_eq!(mesh.blendshapes[0].deltas[0].0, 1);
        assert!((mesh.blendshapes[0].deltas[0].1[0] - (-0.1)).abs() < 1e-6);
    }
}
