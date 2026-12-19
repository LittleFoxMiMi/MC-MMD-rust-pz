//! Unified GPU skinning + CSR sparse morph cache (PMX / VRM / VRC).
//!
//! All static vertex buffers, morph deltas, and packed per-frame palettes are
//! exported directly in Java's X-mirrored model space (`x -> -x`) so the render
//! thread can upload them to OpenGL without per-vertex CPU mirroring.

use std::collections::HashMap;
use std::sync::Arc;

use glam::{Mat3, Mat4};
#[cfg(test)]
use glam::Vec3;

use super::{RuntimeVertex, VertexWeight};
use crate::morph::{MorphManager, MorphType};

/// Floats per palette slot: 3 vec4 (position 3x4) + 3 vec4 (inverse-transpose normal 3x3).
pub const GPU_PALETTE_FLOATS_PER_SLOT: usize = 24;
/// Bytes per palette slot (6 * RGBA32F).
pub const GPU_PALETTE_BYTES_PER_SLOT: usize = GPU_PALETTE_FLOATS_PER_SLOT * 4;

pub const FLAG_HAS_POS_MORPH: i32 = 1 << 0;
pub const FLAG_HAS_NORM_MORPH: i32 = 1 << 1;
pub const FLAG_HAS_UV_MORPH: i32 = 1 << 2;
pub const FLAG_HAS_SDEF: i32 = 1 << 3;

#[derive(Debug)]
pub struct CsrMorphTable {
    /// Per-vertex `[start, count]` pairs (`vertex_count * 2`). Empty when `ids` is empty.
    pub ranges: Vec<i32>,
    /// Compact `gpu_morph_index` per non-zero delta entry.
    pub ids: Vec<i32>,
    /// Compact delta floats (`ids.len() * components`, 3 for pos/norm, 2 for uv).
    pub deltas: Vec<f32>,
}

impl CsrMorphTable {
    fn empty() -> Self {
        Self {
            ranges: Vec::new(),
            ids: Vec::new(),
            deltas: Vec::new(),
        }
    }

    pub fn delta_count(&self) -> usize {
        self.ids.len()
    }
}

/// Immutable per-model static GPU skinning and sparse morph tables.
/// Shared via `Arc` across cloned simulation/window instances.
#[derive(Debug)]
pub struct GpuSkinCache {
    pub vertex_count: usize,
    /// X-mirrored rest positions (`vertex_count * 3`).
    pub base_positions: Vec<f32>,
    /// X-mirrored rest normals (`vertex_count * 3`).
    pub base_normals: Vec<f32>,
    /// Rest UVs (`vertex_count * 2`).
    pub base_uvs: Vec<f32>,

    /// Deduplicated `(bone_index, bind_matrix)` palette entries.
    pub palette_entries: Vec<(i32, Mat4)>,
    /// Per-vertex 4 palette slot indices (`vertex_count * 4`, `-1` if unused).
    pub vertex_slots: Vec<i32>,
    /// Per-vertex 4 skin weights (`vertex_count * 4`).
    pub vertex_weights: Vec<f32>,

    /// Conservative per-slot mirrored rest AABB (expanded by max morph magnitude).
    pub slot_bounds: Vec<Option<([f32; 3], [f32; 3])>>,
    /// Conservative mirrored rest AABB for vertices with no active bone slot.
    pub unbound_bounds: Option<([f32; 3], [f32; 3])>,

    /// Mapping from compact GPU morph index (`0..gpu_morph_indices.len()`) to `MorphManager` index.
    pub gpu_morph_indices: Vec<usize>,
    pub pos_morph: CsrMorphTable,
    pub norm_morph: CsrMorphTable,
    pub uv_morph: CsrMorphTable,
    pub flags: i32,
}

impl GpuSkinCache {
    pub fn build(
        vertices: &[RuntimeVertex],
        weights: &[VertexWeight],
        bone_count: usize,
        morph_manager: &MorphManager,
        is_vrm: bool,
    ) -> Self {
        let vertex_count = vertices.len();

        let mut base_positions = Vec::with_capacity(vertex_count * 3);
        let mut base_normals = Vec::with_capacity(vertex_count * 3);
        let mut base_uvs = Vec::with_capacity(vertex_count * 2);
        for v in vertices {
            base_positions.push(-v.position.x);
            base_positions.push(v.position.y);
            base_positions.push(v.position.z);
            base_normals.push(-v.normal.x);
            base_normals.push(v.normal.y);
            base_normals.push(v.normal.z);
            base_uvs.push(v.uv.x);
            base_uvs.push(v.uv.y);
        }

        // 1. Build unified palette slots covering PMX (BDEF1/2/4, SDEF, QDEF) and VRM/VRC (VrmBdef4).
        let has_vrm_weights = weights
            .iter()
            .any(|w| matches!(w, VertexWeight::VrmBdef4 { .. }));
        let mut has_sdef = false;
        let mut palette_entries: Vec<(i32, Mat4)> = Vec::new();
        let mut vertex_slots = vec![-1i32; vertex_count * 4];
        let mut vertex_weights = vec![0.0f32; vertex_count * 4];

        if !has_vrm_weights {
            palette_entries.reserve(bone_count);
            for b in 0..bone_count {
                palette_entries.push((b as i32, Mat4::IDENTITY));
            }
            for (i, w) in weights.iter().enumerate() {
                let base = i * 4;
                match w {
                    VertexWeight::Bdef1 { bone } => {
                        vertex_slots[base] = sanitize_bone(*bone, bone_count);
                        vertex_weights[base] = 1.0;
                    }
                    VertexWeight::Bdef2 { bones, weight } => {
                        vertex_slots[base] = sanitize_bone(bones[0], bone_count);
                        vertex_slots[base + 1] = sanitize_bone(bones[1], bone_count);
                        vertex_weights[base] = *weight;
                        vertex_weights[base + 1] = 1.0 - *weight;
                    }
                    VertexWeight::Bdef4 { bones, weights: wts }
                    | VertexWeight::Qdef { bones, weights: wts } => {
                        for k in 0..4 {
                            vertex_slots[base + k] = sanitize_bone(bones[k], bone_count);
                            vertex_weights[base + k] = wts[k];
                        }
                    }
                    VertexWeight::Sdef { bones, weight, .. } => {
                        has_sdef = true;
                        vertex_slots[base] = sanitize_bone(bones[0], bone_count);
                        vertex_slots[base + 1] = sanitize_bone(bones[1], bone_count);
                        vertex_weights[base] = *weight;
                        vertex_weights[base + 1] = 1.0 - *weight;
                    }
                    VertexWeight::VrmBdef4 { .. } => unreachable!(),
                }
            }
        } else {
            let mut dedup: HashMap<(i32, [u32; 16]), i32> = HashMap::new();
            let mut skin_cache: HashMap<usize, Vec<Option<(i32, i32)>>> = HashMap::new();
            let identity_bits = Mat4::IDENTITY.to_cols_array().map(f32::to_bits);

            let mut intern = |bone: i32, bind: Mat4, bits: [u32; 16]| -> i32 {
                if bone < 0 || bone as usize >= bone_count {
                    return -1;
                }
                *dedup.entry((bone, bits)).or_insert_with(|| {
                    let idx = palette_entries.len() as i32;
                    palette_entries.push((bone, bind));
                    idx
                })
            };

            for (i, w) in weights.iter().enumerate() {
                let base = i * 4;
                match w {
                    VertexWeight::VrmBdef4 {
                        bones,
                        weights: wts,
                        joints,
                        binds,
                    } => {
                        let ptr = Arc::as_ptr(binds) as usize;
                        let cache = skin_cache
                            .entry(ptr)
                            .or_insert_with(|| vec![None; binds.len()]);
                        for k in 0..4 {
                            let wt = wts[k];
                            if wt == 0.0 {
                                continue;
                            }
                            let bone = bones[k];
                            let ji = joints[k] as usize;
                            let slot = if let Some(Some((cb, cs))) = cache.get(ji) {
                                if *cb == bone {
                                    *cs
                                } else {
                                    let bind = binds.get(ji).copied().unwrap_or(Mat4::IDENTITY);
                                    intern(bone, bind, bind.to_cols_array().map(f32::to_bits))
                                }
                            } else {
                                let bind = binds.get(ji).copied().unwrap_or(Mat4::IDENTITY);
                                let s = intern(bone, bind, bind.to_cols_array().map(f32::to_bits));
                                if let Some(cell) = cache.get_mut(ji) {
                                    *cell = Some((bone, s));
                                }
                                s
                            };
                            vertex_slots[base + k] = slot;
                            vertex_weights[base + k] = wt;
                        }
                    }
                    VertexWeight::Bdef1 { bone } => {
                        vertex_slots[base] = intern(*bone, Mat4::IDENTITY, identity_bits);
                        vertex_weights[base] = 1.0;
                    }
                    VertexWeight::Bdef2 { bones, weight } => {
                        vertex_slots[base] = intern(bones[0], Mat4::IDENTITY, identity_bits);
                        vertex_slots[base + 1] = intern(bones[1], Mat4::IDENTITY, identity_bits);
                        vertex_weights[base] = *weight;
                        vertex_weights[base + 1] = 1.0 - *weight;
                    }
                    VertexWeight::Bdef4 { bones, weights: wts }
                    | VertexWeight::Qdef { bones, weights: wts } => {
                        for k in 0..4 {
                            if wts[k] != 0.0 {
                                vertex_slots[base + k] =
                                    intern(bones[k], Mat4::IDENTITY, identity_bits);
                                vertex_weights[base + k] = wts[k];
                            }
                        }
                    }
                    VertexWeight::Sdef { bones, weight, .. } => {
                        has_sdef = true;
                        vertex_slots[base] = intern(bones[0], Mat4::IDENTITY, identity_bits);
                        vertex_slots[base + 1] = intern(bones[1], Mat4::IDENTITY, identity_bits);
                        vertex_weights[base] = *weight;
                        vertex_weights[base + 1] = 1.0 - *weight;
                    }
                }
            }
        }

        // 2. Build CSR sparse morph tables and per-vertex max morph displacement for bounds.
        let morph_count = morph_manager.morph_count();
        let mut gpu_morph_indices: Vec<usize> = Vec::new();
        let mut per_vertex_pos: Vec<Vec<(i32, [f32; 3])>> = Vec::new();
        let mut per_vertex_norm: Vec<Vec<(i32, [f32; 3])>> = Vec::new();
        let mut per_vertex_uv: Vec<Vec<(i32, [f32; 2])>> = Vec::new();
        let mut vertex_morph_pad = vec![0.0f32; vertex_count];

        for m_idx in 0..morph_count {
            let Some(m) = morph_manager.get_morph(m_idx) else {
                continue;
            };
            let has_pos =
                m.morph_type == MorphType::Vertex && !m.vertex_offsets.is_empty();
            let has_norm =
                is_vrm && m.morph_type == MorphType::Vertex && !m.normal_offsets.is_empty();
            let has_uv = matches!(m.morph_type, MorphType::Uv | MorphType::AdditionalUv1)
                && !m.uv_offsets.is_empty();
            if !has_pos && !has_norm && !has_uv {
                continue;
            }
            let gpu_id = gpu_morph_indices.len() as i32;
            let mut used = false;

            if has_pos {
                if per_vertex_pos.is_empty() {
                    per_vertex_pos.resize_with(vertex_count, Vec::new);
                }
                for o in m.vertex_offsets.iter() {
                    let vid = o.vertex_index as usize;
                    if vid < vertex_count && o.offset.length_squared() > 1e-12 {
                        per_vertex_pos[vid].push((gpu_id, [-o.offset.x, o.offset.y, o.offset.z]));
                        let mag = o.offset.x.abs().max(o.offset.y.abs()).max(o.offset.z.abs());
                        if mag > vertex_morph_pad[vid] {
                            vertex_morph_pad[vid] = mag;
                        }
                        used = true;
                    }
                }
            }
            if has_norm {
                if per_vertex_norm.is_empty() {
                    per_vertex_norm.resize_with(vertex_count, Vec::new);
                }
                for o in m.normal_offsets.iter() {
                    let vid = o.vertex_index as usize;
                    if vid < vertex_count && o.offset.length_squared() > 1e-12 {
                        per_vertex_norm[vid].push((gpu_id, [-o.offset.x, o.offset.y, o.offset.z]));
                        used = true;
                    }
                }
            }
            if has_uv {
                if per_vertex_uv.is_empty() {
                    per_vertex_uv.resize_with(vertex_count, Vec::new);
                }
                for o in m.uv_offsets.iter() {
                    let vid = o.vertex_index as usize;
                    if vid < vertex_count && (o.offset.x * o.offset.x + o.offset.y * o.offset.y) > 1e-12 {
                        per_vertex_uv[vid].push((gpu_id, [o.offset.x, o.offset.y]));
                        used = true;
                    }
                }
            }
            if used {
                gpu_morph_indices.push(m_idx);
            }
        }

        let pos_morph = flatten_csr_3(per_vertex_pos, vertex_count);
        let norm_morph = flatten_csr_3(per_vertex_norm, vertex_count);
        let uv_morph = flatten_csr_2(per_vertex_uv, vertex_count);

        // 3. Precompute conservative per-slot mirrored AABBs for O(slots) shadowBounds.
        let mut slot_bounds: Vec<Option<([f32; 3], [f32; 3])>> =
            vec![None; palette_entries.len()];
        let mut unbound_bounds: Option<([f32; 3], [f32; 3])> = None;

        for i in 0..vertex_count {
            let px = base_positions[i * 3];
            let py = base_positions[i * 3 + 1];
            let pz = base_positions[i * 3 + 2];
            let pad = vertex_morph_pad[i];
            let lo = [px - pad, py - pad, pz - pad];
            let hi = [px + pad, py + pad, pz + pad];
            let base = i * 4;
            let mut bound_any = false;
            for k in 0..4 {
                let s = vertex_slots[base + k];
                let w = vertex_weights[base + k];
                if s >= 0 && w > 0.0 {
                    extend_aabb(&mut slot_bounds[s as usize], lo, hi);
                    bound_any = true;
                }
            }
            if !bound_any {
                extend_aabb(&mut unbound_bounds, lo, hi);
            }
        }

        let mut flags = 0;
        if pos_morph.delta_count() > 0 {
            flags |= FLAG_HAS_POS_MORPH;
        }
        if norm_morph.delta_count() > 0 {
            flags |= FLAG_HAS_NORM_MORPH;
        }
        if uv_morph.delta_count() > 0 {
            flags |= FLAG_HAS_UV_MORPH;
        }
        if has_sdef {
            flags |= FLAG_HAS_SDEF;
        }

        log::info!(
            "PZ GPU skin cache built: {} verts, {} palette slots, {} gpu morphs (pos={}, norm={}, uv={})",
            vertex_count,
            palette_entries.len(),
            gpu_morph_indices.len(),
            pos_morph.delta_count(),
            norm_morph.delta_count(),
            uv_morph.delta_count()
        );

        Self {
            vertex_count,
            base_positions,
            base_normals,
            base_uvs,
            palette_entries,
            vertex_slots,
            vertex_weights,
            slot_bounds,
            unbound_bounds,
            gpu_morph_indices,
            pos_morph,
            norm_morph,
            uv_morph,
            flags,
        }
    }

    pub fn palette_slot_count(&self) -> usize {
        self.palette_entries.len()
    }

    pub fn gpu_morph_count(&self) -> usize {
        self.gpu_morph_indices.len()
    }

    /// Pack per-frame mirrored palette into `out` (`palette_slot_count * 24` floats)
    /// and optionally compute conservative mirrored AABB `[minX, minY, minZ, maxX, maxY, maxZ]`.
    pub fn pack_palette_mirrored(
        &self,
        bone_matrices: &[Mat4],
        out: &mut [f32],
        bounds_out: Option<&mut [f32; 6]>,
    ) {
        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];
        let want_bounds = bounds_out.is_some();

        if want_bounds {
            if let Some((lo, hi)) = self.unbound_bounds {
                for a in 0..3 {
                    bmin[a] = bmin[a].min(lo[a]);
                    bmax[a] = bmax[a].max(hi[a]);
                }
            }
        }

        for (slot_idx, &(bone, bind)) in self.palette_entries.iter().enumerate() {
            let bone_mat = if bone < 0 {
                Mat4::IDENTITY
            } else {
                bone_matrices
                    .get(bone as usize)
                    .copied()
                    .unwrap_or(Mat4::IDENTITY)
            };
            let m = bone_mat * bind;
            let m3 = Mat3::from_mat4(m);
            let det = m3.determinant();
            let n_mat = if det.abs() > 1e-12 && det.is_finite() {
                m3.inverse().transpose()
            } else {
                m3
            };

            // Row-major 3x4 position matrix conjugated by S_x = diag(-1, 1, 1, 1).
            let r0 = [m.x_axis.x, -m.y_axis.x, -m.z_axis.x, -m.w_axis.x];
            let r1 = [-m.x_axis.y, m.y_axis.y, m.z_axis.y, m.w_axis.y];
            let r2 = [-m.x_axis.z, m.y_axis.z, m.z_axis.z, m.w_axis.z];

            // Row-major 3x3 inverse-transpose normal matrix conjugated by S_x = diag(-1, 1, 1).
            let nr0 = [n_mat.x_axis.x, -n_mat.y_axis.x, -n_mat.z_axis.x, 0.0];
            let nr1 = [-n_mat.x_axis.y, n_mat.y_axis.y, n_mat.z_axis.y, 0.0];
            let nr2 = [-n_mat.x_axis.z, n_mat.y_axis.z, n_mat.z_axis.z, 0.0];

            let base = slot_idx * GPU_PALETTE_FLOATS_PER_SLOT;
            out[base..base + 4].copy_from_slice(&r0);
            out[base + 4..base + 8].copy_from_slice(&r1);
            out[base + 8..base + 12].copy_from_slice(&r2);
            out[base + 12..base + 16].copy_from_slice(&nr0);
            out[base + 16..base + 20].copy_from_slice(&nr1);
            out[base + 20..base + 24].copy_from_slice(&nr2);

            if want_bounds {
                if let Some((lo, hi)) = self.slot_bounds[slot_idx] {
                    // Arvo's fast AABB transform by affine 3x4 rows [r0, r1, r2].
                    let rows = [r0, r1, r2];
                    for axis in 0..3 {
                        let row = rows[axis];
                        let mut mn = row[3];
                        let mut mx = row[3];
                        for c in 0..3 {
                            let a = row[c] * lo[c];
                            let b = row[c] * hi[c];
                            if a < b {
                                mn += a;
                                mx += b;
                            } else {
                                mn += b;
                                mx += a;
                            }
                        }
                        if mn < bmin[axis] {
                            bmin[axis] = mn;
                        }
                        if mx > bmax[axis] {
                            bmax[axis] = mx;
                        }
                    }
                }
            }
        }

        if let Some(b_out) = bounds_out {
            if bmin[0].is_finite() {
                b_out[0] = bmin[0];
                b_out[1] = bmin[1];
                b_out[2] = bmin[2];
                b_out[3] = bmax[0];
                b_out[4] = bmax[1];
                b_out[5] = bmax[2];
            } else {
                *b_out = [0.0; 6];
            }
        }
    }

    /// CPU reference evaluation of the exact GPU shader math (for unit testing).
    #[cfg(test)]
    pub fn evaluate_reference(
        &self,
        palette: &[f32],
        morph_weights: &[f32],
    ) -> (Vec<Vec3>, Vec<Vec3>, Vec<[f32; 2]>) {
        let mut out_pos = Vec::with_capacity(self.vertex_count);
        let mut out_norm = Vec::with_capacity(self.vertex_count);
        let mut out_uv = Vec::with_capacity(self.vertex_count);
        for v in 0..self.vertex_count {
            let mut p = Vec3::new(
                self.base_positions[v * 3],
                self.base_positions[v * 3 + 1],
                self.base_positions[v * 3 + 2],
            );
            let mut n = Vec3::new(
                self.base_normals[v * 3],
                self.base_normals[v * 3 + 1],
                self.base_normals[v * 3 + 2],
            );
            let mut uv = [self.base_uvs[v * 2], self.base_uvs[v * 2 + 1]];

            if !self.pos_morph.ranges.is_empty() {
                let start = self.pos_morph.ranges[v * 2] as usize;
                let count = self.pos_morph.ranges[v * 2 + 1] as usize;
                for i in start..start + count {
                    let w = morph_weights[self.pos_morph.ids[i] as usize];
                    if w != 0.0 {
                        p.x += self.pos_morph.deltas[i * 3] * w;
                        p.y += self.pos_morph.deltas[i * 3 + 1] * w;
                        p.z += self.pos_morph.deltas[i * 3 + 2] * w;
                    }
                }
            }
            if !self.norm_morph.ranges.is_empty() {
                let start = self.norm_morph.ranges[v * 2] as usize;
                let count = self.norm_morph.ranges[v * 2 + 1] as usize;
                for i in start..start + count {
                    let w = morph_weights[self.norm_morph.ids[i] as usize];
                    if w != 0.0 {
                        n.x += self.norm_morph.deltas[i * 3] * w;
                        n.y += self.norm_morph.deltas[i * 3 + 1] * w;
                        n.z += self.norm_morph.deltas[i * 3 + 2] * w;
                    }
                }
                n = n.normalize_or_zero();
            }
            if !self.uv_morph.ranges.is_empty() {
                let start = self.uv_morph.ranges[v * 2] as usize;
                let count = self.uv_morph.ranges[v * 2 + 1] as usize;
                for i in start..start + count {
                    let w = morph_weights[self.uv_morph.ids[i] as usize];
                    if w != 0.0 {
                        uv[0] += self.uv_morph.deltas[i * 2] * w;
                        uv[1] += self.uv_morph.deltas[i * 2 + 1] * w;
                    }
                }
            }

            let base = v * 4;
            let mut sp = Vec3::ZERO;
            let mut sn = Vec3::ZERO;
            let mut wsum = 0.0f32;
            for k in 0..4 {
                let w = self.vertex_weights[base + k];
                if w == 0.0 {
                    continue;
                }
                wsum += w;
                let s = self.vertex_slots[base + k];
                if s < 0 {
                    sp += p * w;
                    sn += n * w;
                } else {
                    let pb = s as usize * GPU_PALETTE_FLOATS_PER_SLOT;
                    let r0 = &palette[pb..pb + 4];
                    let r1 = &palette[pb + 4..pb + 8];
                    let r2 = &palette[pb + 8..pb + 12];
                    let nr0 = &palette[pb + 12..pb + 16];
                    let nr1 = &palette[pb + 16..pb + 20];
                    let nr2 = &palette[pb + 20..pb + 24];
                    let tp = Vec3::new(
                        r0[0] * p.x + r0[1] * p.y + r0[2] * p.z + r0[3],
                        r1[0] * p.x + r1[1] * p.y + r1[2] * p.z + r1[3],
                        r2[0] * p.x + r2[1] * p.y + r2[2] * p.z + r2[3],
                    );
                    let tn = Vec3::new(
                        nr0[0] * n.x + nr0[1] * n.y + nr0[2] * n.z,
                        nr1[0] * n.x + nr1[1] * n.y + nr1[2] * n.z,
                        nr2[0] * n.x + nr2[1] * n.y + nr2[2] * n.z,
                    );
                    sp += tp * w;
                    sn += tn * w;
                }
            }
            if wsum <= 0.0 {
                sp = p;
                sn = n;
            }
            out_pos.push(sp);
            out_norm.push(sn.normalize_or_zero());
            out_uv.push(uv);
        }
        (out_pos, out_norm, out_uv)
    }
}

#[inline]
fn sanitize_bone(bone: i32, bone_count: usize) -> i32 {
    if bone >= 0 && (bone as usize) < bone_count {
        bone
    } else {
        -1
    }
}

#[inline]
fn extend_aabb(dst: &mut Option<([f32; 3], [f32; 3])>, lo: [f32; 3], hi: [f32; 3]) {
    match dst {
        Some((mn, mx)) => {
            for a in 0..3 {
                if lo[a] < mn[a] {
                    mn[a] = lo[a];
                }
                if hi[a] > mx[a] {
                    mx[a] = hi[a];
                }
            }
        }
        None => *dst = Some((lo, hi)),
    }
}

fn flatten_csr_3(per_vertex: Vec<Vec<(i32, [f32; 3])>>, vertex_count: usize) -> CsrMorphTable {
    if per_vertex.is_empty() {
        return CsrMorphTable::empty();
    }
    let total: usize = per_vertex.iter().map(|v| v.len()).sum();
    if total == 0 {
        return CsrMorphTable::empty();
    }
    let mut ranges = Vec::with_capacity(vertex_count * 2);
    let mut ids = Vec::with_capacity(total);
    let mut deltas = Vec::with_capacity(total * 3);
    for entries in per_vertex {
        ranges.push(ids.len() as i32);
        ranges.push(entries.len() as i32);
        for (id, d) in entries {
            ids.push(id);
            deltas.push(d[0]);
            deltas.push(d[1]);
            deltas.push(d[2]);
        }
    }
    CsrMorphTable {
        ranges,
        ids,
        deltas,
    }
}

fn flatten_csr_2(per_vertex: Vec<Vec<(i32, [f32; 2])>>, vertex_count: usize) -> CsrMorphTable {
    if per_vertex.is_empty() {
        return CsrMorphTable::empty();
    }
    let total: usize = per_vertex.iter().map(|v| v.len()).sum();
    if total == 0 {
        return CsrMorphTable::empty();
    }
    let mut ranges = Vec::with_capacity(vertex_count * 2);
    let mut ids = Vec::with_capacity(total);
    let mut deltas = Vec::with_capacity(total * 2);
    for entries in per_vertex {
        ranges.push(ids.len() as i32);
        ranges.push(entries.len() as i32);
        for (id, d) in entries {
            ids.push(id);
            deltas.push(d[0]);
            deltas.push(d[1]);
        }
    }
    CsrMorphTable {
        ranges,
        ids,
        deltas,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::MmdModel;
    use crate::morph::{Morph, UvMorphOffset, VertexMorphOffset};
    use crate::skeleton::BoneLink;
    use glam::{Quat, Vec2, Vec4};

    #[test]
    fn gpu_skin_cache_matches_cpu_vrm_with_non_uniform_scale_and_morphs() {
        let mut model = MmdModel::new();
        model.set_vrm(true);
        for i in 0..3 {
            let mut b = BoneLink::new(format!("b{i}"));
            b.initial_position = Vec3::new(i as f32 * 0.25, i as f32 * 0.4, 0.0);
            model.bone_manager.add_bone(b);
        }

        let bind_a = Arc::new(vec![
            Mat4::from_translation(Vec3::new(0.1, -0.2, 0.05)),
            Mat4::from_scale_rotation_translation(
                Vec3::new(1.0, 0.8, 1.2),
                Quat::from_rotation_z(0.25),
                Vec3::new(-0.15, 0.1, 0.2),
            ),
        ]);
        let bind_b = Arc::new(vec![
            Mat4::from_translation(Vec3::new(-0.3, 0.4, -0.1)),
            Mat4::from_rotation_x(-0.35),
        ]);

        let verts = vec![
            RuntimeVertex {
                position: Vec3::new(0.2, 0.5, -0.1),
                normal: Vec3::new(0.3, 0.8, 0.5).normalize(),
                uv: Vec2::new(0.25, 0.75),
            },
            RuntimeVertex {
                position: Vec3::new(-0.4, 1.1, 0.3),
                normal: Vec3::new(-0.6, 0.5, 0.6).normalize(),
                uv: Vec2::new(0.5, 0.5),
            },
            RuntimeVertex {
                position: Vec3::new(0.05, 0.2, 0.4),
                normal: Vec3::new(0.0, 1.0, 0.0),
                uv: Vec2::new(0.1, 0.9),
            },
        ];
        let weights = vec![
            VertexWeight::VrmBdef4 {
                bones: [0, 1, 0, 0],
                weights: [0.6, 0.4, 0.0, 0.0],
                joints: [0, 1, 0, 0],
                binds: bind_a.clone(),
            },
            VertexWeight::VrmBdef4 {
                bones: [1, 2, 0, 0],
                weights: [0.3, 0.7, 0.0, 0.0],
                joints: [0, 1, 0, 0],
                binds: bind_b.clone(),
            },
            VertexWeight::Bdef1 { bone: 2 },
        ];
        model.update_positions = verts.iter().map(|v| v.position).collect();
        model.update_normals = verts.iter().map(|v| v.normal).collect();
        model.update_uvs = verts.iter().map(|v| v.uv).collect();
        model.vertices = Arc::new(verts);
        model.indices = Arc::new(vec![0, 1, 2]);
        model.weights = Arc::new(weights);

        let mut vm = Morph::new("face_smile".into(), MorphType::Vertex);
        vm.vertex_offsets = Arc::new(vec![VertexMorphOffset {
            vertex_index: 0,
            offset: Vec3::new(0.05, -0.02, 0.03),
        }]);
        vm.normal_offsets = Arc::new(vec![VertexMorphOffset {
            vertex_index: 0,
            offset: Vec3::new(0.1, 0.05, -0.08),
        }]);
        model.morph_manager.add_morph(vm);

        let mut um = Morph::new("uv_shift".into(), MorphType::Uv);
        um.uv_offsets = Arc::new(vec![UvMorphOffset {
            vertex_index: 1,
            offset: Vec4::new(0.125, -0.25, 0.0, 0.0),
        }]);
        model.morph_manager.add_morph(um);
        model.morph_manager.set_vertex_count(3);
        model.morph_manager.set_morph_weight(0, 0.75);
        model.morph_manager.set_morph_weight(1, 0.5);

        // Apply non-uniform bone transforms.
        if let Some(b0) = model.bone_manager.get_bone_mut(0) {
            b0.animation_rotate = Quat::from_rotation_y(0.4);
            b0.animation_scale = Vec3::new(1.2, 0.85, 1.0);
        }
        if let Some(b1) = model.bone_manager.get_bone_mut(1) {
            b1.animation_translate = Vec3::new(0.1, 0.2, -0.05);
            b1.animation_rotate = Quat::from_rotation_x(-0.5);
            b1.animation_scale = Vec3::new(0.9, 1.3, 0.95);
        }
        if let Some(b2) = model.bone_manager.get_bone_mut(2) {
            b2.animation_rotate = Quat::from_rotation_z(0.6);
        }
        model.bone_manager.update_transforms(false);
        model.bone_manager.update_transforms(true);

        // CPU reference path.
        model.update_morph_animation();
        model.update();

        // GPU cache path.
        let cache = model.ensure_gpu_skin_cache();
        let mut palette = vec![0.0f32; cache.palette_slot_count() * GPU_PALETTE_FLOATS_PER_SLOT];
        let mut bounds = [0.0f32; 6];
        let bone_mats = model.bone_manager.get_skinning_matrices();
        cache.pack_palette_mirrored(bone_mats, &mut palette, Some(&mut bounds));

        let mut morph_w = vec![0.0f32; cache.gpu_morph_count()];
        model.copy_pz_gpu_morph_weights(&mut morph_w);

        let (gpu_pos, gpu_norm, gpu_uv) = cache.evaluate_reference(&palette, &morph_w);
        for i in 0..3 {
            let cpu_p = model.update_positions[i];
            let cpu_p_mirrored = Vec3::new(-cpu_p.x, cpu_p.y, cpu_p.z);
            let cpu_n = model.update_normals[i];
            let cpu_n_mirrored = Vec3::new(-cpu_n.x, cpu_n.y, cpu_n.z);
            let cpu_uv = model.update_uvs[i];

            assert!(
                (gpu_pos[i] - cpu_p_mirrored).length() < 1e-4,
                "pos mismatch at v{i}: gpu={:?} cpu={:?}",
                gpu_pos[i],
                cpu_p_mirrored
            );
            assert!(
                gpu_norm[i].dot(cpu_n_mirrored) > 0.9999,
                "norm mismatch at v{i}: gpu={:?} cpu={:?}",
                gpu_norm[i],
                cpu_n_mirrored
            );
            assert!(
                (gpu_uv[i][0] - cpu_uv.x).abs() < 1e-5 && (gpu_uv[i][1] - cpu_uv.y).abs() < 1e-5,
                "uv mismatch at v{i}: gpu={:?} cpu={:?}",
                gpu_uv[i],
                cpu_uv
            );
            // Conservative bounds must enclose every vertex.
            assert!(bounds[0] <= gpu_pos[i].x + 1e-4 && gpu_pos[i].x <= bounds[3] + 1e-4);
            assert!(bounds[1] <= gpu_pos[i].y + 1e-4 && gpu_pos[i].y <= bounds[4] + 1e-4);
            assert!(bounds[2] <= gpu_pos[i].z + 1e-4 && gpu_pos[i].z <= bounds[5] + 1e-4);
        }
    }
}
