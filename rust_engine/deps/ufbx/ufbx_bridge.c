#include "ufbx_bridge.h"
#include "ufbx.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct ufbx_bridge_scene {
    ufbx_scene *scene;
};

typedef struct bridge_mesh_alloc {
    ufbx_bridge_vertex *vertices;
    uint32_t *indices;
    ufbx_bridge_part *parts;
    ufbx_bridge_cluster *clusters;
    ufbx_bridge_blend_channel *channels;
    uint32_t **channel_cps;
    float **channel_pos;
    float **channel_nrm;
    uint32_t channel_count;
} bridge_mesh_alloc;

static void write_mat4(const ufbx_matrix *m, float out[16]) {
    out[0] = (float)m->cols[0].x;
    out[1] = (float)m->cols[0].y;
    out[2] = (float)m->cols[0].z;
    out[3] = 0.0f;
    out[4] = (float)m->cols[1].x;
    out[5] = (float)m->cols[1].y;
    out[6] = (float)m->cols[1].z;
    out[7] = 0.0f;
    out[8] = (float)m->cols[2].x;
    out[9] = (float)m->cols[2].y;
    out[10] = (float)m->cols[2].z;
    out[11] = 0.0f;
    out[12] = (float)m->cols[3].x;
    out[13] = (float)m->cols[3].y;
    out[14] = (float)m->cols[3].z;
    out[15] = 1.0f;
}

static int32_t find_texture_index(const ufbx_scene *scene, const ufbx_texture *tex) {
    if (!tex) return -1;
    // Follow layered texture to first concrete file texture if present
    while (tex && tex->type == UFBX_TEXTURE_LAYERED && tex->layers.count > 0) {
        tex = tex->layers.data[0].texture;
    }
    if (!tex) return -1;
    for (size_t i = 0; i < scene->textures.count; i++) {
        if (scene->textures.data[i] == tex) return (int32_t)i;
    }
    return -1;
}

static int32_t find_material_index(const ufbx_scene *scene, const ufbx_material *mat) {
    if (!mat) return -1;
    for (size_t i = 0; i < scene->materials.count; i++) {
        if (scene->materials.data[i] == mat) return (int32_t)i;
    }
    return -1;
}

ufbx_bridge_scene *ufbx_bridge_load_file(
    const char *path,
    char *err_buf,
    size_t err_cap
) {
    if (!path) return NULL;
    ufbx_load_opts opts;
    memset(&opts, 0, sizeof(opts));
    opts.target_axes = ufbx_axes_right_handed_y_up;
    opts.target_unit_meters = 1.0f;
    opts.space_conversion = UFBX_SPACE_CONVERSION_MODIFY_GEOMETRY;
    opts.generate_missing_normals = true;
    opts.evaluate_skinning = false;
    opts.ignore_animation = true;

    ufbx_error err;
    ufbx_scene *scene = ufbx_load_file(path, &opts, &err);
    if (!scene) {
        if (err_buf && err_cap > 0) {
            ufbx_format_error(err_buf, err_cap, &err);
        }
        return NULL;
    }
    ufbx_bridge_scene *wrap = (ufbx_bridge_scene *)malloc(sizeof(ufbx_bridge_scene));
    if (!wrap) {
        ufbx_free_scene(scene);
        return NULL;
    }
    wrap->scene = scene;
    return wrap;
}

void ufbx_bridge_free_scene(ufbx_bridge_scene *scene) {
    if (!scene) return;
    if (scene->scene) ufbx_free_scene(scene->scene);
    free(scene);
}

uint32_t ufbx_bridge_version(const ufbx_bridge_scene *scene) {
    return scene && scene->scene ? scene->scene->metadata.version : 0;
}

uint8_t ufbx_bridge_is_ascii(const ufbx_bridge_scene *scene) {
    return scene && scene->scene && scene->scene->metadata.ascii ? 1 : 0;
}

ufbx_bridge_str ufbx_bridge_creator(const ufbx_bridge_scene *scene) {
    ufbx_bridge_str s = { "", 0 };
    if (scene && scene->scene) {
        s.data = scene->scene->metadata.creator.data;
        s.length = scene->scene->metadata.creator.length;
    }
    return s;
}

double ufbx_bridge_original_unit_meters(const ufbx_bridge_scene *scene) {
    return scene && scene->scene ? scene->scene->settings.unit_meters : 1.0;
}

size_t ufbx_bridge_node_count(const ufbx_bridge_scene *scene) {
    return scene && scene->scene ? scene->scene->nodes.count : 0;
}

size_t ufbx_bridge_mesh_count(const ufbx_bridge_scene *scene) {
    return scene && scene->scene ? scene->scene->meshes.count : 0;
}

size_t ufbx_bridge_material_count(const ufbx_bridge_scene *scene) {
    return scene && scene->scene ? scene->scene->materials.count : 0;
}

size_t ufbx_bridge_texture_count(const ufbx_bridge_scene *scene) {
    return scene && scene->scene ? scene->scene->textures.count : 0;
}

int ufbx_bridge_get_node(const ufbx_bridge_scene *scene, size_t index, ufbx_bridge_node_info *out) {
    if (!scene || !scene->scene || !out || index >= scene->scene->nodes.count) return 0;
    const ufbx_node *n = scene->scene->nodes.data[index];
    memset(out, 0, sizeof(*out));
    out->name.data = n->name.data;
    out->name.length = n->name.length;
    out->parent_index = n->parent ? (int32_t)n->parent->typed_id : -1;
    out->mesh_index = n->mesh ? (int32_t)n->mesh->typed_id : -1;
    out->is_root = n->is_root ? 1 : 0;
    out->has_bone = n->bone ? 1 : 0;
    out->has_geometry_transform = n->has_geometry_transform ? 1 : 0;
    write_mat4(&n->node_to_world, out->node_to_world);
    write_mat4(&n->geometry_to_world, out->geometry_to_world);
    out->local_translation[0] = (float)n->local_transform.translation.x;
    out->local_translation[1] = (float)n->local_transform.translation.y;
    out->local_translation[2] = (float)n->local_transform.translation.z;
    out->local_rotation[0] = (float)n->local_transform.rotation.x;
    out->local_rotation[1] = (float)n->local_transform.rotation.y;
    out->local_rotation[2] = (float)n->local_transform.rotation.z;
    out->local_rotation[3] = (float)n->local_transform.rotation.w;
    out->local_scale[0] = (float)n->local_transform.scale.x;
    out->local_scale[1] = (float)n->local_transform.scale.y;
    out->local_scale[2] = (float)n->local_transform.scale.z;
    return 1;
}

int ufbx_bridge_get_material(const ufbx_bridge_scene *scene, size_t index, ufbx_bridge_material_info *out) {
    if (!scene || !scene->scene || !out || index >= scene->scene->materials.count) return 0;
    const ufbx_material *m = scene->scene->materials.data[index];
    memset(out, 0, sizeof(*out));
    out->name.data = m->name.data;
    out->name.length = m->name.length;

    // Base color & texture: prefer PBR, fall back to FBX diffuse
    if (m->pbr.base_color.has_value) {
        out->base_color[0] = (float)m->pbr.base_color.value_vec4.x;
        out->base_color[1] = (float)m->pbr.base_color.value_vec4.y;
        out->base_color[2] = (float)m->pbr.base_color.value_vec4.z;
        out->base_color[3] = (float)m->pbr.base_color.value_vec4.w;
    } else if (m->fbx.diffuse_color.has_value) {
        float f = m->fbx.diffuse_factor.has_value ? (float)m->fbx.diffuse_factor.value_real : 1.0f;
        out->base_color[0] = (float)m->fbx.diffuse_color.value_vec3.x * f;
        out->base_color[1] = (float)m->fbx.diffuse_color.value_vec3.y * f;
        out->base_color[2] = (float)m->fbx.diffuse_color.value_vec3.z * f;
        out->base_color[3] = 1.0f;
    } else {
        out->base_color[0] = 1.0f;
        out->base_color[1] = 1.0f;
        out->base_color[2] = 1.0f;
        out->base_color[3] = 1.0f;
    }

    const ufbx_texture *base_tex = m->pbr.base_color.texture ? m->pbr.base_color.texture : m->fbx.diffuse_color.texture;
    out->base_tex_index = find_texture_index(scene->scene, base_tex);

    // Normal map
    const ufbx_texture *normal_tex = m->pbr.normal_map.texture;
    if (!normal_tex) normal_tex = m->fbx.normal_map.texture;
    if (!normal_tex) normal_tex = m->fbx.bump.texture;
    out->normal_tex_index = find_texture_index(scene->scene, normal_tex);

    // Emission
    const ufbx_texture *emi_tex = m->pbr.emission_color.texture ? m->pbr.emission_color.texture : m->fbx.emission_color.texture;
    out->emission_tex_index = find_texture_index(scene->scene, emi_tex);
    if (m->pbr.emission_color.has_value) {
        out->emission_color[0] = (float)m->pbr.emission_color.value_vec3.x;
        out->emission_color[1] = (float)m->pbr.emission_color.value_vec3.y;
        out->emission_color[2] = (float)m->pbr.emission_color.value_vec3.z;
        out->emission_factor = m->pbr.emission_factor.has_value ? (float)m->pbr.emission_factor.value_real : 1.0f;
    } else if (m->fbx.emission_color.has_value) {
        out->emission_color[0] = (float)m->fbx.emission_color.value_vec3.x;
        out->emission_color[1] = (float)m->fbx.emission_color.value_vec3.y;
        out->emission_color[2] = (float)m->fbx.emission_color.value_vec3.z;
        out->emission_factor = m->fbx.emission_factor.has_value ? (float)m->fbx.emission_factor.value_real : 1.0f;
    } else {
        out->emission_factor = 0.0f;
    }

    // Specular / Roughness / Metallic
    if (m->fbx.specular_color.has_value) {
        out->specular_color[0] = (float)m->fbx.specular_color.value_vec3.x;
        out->specular_color[1] = (float)m->fbx.specular_color.value_vec3.y;
        out->specular_color[2] = (float)m->fbx.specular_color.value_vec3.z;
    } else {
        out->specular_color[0] = 1.0f;
        out->specular_color[1] = 1.0f;
        out->specular_color[2] = 1.0f;
    }
    out->specular_factor = m->fbx.specular_factor.has_value ? (float)m->fbx.specular_factor.value_real : 0.0f;
    out->roughness = m->pbr.roughness.has_value ? (float)m->pbr.roughness.value_real : 0.8f;
    out->metallic = m->pbr.metalness.has_value ? (float)m->pbr.metalness.value_real : 0.0f;

    // Opacity
    float opacity = 1.0f;
    if (m->pbr.opacity.has_value) {
        opacity = (float)m->pbr.opacity.value_real;
    } else if (m->fbx.transparency_factor.has_value) {
        float tf = (float)m->fbx.transparency_factor.value_real;
        // Maya/Blender sometimes author transparency_factor = 1 with black color -> fully opaque;
        // ufbx computes pbr.opacity cleanly in most cases, only clamp if clearly transparent.
        if (m->fbx.transparency_color.has_value) {
            float lum = (float)(m->fbx.transparency_color.value_vec3.x + m->fbx.transparency_color.value_vec3.y + m->fbx.transparency_color.value_vec3.z) / 3.0f;
            opacity = 1.0f - tf * lum;
        }
    }
    if (opacity < 0.0f) opacity = 0.0f;
    if (opacity > 1.0f) opacity = 1.0f;
    out->opacity = opacity;
    out->double_sided = m->features.double_sided.enabled ? 1 : 0;
    return 1;
}

int ufbx_bridge_get_texture(const ufbx_bridge_scene *scene, size_t index, ufbx_bridge_texture_info *out) {
    if (!scene || !scene->scene || !out || index >= scene->scene->textures.count) return 0;
    const ufbx_texture *t = scene->scene->textures.data[index];
    memset(out, 0, sizeof(*out));
    out->name.data = t->name.data;
    out->name.length = t->name.length;
    out->filename.data = t->filename.data;
    out->filename.length = t->filename.length;
    out->relative_filename.data = t->relative_filename.data;
    out->relative_filename.length = t->relative_filename.length;
    out->content_data = (const uint8_t *)t->content.data;
    out->content_size = t->content.size;
    return 1;
}

static void pick_top4_weights(
    const ufbx_skin_deformer *skin,
    uint32_t control_point,
    uint16_t out_joints[4],
    float out_weights[4]
) {
    out_joints[0] = out_joints[1] = out_joints[2] = out_joints[3] = 0;
    out_weights[0] = out_weights[1] = out_weights[2] = out_weights[3] = 0.0f;
    if (!skin || control_point >= skin->vertices.count) return;
    ufbx_skin_vertex sv = skin->vertices.data[control_point];
    for (uint32_t k = 0; k < sv.num_weights; k++) {
        ufbx_skin_weight sw = skin->weights.data[sv.weight_begin + k];
        float w = (float)sw.weight;
        if (!isfinite(w) || w <= 1e-6f || sw.cluster_index >= skin->clusters.count) continue;
        // Insert into descending top-4 slots
        for (int s = 0; s < 4; s++) {
            if (w > out_weights[s]) {
                for (int j = 3; j > s; j--) {
                    out_weights[j] = out_weights[j - 1];
                    out_joints[j] = out_joints[j - 1];
                }
                out_weights[s] = w;
                out_joints[s] = (uint16_t)sw.cluster_index;
                break;
            }
        }
    }
    float sum = out_weights[0] + out_weights[1] + out_weights[2] + out_weights[3];
    if (sum > 1e-8f) {
        float inv = 1.0f / sum;
        for (int s = 0; s < 4; s++) out_weights[s] *= inv;
    } else if (skin->clusters.count > 0) {
        out_joints[0] = 0;
        out_weights[0] = 1.0f;
    }
}

int ufbx_bridge_extract_node_mesh(
    const ufbx_bridge_scene *scene,
    size_t node_index,
    ufbx_bridge_mesh_data *out
) {
    if (!scene || !scene->scene || !out || node_index >= scene->scene->nodes.count) return 0;
    const ufbx_node *node = scene->scene->nodes.data[node_index];
    const ufbx_mesh *mesh = node->mesh;
    if (!mesh) return 0;

    memset(out, 0, sizeof(*out));
    out->name.data = mesh->name.data;
    out->name.length = mesh->name.length;

    bridge_mesh_alloc *alloc = (bridge_mesh_alloc *)calloc(1, sizeof(bridge_mesh_alloc));
    if (!alloc) return 0;
    out->_internal = alloc;

    const ufbx_skin_deformer *skin = mesh->skin_deformers.count > 0 ? mesh->skin_deformers.data[0] : NULL;
    if (skin && skin->clusters.count > 0) {
        out->has_skin = 1;
        alloc->clusters = (ufbx_bridge_cluster *)calloc(skin->clusters.count, sizeof(ufbx_bridge_cluster));
        if (!alloc->clusters) { ufbx_bridge_free_mesh(out); return 0; }
        for (size_t ci = 0; ci < skin->clusters.count; ci++) {
            const ufbx_skin_cluster *cl = skin->clusters.data[ci];
            alloc->clusters[ci].bone_node_index = cl->bone_node ? (int32_t)cl->bone_node->typed_id : -1;
            write_mat4(&cl->geometry_to_bone, alloc->clusters[ci].geometry_to_bone);
        }
        out->cluster_count = (uint32_t)skin->clusters.count;
        out->clusters = alloc->clusters;
    }

    // Count total triangles across material parts (or all faces if no material_parts)
    size_t num_parts = mesh->material_parts.count > 0 ? mesh->material_parts.count : 1;
    size_t total_tris = 0;
    if (mesh->material_parts.count > 0) {
        for (size_t pi = 0; pi < mesh->material_parts.count; pi++) {
            total_tris += mesh->material_parts.data[pi].num_triangles;
        }
    } else {
        total_tris = mesh->num_triangles;
    }

    if (total_tris > 0) {
        size_t total_indices = total_tris * 3;
        ufbx_bridge_vertex *raw_verts = (ufbx_bridge_vertex *)malloc(total_indices * sizeof(ufbx_bridge_vertex));
        uint32_t *tri_buf = (uint32_t *)malloc((mesh->max_face_triangles * 3 + 3) * sizeof(uint32_t));
        alloc->parts = (ufbx_bridge_part *)calloc(num_parts, sizeof(ufbx_bridge_part));
        if (!raw_verts || !tri_buf || !alloc->parts) {
            free(raw_verts);
            free(tri_buf);
            ufbx_bridge_free_mesh(out);
            return 0;
        }

        size_t cursor = 0;
        size_t emitted_parts = 0;
        for (size_t pi = 0; pi < num_parts; pi++) {
            uint32_t begin = (uint32_t)cursor;
            int32_t mat_idx = -1;
            if (mesh->material_parts.count > 0) {
                const ufbx_mesh_part *part = &mesh->material_parts.data[pi];
                if (part->num_triangles == 0) continue;
                if (part->index < mesh->materials.count) {
                    mat_idx = find_material_index(scene->scene, mesh->materials.data[part->index]);
                } else if (node->materials.count > part->index) {
                    mat_idx = find_material_index(scene->scene, node->materials.data[part->index]);
                }
                for (size_t fi = 0; fi < part->face_indices.count; fi++) {
                    ufbx_face face = mesh->faces.data[part->face_indices.data[fi]];
                    uint32_t ntris = ufbx_triangulate_face(tri_buf, mesh->max_face_triangles * 3, mesh, face);
                    for (uint32_t t = 0; t < ntris * 3; t++) {
                        uint32_t ix = tri_buf[t];
                        ufbx_vec3 pos = ufbx_get_vertex_vec3(&mesh->vertex_position, ix);
                        ufbx_vec3 nrm = mesh->vertex_normal.exists ? ufbx_get_vertex_vec3(&mesh->vertex_normal, ix) : (ufbx_vec3){ 0.0, 1.0, 0.0 };
                        ufbx_vec2 uv = mesh->vertex_uv.exists ? ufbx_get_vertex_vec2(&mesh->vertex_uv, ix) : (ufbx_vec2){ 0.0, 0.0 };
                        uint32_t cp = mesh->vertex_indices.data[ix];

                        ufbx_bridge_vertex v;
                        memset(&v, 0, sizeof(v));
                        v.position[0] = (float)pos.x;
                        v.position[1] = (float)pos.y;
                        v.position[2] = (float)pos.z;
                        v.normal[0] = (float)nrm.x;
                        v.normal[1] = (float)nrm.y;
                        v.normal[2] = (float)nrm.z;
                        v.uv[0] = (float)uv.x;
                        v.uv[1] = (float)uv.y;
                        v.control_point = cp;
                        if (out->has_skin) {
                            pick_top4_weights(skin, cp, v.joints, v.weights);
                        }
                        raw_verts[cursor++] = v;
                    }
                }
            } else {
                if (mesh->materials.count > 0) {
                    mat_idx = find_material_index(scene->scene, mesh->materials.data[0]);
                } else if (node->materials.count > 0) {
                    mat_idx = find_material_index(scene->scene, node->materials.data[0]);
                }
                for (size_t fi = 0; fi < mesh->faces.count; fi++) {
                    ufbx_face face = mesh->faces.data[fi];
                    uint32_t ntris = ufbx_triangulate_face(tri_buf, mesh->max_face_triangles * 3, mesh, face);
                    for (uint32_t t = 0; t < ntris * 3; t++) {
                        uint32_t ix = tri_buf[t];
                        ufbx_vec3 pos = ufbx_get_vertex_vec3(&mesh->vertex_position, ix);
                        ufbx_vec3 nrm = mesh->vertex_normal.exists ? ufbx_get_vertex_vec3(&mesh->vertex_normal, ix) : (ufbx_vec3){ 0.0, 1.0, 0.0 };
                        ufbx_vec2 uv = mesh->vertex_uv.exists ? ufbx_get_vertex_vec2(&mesh->vertex_uv, ix) : (ufbx_vec2){ 0.0, 0.0 };
                        uint32_t cp = mesh->vertex_indices.data[ix];

                        ufbx_bridge_vertex v;
                        memset(&v, 0, sizeof(v));
                        v.position[0] = (float)pos.x;
                        v.position[1] = (float)pos.y;
                        v.position[2] = (float)pos.z;
                        v.normal[0] = (float)nrm.x;
                        v.normal[1] = (float)nrm.y;
                        v.normal[2] = (float)nrm.z;
                        v.uv[0] = (float)uv.x;
                        v.uv[1] = (float)uv.y;
                        v.control_point = cp;
                        if (out->has_skin) {
                            pick_top4_weights(skin, cp, v.joints, v.weights);
                        }
                        raw_verts[cursor++] = v;
                    }
                }
            }
            alloc->parts[emitted_parts].begin_index = begin;
            alloc->parts[emitted_parts].index_count = (uint32_t)(cursor - begin);
            alloc->parts[emitted_parts].material_index = mat_idx;
            emitted_parts++;
        }
        free(tri_buf);

        // Deduplicate vertices with ufbx_generate_indices
        alloc->indices = (uint32_t *)malloc(cursor * sizeof(uint32_t));
        if (!alloc->indices) {
            free(raw_verts);
            ufbx_bridge_free_mesh(out);
            return 0;
        }
        ufbx_vertex_stream streams[1];
        streams[0].data = raw_verts;
        streams[0].vertex_count = cursor;
        streams[0].vertex_size = sizeof(ufbx_bridge_vertex);
        size_t unique_verts = ufbx_generate_indices(streams, 1, alloc->indices, cursor, NULL, NULL);
        alloc->vertices = (ufbx_bridge_vertex *)malloc(unique_verts * sizeof(ufbx_bridge_vertex));
        if (!alloc->vertices) {
            free(raw_verts);
            ufbx_bridge_free_mesh(out);
            return 0;
        }
        memcpy(alloc->vertices, raw_verts, unique_verts * sizeof(ufbx_bridge_vertex));
        free(raw_verts);

        out->vertex_count = (uint32_t)unique_verts;
        out->vertices = alloc->vertices;
        out->index_count = (uint32_t)cursor;
        out->indices = alloc->indices;
        out->part_count = (uint32_t)emitted_parts;
        out->parts = alloc->parts;
    }

    // Extract blendshape channels
    size_t total_channels = 0;
    for (size_t bi = 0; bi < mesh->blend_deformers.count; bi++) {
        total_channels += mesh->blend_deformers.data[bi]->channels.count;
    }
    if (total_channels > 0) {
        alloc->channels = (ufbx_bridge_blend_channel *)calloc(total_channels, sizeof(ufbx_bridge_blend_channel));
        alloc->channel_cps = (uint32_t **)calloc(total_channels, sizeof(uint32_t *));
        alloc->channel_pos = (float **)calloc(total_channels, sizeof(float *));
        alloc->channel_nrm = (float **)calloc(total_channels, sizeof(float *));
        if (!alloc->channels || !alloc->channel_cps || !alloc->channel_pos || !alloc->channel_nrm) {
            ufbx_bridge_free_mesh(out);
            return 0;
        }
        uint32_t ci_out = 0;
        for (size_t bi = 0; bi < mesh->blend_deformers.count; bi++) {
            const ufbx_blend_deformer *bd = mesh->blend_deformers.data[bi];
            for (size_t ci = 0; ci < bd->channels.count; ci++) {
                const ufbx_blend_channel *ch = bd->channels.data[ci];
                const ufbx_blend_shape *shape = ch->target_shape;
                if (!shape && ch->keyframes.count > 0) {
                    shape = ch->keyframes.data[ch->keyframes.count - 1].shape;
                }
                alloc->channels[ci_out].name.data = ch->name.data;
                alloc->channels[ci_out].name.length = ch->name.length;
                alloc->channels[ci_out].default_weight = (float)ch->weight;
                if (shape && shape->num_offsets > 0 && shape->offset_vertices.count >= shape->num_offsets && shape->position_offsets.count >= shape->num_offsets) {
                    uint32_t n = (uint32_t)shape->num_offsets;
                    uint32_t *cps = (uint32_t *)malloc(n * sizeof(uint32_t));
                    float *pos = (float *)malloc(n * 3 * sizeof(float));
                    float *nrm = shape->normal_offsets.count >= shape->num_offsets ? (float *)malloc(n * 3 * sizeof(float)) : NULL;
                    if (cps && pos) {
                        for (uint32_t k = 0; k < n; k++) {
                            cps[k] = shape->offset_vertices.data[k];
                            pos[k * 3 + 0] = (float)shape->position_offsets.data[k].x;
                            pos[k * 3 + 1] = (float)shape->position_offsets.data[k].y;
                            pos[k * 3 + 2] = (float)shape->position_offsets.data[k].z;
                            if (nrm) {
                                nrm[k * 3 + 0] = (float)shape->normal_offsets.data[k].x;
                                nrm[k * 3 + 1] = (float)shape->normal_offsets.data[k].y;
                                nrm[k * 3 + 2] = (float)shape->normal_offsets.data[k].z;
                            }
                        }
                        alloc->channel_cps[ci_out] = cps;
                        alloc->channel_pos[ci_out] = pos;
                        alloc->channel_nrm[ci_out] = nrm;
                        alloc->channels[ci_out].offset_count = n;
                        alloc->channels[ci_out].offset_control_points = cps;
                        alloc->channels[ci_out].position_offsets = pos;
                        alloc->channels[ci_out].normal_offsets = nrm;
                    } else {
                        free(cps);
                        free(pos);
                        free(nrm);
                    }
                }
                ci_out++;
            }
        }
        alloc->channel_count = ci_out;
        out->blend_channel_count = ci_out;
        out->blend_channels = alloc->channels;
    }

    return 1;
}

void ufbx_bridge_free_mesh(ufbx_bridge_mesh_data *data) {
    if (!data || !data->_internal) return;
    bridge_mesh_alloc *alloc = (bridge_mesh_alloc *)data->_internal;
    free(alloc->vertices);
    free(alloc->indices);
    free(alloc->parts);
    free(alloc->clusters);
    if (alloc->channel_cps) {
        for (uint32_t i = 0; i < alloc->channel_count; i++) free(alloc->channel_cps[i]);
        free(alloc->channel_cps);
    }
    if (alloc->channel_pos) {
        for (uint32_t i = 0; i < alloc->channel_count; i++) free(alloc->channel_pos[i]);
        free(alloc->channel_pos);
    }
    if (alloc->channel_nrm) {
        for (uint32_t i = 0; i < alloc->channel_count; i++) free(alloc->channel_nrm[i]);
        free(alloc->channel_nrm);
    }
    free(alloc->channels);
    free(alloc);
    memset(data, 0, sizeof(*data));
}
