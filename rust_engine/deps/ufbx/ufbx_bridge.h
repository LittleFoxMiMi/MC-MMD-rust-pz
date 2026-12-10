#ifndef UFBX_BRIDGE_H
#define UFBX_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ufbx_bridge_scene ufbx_bridge_scene;

typedef struct ufbx_bridge_str {
    const char *data;
    size_t length;
} ufbx_bridge_str;

typedef struct ufbx_bridge_node_info {
    ufbx_bridge_str name;
    int32_t parent_index;
    int32_t mesh_index;
    uint8_t is_root;
    uint8_t has_bone;
    uint8_t has_geometry_transform;
    uint8_t _pad;
    float node_to_world[16];
    float geometry_to_world[16];
    float local_translation[3];
    float local_rotation[4];
    float local_scale[3];
} ufbx_bridge_node_info;

typedef struct ufbx_bridge_material_info {
    ufbx_bridge_str name;
    float base_color[4];
    float emission_color[3];
    float emission_factor;
    float specular_color[3];
    float specular_factor;
    float roughness;
    float metallic;
    float opacity;
    int32_t base_tex_index;
    int32_t normal_tex_index;
    int32_t emission_tex_index;
    uint8_t double_sided;
    uint8_t _pad[3];
} ufbx_bridge_material_info;

typedef struct ufbx_bridge_texture_info {
    ufbx_bridge_str name;
    ufbx_bridge_str filename;
    ufbx_bridge_str relative_filename;
    const uint8_t *content_data;
    size_t content_size;
} ufbx_bridge_texture_info;

typedef struct ufbx_bridge_vertex {
    float position[3];
    float normal[3];
    float uv[2];
    uint32_t control_point;
    uint16_t joints[4];
    float weights[4];
} ufbx_bridge_vertex;

typedef struct ufbx_bridge_part {
    uint32_t begin_index;
    uint32_t index_count;
    int32_t material_index;
} ufbx_bridge_part;

typedef struct ufbx_bridge_cluster {
    int32_t bone_node_index;
    float geometry_to_bone[16];
} ufbx_bridge_cluster;

typedef struct ufbx_bridge_blend_channel {
    ufbx_bridge_str name;
    float default_weight;
    uint32_t offset_count;
    const uint32_t *offset_control_points;
    const float *position_offsets; // 3 * offset_count
    const float *normal_offsets;   // 3 * offset_count, or NULL
} ufbx_bridge_blend_channel;

typedef struct ufbx_bridge_mesh_data {
    ufbx_bridge_str name;
    uint8_t has_skin;
    uint8_t _pad[3];
    uint32_t vertex_count;
    const ufbx_bridge_vertex *vertices;
    uint32_t index_count;
    const uint32_t *indices;
    uint32_t part_count;
    const ufbx_bridge_part *parts;
    uint32_t cluster_count;
    const ufbx_bridge_cluster *clusters;
    uint32_t blend_channel_count;
    const ufbx_bridge_blend_channel *blend_channels;
    void *_internal;
} ufbx_bridge_mesh_data;

ufbx_bridge_scene *ufbx_bridge_load_file(
    const char *path,
    char *err_buf,
    size_t err_cap
);
void ufbx_bridge_free_scene(ufbx_bridge_scene *scene);

uint32_t ufbx_bridge_version(const ufbx_bridge_scene *scene);
uint8_t ufbx_bridge_is_ascii(const ufbx_bridge_scene *scene);
ufbx_bridge_str ufbx_bridge_creator(const ufbx_bridge_scene *scene);
double ufbx_bridge_original_unit_meters(const ufbx_bridge_scene *scene);

size_t ufbx_bridge_node_count(const ufbx_bridge_scene *scene);
size_t ufbx_bridge_mesh_count(const ufbx_bridge_scene *scene);
size_t ufbx_bridge_material_count(const ufbx_bridge_scene *scene);
size_t ufbx_bridge_texture_count(const ufbx_bridge_scene *scene);

int ufbx_bridge_get_node(const ufbx_bridge_scene *scene, size_t index, ufbx_bridge_node_info *out);
int ufbx_bridge_get_material(const ufbx_bridge_scene *scene, size_t index, ufbx_bridge_material_info *out);
int ufbx_bridge_get_texture(const ufbx_bridge_scene *scene, size_t index, ufbx_bridge_texture_info *out);

int ufbx_bridge_extract_node_mesh(
    const ufbx_bridge_scene *scene,
    size_t node_index,
    ufbx_bridge_mesh_data *out
);
void ufbx_bridge_free_mesh(ufbx_bridge_mesh_data *data);

#ifdef __cplusplus
}
#endif

#endif
