//! Unified VRC/MToon/PMX Toon Material Parameter Protocol (v1).
//!
//! Normalizes per-material shading parameters from PMX, VRM (MToon 0.x / 1.0),
//! standalone FBX, and future VRChat `.unitypackage` (lilToon / Poiyomi / UTS)
//! into a single JSON contract consumed once at GPU upload by Java.

use serde_json::{json, Value};

use super::vrm_extensions::MtoonParams;
use super::MmdMaterial;

#[derive(Clone, Debug)]
pub struct ToonMaterialParams {
    pub name: String,
    pub shader_family: String,
    pub alpha_mode: i32, // 1=OPAQUE, 2=MASK, 3=BLEND
    pub alpha_cutoff: f32,
    pub z_write: bool,
    pub render_queue: i32,
    pub double_sided: bool,

    // 2-step soft shadow ramp (lilToon / MToon / PMX)
    pub use_shadow: bool,
    pub shadow_strength: f32,
    pub shadow_color: [f32; 3],
    pub shadow_border: f32,
    pub shadow_blur: f32,
    pub use_shadow_2nd: bool,
    pub shadow_2nd_color: [f32; 3],
    pub shadow_2nd_border: f32,
    pub shadow_2nd_blur: f32,
    pub shadow_strength_mask: String,
    pub toon_ramp_tex: String,

    // Normal map
    pub normal_tex: String,
    pub normal_scale: f32,

    // Emission map & color
    pub emission_tex: String,
    pub emission_color: [f32; 3],
    pub emission_strength: f32,

    // Rim & backlight
    pub use_rim: bool,
    pub rim_color: [f32; 3],
    pub rim_border: f32,
    pub rim_blur: f32,
    pub rim_fresnel_power: f32,
    pub rim_strength: f32,
    pub rim_color_tex: String,
    pub use_backlight: bool,
    pub backlight_color: [f32; 3],
    pub backlight_border: f32,
    pub backlight_blur: f32,
    pub backlight_strength: f32,

    // MatCap (lilToon / MToon)
    pub matcap_tex: String,
    pub matcap_color: [f32; 3],
    pub matcap_blend: f32,
    pub matcap_blend_mode: i32, // 0=none, 1=normal, 2=add, 3=screen, 4=multiply

    // Specular
    pub specular_color: [f32; 3],
    pub specular_power: f32,
    pub specular_strength: f32,

    // Outline
    pub use_outline: bool,
    pub outline_color: [f32; 3],
    pub outline_alpha: f32,
    pub outline_width: f32, // relative multiplier on global outline width
    pub outline_width_mask: String,

    // Lighting response
    pub as_unlit: f32,
    pub light_min_limit: f32,
    pub light_max_limit: f32,
    pub monochrome_lighting: f32,
}

impl Default for ToonMaterialParams {
    fn default() -> Self {
        Self {
            name: String::new(),
            shader_family: "standard".to_string(),
            alpha_mode: 1,
            alpha_cutoff: 0.5,
            z_write: true,
            render_queue: 2000,
            double_sided: true,

            use_shadow: true,
            shadow_strength: 1.0,
            shadow_color: [0.85, 0.79, 0.82],
            shadow_border: 0.45,
            shadow_blur: 0.14,
            use_shadow_2nd: false,
            shadow_2nd_color: [0.76, 0.70, 0.75],
            shadow_2nd_border: 0.25,
            shadow_2nd_blur: 0.12,
            shadow_strength_mask: String::new(),
            toon_ramp_tex: String::new(),

            normal_tex: String::new(),
            normal_scale: 1.0,

            emission_tex: String::new(),
            emission_color: [0.0, 0.0, 0.0],
            emission_strength: 1.0,

            use_rim: true,
            rim_color: [1.0, 0.96, 0.95],
            rim_border: 0.65,
            rim_blur: 0.45,
            rim_fresnel_power: 3.2,
            rim_strength: 0.18,
            rim_color_tex: String::new(),
            use_backlight: false,
            backlight_color: [0.85, 0.80, 0.72],
            backlight_border: 0.35,
            backlight_blur: 0.15,
            backlight_strength: 0.2,

            matcap_tex: String::new(),
            matcap_color: [1.0, 1.0, 1.0],
            matcap_blend: 1.0,
            matcap_blend_mode: 0,

            specular_color: [1.0, 1.0, 1.0],
            specular_power: 32.0,
            specular_strength: 0.0,

            use_outline: false,
            outline_color: [0.0, 0.0, 0.0],
            outline_alpha: 0.0,
            outline_width: 0.0,
            outline_width_mask: String::new(),

            as_unlit: 0.0,
            light_min_limit: 0.05,
            light_max_limit: 1.0,
            monochrome_lighting: 0.0,
        }
    }
}

impl ToonMaterialParams {
    pub fn to_json_value(&self) -> Value {
        let mut m = serde_json::Map::with_capacity(48);
        m.insert("name".into(), json!(self.name));
        m.insert("shaderFamily".into(), json!(self.shader_family));
        m.insert("alphaMode".into(), json!(self.alpha_mode));
        m.insert("alphaCutoff".into(), json!(self.alpha_cutoff));
        m.insert("zWrite".into(), json!(self.z_write));
        m.insert("renderQueue".into(), json!(self.render_queue));
        m.insert("doubleSided".into(), json!(self.double_sided));

        m.insert("useShadow".into(), json!(self.use_shadow));
        m.insert("shadowStrength".into(), json!(self.shadow_strength));
        m.insert("shadowColor".into(), json!(self.shadow_color));
        m.insert("shadowBorder".into(), json!(self.shadow_border));
        m.insert("shadowBlur".into(), json!(self.shadow_blur));
        m.insert("useShadow2nd".into(), json!(self.use_shadow_2nd));
        m.insert("shadow2ndColor".into(), json!(self.shadow_2nd_color));
        m.insert("shadow2ndBorder".into(), json!(self.shadow_2nd_border));
        m.insert("shadow2ndBlur".into(), json!(self.shadow_2nd_blur));
        m.insert("shadowStrengthMask".into(), json!(self.shadow_strength_mask));
        m.insert("toonRampTex".into(), json!(self.toon_ramp_tex));

        m.insert("normalTex".into(), json!(self.normal_tex));
        m.insert("normalScale".into(), json!(self.normal_scale));

        m.insert("emissionTex".into(), json!(self.emission_tex));
        m.insert("emissionColor".into(), json!(self.emission_color));
        m.insert("emissionStrength".into(), json!(self.emission_strength));

        m.insert("useRim".into(), json!(self.use_rim));
        m.insert("rimColor".into(), json!(self.rim_color));
        m.insert("rimBorder".into(), json!(self.rim_border));
        m.insert("rimBlur".into(), json!(self.rim_blur));
        m.insert("rimFresnelPower".into(), json!(self.rim_fresnel_power));
        m.insert("rimStrength".into(), json!(self.rim_strength));
        m.insert("rimColorTex".into(), json!(self.rim_color_tex));
        m.insert("useBacklight".into(), json!(self.use_backlight));
        m.insert("backlightColor".into(), json!(self.backlight_color));
        m.insert("backlightBorder".into(), json!(self.backlight_border));
        m.insert("backlightBlur".into(), json!(self.backlight_blur));
        m.insert("backlightStrength".into(), json!(self.backlight_strength));

        m.insert("matcapTex".into(), json!(self.matcap_tex));
        m.insert("matcapColor".into(), json!(self.matcap_color));
        m.insert("matcapBlend".into(), json!(self.matcap_blend));
        m.insert("matcapBlendMode".into(), json!(self.matcap_blend_mode));

        m.insert("specularColor".into(), json!(self.specular_color));
        m.insert("specularPower".into(), json!(self.specular_power));
        m.insert("specularStrength".into(), json!(self.specular_strength));

        m.insert("useOutline".into(), json!(self.use_outline));
        m.insert("outlineColor".into(), json!(self.outline_color));
        m.insert("outlineAlpha".into(), json!(self.outline_alpha));
        m.insert("outlineWidth".into(), json!(self.outline_width));
        m.insert("outlineWidthMask".into(), json!(self.outline_width_mask));

        m.insert("asUnlit".into(), json!(self.as_unlit));
        m.insert("lightMinLimit".into(), json!(self.light_min_limit));
        m.insert("lightMaxLimit".into(), json!(self.light_max_limit));
        m.insert("monochromeLighting".into(), json!(self.monochrome_lighting));
        Value::Object(m)
    }

    pub fn serialize_list(materials: &[Self]) -> String {
        let items: Vec<Value> = materials.iter().map(Self::to_json_value).collect();
        json!({
            "version": 1,
            "materials": items,
        })
        .to_string()
    }

    /// Build VRC-Toon protocol params from an authored PMX material.
    pub fn from_pmx(mat: &MmdMaterial, texture_paths: &[String]) -> Self {
        let mut p = Self::default();
        p.name = mat.name.clone();
        p.shader_family = "pmx".to_string();
        p.double_sided = (mat.draw_flags & 0x01) != 0;
        p.alpha_mode = if mat.diffuse.w < 0.999 { 3 } else { 1 };

        // PMX ambient represents dark-side fill tint (often 0.4..0.85, or 0 if unauthored).
        // Lift very dark or pure-black ambient smoothly into a pleasing anime shadow tint
        // while preserving warm/cool hue authored by the model creator.
        let amb = [
            mat.ambient.x.clamp(0.0, 1.0),
            mat.ambient.y.clamp(0.0, 1.0),
            mat.ambient.z.clamp(0.0, 1.0),
        ];
        let amb_max = amb[0].max(amb[1]).max(amb[2]);
        p.shadow_color = if amb_max > 0.05 {
            // Map PMX ambient (typically ~0.4-0.6) into lilToon shadow multiplier (~0.72-0.92)
            // while keeping the authored colour ratio.
            [
                (0.55 + amb[0] * 0.42).clamp(0.45, 0.98),
                (0.55 + amb[1] * 0.42).clamp(0.45, 0.98),
                (0.55 + amb[2] * 0.42).clamp(0.45, 0.98),
            ]
        } else {
            [0.82, 0.80, 0.86]
        };
        p.shadow_border = 0.47;
        p.shadow_blur = 0.08;
        p.use_shadow_2nd = true;
        p.shadow_2nd_color = [
            (p.shadow_color[0] * 0.93).clamp(0.40, 0.96),
            (p.shadow_color[1] * 0.92).clamp(0.40, 0.96),
            (p.shadow_color[2] * 0.95).clamp(0.40, 0.96),
        ];
        p.shadow_2nd_border = 0.22;
        p.shadow_2nd_blur = 0.09;

        if mat.toon_index >= 0 {
            if let Some(path) = texture_paths.get(mat.toon_index as usize) {
                if !path.is_empty() {
                    p.toon_ramp_tex = path.clone();
                }
            }
        }

        // Most PMX materials default to specular=(0.5,0.5,0.5) & power=5.0, which produces
        // broad oily highlights on skin and fabric if shaded with Blinn-Phong. Only apply a
        // restrained specular accent to explicitly glossy materials without additive spheres.
        let spec_max = mat.specular.x.max(mat.specular.y).max(mat.specular.z);
        if mat.environment_blend_mode != 2 && spec_max > 0.25 && mat.specular_strength >= 24.0 {
            p.specular_color = [
                mat.specular.x.clamp(0.0, 1.0),
                mat.specular.y.clamp(0.0, 1.0),
                mat.specular.z.clamp(0.0, 1.0),
            ];
            p.specular_power = mat.specular_strength.clamp(24.0, 256.0);
            p.specular_strength = (spec_max * 0.06).clamp(0.0, 0.08);
        } else {
            p.specular_strength = 0.0;
        }

        // PMX bit 4 (0x10) enables edge drawing; edge_color (RGBA) and edge_scale
        // are passed faithfully so runtime Material Morphs can still modulate edge_color.a
        // or edge_scale on materials with HasEdge=1 while HasEdge=0 stays strictly disabled.
        let pmx_has_edge = (mat.draw_flags & 0x10) != 0;
        p.use_outline = pmx_has_edge;
        if pmx_has_edge {
            p.outline_color = [
                mat.edge_color.x.clamp(0.0, 1.0),
                mat.edge_color.y.clamp(0.0, 1.0),
                mat.edge_color.z.clamp(0.0, 1.0),
            ];
            p.outline_alpha = if mat.edge_color.w.is_finite() {
                mat.edge_color.w.clamp(0.0, 1.0)
            } else {
                0.0
            };
            p.outline_width = if mat.edge_scale.is_finite() {
                mat.edge_scale.clamp(0.0, 5.0)
            } else {
                0.0
            };
        } else {
            p.outline_color = [0.0, 0.0, 0.0];
            p.outline_alpha = 0.0;
            p.outline_width = 0.0;
        }

        // Keep rim very tight and subtle on PMX so skin/cloth stay matte anime rather than waxy.
        p.use_rim = true;
        p.rim_strength = 0.05;
        p.rim_border = 0.78;
        p.rim_blur = 0.22;
        p.rim_fresnel_power = 5.0;

        p
    }

    /// Build VRC-Toon protocol params from glTF + VRM MToon metadata.
    pub fn from_vrm(
        mat: &MmdMaterial,
        raw_gltf: &Value,
        raw_vrm0: &Value,
        texture_to_image: &[usize],
        texture_paths: &[String],
        render_state: [i32; 4],
        mtoon: Option<&MtoonParams>,
    ) -> Self {
        let mut p = Self::default();
        p.name = mat.name.clone();
        p.alpha_mode = render_state[0];
        p.z_write = render_state[1] != 0;
        p.render_queue = render_state[2];
        p.alpha_cutoff = if render_state[0] == 2 {
            f32::from_bits(render_state[3] as u32)
        } else {
            0.5
        };
        p.double_sided = (mat.draw_flags & 0x01) != 0;

        let resolve_gltf_tex = |idx: Option<u64>| -> String {
            idx.and_then(|ti| texture_to_image.get(ti as usize).copied())
                .and_then(|ii| texture_paths.get(ii))
                .cloned()
                .unwrap_or_default()
        };

        // Normal & emission from standard glTF fields
        if let Some(nrm) = raw_gltf.get("normalTexture") {
            p.normal_tex = resolve_gltf_tex(nrm.get("index").and_then(Value::as_u64));
            p.normal_scale = nrm.get("scale").and_then(Value::as_f64).unwrap_or(1.0) as f32;
        }
        if let Some(emi) = raw_gltf.get("emissiveTexture") {
            p.emission_tex = resolve_gltf_tex(emi.get("index").and_then(Value::as_u64));
        }
        if let Some(arr) = raw_gltf.get("emissiveFactor").and_then(Value::as_array) {
            if arr.len() >= 3 {
                p.emission_color = [
                    arr[0].as_f64().unwrap_or(0.0) as f32,
                    arr[1].as_f64().unwrap_or(0.0) as f32,
                    arr[2].as_f64().unwrap_or(0.0) as f32,
                ];
            }
        }

        if let Some(mt) = mtoon {
            p.shader_family = "mtoon".to_string();
            p.shadow_color = [
                mt.shade_color_factor[0].clamp(0.0, 1.0),
                mt.shade_color_factor[1].clamp(0.0, 1.0),
                mt.shade_color_factor[2].clamp(0.0, 1.0),
            ];
            // Convert MToon shadingShift (-1..1) & shadingToony (0..1) into half-Lambert border & blur.
            let shift = mt.shading_shift_factor.clamp(-1.0, 1.0);
            let toony = raw_gltf
                .get("extensions")
                .and_then(|e| e.get("VRMC_materials_mtoon"))
                .and_then(|m| m.get("shadingToonyFactor"))
                .and_then(Value::as_f64)
                .or_else(|| {
                    raw_vrm0
                        .get("floatProperties")
                        .and_then(|f| f.get("_ShadeToony"))
                        .and_then(Value::as_f64)
                })
                .unwrap_or(0.85) as f32;
            let toony = toony.clamp(0.0, 1.0);
            p.shadow_border = (0.5 - shift * 0.5).clamp(0.05, 0.95);
            p.shadow_blur = ((1.0 - toony) * 0.6 + 0.04).clamp(0.02, 0.75);

            // VRM0 MToon extra textures & rim
            if let Some(tex_props) = raw_vrm0.get("textureProperties") {
                if p.normal_tex.is_empty() {
                    p.normal_tex = resolve_gltf_tex(tex_props.get("_BumpMap").and_then(Value::as_u64));
                }
                if p.emission_tex.is_empty() {
                    p.emission_tex = resolve_gltf_tex(tex_props.get("_EmissionMap").and_then(Value::as_u64));
                }
                let matcap = resolve_gltf_tex(tex_props.get("_SphereAdd").and_then(Value::as_u64));
                if !matcap.is_empty() {
                    p.matcap_tex = matcap;
                    p.matcap_blend_mode = 2; // Add
                    p.matcap_blend = 1.0;
                }
            }
            if let Some(vec_props) = raw_vrm0.get("vectorProperties") {
                if let Some(rc) = vec_props.get("_RimColor").and_then(Value::as_array) {
                    if rc.len() >= 3 {
                        p.rim_color = [
                            rc[0].as_f64().unwrap_or(0.0) as f32,
                            rc[1].as_f64().unwrap_or(0.0) as f32,
                            rc[2].as_f64().unwrap_or(0.0) as f32,
                        ];
                        let rim_max = p.rim_color[0].max(p.rim_color[1]).max(p.rim_color[2]);
                        p.use_rim = rim_max > 0.01;
                        p.rim_strength = if p.use_rim { 0.35 } else { 0.0 };
                    }
                }
                if let Some(ec) = vec_props.get("_EmissionColor").and_then(Value::as_array) {
                    if ec.len() >= 3 {
                        p.emission_color = [
                            ec[0].as_f64().unwrap_or(0.0) as f32,
                            ec[1].as_f64().unwrap_or(0.0) as f32,
                            ec[2].as_f64().unwrap_or(0.0) as f32,
                        ];
                    }
                }
            }
            if let Some(fl_props) = raw_vrm0.get("floatProperties") {
                if let Some(rp) = fl_props.get("_RimFresnelPower").and_then(Value::as_f64) {
                    p.rim_fresnel_power = (rp as f32).clamp(0.5, 32.0);
                }
                if let Some(bs) = fl_props.get("_BumpScale").and_then(Value::as_f64) {
                    p.normal_scale = bs as f32;
                }
            }

            // VRM 1.0 MToon extension overrides
            if let Some(v1_mt) = raw_gltf.get("extensions").and_then(|e| e.get("VRMC_materials_mtoon")) {
                if let Some(mc) = v1_mt.get("matcapTexture").and_then(|t| t.get("index")).and_then(Value::as_u64) {
                    let path = resolve_gltf_tex(Some(mc));
                    if !path.is_empty() {
                        p.matcap_tex = path;
                        p.matcap_blend_mode = 2;
                        p.matcap_blend = 1.0;
                    }
                }
                if let Some(rc) = v1_mt.get("parametricRimColorFactor").and_then(Value::as_array) {
                    if rc.len() >= 3 {
                        p.rim_color = [
                            rc[0].as_f64().unwrap_or(0.0) as f32,
                            rc[1].as_f64().unwrap_or(0.0) as f32,
                            rc[2].as_f64().unwrap_or(0.0) as f32,
                        ];
                        let rim_max = p.rim_color[0].max(p.rim_color[1]).max(p.rim_color[2]);
                        p.use_rim = rim_max > 0.01;
                        p.rim_strength = if p.use_rim { 0.35 } else { 0.0 };
                    }
                }
                if let Some(rp) = v1_mt.get("parametricRimFresnelPowerFactor").and_then(Value::as_f64) {
                    p.rim_fresnel_power = (rp as f32).clamp(0.5, 32.0);
                }
            }

            let vrm0_outline_enabled = raw_vrm0
                .get("floatProperties")
                .and_then(|f| f.get("_OutlineWidthMode"))
                .and_then(Value::as_f64)
                .map(|m| m > 0.5)
                .unwrap_or(true);
            let vrm1_outline_enabled = raw_gltf
                .get("extensions")
                .and_then(|e| e.get("VRMC_materials_mtoon"))
                .and_then(|m| m.get("outlineWidthMode"))
                .and_then(Value::as_str)
                .map(|mode| !mode.eq_ignore_ascii_case("none"))
                .unwrap_or(true);
            let outline_alpha = raw_vrm0
                .get("vectorProperties")
                .and_then(|v| v.get("_OutlineColor"))
                .and_then(Value::as_array)
                .and_then(|arr| arr.get(3))
                .and_then(Value::as_f64)
                .map(|a| (a as f32).clamp(0.0, 1.0))
                .unwrap_or(1.0);

            p.use_outline = vrm0_outline_enabled && vrm1_outline_enabled && mt.outline_width_factor > 0.0001;
            p.outline_color = [
                mt.outline_color_factor[0].clamp(0.0, 1.0),
                mt.outline_color_factor[1].clamp(0.0, 1.0),
                mt.outline_color_factor[2].clamp(0.0, 1.0),
            ];
            p.outline_alpha = if p.use_outline { outline_alpha } else { 0.0 };
            p.outline_width = if p.use_outline {
                (mt.outline_width_factor * 1.5).clamp(0.25, 2.5)
            } else {
                0.0
            };
        } else {
            p.shader_family = "gltf".to_string();
        }

        p
    }
}

#[cfg(test)]
mod tests {
    use super::ToonMaterialParams;
    use crate::model::vrm_extensions::MtoonParams;
    use crate::model::MmdMaterial;
    use glam::Vec4;
    use serde_json::json;

    #[test]
    fn from_pmx_preserves_has_edge_rgba_and_scale() {
        let mut mat = MmdMaterial::default();
        mat.draw_flags = 0x10;
        mat.edge_color = Vec4::new(0.5, 0.25, 0.75, 0.5);
        mat.edge_scale = 0.8;
        let p = ToonMaterialParams::from_pmx(&mat, &[]);
        assert!(p.use_outline);
        assert_eq!(p.outline_color, [0.5, 0.25, 0.75]);
        assert!((p.outline_alpha - 0.5).abs() < 1e-6);
        assert!((p.outline_width - 0.8).abs() < 1e-6);

        let v = p.to_json_value();
        assert!((v["outlineAlpha"].as_f64().unwrap() - 0.5).abs() < 1e-6);

        let mut no_edge = mat.clone();
        no_edge.draw_flags = 0;
        let p_off = ToonMaterialParams::from_pmx(&no_edge, &[]);
        assert!(!p_off.use_outline);
        assert_eq!(p_off.outline_alpha, 0.0);
        assert_eq!(p_off.outline_width, 0.0);

        let mut zero_alpha = mat;
        zero_alpha.edge_color.w = 0.0;
        let p_zero = ToonMaterialParams::from_pmx(&zero_alpha, &[]);
        assert!(p_zero.use_outline);
        assert_eq!(p_zero.outline_alpha, 0.0);
        assert!((p_zero.outline_width - 0.8).abs() < 1e-6);
    }

    #[test]
    fn from_vrm_obeys_outline_mode_and_plain_gltf_has_no_outline() {
        let mat = MmdMaterial::default();
        let mt = MtoonParams {
            outline_color_factor: [0.3, 0.2, 0.1],
            outline_width_factor: 0.5,
            ..Default::default()
        };
        let vrm0_none = json!({
            "floatProperties": { "_OutlineWidthMode": 0.0 },
            "vectorProperties": { "_OutlineColor": [0.3, 0.2, 0.1, 0.7] }
        });
        let p_none = ToonMaterialParams::from_vrm(&mat, &json!({}), &vrm0_none, &[], &[], [1, 1, 2000, 0], Some(&mt));
        assert!(!p_none.use_outline);
        assert_eq!(p_none.outline_alpha, 0.0);

        let vrm0_world = json!({
            "floatProperties": { "_OutlineWidthMode": 1.0 },
            "vectorProperties": { "_OutlineColor": [0.3, 0.2, 0.1, 0.7] }
        });
        let p_world = ToonMaterialParams::from_vrm(&mat, &json!({}), &vrm0_world, &[], &[], [1, 1, 2000, 0], Some(&mt));
        assert!(p_world.use_outline);
        assert!((p_world.outline_alpha - 0.7).abs() < 1e-6);

        let p_gltf = ToonMaterialParams::from_vrm(&mat, &json!({}), &json!({}), &[], &[], [1, 1, 2000, 0], None);
        assert!(!p_gltf.use_outline);
        assert_eq!(p_gltf.outline_width, 0.0);
    }
}
