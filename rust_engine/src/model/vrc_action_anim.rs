//! VRChat Action Layer (`type == 4`) & Modular Avatar `MergeAnimator(layerType == 4)`
//! Humanoid Muscle animation parser, AnimatorController graph extractor, and direct-bone runtime.
//!
//! Drives preserved FBX bones in `BoneSet` directly from Unity Humanoid Muscle `.anim` curves
//! (`RootT`, `RootQ`, 95 standard muscles, and `blendShape.*` curves) with T-Pose bind calibration.

use std::collections::{HashMap, HashSet};

use glam::{Quat, Vec3};

use crate::morph::MorphManager;
use crate::skeleton::BoneManager;

use super::modular_avatar::ModularAvatarPlan;
use super::unity_yaml::{parse_unity_documents, UnityDocument, YamlValue};

// ============================================================================
// 1. Keyframe Curve & Humanoid .anim Clip Data
// ============================================================================

#[derive(Clone, Debug)]
pub(crate) struct FloatKeyframe {
    pub time: f32,
    pub value: f32,
    pub in_slope: f32,
    pub out_slope: f32,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct FloatCurve {
    pub keys: Vec<FloatKeyframe>,
}

impl FloatCurve {
    /// Evaluate Unity cubic Hermite curve at `time` (seconds).
    pub fn evaluate(&self, time: f32) -> f32 {
        let n = self.keys.len();
        if n == 0 {
            return 0.0;
        }
        if n == 1 || time <= self.keys[0].time {
            return self.keys[0].value;
        }
        let last = &self.keys[n - 1];
        if time >= last.time {
            return last.value;
        }
        // Binary search for segment [idx, idx + 1]
        let idx = match self
            .keys
            .binary_search_by(|k| k.time.partial_cmp(&time).unwrap_or(std::cmp::Ordering::Equal))
        {
            Ok(i) => return self.keys[i].value,
            Err(i) => i.saturating_sub(1),
        };
        let k0 = &self.keys[idx];
        let k1 = &self.keys[idx + 1];
        let dt = k1.time - k0.time;
        if dt <= 1e-6 {
            return k0.value;
        }
        let t = ((time - k0.time) / dt).clamp(0.0, 1.0);
        // Step tangent if infinite slope
        if !k0.out_slope.is_finite() || !k1.in_slope.is_finite() {
            return k0.value;
        }
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        h00 * k0.value + h10 * dt * k0.out_slope + h01 * k1.value + h11 * dt * k1.in_slope
    }
}

#[derive(Clone, Debug)]
pub(crate) struct BlendShapeCurve {
    pub node_name: String,
    pub blendshape_name: String,
    pub curve: FloatCurve,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct HumanoidAnimClip {
    pub stop_time: f32,
    pub loop_time: bool,
    pub has_root_t: bool,
    pub root_t: [FloatCurve; 3],
    pub has_root_q: bool,
    pub root_q: [FloatCurve; 4],
    /// `(muscle_index_in_MUSCLE_TABLE, curve)`
    pub muscles: Vec<(usize, FloatCurve)>,
    /// `blendShape.*` float curves (values in Unity 0..100 scale)
    pub blendshapes: Vec<BlendShapeCurve>,
}

impl HumanoidAnimClip {
    pub fn has_humanoid_motion(&self) -> bool {
        !self.muscles.is_empty() || self.has_root_t || self.has_root_q
    }

    pub fn has_blendshapes(&self) -> bool {
        !self.blendshapes.is_empty()
    }
}

// ============================================================================
// 2. Unity Humanoid Muscle Table (95 standard Mecanim muscles)
// ============================================================================

/// Axis in Unity Humanoid T-Pose bone-local frame (LH: +X right, +Y up, +Z forward).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MuscleAxis {
    /// Pitch / Flexion-Extension around local +X (or limb-specific bend axis)
    X,
    /// Yaw / Twist around local +Y (or limb-specific twist axis)
    Y,
    /// Roll / Side-to-side around local +Z (or limb-specific spread axis)
    Z,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct MuscleSpec {
    pub muscle_name: &'static str,
    pub human_bone: &'static str,
    pub axis: MuscleAxis,
    /// Angle in degrees at muscle == 0.0 (measured from T-Pose).
    pub center_deg: f32,
    /// Half-span in degrees (angle = center_deg + muscle * half_span_deg).
    pub half_span_deg: f32,
    /// Sign multiplier mapping angle to RH rotation around the canonical T-Pose axis.
    pub sign: f32,
}

impl MuscleSpec {
    #[inline]
    pub fn angle_rad(&self, muscle_val: f32) -> f32 {
        let clamped = muscle_val.clamp(-2.5, 2.5);
        (self.center_deg + clamped * self.half_span_deg).to_radians() * self.sign
    }
}

macro_rules! ms {
    ($name:expr, $bone:expr, $axis:ident, $center:expr, $span:expr, $sign:expr) => {
        MuscleSpec {
            muscle_name: $name,
            human_bone: $bone,
            axis: MuscleAxis::$axis,
            center_deg: $center,
            half_span_deg: $span,
            sign: $sign,
        }
    };
}

pub(crate) static MUSCLE_TABLE: &[MuscleSpec] = &[
    // Spine / Chest / UpperChest / Neck / Head (RH basis: X=basis_left, Y=basis_up, Z=basis_forward)
    ms!("Spine Front-Back", "Spine", X, 0.0, 40.0, -1.0),
    ms!("Spine Left-Right", "Spine", Z, 0.0, 40.0, 1.0),
    ms!("Spine Twist Left-Right", "Spine", Y, 0.0, 40.0, -1.0),
    ms!("Chest Front-Back", "Chest", X, 0.0, 40.0, -1.0),
    ms!("Chest Left-Right", "Chest", Z, 0.0, 40.0, 1.0),
    ms!("Chest Twist Left-Right", "Chest", Y, 0.0, 40.0, -1.0),
    ms!("UpperChest Front-Back", "UpperChest", X, 0.0, 20.0, -1.0),
    ms!("UpperChest Left-Right", "UpperChest", Z, 0.0, 20.0, 1.0),
    ms!("UpperChest Twist Left-Right", "UpperChest", Y, 0.0, 20.0, -1.0),
    ms!("Neck Nod Down-Up", "Neck", X, 0.0, 40.0, -1.0),
    ms!("Neck Tilt Left-Right", "Neck", Z, 0.0, 40.0, 1.0),
    ms!("Neck Turn Left-Right", "Neck", Y, 0.0, 40.0, -1.0),
    ms!("Head Nod Down-Up", "Head", X, 0.0, 40.0, -1.0),
    ms!("Head Tilt Left-Right", "Head", Z, 0.0, 40.0, 1.0),
    ms!("Head Turn Left-Right", "Head", Y, 0.0, 40.0, -1.0),
    // Eyes & Jaw
    ms!("Left Eye Down-Up", "LeftEye", X, 0.0, 15.0, -1.0),
    ms!("Left Eye In-Out", "LeftEye", Y, 0.0, 20.0, 1.0),
    ms!("Right Eye Down-Up", "RightEye", X, 0.0, 15.0, -1.0),
    ms!("Right Eye In-Out", "RightEye", Y, 0.0, 20.0, -1.0),
    ms!("Jaw Close", "Jaw", X, 0.0, 15.0, -1.0),
    ms!("Jaw Left-Right", "Jaw", Y, 0.0, 10.0, -1.0),
    // Left Leg
    ms!("Left Upper Leg Front-Back", "LeftUpperLeg", X, -40.0, 70.0, 1.0),
    ms!("Left Upper Leg In-Out", "LeftUpperLeg", Z, 0.0, 60.0, 1.0),
    ms!("Left Upper Leg Twist In-Out", "LeftUpperLeg", Y, 0.0, 60.0, 1.0),
    ms!("Left Lower Leg Stretch", "LeftLowerLeg", X, -80.0, 80.0, -1.0),
    ms!("Left Lower Leg Twist In-Out", "LeftLowerLeg", Y, 0.0, 90.0, 1.0),
    ms!("Left Foot Up-Down", "LeftFoot", X, 0.0, 50.0, 1.0),
    ms!("Left Foot Twist In-Out", "LeftFoot", Z, 0.0, 30.0, 1.0),
    ms!("Left Toes Up-Down", "LeftToes", X, 0.0, 50.0, 1.0),
    // Right Leg
    ms!("Right Upper Leg Front-Back", "RightUpperLeg", X, -40.0, 70.0, 1.0),
    ms!("Right Upper Leg In-Out", "RightUpperLeg", Z, 0.0, 60.0, -1.0),
    ms!("Right Upper Leg Twist In-Out", "RightUpperLeg", Y, 0.0, 60.0, -1.0),
    ms!("Right Lower Leg Stretch", "RightLowerLeg", X, -80.0, 80.0, -1.0),
    ms!("Right Lower Leg Twist In-Out", "RightLowerLeg", Y, 0.0, 90.0, -1.0),
    ms!("Right Foot Up-Down", "RightFoot", X, 0.0, 50.0, 1.0),
    ms!("Right Foot Twist In-Out", "RightFoot", Z, 0.0, 30.0, -1.0),
    ms!("Right Toes Up-Down", "RightToes", X, 0.0, 50.0, 1.0),
    // Left Arm
    ms!("Left Shoulder Down-Up", "LeftShoulder", Z, 10.0, 25.0, 1.0),
    ms!("Left Shoulder Front-Back", "LeftShoulder", Y, 0.0, 15.0, 1.0),
    ms!("Left Arm Down-Up", "LeftUpperArm", Z, -20.0, 80.0, 1.0),
    ms!("Left Arm Front-Back", "LeftUpperArm", Y, 0.0, 100.0, 1.0),
    ms!("Left Arm Twist In-Out", "LeftUpperArm", X, 0.0, 90.0, -1.0),
    ms!("Left Forearm Stretch", "LeftLowerArm", Y, -80.0, 80.0, 1.0),
    ms!("Left Forearm Twist In-Out", "LeftLowerArm", X, 0.0, 90.0, -1.0),
    ms!("Left Hand Down-Up", "LeftHand", Z, 0.0, 80.0, 1.0),
    ms!("Left Hand In-Out", "LeftHand", Y, 0.0, 40.0, 1.0),
    // Right Arm
    ms!("Right Shoulder Down-Up", "RightShoulder", Z, 10.0, 25.0, -1.0),
    ms!("Right Shoulder Front-Back", "RightShoulder", Y, 0.0, 15.0, -1.0),
    ms!("Right Arm Down-Up", "RightUpperArm", Z, -20.0, 80.0, -1.0),
    ms!("Right Arm Front-Back", "RightUpperArm", Y, 0.0, 100.0, -1.0),
    ms!("Right Arm Twist In-Out", "RightUpperArm", X, 0.0, 90.0, -1.0),
    ms!("Right Forearm Stretch", "RightLowerArm", Y, -80.0, 80.0, -1.0),
    ms!("Right Forearm Twist In-Out", "RightLowerArm", X, 0.0, 90.0, -1.0),
    ms!("Right Hand Down-Up", "RightHand", Z, 0.0, 80.0, -1.0),
    ms!("Right Hand In-Out", "RightHand", Y, 0.0, 40.0, -1.0),
    // Left Hand Fingers
    ms!("LeftHand.Thumb.1 Stretched", "Left Thumb Proximal", Z, -20.0, 40.0, 1.0),
    ms!("LeftHand.Thumb.Spread", "Left Thumb Proximal", Y, 0.0, 25.0, 1.0),
    ms!("LeftHand.Thumb.2 Stretched", "Left Thumb Intermediate", Z, -35.0, 35.0, 1.0),
    ms!("LeftHand.Thumb.3 Stretched", "Left Thumb Distal", Z, -35.0, 35.0, 1.0),
    ms!("LeftHand.Index.1 Stretched", "Left Index Proximal", Z, -40.0, 60.0, 1.0),
    ms!("LeftHand.Index.Spread", "Left Index Proximal", Y, 0.0, 20.0, 1.0),
    ms!("LeftHand.Index.2 Stretched", "Left Index Intermediate", Z, -45.0, 45.0, 1.0),
    ms!("LeftHand.Index.3 Stretched", "Left Index Distal", Z, -45.0, 45.0, 1.0),
    ms!("LeftHand.Middle.1 Stretched", "Left Middle Proximal", Z, -40.0, 60.0, 1.0),
    ms!("LeftHand.Middle.Spread", "Left Middle Proximal", Y, 0.0, 15.0, 1.0),
    ms!("LeftHand.Middle.2 Stretched", "Left Middle Intermediate", Z, -45.0, 45.0, 1.0),
    ms!("LeftHand.Middle.3 Stretched", "Left Middle Distal", Z, -45.0, 45.0, 1.0),
    ms!("LeftHand.Ring.1 Stretched", "Left Ring Proximal", Z, -40.0, 60.0, 1.0),
    ms!("LeftHand.Ring.Spread", "Left Ring Proximal", Y, 0.0, 15.0, 1.0),
    ms!("LeftHand.Ring.2 Stretched", "Left Ring Intermediate", Z, -45.0, 45.0, 1.0),
    ms!("LeftHand.Ring.3 Stretched", "Left Ring Distal", Z, -45.0, 45.0, 1.0),
    ms!("LeftHand.Little.1 Stretched", "Left Little Proximal", Z, -40.0, 60.0, 1.0),
    ms!("LeftHand.Little.Spread", "Left Little Proximal", Y, 0.0, 20.0, 1.0),
    ms!("LeftHand.Little.2 Stretched", "Left Little Intermediate", Z, -45.0, 45.0, 1.0),
    ms!("LeftHand.Little.3 Stretched", "Left Little Distal", Z, -45.0, 45.0, 1.0),
    // Right Hand Fingers
    ms!("RightHand.Thumb.1 Stretched", "Right Thumb Proximal", Z, -20.0, 40.0, -1.0),
    ms!("RightHand.Thumb.Spread", "Right Thumb Proximal", Y, 0.0, 25.0, -1.0),
    ms!("RightHand.Thumb.2 Stretched", "Right Thumb Intermediate", Z, -35.0, 35.0, -1.0),
    ms!("RightHand.Thumb.3 Stretched", "Right Thumb Distal", Z, -35.0, 35.0, -1.0),
    ms!("RightHand.Index.1 Stretched", "Right Index Proximal", Z, -40.0, 60.0, -1.0),
    ms!("RightHand.Index.Spread", "Right Index Proximal", Y, 0.0, 20.0, -1.0),
    ms!("RightHand.Index.2 Stretched", "Right Index Intermediate", Z, -45.0, 45.0, -1.0),
    ms!("RightHand.Index.3 Stretched", "Right Index Distal", Z, -45.0, 45.0, -1.0),
    ms!("RightHand.Middle.1 Stretched", "Right Middle Proximal", Z, -40.0, 60.0, -1.0),
    ms!("RightHand.Middle.Spread", "Right Middle Proximal", Y, 0.0, 15.0, -1.0),
    ms!("RightHand.Middle.2 Stretched", "Right Middle Intermediate", Z, -45.0, 45.0, -1.0),
    ms!("RightHand.Middle.3 Stretched", "Right Middle Distal", Z, -45.0, 45.0, -1.0),
    ms!("RightHand.Ring.1 Stretched", "Right Ring Proximal", Z, -40.0, 60.0, -1.0),
    ms!("RightHand.Ring.Spread", "Right Ring Proximal", Y, 0.0, 15.0, -1.0),
    ms!("RightHand.Ring.2 Stretched", "Right Ring Intermediate", Z, -45.0, 45.0, -1.0),
    ms!("RightHand.Ring.3 Stretched", "Right Ring Distal", Z, -45.0, 45.0, -1.0),
    ms!("RightHand.Little.1 Stretched", "Right Little Proximal", Z, -40.0, 60.0, -1.0),
    ms!("RightHand.Little.Spread", "Right Little Proximal", Y, 0.0, 20.0, -1.0),
    ms!("RightHand.Little.2 Stretched", "Right Little Intermediate", Z, -45.0, 45.0, -1.0),
    ms!("RightHand.Little.3 Stretched", "Right Little Distal", Z, -45.0, 45.0, -1.0),
];

fn find_muscle_index(attr: &str) -> Option<usize> {
    MUSCLE_TABLE.iter().position(|m| m.muscle_name == attr)
}

/// Fast streaming parser for Unity `.anim` YAML files (`m_FloatCurves` + `m_AnimationClipSettings`).
/// Avoids building full YAML DOMs for multi-megabyte motion clips.
pub(crate) fn parse_humanoid_anim_clip(yaml: &str) -> HumanoidAnimClip {
    let mut clip = HumanoidAnimClip::default();
    let mut in_float_curves = false;
    let mut in_clip_settings = false;
    let mut in_curve_keys = false;

    let mut cur_keys: Vec<FloatKeyframe> = Vec::new();
    let mut cur_time: Option<f32> = None;
    let mut cur_val: Option<f32> = None;
    let mut cur_in_slope: f32 = 0.0;
    let mut cur_out_slope: f32 = 0.0;
    let mut cur_attr = String::new();
    let mut cur_path = String::new();
    let mut seen_attrs: HashSet<(String, String)> = HashSet::new();

    let flush_key = |keys: &mut Vec<FloatKeyframe>,
                     t: &mut Option<f32>,
                     v: &mut Option<f32>,
                     in_s: &mut f32,
                     out_s: &mut f32| {
        if let (Some(tv), Some(vv)) = (t.take(), v.take()) {
            keys.push(FloatKeyframe {
                time: tv,
                value: vv,
                in_slope: *in_s,
                out_slope: *out_s,
            });
        }
        *in_s = 0.0;
        *out_s = 0.0;
    };

    let commit_curve = |clip: &mut HumanoidAnimClip,
                        seen: &mut HashSet<(String, String)>,
                        attr: &str,
                        path: &str,
                        keys: Vec<FloatKeyframe>| {
        if attr.is_empty() || keys.is_empty() {
            return;
        }
        if !seen.insert((path.to_string(), attr.to_string())) {
            return;
        }
        let curve = FloatCurve { keys };
        match attr {
            "RootT.x" => {
                clip.root_t[0] = curve;
                clip.has_root_t = true;
            }
            "RootT.y" => {
                clip.root_t[1] = curve;
                clip.has_root_t = true;
            }
            "RootT.z" => {
                clip.root_t[2] = curve;
                clip.has_root_t = true;
            }
            "RootQ.x" => {
                clip.root_q[0] = curve;
                clip.has_root_q = true;
            }
            "RootQ.y" => {
                clip.root_q[1] = curve;
                clip.has_root_q = true;
            }
            "RootQ.z" => {
                clip.root_q[2] = curve;
                clip.has_root_q = true;
            }
            "RootQ.w" => {
                clip.root_q[3] = curve;
                clip.has_root_q = true;
            }
            _ => {
                if let Some(bs) = attr.strip_prefix("blendShape.") {
                    let node_name = path.rsplit('/').next().unwrap_or(path).to_string();
                    clip.blendshapes.push(BlendShapeCurve {
                        node_name,
                        blendshape_name: bs.to_string(),
                        curve,
                    });
                } else if let Some(mi) = find_muscle_index(attr) {
                    clip.muscles.push((mi, curve));
                }
            }
        }
    };

    for raw_line in yaml.lines() {
        let trimmed = raw_line.trim_end_matches('\r');
        let indent = trimmed.len() - trimmed.trim_start_matches(' ').len();
        let content = &trimmed[indent..];

        // Top-level AnimationClip fields (indent == 2, excluding list items `  - ...`)
        if indent == 2 {
            if in_float_curves && content.starts_with("- ") {
                // Start of next item in m_FloatCurves
                flush_key(
                    &mut cur_keys,
                    &mut cur_time,
                    &mut cur_val,
                    &mut cur_in_slope,
                    &mut cur_out_slope,
                );
                commit_curve(
                    &mut clip,
                    &mut seen_attrs,
                    &cur_attr,
                    &cur_path,
                    std::mem::take(&mut cur_keys),
                );
                cur_attr.clear();
                cur_path.clear();
                in_curve_keys = false;
                continue;
            }
            if in_float_curves {
                flush_key(
                    &mut cur_keys,
                    &mut cur_time,
                    &mut cur_val,
                    &mut cur_in_slope,
                    &mut cur_out_slope,
                );
                commit_curve(
                    &mut clip,
                    &mut seen_attrs,
                    &cur_attr,
                    &cur_path,
                    std::mem::take(&mut cur_keys),
                );
                cur_attr.clear();
                cur_path.clear();
            }
            in_float_curves = content.starts_with("m_FloatCurves:");
            in_clip_settings = content.starts_with("m_AnimationClipSettings:");
            in_curve_keys = false;
            continue;
        }

        if in_clip_settings && indent == 4 {
            if let Some(v) = content.strip_prefix("m_StopTime:") {
                if let Ok(f) = v.trim().parse::<f32>() {
                    clip.stop_time = f;
                }
            } else if let Some(v) = content.strip_prefix("m_LoopTime:") {
                clip.loop_time = v.trim() == "1" || v.trim().eq_ignore_ascii_case("true");
            }
            continue;
        }

        if !in_float_curves {
            continue;
        }

        // Start of a new float curve item (indent == 2 is handled above; list items are at indent == 2 with "- " or indent == 2)
        // In Unity YAML, list items under `  m_FloatCurves:` start with `  - serializedVersion:` (indent == 2!)
        // Wait: `  - ` has indent == 2! Let's handle that carefully below.
        if indent == 4 {
            if content.starts_with("attribute:") {
                flush_key(
                    &mut cur_keys,
                    &mut cur_time,
                    &mut cur_val,
                    &mut cur_in_slope,
                    &mut cur_out_slope,
                );
                in_curve_keys = false;
                cur_attr = content["attribute:".len()..]
                    .trim()
                    .trim_matches('\'')
                    .trim_matches('"')
                    .to_string();
            } else if content.starts_with("path:") {
                cur_path = content["path:".len()..]
                    .trim()
                    .trim_matches('\'')
                    .trim_matches('"')
                    .to_string();
            } else if content.starts_with("classID:") || content.starts_with("script:") {
                // Commit curve once we have attribute + path
                if !cur_attr.is_empty() && !cur_keys.is_empty() {
                    commit_curve(
                        &mut clip,
                        &mut seen_attrs,
                        &cur_attr,
                        &cur_path,
                        std::mem::take(&mut cur_keys),
                    );
                    cur_attr.clear();
                    cur_path.clear();
                }
            }
            continue;
        }

        if indent == 6 && content.starts_with("m_Curve:") {
            in_curve_keys = true;
            continue;
        }

        if in_curve_keys {
            if indent == 6 && content.starts_with("- ") {
                flush_key(
                    &mut cur_keys,
                    &mut cur_time,
                    &mut cur_val,
                    &mut cur_in_slope,
                    &mut cur_out_slope,
                );
                let after = content[2..].trim();
                if let Some(v) = after.strip_prefix("time:") {
                    cur_time = v.trim().parse::<f32>().ok();
                }
            } else if indent == 8 {
                if let Some(v) = content.strip_prefix("time:") {
                    cur_time = v.trim().parse::<f32>().ok();
                } else if let Some(v) = content.strip_prefix("value:") {
                    cur_val = v.trim().parse::<f32>().ok();
                } else if let Some(v) = content.strip_prefix("inSlope:") {
                    cur_in_slope = parse_unity_float(v.trim());
                } else if let Some(v) = content.strip_prefix("outSlope:") {
                    cur_out_slope = parse_unity_float(v.trim());
                }
            }
        }
    }

    flush_key(
        &mut cur_keys,
        &mut cur_time,
        &mut cur_val,
        &mut cur_in_slope,
        &mut cur_out_slope,
    );
    commit_curve(
        &mut clip,
        &mut seen_attrs,
        &cur_attr,
        &cur_path,
        cur_keys,
    );

    if clip.stop_time <= 1e-4 {
        let mut max_t = 0.0f32;
        for (_, c) in &clip.muscles {
            if let Some(k) = c.keys.last() {
                max_t = max_t.max(k.time);
            }
        }
        for c in &clip.root_t {
            if let Some(k) = c.keys.last() {
                max_t = max_t.max(k.time);
            }
        }
        for bs in &clip.blendshapes {
            if let Some(k) = bs.curve.keys.last() {
                max_t = max_t.max(k.time);
            }
        }
        clip.stop_time = max_t;
    }

    clip
}

#[inline]
fn parse_unity_float(s: &str) -> f32 {
    match s {
        "Infinity" | ".inf" | "+.inf" => f32::INFINITY,
        "-Infinity" | "-.inf" => f32::NEG_INFINITY,
        _ => s.parse::<f32>().unwrap_or(0.0),
    }
}

// ============================================================================
// 3. Generic Action Layer & FX AFK Face Emote Graph Extractor
// ============================================================================

#[derive(Clone, Debug)]
pub(crate) struct ActionSequenceDef {
    pub id: String,
    pub name: String,
    pub category: String,
    pub icon_guid: Option<String>,
    pub enter_clip: Option<HumanoidAnimClip>,
    pub loop_clip: Option<HumanoidAnimClip>,
    pub exit_clip: Option<HumanoidAnimClip>,
    pub face_enter_clip: Option<HumanoidAnimClip>,
    pub face_loop_clip: Option<HumanoidAnimClip>,
    pub face_exit_clip: Option<HumanoidAnimClip>,
}

#[derive(Clone, Debug)]
struct CtrlCondition {
    mode: i64, // 1=If(true), 2=IfNot(false), 3=Greater, 4=Less, 6=Equals, 7=NotEqual
    event: String,
    threshold: f32,
}

#[derive(Clone, Debug)]
struct CtrlTransition {
    dst_state: i64,
    dst_sm: i64,
    is_exit: bool,
    conditions: Vec<CtrlCondition>,
}

#[derive(Clone, Debug)]
struct CtrlState {
    name: String,
    motion_guid: Option<String>,
    transitions: Vec<i64>,
}

#[derive(Clone, Debug)]
struct CtrlStateMachine {
    name: String,
    default_state: i64,
    child_sms: Vec<i64>,
    entry_transitions: Vec<i64>,
}

struct ParsedController {
    states: HashMap<i64, CtrlState>,
    transitions: HashMap<i64, CtrlTransition>,
    sms: HashMap<i64, CtrlStateMachine>,
    layer_root_sms: Vec<i64>,
}

fn parse_controller_graph(ctrl_yaml: &str) -> ParsedController {
    let mut states: HashMap<i64, CtrlState> = HashMap::new();
    let mut transitions: HashMap<i64, CtrlTransition> = HashMap::new();
    let mut sms: HashMap<i64, CtrlStateMachine> = HashMap::new();
    let mut layer_root_sms: Vec<i64> = Vec::new();

    for doc in parse_unity_documents(ctrl_yaml) {
        match doc.class_id {
            1102 => {
                // AnimatorState
                let name = doc.body.get_str("m_Name").unwrap_or("").to_string();
                let motion_guid = doc
                    .body
                    .get("m_Motion")
                    .and_then(YamlValue::as_unity_ref)
                    .and_then(|r| r.guid);
                let mut tr_ids = Vec::new();
                if let Some(seq) = doc.body.get("m_Transitions").and_then(YamlValue::as_seq) {
                    for item in seq {
                        if let Some(r) = item.as_unity_ref() {
                            if r.file_id != 0 {
                                tr_ids.push(r.file_id);
                            }
                        }
                    }
                }
                states.insert(
                    doc.file_id,
                    CtrlState {
                        name,
                        motion_guid,
                        transitions: tr_ids,
                    },
                );
            }
            1101 | 1109 => {
                // AnimatorStateTransition | AnimatorTransition
                let dst_state = doc
                    .body
                    .get("m_DstState")
                    .and_then(YamlValue::as_unity_ref)
                    .map(|r| r.file_id)
                    .unwrap_or(0);
                let dst_sm = doc
                    .body
                    .get("m_DstStateMachine")
                    .and_then(YamlValue::as_unity_ref)
                    .map(|r| r.file_id)
                    .unwrap_or(0);
                let is_exit = doc.body.get_i64("m_IsExit").unwrap_or(0) != 0
                    || doc.body.get_bool("m_IsExit").unwrap_or(false);
                let mut conds = Vec::new();
                if let Some(seq) = doc.body.get("m_Conditions").and_then(YamlValue::as_seq) {
                    for c in seq {
                        let mode = c.get_i64("m_ConditionMode").unwrap_or(0);
                        let event = c.get_str("m_ConditionEvent").unwrap_or("").to_string();
                        let threshold = c.get_f32("m_EventTreshold").unwrap_or(0.0);
                        conds.push(CtrlCondition {
                            mode,
                            event,
                            threshold,
                        });
                    }
                }
                transitions.insert(
                    doc.file_id,
                    CtrlTransition {
                        dst_state,
                        dst_sm,
                        is_exit,
                        conditions: conds,
                    },
                );
            }
            1107 => {
                // AnimatorStateMachine
                let name = doc.body.get_str("m_Name").unwrap_or("").to_string();
                let default_state = doc
                    .body
                    .get("m_DefaultState")
                    .and_then(YamlValue::as_unity_ref)
                    .map(|r| r.file_id)
                    .unwrap_or(0);
                let mut child_sms = Vec::new();
                if let Some(seq) = doc
                    .body
                    .get("m_ChildStateMachines")
                    .and_then(YamlValue::as_seq)
                {
                    for item in seq {
                        if let Some(r) = item
                            .get("m_StateMachine")
                            .and_then(YamlValue::as_unity_ref)
                        {
                            if r.file_id != 0 {
                                child_sms.push(r.file_id);
                            }
                        }
                    }
                }
                let mut entry_transitions = Vec::new();
                if let Some(seq) = doc
                    .body
                    .get("m_EntryTransitions")
                    .and_then(YamlValue::as_seq)
                {
                    for item in seq {
                        if let Some(r) = item.as_unity_ref() {
                            if r.file_id != 0 {
                                entry_transitions.push(r.file_id);
                            }
                        }
                    }
                }
                sms.insert(
                    doc.file_id,
                    CtrlStateMachine {
                        name,
                        default_state,
                        child_sms,
                        entry_transitions,
                    },
                );
            }
            91 => {
                // AnimatorController
                if let Some(layers) = doc
                    .body
                    .get("m_AnimatorLayers")
                    .and_then(YamlValue::as_seq)
                {
                    for layer in layers {
                        if let Some(r) = layer
                            .get("m_StateMachine")
                            .and_then(YamlValue::as_unity_ref)
                        {
                            if r.file_id != 0 {
                                layer_root_sms.push(r.file_id);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    ParsedController {
        states,
        transitions,
        sms,
        layer_root_sms,
    }
}

fn is_cond_on(c: &CtrlCondition, param: &str, target_val: Option<i32>) -> bool {
    if !c.event.eq_ignore_ascii_case(param) {
        return false;
    }
    match target_val {
        None => c.mode == 1, // bool true
        Some(v) => {
            (c.mode == 6 && (c.threshold - v as f32).abs() < 0.01)
                || (c.mode == 1 && v != 0)
                || (c.mode == 3 && (v as f32) > c.threshold)
        }
    }
}

fn is_cond_off(c: &CtrlCondition, param: &str, target_val: Option<i32>) -> bool {
    if !c.event.eq_ignore_ascii_case(param) {
        return false;
    }
    match target_val {
        None => c.mode == 2, // bool false
        Some(v) => {
            (c.mode == 7 && (c.threshold - v as f32).abs() < 0.01)
                || (c.mode == 6 && c.threshold.abs() < 0.01)
                || (c.mode == 2)
        }
    }
}

/// Resolve entry states of a SubStateMachine (recursing into child SubStateMachines if needed).
fn collect_entry_states(
    ctrl: &ParsedController,
    sm_id: i64,
    visited_sms: &mut HashSet<i64>,
    out: &mut Vec<i64>,
) {
    if !visited_sms.insert(sm_id) {
        return;
    }
    let Some(sm) = ctrl.sms.get(&sm_id) else {
        return;
    };
    let mut found_entry = false;
    for &tid in &sm.entry_transitions {
        if let Some(tr) = ctrl.transitions.get(&tid) {
            if tr.dst_state != 0 {
                out.push(tr.dst_state);
                found_entry = true;
            } else if tr.dst_sm != 0 {
                collect_entry_states(ctrl, tr.dst_sm, visited_sms, out);
                found_entry = true;
            }
        }
    }
    if !found_entry {
        if sm.default_state != 0 {
            out.push(sm.default_state);
        } else {
            for &csm in &sm.child_sms {
                collect_entry_states(ctrl, csm, visited_sms, out);
            }
        }
    }
}

/// Walk a state-machine branch starting from `entry_state` triggered by `(param, target_val)`
/// to extract `(enter_guid, loop_guid, exit_guid)`.
fn trace_three_stage_branch(
    ctrl: &ParsedController,
    entry_state: i64,
    param: &str,
    target_val: Option<i32>,
    idle_guids: &HashSet<String>,
    clip_cache: &HashMap<String, HumanoidAnimClip>,
    require_humanoid: bool,
) -> (Option<String>, Option<String>, Option<String>) {
    // Phase 1: Walk forward along unconditional / non-exit transitions while condition is active
    // to find enter clip(s) and the steady-state loop clip (or state with off-transition).
    let mut pre_chain: Vec<i64> = Vec::new();
    let mut visited: HashSet<i64> = HashSet::new();
    let mut cur = entry_state;
    let mut off_start_state: Option<i64> = None;

    for _ in 0..16 {
        if !visited.insert(cur) {
            break;
        }
        pre_chain.push(cur);
        let Some(st) = ctrl.states.get(&cur) else {
            break;
        };

        let mut next_uncond: Option<i64> = None;
        let mut off_dst: Option<i64> = None;
        for &tid in &st.transitions {
            let Some(tr) = ctrl.transitions.get(&tid) else {
                continue;
            };
            if tr.conditions.iter().any(|c| is_cond_off(c, param, target_val)) {
                if tr.dst_state != 0 && off_dst.is_none() {
                    off_dst = Some(tr.dst_state);
                }
            } else if !tr.is_exit && tr.dst_state != 0 {
                // Unconditional or helper/Dummy exit-time continuation transition
                if next_uncond.is_none() {
                    next_uncond = Some(tr.dst_state);
                }
            }
        }

        if let Some(od) = off_dst {
            // If this state has an unconditional forward step AND an off-transition,
            // keep walking forward only if the state's clip is NOT looping (e.g. AFK Entering -> Enter Motion -> In AFK).
            let is_looping_here = st
                .motion_guid
                .as_ref()
                .and_then(|g| clip_cache.get(g))
                .map(|c| c.loop_time)
                .unwrap_or(false);
            if next_uncond.is_some() && !is_looping_here {
                cur = next_uncond.unwrap();
                continue;
            }
            off_start_state = Some(od);
            break;
        }

        if let Some(nxt) = next_uncond {
            cur = nxt;
        } else {
            break;
        }
    }

    // Filter pre_chain to valid in-package clips (excluding base idle/stand clips unless it's the only clip)
    let is_valid_clip = |g: &str| -> bool {
        if idle_guids.contains(g) {
            return false;
        }
        match clip_cache.get(g) {
            Some(c) => {
                if require_humanoid {
                    c.has_humanoid_motion()
                } else {
                    c.has_blendshapes()
                }
            }
            None => false,
        }
    };

    let mut valid_pre: Vec<(String, bool)> = Vec::new();
    for &sid in &pre_chain {
        if let Some(st) = ctrl.states.get(&sid) {
            if let Some(ref g) = st.motion_guid {
                if is_valid_clip(g) {
                    let is_loop = clip_cache.get(g).map(|c| c.loop_time).unwrap_or(false);
                    if valid_pre.last().map(|(lg, _)| lg.as_str()) != Some(g.as_str()) {
                        valid_pre.push((g.clone(), is_loop));
                    }
                }
            }
        }
    }

    let mut enter_guid: Option<String> = None;
    let mut loop_guid: Option<String> = None;
    if valid_pre.len() >= 2 {
        // First non-looping clip is enter, last (or first looping) clip is loop
        enter_guid = Some(valid_pre[0].0.clone());
        loop_guid = Some(valid_pre.last().unwrap().0.clone());
    } else if valid_pre.len() == 1 {
        let (g, is_loop) = &valid_pre[0];
        if *is_loop || off_start_state.is_some() {
            loop_guid = Some(g.clone());
        } else {
            enter_guid = Some(g.clone());
        }
    }

    // Phase 2: Walk post-off chain to find exit clip (non-looping, distinct from loop & idle)
    let mut exit_guid: Option<String> = None;
    if let Some(mut ecur) = off_start_state {
        let mut evisited: HashSet<i64> = HashSet::new();
        for _ in 0..8 {
            if !evisited.insert(ecur) {
                break;
            }
            let Some(st) = ctrl.states.get(&ecur) else {
                break;
            };
            if let Some(ref g) = st.motion_guid {
                if is_valid_clip(g)
                    && loop_guid.as_deref() != Some(g.as_str())
                    && enter_guid.as_deref() != Some(g.as_str())
                {
                    let is_loop = clip_cache.get(g).map(|c| c.loop_time).unwrap_or(false);
                    if !is_loop {
                        exit_guid = Some(g.clone());
                        break;
                    }
                }
            }
            let next = st
                .transitions
                .iter()
                .filter_map(|tid| ctrl.transitions.get(tid))
                .find(|tr| {
                    !tr.is_exit
                        && tr.dst_state != 0
                        && !tr.conditions.iter().any(|c| is_cond_on(c, param, target_val))
                })
                .map(|tr| tr.dst_state);
            if let Some(nxt) = next {
                ecur = nxt;
            } else {
                break;
            }
        }
    }

    (enter_guid, loop_guid, exit_guid)
}

/// Extract FX controller AFK facial emote clips `(face_enter, face_loop, face_exit)`.
fn extract_fx_afk_face_clips(
    fx_ctrl_guids: &[String],
    guid_to_text: &HashMap<String, String>,
) -> (
    Option<HumanoidAnimClip>,
    Option<HumanoidAnimClip>,
    Option<HumanoidAnimClip>,
) {
    let mut clip_cache: HashMap<String, HumanoidAnimClip> = HashMap::new();
    for ctrl_guid in fx_ctrl_guids {
        let Some(yaml) = guid_to_text.get(ctrl_guid) else {
            continue;
        };
        if !yaml.contains("AFK") {
            continue;
        }
        let ctrl = parse_controller_graph(yaml);
        // Find any transition (state transition 1101 OR SubStateMachine entry transition 1109) with AFK == true
        let mut candidate_entries: Vec<i64> = Vec::new();
        let mut idle_guids: HashSet<String> = HashSet::new();
        for st in ctrl.states.values() {
            for &tid in &st.transitions {
                let Some(tr) = ctrl.transitions.get(&tid) else {
                    continue;
                };
                if tr.conditions.iter().any(|c| is_cond_on(c, "AFK", None)) {
                    if let Some(ref g) = st.motion_guid {
                        idle_guids.insert(g.clone());
                    }
                    if tr.dst_state != 0 {
                        candidate_entries.push(tr.dst_state);
                    } else if tr.dst_sm != 0 {
                        let mut vs = HashSet::new();
                        collect_entry_states(&ctrl, tr.dst_sm, &mut vs, &mut candidate_entries);
                    }
                }
            }
        }
        for sm in ctrl.sms.values() {
            for &tid in &sm.entry_transitions {
                let Some(tr) = ctrl.transitions.get(&tid) else {
                    continue;
                };
                if tr.conditions.iter().any(|c| is_cond_on(c, "AFK", None)) {
                    if tr.dst_state != 0 {
                        candidate_entries.push(tr.dst_state);
                    } else if tr.dst_sm != 0 {
                        let mut vs = HashSet::new();
                        collect_entry_states(&ctrl, tr.dst_sm, &mut vs, &mut candidate_entries);
                    }
                }
            }
        }
        if candidate_entries.is_empty() {
            continue;
        }
        // Parse referenced .anim clips in this controller lazily
        for st in ctrl.states.values() {
            if let Some(ref g) = st.motion_guid {
                if !clip_cache.contains_key(g) {
                    if let Some(anim_txt) = guid_to_text.get(g) {
                        if anim_txt.contains("blendShape.") {
                            clip_cache.insert(g.clone(), parse_humanoid_anim_clip(anim_txt));
                        }
                    }
                }
            }
        }
        for entry in candidate_entries {
            let (eg, lg, xg) = trace_three_stage_branch(
                &ctrl,
                entry,
                "AFK",
                None,
                &idle_guids,
                &clip_cache,
                false,
            );
            if eg.is_some() || lg.is_some() || xg.is_some() {
                return (
                    eg.and_then(|g| clip_cache.get(&g).cloned()),
                    lg.and_then(|g| clip_cache.get(&g).cloned()),
                    xg.and_then(|g| clip_cache.get(&g).cloned()),
                );
            }
        }
    }
    (None, None, None)
}

/// Collect Action Layer (`type == 4`) controller GUIDs from VRCAvatarDescriptor + Modular Avatar MergeAnimator.
pub(crate) fn collect_action_controller_guids(
    prefab_docs_chain: &[(String, Vec<UnityDocument>)],
    ma_plan: Option<&ModularAvatarPlan>,
) -> Vec<String> {
    let mut guids: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    let action_replaced = ma_plan
        .map(|ma| {
            ma.merged_animators
                .iter()
                .any(|m| m.layer_type == 4 && m.merge_mode == 1)
        })
        .unwrap_or(false);

    if !action_replaced {
        for (_, docs) in prefab_docs_chain {
            for doc in docs {
                if doc.stripped || doc.class_id != 114 {
                    continue;
                }
                if doc.body.get("ViewPosition").is_none()
                    || doc.body.get("VisemeBlendShapes").is_none()
                {
                    continue;
                }
                if let Some(layers) = doc
                    .body
                    .get("baseAnimationLayers")
                    .and_then(YamlValue::as_seq)
                {
                    for layer in layers {
                        if layer.get_i64("type") == Some(4) {
                            if let Some(g) = layer
                                .get("animatorController")
                                .and_then(YamlValue::as_unity_ref)
                                .and_then(|r| r.guid)
                            {
                                if seen.insert(g.clone()) {
                                    guids.push(g);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if let Some(ma) = ma_plan {
        for m in &ma.merged_animators {
            if m.layer_type == 4 && !m.controller_guid.is_empty() {
                if seen.insert(m.controller_guid.clone()) {
                    guids.push(m.controller_guid.clone());
                }
            }
        }
    }

    guids
}

/// Extract all playable Humanoid Action sequences (AFK + menu-driven Action states)
/// from Action Layer controllers (`type == 4`) and pair AFK facial clips from FX controllers.
pub(crate) fn extract_action_sequences(
    prefab_docs_chain: &[(String, Vec<UnityDocument>)],
    ma_plan: Option<&ModularAvatarPlan>,
    fx_ctrl_guids: &[String],
    guid_to_text: &HashMap<String, String>,
    menu_param_names: &HashMap<(String, i32), (String, String, Option<String>)>, // (param, val) -> (name, category, icon_guid)
) -> Vec<ActionSequenceDef> {
    let action_ctrl_guids = collect_action_controller_guids(prefab_docs_chain, ma_plan);
    if action_ctrl_guids.is_empty() {
        return Vec::new();
    }

    let (fx_afk_enter, fx_afk_loop, fx_afk_exit) =
        extract_fx_afk_face_clips(fx_ctrl_guids, guid_to_text);

    let mut sequences: Vec<ActionSequenceDef> = Vec::new();
    let mut seen_triples: HashSet<(Option<String>, Option<String>, Option<String>)> = HashSet::new();
    let mut clip_cache: HashMap<String, HumanoidAnimClip> = HashMap::new();

    for ctrl_guid in &action_ctrl_guids {
        let Some(yaml) = guid_to_text.get(ctrl_guid) else {
            continue;
        };
        let ctrl = parse_controller_graph(yaml);

        // Pre-parse only in-package .anim clips referenced by this Action controller
        for st in ctrl.states.values() {
            if let Some(ref g) = st.motion_guid {
                if !clip_cache.contains_key(g) {
                    if let Some(anim_txt) = guid_to_text.get(g) {
                        if anim_txt.contains("m_FloatCurves:") {
                            let parsed = parse_humanoid_anim_clip(anim_txt);
                            if parsed.has_humanoid_motion() {
                                clip_cache.insert(g.clone(), parsed);
                            }
                        }
                    }
                }
            }
        }

        if clip_cache.is_empty() {
            continue;
        }

        // Collect base/idle state motion GUIDs (states with outgoing AFK==true or default states)
        let mut idle_guids: HashSet<String> = HashSet::new();
        for &rsm in &ctrl.layer_root_sms {
            if let Some(sm) = ctrl.sms.get(&rsm) {
                if let Some(st) = ctrl.states.get(&sm.default_state) {
                    if let Some(ref g) = st.motion_guid {
                        idle_guids.insert(g.clone());
                    }
                }
            }
        }

        // Pass 1: Extract AFK branches (transitions with AFK == true)
        struct CandidateBranch {
            label: String,
            category: String,
            icon_guid: Option<String>,
            param: String,
            target_val: Option<i32>,
            entry_states: Vec<i64>,
            is_afk: bool,
        }
        let mut branches: Vec<CandidateBranch> = Vec::new();

        for (&src_sid, st) in &ctrl.states {
            for &tid in &st.transitions {
                let Some(tr) = ctrl.transitions.get(&tid) else {
                    continue;
                };
                if tr.is_exit || (tr.dst_state == 0 && tr.dst_sm == 0) {
                    continue;
                }
                // Check AFK == true
                if tr.conditions.iter().any(|c| is_cond_on(c, "AFK", None)) {
                    if let Some(ref g) = st.motion_guid {
                        idle_guids.insert(g.clone());
                    }
                    let mut entries = Vec::new();
                    let label = if tr.dst_sm != 0 {
                        let mut vs = HashSet::new();
                        collect_entry_states(&ctrl, tr.dst_sm, &mut vs, &mut entries);
                        ctrl.sms
                            .get(&tr.dst_sm)
                            .map(|s| s.name.clone())
                            .filter(|n| !n.is_empty())
                            .unwrap_or_else(|| format!("AFK ({})", st.name))
                    } else {
                        entries.push(tr.dst_state);
                        ctrl.states
                            .get(&tr.dst_state)
                            .map(|s| s.name.clone())
                            .filter(|n| !n.is_empty())
                            .unwrap_or_else(|| format!("AFK ({})", src_sid))
                    };
                    branches.push(CandidateBranch {
                        label,
                        category: "Action".to_string(),
                        icon_guid: None,
                        param: "AFK".to_string(),
                        target_val: None,
                        entry_states: entries,
                        is_afk: true,
                    });
                    continue;
                }

                // Check menu-driven parameter transitions (e.g. VRCEmote == N or custom param == val/true)
                for cond in &tr.conditions {
                    if cond.event.is_empty()
                        || cond.event.eq_ignore_ascii_case("AFK")
                        || cond.event.eq_ignore_ascii_case("Seated")
                        || cond.event.eq_ignore_ascii_case("Grounded")
                        || cond.event.eq_ignore_ascii_case("TrackingType")
                    {
                        continue;
                    }
                    let target_v = match cond.mode {
                        1 => Some(1), // bool true
                        6 if cond.threshold.abs() > 0.01 => Some(cond.threshold.round() as i32),
                        _ => None,
                    };
                    let Some(tv) = target_v else {
                        continue;
                    };
                    let Some((label, category, icon_guid)) =
                        menu_param_names.get(&(cond.event.clone(), tv)).cloned()
                    else {
                        continue;
                    };
                    let mut entries = Vec::new();
                    if tr.dst_sm != 0 {
                        let mut vs = HashSet::new();
                        collect_entry_states(&ctrl, tr.dst_sm, &mut vs, &mut entries);
                    } else {
                        entries.push(tr.dst_state);
                    }
                    branches.push(CandidateBranch {
                        label,
                        category,
                        icon_guid,
                        param: cond.event.clone(),
                        target_val: Some(tv),
                        entry_states: entries,
                        is_afk: false,
                    });
                }
            }
        }

        // Sort branches deterministically so generated action IDs & wheel bindings are stable across runs
        branches.sort_by(|a, b| {
            a.category
                .cmp(&b.category)
                .then_with(|| a.label.cmp(&b.label))
                .then_with(|| a.param.cmp(&b.param))
        });

        // Trace each branch into a 1/2/3-stage action sequence (deduplicated by clip triple)
        for br in branches {
            for entry in br.entry_states {
                let (eg, lg, xg) = trace_three_stage_branch(
                    &ctrl,
                    entry,
                    &br.param,
                    br.target_val,
                    &idle_guids,
                    &clip_cache,
                    true,
                );
                if eg.is_none() && lg.is_none() && xg.is_none() {
                    continue;
                }
                let triple = (eg.clone(), lg.clone(), xg.clone());
                if !seen_triples.insert(triple) {
                    continue;
                }
                let slug: String = br
                    .label
                    .chars()
                    .map(|c| {
                        if c.is_ascii_alphanumeric() {
                            c.to_ascii_lowercase()
                        } else {
                            '_'
                        }
                    })
                    .collect();
                let id = format!("action_{}_{}", sequences.len(), slug.trim_matches('_'));
                sequences.push(ActionSequenceDef {
                    id,
                    name: br.label.clone(),
                    category: br.category.clone(),
                    icon_guid: br.icon_guid.clone(),
                    enter_clip: eg.and_then(|g| clip_cache.get(&g).cloned()),
                    loop_clip: lg.and_then(|g| clip_cache.get(&g).cloned()),
                    exit_clip: xg.and_then(|g| clip_cache.get(&g).cloned()),
                    face_enter_clip: if br.is_afk { fx_afk_enter.clone() } else { None },
                    face_loop_clip: if br.is_afk { fx_afk_loop.clone() } else { None },
                    face_exit_clip: if br.is_afk { fx_afk_exit.clone() } else { None },
                });
            }
        }
    }

    sequences
}

// ============================================================================
// 4. VrcActionRuntime: Direct-Bone Humanoid Muscle Evaluator & State Machine
// ============================================================================

#[derive(Clone, Debug)]
struct CompiledBlendShape {
    morph_idx: usize,
    curve: FloatCurve,
}

#[derive(Clone, Debug)]
struct CompiledMuscleClip {
    stop_time: f32,
    loop_time: bool,
    has_root_t: bool,
    root_t: [FloatCurve; 3],
    has_root_q: bool,
    root_q: [FloatCurve; 4],
    /// `(target_slot_in_runtime_bones, muscle_spec_idx, curve)`
    muscles: Vec<(usize, usize, FloatCurve)>,
    blendshapes: Vec<CompiledBlendShape>,
}

#[derive(Clone, Debug)]
struct CompiledActionSequence {
    enter: Option<CompiledMuscleClip>,
    loop_clip: Option<CompiledMuscleClip>,
    exit: Option<CompiledMuscleClip>,
    face_enter: Option<CompiledMuscleClip>,
    face_loop: Option<CompiledMuscleClip>,
    face_exit: Option<CompiledMuscleClip>,
}

#[derive(Clone, Copy, Debug)]
struct CompiledHumanBone {
    bone_idx: usize,
    tpose_calib: Quat,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ActionPhase {
    Idle,
    Entering { seq_idx: usize, time: f32 },
    Looping { seq_idx: usize, time: f32 },
    Exiting { seq_idx: usize, time: f32 },
}

#[derive(Clone, Debug)]
pub(crate) struct VrcActionRuntime {
    sequences: Vec<CompiledActionSequence>,
    id_to_index: HashMap<String, usize>,
    hips_bone_idx: Option<usize>,
    hips_scale: f32,
    /// Orthonormal RH character basis in model space: cols = (left, up, forward)
    basis_left: Vec3,
    basis_up: Vec3,
    basis_forward: Vec3,
    basis_quat: Quat,
    /// Ordered list of mapped humanoid bones (parents before children)
    human_bones: Vec<CompiledHumanBone>,
    phase: ActionPhase,
}

fn canonical_human_to_mmd(human_name: &str) -> Option<&'static str> {
    match human_name {
        "Hips" => Some("下半身"),
        "Spine" => Some("上半身"),
        "Chest" => Some("上半身2"),
        "UpperChest" => Some("上半身3"),
        "Neck" => Some("首"),
        "Head" => Some("頭"),
        "LeftEye" => Some("左目"),
        "RightEye" => Some("右目"),
        "LeftUpperLeg" => Some("左足"),
        "LeftLowerLeg" => Some("左ひざ"),
        "LeftFoot" => Some("左足首"),
        "LeftToes" => Some("左つま先"),
        "RightUpperLeg" => Some("右足"),
        "RightLowerLeg" => Some("右ひざ"),
        "RightFoot" => Some("右足首"),
        "RightToes" => Some("右つま先"),
        "LeftShoulder" => Some("左肩"),
        "LeftUpperArm" => Some("左腕"),
        "LeftLowerArm" => Some("左ひじ"),
        "LeftHand" => Some("左手首"),
        "RightShoulder" => Some("右肩"),
        "RightUpperArm" => Some("右腕"),
        "RightLowerArm" => Some("右ひじ"),
        "RightHand" => Some("右手首"),
        "Left Thumb Proximal" => Some("左親指０"),
        "Left Thumb Intermediate" => Some("左親指１"),
        "Left Thumb Distal" => Some("左親指２"),
        "Left Index Proximal" => Some("左人指１"),
        "Left Index Intermediate" => Some("左人指２"),
        "Left Index Distal" => Some("左人指３"),
        "Left Middle Proximal" => Some("左中指１"),
        "Left Middle Intermediate" => Some("左中指２"),
        "Left Middle Distal" => Some("左中指３"),
        "Left Ring Proximal" => Some("左薬指１"),
        "Left Ring Intermediate" => Some("左薬指２"),
        "Left Ring Distal" => Some("左薬指３"),
        "Left Little Proximal" => Some("左小指１"),
        "Left Little Intermediate" => Some("左小指２"),
        "Left Little Distal" => Some("左小指３"),
        "Right Thumb Proximal" => Some("右親指０"),
        "Right Thumb Intermediate" => Some("右親指１"),
        "Right Thumb Distal" => Some("右親指２"),
        "Right Index Proximal" => Some("右人指１"),
        "Right Index Intermediate" => Some("右人指２"),
        "Right Index Distal" => Some("右人指３"),
        "Right Middle Proximal" => Some("右中指１"),
        "Right Middle Intermediate" => Some("右中指２"),
        "Right Middle Distal" => Some("右中指３"),
        "Right Ring Proximal" => Some("右薬指１"),
        "Right Ring Intermediate" => Some("右薬指２"),
        "Right Ring Distal" => Some("右薬指３"),
        "Right Little Proximal" => Some("右小指１"),
        "Right Little Intermediate" => Some("右小指２"),
        "Right Little Distal" => Some("右小指３"),
        _ => None,
    }
}

/// Normalize Unity Humanoid bone name (e.g. `"LeftThumbProximal"` or `"Left Thumb Proximal"` -> canonical).
fn normalize_human_name(raw: &str) -> String {
    raw.chars()
        .filter(|c| !c.is_whitespace() && *c != '_' && *c != '-')
        .flat_map(|c| c.to_lowercase())
        .collect()
}

impl VrcActionRuntime {
    pub(crate) fn compile(
        defs: &[ActionSequenceDef],
        bone_set: &BoneManager,
        fbx_humanoid_bones: &HashMap<String, String>, // fbx_bone_name -> unity_human_name
        fbx_node_names: &[String],
        virtual_bone_offset: usize,
        morph_lookup: &HashMap<String, usize>,
    ) -> Option<Self> {
        if defs.is_empty() {
            return None;
        }

        // 1. Resolve Unity Humanoid bone name -> BoneSet index
        // Priority A: fbx_meta humanDescription (fbx_bone_name -> unity_human_name)
        let mut fbx_name_to_bone_idx: HashMap<String, usize> = HashMap::new();
        for (ni, name) in fbx_node_names.iter().enumerate() {
            let bi = ni + virtual_bone_offset;
            if bi < bone_set.bone_count() && !name.is_empty() {
                fbx_name_to_bone_idx
                    .entry(name.to_ascii_lowercase())
                    .or_insert(bi);
            }
        }
        let mut human_norm_to_bone_idx: HashMap<String, usize> = HashMap::new();
        for (fbx_bone, human_name) in fbx_humanoid_bones {
            if let Some(&bi) = fbx_name_to_bone_idx.get(&fbx_bone.to_ascii_lowercase()) {
                human_norm_to_bone_idx.insert(normalize_human_name(human_name), bi);
            }
        }

        let resolve_human_bone = |human_name: &str| -> Option<usize> {
            let norm = normalize_human_name(human_name);
            if let Some(&bi) = human_norm_to_bone_idx.get(&norm) {
                return Some(bi);
            }
            if let Some(mmd) = canonical_human_to_mmd(human_name) {
                if let Some(bi) = bone_set.find_bone_by_name(mmd) {
                    return Some(bi);
                }
            }
            None
        };

        let hips_bone_idx = resolve_human_bone("Hips")
            .or_else(|| bone_set.find_bone_by_name("センター"));

        let hips_scale = hips_bone_idx
            .and_then(|bi| bone_set.get_bone(bi))
            .map(|b| b.initial_position.y.abs())
            .filter(|&y| y > 0.1)
            .unwrap_or(10.0);

        // 2. Determine character's canonical RH basis (left, up, forward):
        //    In RH coordinates: left × up = forward (character's nose direction).
        let basis_up = Vec3::Y;
        let basis_left = match (
            resolve_human_bone("LeftUpperArm").and_then(|i| bone_set.get_bone(i)),
            resolve_human_bone("RightUpperArm").and_then(|i| bone_set.get_bone(i)),
        ) {
            (Some(l), Some(r)) => {
                let mut d = l.initial_position - r.initial_position;
                d.y = 0.0;
                if d.length_squared() > 1e-6 {
                    d.normalize()
                } else {
                    Vec3::X
                }
            }
            _ => Vec3::X,
        };
        let basis_forward = basis_left.cross(basis_up).normalize_or_zero();
        let basis_mat = glam::Mat3::from_cols(basis_left, basis_up, basis_forward);
        let basis_quat = Quat::from_mat3(&basis_mat).normalize();

        // 3. Collect all distinct Humanoid bone names referenced in MUSCLE_TABLE and compute T-Pose calibration
        let mut human_to_slot: HashMap<&'static str, usize> = HashMap::new();
        let mut human_bones: Vec<CompiledHumanBone> = Vec::new();
        let mut calib_accum: HashMap<usize, Quat> = HashMap::new();

        // Compute T-Pose calibration in parent-before-child order for major limbs
        let limb_tpose_targets: &[(&str, &str, Vec3)] = &[
            ("LeftUpperArm", "LeftLowerArm", basis_left),
            ("LeftLowerArm", "LeftHand", basis_left),
            ("RightUpperArm", "RightLowerArm", -basis_left),
            ("RightLowerArm", "RightHand", -basis_left),
            ("LeftUpperLeg", "LeftLowerLeg", -basis_up),
            ("LeftLowerLeg", "LeftFoot", -basis_up),
            ("RightUpperLeg", "RightLowerLeg", -basis_up),
            ("RightLowerLeg", "RightFoot", -basis_up),
        ];
        let mut bone_tpose_calib: HashMap<usize, Quat> = HashMap::new();
        for &(parent_h, child_h, target_dir) in limb_tpose_targets {
            let (Some(p_idx), Some(c_idx)) = (resolve_human_bone(parent_h), resolve_human_bone(child_h)) else {
                continue;
            };
            let (Some(pb), Some(cb)) = (bone_set.get_bone(p_idx), bone_set.get_bone(c_idx)) else {
                continue;
            };
            let raw_dir = (cb.initial_position - pb.initial_position).normalize_or_zero();
            if raw_dir.length_squared() < 0.5 {
                continue;
            }
            // Walk up to find inherited calibration from ancestor
            let mut ancestor_q = Quat::IDENTITY;
            let mut cur_p = pb.parent_index;
            let mut guard = 0;
            while cur_p >= 0 && guard < 16 {
                if let Some(&q) = calib_accum.get(&(cur_p as usize)) {
                    ancestor_q = q;
                    break;
                }
                cur_p = bone_set
                    .get_bone(cur_p as usize)
                    .map(|b| b.parent_index)
                    .unwrap_or(-1);
                guard += 1;
            }
            let cur_dir = (ancestor_q * raw_dir).normalize_or_zero();
            let delta = Quat::from_rotation_arc(cur_dir, target_dir);
            // Clamp extreme calibration angles (> 75 deg) to avoid twisting malformed rigs
            let (_axis, angle) = delta.to_axis_angle();
            let local_q = if angle.abs() < 75.0_f32.to_radians() {
                delta
            } else {
                Quat::IDENTITY
            };
            bone_tpose_calib.insert(p_idx, local_q);
            calib_accum.insert(p_idx, (local_q * ancestor_q).normalize());
        }

        for spec in MUSCLE_TABLE {
            if human_to_slot.contains_key(spec.human_bone) {
                continue;
            }
            if let Some(bi) = resolve_human_bone(spec.human_bone) {
                let slot = human_bones.len();
                let tpose_calib = bone_tpose_calib.get(&bi).copied().unwrap_or(Quat::IDENTITY);
                human_bones.push(CompiledHumanBone {
                    bone_idx: bi,
                    tpose_calib,
                });
                human_to_slot.insert(spec.human_bone, slot);
            }
        }

        // 4. Compile clips
        let compile_clip = |clip: &HumanoidAnimClip| -> CompiledMuscleClip {
            let mut muscles = Vec::with_capacity(clip.muscles.len());
            for (mi, curve) in &clip.muscles {
                let spec = &MUSCLE_TABLE[*mi];
                if let Some(&slot) = human_to_slot.get(spec.human_bone) {
                    muscles.push((slot, *mi, curve.clone()));
                }
            }
            let mut blendshapes = Vec::new();
            for bs in &clip.blendshapes {
                let key_with_node =
                    format!("{} [{}]", bs.blendshape_name, bs.node_name).to_ascii_lowercase();
                let key_plain = bs.blendshape_name.to_ascii_lowercase();
                if let Some(&morph_idx) = morph_lookup
                    .get(&key_with_node)
                    .or_else(|| morph_lookup.get(&key_plain))
                {
                    blendshapes.push(CompiledBlendShape {
                        morph_idx,
                        curve: bs.curve.clone(),
                    });
                }
            }
            CompiledMuscleClip {
                stop_time: clip.stop_time.max(0.01),
                loop_time: clip.loop_time,
                has_root_t: clip.has_root_t,
                root_t: clip.root_t.clone(),
                has_root_q: clip.has_root_q,
                root_q: clip.root_q.clone(),
                muscles,
                blendshapes,
            }
        };

        let mut sequences = Vec::with_capacity(defs.len());
        let mut id_to_index = HashMap::with_capacity(defs.len());
        for def in defs {
            let idx = sequences.len();
            id_to_index.insert(def.id.clone(), idx);
            sequences.push(CompiledActionSequence {
                enter: def.enter_clip.as_ref().map(&compile_clip),
                loop_clip: def.loop_clip.as_ref().map(&compile_clip),
                exit: def.exit_clip.as_ref().map(&compile_clip),
                face_enter: def.face_enter_clip.as_ref().map(&compile_clip),
                face_loop: def.face_loop_clip.as_ref().map(&compile_clip),
                face_exit: def.face_exit_clip.as_ref().map(&compile_clip),
            });
        }

        Some(Self {
            sequences,
            id_to_index,
            hips_bone_idx,
            hips_scale,
            basis_left,
            basis_up,
            basis_forward,
            basis_quat,
            human_bones,
            phase: ActionPhase::Idle,
        })
    }

    pub fn is_active(&self) -> bool {
        !matches!(self.phase, ActionPhase::Idle)
    }

    /// Trigger an action by ID, or stop it when `action_id` is empty.
    /// When stopping: `graceful == true` plays the exit clip if present; `graceful == false` stops immediately.
    pub fn set_action(&mut self, action_id: &str, graceful: bool) {
        if action_id.is_empty() {
            if !graceful {
                self.phase = ActionPhase::Idle;
                return;
            }
            match self.phase {
                ActionPhase::Entering { seq_idx, .. } | ActionPhase::Looping { seq_idx, .. } => {
                    if self.sequences.get(seq_idx).and_then(|s| s.exit.as_ref()).is_some() {
                        self.phase = ActionPhase::Exiting { seq_idx, time: 0.0 };
                    } else {
                        self.phase = ActionPhase::Idle;
                    }
                }
                ActionPhase::Exiting { .. } | ActionPhase::Idle => {}
            }
            return;
        }

        let Some(&seq_idx) = self.id_to_index.get(action_id) else {
            self.phase = ActionPhase::Idle;
            return;
        };
        let seq = &self.sequences[seq_idx];
        if seq.enter.is_some() {
            self.phase = ActionPhase::Entering { seq_idx, time: 0.0 };
        } else if seq.loop_clip.is_some() {
            self.phase = ActionPhase::Looping { seq_idx, time: 0.0 };
        } else if seq.exit.is_some() {
            self.phase = ActionPhase::Exiting { seq_idx, time: 0.0 };
        } else {
            self.phase = ActionPhase::Idle;
        }
    }

    /// Advance the state machine clock by `dt` seconds.
    pub fn advance(&mut self, dt: f32) {
        let dt = dt.max(0.0).min(0.25);
        match self.phase {
            ActionPhase::Idle => {}
            ActionPhase::Entering { seq_idx, time } => {
                let next_t = time + dt;
                let stop = self.sequences[seq_idx]
                    .enter
                    .as_ref()
                    .map(|c| c.stop_time)
                    .unwrap_or(0.0);
                if next_t >= stop {
                    if self.sequences[seq_idx].loop_clip.is_some() {
                        self.phase = ActionPhase::Looping {
                            seq_idx,
                            time: next_t - stop,
                        };
                    } else {
                        self.phase = ActionPhase::Idle;
                    }
                } else {
                    self.phase = ActionPhase::Entering {
                        seq_idx,
                        time: next_t,
                    };
                }
            }
            ActionPhase::Looping { seq_idx, time } => {
                let stop = self.sequences[seq_idx]
                    .loop_clip
                    .as_ref()
                    .map(|c| c.stop_time)
                    .unwrap_or(1.0)
                    .max(0.01);
                let next_t = (time + dt) % stop;
                self.phase = ActionPhase::Looping {
                    seq_idx,
                    time: next_t,
                };
            }
            ActionPhase::Exiting { seq_idx, time } => {
                let next_t = time + dt;
                let stop = self.sequences[seq_idx]
                    .exit
                    .as_ref()
                    .map(|c| c.stop_time)
                    .unwrap_or(0.0);
                if next_t >= stop {
                    self.phase = ActionPhase::Idle;
                } else {
                    self.phase = ActionPhase::Exiting {
                        seq_idx,
                        time: next_t,
                    };
                }
            }
        }
    }

    fn current_body_and_face(&self) -> Option<(&CompiledMuscleClip, Option<&CompiledMuscleClip>, f32)> {
        match self.phase {
            ActionPhase::Idle => None,
            ActionPhase::Entering { seq_idx, time } => {
                let seq = &self.sequences[seq_idx];
                seq.enter
                    .as_ref()
                    .map(|c| (c, seq.face_enter.as_ref(), time))
            }
            ActionPhase::Looping { seq_idx, time } => {
                let seq = &self.sequences[seq_idx];
                seq.loop_clip
                    .as_ref()
                    .map(|c| (c, seq.face_loop.as_ref(), time))
            }
            ActionPhase::Exiting { seq_idx, time } => {
                let seq = &self.sequences[seq_idx];
                seq.exit
                    .as_ref()
                    .map(|c| (c, seq.face_exit.as_ref(), time))
            }
        }
    }

    /// Evaluate the active Humanoid Muscle pose directly onto `BoneManager`.
    /// Caller should reset bone transforms beforehand (same contract as `pz_replacement`).
    pub fn evaluate_pose(&self, bone_set: &mut BoneManager) {
        let Some((clip, _, time)) = self.current_body_and_face() else {
            return;
        };

        // 1. Apply RootT and RootQ to Hips (preserving full XYZ translation & rotation)
        if let Some(hips_idx) = self.hips_bone_idx {
            if let Some(hips) = bone_set.get_bone_mut(hips_idx) {
                if clip.has_root_t {
                    let tx = clip.root_t[0].evaluate(time);
                    let ty = clip.root_t[1].evaluate(time) - 1.0;
                    let tz = clip.root_t[2].evaluate(time);
                    // Unity LH (+X right = -basis_left, +Y up, +Z forward) -> RH model space
                    let delta = (self.basis_left * (-tx)
                        + self.basis_up * ty
                        + self.basis_forward * tz)
                        * self.hips_scale;
                    hips.animation_translate = delta;
                }
                if clip.has_root_q {
                    let qx = clip.root_q[0].evaluate(time);
                    let qy = clip.root_q[1].evaluate(time);
                    let qz = clip.root_q[2].evaluate(time);
                    let qw = clip.root_q[3].evaluate(time);
                    // Unity LH -> RH (X reflected: X_u = -L, Y_u = +U, Z_u = +F) => (qx, -qy, -qz, qw)
                    let q_char = Quat::from_xyzw(qx, -qy, -qz, qw);
                    if q_char.length_squared() > 1e-6 {
                        let q_char = q_char.normalize();
                        let q_model = (self.basis_quat * q_char * self.basis_quat.conjugate())
                            .normalize();
                        hips.animation_rotate = q_model;
                    }
                }
            }
        }

        // 2. Accumulate (rx, ry, rz) angles per mapped Humanoid bone
        let mut angles: Vec<[f32; 3]> = vec![[0.0; 3]; self.human_bones.len()];
        let mut touched: Vec<bool> = vec![false; self.human_bones.len()];
        for &(slot, spec_idx, ref curve) in &clip.muscles {
            let spec = &MUSCLE_TABLE[spec_idx];
            let mval = curve.evaluate(time);
            let rad = spec.angle_rad(mval);
            match spec.axis {
                MuscleAxis::X => angles[slot][0] += rad,
                MuscleAxis::Y => angles[slot][1] += rad,
                MuscleAxis::Z => angles[slot][2] += rad,
            }
            touched[slot] = true;
        }

        // 3. Apply calibrated local rotation per Humanoid bone
        for (slot, hb) in self.human_bones.iter().enumerate() {
            if !touched[slot] && hb.tpose_calib == Quat::IDENTITY {
                continue;
            }
            let [ax, ay, az] = angles[slot];
            // Compose in canonical RH character basis (Z roll, X pitch, Y yaw/twist)
            let qx = Quat::from_axis_angle(self.basis_left, ax);
            let qy = Quat::from_axis_angle(self.basis_up, ay);
            let qz = Quat::from_axis_angle(self.basis_forward, az);
            let q_muscle = (qz * qx * qy).normalize();
            let q_final = (q_muscle * hb.tpose_calib).normalize();
            if let Some(bone) = bone_set.get_bone_mut(hb.bone_idx) {
                bone.animation_rotate = q_final;
            }
        }
    }

    /// Evaluate clip built-in `blendShape.*` curves AND paired FX AFK facial emote curves.
    /// Does not overwrite morphs that already have a higher explicit user weight.
    pub fn evaluate_morphs(&self, morph_manager: &mut MorphManager) {
        let Some((clip, face_clip_opt, time)) = self.current_body_and_face() else {
            return;
        };

        for bs in &clip.blendshapes {
            let w = (bs.curve.evaluate(time) / 100.0).clamp(0.0, 1.0);
            if w > 1e-4 {
                let cur = morph_manager.get_morph_weight(bs.morph_idx);
                if w > cur {
                    morph_manager.set_morph_weight(bs.morph_idx, w);
                }
            }
        }

        if let Some(face) = face_clip_opt {
            let ft = if face.loop_time && face.stop_time > 0.01 {
                time % face.stop_time
            } else {
                time.min(face.stop_time)
            };
            for bs in &face.blendshapes {
                let w = (bs.curve.evaluate(ft) / 100.0).clamp(0.0, 1.0);
                if w > 1e-4 {
                    let cur = morph_manager.get_morph_weight(bs.morph_idx);
                    if w > cur {
                        morph_manager.set_morph_weight(bs.morph_idx, w);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 5. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_float_curve_hermite_and_clamping() {
        let curve = FloatCurve {
            keys: vec![
                FloatKeyframe {
                    time: 0.0,
                    value: 0.0,
                    in_slope: 0.0,
                    out_slope: 1.0,
                },
                FloatKeyframe {
                    time: 1.0,
                    value: 1.0,
                    in_slope: 1.0,
                    out_slope: 0.0,
                },
            ],
        };
        assert!((curve.evaluate(-0.5) - 0.0).abs() < 1e-5);
        assert!((curve.evaluate(0.5) - 0.5).abs() < 1e-5);
        assert!((curve.evaluate(1.5) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_parse_humanoid_anim_clip_muscles_and_blendshape() {
        let yaml = r#"%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!74 &7400000
AnimationClip:
  m_Name: test_afk
  m_FloatCurves:
  - serializedVersion: 2
    curve:
      serializedVersion: 2
      m_Curve:
      - serializedVersion: 3
        time: 0
        value: 0.78
        inSlope: 0
        outSlope: 0
      - serializedVersion: 3
        time: 2.0
        value: 0.78
        inSlope: 0
        outSlope: 0
    attribute: RootT.y
    path: 
    classID: 95
  - serializedVersion: 2
    curve:
      serializedVersion: 2
      m_Curve:
      - serializedVersion: 3
        time: 0
        value: -0.538
        inSlope: 0
        outSlope: 0
    attribute: Left Upper Leg Front-Back
    path: 
    classID: 95
  - serializedVersion: 2
    curve:
      serializedVersion: 2
      m_Curve:
      - serializedVersion: 3
        time: 0
        value: 0
        inSlope: 0
        outSlope: 0
      - serializedVersion: 3
        time: 1.0
        value: 100
        inSlope: 0
        outSlope: 0
    attribute: blendShape.eye_close
    path: Body
    classID: 137
  m_AnimationClipSettings:
    m_StopTime: 2.0
    m_LoopTime: 1
"#;
        let clip = parse_humanoid_anim_clip(yaml);
        assert!(clip.has_root_t);
        assert!((clip.root_t[1].evaluate(0.5) - 0.78).abs() < 1e-4);
        assert_eq!(clip.muscles.len(), 1);
        assert_eq!(clip.blendshapes.len(), 1);
        assert_eq!(clip.blendshapes[0].node_name, "Body");
        assert_eq!(clip.blendshapes[0].blendshape_name, "eye_close");
        assert!((clip.blendshapes[0].curve.evaluate(1.0) - 100.0).abs() < 1e-4);
        assert!(clip.loop_time);
        assert!((clip.stop_time - 2.0).abs() < 1e-4);
    }

    #[test]
    fn test_action_runtime_three_stage_and_interrupt() {
        let make_clip = |stop: f32, loop_time: bool| HumanoidAnimClip {
            stop_time: stop,
            loop_time,
            has_root_t: true,
            root_t: [
                FloatCurve::default(),
                FloatCurve {
                    keys: vec![FloatKeyframe {
                        time: 0.0,
                        value: 0.8,
                        in_slope: 0.0,
                        out_slope: 0.0,
                    }],
                },
                FloatCurve::default(),
            ],
            ..Default::default()
        };
        let def = ActionSequenceDef {
            id: "action_0_standing_afk".to_string(),
            name: "Standing AFK".to_string(),
            category: "Action".to_string(),
            icon_guid: None,
            enter_clip: Some(make_clip(1.0, false)),
            loop_clip: Some(make_clip(2.0, true)),
            exit_clip: Some(make_clip(1.0, false)),
            face_enter_clip: None,
            face_loop_clip: None,
            face_exit_clip: None,
        };
        let bone_set = BoneManager::new();
        let mut rt = VrcActionRuntime::compile(
            &[def],
            &bone_set,
            &HashMap::new(),
            &[],
            0,
            &HashMap::new(),
        )
        .expect("compile runtime");

        assert!(!rt.is_active());
        rt.set_action("action_0_standing_afk", true);
        assert!(matches!(rt.phase, ActionPhase::Entering { .. }));
        for _ in 0..3 {
            rt.advance(0.2);
        }
        assert!(matches!(rt.phase, ActionPhase::Entering { .. }));
        for _ in 0..3 {
            rt.advance(0.2);
        }
        assert!(matches!(rt.phase, ActionPhase::Looping { .. }));
        // Graceful stop -> Exiting
        rt.set_action("", true);
        assert!(matches!(rt.phase, ActionPhase::Exiting { .. }));
        for _ in 0..6 {
            rt.advance(0.2);
        }
        assert!(!rt.is_active());

        // Immediate interrupt -> Idle without Exiting
        rt.set_action("action_0_standing_afk", true);
        for _ in 0..6 {
            rt.advance(0.2);
        }
        assert!(matches!(rt.phase, ActionPhase::Looping { .. }));
        rt.set_action("", false);
        assert!(!rt.is_active());
    }
}
