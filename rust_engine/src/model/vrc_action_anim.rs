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

#[derive(Clone, Debug)]
pub(crate) struct BoneEulerCurve {
    pub path: String,
    pub xyz_deg: [FloatCurve; 3],
}

#[derive(Clone, Debug)]
pub(crate) struct BoneRotationCurve {
    pub path: String,
    pub xyzw: [FloatCurve; 4],
}

#[derive(Clone, Debug)]
pub(crate) struct ToggleCurve {
    pub path: String,
    /// `true` for GameObject `m_IsActive`, `false` for component `m_Enabled`.
    pub is_game_object_active: bool,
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
    /// Non-Humanoid bone local Euler rotation curves (`m_EulerCurves`, degrees)
    pub euler_curves: Vec<BoneEulerCurve>,
    /// Non-Humanoid bone local quaternion rotation curves (`m_RotationCurves`)
    pub rotation_curves: Vec<BoneRotationCurve>,
    /// `m_IsActive` / `m_Enabled` component/GameObject toggle curves (e.g. AFK zero-gravity PhysBones)
    pub toggle_curves: Vec<ToggleCurve>,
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
// 2. Unity Humanoid Muscle Table (54 Humanoid Bones & 95 Standard Muscles)
// ============================================================================

/// Exact Unity Humanoid bone rig parameters expressed in canonical RH character T-Pose space
/// (`+X = Left`, `+Y = Up`, `+Z = Forward`).
///
/// For any muscle triplet `(mx, my, mz)` in radians (using asymmetric `min_deg`/`max_deg`):
///   `q_char_delta = pre_char * swing_twist(mx * s[0], -my * s[1], -mz * s[2]) * inv_post_char`
///
/// Derived from Unity HumanTrait `preQ`, `postQ_inverse`, `Signs`, `MuscleDefaultMin/Max`
/// conjugated by canonical RH T-Pose bone frames so all 54 bones evaluate with 0 deg error
/// relative to Unity Mecanim Humanoid without Euler-order / gimbal artifacts.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HumanBoneRig {
    #[allow(dead_code)]
    pub human_bone: &'static str,
    pub pre_char: [f32; 4],
    pub inv_post_char: [f32; 4],
    pub signs: [f32; 3],
}

impl HumanBoneRig {
    #[inline]
    pub fn pre_char_quat(&self) -> Quat {
        Quat::from_xyzw(
            self.pre_char[0],
            self.pre_char[1],
            self.pre_char[2],
            self.pre_char[3],
        )
    }

    #[inline]
    pub fn inv_post_char_quat(&self) -> Quat {
        Quat::from_xyzw(
            self.inv_post_char[0],
            self.inv_post_char[1],
            self.inv_post_char[2],
            self.inv_post_char[3],
        )
    }
}

/// Unity Mecanim exact swing-twist quaternion composition:
/// twist (`x`) around local `+X` applied first, followed by simultaneous swing (`y, z`) in the YZ plane.
#[inline]
pub(crate) fn swing_twist(x: f32, y: f32, z: f32) -> Quat {
    let yz = (y * y + z * z).sqrt();
    let sinc = if yz.abs() < 1e-8 {
        0.5
    } else {
        (0.5 * yz).sin() / yz
    };
    let swing_w = (0.5 * yz).cos();
    let twist_w = (0.5 * x).cos();
    let twist_x = (0.5 * x).sin();
    Quat::from_xyzw(
        swing_w * twist_x,
        (z * twist_x + y * twist_w) * sinc,
        (z * twist_w - y * twist_x) * sinc,
        swing_w * twist_w,
    )
    .normalize()
}

/// Evaluate the exact T-Pose-relative local rotation in canonical RH character space
/// (`+X = Left`, `+Y = Up`, `+Z = Forward`) for a Humanoid bone.
#[inline]
pub(crate) fn evaluate_human_bone_char_delta(rig_idx: usize, muscle_rads: [f32; 3]) -> Quat {
    let rig = &HUMAN_BONE_RIG[rig_idx];
    let st = swing_twist(
        muscle_rads[0] * rig.signs[0],
        -muscle_rads[1] * rig.signs[1],
        -muscle_rads[2] * rig.signs[2],
    );
    (rig.pre_char_quat() * st * rig.inv_post_char_quat()).normalize()
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct MuscleSpec {
    pub muscle_name: &'static str,
    pub human_bone: &'static str,
    /// Index into `HUMAN_BONE_RIG`.
    pub rig_idx: usize,
    /// Unity DOF slot on the bone: `0` = twist (X), `1` = swing Y, `2` = swing Z.
    pub slot: u8,
    /// Unity `MuscleDefaultMin` in degrees (negative, used when `muscle_val < 0`).
    pub min_deg: f32,
    /// Unity `MuscleDefaultMax` in degrees (positive, used when `muscle_val >= 0`).
    pub max_deg: f32,
}

impl MuscleSpec {
    #[inline]
    pub fn angle_rad(&self, muscle_val: f32) -> f32 {
        let clamped = muscle_val.clamp(-2.5, 2.5);
        let span_deg = if clamped >= 0.0 {
            self.max_deg
        } else {
            -self.min_deg
        };
        (clamped * span_deg).to_radians()
    }
}

macro_rules! rig {
    ($bone:expr, $pre:expr, $inv_post:expr, $signs:expr) => {
        HumanBoneRig {
            human_bone: $bone,
            pre_char: $pre,
            inv_post_char: $inv_post,
            signs: $signs,
        }
    };
}

macro_rules! ms {
    ($name:expr, $bone:expr, $rig_idx:expr, $slot:expr, $min:expr, $max:expr) => {
        MuscleSpec {
            muscle_name: $name,
            human_bone: $bone,
            rig_idx: $rig_idx,
            slot: $slot,
            min_deg: $min,
            max_deg: $max,
        }
    };
}

pub(crate) static HUMAN_BONE_RIG: &[HumanBoneRig] = &[
    rig!("LeftUpperLeg", [-0.6264371, -0.3485484, 0.5914372, 0.3691783], [0.5095184, 0.4897685, -0.4810485, 0.5187584], [1.0, 1.0, 1.0]),
    rig!("RightUpperLeg", [-0.5914372, -0.3691783, 0.6264371, 0.3485484], [0.4810485, 0.5187584, -0.5095184, 0.4897685], [-1.0, -1.0, 1.0]),
    rig!("LeftLowerLeg", [-0.0442198, -0.6969067, 0.0431298, 0.7144966], [-0.4931210, -0.5061610, 0.4809709, -0.5189410], [1.0, -1.0, -1.0]),
    rig!("RightLowerLeg", [-0.0431298, -0.7144966, 0.0442198, 0.6969067], [-0.4809709, -0.5189410, 0.4931210, -0.5061610], [-1.0, 1.0, -1.0]),
    rig!("LeftFoot", [0.5000000, 0.5000000, -0.5000000, -0.5000000], [-0.5000000, -0.5000000, 0.5000000, -0.5000000], [1.0, 1.0, 1.0]),
    rig!("RightFoot", [0.5000000, 0.5000000, -0.5000000, -0.5000000], [-0.5000000, -0.5000000, 0.5000000, -0.5000000], [-1.0, -1.0, 1.0]),
    rig!("Spine", [0.4681496, -0.5299396, 0.4681496, -0.5299396], [-0.4681496, 0.5299396, -0.4681496, -0.5299396], [1.0, 1.0, 1.0]),
    rig!("Chest", [0.5266109, -0.4718908, 0.5266109, -0.4718908], [-0.5266109, 0.4718908, -0.5266109, -0.4718908], [1.0, 1.0, 1.0]),
    rig!("Neck", [0.4664182, -0.5315979, 0.4674782, -0.5303979], [-0.4664182, 0.5315979, -0.4674782, -0.5303979], [1.0, 1.0, 1.0]),
    rig!("Head", [-0.5000000, 0.5000000, -0.5000000, 0.5000000], [0.5000000, -0.5000000, 0.5000000, 0.5000000], [1.0, 1.0, 1.0]),
    rig!("LeftShoulder", [0.0304699, -0.0026100, -0.9958970, -0.0851697], [-0.0304699, 0.0026100, 0.9958970, -0.0851697], [1.0, 1.0, -1.0]),
    rig!("RightShoulder", [-0.0026100, 0.0304699, 0.0851797, 0.9958962], [-0.0026100, 0.0304699, 0.0851797, -0.9958962], [-1.0, 1.0, 1.0]),
    rig!("LeftUpperArm", [0.2479293, 0.0042000, -0.9022373, -0.3528190], [-0.0041900, 0.0001000, 0.9997207, -0.0232600], [1.0, 1.0, -1.0]),
    rig!("RightUpperArm", [-0.0042000, -0.2479293, -0.3528190, -0.9022373], [0.0001000, -0.0041900, -0.0232600, 0.9997207], [-1.0, 1.0, 1.0]),
    rig!("LeftLowerArm", [0.4758400, -0.5220100, -0.5230500, -0.4769700], [0.0283400, -0.7064765, -0.7065373, 0.0298801], [1.0, 1.0, -1.0]),
    rig!("RightLowerArm", [-0.5220173, 0.4758376, 0.4769676, 0.5230473], [0.7064765, -0.0283400, -0.0298801, 0.7065373], [-1.0, 1.0, 1.0]),
    rig!("LeftHand", [-0.0411700, 0.0000403, 0.9991516, 0.0010897], [-0.0411701, 0.0000400, 0.9991516, -0.0010900], [1.0, 1.0, -1.0]),
    rig!("RightHand", [-0.0000403, 0.0411700, 0.0010897, 0.9991516], [0.0000400, -0.0411701, -0.0010900, 0.9991516], [-1.0, 1.0, 1.0]),
    rig!("LeftToes", [-0.7071068, -0.0000000, 0.7071068, 0.0000000], [-0.7071068, 0.0000000, 0.7071068, 0.0000000], [1.0, 1.0, 1.0]),
    rig!("RightToes", [-0.7071068, -0.0000000, 0.7071068, 0.0000000], [-0.7071068, 0.0000000, 0.7071068, 0.0000000], [-1.0, -1.0, 1.0]),
    rig!("LeftEye", [0.7071068, 0.0000000, -0.7071068, 0.0000000], [-0.7071068, 0.0000000, 0.7071068, 0.0000000], [-1.0, 1.0, -1.0]),
    rig!("RightEye", [0.7071068, 0.0000000, -0.7071068, 0.0000000], [-0.7071068, 0.0000000, 0.7071068, 0.0000000], [1.0, -1.0, -1.0]),
    rig!("Jaw", [0.0000000, 0.7071068, 0.0000000, 0.7071068], [-0.0000000, -0.7071068, -0.0000000, 0.7071068], [1.0, 1.0, 1.0]),
    rig!("Left Thumb Proximal", [0.2551591, -0.6282077, -0.5806979, -0.4505984], [-0.2852008, 0.6509293, 0.5665481, -0.4171030], [1.0, -1.0, 1.0]),
    rig!("Left Thumb Intermediate", [0.1226640, -0.7075917, -0.6386245, -0.2764529], [-0.2495583, 0.6733893, 0.5775512, -0.3882038], [1.0, -1.0, 1.0]),
    rig!("Left Thumb Distal", [0.1088182, -0.7151664, -0.6353885, -0.2701427], [-0.2373248, 0.6833603, 0.5755193, -0.3814095], [1.0, -1.0, 1.0]),
    rig!("Left Index Proximal", [0.1503603, -0.0222700, -0.9456118, -0.2876006], [-0.0777302, 0.0001600, 0.9969723, -0.0020400], [-1.0, -1.0, -1.0]),
    rig!("Left Index Intermediate", [0.0532099, -0.0185400, -0.9428080, -0.3285393], [-0.0563402, 0.0009300, 0.9982742, -0.0165401], [-1.0, -1.0, -1.0]),
    rig!("Left Index Distal", [0.0532099, -0.0185400, -0.9428080, -0.3285393], [-0.0563402, 0.0009300, 0.9982742, -0.0165401], [-1.0, -1.0, -1.0]),
    rig!("Left Middle Proximal", [0.0696300, -0.0093400, -0.9499404, -0.3044301], [-0.0329500, 0.0006000, 0.9992900, -0.0182600], [-1.0, -1.0, -1.0]),
    rig!("Left Middle Intermediate", [0.0191301, -0.0074600, -0.9315625, -0.3630010], [-0.0205101, 0.0010800, 0.9983944, -0.0527902], [-1.0, -1.0, -1.0]),
    rig!("Left Middle Distal", [0.0191301, -0.0074600, -0.9315625, -0.3630010], [-0.0205101, 0.0010800, 0.9983944, -0.0527902], [-1.0, -1.0, -1.0]),
    rig!("Left Ring Proximal", [-0.0358899, -0.0010400, -0.9549369, -0.2946291], [-0.0025100, 0.0000200, 0.9999661, -0.0078400], [1.0, 1.0, -1.0]),
    rig!("Left Ring Intermediate", [0.0060000, -0.0018600, -0.9550026, -0.2965308], [-0.0062800, -0.0001100, 0.9998240, 0.0176801], [1.0, 1.0, -1.0]),
    rig!("Left Ring Distal", [0.0060000, -0.0018600, -0.9550026, -0.2965308], [-0.0062800, -0.0001100, 0.9998240, 0.0176801], [1.0, 1.0, -1.0]),
    rig!("Left Little Proximal", [-0.0760698, -0.0004400, -0.9537978, -0.2906593], [-0.0003500, 0.0000000, 0.9999905, -0.0043500], [1.0, 1.0, -1.0]),
    rig!("Left Little Intermediate", [-0.0249101, 0.0077000, -0.9550237, -0.2953811], [0.0260701, 0.0004900, 0.9994836, 0.0187801], [1.0, 1.0, -1.0]),
    rig!("Left Little Distal", [-0.0249101, 0.0077000, -0.9550237, -0.2953811], [0.0260701, 0.0004900, 0.9994836, 0.0187801], [1.0, 1.0, -1.0]),
    rig!("Right Thumb Proximal", [0.6282728, -0.2554011, -0.4505320, -0.5805726], [-0.6509908, 0.2854359, 0.4170333, -0.5664102], [-1.0, -1.0, -1.0]),
    rig!("Right Thumb Intermediate", [-0.7076391, 0.1228779, 0.2763692, 0.6385672], [0.6733969, -0.2497773, -0.3881110, 0.5775100], [-1.0, -1.0, -1.0]),
    rig!("Right Thumb Distal", [0.7151729, -0.1090489, -0.2700317, -0.6353889], [-0.6833246, 0.2375527, 0.3813004, -0.5755399], [-1.0, -1.0, -1.0]),
    rig!("Right Index Proximal", [0.0222700, -0.1503599, -0.2876097, -0.9456091], [0.0001600, -0.0777302, -0.0020400, 0.9969723], [1.0, -1.0, 1.0]),
    rig!("Right Index Intermediate", [0.0185400, -0.0531999, -0.3285395, -0.9428085], [0.0009300, -0.0563303, -0.0165401, 0.9982747], [1.0, -1.0, 1.0]),
    rig!("Right Index Distal", [0.0185400, -0.0531999, -0.3285395, -0.9428085], [0.0009300, -0.0563303, -0.0165401, 0.9982747], [1.0, -1.0, 1.0]),
    rig!("Right Middle Proximal", [0.0093400, -0.0696201, -0.3044303, -0.9499410], [0.0006000, -0.0329500, -0.0182600, 0.9992900], [1.0, -1.0, 1.0]),
    rig!("Right Middle Intermediate", [0.0074600, -0.0191299, -0.3629889, -0.9315672], [0.0010800, -0.0204999, -0.0527797, 0.9983952], [1.0, -1.0, 1.0]),
    rig!("Right Middle Distal", [0.0074600, -0.0191299, -0.3629889, -0.9315672], [0.0010800, -0.0204999, -0.0527797, 0.9983952], [1.0, -1.0, 1.0]),
    rig!("Right Ring Proximal", [0.0010400, 0.0358899, -0.2946291, -0.9549369], [0.0000200, -0.0025100, -0.0078400, 0.9999661], [-1.0, 1.0, 1.0]),
    rig!("Right Ring Intermediate", [0.0018600, -0.0059900, -0.2965400, -0.9549999], [-0.0001100, -0.0062700, 0.0176701, 0.9998242], [-1.0, 1.0, 1.0]),
    rig!("Right Ring Distal", [0.0018600, -0.0059900, -0.2965400, -0.9549999], [-0.0001100, -0.0062700, 0.0176701, 0.9998242], [-1.0, 1.0, 1.0]),
    rig!("Right Little Proximal", [0.0004400, 0.0760599, -0.2906596, -0.9537986], [-0.0000000, -0.0003600, -0.0043500, 0.9999905], [-1.0, 1.0, 1.0]),
    rig!("Right Little Intermediate", [-0.0077000, 0.0248999, -0.2953693, -0.9550276], [0.0004900, 0.0260601, 0.0187901, 0.9994836], [-1.0, 1.0, 1.0]),
    rig!("Right Little Distal", [-0.0077000, 0.0248999, -0.2953693, -0.9550276], [0.0004900, 0.0260601, 0.0187901, 0.9994836], [-1.0, 1.0, 1.0]),
    rig!("UpperChest", [0.5656290, -0.4243393, 0.5656290, -0.4243393], [-0.5656290, 0.4243393, -0.5656290, -0.4243393], [1.0, 1.0, 1.0]),
];

pub(crate) static MUSCLE_TABLE: &[MuscleSpec] = &[
    ms!("Spine Front-Back", "Spine", 6, 2, -40.0, 40.0),
    ms!("Spine Left-Right", "Spine", 6, 1, -40.0, 40.0),
    ms!("Spine Twist Left-Right", "Spine", 6, 0, -40.0, 40.0),
    ms!("Chest Front-Back", "Chest", 7, 2, -40.0, 40.0),
    ms!("Chest Left-Right", "Chest", 7, 1, -40.0, 40.0),
    ms!("Chest Twist Left-Right", "Chest", 7, 0, -40.0, 40.0),
    ms!("UpperChest Front-Back", "UpperChest", 53, 2, -20.0, 20.0),
    ms!("UpperChest Left-Right", "UpperChest", 53, 1, -20.0, 20.0),
    ms!("UpperChest Twist Left-Right", "UpperChest", 53, 0, -20.0, 20.0),
    ms!("Neck Nod Down-Up", "Neck", 8, 2, -40.0, 40.0),
    ms!("Neck Tilt Left-Right", "Neck", 8, 1, -40.0, 40.0),
    ms!("Neck Turn Left-Right", "Neck", 8, 0, -40.0, 40.0),
    ms!("Head Nod Down-Up", "Head", 9, 2, -40.0, 40.0),
    ms!("Head Tilt Left-Right", "Head", 9, 1, -40.0, 40.0),
    ms!("Head Turn Left-Right", "Head", 9, 0, -40.0, 40.0),
    ms!("Left Eye Down-Up", "LeftEye", 20, 2, -10.0, 15.0),
    ms!("Left Eye In-Out", "LeftEye", 20, 1, -20.0, 20.0),
    ms!("Right Eye Down-Up", "RightEye", 21, 2, -10.0, 15.0),
    ms!("Right Eye In-Out", "RightEye", 21, 1, -20.0, 20.0),
    ms!("Jaw Close", "Jaw", 22, 2, -10.0, 10.0),
    ms!("Jaw Left-Right", "Jaw", 22, 1, -10.0, 10.0),
    ms!("Left Upper Leg Front-Back", "LeftUpperLeg", 0, 2, -90.0, 50.0),
    ms!("Left Upper Leg In-Out", "LeftUpperLeg", 0, 1, -60.0, 60.0),
    ms!("Left Upper Leg Twist In-Out", "LeftUpperLeg", 0, 0, -60.0, 60.0),
    ms!("Left Lower Leg Stretch", "LeftLowerLeg", 2, 2, -80.0, 80.0),
    ms!("Left Lower Leg Twist In-Out", "LeftLowerLeg", 2, 0, -90.0, 90.0),
    ms!("Left Foot Up-Down", "LeftFoot", 4, 2, -50.0, 50.0),
    ms!("Left Foot Twist In-Out", "LeftFoot", 4, 1, -30.0, 30.0),
    ms!("Left Toes Up-Down", "LeftToes", 18, 2, -50.0, 50.0),
    ms!("Right Upper Leg Front-Back", "RightUpperLeg", 1, 2, -90.0, 50.0),
    ms!("Right Upper Leg In-Out", "RightUpperLeg", 1, 1, -60.0, 60.0),
    ms!("Right Upper Leg Twist In-Out", "RightUpperLeg", 1, 0, -60.0, 60.0),
    ms!("Right Lower Leg Stretch", "RightLowerLeg", 3, 2, -80.0, 80.0),
    ms!("Right Lower Leg Twist In-Out", "RightLowerLeg", 3, 0, -90.0, 90.0),
    ms!("Right Foot Up-Down", "RightFoot", 5, 2, -50.0, 50.0),
    ms!("Right Foot Twist In-Out", "RightFoot", 5, 1, -30.0, 30.0),
    ms!("Right Toes Up-Down", "RightToes", 19, 2, -50.0, 50.0),
    ms!("Left Shoulder Down-Up", "LeftShoulder", 10, 2, -15.0, 30.0),
    ms!("Left Shoulder Front-Back", "LeftShoulder", 10, 1, -15.0, 15.0),
    ms!("Left Arm Down-Up", "LeftUpperArm", 12, 2, -60.0, 100.0),
    ms!("Left Arm Front-Back", "LeftUpperArm", 12, 1, -100.0, 100.0),
    ms!("Left Arm Twist In-Out", "LeftUpperArm", 12, 0, -90.0, 90.0),
    ms!("Left Forearm Stretch", "LeftLowerArm", 14, 2, -80.0, 80.0),
    ms!("Left Forearm Twist In-Out", "LeftLowerArm", 14, 0, -90.0, 90.0),
    ms!("Left Hand Down-Up", "LeftHand", 16, 2, -80.0, 80.0),
    ms!("Left Hand In-Out", "LeftHand", 16, 1, -40.0, 40.0),
    ms!("Right Shoulder Down-Up", "RightShoulder", 11, 2, -15.0, 30.0),
    ms!("Right Shoulder Front-Back", "RightShoulder", 11, 1, -15.0, 15.0),
    ms!("Right Arm Down-Up", "RightUpperArm", 13, 2, -60.0, 100.0),
    ms!("Right Arm Front-Back", "RightUpperArm", 13, 1, -100.0, 100.0),
    ms!("Right Arm Twist In-Out", "RightUpperArm", 13, 0, -90.0, 90.0),
    ms!("Right Forearm Stretch", "RightLowerArm", 15, 2, -80.0, 80.0),
    ms!("Right Forearm Twist In-Out", "RightLowerArm", 15, 0, -90.0, 90.0),
    ms!("Right Hand Down-Up", "RightHand", 17, 2, -80.0, 80.0),
    ms!("Right Hand In-Out", "RightHand", 17, 1, -40.0, 40.0),
    ms!("LeftHand.Thumb.1 Stretched", "Left Thumb Proximal", 23, 2, -20.0, 20.0),
    ms!("LeftHand.Thumb.Spread", "Left Thumb Proximal", 23, 1, -25.0, 25.0),
    ms!("LeftHand.Thumb.2 Stretched", "Left Thumb Intermediate", 24, 2, -40.0, 35.0),
    ms!("LeftHand.Thumb.3 Stretched", "Left Thumb Distal", 25, 2, -40.0, 35.0),
    ms!("LeftHand.Index.1 Stretched", "Left Index Proximal", 26, 2, -50.0, 50.0),
    ms!("LeftHand.Index.Spread", "Left Index Proximal", 26, 1, -20.0, 20.0),
    ms!("LeftHand.Index.2 Stretched", "Left Index Intermediate", 27, 2, -45.0, 45.0),
    ms!("LeftHand.Index.3 Stretched", "Left Index Distal", 28, 2, -45.0, 45.0),
    ms!("LeftHand.Middle.1 Stretched", "Left Middle Proximal", 29, 2, -50.0, 50.0),
    ms!("LeftHand.Middle.Spread", "Left Middle Proximal", 29, 1, -7.5, 7.5),
    ms!("LeftHand.Middle.2 Stretched", "Left Middle Intermediate", 30, 2, -45.0, 45.0),
    ms!("LeftHand.Middle.3 Stretched", "Left Middle Distal", 31, 2, -45.0, 45.0),
    ms!("LeftHand.Ring.1 Stretched", "Left Ring Proximal", 32, 2, -50.0, 50.0),
    ms!("LeftHand.Ring.Spread", "Left Ring Proximal", 32, 1, -7.5, 7.5),
    ms!("LeftHand.Ring.2 Stretched", "Left Ring Intermediate", 33, 2, -45.0, 45.0),
    ms!("LeftHand.Ring.3 Stretched", "Left Ring Distal", 34, 2, -45.0, 45.0),
    ms!("LeftHand.Little.1 Stretched", "Left Little Proximal", 35, 2, -50.0, 50.0),
    ms!("LeftHand.Little.Spread", "Left Little Proximal", 35, 1, -20.0, 20.0),
    ms!("LeftHand.Little.2 Stretched", "Left Little Intermediate", 36, 2, -45.0, 45.0),
    ms!("LeftHand.Little.3 Stretched", "Left Little Distal", 37, 2, -45.0, 45.0),
    ms!("RightHand.Thumb.1 Stretched", "Right Thumb Proximal", 38, 2, -20.0, 20.0),
    ms!("RightHand.Thumb.Spread", "Right Thumb Proximal", 38, 1, -25.0, 25.0),
    ms!("RightHand.Thumb.2 Stretched", "Right Thumb Intermediate", 39, 2, -40.0, 35.0),
    ms!("RightHand.Thumb.3 Stretched", "Right Thumb Distal", 40, 2, -40.0, 35.0),
    ms!("RightHand.Index.1 Stretched", "Right Index Proximal", 41, 2, -50.0, 50.0),
    ms!("RightHand.Index.Spread", "Right Index Proximal", 41, 1, -20.0, 20.0),
    ms!("RightHand.Index.2 Stretched", "Right Index Intermediate", 42, 2, -45.0, 45.0),
    ms!("RightHand.Index.3 Stretched", "Right Index Distal", 43, 2, -45.0, 45.0),
    ms!("RightHand.Middle.1 Stretched", "Right Middle Proximal", 44, 2, -50.0, 50.0),
    ms!("RightHand.Middle.Spread", "Right Middle Proximal", 44, 1, -7.5, 7.5),
    ms!("RightHand.Middle.2 Stretched", "Right Middle Intermediate", 45, 2, -45.0, 45.0),
    ms!("RightHand.Middle.3 Stretched", "Right Middle Distal", 46, 2, -45.0, 45.0),
    ms!("RightHand.Ring.1 Stretched", "Right Ring Proximal", 47, 2, -50.0, 50.0),
    ms!("RightHand.Ring.Spread", "Right Ring Proximal", 47, 1, -7.5, 7.5),
    ms!("RightHand.Ring.2 Stretched", "Right Ring Intermediate", 48, 2, -45.0, 45.0),
    ms!("RightHand.Ring.3 Stretched", "Right Ring Distal", 49, 2, -45.0, 45.0),
    ms!("RightHand.Little.1 Stretched", "Right Little Proximal", 50, 2, -50.0, 50.0),
    ms!("RightHand.Little.Spread", "Right Little Proximal", 50, 1, -20.0, 20.0),
    ms!("RightHand.Little.2 Stretched", "Right Little Intermediate", 51, 2, -45.0, 45.0),
    ms!("RightHand.Little.3 Stretched", "Right Little Distal", 52, 2, -45.0, 45.0),
];

fn find_muscle_index(attr: &str) -> Option<usize> {
    MUSCLE_TABLE.iter().position(|m| m.muscle_name == attr)
}

/// Fast streaming parser for Unity `.anim` YAML files
/// (`m_FloatCurves`, `m_EulerCurves`, `m_RotationCurves`, and `m_AnimationClipSettings`).
/// Avoids building full YAML DOMs for multi-megabyte motion clips.
pub(crate) fn parse_humanoid_anim_clip(yaml: &str) -> HumanoidAnimClip {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        None,
        FloatCurves,
        EulerCurves,
        RotationCurves,
        ClipSettings,
    }

    let mut clip = HumanoidAnimClip::default();
    let mut section = Section::None;
    let mut in_curve_keys = false;

    // Scalar keyframe state (`m_FloatCurves`)
    let mut cur_keys: Vec<FloatKeyframe> = Vec::new();
    let mut cur_time: Option<f32> = None;
    let mut cur_val: Option<f32> = None;
    let mut cur_in_slope: f32 = 0.0;
    let mut cur_out_slope: f32 = 0.0;
    let mut cur_attr = String::new();
    let mut cur_path = String::new();
    let mut seen_attrs: HashSet<(String, String)> = HashSet::new();

    // Vec3 / Vec4 keyframe state (`m_EulerCurves` / `m_RotationCurves`)
    let mut cur_vec3_keys: [Vec<FloatKeyframe>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut cur_vec3_val: Option<[f32; 3]> = None;
    let mut cur_vec3_in: [f32; 3] = [0.0; 3];
    let mut cur_vec3_out: [f32; 3] = [0.0; 3];
    let mut seen_euler_paths: HashSet<String> = HashSet::new();

    let mut cur_vec4_keys: [Vec<FloatKeyframe>; 4] =
        [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut cur_vec4_val: Option<[f32; 4]> = None;
    let mut cur_vec4_in: [f32; 4] = [0.0; 4];
    let mut cur_vec4_out: [f32; 4] = [0.0; 4];
    let mut seen_rot_paths: HashSet<String> = HashSet::new();

    let flush_scalar_key = |keys: &mut Vec<FloatKeyframe>,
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

    let flush_vec3_key = |keys: &mut [Vec<FloatKeyframe>; 3],
                          t: &mut Option<f32>,
                          v: &mut Option<[f32; 3]>,
                          in_s: &mut [f32; 3],
                          out_s: &mut [f32; 3]| {
        if let (Some(tv), Some(vv)) = (t.take(), v.take()) {
            for i in 0..3 {
                keys[i].push(FloatKeyframe {
                    time: tv,
                    value: vv[i],
                    in_slope: in_s[i],
                    out_slope: out_s[i],
                });
            }
        }
        *in_s = [0.0; 3];
        *out_s = [0.0; 3];
    };

    let flush_vec4_key = |keys: &mut [Vec<FloatKeyframe>; 4],
                          t: &mut Option<f32>,
                          v: &mut Option<[f32; 4]>,
                          in_s: &mut [f32; 4],
                          out_s: &mut [f32; 4]| {
        if let (Some(tv), Some(vv)) = (t.take(), v.take()) {
            for i in 0..4 {
                keys[i].push(FloatKeyframe {
                    time: tv,
                    value: vv[i],
                    in_slope: in_s[i],
                    out_slope: out_s[i],
                });
            }
        }
        *in_s = [0.0; 4];
        *out_s = [0.0; 4];
    };

    let commit_float_curve = |clip: &mut HumanoidAnimClip,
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
            "m_IsActive" if !path.is_empty() => {
                clip.toggle_curves.push(ToggleCurve {
                    path: path.to_string(),
                    is_game_object_active: true,
                    curve,
                });
            }
            "m_Enabled" if !path.is_empty() => {
                clip.toggle_curves.push(ToggleCurve {
                    path: path.to_string(),
                    is_game_object_active: false,
                    curve,
                });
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

    let commit_euler_curve = |clip: &mut HumanoidAnimClip,
                              seen: &mut HashSet<String>,
                              path: &str,
                              keys: &mut [Vec<FloatKeyframe>; 3]| {
        if path.is_empty() || keys[0].is_empty() {
            for k in keys.iter_mut() {
                k.clear();
            }
            return;
        }
        let k0 = std::mem::take(&mut keys[0]);
        let k1 = std::mem::take(&mut keys[1]);
        let k2 = std::mem::take(&mut keys[2]);
        if !seen.insert(path.to_string()) {
            return;
        }
        clip.euler_curves.push(BoneEulerCurve {
            path: path.to_string(),
            xyz_deg: [
                FloatCurve { keys: k0 },
                FloatCurve { keys: k1 },
                FloatCurve { keys: k2 },
            ],
        });
    };

    let commit_rot_curve = |clip: &mut HumanoidAnimClip,
                            seen: &mut HashSet<String>,
                            path: &str,
                            keys: &mut [Vec<FloatKeyframe>; 4]| {
        if path.is_empty() || keys[0].is_empty() {
            for k in keys.iter_mut() {
                k.clear();
            }
            return;
        }
        let k0 = std::mem::take(&mut keys[0]);
        let k1 = std::mem::take(&mut keys[1]);
        let k2 = std::mem::take(&mut keys[2]);
        let k3 = std::mem::take(&mut keys[3]);
        if !seen.insert(path.to_string()) {
            return;
        }
        clip.rotation_curves.push(BoneRotationCurve {
            path: path.to_string(),
            xyzw: [
                FloatCurve { keys: k0 },
                FloatCurve { keys: k1 },
                FloatCurve { keys: k2 },
                FloatCurve { keys: k3 },
            ],
        });
    };

    for raw_line in yaml.lines() {
        let trimmed = raw_line.trim_end_matches('\r');
        let indent = trimmed.len() - trimmed.trim_start_matches(' ').len();
        let content = &trimmed[indent..];

        // Top-level AnimationClip fields (indent == 2)
        if indent == 2 {
            if content.starts_with("- ") {
                match section {
                    Section::FloatCurves => {
                        flush_scalar_key(
                            &mut cur_keys,
                            &mut cur_time,
                            &mut cur_val,
                            &mut cur_in_slope,
                            &mut cur_out_slope,
                        );
                        commit_float_curve(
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
                    Section::EulerCurves => {
                        flush_vec3_key(
                            &mut cur_vec3_keys,
                            &mut cur_time,
                            &mut cur_vec3_val,
                            &mut cur_vec3_in,
                            &mut cur_vec3_out,
                        );
                        commit_euler_curve(
                            &mut clip,
                            &mut seen_euler_paths,
                            &cur_path,
                            &mut cur_vec3_keys,
                        );
                        cur_path.clear();
                        in_curve_keys = false;
                        continue;
                    }
                    Section::RotationCurves => {
                        flush_vec4_key(
                            &mut cur_vec4_keys,
                            &mut cur_time,
                            &mut cur_vec4_val,
                            &mut cur_vec4_in,
                            &mut cur_vec4_out,
                        );
                        commit_rot_curve(
                            &mut clip,
                            &mut seen_rot_paths,
                            &cur_path,
                            &mut cur_vec4_keys,
                        );
                        cur_path.clear();
                        in_curve_keys = false;
                        continue;
                    }
                    _ => {}
                }
            }
            // Leaving previous section: flush any pending item
            match section {
                Section::FloatCurves => {
                    flush_scalar_key(
                        &mut cur_keys,
                        &mut cur_time,
                        &mut cur_val,
                        &mut cur_in_slope,
                        &mut cur_out_slope,
                    );
                    commit_float_curve(
                        &mut clip,
                        &mut seen_attrs,
                        &cur_attr,
                        &cur_path,
                        std::mem::take(&mut cur_keys),
                    );
                    cur_attr.clear();
                    cur_path.clear();
                }
                Section::EulerCurves => {
                    flush_vec3_key(
                        &mut cur_vec3_keys,
                        &mut cur_time,
                        &mut cur_vec3_val,
                        &mut cur_vec3_in,
                        &mut cur_vec3_out,
                    );
                    commit_euler_curve(
                        &mut clip,
                        &mut seen_euler_paths,
                        &cur_path,
                        &mut cur_vec3_keys,
                    );
                    cur_path.clear();
                }
                Section::RotationCurves => {
                    flush_vec4_key(
                        &mut cur_vec4_keys,
                        &mut cur_time,
                        &mut cur_vec4_val,
                        &mut cur_vec4_in,
                        &mut cur_vec4_out,
                    );
                    commit_rot_curve(
                        &mut clip,
                        &mut seen_rot_paths,
                        &cur_path,
                        &mut cur_vec4_keys,
                    );
                    cur_path.clear();
                }
                _ => {}
            }
            section = if content.starts_with("m_FloatCurves:") {
                Section::FloatCurves
            } else if content.starts_with("m_EulerCurves:") {
                Section::EulerCurves
            } else if content.starts_with("m_RotationCurves:") {
                Section::RotationCurves
            } else if content.starts_with("m_AnimationClipSettings:") {
                Section::ClipSettings
            } else {
                Section::None
            };
            in_curve_keys = false;
            continue;
        }

        match section {
            Section::ClipSettings => {
                if indent == 4 {
                    if let Some(v) = content.strip_prefix("m_StopTime:") {
                        if let Ok(f) = v.trim().parse::<f32>() {
                            clip.stop_time = f;
                        }
                    } else if let Some(v) = content.strip_prefix("m_LoopTime:") {
                        clip.loop_time =
                            v.trim() == "1" || v.trim().eq_ignore_ascii_case("true");
                    }
                }
            }
            Section::FloatCurves => {
                if indent == 4 {
                    if content.starts_with("attribute:") {
                        flush_scalar_key(
                            &mut cur_keys,
                            &mut cur_time,
                            &mut cur_val,
                            &mut cur_in_slope,
                            &mut cur_out_slope,
                        );
                        in_curve_keys = false;
                        cur_attr = super::unity_yaml::unquote_scalar(&content["attribute:".len()..]);
                    } else if content.starts_with("path:") {
                        cur_path = super::unity_yaml::unquote_scalar(&content["path:".len()..]);
                    } else if content.starts_with("classID:") || content.starts_with("script:") {
                        if !cur_attr.is_empty() && !cur_keys.is_empty() {
                            commit_float_curve(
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
                        flush_scalar_key(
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
                    } else if indent == 6 {
                        in_curve_keys = false;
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
            Section::EulerCurves => {
                if indent == 4 && content.starts_with("path:") {
                    flush_vec3_key(
                        &mut cur_vec3_keys,
                        &mut cur_time,
                        &mut cur_vec3_val,
                        &mut cur_vec3_in,
                        &mut cur_vec3_out,
                    );
                    in_curve_keys = false;
                    cur_path = super::unity_yaml::unquote_scalar(&content["path:".len()..]);
                    commit_euler_curve(
                        &mut clip,
                        &mut seen_euler_paths,
                        &cur_path,
                        &mut cur_vec3_keys,
                    );
                    cur_path.clear();
                    continue;
                }
                if indent == 6 && content.starts_with("m_Curve:") {
                    in_curve_keys = true;
                    continue;
                }
                if in_curve_keys {
                    if indent == 6 && content.starts_with("- ") {
                        flush_vec3_key(
                            &mut cur_vec3_keys,
                            &mut cur_time,
                            &mut cur_vec3_val,
                            &mut cur_vec3_in,
                            &mut cur_vec3_out,
                        );
                        let after = content[2..].trim();
                        if let Some(v) = after.strip_prefix("time:") {
                            cur_time = v.trim().parse::<f32>().ok();
                        }
                    } else if indent == 6 {
                        in_curve_keys = false;
                    } else if indent == 8 {
                        if let Some(v) = content.strip_prefix("time:") {
                            cur_time = v.trim().parse::<f32>().ok();
                        } else if let Some(v) = content.strip_prefix("value:") {
                            cur_vec3_val = parse_unity_vec3(v.trim());
                        } else if let Some(v) = content.strip_prefix("inSlope:") {
                            if let Some(s) = parse_unity_vec3(v.trim()) {
                                cur_vec3_in = s;
                            }
                        } else if let Some(v) = content.strip_prefix("outSlope:") {
                            if let Some(s) = parse_unity_vec3(v.trim()) {
                                cur_vec3_out = s;
                            }
                        }
                    }
                }
            }
            Section::RotationCurves => {
                if indent == 4 && content.starts_with("path:") {
                    flush_vec4_key(
                        &mut cur_vec4_keys,
                        &mut cur_time,
                        &mut cur_vec4_val,
                        &mut cur_vec4_in,
                        &mut cur_vec4_out,
                    );
                    in_curve_keys = false;
                    cur_path = super::unity_yaml::unquote_scalar(&content["path:".len()..]);
                    commit_rot_curve(
                        &mut clip,
                        &mut seen_rot_paths,
                        &cur_path,
                        &mut cur_vec4_keys,
                    );
                    cur_path.clear();
                    continue;
                }
                if indent == 6 && content.starts_with("m_Curve:") {
                    in_curve_keys = true;
                    continue;
                }
                if in_curve_keys {
                    if indent == 6 && content.starts_with("- ") {
                        flush_vec4_key(
                            &mut cur_vec4_keys,
                            &mut cur_time,
                            &mut cur_vec4_val,
                            &mut cur_vec4_in,
                            &mut cur_vec4_out,
                        );
                        let after = content[2..].trim();
                        if let Some(v) = after.strip_prefix("time:") {
                            cur_time = v.trim().parse::<f32>().ok();
                        }
                    } else if indent == 6 {
                        in_curve_keys = false;
                    } else if indent == 8 {
                        if let Some(v) = content.strip_prefix("time:") {
                            cur_time = v.trim().parse::<f32>().ok();
                        } else if let Some(v) = content.strip_prefix("value:") {
                            cur_vec4_val = parse_unity_vec4(v.trim());
                        } else if let Some(v) = content.strip_prefix("inSlope:") {
                            if let Some(s) = parse_unity_vec4(v.trim()) {
                                cur_vec4_in = s;
                            }
                        } else if let Some(v) = content.strip_prefix("outSlope:") {
                            if let Some(s) = parse_unity_vec4(v.trim()) {
                                cur_vec4_out = s;
                            }
                        }
                    }
                }
            }
            Section::None => {}
        }
    }

    match section {
        Section::FloatCurves => {
            flush_scalar_key(
                &mut cur_keys,
                &mut cur_time,
                &mut cur_val,
                &mut cur_in_slope,
                &mut cur_out_slope,
            );
            commit_float_curve(
                &mut clip,
                &mut seen_attrs,
                &cur_attr,
                &cur_path,
                cur_keys,
            );
        }
        Section::EulerCurves => {
            flush_vec3_key(
                &mut cur_vec3_keys,
                &mut cur_time,
                &mut cur_vec3_val,
                &mut cur_vec3_in,
                &mut cur_vec3_out,
            );
            commit_euler_curve(
                &mut clip,
                &mut seen_euler_paths,
                &cur_path,
                &mut cur_vec3_keys,
            );
        }
        Section::RotationCurves => {
            flush_vec4_key(
                &mut cur_vec4_keys,
                &mut cur_time,
                &mut cur_vec4_val,
                &mut cur_vec4_in,
                &mut cur_vec4_out,
            );
            commit_rot_curve(
                &mut clip,
                &mut seen_rot_paths,
                &cur_path,
                &mut cur_vec4_keys,
            );
        }
        _ => {}
    }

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
        for ec in &clip.euler_curves {
            if let Some(k) = ec.xyz_deg[0].keys.last() {
                max_t = max_t.max(k.time);
            }
        }
        for rc in &clip.rotation_curves {
            if let Some(k) = rc.xyzw[0].keys.last() {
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

fn parse_unity_vec3(s: &str) -> Option<[f32; 3]> {
    let inner = s.strip_prefix('{')?.strip_suffix('}')?;
    let mut out = [0.0f32; 3];
    let mut mask = 0u8;
    for part in inner.split(',') {
        let (k, v) = part.split_once(':')?;
        let val = parse_unity_float(v.trim());
        match k.trim() {
            "x" => {
                out[0] = val;
                mask |= 1;
            }
            "y" => {
                out[1] = val;
                mask |= 2;
            }
            "z" => {
                out[2] = val;
                mask |= 4;
            }
            _ => {}
        }
    }
    if mask == 7 {
        Some(out)
    } else {
        None
    }
}

fn parse_unity_vec4(s: &str) -> Option<[f32; 4]> {
    let inner = s.strip_prefix('{')?.strip_suffix('}')?;
    let mut out = [0.0f32; 4];
    let mut mask = 0u8;
    for part in inner.split(',') {
        let (k, v) = part.split_once(':')?;
        let val = parse_unity_float(v.trim());
        match k.trim() {
            "x" => {
                out[0] = val;
                mask |= 1;
            }
            "y" => {
                out[1] = val;
                mask |= 2;
            }
            "z" => {
                out[2] = val;
                mask |= 4;
            }
            "w" => {
                out[3] = val;
                mask |= 8;
            }
            _ => {}
        }
    }
    if mask == 15 {
        Some(out)
    } else {
        None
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
    /// Non-Humanoid bone Euler curves `(bone_binding_slot, [x_deg, y_deg, z_deg])`
    euler_curves: Vec<(usize, [FloatCurve; 3])>,
    /// Non-Humanoid bone Quaternion curves `(bone_binding_slot, [qx, qy, qz, qw])`
    rotation_curves: Vec<(usize, [FloatCurve; 4])>,
    /// Unique `BoneManager` bone indices driven by `euler_curves` or `rotation_curves` in this clip.
    animated_bone_indices: Vec<usize>,
    /// `m_IsActive` / `m_Enabled` toggle curves evaluated for dynamic PhysBone config switching.
    toggles: Vec<ToggleCurve>,
}

#[derive(Clone, Copy, Debug)]
struct CompiledActionBoneBinding {
    bone_idx: usize,
    parent_bind_world_rot: Quat,
    bind_local_rot: Quat,
    parent_calib_inv: Quat,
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
    rig_idx: usize,
    /// Inverse of cumulative T-Pose calibration of the nearest calibrated ancestor (`A_p^{-1}`).
    parent_calib_inv: Quat,
    /// Cumulative T-Pose calibration of this bone (`A_b = C_b * A_p`).
    self_calib: Quat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActionStageKind {
    Enter,
    Loop,
    Exit,
}

impl ActionStageKind {
    fn from_str(s: &str) -> Option<Self> {
        match s {
            "enter" => Some(Self::Enter),
            "loop" => Some(Self::Loop),
            "exit" => Some(Self::Exit),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ActionPhase {
    Idle,
    Entering { seq_idx: usize, time: f32 },
    Looping { seq_idx: usize, time: f32 },
    Exiting { seq_idx: usize, time: f32 },
    /// Deterministic single-stage timestamp pose (for figurine Studio scrubbing/freezing/looping/baking).
    Pinned { seq_idx: usize, stage: ActionStageKind, time: f32 },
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
    /// Bindings for non-Humanoid bones animated by `m_EulerCurves` / `m_RotationCurves`
    bone_bindings: Vec<CompiledActionBoneBinding>,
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
        fbx_summary: Option<&super::fbx_loader::FbxSceneSummary>,
        basis_rot: Quat,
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
            calib_accum.insert(p_idx, (local_q * ancestor_q).normalize());
        }

        for spec in MUSCLE_TABLE {
            if human_to_slot.contains_key(spec.human_bone) {
                continue;
            }
            if let Some(bi) = resolve_human_bone(spec.human_bone) {
                let slot = human_bones.len();
                // Find nearest calibrated ancestor so descendants (e.g. LowerArm, Hand, Fingers)
                // conjugate out A-Pose parent calibration: anim_rot = A_p^{-1} * q_model * A_b
                let mut parent_calib = Quat::IDENTITY;
                if let Some(bone) = bone_set.get_bone(bi) {
                    let mut cur_p = bone.parent_index;
                    let mut guard = 0;
                    while cur_p >= 0 && guard < 16 {
                        if let Some(&q) = calib_accum.get(&(cur_p as usize)) {
                            parent_calib = q;
                            break;
                        }
                        cur_p = bone_set
                            .get_bone(cur_p as usize)
                            .map(|b| b.parent_index)
                            .unwrap_or(-1);
                        guard += 1;
                    }
                }
                let self_calib = calib_accum.get(&bi).copied().unwrap_or(parent_calib);
                human_bones.push(CompiledHumanBone {
                    bone_idx: bi,
                    rig_idx: spec.rig_idx,
                    parent_calib_inv: parent_calib.conjugate(),
                    self_calib,
                });
                human_to_slot.insert(spec.human_bone, slot);
            }
        }

        // 3b. Prepare FBX node lookup & bind world rotations for non-Humanoid bone curves
        //     (`m_EulerCurves` / `m_RotationCurves`, e.g. tail/ears in AFK clips).
        let mut fbx_world_rots: Vec<Quat> = Vec::new();
        let mut by_parent_leaf: HashMap<(Option<String>, String), usize> = HashMap::new();
        let mut by_leaf: HashMap<String, usize> = HashMap::new();
        if let Some(summary) = fbx_summary {
            fbx_world_rots = summary
                .nodes
                .iter()
                .map(|n| {
                    let (_, r, _) = n.node_to_world.to_scale_rotation_translation();
                    if r.is_finite() {
                        r.normalize()
                    } else {
                        Quat::IDENTITY
                    }
                })
                .collect();
            for (i, node) in summary.nodes.iter().enumerate() {
                let p_name = node
                    .parent
                    .and_then(|pi| summary.nodes.get(pi))
                    .map(|pn| pn.name.clone());
                by_parent_leaf.insert((p_name, node.name.clone()), i);
                by_leaf.entry(node.name.clone()).or_insert(i);
            }
        }
        let mut node_to_bone_binding: HashMap<usize, usize> = HashMap::new();
        let mut bone_bindings: Vec<CompiledActionBoneBinding> = Vec::new();

        // 4. Compile clips
        let mut compile_clip = |clip: &HumanoidAnimClip| -> CompiledMuscleClip {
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

            let mut euler_curves = Vec::new();
            let mut rotation_curves = Vec::new();
            let mut animated_bone_indices = Vec::new();
            let mut animated_bone_set: HashSet<usize> = HashSet::new();

            if let Some(summary) = fbx_summary {
                let mut resolve_binding = |path: &str| -> Option<(usize, usize)> {
                    let segs: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
                    let leaf = (*segs.last()?).to_string();
                    let parent_opt = if segs.len() >= 2 {
                        Some(segs[segs.len() - 2].to_string())
                    } else {
                        None
                    };
                    let node_idx = if parent_opt.is_some() {
                        by_parent_leaf
                            .get(&(parent_opt, leaf.clone()))
                            .or_else(|| by_leaf.get(&leaf))
                            .copied()?
                    } else {
                        by_leaf.get(&leaf).copied()?
                    };
                    let bone_idx = node_idx + virtual_bone_offset;
                    if bone_idx >= bone_set.bone_count() {
                        return None;
                    }
                    let slot = *node_to_bone_binding.entry(node_idx).or_insert_with(|| {
                        let parent_idx = summary.nodes[node_idx].parent;
                        let p_world_rot_fbx = parent_idx
                            .map(|pi| fbx_world_rots[pi])
                            .unwrap_or(Quat::IDENTITY);
                        let bind_local_rot =
                            (p_world_rot_fbx.inverse() * fbx_world_rots[node_idx]).normalize();
                        let parent_bind_world_rot = (basis_rot * p_world_rot_fbx).normalize();
                        // Find nearest calibrated ancestor if any
                        let mut parent_calib = Quat::IDENTITY;
                        if let Some(bone) = bone_set.get_bone(bone_idx) {
                            let mut cur_p = bone.parent_index;
                            let mut guard = 0;
                            while cur_p >= 0 && guard < 16 {
                                if let Some(&q) = calib_accum.get(&(cur_p as usize)) {
                                    parent_calib = q;
                                    break;
                                }
                                cur_p = bone_set
                                    .get_bone(cur_p as usize)
                                    .map(|b| b.parent_index)
                                    .unwrap_or(-1);
                                guard += 1;
                            }
                        }
                        let idx = bone_bindings.len();
                        bone_bindings.push(CompiledActionBoneBinding {
                            bone_idx,
                            parent_bind_world_rot,
                            bind_local_rot,
                            parent_calib_inv: parent_calib.conjugate(),
                        });
                        idx
                    });
                    Some((slot, bone_idx))
                };

                for ec in &clip.euler_curves {
                    if let Some((slot, bone_idx)) = resolve_binding(&ec.path) {
                        euler_curves.push((slot, ec.xyz_deg.clone()));
                        if animated_bone_set.insert(bone_idx) {
                            animated_bone_indices.push(bone_idx);
                        }
                    }
                }
                for rc in &clip.rotation_curves {
                    if let Some((slot, bone_idx)) = resolve_binding(&rc.path) {
                        rotation_curves.push((slot, rc.xyzw.clone()));
                        if animated_bone_set.insert(bone_idx) {
                            animated_bone_indices.push(bone_idx);
                        }
                    }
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
                euler_curves,
                rotation_curves,
                animated_bone_indices,
                toggles: clip.toggle_curves.clone(),
            }
        };

        let mut sequences = Vec::with_capacity(defs.len());
        let mut id_to_index = HashMap::with_capacity(defs.len());
        for def in defs {
            let idx = sequences.len();
            id_to_index.insert(def.id.clone(), idx);
            sequences.push(CompiledActionSequence {
                enter: def.enter_clip.as_ref().map(&mut compile_clip),
                loop_clip: def.loop_clip.as_ref().map(&mut compile_clip),
                exit: def.exit_clip.as_ref().map(&mut compile_clip),
                face_enter: def.face_enter_clip.as_ref().map(&mut compile_clip),
                face_loop: def.face_loop_clip.as_ref().map(&mut compile_clip),
                face_exit: def.face_exit_clip.as_ref().map(&mut compile_clip),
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
            bone_bindings,
            phase: ActionPhase::Idle,
        })
    }

    pub fn is_active(&self) -> bool {
        !matches!(self.phase, ActionPhase::Idle)
    }

    /// Bone indices currently driven by non-Humanoid transform curves (`m_EulerCurves` / `m_RotationCurves`)
    /// in the active Action clip. SpringBone physics and FX bone rotations yield to these bones while active.
    pub fn active_animated_bone_indices(&self) -> &[usize] {
        self.current_body_and_face()
            .map(|(clip, _, _)| clip.animated_bone_indices.as_slice())
            .unwrap_or(&[])
    }

    /// Evaluate active `m_IsActive` / `m_Enabled` toggle curves at the current Action clip time.
    /// Pushes `(unity_path, is_game_object_active, enabled)` entries into `out`.
    pub fn evaluate_toggles<'a>(&'a self, out: &mut Vec<(&'a str, bool, bool)>) {
        let Some((clip, _, time)) = self.current_body_and_face() else {
            return;
        };
        for tc in &clip.toggles {
            out.push((
                tc.path.as_str(),
                tc.is_game_object_active,
                tc.curve.evaluate(time) > 0.5,
            ));
        }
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
                ActionPhase::Pinned { .. } => {
                    self.phase = ActionPhase::Idle;
                }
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

    /// Pin a specific action stage (`"enter"` / `"loop"` / `"exit"`) at an exact timestamp in seconds.
    /// Used by figurine Studio timeline scrubbing, freeze, loop, and physics baking without clock drift.
    pub fn set_action_stage_time(&mut self, action_id: &str, stage: &str, time_sec: f32) {
        if action_id.is_empty() {
            self.phase = ActionPhase::Idle;
            return;
        }
        let Some(&seq_idx) = self.id_to_index.get(action_id) else {
            self.phase = ActionPhase::Idle;
            return;
        };
        let seq = &self.sequences[seq_idx];
        let requested = ActionStageKind::from_str(stage);
        let chosen = match requested {
            Some(ActionStageKind::Enter) if seq.enter.is_some() => Some((ActionStageKind::Enter, seq.enter.as_ref().unwrap())),
            Some(ActionStageKind::Loop) if seq.loop_clip.is_some() => Some((ActionStageKind::Loop, seq.loop_clip.as_ref().unwrap())),
            Some(ActionStageKind::Exit) if seq.exit.is_some() => Some((ActionStageKind::Exit, seq.exit.as_ref().unwrap())),
            _ => {
                if let Some(c) = seq.enter.as_ref() {
                    Some((ActionStageKind::Enter, c))
                } else if let Some(c) = seq.loop_clip.as_ref() {
                    Some((ActionStageKind::Loop, c))
                } else if let Some(c) = seq.exit.as_ref() {
                    Some((ActionStageKind::Exit, c))
                } else {
                    None
                }
            }
        };
        let Some((chosen_stage, clip)) = chosen else {
            self.phase = ActionPhase::Idle;
            return;
        };
        let t = if time_sec.is_finite() {
            time_sec.clamp(0.0, clip.stop_time.max(0.0))
        } else {
            0.0
        };
        self.phase = ActionPhase::Pinned {
            seq_idx,
            stage: chosen_stage,
            time: t,
        };
    }

    /// Advance the state machine clock by `dt` seconds.
    pub fn advance(&mut self, dt: f32) {
        let dt = dt.max(0.0).min(0.25);
        match self.phase {
            ActionPhase::Idle | ActionPhase::Pinned { .. } => {}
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
            ActionPhase::Pinned { seq_idx, stage, time } => {
                let seq = &self.sequences[seq_idx];
                match stage {
                    ActionStageKind::Enter => seq.enter.as_ref().map(|c| (c, seq.face_enter.as_ref(), time)),
                    ActionStageKind::Loop => seq.loop_clip.as_ref().map(|c| (c, seq.face_loop.as_ref(), time)),
                    ActionStageKind::Exit => seq.exit.as_ref().map(|c| (c, seq.face_exit.as_ref(), time)),
                }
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

        // 2. Accumulate Unity DOF muscle angles [twist_x, swing_y, swing_z] per mapped Humanoid bone
        let mut muscle_rads: Vec<[f32; 3]> = vec![[0.0; 3]; self.human_bones.len()];
        let mut touched: Vec<bool> = vec![false; self.human_bones.len()];
        for &(slot, spec_idx, ref curve) in &clip.muscles {
            let spec = &MUSCLE_TABLE[spec_idx];
            let mval = curve.evaluate(time);
            muscle_rads[slot][spec.slot as usize] = spec.angle_rad(mval);
            touched[slot] = true;
        }

        // 3. Apply exact Unity swing-twist local rotation per Humanoid bone, conjugated into model space
        //    and wrapped by T-Pose calibration (`A_p^{-1} * q_model * A_b`) so A-Pose children stay aligned.
        let basis_inv = self.basis_quat.conjugate();
        for (slot, hb) in self.human_bones.iter().enumerate() {
            let has_local_calib = (hb.parent_calib_inv * hb.self_calib).w.abs() < 1.0 - 1e-6;
            if !touched[slot] && !has_local_calib {
                continue;
            }
            let q_model = if touched[slot] {
                let q_char = evaluate_human_bone_char_delta(hb.rig_idx, muscle_rads[slot]);
                (self.basis_quat * q_char * basis_inv).normalize()
            } else {
                Quat::IDENTITY
            };
            let q_final = (hb.parent_calib_inv * q_model * hb.self_calib).normalize();
            if let Some(bone) = bone_set.get_bone_mut(hb.bone_idx) {
                bone.animation_rotate = q_final;
            }
        }

        // 4. Evaluate non-Humanoid bone transform curves (`m_EulerCurves` / `m_RotationCurves`, e.g. tail/ears)
        for (bind_slot, curves) in &clip.euler_curves {
            let b = &self.bone_bindings[*bind_slot];
            let euler_deg = [
                curves[0].evaluate(time),
                curves[1].evaluate(time),
                curves[2].evaluate(time),
            ];
            let l_target = super::vrc_avatar_extras::unity_euler_deg_to_rh_quat(euler_deg);
            let local_delta = l_target * b.bind_local_rot.inverse();
            let world_delta =
                (b.parent_bind_world_rot * local_delta * b.parent_bind_world_rot.inverse())
                    .normalize();
            let q_final =
                (b.parent_calib_inv * world_delta * b.parent_calib_inv.conjugate()).normalize();
            if let Some(bone) = bone_set.get_bone_mut(b.bone_idx) {
                bone.animation_rotate = q_final;
            }
        }
        for (bind_slot, curves) in &clip.rotation_curves {
            let b = &self.bone_bindings[*bind_slot];
            let qx = curves[0].evaluate(time);
            let qy = curves[1].evaluate(time);
            let qz = curves[2].evaluate(time);
            let qw = curves[3].evaluate(time);
            let q_rh = Quat::from_xyzw(qx, -qy, -qz, qw);
            if q_rh.length_squared() > 1e-8 {
                let l_target = q_rh.normalize();
                let local_delta = l_target * b.bind_local_rot.inverse();
                let world_delta =
                    (b.parent_bind_world_rot * local_delta * b.parent_bind_world_rot.inverse())
                        .normalize();
                let q_final =
                    (b.parent_calib_inv * world_delta * b.parent_calib_inv.conjugate()).normalize();
                if let Some(bone) = bone_set.get_bone_mut(b.bone_idx) {
                    bone.animation_rotate = q_final;
                }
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
            None,
            Quat::IDENTITY,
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

    #[test]
    fn test_thumb_muscle_rotation_directions() {
        let eval = |muscles: &[(&str, f32)]| -> Quat {
            let mut rads = [0.0_f32; 3];
            let mut rig_idx = 0;
            for &(name, val) in muscles {
                let spec = &MUSCLE_TABLE[find_muscle_index(name).unwrap()];
                rig_idx = spec.rig_idx;
                rads[spec.slot as usize] = spec.angle_rad(val);
            }
            evaluate_human_bone_char_delta(rig_idx, rads)
        };

        // Left thumb rests ~45 deg forward-left (+X, 0, +Z)
        let rest_l = Vec3::new(0.65, -0.08, 0.76).normalize();
        let d_ext_l = eval(&[("LeftHand.Thumb.1 Stretched", 1.0)]) * rest_l;
        let d_curl_l = eval(&[("LeftHand.Thumb.1 Stretched", -1.0)]) * rest_l;
        // Stretching negative curls thumb inward (smaller +Z, larger +X)
        assert!(d_curl_l.z < d_ext_l.z && d_curl_l.x > d_ext_l.x);
        // Spread positive lifts thumb UP (+Y, away from palm); negative opposes DOWN (-Y)
        let d_up_l = eval(&[("LeftHand.Thumb.Spread", 1.0)]) * rest_l;
        let d_dn_l = eval(&[("LeftHand.Thumb.Spread", -1.0)]) * rest_l;
        assert!(d_up_l.y > 0.15 && d_dn_l.y < -0.4);

        // Right thumb mirrors across YZ plane
        let rest_r = Vec3::new(-0.65, -0.08, 0.76).normalize();
        let d_ext_r = eval(&[("RightHand.Thumb.1 Stretched", 1.0)]) * rest_r;
        let d_curl_r = eval(&[("RightHand.Thumb.1 Stretched", -1.0)]) * rest_r;
        assert!(d_curl_r.z < d_ext_r.z && d_curl_r.x < d_ext_r.x);
        let d_up_r = eval(&[("RightHand.Thumb.Spread", 1.0)]) * rest_r;
        let d_dn_r = eval(&[("RightHand.Thumb.Spread", -1.0)]) * rest_r;
        assert!(d_up_r.y > 0.15 && d_dn_r.y < -0.4);
    }

    #[test]
    fn test_arm_forearm_twist_and_asymmetric_ranges() {
        let eval = |muscles: &[(&str, f32)]| -> Quat {
            let mut rads = [0.0_f32; 3];
            let mut rig_idx = 0;
            for &(name, val) in muscles {
                let spec = &MUSCLE_TABLE[find_muscle_index(name).unwrap()];
                rig_idx = spec.rig_idx;
                rads[spec.slot as usize] = spec.angle_rad(val);
            }
            evaluate_human_bone_char_delta(rig_idx, rads)
        };

        // 1. Bent forearm + Forearm Twist In-Out MUST twist around the bent forearm axis,
        //    NOT swing the forearm up/down!
        let d_bent = eval(&[("Right Forearm Stretch", 0.0)]) * (-Vec3::X);
        let d_bent_twisted =
            eval(&[("Right Forearm Stretch", 0.0), ("Right Forearm Twist In-Out", 0.8)])
                * (-Vec3::X);
        let swing_err_deg = d_bent.dot(d_bent_twisted).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(
            swing_err_deg < 10.0,
            "Forearm twist should not swing bent forearm; got {swing_err_deg:.1} deg"
        );

        // 2. Left/Right UpperArm m=0 rest pose points downward & forward (~37 deg down, ~34 deg fwd)
        let ua_l0 = eval(&[("Left Arm Down-Up", 0.0)]) * Vec3::X;
        assert!(ua_l0.x > 0.5 && ua_l0.y < -0.4 && ua_l0.z > 0.3);
        let ua_r0 = eval(&[("Right Arm Down-Up", 0.0)]) * (-Vec3::X);
        assert!(ua_r0.x < -0.5 && ua_r0.y < -0.4 && ua_r0.z > 0.3);

        // 3. Asymmetric Arm Down-Up: +1 raises high (+Y > 0.8), -1 lowers sharply (-Y < -0.9)
        let ua_up = eval(&[("Left Arm Down-Up", 1.0)]) * Vec3::X;
        let ua_dn = eval(&[("Left Arm Down-Up", -1.0)]) * Vec3::X;
        assert!(ua_up.y > 0.8 && ua_dn.y < -0.9);

        // 4. Asymmetric UpperLeg Front-Back [-90, +50]: -1 kicks high forward (+Y > 0.4, +Z > 0.8)
        let leg_fwd = eval(&[("Left Upper Leg Front-Back", -1.0)]) * (-Vec3::Y);
        let leg_back = eval(&[("Left Upper Leg Front-Back", 1.0)]) * (-Vec3::Y);
        assert!(leg_fwd.z > 0.8 && leg_fwd.y > 0.4 && leg_back.z < -0.2);
    }

    #[test]
    fn test_parse_euler_and_rotation_curves() {
        let yaml = r#"%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!74 &7400000
AnimationClip:
  m_Name: MANUKA_AFK_Start_test
  m_RotationCurves:
  - curve:
      serializedVersion: 2
      m_Curve:
      - serializedVersion: 3
        time: 0
        value: {x: 0, y: 0.70710677, z: 0, w: 0.70710677}
        inSlope: {x: 0, y: 0, z: 0, w: 0}
        outSlope: {x: 0, y: 0, z: 0, w: 0}
      m_PreInfinity: 2
      m_PostInfinity: 2
      m_RotationOrder: 4
    path: Armature/Hips/Ear_L
  m_EulerCurves:
  - curve:
      serializedVersion: 2
      m_Curve:
      - serializedVersion: 3
        time: 0
        value: {x: -118.95799, y: -0.000015258789, z: -8.172974}
        inSlope: {x: 0, y: 0, z: 0}
        outSlope: {x: 0, y: 0, z: 0}
      - serializedVersion: 3
        time: 1.5
        value: {x: -163.919, y: -26.441986, z: 105.104}
        inSlope: {x: 0, y: 0, z: 0}
        outSlope: {x: 0, y: 0, z: 0}
      m_PreInfinity: 2
      m_PostInfinity: 2
      m_RotationOrder: 4
    path: Armature/Hips/Manuka_tail
  - curve:
      serializedVersion: 2
      m_Curve:
      - serializedVersion: 3
        time: 0
        value: {x: -33.586002, y: -5.473, z: 2.114}
        inSlope: {x: 0, y: 0, z: 0}
        outSlope: {x: 0, y: 0, z: 0}
      - serializedVersion: 3
        time: 1.5
        value: {x: -54.832, y: 4.7660003, z: 0.541}
        inSlope: {x: 0, y: 0, z: 0}
        outSlope: {x: 0, y: 0, z: 0}
      m_PreInfinity: 2
      m_PostInfinity: 2
      m_RotationOrder: 4
    path: Armature/Hips/Manuka_tail/Manuka_tail.001
  m_AnimationClipSettings:
    m_StopTime: 1.5
    m_LoopTime: 0
"#;
        let clip = parse_humanoid_anim_clip(yaml);
        assert_eq!(clip.rotation_curves.len(), 1);
        assert_eq!(clip.rotation_curves[0].path, "Armature/Hips/Ear_L");
        assert!((clip.rotation_curves[0].xyzw[1].evaluate(0.0) - 0.70710677).abs() < 1e-5);

        assert_eq!(clip.euler_curves.len(), 2);
        assert_eq!(clip.euler_curves[0].path, "Armature/Hips/Manuka_tail");
        assert!((clip.euler_curves[0].xyz_deg[0].evaluate(0.0) - (-118.95799)).abs() < 1e-3);
        assert!((clip.euler_curves[0].xyz_deg[2].evaluate(1.5) - 105.104).abs() < 1e-3);
        assert_eq!(
            clip.euler_curves[1].path,
            "Armature/Hips/Manuka_tail/Manuka_tail.001"
        );
        assert!((clip.euler_curves[1].xyz_deg[0].evaluate(1.5) - (-54.832)).abs() < 1e-3);
    }

    #[test]
    fn test_parse_unicode_escaped_blendshape_and_path() {
        let yaml = r#"%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!74 &7400000
AnimationClip:
  m_Name: unicode_afk
  m_FloatCurves:
  - serializedVersion: 2
    curve:
      serializedVersion: 2
      m_Curve:
      - serializedVersion: 3
        time: 0
        value: 100
        inSlope: 0
        outSlope: 0
    attribute: "blendShape.\u307E\u3070\u305F\u304D"
    path: Body
    classID: 137
  - serializedVersion: 2
    curve:
      serializedVersion: 2
      m_Curve:
      - serializedVersion: 3
        time: 0
        value: 50
        inSlope: 0
        outSlope: 0
    attribute: "blendShape.\u25B2"
    path: "Body"
    classID: 137
  m_AnimationClipSettings:
    m_StopTime: 2.0
    m_LoopTime: 1
"#;
        let clip = parse_humanoid_anim_clip(yaml);
        assert_eq!(clip.blendshapes.len(), 2);
        assert_eq!(clip.blendshapes[0].blendshape_name, "まばたき");
        assert_eq!(clip.blendshapes[0].node_name, "Body");
        assert!((clip.blendshapes[0].curve.evaluate(0.0) - 100.0).abs() < 1e-4);
        assert_eq!(clip.blendshapes[1].blendshape_name, "▲");
        assert!((clip.blendshapes[1].curve.evaluate(0.0) - 50.0).abs() < 1e-4);
    }

    #[test]
    fn test_parse_is_active_and_enabled_toggle_curves() {
        let yaml = r#"%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!74 &7400000
AnimationClip:
  m_Name: riru_afk_toggles
  m_FloatCurves:
  - serializedVersion: 2
    curve:
      serializedVersion: 2
      m_Curve:
      - serializedVersion: 3
        time: 0
        value: 0
        inSlope: 0
        outSlope: 0
    attribute: m_Enabled
    path: Armature/Hips/RIRU_Tail_Root
    classID: 114
  - serializedVersion: 2
    curve:
      serializedVersion: 2
      m_Curve:
      - serializedVersion: 3
        time: 0
        value: 1
        inSlope: 0
        outSlope: 0
    attribute: m_IsActive
    path: Armature/RIRU_AFKPB/Tail_PB
    classID: 1
  - serializedVersion: 2
    curve:
      serializedVersion: 2
      m_Curve:
      - serializedVersion: 3
        time: 0
        value: 1
        inSlope: 0
        outSlope: 0
    attribute: m_Enabled
    path: Armature/RIRU_AFKPB/Tail_PB
    classID: 114
  m_AnimationClipSettings:
    m_StopTime: 8.0
    m_LoopTime: 1
"#;
        let clip = parse_humanoid_anim_clip(yaml);
        assert_eq!(clip.toggle_curves.len(), 3);
        assert_eq!(clip.toggle_curves[0].path, "Armature/Hips/RIRU_Tail_Root");
        assert!(!clip.toggle_curves[0].is_game_object_active);
        assert!((clip.toggle_curves[0].curve.evaluate(0.0) - 0.0).abs() < 1e-4);

        assert_eq!(clip.toggle_curves[1].path, "Armature/RIRU_AFKPB/Tail_PB");
        assert!(clip.toggle_curves[1].is_game_object_active);
        assert!((clip.toggle_curves[1].curve.evaluate(0.0) - 1.0).abs() < 1e-4);

        assert_eq!(clip.toggle_curves[2].path, "Armature/RIRU_AFKPB/Tail_PB");
        assert!(!clip.toggle_curves[2].is_game_object_active);
        assert!((clip.toggle_curves[2].curve.evaluate(0.0) - 1.0).abs() < 1e-4);
    }
}
