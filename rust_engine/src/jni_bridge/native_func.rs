//! JNI 原生函数实现

use jni::objects::{JBooleanArray, JByteBuffer, JClass, JFloatArray, JIntArray, JLongArray, JString};
use jni::sys::{jboolean, jbyte, jfloat, jint, jlong, jstring};
use jni::JNIEnv;
use std::ptr;
use std::sync::Arc;

use crate::animation::fbx_loader;
use crate::animation::{VmdAnimation, VmdFile};
use crate::model::{
    list_unitypackage_prefabs_json, load_fbx, load_pmx, load_unitypackage, load_vrm,
};
use crate::texture::load_texture;

use super::{
    register_animation, register_model, register_texture, ANIMATIONS, FBX_CACHE, MODELS, TEXTURES,
    TEXTURE_PATH_INDEX,
};

#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetVRMMetadata(env:JNIEnv,_class:JClass,handle:jlong)->jstring {
    let Some(model)=MODELS.read().unwrap().get(&handle).cloned() else {return ptr::null_mut();};
    let value=model.lock().unwrap().vrm_metadata.clone();
    env.new_string(value).map(|s|s.into_raw()).unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetVRMMaterialParameters(env:JNIEnv,_class:JClass,handle:jlong,index:jint)->jstring {
    let Some(model)=MODELS.read().unwrap().get(&handle).cloned() else {return ptr::null_mut();};
    let model=model.lock().unwrap();
    let Ok(value)=serde_json::from_str::<serde_json::Value>(&model.vrm_metadata) else {return ptr::null_mut();};
    if index<0 || index as usize>=model.materials.len() {return ptr::null_mut();}
    let i=index as usize;
    let source=serde_json::json!({"gltf":value["materials"][i],"vrm0":value["extensions"]["VRM"]["materialProperties"][i]});
    env.new_string(source.to_string()).map(|s|s.into_raw()).unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetVRMMaterialRenderStates(
    env: JNIEnv, _class: JClass, handle: jlong,
) -> jni::sys::jintArray {
    let Some(model) = MODELS.read().unwrap().get(&handle).cloned() else { return ptr::null_mut(); };
    let model = model.lock().unwrap();
    let states = &model.vrm_material_render_states;
    let Ok(array) = env.new_int_array(states.len() as i32) else { return ptr::null_mut(); };
    if env.set_int_array_region(&array, 0, states).is_err() { return ptr::null_mut(); }
    array.into_raw()
}

#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetToonMaterialParameters(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jstring {
    let Some(model) = MODELS.read().unwrap().get(&handle).cloned() else {
        return ptr::null_mut();
    };
    let value = model.lock().unwrap().toon_materials_json.clone();
    env.new_string(value)
        .map(|s| s.into_raw())
        .unwrap_or(ptr::null_mut())
}

/// 复制逐顶点描边倍率（PMX vertex edge_scale；非 PMX 填充 1.0）到 Direct ByteBuffer
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopyVertexEdgeScalesToBuffer(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
    buffer: JByteBuffer,
) -> jint {
    let Some(model_arc) = MODELS.read().unwrap().get(&handle).cloned() else {
        return 0;
    };
    let model = model_arc.lock().unwrap();
    let count = model.vertices.len();
    if count == 0 {
        return 0;
    }
    let dst = match env.get_direct_buffer_address(&buffer) {
        Ok(p) => p,
        Err(_) => return 0,
    };
    let byte_size = count * std::mem::size_of::<f32>();
    let capacity = env.get_direct_buffer_capacity(&buffer).unwrap_or(0);
    if byte_size > capacity {
        log::error!(
            "CopyVertexEdgeScalesToBuffer: 需要 {} 字节, 容量 {}",
            byte_size,
            capacity
        );
        return 0;
    }
    if model.vertex_edge_scales.len() == count {
        unsafe {
            ptr::copy_nonoverlapping(model.vertex_edge_scales.as_ptr() as *const u8, dst, byte_size);
        }
    } else {
        let ones = vec![1.0f32; count];
        unsafe {
            ptr::copy_nonoverlapping(ones.as_ptr() as *const u8, dst, byte_size);
        }
    }
    count as jint
}

const VERSION: &str = "v1.0.6";
const ADDITIVE_ROTATION_STRIDE: usize = 4;
const ADDITIVE_TRANSFORM_STRIDE: usize = 10;

static WINDOW_FRAMES: once_cell::sync::Lazy<std::sync::RwLock<std::collections::HashMap<i64, Arc<crate::model::WindowGeometryFrame>>>> =
    once_cell::sync::Lazy::new(|| std::sync::RwLock::new(std::collections::HashMap::new()));

#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetPZVehicleMotion(
    env: JNIEnv, _class: JClass, handle: jlong, values: JFloatArray,
) -> jboolean {
    let Some(model) = MODELS.read().unwrap().get(&handle).cloned() else { return 0; };
    let motion = if values.is_null() { None } else {
        let mut v = [0.0f32;12];
        if env.get_array_length(&values).unwrap_or(0)!=12
            || env.get_float_array_region(&values,0,&mut v).is_err()
            || v.iter().any(|f| !f.is_finite()) { return 0; }
        let map = glam::Mat3::from_cols_array(v[3..].try_into().unwrap());
        if map.determinant().abs()<1e-8 { return 0; }
        Some(crate::physics::VehicleMotion { velocity:glam::Vec3::new(v[0],v[1],v[2]),world_to_local:map })
    };
    model.lock().unwrap().set_pz_vehicle_motion(motion);1
}

#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetPZAsyncPhysics(
    _env: JNIEnv, _class: JClass, handle: jlong, enabled: jboolean,
) -> jboolean {
    let Some(model) = MODELS.read().unwrap().get(&handle).cloned() else { return 0; };
    model.lock().unwrap().set_async_physics(enabled != 0); 1
}
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetPZAsyncPhysicsStats(
    env: JNIEnv, _class: JClass, handle: jlong, values: JLongArray,
) {
    if env.get_array_length(&values).unwrap_or(0) < 4 { return; }
    let Some(model) = MODELS.read().unwrap().get(&handle).cloned() else { return; };
    let stats = model.lock().unwrap().async_physics_stats(); let _ = env.set_long_array_region(&values,0,&stats);
}

#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CaptureCharacterWindowFrame(
    env: JNIEnv, _class: JClass, model: jlong, palette: JByteBuffer, uvs: JByteBuffer,
) -> jlong {
    let Some(owner) = MODELS.read().unwrap().get(&model).cloned() else { return 0; };
    let mut owner = owner.lock().unwrap();
    let size = owner.bone_manager.bone_count() * 64;
    let Ok(dst) = env.get_direct_buffer_address(&palette) else { return 0; };
    if env.get_direct_buffer_capacity(&palette).unwrap_or(0) < size { return 0; }
    let Ok(uv_dst) = env.get_direct_buffer_address(&uvs) else { return 0; };
    let uv_bytes = owner.update_uvs_raw.len() * 4;
    if env.get_direct_buffer_capacity(&uvs).unwrap_or(0) < uv_bytes { return 0; }
    let frame = owner.capture_window_geometry_frame();
    unsafe { ptr::copy_nonoverlapping(frame.matrices.as_ptr() as *const u8, dst, size); }
    unsafe { ptr::copy_nonoverlapping(owner.update_uvs_raw.as_ptr() as *const u8, uv_dst, uv_bytes); }
    drop(owner);
    let id = super::next_handle_id();
    WINDOW_FRAMES.write().unwrap().insert(id, Arc::new(frame)); id
}

#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_EvaluateCharacterWindowFrame(
    env: JNIEnv, _class: JClass, frame: jlong, buffer: JByteBuffer,
) -> jint {
    // Drop the registry lock before the expensive work; delete/model updates never wait for skinning.
    let Some(frame) = WINDOW_FRAMES.read().unwrap().get(&frame).cloned() else { return 0; };
    let count = frame.vertex_count();
    let Some(bytes) = count.checked_mul(24) else { return 0; };
    let Ok(dst) = env.get_direct_buffer_address(&buffer) else { return 0; };
    if env.get_direct_buffer_capacity(&buffer).unwrap_or(0) < bytes || dst.align_offset(4) != 0 { return 0; }
    let result = unsafe { std::slice::from_raw_parts_mut(dst as *mut f32, count * 6) };
    if frame.evaluate(result) { count as jint } else { 0 }
}

#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_ReleaseCharacterWindowFrame(
    _env: JNIEnv, _class: JClass, frame: jlong,
) { WINDOW_FRAMES.write().unwrap().remove(&frame); }

#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_EvaluatePZLateArms(
    env: JNIEnv,_class:JClass,previous:jlong,frame:jlong,alpha:jfloat,
    indices:JByteBuffer,palette:JByteBuffer,geometry:JByteBuffer,
) -> jint {
    let (a,b)={let frames=WINDOW_FRAMES.read().unwrap();
        let Some(a)=frames.get(&previous).cloned() else{return 0;};
        let Some(b)=frames.get(&frame).cloned() else{return 0;};(a,b)};
    let Ok(ids)=env.get_direct_buffer_address(&indices) else{return 0;};
    let count=env.get_direct_buffer_capacity(&indices).unwrap_or(0)/4;
    let Ok(p)=env.get_direct_buffer_address(&palette) else{return 0;};
    let Ok(out)=env.get_direct_buffer_address(&geometry) else{return 0;};
    if ids.align_offset(4)!=0||p.align_offset(4)!=0||out.align_offset(4)!=0||!alpha.is_finite()
        ||env.get_direct_buffer_capacity(&palette).unwrap_or(0)<b.matrices.len()*64
        ||env.get_direct_buffer_capacity(&geometry).unwrap_or(0)<count*24{return 0;}
    let ids=unsafe{std::slice::from_raw_parts(ids as *const i32,count)};
    let values=unsafe{std::slice::from_raw_parts(p as *const f32,b.matrices.len()*16)};
    let mut matrices=Vec::with_capacity(b.matrices.len());
    for v in values.chunks_exact(16){let mut v:[f32;16]=v.try_into().unwrap();
        for col in 0..4{for row in 0..4{if (col==0)!=(row==0){v[col*4+row]=-v[col*4+row];}}}
        if v.iter().any(|x|!x.is_finite()){return 0;}
        matrices.push(glam::Mat4::from_cols_array(&v));}
    let output=unsafe{std::slice::from_raw_parts_mut(out as *mut f32,count*6)};
    if b.evaluate_late_arms(&a,alpha.clamp(0.0,1.0),ids,&matrices,output){count as jint}else{0}
}

#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetPZWeaponTransform(
    env: JNIEnv, _class: JClass, handle: jlong, values: JFloatArray,
) -> jboolean {
    let mut data = [0.0f32; 16];
    if env.get_array_length(&values).unwrap_or(0) != 16
        || env.get_float_array_region(&values, 0, &mut data).is_err()
        || data.iter().any(|x| !x.is_finite()) { return 0; }
    let frame = glam::Mat4::from_cols_array(&data);
    // The adapter strips uniform display scale and reflections before submission.
    if (frame.determinant()-1.0).abs() > 0.01 { return 0; }
    let models = MODELS.read().unwrap();
    let Some(model) = models.get(&handle) else { return 0; };
    model.lock().unwrap().set_pz_weapon_transform(frame);
    1
}

#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetPZRootMorphPlacement(
    _env: JNIEnv, _class: JClass, model: jlong, enabled: jboolean,
) -> jboolean {
    let models = MODELS.read().unwrap();
    models.get(&model).map_or(0, |m|
        m.lock().unwrap().set_pz_root_morph_placement(enabled != 0) as jboolean)
}

/// Read-only prediction from a scene's dense, VMD-composed direct weights.
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_PredictPZRootMorphHeight(
    env: JNIEnv, _class: JClass, model: jlong, weights: JFloatArray,
) -> jfloat {
    let count = env.get_array_length(&weights).unwrap_or(0) as usize;
    if count > 100000 { return 0.0; }
    let mut values = vec![0.0; count];
    if env.get_float_array_region(&weights, 0, &mut values).is_err() { return 0.0; }
    let models = MODELS.read().unwrap();
    models.get(&model).map_or(0.0, |m| m.lock().unwrap().predict_pz_root_morph_height(&values))
}

#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetPZRootMorphHeight(
    _env: JNIEnv, _class: JClass, model: jlong,
) -> jfloat {
    let models = MODELS.read().unwrap();
    models.get(&model).map_or(0.0, |m| m.lock().unwrap().pz_root_morph_height)
}

/// Instance policy; calibration temporarily opts out, upstream defaults stay intact.
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetPZLegIKSuppressed(
    _env: JNIEnv, _class: JClass, model: jlong, suppressed: jboolean,
) {
    let models = MODELS.read().unwrap();
    if let Some(model) = models.get(&model) {
        model.lock().unwrap().pz_suppress_leg_ik = suppressed != 0;
    }
}

/// Frame-local IK and sparse facial Morph overrides; model zero probes ABI support.
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetPZPlaybackOptions(
    env: JNIEnv, _class: JClass, model: jlong, ik: jboolean, indices: JIntArray, weights: JFloatArray,
) -> jboolean {
    let count = env.get_array_length(&indices).unwrap_or(0) as usize;
    if count > 100000 || env.get_array_length(&weights).unwrap_or(-1) != count as i32 { return 0; }
    let mut i = vec![0; count]; let mut w = vec![0.0; count];
    if env.get_int_array_region(&indices, 0, &mut i).is_err()
        || env.get_float_array_region(&weights, 0, &mut w).is_err() { return 0; }
    let models = MODELS.read().unwrap();
    if let Some(model) = models.get(&model) {
        let mut model = model.lock().unwrap();
        model.pz_playback_ik = ik != 0;
        let size = model.morph_manager.morph_count();
        model.pz_expression_morphs = i.iter().zip(w.iter()).filter_map(|(&index, &weight)| {
            if index < 0 || index as usize >= size || !weight.is_finite() { None }
            else { Some((index as usize, weight)) }
        }).collect();
    }
    1
}

/// Optional per-submission policy; legacy callers retain replacement Morph clearing.
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetPZManualMorphPreservation(
    _env: JNIEnv, _class: JClass, model: jlong, enabled: jboolean,
) -> jboolean {
    let models = MODELS.read().unwrap();
    if let Some(model) = models.get(&model) {
        model.lock().unwrap().pz_preserve_manual_morphs = enabled != 0;
        1
    } else { 0 }
}

/// Native-space QPS deltas for the optional original PZ turning overlay.
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetPZActionTurnTransforms(
    env: JNIEnv, _class: JClass, model: jlong, indices: JIntArray, values: JFloatArray,
) {
    let count = env.get_array_length(&indices).unwrap_or(0) as usize;
    if count > 100000 || env.get_array_length(&values).unwrap_or(-1) != (count * 10) as i32 { return; }
    let mut i = vec![0; count]; let mut v = vec![0.0; count * 10];
    if env.get_int_array_region(&indices, 0, &mut i).is_err()
        || env.get_float_array_region(&values, 0, &mut v).is_err() { return; }
    let models = MODELS.read().unwrap();
    if let Some(model) = models.get(&model) {
        let mut model = model.lock().unwrap();
        model.pz_action_turns = i.iter().enumerate().filter_map(|(n, &index)| {
            let p = &v[n * 10..n * 10 + 10];
            let q = glam::Quat::from_xyzw(p[3], p[4], p[5], p[6]);
            if index < 0 || p.iter().any(|x| !x.is_finite()) || q.length_squared() < 1e-8 { return None; }
            Some((index as usize, glam::Vec3::new(p[0], p[1], p[2]), q.normalize(), glam::Vec3::new(p[7], p[8], p[9])))
        }).collect();
    }
}

/// One immutable PZ frame submission; Java UI threads never touch native poses.
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetPZAnimationState(
    env: JNIEnv, _class: JClass, model: jlong, handles: JLongArray,
    frames: JFloatArray, additive: JBooleanArray, indices: JIntArray, weights: JFloatArray,
) {
    let count = env.get_array_length(&handles).unwrap_or(0) as usize;
    let morph_count = env.get_array_length(&indices).unwrap_or(0) as usize;
    if count > 64 || morph_count > 100000
        || env.get_array_length(&frames).unwrap_or(-1) != count as i32
        || env.get_array_length(&additive).unwrap_or(-1) != count as i32
        || env.get_array_length(&weights).unwrap_or(-1) != morph_count as i32 { return; }
    let mut h = vec![0; count]; let mut f = vec![0.0; count]; let mut a = vec![0; count];
    let mut i = vec![0; morph_count]; let mut w = vec![0.0; morph_count];
    if env.get_long_array_region(&handles, 0, &mut h).is_err()
        || env.get_float_array_region(&frames, 0, &mut f).is_err()
        || env.get_boolean_array_region(&additive, 0, &mut a).is_err()
        || env.get_int_array_region(&indices, 0, &mut i).is_err()
        || env.get_float_array_region(&weights, 0, &mut w).is_err() { return; }
    let layers = {
        let animations = ANIMATIONS.read().unwrap();
        h.iter().enumerate().filter_map(|(n, handle)| {
            if !f[n].is_finite() { return None; }
            animations.get(handle).map(|animation| (animation.clone(), f[n].max(0.0), a[n] != 0))
        }).collect()
    };
    let models = MODELS.read().unwrap();
    if let Some(model) = models.get(&model) {
        let mut model = model.lock().unwrap();
        model.pz_vmd_layers = layers;
        // Legacy callers and the next scene always start with the original policy.
        model.pz_preserve_manual_morphs = false;
        model.pz_playback_ik = true;
        model.pz_expression_morphs.clear();
        let count = model.morph_manager.morph_count();
        model.pz_manual_morphs = i.iter().zip(w.iter()).filter_map(|(&index, &weight)| {
            if index < 0 || index as usize >= count || !weight.is_finite() { None }
            else { Some((index as usize, weight.clamp(0.0, 1.0))) }
        }).collect();
    }
}

fn make_additive_rotation(qx: f32, qy: f32, qz: f32, qw: f32) -> Option<glam::Quat> {
    // Java supplies the MMD/Blender (left-handed) quaternion.  PMX data is
    // converted to the engine's right-handed frame by reflecting Z.  A
    // quaternion under that reflection is (x, y, -z, -w), exactly as used by
    // the native VMD/VPD loaders below.  Applying the raw quaternion here
    // makes the probe look numerically correct while rendering the pose with
    // the wrong handedness.
    let rotation = glam::Quat::from_xyzw(qx, qy, -qz, -qw);
    if !rotation.is_finite() || rotation.length_squared() <= 1.0e-8 {
        return None;
    }
    Some(rotation.normalize())
}

/// 获取版本号
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetVersion(
    env: JNIEnv,
    _class: JClass,
) -> jstring {
    match env.new_string(VERSION) {
        Ok(s) => s.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

/// 读取字节
/// # Safety
/// Java 侧必须保证 data 为有效的 Rust 堆指针，pos 在数据范围内
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_ReadByte(
    _env: JNIEnv,
    _class: JClass,
    data: jlong,
    pos: jlong,
) -> jbyte {
    if data == 0 {
        return 0;
    }
    unsafe {
        let ptr = (data + pos) as *const u8;
        *ptr as jbyte
    }
}

/// 复制数据到 ByteBuffer
/// # Safety
/// Java 侧必须保证 data 为有效指针且 len 不超过实际数据长度
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopyDataToByteBuffer(
    env: JNIEnv,
    _class: JClass,
    buffer: JByteBuffer,
    data: jlong,
    len: jlong,
) {
    if data == 0 || len <= 0 {
        return;
    }

    let dst = match env.get_direct_buffer_address(&buffer) {
        Ok(p) => p,
        Err(_) => return,
    };
    let capacity = match env.get_direct_buffer_capacity(&buffer) {
        Ok(c) => c,
        Err(_) => return,
    };
    let copy_len = len as usize;
    if copy_len > capacity {
        log::error!(
            "CopyDataToByteBuffer: 长度 {} 超过缓冲区容量 {}，已阻止越界写入",
            copy_len,
            capacity
        );
        return;
    }
    unsafe {
        let src = data as *const u8;
        ptr::copy_nonoverlapping(src, dst, copy_len);
    }
}

// ============================================================================
// 模型相关函数
// ============================================================================

/// 加载 PMX 模型
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_LoadModelPMX(
    mut env: JNIEnv,
    _class: JClass,
    filename: JString,
    _dir: JString,
    _layer_count: jlong,
) -> jlong {
    let filename_str: String = match env.get_string(&filename) {
        Ok(s) => s.into(),
        Err(_) => return 0,
    };

    match load_pmx(&filename_str) {
        Ok(mut model) => {
            // 自动初始化物理系统
            if !model.rigid_bodies.is_empty() {
                log::info!(
                    "模型包含 {} 个刚体, {} 个关节, 自动初始化物理",
                    model.rigid_bodies.len(),
                    model.joints.len()
                );
                model.init_physics();
            }
            register_model(model)
        }
        Err(e) => {
            log::error!("Failed to load PMX: {}", e);
            0
        }
    }
}

/// 加载 PMD 模型（暂不支持）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_LoadModelPMD(
    _env: JNIEnv,
    _class: JClass,
    _filename: JString,
    _dir: JString,
    _layer_count: jlong,
) -> jlong {
    log::warn!("PMD format not supported yet");
    0
}

/// Create a separate idle pose without opening any model or texture file.
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_ForkIdlePose(
    _env: JNIEnv,
    _class: JClass,
    source: jlong,
) -> jlong {
    let model = MODELS.read().unwrap().get(&source).cloned();
    let Some(model) = model else { return 0; };
    let pose = model.lock().unwrap().fork_idle_pose();
    register_model(pose.finish_idle_pose())
}

/// 删除模型
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_DeleteModel(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) {
    let mut models = MODELS.write().unwrap_or_else(|e| e.into_inner());
    models.remove(&model);
}

/// 更新模型
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_UpdateModel(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    delta_time: jfloat,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        // 更新动画（内部已包含物理更新）
        model.tick_animation(delta_time);
    }
}

// ============================================================================
// 顶点数据函数
// ============================================================================

/// PZ Debug: evaluate exactly once and copy three native-order u64 CPU durations.
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_UpdateModelProfiled(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
    delta_time: jfloat,
    buffer: JByteBuffer,
) -> jboolean {
    let dst = match env.get_direct_buffer_address(&buffer) {
        Ok(p) if env.get_direct_buffer_capacity(&buffer).unwrap_or(0) >= 24 => p,
        _ => return 0,
    };
    let models = MODELS.read().unwrap_or_else(|e| e.into_inner());
    if let Some(model_arc) = models.get(&handle) {
        let mut model = model_arc.lock().unwrap_or_else(|e| e.into_inner());
        let timings = model.tick_animation_measured(delta_time, true, true);
        unsafe { ptr::copy_nonoverlapping(timings.as_ptr() as *const u8, dst, 24); }
        return 1;
    }
    0
}

/// 获取顶点数量
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetVertexCount(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    models
        .get(&model)
        .map(|m| m.lock().unwrap().vertex_count() as jlong)
        .unwrap_or(0)
}

/// 获取顶点位置数据指针
/// # Safety
/// 返回的裸指针仅在当前帧内有效，Java 侧必须在同一帧内完成读取
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetPoss(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    models
        .get(&model)
        .map(|m| {
            let mg = m.lock().unwrap();
            if mg.update_positions_raw.is_empty() {
                0
            } else {
                mg.get_positions_ptr() as jlong
            }
        })
        .unwrap_or(0)
}

/// 获取法线数据指针
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetNormals(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    models
        .get(&model)
        .map(|m| {
            let mg = m.lock().unwrap();
            if mg.update_normals_raw.is_empty() {
                0
            } else {
                mg.get_normals_ptr() as jlong
            }
        })
        .unwrap_or(0)
}

/// 获取 UV 数据指针
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetUVs(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    models
        .get(&model)
        .map(|m| {
            let mg = m.lock().unwrap();
            if mg.update_uvs_raw.is_empty() {
                0
            } else {
                mg.get_uvs_ptr() as jlong
            }
        })
        .unwrap_or(0)
}

// ============================================================================
// 索引数据函数
// ============================================================================

/// 获取索引元素大小
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetIndexElementSize(
    _env: JNIEnv,
    _class: JClass,
    _model: jlong,
) -> jlong {
    4 // u32 索引
}

/// 获取索引数量
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetIndexCount(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    models
        .get(&model)
        .map(|m| m.lock().unwrap().index_count() as jlong)
        .unwrap_or(0)
}

/// 获取索引数据指针
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetIndices(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    models
        .get(&model)
        .map(|m| m.lock().unwrap().get_indices_ptr() as jlong)
        .unwrap_or(0)
}

// ============================================================================
// 材质相关函数
// ============================================================================

/// 获取材质数量
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMaterialCount(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    models
        .get(&model)
        .map(|m| m.lock().unwrap().material_count() as jlong)
        .unwrap_or(0)
}

/// 获取材质纹理路径
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMaterialTex(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    pos: jlong,
) -> jstring {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let idx = pos as usize;
        if idx < model.materials.len() {
            let tex_idx = model.materials[idx].texture_index;
            if tex_idx >= 0 && (tex_idx as usize) < model.texture_paths.len() {
                if let Ok(s) = env.new_string(&model.texture_paths[tex_idx as usize]) {
                    return s.into_raw();
                }
            }
        }
    }
    env.new_string("")
        .map(|s| s.into_raw())
        .unwrap_or(ptr::null_mut())
}

/// 获取材质 Sphere 纹理路径
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMaterialSpTex(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    pos: jlong,
) -> jstring {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let idx = pos as usize;
        if idx < model.materials.len() {
            let env_idx = model.materials[idx].environment_index;
            if env_idx >= 0 && (env_idx as usize) < model.texture_paths.len() {
                if let Ok(s) = env.new_string(&model.texture_paths[env_idx as usize]) {
                    return s.into_raw();
                }
            }
        }
    }
    env.new_string("")
        .map(|s| s.into_raw())
        .unwrap_or(ptr::null_mut())
}

/// 获取材质 Toon 纹理路径
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMaterialToonTex(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    pos: jlong,
) -> jstring {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let idx = pos as usize;
        if idx < model.materials.len() {
            let toon_idx = model.materials[idx].toon_index;
            if toon_idx >= 0 && (toon_idx as usize) < model.texture_paths.len() {
                if let Ok(s) = env.new_string(&model.texture_paths[toon_idx as usize]) {
                    return s.into_raw();
                }
            }
        }
    }
    env.new_string("")
        .map(|s| s.into_raw())
        .unwrap_or(ptr::null_mut())
}

// 颜色数据缓存（每种颜色独立缓冲区，避免互相覆盖）
thread_local! {
    static AMBIENT_BUFFER: std::cell::RefCell<[f32; 4]> = std::cell::RefCell::new([0.0; 4]);
    static DIFFUSE_BUFFER: std::cell::RefCell<[f32; 4]> = std::cell::RefCell::new([0.0; 4]);
    static SPECULAR_BUFFER: std::cell::RefCell<[f32; 4]> = std::cell::RefCell::new([0.0; 4]);
}

/// 获取材质环境光颜色指针
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMaterialAmbient(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    pos: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let idx = pos as usize;
        if idx < model.materials.len() {
            let ambient = model.materials[idx].ambient;
            AMBIENT_BUFFER.with(|buf| {
                let mut b = buf.borrow_mut();
                b[0] = ambient.x;
                b[1] = ambient.y;
                b[2] = ambient.z;
                b[3] = 1.0;
                b.as_ptr() as jlong
            })
        } else {
            0
        }
    } else {
        0
    }
}

/// 获取材质漫反射颜色指针
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMaterialDiffuse(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    pos: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let idx = pos as usize;
        if idx < model.materials.len() {
            let diffuse = model.materials[idx].diffuse;
            DIFFUSE_BUFFER.with(|buf| {
                let mut b = buf.borrow_mut();
                b[0] = diffuse.x;
                b[1] = diffuse.y;
                b[2] = diffuse.z;
                b[3] = diffuse.w;
                b.as_ptr() as jlong
            })
        } else {
            0
        }
    } else {
        0
    }
}

/// 获取材质高光颜色指针
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMaterialSpecular(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    pos: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let idx = pos as usize;
        if idx < model.materials.len() {
            let specular = model.materials[idx].specular;
            SPECULAR_BUFFER.with(|buf| {
                let mut b = buf.borrow_mut();
                b[0] = specular.x;
                b[1] = specular.y;
                b[2] = specular.z;
                b[3] = 1.0;
                b.as_ptr() as jlong
            })
        } else {
            0
        }
    } else {
        0
    }
}

/// 获取材质高光强度
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMaterialSpecularPower(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    pos: jlong,
) -> jfloat {
    let models = MODELS.read().unwrap();
    models
        .get(&model)
        .and_then(|m| {
            let model = m.lock().unwrap();
            model
                .materials
                .get(pos as usize)
                .map(|mat| mat.specular_strength)
        })
        .unwrap_or(1.0)
}

/// 获取材质透明度
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMaterialAlpha(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    pos: jlong,
) -> jfloat {
    let models = MODELS.read().unwrap();
    models
        .get(&model)
        .and_then(|m| {
            let model = m.lock().unwrap();
            model.materials.get(pos as usize).map(|mat| mat.diffuse.w)
        })
        .unwrap_or(1.0)
}

/// 获取纹理乘法因子指针
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMaterialTextureMulFactor(
    _env: JNIEnv,
    _class: JClass,
    _model: jlong,
    _pos: jlong,
) -> jlong {
    // 返回默认白色乘法因子
    static DEFAULT_MUL: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
    DEFAULT_MUL.as_ptr() as jlong
}

/// 获取纹理加法因子指针
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMaterialTextureAddFactor(
    _env: JNIEnv,
    _class: JClass,
    _model: jlong,
    _pos: jlong,
) -> jlong {
    static DEFAULT_ADD: [f32; 4] = [0.0, 0.0, 0.0, 0.0];
    DEFAULT_ADD.as_ptr() as jlong
}

/// 获取 Sphere 纹理模式
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMaterialSpTextureMode(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    pos: jlong,
) -> jint {
    let models = MODELS.read().unwrap();
    models.get(&model).and_then(|m| {
        let model = m.lock().unwrap();
        model.materials.get(pos as usize).map(|mat| mat.environment_blend_mode as jint)
    }).unwrap_or(0)
}

/// 获取 Sphere 纹理乘法因子
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMaterialSpTextureMulFactor(
    _env: JNIEnv,
    _class: JClass,
    _model: jlong,
    _pos: jlong,
) -> jlong {
    static DEFAULT_MUL: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
    DEFAULT_MUL.as_ptr() as jlong
}

/// 获取 Sphere 纹理加法因子
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMaterialSpTextureAddFactor(
    _env: JNIEnv,
    _class: JClass,
    _model: jlong,
    _pos: jlong,
) -> jlong {
    static DEFAULT_ADD: [f32; 4] = [0.0, 0.0, 0.0, 0.0];
    DEFAULT_ADD.as_ptr() as jlong
}

/// 获取 Toon 纹理乘法因子
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMaterialToonTextureMulFactor(
    _env: JNIEnv,
    _class: JClass,
    _model: jlong,
    _pos: jlong,
) -> jlong {
    static DEFAULT_MUL: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
    DEFAULT_MUL.as_ptr() as jlong
}

/// 获取 Toon 纹理加法因子
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMaterialToonTextureAddFactor(
    _env: JNIEnv,
    _class: JClass,
    _model: jlong,
    _pos: jlong,
) -> jlong {
    static DEFAULT_ADD: [f32; 4] = [0.0, 0.0, 0.0, 0.0];
    DEFAULT_ADD.as_ptr() as jlong
}

/// 获取材质双面标志
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMaterialBothFace(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    pos: jlong,
) -> jboolean {
    let models = MODELS.read().unwrap();
    models
        .get(&model)
        .and_then(|m| {
            let model = m.lock().unwrap();
            model
                .materials
                .get(pos as usize)
                .map(|mat| mat.is_double_sided())
        })
        .map(|v| if v { 1u8 } else { 0u8 })
        .unwrap_or(0u8)
}

// ============================================================================
// 子网格函数
// ============================================================================

/// 获取子网格数量
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetSubMeshCount(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    models
        .get(&model)
        .map(|m| m.lock().unwrap().submesh_count() as jlong)
        .unwrap_or(0)
}

/// 获取子网格材质 ID
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetSubMeshMaterialID(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    pos: jlong,
) -> jint {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let idx = pos as usize;
        if idx < model.submeshes.len() {
            return model.submeshes[idx].material_id;
        }
    }
    0
}

/// 获取子网格起始索引
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetSubMeshBeginIndex(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    pos: jlong,
) -> jint {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let idx = pos as usize;
        if idx < model.submeshes.len() {
            return model.submeshes[idx].begin_index as jint;
        }
    }
    0
}

/// 获取子网格索引数量
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetSubMeshVertexCount(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    pos: jlong,
) -> jint {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let idx = pos as usize;
        if idx < model.submeshes.len() {
            return model.submeshes[idx].index_count as jint;
        }
    }
    0
}

// ============================================================================
// 动画相关函数
// ============================================================================

/// 切换动画（支持多动画层）
/// layer: 动画层ID（0-3），0为基础层，1-3为叠加层
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_ChangeModelAnim(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    anim: jlong,
    layer: jlong,
) {
    // 先读取动画并释放锁，避免同时持有 MODELS+ANIMATIONS 双锁
    let anim_opt = {
        let animations = ANIMATIONS.read().unwrap();
        animations.get(&anim).cloned()
    };
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        let layer_id = layer as usize;
        model.set_layer_animation(layer_id, anim_opt);
        model.play_layer(layer_id);
    }
}

/// 重置物理
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_ResetModelPhysics(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.reset_physics();
    }
}

/// 加载动画
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_LoadAnimation(
    mut env: JNIEnv,
    _class: JClass,
    model_handle: jlong,
    filename: JString,
) -> jlong {
    let filename_str: String = match env.get_string(&filename) {
        Ok(s) => s.into(),
        Err(_) => return 0,
    };

    // 支持 "path.fbx#StackName" 语法选择指定 AnimationStack
    let (file_path, stack_name) = if let Some(pos) = filename_str.rfind('#') {
        let lower = filename_str[..pos].to_ascii_lowercase();
        if lower.ends_with(".fbx") {
            (&filename_str[..pos], Some(&filename_str[pos + 1..]))
        } else {
            (filename_str.as_str(), None)
        }
    } else {
        (filename_str.as_str(), None)
    };

    let lower = file_path.to_ascii_lowercase();
    let is_fbx = lower.ends_with(".fbx");

    // FBX 手臂校正需要模型骨骼位置，先提取后释放 MODELS 锁
    let arm_positions = if is_fbx {
        let models = MODELS.read().unwrap();
        if let Some(model_arc) = models.get(&model_handle) {
            let model = model_arc.lock().unwrap();
            let mut pos = std::collections::HashMap::new();
            for name in &[
                "左肩",
                "左腕",
                "左ひじ",
                "左手首",
                "右肩",
                "右腕",
                "右ひじ",
                "右手首",
            ] {
                if let Some(idx) = model.bone_manager.find_bone_by_name(name) {
                    if let Some(bone) = model.bone_manager.get_bone(idx) {
                        pos.insert(name.to_string(), bone.initial_position);
                    }
                }
            }
            pos
        } else {
            std::collections::HashMap::new()
        }
    } else {
        std::collections::HashMap::new()
    };

    let result = if is_fbx {
        // 使用 FBX 缓存避免重复解析大文件
        let cache = {
            let cache_map = FBX_CACHE.read().unwrap();
            cache_map.get(file_path).cloned()
        };
        let cache = match cache {
            Some(c) => c,
            None => match fbx_loader::FbxCache::load(file_path) {
                Ok(c) => {
                    let arc = Arc::new(c);
                    let mut cache_map = FBX_CACHE.write().unwrap();
                    cache_map.insert(file_path.to_string(), arc.clone());
                    arc
                }
                Err(e) => {
                    log::error!("FBX 解析失败: {}", e);
                    return 0;
                }
            },
        };
        cache.load_animation(stack_name).map(|mut anim| {
            fbx_loader::apply_arm_retarget_correction_with_reference(
                &mut anim,
                &arm_positions,
                Some(cache.arm_reference_dirs()),
            );
            register_animation(anim)
        })
    } else {
        VmdFile::load(file_path).map(|vmd| register_animation(VmdAnimation::from_vmd_file(vmd)))
    };

    match result {
        Ok(handle) => handle,
        Err(e) => {
            log::error!("Failed to load animation: {}", e);
            0
        }
    }
}

/// 预加载 FBX 文件到缓存（避免首次加载动画时阻塞）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_PreloadFbxFile(
    mut env: JNIEnv,
    _class: JClass,
    filename: JString,
) -> jboolean {
    let path: String = match env.get_string(&filename) {
        Ok(s) => s.into(),
        Err(_) => return 0,
    };
    {
        let cache_map = FBX_CACHE.read().unwrap();
        if cache_map.contains_key(&path) {
            return 1; // 已缓存
        }
    }
    match fbx_loader::FbxCache::load(&path) {
        Ok(c) => {
            let mut cache_map = FBX_CACHE.write().unwrap();
            cache_map.insert(path, Arc::new(c));
            1
        }
        Err(e) => {
            log::error!("FBX 预加载失败: {}", e);
            0
        }
    }
}

/// 列出 FBX 文件中所有 AnimationStack 名称（JSON 数组）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_ListFbxStacks(
    mut env: JNIEnv,
    _class: JClass,
    filename: JString,
) -> jstring {
    let path: String = match env.get_string(&filename) {
        Ok(s) => s.into(),
        Err(_) => return ptr::null_mut(),
    };
    // 优先从缓存获取
    let stacks = {
        let cache_map = FBX_CACHE.read().unwrap();
        cache_map.get(&path).map(|c| c.stack_names().to_vec())
    };
    let stacks = match stacks {
        Some(s) => s,
        None => match fbx_loader::list_fbx_stacks(&path) {
            Ok(s) => s,
            Err(e) => {
                log::error!("列出 FBX Stack 失败: {}", e);
                return ptr::null_mut();
            }
        },
    };
    let json = serde_json::to_string(&stacks).unwrap_or_else(|_| "[]".to_string());
    match env.new_string(&json) {
        Ok(s) => s.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

/// 清除 FBX 文件缓存
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_ClearFbxCache(
    _env: JNIEnv,
    _class: JClass,
) {
    let mut cache_map = FBX_CACHE.write().unwrap();
    cache_map.clear();
}

/// 删除动画
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_DeleteAnimation(
    _env: JNIEnv,
    _class: JClass,
    anim: jlong,
) {
    let mut animations = ANIMATIONS.write().unwrap_or_else(|e| e.into_inner());
    animations.remove(&anim);
}

/// 查询动画是否包含相机数据
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_HasCameraData(
    _env: JNIEnv,
    _class: JClass,
    anim: jlong,
) -> jboolean {
    let animations = ANIMATIONS.read().unwrap();
    if let Some(animation) = animations.get(&anim) {
        if animation.has_camera() {
            1u8
        } else {
            0u8
        }
    } else {
        0u8
    }
}

/// 获取动画最大帧数（包含相机轨道）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetAnimMaxFrame(
    _env: JNIEnv,
    _class: JClass,
    anim: jlong,
) -> jfloat {
    let animations = ANIMATIONS.read().unwrap();
    if let Some(animation) = animations.get(&anim) {
        animation.max_frame() as jfloat
    } else {
        0.0
    }
}

/// 获取相机变换数据，写入 ByteBuffer
/// 布局: pos_x, pos_y, pos_z (3×f32) + rot_x, rot_y, rot_z (3×f32) + fov (f32) + is_perspective (i32) = 32 字节
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetCameraTransform(
    env: JNIEnv,
    _class: JClass,
    anim: jlong,
    frame: jfloat,
    buffer: JByteBuffer,
) {
    let animations = ANIMATIONS.read().unwrap();
    if let Some(animation) = animations.get(&anim) {
        let transform = animation.get_camera_transform(frame);

        let dst = match env.get_direct_buffer_address(&buffer) {
            Ok(p) => p,
            Err(_) => return,
        };
        let capacity = env.get_direct_buffer_capacity(&buffer).unwrap_or(0);
        if capacity < 32 {
            log::error!("GetCameraTransform: 缓冲区容量 {} < 32 字节", capacity);
            return;
        }
        unsafe {
            let ptr = dst as *mut f32;
            // position (3 × f32)
            *ptr.add(0) = transform.position.x;
            *ptr.add(1) = transform.position.y;
            *ptr.add(2) = transform.position.z;
            // rotation (3 × f32, 欧拉角弧度)
            *ptr.add(3) = transform.rotation.x;
            *ptr.add(4) = transform.rotation.y;
            *ptr.add(5) = transform.rotation.z;
            // fov (f32)
            *ptr.add(6) = transform.fov;
            // is_perspective (i32, 0/1)
            let i_ptr = ptr.add(7) as *mut i32;
            *i_ptr = if transform.is_perspective { 1 } else { 0 };
        }
    }
}

/// 查询动画是否包含骨骼关键帧
/// Position, forward, up, vertical FOV, distance (11 f32), perspective: 48 bytes.
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetCameraView(
    env: JNIEnv, _class: JClass, anim: jlong, frame: jfloat, buffer: JByteBuffer,
) {
    if !frame.is_finite() { return; }
    let animations=ANIMATIONS.read().unwrap();
    if let Some(animation)=animations.get(&anim) {
        let t=animation.get_camera_transform(frame);
        if env.get_direct_buffer_capacity(&buffer).unwrap_or(0)<48 {return;}
        if let Ok(dst)=env.get_direct_buffer_address(&buffer) {
            let values=[t.position.x,t.position.y,t.position.z,t.forward.x,t.forward.y,t.forward.z,t.up.x,t.up.y,t.up.z,t.fov,t.distance];
            unsafe {std::ptr::copy_nonoverlapping(values.as_ptr(),dst as *mut f32,11);*((dst as *mut i32).add(11))=if t.is_perspective {1}else{0};}
        }
    }
}

/// 查询动画是否包含骨骼关键帧
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_HasBoneData(
    _env: JNIEnv,
    _class: JClass,
    anim: jlong,
) -> jboolean {
    let animations = ANIMATIONS.read().unwrap();
    if let Some(animation) = animations.get(&anim) {
        if animation.has_bones() {
            1u8
        } else {
            0u8
        }
    } else {
        0u8
    }
}

/// 查询动画是否包含表情关键帧
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_HasMorphData(
    _env: JNIEnv,
    _class: JClass,
    anim: jlong,
) -> jboolean {
    let animations = ANIMATIONS.read().unwrap();
    if let Some(animation) = animations.get(&anim) {
        if animation.has_morphs() {
            1u8
        } else {
            0u8
        }
    } else {
        0u8
    }
}

/// 将 source 动画的骨骼和 Morph 数据合并到 target 动画中
/// 实现方式：克隆 target → 合并 source → 替换回 HashMap
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_MergeAnimation(
    _env: JNIEnv,
    _class: JClass,
    target: jlong,
    source: jlong,
) {
    // 先读取并克隆两个动画，避免借用冲突
    let (target_clone, source_ref) = {
        let animations = ANIMATIONS.read().unwrap();
        let t = animations.get(&target).cloned();
        let s = animations.get(&source).cloned();
        (t, s)
    };

    if let (Some(target_arc), Some(source_arc)) = (target_clone, source_ref) {
        let mut merged = (*target_arc).clone();
        merged.merge(&source_arc);
        // 写回 HashMap，替换原 target
        let mut animations = ANIMATIONS.write().unwrap();
        animations.insert(target, Arc::new(merged));
    }
}

/// 设置模型全局变换（用于人物移动时传递位置给物理系统）
/// 传入 4x4 矩阵的 16 个 float 值（列主序）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetModelTransform(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    m00: jfloat,
    m01: jfloat,
    m02: jfloat,
    m03: jfloat,
    m10: jfloat,
    m11: jfloat,
    m12: jfloat,
    m13: jfloat,
    m20: jfloat,
    m21: jfloat,
    m22: jfloat,
    m23: jfloat,
    m30: jfloat,
    m31: jfloat,
    m32: jfloat,
    m33: jfloat,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        let transform = glam::Mat4::from_cols_array(&[
            m00, m01, m02, m03, m10, m11, m12, m13, m20, m21, m22, m23, m30, m31, m32, m33,
        ]);
        model.set_model_transform(transform);
    }
}

/// 设置模型位置和朝向（简化版，用于惯性计算）
/// pos_x, pos_y, pos_z: 模型位置（已缩放）
/// yaw: 人物朝向角度（弧度）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetModelPositionAndYaw(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    pos_x: jfloat,
    pos_y: jfloat,
    pos_z: jfloat,
    yaw: jfloat,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.set_model_position_and_yaw(pos_x, pos_y, pos_z, yaw);
    }
}

/// 设置头部角度
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetHeadAngle(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    head_x: jfloat,
    head_y: jfloat,
    head_z: jfloat,
    _is_head_in_sync: jboolean,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.set_head_angle(head_x, head_y, head_z);
    }
}

/// Separate first-person neck/head pitch, preserving the head-only legacy API.
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetNeckHeadAngle(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    neck_pitch: jfloat,
    head_pitch: jfloat,
    head_yaw: jfloat,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        model_arc.lock().unwrap().set_neck_head_angle(neck_pitch, head_pitch, head_yaw);
    }
}

/// 设置眼球追踪角度（眼睛看向摄像头）
/// eye_x: 上下看的角度（弧度，正值向上）
/// eye_y: 左右看的角度（弧度，正值向左）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetEyeAngle(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    eye_x: jfloat,
    eye_y: jfloat,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.set_eye_angle(eye_x, eye_y);
    }
}

/// 设置眼球最大转动角度
/// max_angle: 最大角度（弧度），默认 0.35（约 20 度）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetEyeMaxAngle(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    max_angle: jfloat,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.set_eye_max_angle(max_angle);
    }
}

/// 启用/禁用眼球追踪
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetEyeTrackingEnabled(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    enabled: jboolean,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.set_eye_tracking_enabled(enabled != 0);
    }
}

/// 获取眼球追踪是否启用
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_IsEyeTrackingEnabled(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jboolean {
    let models = MODELS.read().unwrap();
    models
        .get(&model)
        .map(|m| {
            let model = m.lock().unwrap();
            if model.is_eye_tracking_enabled() {
                1u8
            } else {
                0u8
            }
        })
        .unwrap_or(0u8)
}

/// 启用/禁用自动眨眼
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetAutoBlinkEnabled(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    enabled: jboolean,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.set_auto_blink_enabled(enabled != 0);
    }
}

/// 获取自动眨眼是否启用
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_IsAutoBlinkEnabled(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jboolean {
    let models = MODELS.read().unwrap();
    models
        .get(&model)
        .map(|m| {
            let model = m.lock().unwrap();
            if model.is_auto_blink_enabled() {
                1u8
            } else {
                0u8
            }
        })
        .unwrap_or(0u8)
}

/// 设置眨眼参数
/// interval: 眨眼间隔（秒），默认 4.0
/// duration: 眨眼持续时间（秒），默认 0.15
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetBlinkParams(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    interval: jfloat,
    duration: jfloat,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.set_blink_params(interval, duration);
    }
}

// ============================================================================
// 动画层控制函数（新增）
// ============================================================================

/// 播放指定层的动画
/// layer: 动画层ID（0-3）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_PlayLayer(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    layer: jlong,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.play_layer(layer as usize);
    }
}

/// 停止指定层的动画
/// layer: 动画层ID（0-3）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_StopLayer(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    layer: jlong,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.stop_layer(layer as usize);
    }
}

/// 暂停指定层的动画
/// layer: 动画层ID（0-3）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_PauseLayer(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    layer: jlong,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.pause_layer(layer as usize);
    }
}

/// 恢复指定层的动画
/// layer: 动画层ID（0-3）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_ResumeLayer(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    layer: jlong,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.resume_layer(layer as usize);
    }
}

/// 设置动画层权重
/// layer: 动画层ID（0-3）
/// weight: 权重值（0.0 - 1.0）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetLayerWeight(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    layer: jlong,
    weight: jfloat,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.set_layer_weight(layer as usize, weight);
    }
}

/// 设置动画层播放速度
/// layer: 动画层ID（0-3）
/// speed: 速度倍率（0.0+，1.0为正常速度）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetLayerSpeed(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    layer: jlong,
    speed: jfloat,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.set_layer_speed(layer as usize, speed);
    }
}

/// 跳转到指定帧
/// layer: 动画层ID（0-3）
/// frame: 目标帧号
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SeekLayer(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    layer: jlong,
    frame: jfloat,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.seek_layer(layer as usize, frame);
    }
}

/// 设置动画层淡入淡出时间
/// layer: 动画层ID（0-3）
/// fadeIn: 淡入时间（秒）
/// fadeOut: 淡出时间（秒）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetLayerFadeTimes(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    layer: jlong,
    fade_in: jfloat,
    fade_out: jfloat,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.set_layer_fade_times(layer as usize, fade_in, fade_out);
    }
}

/// 带过渡地切换指定层的动画（姿态缓存过渡）
///
/// 从当前骨骼姿态平滑过渡到新动画，避免动作切换时的突兀感。
///
/// # 参数
/// - model: 模型句柄
/// - layer: 动画层ID（0-3）
/// - animation: 动画句柄（0表示清除动画）
/// - transition_time: 过渡时间（秒），推荐 0.2 ~ 0.5 秒
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_TransitionLayerTo(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    layer: jlong,
    animation: jlong,
    transition_time: jfloat,
) {
    let anim = if animation != 0 {
        let animations = ANIMATIONS.read().unwrap();
        animations.get(&animation).cloned()
    } else {
        None
    };
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.transition_layer_to(layer as usize, anim, transition_time);
    }
}

/// 获取动画层最大帧数
/// layer: 动画层ID（0-3）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetLayerMaxFrame(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    layer: jlong,
) -> jfloat {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        return model.get_layer_max_frame(layer as usize) as jfloat;
    }
    0.0
}

/// 检测层动画是否播放完毕（非循环动画到达末帧）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_IsLayerAnimationFinished(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    layer: jlong,
) -> jboolean {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        if model.is_layer_finished(layer as usize) {
            1
        } else {
            0
        }
    } else {
        1 // 无模型视为已完成
    }
}

/// 设置层骨骼遮罩（按根骨骼名，仅影响该骨骼及其子孙）
/// bone_name 为 null 时清除遮罩
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetLayerBoneMask(
    mut env: JNIEnv,
    _class: JClass,
    model: jlong,
    layer: jlong,
    bone_name: JString,
) -> jboolean {
    let name_opt: Option<String> = if bone_name.is_null() {
        None
    } else {
        match env.get_string(&bone_name) {
            Ok(s) => Some(s.into()),
            Err(_) => return 0,
        }
    };

    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        let ok = model.set_layer_bone_mask_by_name(layer as usize, name_opt.as_deref());
        if ok {
            1
        } else {
            0
        }
    } else {
        0
    }
}

/// 设置层骨骼排除集（按根骨骼名，该骨骼及其子孙不受动画影响）
/// bone_name 为 null 时清除排除
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetLayerBoneExclude(
    mut env: JNIEnv,
    _class: JClass,
    model: jlong,
    layer: jlong,
    bone_name: JString,
) -> jboolean {
    let name_opt: Option<String> = if bone_name.is_null() {
        None
    } else {
        match env.get_string(&bone_name) {
            Ok(s) => Some(s.into()),
            Err(_) => return 0,
        }
    };

    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        let ok = model.set_layer_bone_exclude_by_name(layer as usize, name_opt.as_deref());
        if ok {
            1
        } else {
            0
        }
    } else {
        0
    }
}

/// 设置动画层是否循环播放
/// loop_play: true=循环，false=播放到尾帧后停留
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetLayerLoop(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    layer: jlong,
    loop_play: jboolean,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.set_layer_loop(layer as usize, loop_play != 0);
    }
}

// ============================================================================
// 纹理相关函数
// ============================================================================

/// 加载纹理（带路径去重缓存）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_LoadTexture(
    mut env: JNIEnv,
    _class: JClass,
    filename: JString,
) -> jlong {
    let filename_str: String = match env.get_string(&filename) {
        Ok(s) => s.into(),
        Err(_) => return 0,
    };

    // 检查路径缓存：如果已加载过同一文件，直接返回已有句柄
    {
        let path_index = TEXTURE_PATH_INDEX.read().unwrap();
        if let Some(&existing_id) = path_index.get(&filename_str) {
            // 确认句柄仍然有效
            let textures = TEXTURES.read().unwrap();
            if textures.contains_key(&existing_id) {
                return existing_id;
            }
        }
    }

    match load_texture(&filename_str) {
        Ok(texture) => {
            let id = register_texture(texture);
            // 登记路径到句柄的映射
            if id != 0 {
                let mut path_index = TEXTURE_PATH_INDEX.write().unwrap();
                path_index.insert(filename_str, id);
            }
            id
        }
        Err(e) => {
            log::error!("Failed to load texture: {}", e);
            0
        }
    }
}

/// 删除纹理
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_DeleteTexture(
    _env: JNIEnv,
    _class: JClass,
    tex: jlong,
) {
    let mut textures = TEXTURES.write().unwrap_or_else(|e| e.into_inner());
    textures.remove(&tex);
}

/// 获取纹理宽度
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetTextureX(
    _env: JNIEnv,
    _class: JClass,
    tex: jlong,
) -> jint {
    let textures = TEXTURES.read().unwrap();
    textures.get(&tex).map(|t| t.width as jint).unwrap_or(0)
}

/// 获取纹理高度
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetTextureY(
    _env: JNIEnv,
    _class: JClass,
    tex: jlong,
) -> jint {
    let textures = TEXTURES.read().unwrap();
    textures.get(&tex).map(|t| t.height as jint).unwrap_or(0)
}

/// 获取纹理数据指针
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetTextureData(
    _env: JNIEnv,
    _class: JClass,
    tex: jlong,
) -> jlong {
    let textures = TEXTURES.read().unwrap();
    textures
        .get(&tex)
        .map(|t| t.data.as_ptr() as jlong)
        .unwrap_or(0)
}

/// 检查纹理是否有透明通道
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_TextureHasAlpha(
    _env: JNIEnv,
    _class: JClass,
    tex: jlong,
) -> jboolean {
    let textures = TEXTURES.read().unwrap();
    textures
        .get(&tex)
        .map(|t| if t.has_alpha { 1u8 } else { 0u8 })
        .unwrap_or(0u8)
}

// ============================================================================
// 矩阵相关函数
// ============================================================================

use once_cell::sync::Lazy;
use std::sync::Mutex;

/// 矩阵存储（使用 HashMap + ID，避免 Vec 扩容导致指针失效）
static MATRICES: Lazy<Mutex<std::collections::HashMap<i64, glam::Mat4>>> =
    Lazy::new(|| Mutex::new(std::collections::HashMap::new()));

/// 矩阵 ID 计数器
fn next_matrix_id() -> i64 {
    use std::sync::atomic::{AtomicI64, Ordering};
    static MAT_COUNTER: AtomicI64 = AtomicI64::new(1);
    MAT_COUNTER.fetch_add(1, Ordering::SeqCst)
}

/// 创建矩阵
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CreateMat(
    _env: JNIEnv,
    _class: JClass,
) -> jlong {
    let id = next_matrix_id();
    let mut matrices = MATRICES.lock().unwrap();
    matrices.insert(id, glam::Mat4::IDENTITY);
    id
}

/// 删除矩阵
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_DeleteMat(
    _env: JNIEnv,
    _class: JClass,
    mat: jlong,
) {
    let mut matrices = MATRICES.lock().unwrap_or_else(|e| e.into_inner());
    matrices.remove(&mat);
}

/// 将矩阵数据复制到 ByteBuffer（64 字节 = 16 floats）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopyMatToBuffer(
    env: JNIEnv,
    _class: JClass,
    mat: jlong,
    buffer: JByteBuffer,
) -> jboolean {
    let matrices = MATRICES.lock().unwrap();
    if let Some(m) = matrices.get(&mat) {
        let dst = match env.get_direct_buffer_address(&buffer) {
            Ok(p) => p,
            Err(_) => return 0,
        };
        let capacity = env.get_direct_buffer_capacity(&buffer).unwrap_or(0);
        if capacity < 64 {
            log::error!("CopyMatToBuffer: 缓冲区容量 {} < 64 字节", capacity);
            return 0;
        }
        unsafe {
            let src = m as *const glam::Mat4 as *const u8;
            ptr::copy_nonoverlapping(src, dst, 64);
        }
        return 1;
    }
    0
}

/// 获取右手矩阵
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetRightHandMat(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    mat: jlong,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model_guard = model_arc.lock().unwrap();
        let hand_mat = model_guard.get_right_hand_matrix();
        drop(model_guard);
        drop(models);
        let mut matrices = MATRICES.lock().unwrap();
        if let Some(m) = matrices.get_mut(&mat) {
            *m = hand_mat;
        }
    }
}

/// 获取左手矩阵
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetLeftHandMat(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    mat: jlong,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model_guard = model_arc.lock().unwrap();
        let hand_mat = model_guard.get_left_hand_matrix();
        drop(model_guard);
        drop(models);
        let mut matrices = MATRICES.lock().unwrap();
        if let Some(m) = matrices.get_mut(&mat) {
            *m = hand_mat;
        }
    }
}

// ============================================================================
// 物理系统相关函数
// ============================================================================

/// 初始化模型物理系统
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_InitPhysics(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jboolean {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        if model.init_physics() {
            return 1;
        }
    }
    0
}

/// 重置物理系统
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_ResetPhysics(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.reset_physics();
    }
}

/// 启用/禁用物理
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetPhysicsEnabled(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    enabled: jboolean,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.set_physics_enabled(enabled != 0);
    }
}

/// 获取物理是否启用
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_IsPhysicsEnabled(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jboolean {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        if model.is_physics_enabled() {
            return 1;
        }
    }
    0
}

/// 获取物理是否已初始化
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_HasPhysics(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jboolean {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        if model.has_physics() {
            return 1;
        }
    }
    0
}

/// 获取物理调试信息（返回 JSON 字符串）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetPhysicsDebugInfo(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jstring {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let debug_info = model.get_physics_debug_info();
        if let Ok(s) = env.new_string(&debug_info) {
            return s.into_raw();
        }
    }
    env.new_string("{}")
        .map(|s| s.into_raw())
        .unwrap_or(ptr::null_mut())
}

// ============================================================================
// 材质可见性控制（用于脱外套等功能）
// ============================================================================

/// 获取材质是否可见
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_IsMaterialVisible(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    index: jint,
) -> jboolean {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        if model.is_material_visible(index as usize) {
            1
        } else {
            0
        }
    } else {
        1 // 默认可见
    }
}

/// 设置材质可见性
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetMaterialVisible(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    index: jint,
    visible: jboolean,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.set_material_visible(index as usize, visible != 0);
    }
}

/// 根据材质名称设置可见性（支持部分匹配，返回匹配的材质数量）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetMaterialVisibleByName(
    mut env: JNIEnv,
    _class: JClass,
    model: jlong,
    name: JString,
    visible: jboolean,
) -> jint {
    let name_str: String = match env.get_string(&name) {
        Ok(s) => s.into(),
        Err(_) => return 0,
    };
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.set_material_visible_by_name(&name_str, visible != 0) as jint
    } else {
        0
    }
}

/// 设置所有材质可见性
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetAllMaterialsVisible(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    visible: jboolean,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.set_all_materials_visible(visible != 0);
    }
}

/// 获取材质名称
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMaterialName(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    index: jint,
) -> jstring {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        if let Some(name) = model.get_material_name(index as usize) {
            if let Ok(s) = env.new_string(name) {
                return s.into_raw();
            }
        }
    }
    env.new_string("")
        .map(|s| s.into_raw())
        .unwrap_or(ptr::null_mut())
}

/// 获取所有材质名称（JSON 数组格式）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMaterialNames(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jstring {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let names = model.get_material_names();
        // 构建简单的 JSON 数组
        let json = format!(
            "[{}]",
            names
                .iter()
                .map(|n| format!("\"{}\"", n.replace('"', "\\\"")))
                .collect::<Vec<_>>()
                .join(",")
        );
        if let Ok(s) = env.new_string(&json) {
            return s.into_raw();
        }
    }
    env.new_string("[]")
        .map(|s| s.into_raw())
        .unwrap_or(ptr::null_mut())
}

// ============================================================================
// GPU 蒙皮相关函数
// ============================================================================

/// 获取骨骼数量
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetBoneCount(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jint {
    let models = MODELS.read().unwrap();
    models
        .get(&model)
        .map(|m| m.lock().unwrap().bone_manager.bone_count() as jint)
        .unwrap_or(0)
}

/// 获取蒙皮矩阵数据指针（用于 GPU 蒙皮）
/// 返回所有骨骼的蒙皮矩阵（skinning matrix = global * inverse_bind）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetSkinningMatrices(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let matrices = model.bone_manager.get_skinning_matrices();
        if !matrices.is_empty() {
            return matrices.as_ptr() as jlong;
        }
    }
    0
}

/// 复制蒙皮矩阵到 ByteBuffer（线程安全，用于 GPU 蒙皮）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopySkinningMatricesToBuffer(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    buffer: JByteBuffer,
) -> jint {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let matrices = model.bone_manager.get_skinning_matrices();
        if matrices.is_empty() {
            return 0;
        }

        let dst = match env.get_direct_buffer_address(&buffer) {
            Ok(p) => p,
            Err(_) => return 0,
        };
        let bone_count = matrices.len();
        let byte_size = bone_count * 64; // 每个 Mat4 = 16 floats * 4 bytes
        let capacity = env.get_direct_buffer_capacity(&buffer).unwrap_or(0);
        if byte_size > capacity {
            log::error!(
                "CopySkinningMatricesToBuffer: 需要 {} 字节, 容量 {}",
                byte_size,
                capacity
            );
            return 0;
        }
        unsafe {
            let src = matrices.as_ptr() as *const u8;
            ptr::copy_nonoverlapping(src, dst, byte_size);
        }
        return bone_count as jint;
    }
    0
}

/// Camera pose including view following, before render-only head scaling.
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopyCameraSkinningMatricesToBuffer(
    env: JNIEnv, _class: JClass, model: jlong, buffer: JByteBuffer,
) -> jint {
    let models = MODELS.read().unwrap();
    let Some(model_arc) = models.get(&model) else { return 0; };
    let model = model_arc.lock().unwrap();
    let matrices = model.camera_skinning_matrices();
    let Ok(dst) = env.get_direct_buffer_address(&buffer) else { return 0; };
    let bytes = matrices.len() * 64;
    if bytes > env.get_direct_buffer_capacity(&buffer).unwrap_or(0) { return 0; }
    if bytes > 0 { unsafe { ptr::copy_nonoverlapping(matrices.as_ptr() as *const u8, dst, bytes); } }
    matrices.len() as jint
}

/// 获取顶点骨骼索引数据指针（ivec4 格式，用于 GPU 蒙皮）
/// Read-only secondary view. Validate capacity before taking mutable buffer slices.
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopyCharacterWindowGeometry(
    env: JNIEnv, _class: JClass, model: jlong, buffer: JByteBuffer,
) -> jint {
    let models = MODELS.read().unwrap();
    let Some(model_arc) = models.get(&model) else { return 0; };
    let model = model_arc.lock().unwrap();
    let count = model.vertices.len();
    let Some(bytes) = count.checked_mul(24) else { return 0; };
    if count == 0 || bytes > env.get_direct_buffer_capacity(&buffer).unwrap_or(0) { return 0; }
    let Ok(dst) = env.get_direct_buffer_address(&buffer) else { return 0; };
    if dst.align_offset(std::mem::align_of::<f32>()) != 0 { return 0; }
    let output = unsafe { std::slice::from_raw_parts_mut(dst as *mut f32, count * 6) };
    if model.copy_character_window_geometry(output) { count as jint } else { 0 }
}

/// 获取顶点骨骼索引数据指针（ivec4 格式，用于 GPU 蒙皮）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetBoneIndices(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let ptr = model.get_bone_indices_ptr();
        if ptr.is_null() {
            return 0;
        }
        return ptr as jlong;
    }
    0
}

/// 复制骨骼索引到 ByteBuffer（线程安全）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopyBoneIndicesToBuffer(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    buffer: JByteBuffer,
    vertex_count: jint,
) -> jint {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let ptr = model.get_bone_indices_ptr();
        if ptr.is_null() {
            return 0;
        }

        let dst = match env.get_direct_buffer_address(&buffer) {
            Ok(p) => p,
            Err(_) => return 0,
        };
        let byte_size = (vertex_count as usize) * 16; // 4 int * 4 bytes
        let capacity = env.get_direct_buffer_capacity(&buffer).unwrap_or(0);
        if byte_size > capacity {
            log::error!(
                "CopyBoneIndicesToBuffer: 需要 {} 字节, 容量 {}",
                byte_size,
                capacity
            );
            return 0;
        }
        unsafe {
            let src = ptr as *const u8;
            ptr::copy_nonoverlapping(src, dst, byte_size);
        }
        return vertex_count;
    }
    0
}

/// 获取顶点骨骼权重数据指针（vec4 格式，用于 GPU 蒙皮）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetBoneWeights(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let ptr = model.get_bone_weights_ptr();
        if ptr.is_null() {
            return 0;
        }
        return ptr as jlong;
    }
    0
}

/// 复制骨骼权重到 ByteBuffer（线程安全）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopyBoneWeightsToBuffer(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    buffer: JByteBuffer,
    vertex_count: jint,
) -> jint {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let ptr = model.get_bone_weights_ptr();
        if ptr.is_null() {
            return 0;
        }

        let dst = match env.get_direct_buffer_address(&buffer) {
            Ok(p) => p,
            Err(_) => return 0,
        };
        let byte_size = (vertex_count as usize) * 16; // 4 float * 4 bytes
        let capacity = env.get_direct_buffer_capacity(&buffer).unwrap_or(0);
        if byte_size > capacity {
            log::error!(
                "CopyBoneWeightsToBuffer: 需要 {} 字节, 容量 {}",
                byte_size,
                capacity
            );
            return 0;
        }
        unsafe {
            let src = ptr as *const u8;
            ptr::copy_nonoverlapping(src, dst, byte_size);
        }
        return vertex_count;
    }
    0
}

/// 获取原始顶点位置数据指针（未蒙皮，用于 GPU 蒙皮）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetOriginalPositions(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let ptr = model.get_original_positions_ptr();
        if ptr.is_null() {
            return 0;
        }
        return ptr as jlong;
    }
    0
}

/// 复制原始顶点位置到 ByteBuffer（线程安全）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopyOriginalPositionsToBuffer(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    buffer: JByteBuffer,
    vertex_count: jint,
) -> jint {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let ptr = model.get_original_positions_ptr();
        if ptr.is_null() {
            return 0;
        }

        let dst = match env.get_direct_buffer_address(&buffer) {
            Ok(p) => p,
            Err(_) => return 0,
        };
        let byte_size = (vertex_count as usize) * 12; // 3 float * 4 bytes
        let capacity = env.get_direct_buffer_capacity(&buffer).unwrap_or(0);
        if byte_size > capacity {
            log::error!(
                "CopyOriginalPositionsToBuffer: 需要 {} 字节, 容量 {}",
                byte_size,
                capacity
            );
            return 0;
        }
        unsafe {
            let src = ptr as *const u8;
            ptr::copy_nonoverlapping(src, dst, byte_size);
        }
        return vertex_count;
    }
    0
}

/// 获取原始法线数据指针（未蒙皮，用于 GPU 蒙皮）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetOriginalNormals(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let ptr = model.get_original_normals_ptr();
        if ptr.is_null() {
            return 0;
        }
        return ptr as jlong;
    }
    0
}

/// 复制原始法线到 ByteBuffer（线程安全）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopyOriginalNormalsToBuffer(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    buffer: JByteBuffer,
    vertex_count: jint,
) -> jint {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let ptr = model.get_original_normals_ptr();
        if ptr.is_null() {
            return 0;
        }

        let dst = match env.get_direct_buffer_address(&buffer) {
            Ok(p) => p,
            Err(_) => return 0,
        };
        let byte_size = (vertex_count as usize) * 12; // 3 float * 4 bytes
        let capacity = env.get_direct_buffer_capacity(&buffer).unwrap_or(0);
        if byte_size > capacity {
            log::error!(
                "CopyOriginalNormalsToBuffer: 需要 {} 字节, 容量 {}",
                byte_size,
                capacity
            );
            return 0;
        }
        unsafe {
            let src = ptr as *const u8;
            ptr::copy_nonoverlapping(src, dst, byte_size);
        }
        return vertex_count;
    }
    0
}

/// 获取 GPU 蒙皮调试信息（返回 JSON 字符串）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetGpuSkinningDebugInfo<'a>(
    env: JNIEnv<'a>,
    _class: JClass,
    model: jlong,
) -> jstring {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();

        let vertex_count = model.vertices.len();
        let bone_count = model.bone_manager.bone_count();
        let bone_indices = model.get_bone_indices();
        let bone_weights = model.get_bone_weights();

        // 统计信息
        let mut max_bone_idx = -1i32;
        let mut invalid_idx_count = 0usize;
        let mut zero_weight_count = 0usize;
        let mut bdef1_count = 0usize;
        let mut bdef2_count = 0usize;
        let mut bdef4_count = 0usize;

        for i in 0..vertex_count {
            let base = i * 4;
            let mut total_weight = 0.0f32;
            let mut valid_bones = 0;
            let mut used_slots = 0;

            for j in 0..4 {
                let idx = bone_indices[base + j];
                let weight = bone_weights[base + j];

                if idx > max_bone_idx {
                    max_bone_idx = idx;
                }
                if idx >= 0 {
                    used_slots += 1;
                    if idx < bone_count as i32 {
                        valid_bones += 1;
                        total_weight += weight;
                    } else {
                        invalid_idx_count += 1;
                    }
                }
            }

            if valid_bones > 0 && total_weight < 0.001 {
                zero_weight_count += 1;
            }

            // 统计权重类型
            match used_slots {
                1 => bdef1_count += 1,
                2 => bdef2_count += 1,
                _ => bdef4_count += 1,
            }
        }

        // 物理信息
        let physics_enabled = model.is_physics_enabled();
        let dynamic_bones = model.get_dynamic_bone_count();

        let info = format!(
            "顶点:{}, 骨骼:{}, 最大索引:{}, 无效索引:{}, 零权重:{}, BDEF1:{}, BDEF2:{}, BDEF4+:{}, 物理:{}, 动态骨骼:{}",
            vertex_count, bone_count, max_bone_idx, invalid_idx_count, zero_weight_count,
            bdef1_count, bdef2_count, bdef4_count, physics_enabled, dynamic_bones
        );

        if let Ok(s) = env.new_string(&info) {
            return s.into_raw();
        }
    }

    ptr::null_mut()
}

/// 仅更新动画（不执行 CPU 蒙皮，用于 GPU 蒙皮模式）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_UpdateAnimationOnly(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    delta_time: jfloat,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.tick_animation_no_skinning(delta_time);
    }
}

/// 初始化 GPU 蒙皮数据
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_InitGpuSkinningData(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.init_gpu_skinning_data();
    }
}

// ============================================================================
// GPU Morph 相关函数
// ============================================================================

/// 初始化 GPU Morph 数据
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_InitGpuMorphData(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.init_gpu_morph_data();
    }
}

/// 获取顶点 Morph 数量
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetVertexMorphCount(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jint {
    let models = MODELS.read().unwrap();
    models
        .get(&model)
        .map(|m| m.lock().unwrap().get_vertex_morph_count() as jint)
        .unwrap_or(0)
}

/// 获取 GPU Morph 偏移数据指针
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetGpuMorphOffsets(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        return model.get_gpu_morph_offsets_ptr() as jlong;
    }
    0
}

/// 获取 GPU Morph 偏移数据大小（字节）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetGpuMorphOffsetsSize(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    models
        .get(&model)
        .map(|m| m.lock().unwrap().get_gpu_morph_offsets_size() as jlong)
        .unwrap_or(0)
}

/// 获取 GPU Morph 权重数据指针
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetGpuMorphWeights(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        return model.get_gpu_morph_weights_ptr() as jlong;
    }
    0
}

/// 同步 GPU Morph 权重（从 MorphManager 更新到 GPU 缓冲区）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SyncGpuMorphWeights(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.sync_gpu_morph_weights();
    }
}

/// 复制 GPU Morph 偏移数据到 ByteBuffer
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopyGpuMorphOffsetsToBuffer(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    buffer: JByteBuffer,
) -> jlong {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let size = model.get_gpu_morph_offsets_size();
        if size == 0 {
            return 0;
        }

        let dst = match env.get_direct_buffer_address(&buffer) {
            Ok(p) => p,
            Err(_) => return 0,
        };
        let capacity = env.get_direct_buffer_capacity(&buffer).unwrap_or(0);
        if size > capacity {
            log::error!(
                "CopyGpuMorphOffsetsToBuffer: 需要 {} 字节, 容量 {}",
                size,
                capacity
            );
            return 0;
        }
        unsafe {
            let src = model.get_gpu_morph_offsets_ptr() as *const u8;
            ptr::copy_nonoverlapping(src, dst, size);
        }
        return size as jlong;
    }
    0
}

/// 复制 GPU Morph 权重数据到 ByteBuffer
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopyGpuMorphWeightsToBuffer(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    buffer: JByteBuffer,
) -> jint {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let morph_count = model.get_vertex_morph_count();
        if morph_count == 0 {
            return 0;
        }

        let byte_size = morph_count * 4; // float = 4 bytes
        let dst = match env.get_direct_buffer_address(&buffer) {
            Ok(p) => p,
            Err(_) => return 0,
        };
        let capacity = env.get_direct_buffer_capacity(&buffer).unwrap_or(0);
        if byte_size > capacity {
            log::error!(
                "CopyGpuMorphWeightsToBuffer: 需要 {} 字节, 容量 {}",
                byte_size,
                capacity
            );
            return 0;
        }
        unsafe {
            let src = model.get_gpu_morph_weights_ptr() as *const u8;
            ptr::copy_nonoverlapping(src, dst, byte_size);
        }
        return morph_count as jint;
    }
    0
}

/// 获取 GPU Morph 是否已初始化
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_IsGpuMorphInitialized(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jboolean {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        if model.is_gpu_morph_initialized() {
            return 1;
        }
    }
    0
}

// ============================================================================
// PZ 统一 GPU 蒙皮 + CSR 稀疏 Morph 接口（支持 PMX / VRM / VRC 多 Skin + 逆转置法线矩阵）
// ============================================================================

/// 返回元数据：[vertexCount, paletteSlotCount, gpuMorphCount, posDeltaCount, normDeltaCount, uvDeltaCount, flags]
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetPZGpuSkinMeta(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    out: JIntArray,
) -> jboolean {
    let models = MODELS.read().unwrap();
    let Some(model_arc) = models.get(&model) else {
        return 0;
    };
    let mut model = model_arc.lock().unwrap();
    let cache = model.ensure_gpu_skin_cache();
    let meta = [
        cache.vertex_count as jint,
        cache.palette_slot_count() as jint,
        cache.gpu_morph_count() as jint,
        cache.pos_morph.delta_count() as jint,
        cache.norm_morph.delta_count() as jint,
        cache.uv_morph.delta_count() as jint,
        cache.flags as jint,
    ];
    if env.set_int_array_region(&out, 0, &meta).is_ok() {
        1
    } else {
        0
    }
}

/// 一次性复制静态 GPU 蒙皮顶点缓冲（已 X 镜像）：basePos, baseNorm, baseUv, slots(ivec4), weights(vec4)
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopyPZGpuSkinStaticBuffers(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    base_pos: JByteBuffer,
    base_norm: JByteBuffer,
    base_uv: JByteBuffer,
    slots: JByteBuffer,
    weights: JByteBuffer,
) -> jint {
    let models = MODELS.read().unwrap();
    let Some(model_arc) = models.get(&model) else {
        return 0;
    };
    let mut model = model_arc.lock().unwrap();
    let cache = model.ensure_gpu_skin_cache();
    let v = cache.vertex_count;
    if v == 0 {
        return 0;
    }

    unsafe fn copy_slice<T>(env: &JNIEnv, buf: &JByteBuffer, src: &[T]) -> bool {
        let bytes = std::mem::size_of_val(src);
        let Ok(dst) = env.get_direct_buffer_address(buf) else {
            return false;
        };
        let Ok(cap) = env.get_direct_buffer_capacity(buf) else {
            return false;
        };
        if cap < bytes {
            return false;
        }
        ptr::copy_nonoverlapping(src.as_ptr() as *const u8, dst, bytes);
        true
    }

    unsafe {
        if !copy_slice(&env, &base_pos, &cache.base_positions)
            || !copy_slice(&env, &base_norm, &cache.base_normals)
            || !copy_slice(&env, &base_uv, &cache.base_uvs)
            || !copy_slice(&env, &slots, &cache.vertex_slots)
            || !copy_slice(&env, &weights, &cache.vertex_weights)
        {
            return 0;
        }
    }
    v as jint
}

/// 复制 CSR 稀疏 Morph 缓冲：channel 0=pos, 1=norm, 2=uv
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopyPZGpuMorphCsrBuffers(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    channel: jint,
    ranges: JByteBuffer,
    ids: JByteBuffer,
    deltas: JByteBuffer,
) -> jint {
    let models = MODELS.read().unwrap();
    let Some(model_arc) = models.get(&model) else {
        return 0;
    };
    let mut model = model_arc.lock().unwrap();
    let cache = model.ensure_gpu_skin_cache();
    let table = match channel {
        0 => &cache.pos_morph,
        1 => &cache.norm_morph,
        2 => &cache.uv_morph,
        _ => return 0,
    };
    let count = table.delta_count();
    if count == 0 {
        return 0;
    }
    unsafe fn copy_slice<T>(env: &JNIEnv, buf: &JByteBuffer, src: &[T]) -> bool {
        let bytes = std::mem::size_of_val(src);
        let Ok(dst) = env.get_direct_buffer_address(buf) else {
            return false;
        };
        let Ok(cap) = env.get_direct_buffer_capacity(buf) else {
            return false;
        };
        if cap < bytes {
            return false;
        }
        ptr::copy_nonoverlapping(src.as_ptr() as *const u8, dst, bytes);
        true
    }
    unsafe {
        if !copy_slice(&env, &ranges, &table.ranges)
            || !copy_slice(&env, &ids, &table.ids)
            || !copy_slice(&env, &deltas, &table.deltas)
        {
            return 0;
        }
    }
    count as jint
}

/// 导出当帧 X 镜像统一调色板（每槽 96 字节：3x4 位置 + 3x3 逆转置法线）及可选保守包围盒
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopyPZGpuSkinPalette(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    camera_uncollapsed: jboolean,
    palette_out: JByteBuffer,
    bounds_out: JFloatArray,
) -> jint {
    let models = MODELS.read().unwrap();
    let Some(model_arc) = models.get(&model) else {
        return 0;
    };
    let mut model = model_arc.lock().unwrap();
    let cache = model.ensure_gpu_skin_cache();
    let slots = cache.palette_slot_count();
    let needed_bytes = slots * crate::model::gpu_skin::GPU_PALETTE_BYTES_PER_SLOT;
    if slots == 0 {
        return 0;
    }
    let Ok(dst) = env.get_direct_buffer_address(&palette_out) else {
        return 0;
    };
    let Ok(cap) = env.get_direct_buffer_capacity(&palette_out) else {
        return 0;
    };
    if cap < needed_bytes {
        return 0;
    }
    let want_bounds = !bounds_out.is_null();
    let mut bounds = [0.0f32; 6];
    let slice = unsafe {
        std::slice::from_raw_parts_mut(
            dst as *mut f32,
            slots * crate::model::gpu_skin::GPU_PALETTE_FLOATS_PER_SLOT,
        )
    };
    let written = model.copy_pz_gpu_skin_palette(
        camera_uncollapsed != 0,
        slice,
        if want_bounds { Some(&mut bounds) } else { None },
    );
    if written > 0 && want_bounds {
        let _ = env.set_float_array_region(&bounds_out, 0, &bounds);
    }
    written as jint
}

/// 导出当帧紧凑 GPU Morph 有效权重
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopyPZGpuMorphWeights(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    weights_out: JByteBuffer,
) -> jint {
    let models = MODELS.read().unwrap();
    let Some(model_arc) = models.get(&model) else {
        return 0;
    };
    let mut model = model_arc.lock().unwrap();
    let cache = model.ensure_gpu_skin_cache();
    let count = cache.gpu_morph_count();
    if count == 0 {
        return 0;
    }
    let needed_bytes = count * 4;
    let Ok(dst) = env.get_direct_buffer_address(&weights_out) else {
        return 0;
    };
    let Ok(cap) = env.get_direct_buffer_capacity(&weights_out) else {
        return 0;
    };
    if cap < needed_bytes {
        return 0;
    }
    let slice = unsafe { std::slice::from_raw_parts_mut(dst as *mut f32, count) };
    model.copy_pz_gpu_morph_weights(slice) as jint
}

// ============================================================================
// VPD 表情预设相关函数
// ============================================================================

/// 加载 VPD 表情预设并应用到模型
///
/// VPD 文件可以同时包含骨骼姿势（Bone）和表情权重（Morph）数据，此函数会同时应用两者。
///
/// 返回值编码: 高16位为骨骼匹配数，低16位为 Morph 匹配数
/// - 成功: (bone_count << 16) | morph_count
/// - -1: 文件加载失败
/// - -2: 模型不存在
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_ApplyVpdMorph(
    mut env: JNIEnv,
    _class: JClass,
    model: jlong,
    filename: JString,
) -> jint {
    use crate::animation::VpdFile;

    let filename_str: String = match env.get_string(&filename) {
        Ok(s) => s.into(),
        Err(_) => return -1,
    };

    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();

        match VpdFile::load(&filename_str) {
            Ok(vpd) => {
                let mut morph_count = 0i32;
                let mut bone_count = 0i32;

                // 1. 应用 Morph 表情
                for morph_data in &vpd.morphs {
                    if let Some(idx) = model.morph_manager.find_morph_by_name(&morph_data.name) {
                        model.morph_manager.set_morph_weight(idx, morph_data.weight);
                        morph_count += 1;
                    }
                }

                // 2. 设置 VPD 骨骼姿势覆盖（会在每帧动画评估后自动应用）
                model.clear_vpd_bone_overrides();
                for bone_data in &vpd.bones {
                    if let Some(idx) = model.bone_manager.find_bone_by_name(&bone_data.name) {
                        model.set_vpd_bone_override(idx, bone_data.translation, bone_data.rotation);
                        bone_count += 1;
                    }
                }

                // 同步到 GPU 缓冲区（用于 GPU 蒙皮模式）
                model.sync_gpu_morph_weights();

                // 返回编码值: 高16位骨骼数，低16位 Morph 数
                return ((bone_count & 0xFFFF) << 16) | (morph_count & 0xFFFF);
            }
            Err(_) => {
                return -1;
            }
        }
    }
    -2
}

/// 重置所有 Morph 权重和 VPD 骨骼姿势覆盖
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_ResetAllMorphs(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.morph_manager.reset_all_weights();
        model.clear_vpd_bone_overrides();
        model.sync_gpu_morph_weights();
    }
}

/// 设置单个 Morph 权重（通过名称）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetMorphWeightByName(
    mut env: JNIEnv,
    _class: JClass,
    model: jlong,
    morph_name: JString,
    weight: jfloat,
) -> jboolean {
    let name_str: String = match env.get_string(&morph_name) {
        Ok(s) => s.into(),
        Err(_) => return 0,
    };

    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        if let Some(idx) = model.morph_manager.find_morph_by_name(&name_str) {
            model.morph_manager.set_morph_weight(idx, weight);
            model.sync_gpu_morph_weights();
            return 1;
        }
    }
    0
}

/// 获取 Morph 数量
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMorphCount(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        return model.morph_manager.morph_count() as jlong;
    }
    0
}

/// 获取 Morph 名称（通过索引）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMorphName(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    index: jint,
) -> jstring {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        if let Some(morph) = model.morph_manager.get_morph(index as usize) {
            if let Ok(s) = env.new_string(&morph.name) {
                return s.into_raw();
            }
        }
    }
    env.new_string("")
        .map(|s| s.into_raw())
        .unwrap_or(ptr::null_mut())
}

/// 获取 Morph 权重（通过索引）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMorphWeight(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    index: jint,
) -> jfloat {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        if let Some(morph) = model.morph_manager.get_morph(index as usize) {
            return morph.weight;
        }
    }
    0.0
}

/// 设置 Morph 权重（通过索引）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetMorphWeight(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    index: jint,
    weight: jfloat,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.morph_manager.set_morph_weight(index as usize, weight);
    }
}

// ====================================================================
// GPU UV Morph 相关函数
// ====================================================================

/// 初始化 GPU UV Morph 数据
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_InitGpuUvMorphData(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.init_gpu_uv_morph_data();
    }
}

/// 获取 UV Morph 数量
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetUvMorphCount(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jint {
    let models = MODELS.read().unwrap();
    models
        .get(&model)
        .map(|m| m.lock().unwrap().get_uv_morph_count() as jint)
        .unwrap_or(0)
}

/// 获取 GPU UV Morph 偏移数据大小（字节）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetGpuUvMorphOffsetsSize(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    models
        .get(&model)
        .map(|m| m.lock().unwrap().get_gpu_uv_morph_offsets_size() as jlong)
        .unwrap_or(0)
}

/// 复制 GPU UV Morph 偏移数据到 ByteBuffer
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopyGpuUvMorphOffsetsToBuffer(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    buffer: JByteBuffer,
) -> jlong {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let size = model.get_gpu_uv_morph_offsets_size();
        if size == 0 {
            return 0;
        }

        let dst = match env.get_direct_buffer_address(&buffer) {
            Ok(p) => p,
            Err(_) => return 0,
        };
        let capacity = env.get_direct_buffer_capacity(&buffer).unwrap_or(0);
        if size > capacity {
            log::error!(
                "CopyGpuUvMorphOffsetsToBuffer: 需要 {} 字节, 容量 {}",
                size,
                capacity
            );
            return 0;
        }
        unsafe {
            let src = model.get_gpu_uv_morph_offsets_ptr() as *const u8;
            ptr::copy_nonoverlapping(src, dst, size);
        }
        return size as jlong;
    }
    0
}

/// 复制 GPU UV Morph 权重数据到 ByteBuffer
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopyGpuUvMorphWeightsToBuffer(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    buffer: JByteBuffer,
) -> jint {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let morph_count = model.get_uv_morph_count();
        if morph_count == 0 {
            return 0;
        }

        let byte_size = morph_count * 4;
        let dst = match env.get_direct_buffer_address(&buffer) {
            Ok(p) => p,
            Err(_) => return 0,
        };
        let capacity = env.get_direct_buffer_capacity(&buffer).unwrap_or(0);
        if byte_size > capacity {
            log::error!(
                "CopyGpuUvMorphWeightsToBuffer: 需要 {} 字节, 容量 {}",
                byte_size,
                capacity
            );
            return 0;
        }
        unsafe {
            let src = model.get_gpu_uv_morph_weights_ptr() as *const u8;
            ptr::copy_nonoverlapping(src, dst, byte_size);
        }
        return morph_count as jint;
    }
    0
}

// ====================================================================
// 材质 Morph 结果相关函数
// ====================================================================

/// 获取材质 Morph 结果数量
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetMaterialMorphResultCount(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jint {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        return model.get_material_morph_result_count() as jint;
    }
    0
}

/// 复制材质 Morph 结果到 ByteBuffer
/// 每个材质 56 个 float:
/// mul[diffuse(4) + specular(3) + specular_strength(1) + ambient(3) +
///     edge_color(4) + edge_size(1) + texture_tint(4) + environment_tint(4) + toon_tint(4)] = 28
/// + add[同上布局] = 28
/// 渲染时：final = base * mul + add
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopyMaterialMorphResultsToBuffer(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    buffer: JByteBuffer,
) -> jint {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        let result_count = model.get_material_morph_result_count();
        let flat = model.get_material_morph_results_flat();
        if flat.is_empty() {
            return 0;
        }

        let byte_size = flat.len() * 4;
        let dst = match env.get_direct_buffer_address(&buffer) {
            Ok(p) => p,
            Err(_) => return 0,
        };
        let capacity = env.get_direct_buffer_capacity(&buffer).unwrap_or(0);
        if byte_size > capacity {
            log::error!(
                "CopyMaterialMorphResultsToBuffer: 需要 {} 字节, 容量 {}",
                byte_size,
                capacity
            );
            return 0;
        }
        unsafe {
            let src = flat.as_ptr() as *const u8;
            ptr::copy_nonoverlapping(src, dst, byte_size);
        }
        return result_count as jint;
    }
    0
}

// ==================== 物理配置相关 ====================

/// 设置全局物理配置（Bullet3，实时调整）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetPhysicsConfig(
    _env: JNIEnv,
    _class: JClass,
    enabled: jboolean,
    gravity_y: jfloat,
    physics_fps: jfloat,
    max_substep_count: jint,
    inertia_strength: jfloat,
    max_linear_velocity: jfloat,
    max_angular_velocity: jfloat,
    joints_enabled: jboolean,
    kinematic_filter: jboolean,
    debug_log: jboolean,
) {
    use crate::physics::config::{set_config, PhysicsConfig};

    let config = PhysicsConfig {
        enabled: enabled != 0,
        gravity_y,
        physics_fps,
        max_substep_count: max_substep_count as i32,
        inertia_strength,
        max_linear_velocity,
        max_angular_velocity,
        joints_enabled: joints_enabled != 0,
        kinematic_filter: kinematic_filter != 0,
        debug_log: debug_log != 0,
    };

    set_config(config);

    if debug_log != 0 {
        log::info!(
            "[Bullet3 物理配置] 重力={}, FPS={}, 惯性={}",
            gravity_y,
            physics_fps,
            inertia_strength
        );
    }
}

// ========== 第一人称模式相关 ==========

/// 设置第一人称模式（启用时自动隐藏头部子网格，禁用时恢复）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetFirstPersonMode(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    enabled: jboolean,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.set_first_person_mode(enabled != 0);
    }
}

/// PZ first-person render policy, independent of material masks and camera override.
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetFirstPersonPresentation(
    _env: JNIEnv, _class: JClass, model: jlong, active: jboolean, hide_head: jboolean,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        model_arc.lock().unwrap().set_first_person_presentation(active != 0, hide_head != 0);
    }
}

/// Match the camera orientation in model space while retaining the animated body pose.
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetFirstPersonHeadTarget(
    _env: JNIEnv, _class: JClass, model: jlong, hide_head: jboolean, neck_pitch: jfloat,
    bind_yaw: jfloat, x: jfloat, y: jfloat, z: jfloat, w: jfloat,
) {
    let target = glam::Quat::from_xyzw(x, y, z, w);
    if !target.is_finite() || target.length_squared() < 1e-6 || !neck_pitch.is_finite() || !bind_yaw.is_finite() {
        return;
    }
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        model_arc.lock().unwrap().set_first_person_head_target(hide_head != 0, neck_pitch, bind_yaw, target);
    }
}

/// 获取第一人称模式是否启用
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_IsFirstPersonMode(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jboolean {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        if model.is_first_person_enabled() {
            1
        } else {
            0
        }
    } else {
        0
    }
}

/// 获取头部骨骼的静态 Y 坐标（模型局部空间，用于相机高度计算）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetHeadBonePositionY(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jfloat {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.get_head_bone_rest_position_y()
    } else {
        0.0
    }
}

/// 获取眼睛骨骼的当前动画位置（模型局部空间）
/// 每帧调用，返回经过动画/物理更新后的实时 [x, y, z]
/// 如果传入的 out 数组长度 < 3 则不写入
#[no_mangle]
#[allow(unused_mut)]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetEyeBonePosition(
    mut env: JNIEnv,
    _class: JClass,
    model: jlong,
    out: jni::objects::JFloatArray,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        let pos = model.get_eye_bone_animated_position();
        let buf: [f32; 3] = [pos.x, pos.y, pos.z];
        let _ = env.set_float_array_region(&out, 0, &buf);
    }
}

/// 获取左右眼骨骼尾部的中点。尾部优先使用 PMX 骨骼的第一个子骨骼，
/// 没有子骨骼时沿眼骨骼到模型中心的方向给出一个短的稳定回退。
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetEyeBoneTailMidpoint(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    out: jni::objects::JFloatArray,
) {
    let models = MODELS.read().unwrap();
    let Some(model_arc) = models.get(&model) else { return; };
    let model = model_arc.lock().unwrap();
    let sum = model.camera_eye_tail_midpoint();
    let buf = [sum.x, sum.y, sum.z];
    let _ = env.set_float_array_region(&out, 0, &buf);
}

// ============================================================================
// 批量子网格元数据（G3 优化）
// ============================================================================

/// 批量获取所有子网格的渲染元数据，消除 Java 侧逐子网格 JNI 调用
/// 每子网格 20 字节：materialID(i32) + beginIndex(i32) + vertexCount(i32) + alpha(f32) + isVisible(u8) + bothFace(u8) + pad(2)
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_BatchGetSubMeshData(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    buffer: JByteBuffer,
) -> jint {
    let out_ptr = match env.get_direct_buffer_address(&buffer) {
        Ok(p) => p,
        Err(_) => return 0,
    };
    let out_cap = match env.get_direct_buffer_capacity(&buffer) {
        Ok(c) => c,
        Err(_) => return 0,
    };
    let output = unsafe { std::slice::from_raw_parts_mut(out_ptr, out_cap) };

    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        model.batch_get_sub_mesh_data(output) as jint
    } else {
        0
    }
}

// ============================================================================
// 公共 API 相关
// ============================================================================

/// 获取所有骨骼名称（JSON 数组格式）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetBoneNames(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jstring {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let bone_count = model.bone_manager.bone_count();
        let mut names = Vec::with_capacity(bone_count);
        for i in 0..bone_count {
            if let Some(bone) = model.bone_manager.get_bone(i) {
                names.push(format!("\"{}\"", bone.name.replace('"', "\\\"")));
            }
        }
        let json = format!("[{}]", names.join(","));
        if let Ok(s) = env.new_string(&json) {
            return s.into_raw();
        }
    }
    env.new_string("[]")
        .map(|s| s.into_raw())
        .unwrap_or(ptr::null_mut())
}

/// 获取 PMX 静态骨骼元数据（JSON 数组格式）。
/// 这些数据只用于建立 PZ -> PMX 映射，不包含每帧姿态。
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetBoneMetadata(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jstring {
    fn escape(value: &str) -> String {
        value
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n")
            .replace('\r', "\\r")
            .replace('\t', "\\t")
    }

    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let mut entries = Vec::with_capacity(model.bone_manager.bone_count());
        for index in 0..model.bone_manager.bone_count() {
            if let Some(bone) = model.bone_manager.get_bone(index) {
                let p = bone.initial_position;
                let s = bone.body_shift;
                entries.push(format!(
                    "{{\"index\":{},\"name\":\"{}\",\"parent\":{},\"initial_position\":[{},{},{}],\"body_shift\":[{},{},{}]}}",
                    index,
                    escape(&bone.name),
                    bone.parent_index,
                    p.x, p.y, p.z,
                    s.x, s.y, s.z,
                ));
            }
        }
        if let Ok(value) = env.new_string(format!("[{}]", entries.join(","))) {
            return value.into_raw();
        }
    }
    env.new_string("[]")
        .map(|value| value.into_raw())
        .unwrap_or(ptr::null_mut())
}

/// 替换每帧外部骨骼加算旋转。quaternions 的布局为 [qx, qy, qz, qw]。
/// 空数组会清除上一帧的加算姿态，避免旋转跨帧累积。
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetBoneAdditiveRotationBatch(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    bone_indices: JIntArray,
    quaternions: JFloatArray,
) -> jint {
    let index_len = env.get_array_length(&bone_indices).unwrap_or(0).max(0) as usize;
    let quaternion_len = env.get_array_length(&quaternions).unwrap_or(0).max(0) as usize;
    let count = index_len.min(quaternion_len / ADDITIVE_ROTATION_STRIDE);

    let mut indices = vec![0i32; count];
    let mut values = vec![0.0f32; count * ADDITIVE_ROTATION_STRIDE];
    if count > 0 {
        if env.get_int_array_region(&bone_indices, 0, &mut indices).is_err()
            || env.get_float_array_region(&quaternions, 0, &mut values).is_err()
        {
            return 0;
        }
    }

    let models = MODELS.read().unwrap();
    let Some(model_arc) = models.get(&model) else {
        return -1;
    };
    let mut model = model_arc.lock().unwrap();
    let bone_count = model.bone_manager.bone_count();
    let mut rotations = std::collections::HashMap::with_capacity(count);
    for (index, &bone_index) in indices.iter().enumerate() {
        if bone_index < 0 || bone_index as usize >= bone_count {
            continue;
        }
        let offset = index * ADDITIVE_ROTATION_STRIDE;
        let Some(rotation) = make_additive_rotation(
            values[offset],
            values[offset + 1],
            values[offset + 2],
            values[offset + 3],
        ) else {
            continue;
        };
        rotations.insert(bone_index as usize, rotation);
    }
    let applied = rotations.len() as jint;
    model.replace_additive_bone_rotations(rotations);
    applied
}

/// 清除每帧外部骨骼加算旋转。
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_ClearBoneAdditiveRotations(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut model = model_arc.lock().unwrap();
        model.clear_additive_bone_rotations();
    }
}

/// 替换每帧外部骨骼完整 QPS 加算。
/// transforms 的布局为 [tx,ty,tz,qx,qy,qz,qw,sx,sy,sz]。
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetBoneAdditiveTransformBatch(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    bone_indices: JIntArray,
    transforms: JFloatArray,
) -> jint {
    let index_len = env.get_array_length(&bone_indices).unwrap_or(0).max(0) as usize;
    let transform_len = env.get_array_length(&transforms).unwrap_or(0).max(0) as usize;
    let count = index_len.min(transform_len / ADDITIVE_TRANSFORM_STRIDE);
    let mut indices = vec![0i32; count];
    let mut values = vec![0.0f32; count * ADDITIVE_TRANSFORM_STRIDE];
    if count > 0 {
        if env.get_int_array_region(&bone_indices, 0, &mut indices).is_err()
            || env.get_float_array_region(&transforms, 0, &mut values).is_err()
        {
            return 0;
        }
    }
    let models = MODELS.read().unwrap();
    let Some(model_arc) = models.get(&model) else { return -1; };
    let mut model = model_arc.lock().unwrap();
    let bone_count = model.bone_manager.bone_count();
    let mut result = std::collections::HashMap::with_capacity(count);
    for (i, &bone_index) in indices.iter().enumerate() {
        if bone_index < 0 || bone_index as usize >= bone_count { continue; }
        let off = i * ADDITIVE_TRANSFORM_STRIDE;
        // Keep this complete-transform path consistent with VMD/VPD and the
        // rotational JNI path: Java values are MMD/Blender coordinates,
        // whereas BoneLink operates in the native Z-reflected frame.
        let rotation = glam::Quat::from_xyzw(
            values[off + 3], values[off + 4], -values[off + 5], -values[off + 6]);
        let translation = glam::Vec3::new(
            values[off], values[off + 1], -values[off + 2]);
        let scale = glam::Vec3::new(values[off + 7], values[off + 8], values[off + 9]);
        if !rotation.is_finite() || rotation.length_squared() <= 1.0e-8
            || !scale.is_finite() || scale.min_element() <= 1.0e-6 { continue; }
        result.insert(
            bone_index as usize,
            (translation,
             rotation.normalize(), scale));
    }
    let applied = result.len() as jint;
    model.replace_additive_bone_transforms(result);
    applied
}

#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_ClearBoneAdditiveTransforms(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        model_arc.lock().unwrap().clear_additive_bone_transforms();
    }
}

/// Replace grant exclusions for externally baked retarget transforms.
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetBoneAdditiveGrantExclusions(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    bone_indices: JIntArray,
) {
    let count = env.get_array_length(&bone_indices).unwrap_or(0).max(0) as usize;
    let mut indices = vec![0i32; count];
    if env.get_int_array_region(&bone_indices, 0, &mut indices).is_err() { return; }
    let models = MODELS.read().unwrap();
    let Some(model_arc) = models.get(&model) else { return; };
    let mut model = model_arc.lock().unwrap();
    let bone_count = model.bone_manager.bone_count();
    model.replace_additive_grant_exclusions(indices.into_iter()
        .filter(|i| *i >= 0 && (*i as usize) < bone_count)
        .map(|i| i as usize).collect());
}

/// 复制所有骨骼的实时世界位置到 ByteBuffer
/// 每个骨骼 3 个 float (x, y, z)，共 boneCount * 12 字节
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopyBonePositionsToBuffer(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    buffer: JByteBuffer,
) -> jint {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let bone_count = model.bone_manager.bone_count();
        if bone_count == 0 {
            return 0;
        }

        let byte_size = bone_count * 12; // 3 floats * 4 bytes
        let dst = match env.get_direct_buffer_address(&buffer) {
            Ok(p) => p,
            Err(_) => return 0,
        };
        let capacity = env.get_direct_buffer_capacity(&buffer).unwrap_or(0);
        if byte_size > capacity {
            log::error!(
                "CopyBonePositionsToBuffer: 需要 {} 字节, 容量 {}",
                byte_size,
                capacity
            );
            return 0;
        }

        // 逐骨骼写入位置
        let dst_floats = unsafe { std::slice::from_raw_parts_mut(dst as *mut f32, bone_count * 3) };
        for i in 0..bone_count {
            if let Some(bone) = model.bone_manager.get_bone(i) {
                let pos = bone.position();
                dst_floats[i * 3] = pos.x;
                dst_floats[i * 3 + 1] = pos.y;
                dst_floats[i * 3 + 2] = pos.z;
            }
        }
        return bone_count as jint;
    }
    0
}

/// 复制实时 UV 数据到 ByteBuffer（经过 UV Morph 变形后）
/// 每个顶点 2 个 float (u, v)，共 vertexCount * 8 字节
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CopyRealtimeUVsToBuffer(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    buffer: JByteBuffer,
) -> jint {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let model = model_arc.lock().unwrap();
        let uv_raw = &model.update_uvs_raw;
        if uv_raw.is_empty() {
            return 0;
        }

        let vertex_count = uv_raw.len() / 2;
        let byte_size = uv_raw.len() * 4; // f32 = 4 bytes
        let dst = match env.get_direct_buffer_address(&buffer) {
            Ok(p) => p,
            Err(_) => return 0,
        };
        let capacity = env.get_direct_buffer_capacity(&buffer).unwrap_or(0);
        if byte_size > capacity {
            log::error!(
                "CopyRealtimeUVsToBuffer: 需要 {} 字节, 容量 {}",
                byte_size,
                capacity
            );
            return 0;
        }

        unsafe {
            let src = uv_raw.as_ptr() as *const u8;
            ptr::copy_nonoverlapping(src, dst, byte_size);
        }
        return vertex_count as jint;
    }
    0
}

// ============================================================================
// 内存统计
// ============================================================================

/// 获取模型在 Rust 堆上的内存占用（字节）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetModelMemoryUsage(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jlong {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let m = model_arc.lock().unwrap();
        m.memory_usage() as jlong
    } else {
        0
    }
}

// ============================================================================
// VR 联动
// ============================================================================

/// 批量设置 VR 追踪数据（3 追踪点 × 7 float = 21）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetVRTrackingData(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    tracking_data: jni::objects::JFloatArray,
) {
    let mut buf = [0.0f32; 21];
    if env
        .get_float_array_region(&tracking_data, 0, &mut buf)
        .is_err()
    {
        return;
    }
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut m = model_arc.lock().unwrap();
        m.set_vr_tracking_data(&buf);
    }
}

/// 启用/禁用 VR 模式
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_ApplyVRTrackingInput(
    env: JNIEnv,
    _class: JClass,
    model: jlong,
    tracking_data: jni::objects::JFloatArray,
) {
    let mut buf = [0.0f32; 21];
    if env
        .get_float_array_region(&tracking_data, 0, &mut buf)
        .is_err()
    {
        return;
    }

    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut m = model_arc.lock().unwrap();
        m.apply_java_vr_tracking_input_packet(&buf);
    }
}

#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetVREnabled(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    enabled: jboolean,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut m = model_arc.lock().unwrap();
        m.set_vr_enabled(enabled != 0);
    }
}

/// 设置 VR IK 参数
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetVRIKParams(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    arm_ik_strength: jfloat,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut m = model_arc.lock().unwrap();
        m.set_vr_ik_strength(arm_ik_strength);
    }
}

/// 设置 VR 手部渲染模式（0=全身, 1=仅左手, 2=仅右手）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetVRHandMode(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
    mode: jint,
) {
    let models = MODELS.read().unwrap();
    if let Some(model_arc) = models.get(&model) {
        let mut m = model_arc.lock().unwrap();
        m.set_vr_hand_mode(mode as u8);
    }
}

/// 加载 VRM 模型
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_LoadModelVRM(
    mut env: JNIEnv,
    _class: JClass,
    filename: JString,
    _dir: JString,
    _layer_count: jlong,
) -> jlong {
    let filename_str: String = match env.get_string(&filename) {
        Ok(s) => s.into(),
        Err(_) => return 0,
    };

    crate::model::load_progress::report(150, crate::model::load_progress::STAGE_LOAD_MESH, "VRM");
    match load_vrm(&filename_str) {
        Ok(model) => {
            crate::model::load_progress::report(980, crate::model::load_progress::STAGE_LOAD_MESH, "VRM");
            register_model(model)
        }
        Err(e) => {
            log::error!("Failed to load VRM: {}", e);
            0
        }
    }
}

/// 加载 FBX 模型（基于 ufbx，复用 VRM 运行时与统一 VRC-Toon 材质协议）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_LoadModelFBX(
    mut env: JNIEnv,
    _class: JClass,
    filename: JString,
    _dir: JString,
    _layer_count: jlong,
) -> jlong {
    let filename_str: String = match env.get_string(&filename) {
        Ok(s) => s.into(),
        Err(_) => return 0,
    };

    crate::model::load_progress::report(150, crate::model::load_progress::STAGE_LOAD_MESH, "FBX");
    match load_fbx(&filename_str) {
        Ok(model) => {
            crate::model::load_progress::report(980, crate::model::load_progress::STAGE_LOAD_MESH, "FBX");
            register_model(model)
        }
        Err(e) => {
            log::error!("Failed to load FBX: {}", e);
            0
        }
    }
}

/// 加载 VRChat `.unitypackage` 模型（支持 Prefab 覆盖、lilToon/Poiyomi/MToon 材质、AlphaMask 与 VRCAvatarDescriptor）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_LoadModelUnityPackage(
    mut env: JNIEnv,
    _class: JClass,
    filename: JString,
    prefab_selector: JString,
    _layer_count: jlong,
) -> jlong {
    let filename_str: String = match env.get_string(&filename) {
        Ok(s) => s.into(),
        Err(_) => return 0,
    };
    let selector_str: Option<String> = if prefab_selector.is_null() {
        None
    } else {
        env.get_string(&prefab_selector)
            .ok()
            .map(String::from)
            .filter(|s| !s.trim().is_empty())
    };

    match load_unitypackage(&filename_str, selector_str.as_deref()) {
        Ok(model) => register_model(model),
        Err(e) => {
            log::error!("Failed to load UnityPackage: {}", e);
            0
        }
    }
}

/// 枚举 `.unitypackage` 中的候选角色 Prefab（返回 JSON 数组，供 UI 选择器与诊断使用）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_ListUnityPackagePrefabs(
    mut env: JNIEnv,
    _class: JClass,
    filename: JString,
) -> jstring {
    let filename_str: String = match env.get_string(&filename) {
        Ok(s) => s.into(),
        Err(_) => return ptr::null_mut(),
    };
    if filename_str.trim().is_empty() {
        return env
            .new_string("{\"version\":1,\"prefabs\":[]}")
            .map(|s| s.into_raw())
            .unwrap_or(ptr::null_mut());
    }
    match list_unitypackage_prefabs_json(&filename_str) {
        Ok(json_str) => env
            .new_string(json_str)
            .map(|s| s.into_raw())
            .unwrap_or(ptr::null_mut()),
        Err(e) => {
            log::error!("Failed to list UnityPackage prefabs: {}", e);
            ptr::null_mut()
        }
    }
}

/// 获取模型的 VRChat Avatar 3.0 菜单/换装/表情/滑块 JSON（非 `.unitypackage` 返回空串）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetVRChatMenuJson(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jstring {
    let Some(model) = MODELS.read().unwrap().get(&handle).cloned() else {
        return env.new_string("").map(|s| s.into_raw()).unwrap_or(ptr::null_mut());
    };
    let json_str = model.lock().unwrap().vrc_menu_json.clone();
    env.new_string(json_str)
        .map(|s| s.into_raw())
        .unwrap_or(ptr::null_mut())
}

/// 批量同步 VRChat Avatar 3.0 运行时参数（驱动 FX / Modular Avatar BlendTree 骨骼姿态）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetVRChatParameters(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    names: jni::objects::JObjectArray,
    values: JFloatArray,
) {
    let Some(model) = MODELS.read().unwrap().get(&handle).cloned() else {
        return;
    };
    let Ok(name_len) = env.get_array_length(&names) else {
        return;
    };
    let Ok(val_len) = env.get_array_length(&values) else {
        return;
    };
    let count = name_len.min(val_len).max(0) as usize;
    let mut vals = vec![0.0f32; count];
    if count > 0 && env.get_float_array_region(&values, 0, &mut vals).is_err() {
        return;
    }
    let mut updates: Vec<(String, f32)> = Vec::with_capacity(count);
    for i in 0..count {
        let Ok(obj) = env.get_object_array_element(&names, i as i32) else {
            continue;
        };
        let jstr = JString::from(obj);
        if let Ok(s) = env.get_string(&jstr) {
            updates.push((s.to_string_lossy().into_owned(), vals[i]));
        };
    }
    model.lock().unwrap().set_vrc_parameters(&updates);
}

/// 触发或停止 VRChat Action Layer 动作序列（空字符串停止；graceful=true 播放退出段，false 立即打断）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetVRChatAction(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    action_id: JString,
    graceful: jboolean,
) {
    let Some(model) = MODELS.read().unwrap().get(&handle).cloned() else {
        return;
    };
    let id_str = if action_id.is_null() {
        String::new()
    } else {
        env.get_string(&action_id)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default()
    };
    model.lock().unwrap().set_vrc_action(&id_str, graceful != 0);
}

/// 锁定 VRChat Action Layer 动作的指定阶段与时间戳（秒），供假人模特时间轴拖动/定格/循环/烘焙使用
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_SetVRChatActionStageTime(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    action_id: JString,
    stage: JString,
    time_sec: jfloat,
) {
    let Some(model) = MODELS.read().unwrap().get(&handle).cloned() else {
        return;
    };
    let id_str = if action_id.is_null() {
        String::new()
    } else {
        env.get_string(&action_id)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default()
    };
    let stage_str = if stage.is_null() {
        String::new()
    } else {
        env.get_string(&stage)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default()
    };
    model
        .lock()
        .unwrap()
        .set_vrc_action_stage_time(&id_str, &stage_str, time_sec);
}

/// 查询当前模型是否正在播放 VRChat Action Layer 动作（含 Entering/Looping/Exiting）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_IsVRChatActionActive(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jboolean {
    let Some(model) = MODELS.read().unwrap().get(&handle).cloned() else {
        return 0;
    };
    if model.lock().unwrap().is_vrc_action_active() {
        1
    } else {
        0
    }
}

/// 查询模型是否为 VRM 格式
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_IsVrmModel(
    _env: JNIEnv,
    _class: JClass,
    model: jlong,
) -> jboolean {
    let models = MODELS.read().unwrap();
    if let Some(m) = models.get(&model) {
        let m = m.lock().unwrap();
        if m.is_vrm() {
            1
        } else {
            0
        }
    } else {
        0
    }
}

/// 开始追踪当前线程的本地主角色模型加载进度
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_BeginLocalModelLoad(
    _env: JNIEnv,
    _class: JClass,
) {
    crate::model::load_progress::begin_local_load();
}

/// 结束追踪当前线程的本地主角色模型加载进度
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_EndLocalModelLoad(
    _env: JNIEnv,
    _class: JClass,
) {
    crate::model::load_progress::end_local_load();
}

/// 请求取消正在进行的本地主角色模型加载
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_CancelLocalModelLoad(
    _env: JNIEnv,
    _class: JClass,
) {
    crate::model::load_progress::request_cancel();
}

/// 读取当前本地主角色模型加载进度（格式：`active|permille|stage|detail`）
#[no_mangle]
pub extern "system" fn Java_com_littlefoxtail_pzmmd_nativebridge_PzMmdNativeFunc_GetLocalModelLoadProgress(
    env: JNIEnv,
    _class: JClass,
) -> jstring {
    let snapshot = crate::model::load_progress::snapshot_pipe_string();
    env.new_string(snapshot)
        .map(|s| s.into_raw())
        .unwrap_or(ptr::null_mut())
}
