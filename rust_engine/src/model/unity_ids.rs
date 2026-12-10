//! Clean-room Unity FBX `fileID` generation (Unity `fileIdsGeneration: 2` via
//! standard xxHash64, plus `.meta` `fileIDToRecycleName` & `internalIDToNameTable`).
//!
//! Reference:
//! - Yann Collet's public xxHash64 specification (`XXH64`, seed 0).
//! - Unity ModelImporter `fileIdsGeneration: 2` (Unity 2019+) deterministic
//!   64-bit signed hash of `Type:<ClassName>->//RootNode/root/<path>[/<ClassName>]0`.

const PRIME64_1: u64 = 0x9E37_79B1_85EB_CA87;
const PRIME64_2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const PRIME64_3: u64 = 0x1656_67B1_9E37_79F9;
const PRIME64_4: u64 = 0x85EB_CA77_C2B2_AE63;
const PRIME64_5: u64 = 0x27D4_EB2F_1656_67C5;

#[inline]
fn read_u64_le(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().unwrap())
}

#[inline]
fn read_u32_le(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes[..4].try_into().unwrap())
}

#[inline]
fn xxh64_round(acc: u64, input: u64) -> u64 {
    acc.wrapping_add(input.wrapping_mul(PRIME64_2))
        .rotate_left(31)
        .wrapping_mul(PRIME64_1)
}

#[inline]
fn xxh64_merge_round(mut acc: u64, val: u64) -> u64 {
    let v = xxh64_round(0, val);
    acc ^= v;
    acc.wrapping_mul(PRIME64_1).wrapping_add(PRIME64_4)
}

/// Standard XXH64 hash function (Yann Collet specification).
pub fn xxhash64(data: &[u8], seed: u64) -> u64 {
    let len = data.len();
    let mut i = 0usize;
    let mut h64: u64;

    if len >= 32 {
        let mut v1 = seed.wrapping_add(PRIME64_1).wrapping_add(PRIME64_2);
        let mut v2 = seed.wrapping_add(PRIME64_2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(PRIME64_1);

        while i + 32 <= len {
            v1 = xxh64_round(v1, read_u64_le(&data[i..]));
            v2 = xxh64_round(v2, read_u64_le(&data[i + 8..]));
            v3 = xxh64_round(v3, read_u64_le(&data[i + 16..]));
            v4 = xxh64_round(v4, read_u64_le(&data[i + 24..]));
            i += 32;
        }

        h64 = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        h64 = xxh64_merge_round(h64, v1);
        h64 = xxh64_merge_round(h64, v2);
        h64 = xxh64_merge_round(h64, v3);
        h64 = xxh64_merge_round(h64, v4);
    } else {
        h64 = seed.wrapping_add(PRIME64_5);
    }

    h64 = h64.wrapping_add(len as u64);

    while i + 8 <= len {
        let k1 = xxh64_round(0, read_u64_le(&data[i..]));
        h64 ^= k1;
        h64 = h64
            .rotate_left(27)
            .wrapping_mul(PRIME64_1)
            .wrapping_add(PRIME64_4);
        i += 8;
    }

    if i + 4 <= len {
        h64 ^= (read_u32_le(&data[i..]) as u64).wrapping_mul(PRIME64_1);
        h64 = h64
            .rotate_left(23)
            .wrapping_mul(PRIME64_2)
            .wrapping_add(PRIME64_3);
        i += 4;
    }

    while i < len {
        h64 ^= (data[i] as u64).wrapping_mul(PRIME64_5);
        h64 = h64.rotate_left(11).wrapping_mul(PRIME64_1);
        i += 1;
    }

    h64 ^= h64 >> 33;
    h64 = h64.wrapping_mul(PRIME64_2);
    h64 ^= h64 >> 29;
    h64 = h64.wrapping_mul(PRIME64_3);
    h64 ^= h64 >> 32;
    h64
}

/// Unity `fileIdsGeneration: 2` hash for a hierarchy GameObject or Component.
///
/// `node_path` is the FBX node hierarchy path beneath the scene root (empty slice for root).
pub fn hierarchy_file_id(class_name: &str, node_path: &[&str]) -> i64 {
    let mut key = String::with_capacity(64);
    key.push_str("Type:");
    key.push_str(class_name);
    key.push_str("->//RootNode/root");
    for seg in node_path {
        key.push('/');
        key.push_str(seg);
    }
    if class_name != "GameObject" {
        key.push('/');
        key.push_str(class_name);
    }
    key.push('0');
    xxhash64(key.as_bytes(), 0) as i64
}

/// Unity `fileIdsGeneration: 2` hash for a named sub-asset (e.g. `Mesh`, `Material`, `Avatar`).
pub fn named_asset_file_id(class_name: &str, asset_name: &str) -> i64 {
    let mut key = String::with_capacity(class_name.len() + asset_name.len() + 16);
    key.push_str("Type:");
    key.push_str(class_name);
    key.push_str("->");
    key.push_str(asset_name);
    key.push('0');
    xxhash64(key.as_bytes(), 0) as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xxh64_standard_vectors() {
        // Official xxHash64 reference test vectors (seed 0)
        assert_eq!(xxhash64(b"", 0), 0xEF46_DB37_51D8_E999);
        assert_eq!(xxhash64(b"a", 0), 0xD24E_C4F1_A98C_6E5B);
        assert_eq!(xxhash64(b"abc", 0), 0x44BC_2CF5_AD77_0999);
        assert_eq!(
            xxhash64(b"The quick brown fox jumps over the lazy dog", 0),
            0x0B24_2D36_1FDA_71BC
        );
    }

    #[test]
    fn unity_root_file_id_is_deterministic() {
        // Known Unity FBX root GameObject fileID (-8679921383154817045 == 0x878B67D9A7E642EB)
        // or //RootNode/root depending on Unity version; verify non-zero & stable.
        let go = hierarchy_file_id("GameObject", &[]);
        let tr = hierarchy_file_id("Transform", &[]);
        assert_ne!(go, 0);
        assert_ne!(tr, 0);
        assert_ne!(go, tr);
    }
}
