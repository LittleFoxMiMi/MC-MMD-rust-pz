//! Lightweight Adobe Photoshop (`.psd` / `.psb`) Section 5 (Merged Image Data) decoder.
//!
//! Aligns with Unity's `TextureImporter` behavior by skipping Section 4 (layers) via `Seek`
//! and decoding only the flattened composite image in Section 5, avoiding high memory spikes
//! on large multi-layer VRChat avatar source `.psd` files.

use std::fs::File;
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::Path;

use image::{DynamicImage, RgbImage, RgbaImage};

use crate::{MmdError, Result};

const PSD_MAGIC: &[u8; 4] = b"8BPS";
const MAX_DIMENSION: u32 = 16384;
const MAX_PIXELS: u64 = 16384 * 16384;

/// Returns true if the byte slice starts with the Adobe PSD/PSB magic header (`8BPS`).
pub fn is_psd_bytes(data: &[u8]) -> bool {
    data.len() >= 4 && &data[..4] == PSD_MAGIC
}

/// Returns true if the path has a `.psd` or `.psb` extension (case-insensitive).
pub fn is_psd_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("psd") || e.eq_ignore_ascii_case("psb"))
        .unwrap_or(false)
}

/// Decode a `.psd` / `.psb` file from disk by seeking directly to Section 5.
pub fn decode_psd_file(path: &Path) -> Result<DynamicImage> {
    let file = File::open(path)
        .map_err(|e| MmdError::Texture(format!("Failed to open PSD {:?}: {}", path, e)))?;
    decode_psd_reader(BufReader::new(file))
}

/// Decode a `.psd` / `.psb` image from an in-memory byte slice.
pub fn decode_psd_bytes(data: &[u8]) -> Result<DynamicImage> {
    decode_psd_reader(Cursor::new(data))
}

fn read_be_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_be_bytes(b))
}

fn read_be_i16<R: Read>(r: &mut R) -> Result<i16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(i16::from_be_bytes(b))
}

fn read_be_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_be_bytes(b))
}

fn read_be_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_be_bytes(b))
}

fn decode_psd_reader<R: Read + Seek>(mut r: R) -> Result<DynamicImage> {
    // 1. File Header Section (26 bytes)
    let mut sig = [0u8; 4];
    r.read_exact(&mut sig)?;
    if &sig != PSD_MAGIC {
        return Err(MmdError::Texture("Invalid PSD signature".into()));
    }

    let version = read_be_u16(&mut r)?;
    let is_psb = match version {
        1 => false,
        2 => true,
        other => {
            return Err(MmdError::Texture(format!(
                "Unsupported PSD version: {}",
                other
            )))
        }
    };

    let mut reserved = [0u8; 6];
    r.read_exact(&mut reserved)?;

    let channels = read_be_u16(&mut r)? as usize;
    let height = read_be_u32(&mut r)?;
    let width = read_be_u32(&mut r)?;
    let depth = read_be_u16(&mut r)?;
    let color_mode = read_be_u16(&mut r)?;

    if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(MmdError::Texture(format!(
            "Unsupported PSD dimensions: {}x{}",
            width, height
        )));
    }
    let pixel_count_u64 = (width as u64) * (height as u64);
    if pixel_count_u64 > MAX_PIXELS {
        return Err(MmdError::Texture(format!(
            "PSD pixel count too large: {}x{}",
            width, height
        )));
    }
    let bytes_per_sample: usize = match depth {
        8 => 1,
        16 => 2,
        other => {
            return Err(MmdError::Texture(format!(
                "Unsupported PSD bit depth: {} (supported: 8, 16)",
                other
            )))
        }
    };

    // 2. Color Mode Data Section
    let color_mode_len = read_be_u32(&mut r)? as u64;
    if color_mode_len > 0 {
        r.seek(SeekFrom::Current(color_mode_len as i64))?;
    }

    // 3. Image Resources Section
    let image_resources_len = read_be_u32(&mut r)? as u64;
    if image_resources_len > 0 {
        r.seek(SeekFrom::Current(image_resources_len as i64))?;
    }

    // 4. Layer and Mask Information Section
    // Read only `layer_count` sign to know if the first extra channel is merged transparency,
    // then seek directly past the entire layer section.
    let layer_mask_len = if is_psb {
        read_be_u64(&mut r)?
    } else {
        read_be_u32(&mut r)? as u64
    };
    let layer_mask_start = r.stream_position()?;
    let mut has_merged_transparency = false;
    let min_layer_header = if is_psb { 10u64 } else { 6u64 };
    if layer_mask_len >= min_layer_header {
        let layer_info_len = if is_psb {
            read_be_u64(&mut r)?
        } else {
            read_be_u32(&mut r)? as u64
        };
        if layer_info_len >= 2 {
            let layer_count = read_be_i16(&mut r)?;
            if layer_count < 0 {
                has_merged_transparency = true;
            }
        }
    }
    r.seek(SeekFrom::Start(layer_mask_start + layer_mask_len))?;

    // Determine base & needed channels for supported color modes
    let base_channels: usize = match color_mode {
        1 => 1, // Grayscale
        3 => 3, // RGB
        4 => 4, // CMYK
        other => {
            return Err(MmdError::Texture(format!(
                "Unsupported PSD color mode: {} (supported: Grayscale=1, RGB=3, CMYK=4)",
                other
            )))
        }
    };
    if channels < base_channels {
        return Err(MmdError::Texture(format!(
            "PSD channel count {} is smaller than required {} for color mode {}",
            channels, base_channels, color_mode
        )));
    }
    let use_alpha = has_merged_transparency && channels > base_channels;
    let needed_channels = if use_alpha {
        base_channels + 1
    } else {
        base_channels
    };

    // 5. Image Data Section (Merged Composite Image)
    let compression = read_be_u16(&mut r)?;
    let w = width as usize;
    let h = height as usize;
    let pixel_count = w * h;
    let row_bytes = w * bytes_per_sample;
    let mut planes: Vec<Vec<u8>> = (0..needed_channels)
        .map(|_| vec![0u8; pixel_count])
        .collect();

    match compression {
        0 => {
            // Raw uncompressed planar data
            let mut row_buf = vec![0u8; row_bytes];
            for plane in planes.iter_mut() {
                for y in 0..h {
                    r.read_exact(&mut row_buf)?;
                    write_row_to_plane(&row_buf, bytes_per_sample, &mut plane[y * w..(y + 1) * w]);
                }
            }
        }
        1 => {
            // PackBits RLE planar data
            let total_rows = channels
                .checked_mul(h)
                .ok_or_else(|| MmdError::Texture("PSD row count overflow".into()))?;
            let mut row_byte_counts = Vec::with_capacity(total_rows);
            if is_psb {
                for _ in 0..total_rows {
                    row_byte_counts.push(read_be_u32(&mut r)? as usize);
                }
            } else {
                for _ in 0..total_rows {
                    row_byte_counts.push(read_be_u16(&mut r)? as usize);
                }
            }

            let mut compressed_buf = Vec::new();
            let mut decoded_row = vec![0u8; row_bytes];
            for ch in 0..needed_channels {
                let plane = &mut planes[ch];
                for y in 0..h {
                    let comp_len = row_byte_counts[ch * h + y];
                    compressed_buf.resize(comp_len, 0);
                    r.read_exact(&mut compressed_buf)?;
                    decompress_packbits(&compressed_buf, &mut decoded_row)?;
                    write_row_to_plane(
                        &decoded_row,
                        bytes_per_sample,
                        &mut plane[y * w..(y + 1) * w],
                    );
                }
            }
        }
        other => {
            return Err(MmdError::Texture(format!(
                "Unsupported PSD compression method: {} (supported: Raw=0, RLE=1)",
                other
            )))
        }
    }

    // Interleave planes into DynamicImage (unpremultiplying white-matted RGB when alpha is present)
    match (color_mode, use_alpha) {
        (3, true) => {
            let mut rgba = vec![0u8; pixel_count * 4];
            let (rp, gp, bp, ap) = (&planes[0], &planes[1], &planes[2], &planes[3]);
            for i in 0..pixel_count {
                let a = ap[i];
                let dst = i * 4;
                if a == 0 {
                    rgba[dst] = 0;
                    rgba[dst + 1] = 0;
                    rgba[dst + 2] = 0;
                    rgba[dst + 3] = 0;
                } else if a == 255 {
                    rgba[dst] = rp[i];
                    rgba[dst + 1] = gp[i];
                    rgba[dst + 2] = bp[i];
                    rgba[dst + 3] = 255;
                } else {
                    rgba[dst] = unmatte_white(rp[i], a);
                    rgba[dst + 1] = unmatte_white(gp[i], a);
                    rgba[dst + 2] = unmatte_white(bp[i], a);
                    rgba[dst + 3] = a;
                }
            }
            let img = RgbaImage::from_raw(width, height, rgba)
                .ok_or_else(|| MmdError::Texture("Failed to construct RGBA PSD image".into()))?;
            Ok(DynamicImage::ImageRgba8(img))
        }
        (3, false) => {
            let mut rgb = vec![0u8; pixel_count * 3];
            let (rp, gp, bp) = (&planes[0], &planes[1], &planes[2]);
            for i in 0..pixel_count {
                let dst = i * 3;
                rgb[dst] = rp[i];
                rgb[dst + 1] = gp[i];
                rgb[dst + 2] = bp[i];
            }
            let img = RgbImage::from_raw(width, height, rgb)
                .ok_or_else(|| MmdError::Texture("Failed to construct RGB PSD image".into()))?;
            Ok(DynamicImage::ImageRgb8(img))
        }
        (1, true) => {
            let mut rgba = vec![0u8; pixel_count * 4];
            let (lp, ap) = (&planes[0], &planes[1]);
            for i in 0..pixel_count {
                let a = ap[i];
                let v = if a == 0 {
                    0
                } else if a == 255 {
                    lp[i]
                } else {
                    unmatte_white(lp[i], a)
                };
                let dst = i * 4;
                rgba[dst] = v;
                rgba[dst + 1] = v;
                rgba[dst + 2] = v;
                rgba[dst + 3] = a;
            }
            let img = RgbaImage::from_raw(width, height, rgba)
                .ok_or_else(|| MmdError::Texture("Failed to construct GrayA PSD image".into()))?;
            Ok(DynamicImage::ImageRgba8(img))
        }
        (1, false) => {
            let mut rgb = vec![0u8; pixel_count * 3];
            let lp = &planes[0];
            for i in 0..pixel_count {
                let v = lp[i];
                let dst = i * 3;
                rgb[dst] = v;
                rgb[dst + 1] = v;
                rgb[dst + 2] = v;
            }
            let img = RgbImage::from_raw(width, height, rgb)
                .ok_or_else(|| MmdError::Texture("Failed to construct Gray PSD image".into()))?;
            Ok(DynamicImage::ImageRgb8(img))
        }
        (4, _) => {
            // CMYK in PSD is stored inverted (0 = full ink, 255 = no ink)
            let (cp, mp, yp, kp) = (&planes[0], &planes[1], &planes[2], &planes[3]);
            if use_alpha {
                let ap = &planes[4];
                let mut rgba = vec![0u8; pixel_count * 4];
                for i in 0..pixel_count {
                    let k = kp[i] as u32;
                    let r = ((cp[i] as u32 * k + 127) / 255) as u8;
                    let g = ((mp[i] as u32 * k + 127) / 255) as u8;
                    let b = ((yp[i] as u32 * k + 127) / 255) as u8;
                    let a = ap[i];
                    let dst = i * 4;
                    rgba[dst] = if a == 0 { 0 } else if a == 255 { r } else { unmatte_white(r, a) };
                    rgba[dst + 1] = if a == 0 { 0 } else if a == 255 { g } else { unmatte_white(g, a) };
                    rgba[dst + 2] = if a == 0 { 0 } else if a == 255 { b } else { unmatte_white(b, a) };
                    rgba[dst + 3] = a;
                }
                let img = RgbaImage::from_raw(width, height, rgba)
                    .ok_or_else(|| MmdError::Texture("Failed to construct CMYKA PSD image".into()))?;
                Ok(DynamicImage::ImageRgba8(img))
            } else {
                let mut rgb = vec![0u8; pixel_count * 3];
                for i in 0..pixel_count {
                    let k = kp[i] as u32;
                    let dst = i * 3;
                    rgb[dst] = ((cp[i] as u32 * k + 127) / 255) as u8;
                    rgb[dst + 1] = ((mp[i] as u32 * k + 127) / 255) as u8;
                    rgb[dst + 2] = ((yp[i] as u32 * k + 127) / 255) as u8;
                }
                let img = RgbImage::from_raw(width, height, rgb)
                    .ok_or_else(|| MmdError::Texture("Failed to construct CMYK PSD image".into()))?;
                Ok(DynamicImage::ImageRgb8(img))
            }
        }
        _ => unreachable!(),
    }
}

/// Convert 8-bit or 16-bit big-endian scanline into 8-bit destination slice.
#[inline]
fn write_row_to_plane(src: &[u8], bytes_per_sample: usize, dst: &mut [u8]) {
    if bytes_per_sample == 1 {
        dst.copy_from_slice(src);
    } else {
        // 16-bit big-endian: high byte is the 8-bit value
        for (i, chunk) in src.chunks_exact(2).enumerate() {
            dst[i] = chunk[0];
        }
    }
}

/// Photoshop Section 5 composites semi-transparent pixels over white:
/// `stored = alpha * straight + (1 - alpha) * 255`.
/// Recover `straight` for `0 < alpha < 255`.
#[inline]
fn unmatte_white(stored: u8, alpha: u8) -> u8 {
    let a = alpha as i32;
    let c = stored as i32;
    let num = (c - (255 - a)) * 255 + (a / 2);
    (num / a).clamp(0, 255) as u8
}

/// Decompress a single PackBits RLE scanline into `dst`.
fn decompress_packbits(src: &[u8], dst: &mut [u8]) -> Result<()> {
    let mut si = 0usize;
    let mut di = 0usize;
    let expected = dst.len();

    while di < expected && si < src.len() {
        let header = src[si] as i8;
        si += 1;
        if header >= 0 {
            let count = (header as usize) + 1;
            if si + count > src.len() {
                return Err(MmdError::Texture(
                    "Truncated PackBits literal run in PSD".into(),
                ));
            }
            let copy_len = count.min(expected - di);
            dst[di..di + copy_len].copy_from_slice(&src[si..si + copy_len]);
            si += count;
            di += copy_len;
        } else if header != -128 {
            let count = (-(header as i32) as usize) + 1;
            if si >= src.len() {
                return Err(MmdError::Texture(
                    "Truncated PackBits repeat run in PSD".into(),
                ));
            }
            let val = src[si];
            si += 1;
            let fill_len = count.min(expected - di);
            dst[di..di + fill_len].fill(val);
            di += fill_len;
        }
        // header == -128 is a no-op
    }

    if di < expected {
        dst[di..expected].fill(0);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_psd(
        width: u32,
        height: u32,
        channels: u16,
        depth: u16,
        color_mode: u16,
        layer_count: i16,
        compression: u16,
        planes: &[Vec<u8>],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        // Header
        out.extend_from_slice(b"8BPS");
        out.extend_from_slice(&1u16.to_be_bytes());
        out.extend_from_slice(&[0u8; 6]);
        out.extend_from_slice(&channels.to_be_bytes());
        out.extend_from_slice(&height.to_be_bytes());
        out.extend_from_slice(&width.to_be_bytes());
        out.extend_from_slice(&depth.to_be_bytes());
        out.extend_from_slice(&color_mode.to_be_bytes());
        // Color Mode Data (empty)
        out.extend_from_slice(&0u32.to_be_bytes());
        // Image Resources (empty)
        out.extend_from_slice(&0u32.to_be_bytes());
        // Layer and Mask Info (minimal with layer_count)
        let mut lm = Vec::new();
        lm.extend_from_slice(&2u32.to_be_bytes()); // layer_info_len = 2
        lm.extend_from_slice(&layer_count.to_be_bytes());
        out.extend_from_slice(&(lm.len() as u32).to_be_bytes());
        out.extend_from_slice(&lm);
        // Image Data
        out.extend_from_slice(&compression.to_be_bytes());
        if compression == 0 {
            for p in planes {
                out.extend_from_slice(p);
            }
        } else if compression == 1 {
            let row_bytes = (width as usize) * ((depth as usize) / 8);
            let mut rle_rows = Vec::new();
            for p in planes {
                for row in p.chunks_exact(row_bytes) {
                    // Encode each row as a single literal run (row_bytes <= 128 in test)
                    let mut r = Vec::with_capacity(row_bytes + 1);
                    r.push((row_bytes - 1) as u8);
                    r.extend_from_slice(row);
                    rle_rows.push(r);
                }
            }
            for r in &rle_rows {
                out.extend_from_slice(&(r.len() as u16).to_be_bytes());
            }
            for r in &rle_rows {
                out.extend_from_slice(r);
            }
        }
        out
    }

    #[test]
    fn decode_rle_rgba_psd_unmattes_white_and_handles_transparent_pixels() {
        // 3x1 RGBA image with negative layer_count (-2 -> merged transparency):
        // px0: straight red (255, 0, 0) at alpha=128 -> matted over white: (255, 127, 127, 128)
        // px1: opaque green (0, 255, 0, 255)
        // px2: fully transparent (255, 255, 255, 0) -> should become (0, 0, 0, 0)
        let planes = vec![
            vec![255, 0, 255],   // R
            vec![127, 255, 255], // G
            vec![127, 0, 255],   // B
            vec![128, 255, 0],   // A
        ];
        let bytes = build_synthetic_psd(3, 1, 4, 8, 3, -2, 1, &planes);
        let img = decode_psd_bytes(&bytes).expect("RLE RGBA PSD should decode");
        let rgba = img.to_rgba8();
        assert_eq!(rgba.get_pixel(0, 0).0, [255, 0, 0, 128]);
        assert_eq!(rgba.get_pixel(1, 0).0, [0, 255, 0, 255]);
        assert_eq!(rgba.get_pixel(2, 0).0, [0, 0, 0, 0]);
    }

    #[test]
    fn decode_raw_rgb_psd_ignores_non_transparency_extra_channel() {
        // Positive layer_count (2) means 4th channel is a user selection channel, NOT alpha
        let planes = vec![
            vec![10, 20],   // R
            vec![30, 40],   // G
            vec![50, 60],   // B
            vec![0, 0],     // Extra selection channel (must be ignored)
        ];
        let bytes = build_synthetic_psd(2, 1, 4, 8, 3, 2, 0, &planes);
        let img = decode_psd_bytes(&bytes).expect("Raw RGB PSD should decode");
        assert!(matches!(img, DynamicImage::ImageRgb8(_)));
        let rgb = img.to_rgb8();
        assert_eq!(rgb.get_pixel(0, 0).0, [10, 30, 50]);
        assert_eq!(rgb.get_pixel(1, 0).0, [20, 40, 60]);
    }
}
