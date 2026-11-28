// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! What the `APPn` markers say that the reconstruction needs: the colour conventions
//! of the JFIF and Adobe markers, the EXIF orientation, and the ICC profile of the
//! APP2 markers' chunks.

use crate::ColorSpace;

/// Whether an APP0 marker is JFIF's.
pub(crate) fn is_jfif(payload: &[u8]) -> bool {
    payload.starts_with(b"JFIF\0")
}

/// The colour transform of an Adobe APP14 marker: its last byte, after "Adobe" and
/// three numbers of two bytes.
pub(crate) fn adobe_transform(payload: &[u8]) -> Option<u8> {
    if payload.len() >= 12 && payload.starts_with(b"Adobe") {
        Some(payload[11])
    } else {
        None
    }
}

/// The colour space of components with these identifiers, by the conventions
/// decoders follow: one component is grey; three are YCbCr where a JFIF marker says
/// so, as the Adobe marker's transform says (0 is RGB), or by their identifiers
/// (R, G and B are RGB, anything else YCbCr); four are YCCK where the Adobe marker's
/// transform is 2, and CMYK otherwise.
pub(crate) fn color_space(ids: &[u8], jfif: bool, adobe: Option<u8>) -> ColorSpace {
    match ids.len() {
        1 => ColorSpace::Grayscale,
        3 => {
            if jfif {
                ColorSpace::YCbCr
            } else if let Some(transform) = adobe {
                if transform == 0 {
                    ColorSpace::Rgb
                } else {
                    ColorSpace::YCbCr
                }
            } else if ids == b"RGB" {
                ColorSpace::Rgb
            } else {
                ColorSpace::YCbCr
            }
        }
        4 => {
            if adobe == Some(2) {
                ColorSpace::Ycck
            } else {
                ColorSpace::Cmyk
            }
        }
        _ => ColorSpace::Other,
    }
}

/// Big- or little-endian integers of a TIFF structure.
fn tiff16(bytes: &[u8], little: bool) -> Option<u16> {
    let pair: [u8; 2] = bytes.get(..2)?.try_into().ok()?;
    Some(if little {
        u16::from_le_bytes(pair)
    } else {
        u16::from_be_bytes(pair)
    })
}

fn tiff32(bytes: &[u8], little: bool) -> Option<u32> {
    let quad: [u8; 4] = bytes.get(..4)?.try_into().ok()?;
    Some(if little {
        u32::from_le_bytes(quad)
    } else {
        u32::from_be_bytes(quad)
    })
}

/// The Orientation tag (0x0112) of the first IFD of an EXIF APP1 marker: 1 to 8, or
/// 0 where the marker holds none, or one that is not a single SHORT of 1 to 8. Every
/// offset is checked against the marker's length before it is read.
pub(crate) fn exif_orientation(payload: &[u8]) -> u8 {
    orientation(payload).unwrap_or(0)
}

fn orientation(payload: &[u8]) -> Option<u8> {
    let tiff = payload.strip_prefix(b"Exif\0\0")?;
    let little = match tiff.get(..2)? {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    if tiff16(tiff.get(2..)?, little)? != 42 {
        return None;
    }
    let ifd = usize::try_from(tiff32(tiff.get(4..)?, little)?).ok()?;
    let count = usize::from(tiff16(tiff.get(ifd..)?, little)?);
    for index in 0..count {
        let entry = tiff
            .get(ifd.checked_add(2)?.checked_add(index.checked_mul(12)?)?..)?
            .get(..12)?;
        if tiff16(entry, little)? != 0x0112 {
            continue;
        }
        // Type SHORT (3), one value, in the first two bytes of the value field.
        if tiff16(&entry[2..], little)? != 3 || tiff32(&entry[4..], little)? != 1 {
            return None;
        }
        let value = tiff16(&entry[8..], little)?;
        return u8::try_from(value).ok().filter(|value| (1..=8).contains(value));
    }
    None
}

/// A chunk of an ICC profile in an APP2 marker (ICC.1, B.4): its sequence number,
/// the number of chunks of the profile, and its bytes.
pub(crate) fn icc_chunk(payload: &[u8]) -> Option<(u8, u8, &[u8])> {
    let rest = payload.strip_prefix(b"ICC_PROFILE\0")?;
    match rest {
        [sequence, count, bytes @ ..] => Some((*sequence, *count, bytes)),
        _ => None,
    }
}

/// The profile the chunks make, in the order of their sequence numbers; `None`
/// where there are none, and why they make no profile where they do not fit
/// together: each of 1 to N once, all saying N.
pub(crate) fn icc_profile(chunks: &[(u8, u8, &[u8])]) -> Result<Option<Vec<u8>>, &'static str> {
    let Some(&(_, count, _)) = chunks.first() else {
        return Ok(None);
    };
    if count == 0 || chunks.iter().any(|&(_, other, _)| other != count) {
        return Err("its markers do not agree on how many there are");
    }
    if chunks.len() != usize::from(count) {
        return Err("it has more or fewer markers than they say");
    }
    let mut profile = Vec::with_capacity(chunks.iter().map(|chunk| chunk.2.len()).sum());
    for sequence in 1..=count {
        let mut matching = chunks.iter().filter(|chunk| chunk.0 == sequence);
        match (matching.next(), matching.next()) {
            (Some(chunk), None) => profile.extend_from_slice(chunk.2),
            _ => return Err("its markers' numbers are not each of 1 to N once"),
        }
    }
    Ok(Some(profile))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exif(little: bool, entries: &[(u16, u16, u32, u16)]) -> Vec<u8> {
        let mut data = b"Exif\0\0".to_vec();
        let put16 = |data: &mut Vec<u8>, value: u16| {
            data.extend_from_slice(&if little {
                value.to_le_bytes()
            } else {
                value.to_be_bytes()
            });
        };
        let put32 = |data: &mut Vec<u8>, value: u32| {
            data.extend_from_slice(&if little {
                value.to_le_bytes()
            } else {
                value.to_be_bytes()
            });
        };
        data.extend_from_slice(if little { b"II" } else { b"MM" });
        put16(&mut data, 42);
        put32(&mut data, 8);
        put16(&mut data, u16::try_from(entries.len()).expect("few entries"));
        for &(tag, kind, count, value) in entries {
            put16(&mut data, tag);
            put16(&mut data, kind);
            put32(&mut data, count);
            put16(&mut data, value);
            put16(&mut data, 0);
        }
        put32(&mut data, 0);
        data
    }

    #[test]
    fn the_orientation_is_read_in_either_byte_order() {
        for little in [true, false] {
            for value in 1..=8 {
                let data = exif(little, &[(0x0100, 3, 1, 640), (0x0112, 3, 1, value)]);
                assert_eq!(exif_orientation(&data), u8::try_from(value).expect("small"));
            }
        }
    }

    #[test]
    fn what_is_not_an_orientation_is_none() {
        assert_eq!(exif_orientation(&exif(true, &[(0x0112, 3, 1, 9)])), 0);
        assert_eq!(exif_orientation(&exif(true, &[(0x0112, 4, 1, 6)])), 0);
        assert_eq!(exif_orientation(&exif(false, &[(0x0112, 3, 2, 6)])), 0);
        assert_eq!(exif_orientation(&exif(false, &[(0x0110, 3, 1, 6)])), 0);
        assert_eq!(exif_orientation(b"Exif\0\0MM\0"), 0);
        assert_eq!(exif_orientation(b"JFIF\0"), 0);
        // An IFD whose entries run past the marker.
        let mut cut = exif(true, &[(0x0100, 3, 1, 1), (0x0112, 3, 1, 6)]);
        cut.truncate(cut.len() - 12);
        assert_eq!(exif_orientation(&cut), 0);
        // An IFD offset far past the marker.
        let mut far = exif(true, &[(0x0112, 3, 1, 6)]);
        far[10..14].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(exif_orientation(&far), 0);
    }

    #[test]
    fn chunks_make_a_profile_in_order() {
        let chunks = [(2, 3, &b"cd"[..]), (1, 3, &b"ab"[..]), (3, 3, &b"e"[..])];
        assert_eq!(icc_profile(&chunks), Ok(Some(b"abcde".to_vec())));
        assert_eq!(icc_profile(&[]), Ok(None));
        assert!(icc_profile(&[(1, 2, &b"ab"[..])]).is_err());
        assert!(icc_profile(&[(1, 2, &b"ab"[..]), (1, 2, &b"cd"[..])]).is_err());
        assert!(icc_profile(&[(1, 2, &b"ab"[..]), (2, 3, &b"cd"[..])]).is_err());
        assert!(icc_profile(&[(0, 0, &b"ab"[..])]).is_err());
        assert_eq!(icc_chunk(b"ICC_PROFILE\0\x01\x01xyz"), Some((1, 1, &b"xyz"[..])));
        assert_eq!(icc_chunk(b"ICC_PROFILE\0\x01"), None);
    }

    #[test]
    fn colour_spaces_follow_the_markers_and_the_identifiers() {
        assert_eq!(color_space(&[1], false, None), ColorSpace::Grayscale);
        assert_eq!(color_space(&[1, 2, 3], false, None), ColorSpace::YCbCr);
        assert_eq!(color_space(b"RGB", false, None), ColorSpace::Rgb);
        assert_eq!(color_space(b"RGB", true, None), ColorSpace::YCbCr);
        assert_eq!(color_space(&[1, 2, 3], false, Some(0)), ColorSpace::Rgb);
        assert_eq!(color_space(b"RGB", false, Some(1)), ColorSpace::YCbCr);
        assert_eq!(color_space(&[1, 2, 3, 4], false, Some(2)), ColorSpace::Ycck);
        assert_eq!(color_space(&[1, 2, 3, 4], false, None), ColorSpace::Cmyk);
        assert_eq!(color_space(&[1, 2], false, None), ColorSpace::Other);
        assert_eq!(adobe_transform(b"Adobe\0\x64\0\0\0\0\x02"), Some(2));
        assert_eq!(adobe_transform(b"Adobe\0\x64"), None);
        assert!(is_jfif(b"JFIF\0\x01\x02"));
        assert!(!is_jfif(b"JFXX\0"));
    }
}
