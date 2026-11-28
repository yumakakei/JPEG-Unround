// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! Pictures in binary64, written as TIFF with 64-bit IEEE floating-point samples.
//!
//! The samples go into the file as they are, bit for bit: no conversion, no scaling
//! (they are in the units of the samples, 0 to `2^b - 1` for samples of `b` bits,
//! not normalized to 0-1), and no compression that could change them. The file is baseline TIFF
//! 6.0 in little-endian byte order, one strip, with `SampleFormat` 3 (IEEE floating
//! point) and `BitsPerSample` 64.
//!
//! The three samples of a colour picture are R, G and B, or JFIF's Y, Cb and Cr,
//! which the file then declares: `PhotometricInterpretation` `YCbCr`, without
//! subsampling, with JFIF's coefficients and the full range of the samples' bits
//! (docs/MATH.md, 8). The four samples of a picture of inks are C, M, Y and K,
//! `Separated` with the `InkSet` CMYK. A gray or RGB picture may have alpha after its
//! samples, which `ExtraSamples` (338) declares unassociated (2): not premultiplied,
//! as PNG's is; in the same units as the others.
//!
//! An ICC profile is embedded (`InterColorProfile`, 34675) where it goes with the
//! picture: where the check of the iCCP chunk of PNG, libpng's, takes it for a
//! picture of that many channels ([`crate::png::check_icc`]). For Y, Cb and
//! Cr, that is a profile of RGB, as in a JPEG file: the colours are those of the
//! RGB that JFIF's conversion gives. For inks, a profile of CMYK, whose header is
//! whole and of its own size ([`check_inks_icc`]).
//!
//! A classic TIFF addresses at most 4 GiB, which is a little under 2^29 greyscale
//! samples in binary64.

use std::path::Path;

use crate::error::Error;
use crate::output::Written;

const SHORT: u16 = 3;
const LONG: u16 = 4;
const RATIONAL: u16 = 5;
const UNDEFINED: u16 = 7;
const HEADER: usize = 8;
const ENTRY: usize = 12;
const IFD: usize = 2 + 4; // the count of entries and the next IFD's offset, besides the entries
const LIMIT: usize = 1 << 32;
const BITS: u16 = 64;
const IEEE: u16 = 3; // SampleFormat: IEEE floating point
const BLACK_IS_ZERO: u16 = 1;
const RGB: u16 = 2;
const SEPARATED: u16 = 5;
const YCBCR: u16 = 6;
const INK_SET: u16 = 332;
const CMYK: u16 = 1;
const JFIF_COEFFICIENTS: [u32; 6] = [299, 1000, 587, 1000, 114, 1000]; // K_R, K_G and K_B, as rationals
const INTER_COLOR_PROFILE: u16 = 34675;
const EXTRA_SAMPLES: u16 = 338;
const UNASSOCIATED_ALPHA: u16 = 2;

/// What the samples of a pixel are, which the file declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Photometric {
    /// Grey (one sample) or R, G and B (three), with alpha last where there are two
    /// or four.
    #[default]
    Plain,
    /// JFIF's Y, Cb and Cr, of samples of `bits` bits: their range 0 to `2^b - 1`, the
    /// chroma centred on `2^(b-1)`.
    YCbCr {
        /// The bits of the samples.
        bits: u32,
    },
    /// The inks C, M, Y and K.
    Inks,
}

/// The full range of Y, Cb and Cr of `bits` bits, black and white of each: 0 and
/// `2^b - 1`, and the chroma's centre `2^(b-1)` and `2^b - 1`, as rationals.
fn full_range(bits: u32) -> [u32; 12] {
    let top = (1u32 << bits.clamp(1, 16)) - 1;
    let middle = 1u32 << (bits.clamp(1, 16) - 1);
    [0, 1, top, 1, middle, 1, top, 1, middle, 1, top, 1]
}

/// Whether an ICC profile goes with a picture of inks: its header whole, of the
/// profile's own size, of the signature `acsp`, and of the color space CMYK.
///
/// # Errors
///
/// Why it does not.
pub fn check_inks_icc(profile: &[u8]) -> Result<(), String> {
    let size = profile.len();
    if size < 132 {
        return Err(format!("it is {size} bytes, fewer than the 132 of its header"));
    }
    let declared = u32::from_be_bytes([profile[0], profile[1], profile[2], profile[3]]);
    if usize::try_from(declared).ok() != Some(size) {
        return Err(format!("its header says {declared} bytes, where it is {size}"));
    }
    if &profile[36..40] != b"acsp" {
        return Err("it has no signature acsp".into());
    }
    if &profile[16..20] != b"CMYK" {
        return Err("it is not a profile of CMYK, as inks need".into());
    }
    Ok(())
}

/// An IFD entry whose value, of at most four bytes, is held in the entry itself.
fn entry(tag: u16, kind: u16, count: u32, value: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(ENTRY);
    bytes.extend_from_slice(&tag.to_le_bytes());
    bytes.extend_from_slice(&kind.to_le_bytes());
    bytes.extend_from_slice(&count.to_le_bytes());
    let mut held = [0u8; 4];
    held[..value.len()].copy_from_slice(value);
    bytes.extend_from_slice(&held);
    bytes
}

fn offset(value: usize) -> Result<[u8; 4], Error> {
    u32::try_from(value)
        .map(u32::to_le_bytes)
        .map_err(|_| Error::Options(format!("an offset of {value} does not fit a classic TIFF")))
}

fn shorts(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

fn longs(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

/// Where the values that do not fit in an entry lie, and what the entries of the
/// file are.
struct Layout {
    values: Vec<u8>,
    ifd_offset: usize,
    entries: Vec<Vec<u8>>,
}

#[expect(
    clippy::too_many_lines,
    reason = "the entries of the IFD, in the order of their tags"
)]
fn layout(
    height: usize,
    width: usize,
    channels: usize,
    photometric: Photometric,
    icc_profile: Option<&[u8]>,
) -> Result<Layout, Error> {
    let size = |value: usize| u32::try_from(value).map_err(|_| Error::Options(format!("{value} does not fit a TIFF")));
    let data_length = height * width * channels * 8;
    // The layout: the header, the image data, the values that do not fit in an entry,
    // and the IFD. Entries are in ascending order of their tags, as TIFF requires.
    // A value of more than four bytes lies elsewhere, at an offset: the shorts of
    // three or four samples do; those of one or two lie in the entry itself.
    let elsewhere = channels > 2;
    let count = u16::try_from(channels).unwrap_or(u16::MAX);
    let bits = if elsewhere {
        shorts(&vec![BITS; channels])
    } else {
        Vec::new()
    };
    let formats = if elsewhere {
        shorts(&vec![IEEE; channels])
    } else {
        Vec::new()
    };
    let resolution = longs(&[1, 1]);
    let (coefficients, reference) = match photometric {
        Photometric::YCbCr { bits } => (longs(&JFIF_COEFFICIENTS), longs(&full_range(bits))),
        _ => (Vec::new(), Vec::new()),
    };
    let bits_offset = HEADER + data_length;
    let format_offset = bits_offset + bits.len();
    let resolution_offset = format_offset + formats.len();
    let coefficients_offset = resolution_offset + resolution.len();
    let reference_offset = coefficients_offset + coefficients.len();
    // A value, and an IFD, start on a word boundary.
    let profile_offset = reference_offset + reference.len();
    let profile_offset = profile_offset + profile_offset % 2;
    let values_end = profile_offset + icc_profile.map_or(0, <[u8]>::len);
    let ifd_offset = values_end + values_end % 2;
    let (code, alpha) = match photometric {
        Photometric::YCbCr { .. } => (YCBCR, false),
        Photometric::Inks => (SEPARATED, false),
        Photometric::Plain => (
            if channels >= 3 { RGB } else { BLACK_IS_ZERO },
            channels == 2 || channels == 4,
        ),
    };
    let one = shorts(&[1]);
    let mut entries = vec![
        entry(256, LONG, 1, &size(width)?.to_le_bytes()),  // ImageWidth
        entry(257, LONG, 1, &size(height)?.to_le_bytes()), // ImageLength
        entry(
            258,
            SHORT,
            u32::from(count),
            &if elsewhere {
                offset(bits_offset)?.to_vec()
            } else {
                shorts(&vec![BITS; channels])
            },
        ),
        entry(259, SHORT, 1, &one),                             // Compression: none
        entry(262, SHORT, 1, &shorts(&[code])),                 // PhotometricInterpretation
        entry(273, LONG, 1, &offset(HEADER)?),                  // StripOffsets
        entry(277, SHORT, 1, &shorts(&[count])),                // SamplesPerPixel
        entry(278, LONG, 1, &size(height)?.to_le_bytes()),      // RowsPerStrip: one strip
        entry(279, LONG, 1, &size(data_length)?.to_le_bytes()), // StripByteCounts
        entry(282, RATIONAL, 1, &offset(resolution_offset)?),   // XResolution: 1/1
        entry(283, RATIONAL, 1, &offset(resolution_offset)?),   // YResolution: 1/1
        entry(284, SHORT, 1, &one),                             // PlanarConfiguration: chunky
        entry(296, SHORT, 1, &one),                             // ResolutionUnit: none
    ];
    if photometric == Photometric::Inks {
        entries.push(entry(INK_SET, SHORT, 1, &shorts(&[CMYK])));
    }
    if alpha {
        entries.push(entry(EXTRA_SAMPLES, SHORT, 1, &shorts(&[UNASSOCIATED_ALPHA])));
    }
    entries.push(entry(
        339,
        SHORT,
        u32::from(count),
        &if elsewhere {
            offset(format_offset)?.to_vec()
        } else {
            shorts(&vec![IEEE; channels])
        },
    ));
    if matches!(photometric, Photometric::YCbCr { .. }) {
        entries.push(entry(529, RATIONAL, 3, &offset(coefficients_offset)?)); // YCbCrCoefficients: JFIF's
        entries.push(entry(530, SHORT, 2, &shorts(&[1, 1]))); // YCbCrSubSampling: none
        entries.push(entry(531, SHORT, 1, &one)); // YCbCrPositioning: centred
        entries.push(entry(532, RATIONAL, 6, &offset(reference_offset)?)); // ReferenceBlackWhite: full range
    }
    if let Some(profile) = icc_profile {
        entries.push(entry(
            INTER_COLOR_PROFILE,
            UNDEFINED,
            size(profile.len())?,
            &offset(profile_offset)?,
        ));
    }
    let mut values = Vec::new();
    for part in [bits, formats, resolution, coefficients, reference] {
        values.extend(part);
    }
    values.resize(profile_offset - HEADER - data_length, 0);
    values.extend_from_slice(icc_profile.unwrap_or_default());
    Ok(Layout {
        values,
        ifd_offset,
        entries,
    })
}

/// The bytes of a TIFF of binary64 samples: `height x width` pixels of `channels`
/// samples each (1 to 4 interleaved: grey or RGB, and with 2 or 4 the alpha last,
/// unassociated, which the file declares), exactly as they are. Of
/// [`Photometric::YCbCr`] the three samples of a pixel are JFIF's Y, Cb and Cr, and of
/// [`Photometric::Inks`] the four are C, M, Y and K, and the file says so. The ICC
/// profile is embedded where it goes with the picture; otherwise it is left out, and
/// the warning says why.
///
/// # Errors
///
/// [`Error::Options`] for a picture that is empty, not of that size, not of 1 to 4
/// channels, of Y, Cb and Cr in other than 3 channels or of inks in other than 4, or
/// too large for a classic TIFF.
pub fn float64(
    samples: &[f64],
    height: usize,
    width: usize,
    channels: usize,
    photometric: Photometric,
    icc_profile: Option<&[u8]>,
) -> Result<Written, Error> {
    if height == 0 || width == 0 || !(1..=4).contains(&channels) || samples.len() != height * width * channels {
        return Err(Error::Options(format!(
            "a picture is height x width x 1 to 4 samples, and not empty: {height} x {width} x {channels}, \
             {} samples",
            samples.len()
        )));
    }
    if matches!(photometric, Photometric::YCbCr { .. }) && channels != 3 {
        return Err(Error::Options(format!(
            "Y, Cb and Cr are three samples to a pixel, not {channels}"
        )));
    }
    if photometric == Photometric::Inks && channels != 4 {
        return Err(Error::Options(format!(
            "C, M, Y and K are four samples to a pixel, not {channels}"
        )));
    }
    let mut warning = String::new();
    let icc_profile = icc_profile.filter(|profile| {
        let taken = if photometric == Photometric::Inks {
            check_inks_icc(profile)
        } else {
            crate::png::check_icc(profile, u32::try_from(channels).unwrap_or(u32::MAX))
        };
        if let Err(reason) = &taken {
            warning = format!("the ICC profile is not written: {reason}");
        }
        taken.is_ok()
    });
    let Layout {
        values,
        ifd_offset,
        entries,
    } = layout(height, width, channels, photometric, icc_profile)?;
    if ifd_offset + IFD + ENTRY * entries.len() > LIMIT {
        return Err(Error::Options(format!(
            "a picture of {height} x {width} x {channels} binary64 samples does not fit a classic TIFF"
        )));
    }
    let mut file = Vec::with_capacity(ifd_offset + IFD + ENTRY * entries.len());
    file.extend_from_slice(b"II");
    file.extend_from_slice(&42u16.to_le_bytes());
    file.extend_from_slice(&offset(ifd_offset)?);
    for &sample in samples {
        file.extend_from_slice(&sample.to_le_bytes());
    }
    file.extend_from_slice(&values);
    file.resize(ifd_offset, 0);
    file.extend_from_slice(&u16::try_from(entries.len()).unwrap_or(u16::MAX).to_le_bytes());
    for bytes in &entries {
        file.extend_from_slice(bytes);
    }
    file.extend_from_slice(&0u32.to_le_bytes());
    Ok(Written { bytes: file, warning })
}

/// Writes [`float64`] of a picture to a file, and returns the warning of its
/// writing, or an empty string.
///
/// # Errors
///
/// As [`float64`], and [`Error::Io`] where the file cannot be written.
pub fn write_float64(
    path: &Path,
    samples: &[f64],
    height: usize,
    width: usize,
    channels: usize,
    photometric: Photometric,
    icc_profile: Option<&[u8]>,
) -> Result<String, Error> {
    let written = float64(samples, height, width, channels, photometric, icc_profile)?;
    std::fs::write(path, written.bytes)?;
    Ok(written.warning)
}
