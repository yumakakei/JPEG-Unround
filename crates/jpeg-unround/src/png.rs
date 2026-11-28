// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! PNG files, by the `png` crate: pictures of 8 or 16 bits written with their ICC
//! profiles, and files read as the levels they store.
//!
//! An ICC profile goes into an iCCP chunk only where [`check_icc`] takes it: the
//! checks are those of libpng, whose reading drops a profile that fails them. The
//! chunk is compressed at the picture's level, or stored where its compressed form
//! would be shorter than the 92 bytes libpng's reading takes of an iCCP chunk at
//! least (the longest name, its end, the method and the shortest zlib stream). A
//! profile of more than 8,000,000 bytes, which libpng's readers leave out unless
//! they allow more, is written with a warning.

use std::fmt;
use std::io::Cursor;

/// What went wrong.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    /// A picture that cannot be written as given.
    Argument,
    /// A file that could not be written.
    Encode,
    /// Data that is not a PNG file, or not one that can be read.
    Decode,
    /// A PNG file of a kind that is not taken: a palette file.
    Unsupported,
    /// A file larger than the options allow.
    Limit,
}

impl ErrorKind {
    fn name(self) -> &'static str {
        match self {
            Self::Argument => "argument",
            Self::Encode => "encode",
            Self::Decode => "decode",
            Self::Unsupported => "unsupported",
            Self::Limit => "limit",
        }
    }
}

/// A PNG file that could not be written or read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    kind: ErrorKind,
    message: String,
}

impl Error {
    fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    /// What went wrong.
    #[must_use]
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// A description of it.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} ({})", self.message, self.kind.name())
    }
}

impl std::error::Error for Error {}

/// The ICC profile's header: 128 bytes, and a tag count after it.
const ICC_HEADER: usize = 132;
/// The largest profile libpng's readers take unless they allow more.
const ICC_READ_LIMIT: usize = 8_000_000;
/// The least data of an iCCP chunk that libpng's reading takes: the longest name,
/// its end and the compression method, and the 11 bytes of the shortest zlib stream.
const ICCP_LEAST: usize = 81 + 11;
/// The name of the profile in the iCCP chunk.
const ICC_NAME: &[u8] = b"ICC profile";

fn be32(bytes: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// Four bytes of a profile as text, what is not printable as '?'.
fn signature_text(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|&byte| {
            if (0x20..0x7F).contains(&byte) {
                char::from(byte)
            } else {
                '?'
            }
        })
        .collect()
}

/// Whether an ICC profile goes with a picture of `channels` samples to a pixel (1
/// or 2: gray; 3 or 4: RGB), as libpng checks the profile of an iCCP chunk when it
/// reads one, in its order (its `png_icc_check_length`, `png_icc_check_header` and
/// `png_icc_check_tag_table`).
///
/// # Errors
///
/// Why it does not.
pub fn check_icc(profile: &[u8], channels: u32) -> Result<(), String> {
    if !(1..=4).contains(&channels) {
        return Err(format!("a picture here has 1 to 4 channels, not {channels}"));
    }
    let size = profile.len();
    if size < ICC_HEADER {
        return Err(format!("it is {size} bytes, fewer than the {ICC_HEADER} of its header"));
    }
    if size > 0x7FFF_FFFF {
        return Err(format!("it is {size} bytes, more than a PNG chunk holds"));
    }
    let declared = be32(profile, 0);
    if usize::try_from(declared).ok() != Some(size) {
        return Err(format!("its header says {declared} bytes, and it is {size}"));
    }
    if profile[8] > 3 && !size.is_multiple_of(4) {
        return Err(format!(
            "it is of version {} and {size} bytes, not a multiple of 4",
            profile[8]
        ));
    }
    let tags = usize::try_from(be32(profile, 128)).unwrap_or(usize::MAX);
    if tags > (size - ICC_HEADER) / 12 {
        return Err(format!("its {tags} tags do not fit in it"));
    }
    let intent = be32(profile, 64);
    if intent >= 0xFFFF {
        return Err(format!("its rendering intent is {intent}"));
    }
    if &profile[36..40] != b"acsp" {
        return Err(format!(
            "its signature is '{}', not 'acsp'",
            signature_text(&profile[36..40])
        ));
    }
    let gray = channels <= 2;
    let expected: &[u8] = if gray { b"GRAY" } else { b"RGB " };
    if &profile[16..20] != expected {
        return Err(format!(
            "its data color space is '{}', not the picture's '{}'",
            signature_text(&profile[16..20]),
            if gray { "GRAY" } else { "RGB " }
        ));
    }
    if matches!(&profile[12..16], b"abst" | b"link") {
        return Err(format!(
            "it is of the class '{}', which does not go with a picture",
            signature_text(&profile[12..16])
        ));
    }
    if !matches!(&profile[20..24], b"XYZ " | b"Lab ") {
        return Err(format!(
            "its connection space is '{}', neither 'XYZ ' nor 'Lab '",
            signature_text(&profile[20..24])
        ));
    }
    for tag in profile[ICC_HEADER..ICC_HEADER + 12 * tags].as_chunks::<12>().0 {
        let start = usize::try_from(be32(tag, 4)).unwrap_or(usize::MAX);
        let length = usize::try_from(be32(tag, 8)).unwrap_or(usize::MAX);
        if start > size || length > size - start {
            return Err(format!("its tag '{}' lies outside it", signature_text(&tag[..4])));
        }
    }
    Ok(())
}

/// The samples of a picture to write as PNG.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Samples<'a> {
    /// 8 bits each.
    Eight(&'a [u8]),
    /// 16 bits each.
    Sixteen(&'a [u16]),
}

/// A picture to write as a PNG file: `height x width` pixels of 1 (gray), 2 (gray and
/// alpha), 3 (RGB) or 4 (RGB and alpha) samples, rows from the top, each from the
/// left, the samples of a pixel together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Png<'a> {
    /// Pixels across, 1 to 2^31 - 1.
    pub width: u32,
    /// Rows, 1 to 2^31 - 1.
    pub height: u32,
    /// Samples to a pixel: 1 to 4.
    pub channels: u32,
    /// `height x width x channels` samples.
    pub samples: Samples<'a>,
    /// zlib's level for the samples and the ICC profile, 0 (none) to 9 (the most), or
    /// `None` for zlib's default, 6.
    pub compression: Option<u8>,
    /// An ICC profile for the iCCP chunk; one that [`check_icc`] refuses is left out,
    /// with a warning.
    pub icc_profile: Option<&'a [u8]>,
}

/// A PNG file written, and the first warning of its writing, or an empty string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Written {
    /// The bytes of the file.
    pub bytes: Vec<u8>,
    /// The first warning, such as an ICC profile that is not written, and why.
    pub warning: String,
}

fn refused(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Argument, message)
}

fn encoding(error: &::png::EncodingError) -> Error {
    Error::new(ErrorKind::Encode, format!("the PNG file is not written: {error}"))
}

/// The data of the iCCP chunk of a profile, compressed at `level` or stored.
fn iccp(profile: &[u8], level: u8) -> Vec<u8> {
    let mut chunk = ICC_NAME.to_vec();
    chunk.extend_from_slice(&[0, 0]);
    let compressed = miniz_oxide::deflate::compress_to_vec_zlib(profile, level);
    if chunk.len() + compressed.len() < ICCP_LEAST {
        chunk.extend_from_slice(&miniz_oxide::deflate::compress_to_vec_zlib(profile, 0));
    } else {
        chunk.extend_from_slice(&compressed);
    }
    chunk
}

/// Writes a picture as a PNG file: 8 or 16 bits a sample, not interlaced, each row
/// filtered as the `png` crate's adaptive filtering chooses, with the ICC profile
/// given.
///
/// # Errors
///
/// [`ErrorKind::Argument`] for a picture that is empty, larger than PNG allows, not
/// of 1 to 4 channels or not of as many samples as its size says, or a level above
/// 9; [`ErrorKind::Encode`] where the file could not be written.
pub fn write(png: &Png<'_>) -> Result<Written, Error> {
    let (width, height, channels) = (png.width, png.height, png.channels);
    if width == 0 || height == 0 {
        return Err(refused("the picture is empty"));
    }
    if width > 0x7FFF_FFFF || height > 0x7FFF_FFFF {
        return Err(refused("the picture is larger than PNG allows"));
    }
    let color = match channels {
        1 => ::png::ColorType::Grayscale,
        2 => ::png::ColorType::GrayscaleAlpha,
        3 => ::png::ColorType::Rgb,
        4 => ::png::ColorType::Rgba,
        _ => return Err(refused("a PNG picture here has 1 to 4 channels")),
    };
    let level = png.compression.unwrap_or(6);
    if level > 9 {
        return Err(refused("the compression is 0 to 9"));
    }
    let count = [width, height, channels]
        .into_iter()
        .try_fold(1usize, |count, side| count.checked_mul(usize::try_from(side).ok()?));
    let (data, depth, length) = match png.samples {
        Samples::Eight(samples) => (samples.to_vec(), ::png::BitDepth::Eight, samples.len()),
        Samples::Sixteen(samples) => (
            samples.iter().flat_map(|sample| sample.to_be_bytes()).collect(),
            ::png::BitDepth::Sixteen,
            samples.len(),
        ),
    };
    if count != Some(length) {
        return Err(refused(format!(
            "a picture of {height} x {width} pixels of {channels} samples, not of {length} samples"
        )));
    }
    let mut warning = String::new();
    let profile = png.icc_profile.filter(|profile| match check_icc(profile, channels) {
        Ok(()) => {
            if profile.len() > ICC_READ_LIMIT {
                warning = format!(
                    "the ICC profile is written, but it is {} bytes, and libpng's readers leave out one of more than {ICC_READ_LIMIT} unless they allow more",
                    profile.len()
                );
            }
            true
        }
        Err(reason) => {
            warning = format!("the ICC profile is not written: {reason}");
            false
        }
    });
    let mut bytes = Vec::new();
    let mut encoder = ::png::Encoder::new(&mut bytes, width, height);
    encoder.set_color(color);
    encoder.set_depth(depth);
    encoder.set_deflate_compression(::png::DeflateCompression::Level(level));
    encoder.set_filter(::png::Filter::Adaptive);
    let mut writer = encoder.write_header().map_err(|error| encoding(&error))?;
    if let Some(profile) = profile {
        writer
            .write_chunk(::png::chunk::iCCP, &iccp(profile, level))
            .map_err(|error| encoding(&error))?;
    }
    writer.write_image_data(&data).map_err(|error| encoding(&error))?;
    writer.finish().map_err(|error| encoding(&error))?;
    Ok(Written { bytes, warning })
}

/// A PNG file's picture as it stores it: `height x width` pixels of `channels`
/// samples (1 gray, 2 gray and alpha, 3 RGB, 4 RGB and alpha), each the level the
/// file holds, of `bits` bits; and the profile of its iCCP chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
    /// Pixels across.
    pub width: u32,
    /// Rows.
    pub height: u32,
    /// Samples to a pixel, 1 to 4.
    pub channels: u32,
    /// The bits of a sample: 1, 2, 4, 8 or 16.
    pub bits: u32,
    /// `height x width x channels` levels, rows from the top, the samples of a pixel
    /// together.
    pub samples: Vec<u16>,
    /// The profile of the iCCP chunk, where [`check_icc`] takes it.
    pub icc_profile: Option<Vec<u8>>,
    /// The first warning of the reading, or an empty string.
    pub warning: String,
}

/// The default of the most pixels a file may declare.
pub const DEFAULT_MAX_PIXELS: u64 = 1 << 28;

/// The memory the `png` crate may take for its own buffers besides the picture: its
/// rows and the chunks it decompresses, the ICC profile among them.
const BUFFERS: usize = 64 << 20;

fn decoding(error: &::png::DecodingError) -> Error {
    match error {
        ::png::DecodingError::LimitsExceeded => Error::new(
            ErrorKind::Limit,
            "the PNG file needs more memory than its picture allows",
        ),
        _ => Error::new(ErrorKind::Decode, format!("the PNG file is not read: {error}")),
    }
}

/// The width and height of the IHDR chunk, where the file begins with one and holds
/// them.
fn header_size(data: &[u8]) -> Option<(u32, u32)> {
    let size = data.get(16..24)?;
    (data.get(12..16)? == b"IHDR").then(|| (be32(size, 0), be32(size, 4)))
}

/// Reads a PNG file as the levels it stores: gray or RGB, with alpha or without, of 1
/// to 16 bits, interlaced or not. `max_pixels` is the most `width x height` the file
/// may declare, 0 for [`DEFAULT_MAX_PIXELS`].
///
/// # Errors
///
/// [`ErrorKind::Decode`] for data that is not a PNG file, or that cannot be read;
/// [`ErrorKind::Unsupported`] for a palette file; [`ErrorKind::Limit`] for one larger
/// than allowed.
pub fn read(data: &[u8], max_pixels: u64) -> Result<Picture, Error> {
    const SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
    if !data.starts_with(SIGNATURE) {
        return Err(Error::new(ErrorKind::Decode, "the data is not a PNG file"));
    }
    let max_pixels = if max_pixels == 0 {
        DEFAULT_MAX_PIXELS
    } else {
        max_pixels
    };
    let (width, height) =
        header_size(data).ok_or_else(|| Error::new(ErrorKind::Decode, "the PNG file has no IHDR chunk first"))?;
    if u64::from(width) * u64::from(height) > max_pixels {
        return Err(Error::new(
            ErrorKind::Limit,
            format!("the picture has {width} x {height} pixels, more than the {max_pixels} the options allow"),
        ));
    }
    // A row of the picture, of at most four samples of 16 bits, and room for the chunks.
    let row = usize::try_from(width).unwrap_or(usize::MAX).saturating_mul(8);
    let limits = ::png::Limits {
        bytes: BUFFERS.saturating_add(row.saturating_mul(4)),
    };
    let mut decoder = ::png::Decoder::new_with_limits(Cursor::new(data), limits);
    decoder.set_transformations(::png::Transformations::IDENTITY);
    decoder.set_ignore_text_chunk(true);
    let mut reader = decoder.read_info().map_err(|error| decoding(&error))?;
    let info = reader.info();
    let channels: u32 = match info.color_type {
        ::png::ColorType::Grayscale => 1,
        ::png::ColorType::GrayscaleAlpha => 2,
        ::png::ColorType::Rgb => 3,
        ::png::ColorType::Rgba => 4,
        ::png::ColorType::Indexed => {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "a palette PNG file is not taken: its colours were chosen, not rounded",
            ));
        }
    };
    let bits: u32 = match info.bit_depth {
        ::png::BitDepth::One => 1,
        ::png::BitDepth::Two => 2,
        ::png::BitDepth::Four => 4,
        ::png::BitDepth::Eight => 8,
        ::png::BitDepth::Sixteen => 16,
    };
    let mut warning = String::new();
    if info.trns.is_some() {
        warning = "the transparent colour of the tRNS chunk is not taken".into();
    }
    let icc_profile = info
        .icc_profile
        .as_ref()
        .map(|profile| profile.to_vec())
        .filter(|profile| {
            let taken = check_icc(profile, channels);
            if let Err(reason) = &taken
                && warning.is_empty()
            {
                warning = format!("the ICC profile is left out: {reason}");
            }
            taken.is_ok()
        });
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| Error::new(ErrorKind::Limit, "the PNG file's picture is larger than memory holds"))?;
    let mut buffer = vec![0; size];
    let frame = reader.next_frame(&mut buffer).map_err(|error| decoding(&error))?;
    let samples = levels(&buffer, frame.line_size, (width, height, channels), bits);
    Ok(Picture {
        width,
        height,
        channels,
        bits,
        samples,
        icc_profile,
        warning,
    })
}

/// The levels of rows of `line` bytes: two bytes to a sample of 16 bits, the most
/// significant first; a byte to one of 8; and below 8 bits, several to a byte, the
/// first in its most significant bits.
fn levels(buffer: &[u8], line: usize, (width, height, channels): (u32, u32, u32), bits: u32) -> Vec<u16> {
    let per_row = usize::try_from(width).unwrap_or(0) * usize::try_from(channels).unwrap_or(0);
    let rows = usize::try_from(height).unwrap_or(0);
    let mut samples = Vec::with_capacity(per_row * rows);
    for row in buffer.chunks(line.max(1)).take(rows) {
        match bits {
            16 => samples.extend(
                row.as_chunks::<2>()
                    .0
                    .iter()
                    .take(per_row)
                    .map(|pair| u16::from_be_bytes(*pair)),
            ),
            8 => samples.extend(row.iter().take(per_row).map(|&byte| u16::from(byte))),
            _ => {
                let mask = (1u16 << bits) - 1;
                let per_byte = usize::try_from(8 / bits).unwrap_or(1);
                samples.extend((0..per_row).map(|index| {
                    let (byte, slot) = (u16::from(row[index / per_byte]), index % per_byte);
                    let shift = 8 - bits * (u32::try_from(slot).unwrap_or(0) + 1);
                    (byte >> shift) & mask
                }));
            }
        }
    }
    samples
}
