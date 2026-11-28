// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! Files for the tests: JPEG files written from chosen coefficients by the writer of
//! `unround_jpeg::testing`, in the layouts the tests take, and PNG files read back
//! by the `png` crate, the name of the iCCP chunk's profile found in its bytes.

use unround_jpeg::testing::{self as writer, Component, Data, Entropy, Process, Scan};

/// How the components of a test file are laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// One component.
    Grayscale,
    /// Y, Cb and Cr, with the sampling factors (h, v) of each, and a JFIF marker.
    YCbCr([(i32, i32); 3]),
    /// R, G and B, each 1 x 1, stored without a transform, with an Adobe marker that says so.
    Rgb,
}

/// A test file to write: its size, its layout, the quantization table of each
/// component (natural order, 1 to 32767), and how it is coded.
#[derive(Debug, Clone)]
pub struct File {
    /// Samples across, 1 to 65535.
    pub width: u32,
    /// Lines, 1 to 65535.
    pub height: u32,
    /// The components and their sampling factors.
    pub layout: Layout,
    /// One table for each component, in natural order.
    pub quant_tables: Vec<[u16; 64]>,
    /// Whether the file is progressive, by the scans of libjpeg's simple progression.
    pub progressive: bool,
    /// Whether it is arithmetic-coded.
    pub arithmetic: bool,
    /// An ICC profile for its APP2 markers, or none where empty.
    pub icc_profile: Vec<u8>,
    /// The payload of an APP1 marker (EXIF), or none where empty.
    pub exif: Vec<u8>,
}

/// The scans of libjpeg's simple progression: the DC coefficients first, then the AC
/// coefficients in two bands of Y and one of each chroma component, then their
/// refinements.
fn progression(components: usize) -> Vec<Scan> {
    let scan = |components: &[usize], ss: u8, se: u8, ah: u8, al: u8| Scan {
        components: components.to_vec(),
        ss,
        se,
        ah,
        al,
    };
    if components == 1 {
        return vec![
            scan(&[0], 0, 0, 0, 1),
            scan(&[0], 1, 5, 0, 2),
            scan(&[0], 6, 63, 0, 2),
            scan(&[0], 1, 63, 2, 1),
            scan(&[0], 0, 0, 1, 0),
            scan(&[0], 1, 63, 1, 0),
        ];
    }
    vec![
        scan(&[0, 1, 2], 0, 0, 0, 1),
        scan(&[0], 1, 5, 0, 2),
        scan(&[2], 1, 63, 0, 1),
        scan(&[1], 1, 63, 0, 1),
        scan(&[0], 6, 63, 0, 2),
        scan(&[0], 1, 63, 2, 1),
        scan(&[0, 1, 2], 0, 0, 1, 0),
        scan(&[2], 1, 63, 1, 0),
        scan(&[1], 1, 63, 1, 0),
        scan(&[0], 1, 63, 1, 0),
    ]
}

impl File {
    /// The writer's file of these coefficients.
    fn spec(&self, coefficients: Vec<Vec<i16>>) -> Result<writer::File, String> {
        let (components, jfif, adobe): (Vec<Component>, bool, Option<u8>) = match self.layout {
            Layout::Grayscale => (
                vec![Component {
                    id: 1,
                    h: 1,
                    v: 1,
                    quant_slot: 0,
                }],
                true,
                None,
            ),
            Layout::YCbCr(factors) => (
                (1u8..)
                    .zip(factors)
                    .map(|(id, (h, v))| {
                        let factor =
                            |value: i32| u8::try_from(value).map_err(|_| format!("a sampling factor of {value}"));
                        Ok(Component {
                            id,
                            h: factor(h)?,
                            v: factor(v)?,
                            quant_slot: id - 1,
                        })
                    })
                    .collect::<Result<_, String>>()?,
                true,
                None,
            ),
            Layout::Rgb => (
                b"RGB"
                    .iter()
                    .zip(0u8..)
                    .map(|(&id, slot)| Component {
                        id,
                        h: 1,
                        v: 1,
                        quant_slot: slot,
                    })
                    .collect(),
                false,
                Some(0),
            ),
        };
        if self.quant_tables.len() != components.len() {
            return Err(format!(
                "a quantization table for each of the {} components, not {}",
                components.len(),
                self.quant_tables.len()
            ));
        }
        let mut quant_tables = [None; 4];
        for (slot, table) in quant_tables.iter_mut().zip(&self.quant_tables) {
            *slot = Some(*table);
        }
        let process = if self.progressive {
            Process::Progressive(progression(components.len()))
        } else {
            Process::Sequential { interleaved: true }
        };
        let entropy = if self.arithmetic {
            Entropy::Arithmetic { conditioning: None }
        } else {
            Entropy::Huffman {
                optimized: self.progressive,
            }
        };
        let side = |value: u32| u16::try_from(value).map_err(|_| format!("a side of {value}, more than JPEG holds"));
        Ok(writer::File {
            width: side(self.width)?,
            height: side(self.height)?,
            precision: 8,
            components,
            quant_tables,
            data: Data::Coefficients(coefficients),
            process,
            entropy,
            restart_interval: 0,
            jfif,
            adobe_transform: adobe,
            icc_profile: self.icc_profile.clone(),
            app1: self.exif.clone(),
            before_frame: Vec::new(),
            before_scan: Vec::new(),
        })
    }

    /// The blocks of each component that carry image data, (across, down): the
    /// coefficients of component `c` are `across x down` blocks of 64.
    ///
    /// # Errors
    ///
    /// A description of what the file cannot be.
    pub fn blocks(&self) -> Result<Vec<(usize, usize)>, String> {
        Ok(writer::blocks(&self.spec(Vec::new())?))
    }

    /// The file, with these coefficients: for each component, the blocks that
    /// [`File::blocks`] counts, block rows from the top, each 64 in natural order.
    ///
    /// # Errors
    ///
    /// A description of what the writer could not write.
    pub fn write(&self, coefficients: &[Vec<i16>]) -> Result<Vec<u8>, String> {
        writer::write(&self.spec(coefficients.to_vec())?)
    }
}

/// A PNG file as the `png` crate reads it, and the name of its ICC profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadPng {
    /// Pixels across.
    pub width: u32,
    /// Rows.
    pub height: u32,
    /// Samples to a pixel: 1 (gray), 2 (gray and alpha), 3 (RGB) or 4 (RGBA).
    pub channels: u32,
    /// Bits of a sample.
    pub bits: u32,
    /// Whether the file is interlaced.
    pub interlaced: bool,
    /// The samples, rows from the top, the samples of a pixel together, each as the
    /// file holds it.
    pub samples: Vec<u16>,
    /// The profile of the iCCP chunk.
    pub icc_profile: Option<Vec<u8>>,
    /// The name of that profile.
    pub icc_name: String,
}

/// The name of the profile of the file's iCCP chunk: its bytes up to the first 0.
fn icc_name(data: &[u8]) -> String {
    let mut at = 8;
    while let Some(header) = data.get(at..at + 8) {
        let length = usize::try_from(u32::from_be_bytes([header[0], header[1], header[2], header[3]])).unwrap_or(0);
        if &header[4..8] == b"iCCP" {
            let body = data.get(at + 8..at + 8 + length).unwrap_or(&[]);
            let end = body.iter().position(|&byte| byte == 0).unwrap_or(body.len());
            return String::from_utf8_lossy(&body[..end]).into_owned();
        }
        at += 12 + length;
    }
    String::new()
}

/// Reads a PNG file with the `png` crate; a palette file is refused.
///
/// # Errors
///
/// What the crate could not read.
pub fn read_png(data: &[u8]) -> Result<ReadPng, String> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(data));
    decoder.set_transformations(png::Transformations::IDENTITY);
    let mut reader = decoder.read_info().map_err(|error| error.to_string())?;
    let size = reader.output_buffer_size().ok_or("a picture too large")?;
    let mut buffer = vec![0; size];
    let frame = reader.next_frame(&mut buffer).map_err(|error| error.to_string())?;
    let info = reader.info();
    let channels: u32 = match info.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => return Err("a palette file".into()),
    };
    let sixteen = info.bit_depth == png::BitDepth::Sixteen;
    let per_row = usize::try_from(info.width * channels).map_err(|error| error.to_string())?;
    let mut samples = Vec::new();
    for row in buffer
        .chunks(frame.line_size)
        .take(usize::try_from(info.height).unwrap_or(0))
    {
        if sixteen {
            samples.extend(
                row.as_chunks::<2>()
                    .0
                    .iter()
                    .take(per_row)
                    .map(|pair| u16::from_be_bytes(*pair)),
            );
        } else {
            samples.extend(row.iter().take(per_row).map(|&byte| u16::from(byte)));
        }
    }
    Ok(ReadPng {
        width: info.width,
        height: info.height,
        channels,
        bits: if sixteen { 16 } else { 8 },
        interlaced: info.interlaced,
        samples,
        icc_profile: info.icc_profile.as_ref().map(|profile| profile.to_vec()),
        icc_name: icc_name(data),
    })
}
