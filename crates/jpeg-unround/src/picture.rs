// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! A picture of a file's size made elsewhere -- by another decoder, say -- measured
//! against the file's intervals, and projected onto them (docs/MATH.md, 12).
//!
//! Its samples are in the file's units, 0 to `2^b - 1`, and its canvas is made as an
//! encoder makes the file's: of a file in YCbCr, the Y, Cb and Cr of JFIF's
//! conversion of its RGB; of a greyscale or RGB file, its own channels; of a file in
//! CMYK or YCCK, the components that hold its inks; each channel extended over the canvas's whole MCUs by repeating its last
//! column and then its last row. The picture is taken as the file stores it, before
//! its EXIF orientation. A lossless file's intervals are those of its samples, and the
//! picture's components, of the picture's size, are clipped to them.

use unround_jpeg::{ColorSpace, Image};

use crate::colour;
use crate::decode::{self, Decoded, Input, Settings};
use crate::error::Error;
use crate::frames::{self, Frame};
use crate::kernels;
use crate::rounded::{self, Lossless};

/// A picture projected onto the intervals of a file.
#[derive(Debug, Clone)]
pub struct Projection {
    /// The projection, as a reconstruction of the file without a solver: its picture,
    /// planes and canvas, and its coefficients, each within its interval.
    pub decoded: Decoded,
    /// How far each coefficient of the picture given lay outside its interval, in
    /// steps (0 within it): component by component, 64 to a block in natural order.
    pub excess: Vec<Vec<f64>>,
}

/// How much of a component lies outside its intervals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summary {
    /// The values measured: the component's coefficients, or a lossless file's samples.
    pub count: usize,
    /// How many of them lie outside their intervals.
    pub outside: usize,
    /// The largest excess, in steps, or a lossless file's in levels: 0 where none lies
    /// outside.
    pub largest: f64,
}

/// The summary of a component's excess, whose values are at least 0.
#[must_use]
pub fn summary(excess: &[f64]) -> Summary {
    let mut outside = 0;
    for &value in excess {
        outside += kernels::above_zero(value);
    }
    Summary {
        count: excess.len(),
        outside,
        largest: kernels::most(excess),
    }
}

/// The samples to a pixel of a picture of an input: 1 of a greyscale file, 4 (the
/// inks) of a file in CMYK or YCCK, 3 (RGB) of another file in colour.
#[must_use]
pub fn channels_of(input: &Input) -> usize {
    match input.color_space {
        ColorSpace::Grayscale => 1,
        ColorSpace::Cmyk | ColorSpace::Ycck => 4,
        _ => 3,
    }
}

/// The canvas of a picture of the input's size, `height x width x channels` samples
/// interleaved, on the input's frame: `C x H x W`, channel by channel.
///
/// # Errors
///
/// [`Error::Options`] for a picture that is not of the input's size, not of its
/// file's channels, or of samples that are not all finite.
pub fn canvas_of(input: &Input, frame: &Frame, picture: &[f64], channels: usize) -> Result<Vec<f64>, Error> {
    let (height, width) = (input.height, input.width);
    let expected = channels_of(input);
    if channels != expected || picture.len() != height * width * channels || height == 0 || width == 0 {
        return Err(Error::Options(format!(
            "a picture of the file is {height} x {width} x {expected} samples, not {} in {channels} channels",
            picture.len()
        )));
    }
    if !picture.iter().all(|sample| sample.is_finite()) {
        return Err(Error::Options("a picture's samples are finite".into()));
    }
    let size = height * width;
    let planes = if input.color_space == ColorSpace::YCbCr {
        colour::to_ycbcr(picture, height, width, input.bits)?
    } else if matches!(input.color_space, ColorSpace::Cmyk | ColorSpace::Ycck) {
        let shape = (input.color_space == ColorSpace::Ycck, input.adobe_transform.is_some());
        colour::from_inks(picture, height, width, input.bits, shape)?
    } else {
        let mut planes = vec![0.0; channels * size];
        for (pixel, samples) in picture.chunks_exact(channels).enumerate() {
            for (channel, &sample) in samples.iter().enumerate() {
                planes[channel * size + pixel] = sample;
            }
        }
        planes
    };
    let (rows, columns) = (frame.height(), frame.width());
    let mut canvas = Vec::with_capacity(channels * rows * columns);
    for plane in planes.chunks_exact(size) {
        for i in 0..rows {
            let row = &plane[i.min(height - 1) * width..][..width];
            canvas.extend_from_slice(row);
            canvas.extend(std::iter::repeat_n(row[width - 1], columns - width));
        }
    }
    Ok(canvas)
}

/// How far each coefficient of a picture of the input's size lies outside its
/// interval, with the settings' slack, in steps (0 within it): component by
/// component, 64 to a block in natural order.
///
/// # Errors
///
/// The errors of [`decode::frame_of`] and of [`canvas_of`].
pub fn excess(input: &Input, settings: &Settings, picture: &[f64], channels: usize) -> Result<Vec<Vec<f64>>, Error> {
    let frame = decode::frame_of(input, settings)?;
    let canvas = canvas_of(input, &frame, picture, channels)?;
    Ok(frames::excess(&frame, &canvas))
}

/// The projection of a picture of the input's size onto its intervals, with the
/// settings' slack, and the picture's excess.
///
/// # Errors
///
/// The errors of [`decode::frame_of`] and of [`canvas_of`].
pub fn project(input: &Input, settings: &Settings, picture: &[f64], channels: usize) -> Result<Projection, Error> {
    let frame = decode::frame_of(input, settings)?;
    let canvas = canvas_of(input, &frame, picture, channels)?;
    let excess = frames::excess(&frame, &canvas);
    let (projected, coefficients) = frames::project_with_coefficients(&frame, &canvas);
    let decoded = decode::decoded_of(input, frame, projected, coefficients, None)?;
    Ok(Projection { decoded, excess })
}

/// A picture projected onto the intervals of a lossless JPEG file's samples
/// (docs/MATH.md, 12): its components clipped to them, and the result made of them as
/// a reconstruction's is.
#[derive(Debug, Clone)]
pub struct Clipped {
    /// The projection, `height x width x channels` interleaved: of a file in YCbCr
    /// JFIF's RGB, of one in CMYK or YCCK its inks, of a greyscale or RGB file its
    /// components, in the units of the file's samples.
    pub picture: Vec<f64>,
    /// The components clipped, channel by channel.
    pub planes: Vec<f64>,
    /// Rows.
    pub height: usize,
    /// Columns.
    pub width: usize,
    /// Samples to a pixel: 1, 3 or 4.
    pub channels: usize,
    /// The bits of the file's samples.
    pub bits: u32,
    /// The file's point transform.
    pub point_transform: u32,
    /// The file's color space.
    pub color_space: ColorSpace,
    /// The file's ICC profile.
    pub icc_profile: Option<Vec<u8>>,
    /// The file's EXIF orientation, 1 to 8, or 0 where it has none.
    pub exif_orientation: i32,
    /// The first warning of the file's reading, or an empty string.
    pub warning: String,
    /// How far each sample of the picture's components lay outside its interval, in
    /// levels (0 within it): component by component, row by row.
    pub excess: Vec<Vec<f64>>,
}

/// The projection of a picture of a lossless JPEG file's size, `height x width x
/// channels` interleaved, onto the intervals of its samples, with the settings' slack
/// (docs/MATH.md, 12). The picture's components are made of it as an encoder makes
/// the file's: of a file in YCbCr, the Y, Cb and Cr of JFIF's conversion of its RGB;
/// of a file in CMYK or YCCK, the components that hold its inks; of a greyscale or RGB
/// file, its own channels.
///
/// # Errors
///
/// The errors of reading the file as a picture of rounded samples, and
/// [`Error::Options`] for a picture that is not of the file's size, not of its
/// channels, or of samples that are not all finite.
pub fn project_lossless(
    image: &Image,
    settings: &Settings,
    picture: &[f64],
    channels: usize,
) -> Result<Clipped, Error> {
    let lossless = Lossless::of_image(image, &rounded::data_of(settings)?)?;
    let (height, width, bits) = (lossless.height, lossless.width, lossless.bits);
    let expected = lossless.channels;
    if channels != expected || picture.len() != height * width * channels || height == 0 || width == 0 {
        return Err(Error::Options(format!(
            "a picture of the file is {height} x {width} x {expected} samples, not {} in {channels} channels",
            picture.len()
        )));
    }
    if !picture.iter().all(|sample| sample.is_finite()) {
        return Err(Error::Options("a picture's samples are finite".into()));
    }
    let size = height * width;
    let planes = match lossless.color_space {
        ColorSpace::YCbCr => colour::to_ycbcr(picture, height, width, bits)?,
        ColorSpace::Cmyk | ColorSpace::Ycck => {
            let shape = (lossless.color_space == ColorSpace::Ycck, lossless.adobe);
            colour::from_inks(picture, height, width, bits, shape)?
        }
        _ => {
            let mut planes = vec![0.0; channels * size];
            for (pixel, samples) in picture.chunks_exact(channels).enumerate() {
                for (channel, &sample) in samples.iter().enumerate() {
                    planes[channel * size + pixel] = sample;
                }
            }
            planes
        }
    };
    let excess = lossless.model.excess(&planes);
    let clipped = lossless.model.project(&planes);
    Ok(Clipped {
        picture: lossless.picture_of(&clipped)?,
        planes: clipped,
        height,
        width,
        channels: expected,
        bits,
        point_transform: lossless.point_transform,
        color_space: lossless.color_space,
        icc_profile: image.icc_profile().map(<[u8]>::to_vec),
        exif_orientation: i32::from(image.exif_orientation()),
        warning: image.warning().to_owned(),
        excess: excess.chunks_exact(size).map(<[f64]>::to_vec).collect(),
    })
}
