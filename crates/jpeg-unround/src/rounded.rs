// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! A PNG file, or a lossless JPEG file, reconstructed within the intervals of its
//! rounded samples (docs/MATH.md, 11): its colours as one picture, a PNG file's
//! alpha, where it has one, as another, each by the method of the settings. The
//! picture is in the samples' own units, 0 to `2^b - 1`; that of a lossless JPEG
//! file in YCbCr, CMYK or YCCK is made of its components as docs/MATH.md, 8, says.

use unround_jpeg::{ColorSpace, Image, Process};

use crate::colour;
use crate::decode::{Method, Settings};
use crate::error::Error;
use crate::model::{DataTerm, Tgv, Tv};
use crate::pdhg::Observer;
use crate::samples::{self, Data, Model, Solution};

/// Where a picture of rounded samples comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Origin {
    /// A PNG file.
    Png,
    /// A lossless JPEG file.
    Lossless,
}

/// A PNG file or a lossless JPEG file reconstructed: its picture, interleaved as the
/// file's samples are (gray or RGB, then alpha; or a JPEG file's components, as 8
/// makes them), and what the solvers returned.
#[derive(Debug, Clone)]
pub struct Reconstructed {
    /// Where the picture comes from.
    pub origin: Origin,
    /// The picture, `height x width x channels`, the samples of a pixel together.
    pub picture: Vec<f64>,
    /// Rows.
    pub height: usize,
    /// Columns.
    pub width: usize,
    /// Samples to a pixel: 1 to 4, the last of 2 and 4 alpha of a PNG file; of a JPEG
    /// file 1, 3 or 4, the inks of CMYK and YCCK.
    pub channels: usize,
    /// The bits of the file's samples, whose units the picture is in.
    pub bits: u32,
    /// The point transform of a lossless JPEG file, 0 of a PNG file.
    pub point_transform: u32,
    /// The color space of the channels solved: grey or RGB of a PNG file.
    pub color_space: ColorSpace,
    /// The file's ICC profile.
    pub icc_profile: Option<Vec<u8>>,
    /// The file's EXIF orientation, 1 to 8, or 0 where it has none (a PNG file's).
    pub exif_orientation: i32,
    /// The colours' solution, channel by channel, as the solver left them: a JPEG
    /// file's components.
    pub colours: Solution,
    /// The alpha's solution, where the file has alpha.
    pub alpha: Option<Solution>,
    /// The first warning of the reading, or an empty string.
    pub warning: String,
}

/// Whether data is a PNG file, by its signature.
#[must_use]
pub fn is_png(data: &[u8]) -> bool {
    data.starts_with(&[0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1A, b'\n'])
}

/// The data term of a picture of rounded samples from the settings: `--mu`, a number
/// (0 where it follows the rule, which is JPEG's), and `--slack`, in levels. The other
/// options of the data term are those of JPEG's DCT, and are refused where they are
/// not their defaults.
pub(crate) fn data_of(settings: &Settings) -> Result<Data, Error> {
    let [term] = settings.data.as_slice() else {
        return Err(Error::Options(
            "a picture of rounded samples takes one value of each option of the data term, not one for each \
             component"
                .into(),
        ));
    };
    let jpeg = DataTerm::default();
    let defaults = DataTerm {
        mu: term.mu,
        slack: term.slack,
        ..jpeg
    };
    if *term != defaults {
        return Err(Error::Options(
            "of the data term, a picture of rounded samples takes --mu and --slack alone: the others are for the DCT \
             of JPEG files"
                .into(),
        ));
    }
    Ok(Data {
        mu: term.mu.unwrap_or(0.0),
        slack: term.slack,
    })
}

/// The method of the settings, which a picture of rounded samples takes: TV or TGV.
fn method_of(settings: &Settings) -> Result<samples::Method<'_>, Error> {
    match settings.method {
        Method::Tv => Ok(samples::Method::Tv(&settings.tv)),
        Method::Tgv => Ok(samples::Method::Tgv(&settings.tgv)),
        Method::Mmse | Method::Subgradient => Err(Error::Options(
            "a picture of rounded samples is reconstructed by TV or TGV".into(),
        )),
    }
}

/// Interleaves `count` planes of `plane` samples each, one after another, into
/// `target`, of `channels` samples to a pixel, from its channel `first` on.
fn interleave(target: &mut [f64], channels: usize, first: usize, planes: &[f64], plane: usize) {
    for (index, own) in planes.chunks_exact(plane).enumerate() {
        for (sample, &value) in target.iter_mut().skip(first + index).step_by(channels).zip(own) {
            *sample = value;
        }
    }
}

/// Reconstructs a PNG file by the settings: TV or TGV (the default), the colours with
/// the settings' weights of the channels, the alpha alone.
///
/// # Errors
///
/// [`Error::ReadPng`] where the file cannot be read, [`Error::Unsupported`] for a
/// palette file, and [`Error::Options`] for settings that a PNG file does not take.
pub fn reconstruct(
    data: &[u8],
    settings: &Settings,
    mut observer: Option<&mut Observer<'_>>,
) -> Result<Reconstructed, Error> {
    let terms = data_of(settings)?;
    let method = method_of(settings)?;
    let picture = crate::png::read(data, settings.read.max_pixels).map_err(|error| match error.kind() {
        crate::png::ErrorKind::Unsupported => Error::Unsupported(error.message().to_owned()),
        crate::png::ErrorKind::Limit => Error::Options(error.message().to_owned()),
        _ => Error::ReadPng(error),
    })?;
    let (height, width) = (
        usize::try_from(picture.height).unwrap_or(0),
        usize::try_from(picture.width).unwrap_or(0),
    );
    let channels = usize::try_from(picture.channels).unwrap_or(0);
    let colours = if channels == 2 || channels == 4 {
        channels - 1
    } else {
        channels
    };
    let plane = height * width;
    // The file's levels, channel by channel.
    let planes = |channel: usize| -> Vec<u16> {
        picture
            .samples
            .iter()
            .skip(channel)
            .step_by(channels)
            .copied()
            .collect()
    };
    let mut levels = Vec::with_capacity(colours * plane);
    for channel in 0..colours {
        levels.extend(planes(channel));
    }
    let model = Model::new(&levels, (colours, height, width), picture.bits, &terms)?;
    let colour_solution = samples::solve(&model, method, &settings.pdhg, observer.as_deref_mut())?;
    // The alpha alone: one channel, without the colours' weights of channels.
    let variation = Tv {
        channel_weights: None,
        ..settings.tv.clone()
    };
    let generalized = Tgv {
        channel_weights: None,
        ..settings.tgv.clone()
    };
    let alone = match method {
        samples::Method::Tv(_) => samples::Method::Tv(&variation),
        samples::Method::Tgv(_) => samples::Method::Tgv(&generalized),
    };
    let alpha = if colours < channels {
        let alpha_model = Model::new(&planes(channels - 1), (1, height, width), picture.bits, &terms)?;
        Some(samples::solve(&alpha_model, alone, &settings.pdhg, observer)?)
    } else {
        None
    };
    let mut interleaved = vec![0.0; channels * plane];
    interleave(&mut interleaved, channels, 0, &colour_solution.picture, plane);
    if let Some(solution) = &alpha {
        interleave(&mut interleaved, channels, channels - 1, &solution.picture, plane);
    }
    Ok(Reconstructed {
        origin: Origin::Png,
        picture: interleaved,
        height,
        width,
        channels,
        bits: picture.bits,
        point_transform: 0,
        color_space: if colours == 1 {
            ColorSpace::Grayscale
        } else {
            ColorSpace::Rgb
        },
        icc_profile: picture.icc_profile,
        exif_orientation: 0,
        colours: colour_solution,
        alpha,
        warning: picture.warning,
    })
}

/// A lossless JPEG file's components as a picture of rounded samples: their model, and
/// what the file says of them.
#[derive(Debug, Clone)]
pub(crate) struct Lossless {
    /// The intervals and centres of the components' samples.
    pub(crate) model: Model,
    /// Rows.
    pub(crate) height: usize,
    /// Columns.
    pub(crate) width: usize,
    /// The bits of the samples.
    pub(crate) bits: u32,
    /// The point transform.
    pub(crate) point_transform: u32,
    /// The color space of the components.
    pub(crate) color_space: ColorSpace,
    /// The components: 1, 3 or 4.
    pub(crate) channels: usize,
    /// Whether the file has Adobe's segment, and so holds the complements of its inks.
    pub(crate) adobe: bool,
}

impl Lossless {
    /// The model of a lossless JPEG file's components with the data term `terms`
    /// (docs/MATH.md, 11).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a file that is not lossless, whose components differ
    /// in their sampling factors, or of no color space it names; [`Error::Options`] for
    /// a data term out of its range.
    pub(crate) fn of_image(image: &Image, terms: &Data) -> Result<Self, Error> {
        if image.process() != Process::Lossless {
            return Err(Error::Unsupported("the file is not a lossless JPEG file".into()));
        }
        let components = image.components();
        let Some(first) = components.first() else {
            return Err(Error::Unsupported("a lossless JPEG file without a component".into()));
        };
        if components.iter().any(|component| {
            (component.h_samp_factor(), component.v_samp_factor()) != (first.h_samp_factor(), first.v_samp_factor())
        }) {
            return Err(Error::Unsupported(
                "a lossless JPEG file whose components differ in their sampling factors is not reconstructed: it does \
                 not say how its encoder made the smaller components"
                    .into(),
            ));
        }
        let color_space = image.color_space();
        let channels = match color_space {
            ColorSpace::Grayscale => 1,
            ColorSpace::YCbCr | ColorSpace::Rgb => 3,
            ColorSpace::Cmyk | ColorSpace::Ycck => 4,
            ColorSpace::Other => {
                return Err(Error::Unsupported(format!(
                    "a lossless JPEG file of {} components, of no color space it names, is not reconstructed",
                    components.len()
                )));
            }
        };
        if components.len() != channels {
            return Err(Error::Unsupported(format!(
                "a file of the color space {color_space:?} has {channels} components, not {}",
                components.len()
            )));
        }
        let (height, width) = (
            usize::try_from(image.height()).unwrap_or(0),
            usize::try_from(image.width()).unwrap_or(0),
        );
        let bits = u32::from(image.precision());
        let point_transform = u32::from(first.point_transform());
        let mut levels = Vec::with_capacity(channels * height * width);
        for component in components {
            let samples = component.samples().unwrap_or(&[]);
            let across = usize::try_from(component.width()).unwrap_or(0);
            if across < width || samples.len() < across * height {
                return Err(Error::Unsupported("a component smaller than its picture".into()));
            }
            for row in samples.chunks_exact(across).take(height) {
                levels.extend_from_slice(&row[..width]);
            }
        }
        let model = Model::of_lossless(&levels, (channels, height, width), bits, point_transform, terms)?;
        Ok(Self {
            model,
            height,
            width,
            bits,
            point_transform,
            color_space,
            channels,
            adobe: image.adobe_transform().is_some(),
        })
    }

    /// The picture of the components' planes, one after another: of a file in YCbCr
    /// JFIF's RGB, of one in CMYK or YCCK its inks, of a greyscale or RGB file the
    /// components themselves, interleaved (docs/MATH.md, 8).
    ///
    /// # Errors
    ///
    /// [`Error::Options`] for planes not of the components' size.
    pub(crate) fn picture_of(&self, planes: &[f64]) -> Result<Vec<f64>, Error> {
        let (height, width, bits) = (self.height, self.width, self.bits);
        match self.color_space {
            ColorSpace::YCbCr => colour::to_rgb(planes, height, width, bits),
            ColorSpace::Cmyk | ColorSpace::Ycck => colour::to_inks(
                planes,
                height,
                width,
                bits,
                (self.color_space == ColorSpace::Ycck, self.adobe),
            ),
            _ => {
                let plane = height * width;
                if planes.len() != self.channels * plane {
                    return Err(Error::Options(format!(
                        "{} planes of {height} x {width}, not {} samples",
                        self.channels,
                        planes.len()
                    )));
                }
                let mut interleaved = vec![0.0; self.channels * plane];
                interleave(&mut interleaved, self.channels, 0, planes, plane);
                Ok(interleaved)
            }
        }
    }
}

/// Reconstructs a lossless JPEG file by the settings, its components as one picture
/// of rounded samples with the settings' weights of the channels (docs/MATH.md, 11),
/// and makes its picture of them: of a file in YCbCr JFIF's RGB, of one in CMYK or
/// YCCK its inks (8), of a greyscale or RGB file the components themselves.
///
/// # Errors
///
/// [`Error::Unsupported`] for a file that is not lossless, whose components differ in
/// their sampling factors, or of no color space it names; [`Error::Options`] for
/// settings that a picture of rounded samples does not take.
pub fn reconstruct_lossless(
    image: &Image,
    settings: &Settings,
    observer: Option<&mut Observer<'_>>,
) -> Result<Reconstructed, Error> {
    let lossless = Lossless::of_image(image, &data_of(settings)?)?;
    let method = method_of(settings)?;
    let solution = samples::solve(&lossless.model, method, &settings.pdhg, observer)?;
    let picture = lossless.picture_of(&solution.picture)?;
    Ok(Reconstructed {
        origin: Origin::Lossless,
        picture,
        height: lossless.height,
        width: lossless.width,
        channels: lossless.channels,
        bits: lossless.bits,
        point_transform: lossless.point_transform,
        color_space: lossless.color_space,
        icc_profile: image.icc_profile().map(<[u8]>::to_vec),
        exif_orientation: i32::from(image.exif_orientation()),
        colours: solution,
        alpha: None,
        warning: image.warning().to_owned(),
    })
}
