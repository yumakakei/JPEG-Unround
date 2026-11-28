// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! Files of other samples than 8 bits, and of four components: 12-bit DCT files
//! reconstructed in their own units, their defaults scaled by the samples' bits;
//! lossless files as pictures of rounded samples; CMYK and YCCK files as their inks;
//! and the levels of 8 and 16 bits made exactly of samples of any bits
//! (docs/MATH.md, 1.1, 4.1, 6.5, 8, 10 and 11).

mod support;

use std::cmp::Ordering;

use jpeg_unround::decode::{self, Method, Settings};
use jpeg_unround::model::{self, DataTerm, Tv};
use jpeg_unround::output::{self, Dither};
use jpeg_unround::pdhg::{self, Options, Weights};
use jpeg_unround::rounded::{self, Origin};
use jpeg_unround::{Error, colour, frames};
use support::exact::Dyadic;
use unround_jpeg::testing::{self, Component, Data, Entropy, File, Process};
use unround_jpeg::{ColorSpace, Image};

/// xorshift64, for levels and samples of fixed seeds.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }

    /// A level in `-magnitude..=magnitude`.
    fn level(&mut self, magnitude: i64) -> i16 {
        let span = u64::try_from(2 * magnitude + 1).expect("a span");
        i16::try_from(i64::try_from(self.below(span)).expect("small") - magnitude).expect("a level")
    }
}

fn component(id: u8, h: u8, v: u8, quant_slot: u8) -> Component {
    Component { id, h, v, quant_slot }
}

/// A DCT file of these components, of `bits` bits (8 or 12), its steps `scale` times
/// those of 1 to 40 and its levels random, small enough that the samples stay within
/// their range.
fn dct_file(numbers: &mut Numbers, bits: u8, components: Vec<Component>, adobe_transform: Option<u8>) -> File {
    let scale = if bits == 8 { 1 } else { 16 };
    let mut quant_tables = [None; 4];
    for slot in &mut quant_tables {
        let mut table = [0u16; 64];
        for step in &mut table {
            *step = u16::try_from((1 + numbers.below(40)) * scale).expect("a step");
        }
        *slot = Some(table);
    }
    let mut file = File {
        width: 24,
        height: 16,
        precision: bits,
        components,
        quant_tables,
        data: Data::Coefficients(Vec::new()),
        process: Process::Sequential { interleaved: true },
        entropy: Entropy::Huffman { optimized: true },
        adobe_transform,
        ..File::default()
    };
    let coefficients = testing::blocks(&file)
        .into_iter()
        .map(|(across, down)| {
            (0..across * down * 64)
                .map(|index| numbers.level(if index % 64 == 0 { 20 } else { 3 }))
                .collect()
        })
        .collect();
    file.data = Data::Coefficients(coefficients);
    file
}

fn settings(method: Method) -> Settings {
    Settings {
        method,
        pdhg: Options {
            iterations: Some(200),
            ..Options::default()
        },
        ..Settings::default()
    }
}

#[test]
fn a_file_of_zeros_decodes_to_the_middle_of_its_samples() {
    // The level shift alone: 2^(b-1) everywhere, 128 of 8 bits and 2048 of 12.
    for (bits, middle) in [(8u8, 128.0), (12, 2048.0)] {
        let mut numbers = Numbers(1);
        let mut file = dct_file(&mut numbers, bits, vec![component(1, 1, 1, 0)], None);
        if let Data::Coefficients(coefficients) = &mut file.data {
            for value in coefficients.iter_mut().flatten() {
                *value = 0;
            }
        }
        let bytes = testing::write(&file).expect("a file");
        let decoded = decode::decode(&bytes, &settings(Method::Mmse), None).expect("decoded");
        assert_eq!(decoded.bits, u32::from(bits));
        for &sample in &decoded.picture {
            assert!((sample - middle).abs() < 1e-9, "{sample} of {bits} bits");
        }
    }
}

#[test]
fn twelve_bit_files_are_reconstructed_within_their_intervals() {
    let mut numbers = Numbers(2);
    let grey = vec![component(1, 1, 1, 0)];
    let colour = vec![component(1, 2, 2, 0), component(2, 1, 1, 1), component(3, 1, 1, 1)];
    for components in [grey, colour] {
        let count = components.len();
        let bytes = testing::write(&dct_file(&mut numbers, 12, components, None)).expect("a file");
        for method in [Method::Mmse, Method::Tv, Method::Tgv] {
            let decoded = decode::decode(&bytes, &settings(method), None).expect("decoded");
            assert_eq!((decoded.bits, decoded.channels), (12, count));
            // Every coefficient within its interval, to 1e-4 of its step (docs/MATH.md, 1.2).
            for excess in frames::excess(&decoded.frame, &decoded.canvas) {
                assert!(excess.iter().all(|&steps| steps <= 1e-4), "{method:?}");
            }
            // In the units of 12 bits: the pictures lie about the middle, 2048.
            let mean =
                decoded.picture.iter().sum::<f64>() / f64::from(u32::try_from(decoded.picture.len()).expect("small"));
            assert!((1000.0..3000.0).contains(&mean), "{mean}");
        }
    }
}

#[test]
fn the_defaults_follow_the_samples_bits() {
    let psi = model::units_of_bits(12);
    assert_eq!(psi, 4095.0 / 255.0);
    assert_eq!((model::units_of_bits(8), model::units_of_bits(16)), (1.0, 257.0));
    let tv = Tv::default();
    let eight = pdhg::plan(&Options::default(), Weights::Tv(&tv), 8).expect("a plan");
    let twelve = pdhg::plan(&Options::default(), Weights::Tv(&tv), 12).expect("a plan");
    assert_eq!(twelve.tolerance, eight.tolerance * psi);
    assert_eq!(twelve.step_ratio, eight.step_ratio * (psi * psi));
    assert_eq!((eight.free_radius, twelve.free_radius), (255.0, 4095.0));
    // Without the scaling, the defaults of 8 bits; a value given, as it is.
    let unscaled = Options {
        scale_with_weight: false,
        ..Options::default()
    };
    let plain = pdhg::plan(&unscaled, Weights::Tv(&tv), 12).expect("a plan");
    assert_eq!((plain.tolerance, plain.step_ratio), (eight.tolerance, eight.step_ratio));
    let given = Options {
        tolerance: Some(0.5),
        free_radius: Some(9.0),
        ..Options::default()
    };
    let given = pdhg::plan(&given, Weights::Tv(&tv), 12).expect("a plan");
    assert_eq!((given.tolerance, given.free_radius), (0.5, 9.0));
    // mu by the rule: psi^(p - 1 - r), exactly 1 where that power is 0.
    let table = [17u16; 64];
    let rule = DataTerm::default();
    let expected = model::rule_mu(&rule, &table, 8) * psi.powf(rule.power - 1.0 - rule.mu_power);
    assert_eq!(model::rule_mu(&rule, &table, 12), expected);
    let plain = DataTerm {
        mu_power: 1.0,
        ..DataTerm::default()
    };
    assert_eq!(model::rule_mu(&plain, &table, 12), model::rule_mu(&plain, &table, 8));
}

#[test]
fn files_of_four_components_give_their_inks() {
    let mut numbers = Numbers(3);
    let four: Vec<Component> = (1..=4).map(|id| component(id, 1, 1, 0)).collect();
    for (adobe, space) in [
        (Some(0), ColorSpace::Cmyk),
        (None, ColorSpace::Cmyk),
        (Some(2), ColorSpace::Ycck),
    ] {
        let bytes = testing::write(&dct_file(&mut numbers, 8, four.clone(), adobe)).expect("a file");
        let decoded = decode::decode(&bytes, &settings(Method::Mmse), None).expect("decoded");
        assert_eq!((decoded.color_space, decoded.channels), (space, 4));
        let size = decoded.height * decoded.width;
        let planes = &decoded.planes;
        let rgb = colour::to_rgb(&planes[..3 * size], decoded.height, decoded.width, 8).expect("RGB");
        for (pixel, inks) in decoded.picture.as_chunks::<4>().0.iter().enumerate() {
            for (channel, &ink) in inks.iter().enumerate() {
                let own = planes[channel * size + pixel];
                let expected = match (space, channel) {
                    (ColorSpace::Ycck, 3) | (ColorSpace::Cmyk, _) if adobe.is_some() => 255.0 - own,
                    (ColorSpace::Ycck, _) => rgb[3 * pixel + channel],
                    _ => own,
                };
                assert_eq!(ink, expected, "{space:?} {adobe:?} {channel}");
            }
        }
        // Back to the components, to within the rounding of the conversions.
        let shape = (space == ColorSpace::Ycck, adobe.is_some());
        let back = colour::from_inks(&decoded.picture, decoded.height, decoded.width, 8, shape).expect("planes");
        for (&made, &own) in back.iter().zip(planes) {
            assert!((made - own).abs() < 1e-9, "{made} for {own}");
        }
    }
}

/// A lossless file of these components, of `bits` bits and the point transform `pt`,
/// its samples random multiples of `2^pt`.
fn lossless_file(numbers: &mut Numbers, bits: u8, pt: u8, components: Vec<Component>) -> File {
    let mut file = File {
        width: 19,
        height: 13,
        precision: bits,
        components,
        quant_tables: [None; 4],
        data: Data::Samples(Vec::new()),
        process: Process::Lossless {
            predictor: 4,
            point_transform: pt,
            interleaved: true,
        },
        entropy: Entropy::Huffman { optimized: true },
        jfif: true,
        ..File::default()
    };
    let samples = testing::samples(&file)
        .into_iter()
        .map(|(wide, high)| {
            (0..wide * high)
                .map(|_| u16::try_from(numbers.below(1 << (bits - pt)) << pt).expect("a sample"))
                .collect()
        })
        .collect();
    file.data = Data::Samples(samples);
    file
}

#[test]
#[expect(clippy::float_cmp, reason = "the top of the samples is a double, compared exactly")]
fn lossless_files_are_rounded_samples() {
    let mut numbers = Numbers(4);
    for (bits, pt) in [(8u8, 0u8), (8, 2), (12, 3), (16, 0)] {
        let file = lossless_file(&mut numbers, bits, pt, vec![component(1, 1, 1, 0)]);
        let image = Image::read(
            &testing::write(&file).expect("a file"),
            &unround_jpeg::Options::default(),
        )
        .expect("read");
        let reconstructed = rounded::reconstruct_lossless(&image, &settings(Method::Tgv), None).expect("made");
        assert_eq!(reconstructed.origin, Origin::Lossless);
        assert_eq!(
            (reconstructed.bits, reconstructed.point_transform),
            (u32::from(bits), u32::from(pt))
        );
        let Data::Samples(samples) = &file.data else {
            panic!("samples");
        };
        let top = f64::from((1u32 << bits) - 1);
        let unit = f64::from(1u32 << pt);
        for (&value, &level) in reconstructed.picture.iter().zip(&samples[0]) {
            let level = f64::from(level);
            let upper = (level + unit) - 0.5;
            assert!(value >= (level - 0.5).max(0.0) && (value < upper || value == top) && value <= top);
        }
    }
    // In YCbCr, JFIF's RGB of the components solved.
    let three = vec![component(1, 1, 1, 0), component(2, 1, 1, 0), component(3, 1, 1, 0)];
    let file = lossless_file(&mut numbers, 8, 0, three);
    let image = Image::read(
        &testing::write(&file).expect("a file"),
        &unround_jpeg::Options::default(),
    )
    .expect("read");
    assert_eq!(image.color_space(), ColorSpace::YCbCr);
    let reconstructed = rounded::reconstruct_lossless(&image, &settings(Method::Tv), None).expect("made");
    let rgb = colour::to_rgb(&reconstructed.colours.picture, 13, 19, 8).expect("RGB");
    assert_eq!(reconstructed.picture, rgb);
    // Components of other sampling factors are refused.
    let unlike = vec![component(1, 2, 2, 0), component(2, 1, 1, 0), component(3, 1, 1, 0)];
    let file = lossless_file(&mut numbers, 8, 0, unlike);
    let image = Image::read(
        &testing::write(&file).expect("a file"),
        &unround_jpeg::Options::default(),
    )
    .expect("read");
    let refused = rounded::reconstruct_lossless(&image, &settings(Method::Tv), None);
    assert!(matches!(refused, Err(Error::Unsupported(_))), "{refused:?}");
    // And a DCT file's decoding sends a lossless file there.
    assert!(matches!(decode::Input::of_image(&image), Err(Error::Unsupported(_))));
}

/// The level `floor(y)` or above, of `y = top x / range`, exactly: rounded halves away
/// from 0, or dithered at the threshold `t`, clamped to `0..=top` (docs/MATH.md, 10).
fn exact_level(x: f64, top: i128, range: i128, threshold: Option<f64>) -> i128 {
    let y = Dyadic::from_f64(x).mul(&Dyadic::from_i128(top));
    if y.compare(&Dyadic::zero()) == Ordering::Less {
        return 0;
    }
    // The greatest k of 0 to top + 1 with k range <= top x, by halving.
    let (mut low, mut high) = (0i128, top + 1);
    while low < high {
        let middle = (low + high + 1) / 2;
        if Dyadic::from_i128(middle * range).compare(&y) == Ordering::Greater {
            high = middle - 1;
        } else {
            low = middle;
        }
    }
    let place = Dyadic::from_f64(threshold.map_or(0.5, |t| 1.0 - t));
    let at = Dyadic::from_i128(low).add(&place).mul(&Dyadic::from_i128(range));
    let up = i128::from(y.compare(&at) != Ordering::Less);
    (low + up).min(top)
}

#[test]
fn levels_of_other_bits_are_made_exactly() {
    // Samples of 12 bits to 8 and to 16 bits, and of 16 bits to 8: about every place
    // where a level changes, the doubles beside it, and some at random.
    let mut numbers = Numbers(5);
    let real = |value: i128| f64::from(u32::try_from(value).expect("small"));
    for (bits, top) in [(12u32, 255i128), (12, 65535), (16, 255)] {
        let range = (1i128 << bits) - 1;
        let mut samples = vec![0.0, -0.3, real(range), 1e6];
        for _ in 0..400 {
            let k = i128::from(numbers.below(u64::try_from(top).expect("small")));
            // (k + 1/2) range / top, and the doubles about it.
            let near = ((2.0 * real(k) + 1.0) * real(range)) / (2.0 * real(top));
            samples.extend([near.next_down(), near, near.next_up()]);
            let fraction = real(i128::from(numbers.below(1 << 30))) / real(1 << 30);
            samples.push(fraction * real(range));
        }
        let count = samples.len();
        let rounded: Vec<i128> = if top == 255 {
            output::eight_bits(&samples, 1, count, 1, bits, Dither::None)
                .expect("finite")
                .into_iter()
                .map(i128::from)
                .collect()
        } else {
            output::sixteen_bits(&samples, 1, count, 1, bits, Dither::None)
                .expect("finite")
                .into_iter()
                .map(i128::from)
                .collect()
        };
        for (&sample, &level) in samples.iter().zip(&rounded) {
            assert_eq!(
                level,
                exact_level(sample, top, range, None),
                "{sample} of {bits} bits to {top}"
            );
        }
    }
}

#[test]
fn a_picture_is_clipped_to_a_lossless_file_s_intervals() {
    let mut numbers = Numbers(6);
    // Grey, 8 bits, the point transform 2: level u stands for u - 1/2 to u + 7/2.
    let file = lossless_file(&mut numbers, 8, 2, vec![component(1, 1, 1, 0)]);
    let image = Image::read(
        &testing::write(&file).expect("a file"),
        &unround_jpeg::Options::default(),
    )
    .expect("read");
    let Data::Samples(samples) = &file.data else {
        panic!("samples");
    };
    let offsets = [-3.0, -0.5, -0.25, 0.0, 1.5, 3.25, 3.5, 6.0];
    let picture: Vec<f64> = samples[0]
        .iter()
        .zip(offsets.iter().cycle())
        .map(|(&level, &offset)| f64::from(level) + offset)
        .collect();
    let plain = Settings::default();
    let clipped = jpeg_unround::picture::project_lossless(&image, &plain, &picture, 1).expect("projected");
    assert_eq!((clipped.bits, clipped.point_transform, clipped.channels), (8, 2, 1));
    for ((&given, &level), (&made, &excess)) in picture
        .iter()
        .zip(&samples[0])
        .zip(clipped.picture.iter().zip(&clipped.excess[0]))
    {
        let low = (f64::from(level) - 0.5).max(0.0);
        let high = if level == 252 {
            255.0
        } else {
            (f64::from(level) + 3.5).next_down()
        };
        assert_eq!(made, given.clamp(low, high), "{given} for {level}");
        assert_eq!(excess, (low - given).max(given - high).max(0.0), "{given} for {level}");
    }
    // The projection is idempotent, and lies within the intervals.
    let again = jpeg_unround::picture::project_lossless(&image, &plain, &clipped.picture, 1).expect("projected");
    assert_eq!(again.picture, clipped.picture);
    assert!(again.excess[0].iter().all(|&excess| excess == 0.0));
    // In YCbCr, the picture's YCbCr of JFIF: a reconstruction lies within its intervals,
    // to within the rounding of the conversions.
    let three = vec![component(1, 1, 1, 0), component(2, 1, 1, 0), component(3, 1, 1, 0)];
    let file = lossless_file(&mut numbers, 8, 0, three);
    let image = Image::read(
        &testing::write(&file).expect("a file"),
        &unround_jpeg::Options::default(),
    )
    .expect("read");
    let made = rounded::reconstruct_lossless(&image, &settings(Method::Tv), None).expect("made");
    let clipped = jpeg_unround::picture::project_lossless(&image, &plain, &made.picture, 3).expect("projected");
    assert_eq!(clipped.color_space, ColorSpace::YCbCr);
    assert!(clipped.excess.iter().flatten().all(|&excess| excess < 1e-9));
    // A picture of other channels is refused.
    let refused = jpeg_unround::picture::project_lossless(&image, &plain, &made.picture[..13 * 19], 1);
    assert!(matches!(refused, Err(Error::Options(_))), "{refused:?}");
}
