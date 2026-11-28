// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! Binary64 output: TIFF files whose samples are the picture's to the last bit.
//!
//! A reader of baseline TIFF written here from the specification (TIFF 6.0: the
//! header, the IFD and its entries, the strip) reads the files back; the samples are
//! compared as the integers of their bits, so that -0.0 differs from 0.0 and nothing
//! rounds. An ICC profile has to be in the file as it was given, where it goes with
//! the picture, and be left out, with a warning, where it does not.

mod support;

use std::collections::BTreeMap;

use jpeg_unround::tiff;
use support::metadata;
use support::synthetic::Numbers;

/// The entries of the first IFD, by tag: their type, count, and the four bytes of
/// their value or offset.
struct Read {
    entries: BTreeMap<u16, (u16, u32, [u8; 4])>,
    bytes: Vec<u8>,
}

fn u16_at(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([bytes[offset], bytes[offset + 1], bytes[offset + 2], bytes[offset + 3]])
}

fn index(value: u32) -> usize {
    usize::try_from(value).expect("an offset fits")
}

impl Read {
    fn new(bytes: Vec<u8>) -> Self {
        assert_eq!(&bytes[..4], b"II\x2a\x00", "little-endian TIFF");
        let ifd = index(u32_at(&bytes, 4));
        assert_eq!(ifd % 2, 0, "an IFD on a word boundary");
        let count = usize::from(u16_at(&bytes, ifd));
        let mut entries = BTreeMap::new();
        let mut previous = 0;
        for entry in 0..count {
            let at = ifd + 2 + 12 * entry;
            let tag = u16_at(&bytes, at);
            assert!(tag > previous, "the tags in ascending order");
            previous = tag;
            let value = [bytes[at + 8], bytes[at + 9], bytes[at + 10], bytes[at + 11]];
            entries.insert(tag, (u16_at(&bytes, at + 2), u32_at(&bytes, at + 4), value));
        }
        assert_eq!(u32_at(&bytes, ifd + 2 + 12 * count), 0, "one IFD");
        Self { entries, bytes }
    }

    /// The values of a SHORT or LONG entry.
    fn numbers(&self, tag: u16) -> Vec<u32> {
        let (kind, count, value) = self.entries[&tag];
        let count = index(count);
        let size = if kind == 3 { 2 } else { 4 };
        let source: Vec<u8> = if count * size <= 4 {
            value.to_vec()
        } else {
            let offset = index(u32::from_le_bytes(value));
            self.bytes[offset..offset + count * size].to_vec()
        };
        (0..count)
            .map(|item| {
                if kind == 3 {
                    u32::from(u16_at(&source, 2 * item))
                } else {
                    u32_at(&source, 4 * item)
                }
            })
            .collect()
    }

    /// The numerators and denominators of a RATIONAL entry.
    fn rationals(&self, tag: u16) -> Vec<u32> {
        let (kind, count, value) = self.entries[&tag];
        assert_eq!(kind, 5);
        let offset = index(u32::from_le_bytes(value));
        (0..2 * index(count))
            .map(|item| u32_at(&self.bytes, offset + 4 * item))
            .collect()
    }

    /// The bytes of an UNDEFINED entry of more than four.
    fn undefined(&self, tag: u16) -> &[u8] {
        let (kind, count, value) = self.entries[&tag];
        assert_eq!(kind, 7);
        let offset = index(u32::from_le_bytes(value));
        assert_eq!(offset % 2, 0, "a value on a word boundary");
        &self.bytes[offset..offset + index(count)]
    }

    fn samples(&self) -> Vec<u64> {
        let offset = index(self.numbers(273)[0]);
        let length = index(self.numbers(279)[0]);
        self.bytes[offset..offset + length]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&chunk| u64::from_le_bytes(chunk))
            .collect()
    }
}

/// Random binary64 samples, with the values that a careless conversion would change.
fn awkward(count: usize) -> Vec<f64> {
    let mut numbers = Numbers::new(60);
    let mut samples: Vec<f64> = (0..count).map(|_| numbers.uniform(-10.0, 265.0)).collect();
    let special = [
        -0.0,
        0.0,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::MIN_POSITIVE,
        f64::MAX,
        1.0 / 3.0,
        255.0,
        128.0f64.next_up(),
    ];
    for (sample, &value) in samples.iter_mut().zip(&special) {
        *sample = value;
    }
    samples
}

#[test]
fn the_samples_are_written_bit_for_bit() {
    for (height, width, channels) in [(1, 1, 1), (7, 13, 1), (21, 30, 1), (5, 6, 3), (4, 3, 2), (6, 5, 4)] {
        let picture = awkward(height * width * channels);
        let written = tiff::float64(&picture, height, width, channels, tiff::Photometric::Plain, None).expect("a file");
        assert_eq!(written.warning, "");
        let file = Read::new(written.bytes);
        assert!(!file.entries.contains_key(&34675), "no profile");
        let widths = u32::try_from(width).expect("fits");
        let heights = u32::try_from(height).expect("fits");
        let samples = u32::try_from(channels).expect("fits");
        assert_eq!(file.numbers(256), [widths]);
        assert_eq!(file.numbers(257), [heights]);
        assert_eq!(file.numbers(258), vec![64; channels]);
        assert_eq!(file.numbers(259), [1]);
        assert_eq!(file.numbers(262), [if channels >= 3 { 2 } else { 1 }]);
        // Alpha, after gray or RGB, unassociated; nothing extra otherwise.
        if channels == 2 || channels == 4 {
            assert_eq!(file.numbers(338), [2]);
        } else {
            assert!(!file.entries.contains_key(&338));
        }
        assert_eq!(file.numbers(277), [samples]);
        assert_eq!(file.numbers(278), [heights]);
        assert_eq!(file.numbers(284), [1]);
        assert_eq!(file.numbers(339), vec![3; channels]);
        let bits: Vec<u64> = picture.iter().map(|value| value.to_bits()).collect();
        assert_eq!(file.samples(), bits);
    }
}

#[test]
fn ycbcr_is_declared_as_it_is() {
    let picture = awkward(4 * 5 * 3);
    let file = Read::new(
        tiff::float64(&picture, 4, 5, 3, tiff::Photometric::YCbCr { bits: 8 }, None)
            .expect("a file")
            .bytes,
    );
    assert_eq!(file.numbers(262), [6]);
    assert_eq!(file.numbers(530), [1, 1]);
    assert_eq!(file.numbers(531), [1]);
    assert_eq!(file.rationals(529), [299, 1000, 587, 1000, 114, 1000]);
    assert_eq!(file.rationals(532), [0, 1, 255, 1, 128, 1, 255, 1, 128, 1, 255, 1]);
    let bits: Vec<u64> = picture.iter().map(|value| value.to_bits()).collect();
    assert_eq!(file.samples(), bits);
    let error =
        tiff::float64(&picture[..20], 4, 5, 1, tiff::Photometric::YCbCr { bits: 8 }, None).expect_err("refused");
    assert!(error.to_string().contains("three samples"), "{error}");
}

#[test]
fn other_shapes_are_refused() {
    for (samples, height, width, channels) in [(20, 2, 2, 5), (0, 0, 3, 1), (5, 2, 2, 1)] {
        let error = tiff::float64(
            &vec![0.0; samples],
            height,
            width,
            channels,
            tiff::Photometric::Plain,
            None,
        )
        .expect_err("refused");
        assert!(error.to_string().contains("height x width"), "{error}");
    }
}

#[test]
fn the_icc_profile_is_embedded_where_it_goes() {
    // Profiles of an even length and of an odd one, which the IFD after it has to
    // start on a word boundary for; gray and RGB, and Y, Cb and Cr, whose colours
    // are those of RGB.
    for (channels, ycbcr, space, size) in [
        (1, false, b"GRAY", 300),
        (1, false, b"GRAY", 301),
        (3, false, b"RGB ", 1001),
        (3, true, b"RGB ", 998),
    ] {
        let picture = awkward(3 * 7 * channels);
        let profile = metadata::profile(size, *space, 7);
        let written = tiff::float64(
            &picture,
            3,
            7,
            channels,
            if ycbcr {
                tiff::Photometric::YCbCr { bits: 8 }
            } else {
                tiff::Photometric::Plain
            },
            Some(&profile),
        )
        .expect("a file");
        assert_eq!(written.warning, "");
        let file = Read::new(written.bytes);
        assert_eq!(file.entries[&34675].1, u32::try_from(size).expect("fits"));
        assert_eq!(file.undefined(34675), profile.as_slice());
        let bits: Vec<u64> = picture.iter().map(|value| value.to_bits()).collect();
        assert_eq!(file.samples(), bits);
        assert_eq!(
            file.numbers(262),
            [if ycbcr {
                6
            } else if channels == 3 {
                2
            } else {
                1
            }]
        );
    }

    // A profile of another color space than the picture's, or not well formed, is
    // left out with the check's reason.
    let rgb = metadata::profile(400, *b"RGB ", 1);
    let mut broken = rgb.clone();
    broken[36..40].copy_from_slice(b"ascp");
    for (channels, profile) in [(1, &rgb), (3, &metadata::profile(400, *b"GRAY", 1)), (3, &broken)] {
        let picture = awkward(2 * 2 * channels);
        let reason =
            jpeg_unround::png::check_icc(profile, u32::try_from(channels).expect("fits")).expect_err("refused");
        let written = tiff::float64(&picture, 2, 2, channels, tiff::Photometric::Plain, Some(profile)).expect("a file");
        assert_eq!(written.warning, format!("the ICC profile is not written: {reason}"));
        let file = Read::new(written.bytes);
        assert!(!file.entries.contains_key(&34675), "no profile");
        let bits: Vec<u64> = picture.iter().map(|value| value.to_bits()).collect();
        assert_eq!(file.samples(), bits);
    }
}
