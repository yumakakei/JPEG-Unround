// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! The PNG writer of jpeg-unround on pictures that libFuzzer makes up: its first
//! bytes choose the width and the height (1 to 64), the channels (1 to 4), the bits
//! (8 or 16) and zlib's level, and the rest are the samples, repeated as far as the
//! picture needs. The file written reads back as the same picture.
#![no_main]
#![forbid(unsafe_code)]

use jpeg_unround::png::{self, Png, Samples};

libfuzzer_sys::fuzz_target!(|bytes: &[u8]| {
    let [width, height, channels, depth, level, rest @ ..] = bytes else {
        return;
    };
    let (width, height) = (u32::from(width % 64) + 1, u32::from(height % 64) + 1);
    let channels = u32::from(channels % 4) + 1;
    let sixteen = depth % 2 == 1;
    let compression = Some(level % 10);
    let count = [width, height, channels]
        .into_iter()
        .map(|side| usize::try_from(side).unwrap_or(0))
        .product::<usize>();
    let source = if rest.is_empty() { &[0u8][..] } else { rest };
    let eight: Vec<u8> = source.iter().copied().cycle().take(count).collect();
    let words: Vec<u16> = source
        .chunks(2)
        .map(|pair| u16::from_be_bytes([pair[0], *pair.get(1).unwrap_or(&0)]))
        .cycle()
        .take(count)
        .collect();
    let samples = if sixteen {
        Samples::Sixteen(&words)
    } else {
        Samples::Eight(&eight)
    };
    let picture = Png {
        width,
        height,
        channels,
        samples,
        compression,
        icc_profile: None,
    };
    let written = png::write(&picture).expect("a picture of its size is written");
    let back = png::read(&written.bytes, 0).expect("the file written reads back");
    assert_eq!((back.width, back.height, back.channels), (width, height, channels));
    assert_eq!(back.bits, if sixteen { 16 } else { 8 });
    let expected: Vec<u16> = if sixteen {
        words
    } else {
        eight.into_iter().map(u16::from).collect()
    };
    assert_eq!(back.samples, expected);
});
