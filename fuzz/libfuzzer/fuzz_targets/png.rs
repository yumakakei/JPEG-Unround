// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! The PNG reader of jpeg-unround on what libFuzzer makes up: every input gives a
//! picture or an error, never a panic, within the limit given; a picture holds as
//! many levels as its size says, each of its bits; and its ICC profile is one that
//! the check takes.
#![no_main]
#![forbid(unsafe_code)]

use jpeg_unround::png;

libfuzzer_sys::fuzz_target!(|bytes: &[u8]| {
    let Ok(picture) = png::read(bytes, 1 << 20) else {
        return;
    };
    assert!(u64::from(picture.width) * u64::from(picture.height) <= 1 << 20);
    let count = [picture.width, picture.height, picture.channels]
        .into_iter()
        .map(|side| usize::try_from(side).unwrap_or(usize::MAX))
        .product::<usize>();
    assert_eq!(picture.samples.len(), count);
    assert!(
        picture
            .samples
            .iter()
            .all(|&level| u32::from(level) < 1 << picture.bits)
    );
    if let Some(profile) = &picture.icc_profile {
        assert_eq!(png::check_icc(profile, picture.channels), Ok(()));
    }
});
