// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! The JPEG reader of unround-jpeg on what libFuzzer makes up: every input gives
//! an image or an error, never a panic, within the limits given; an image's arrays
//! are as large as its components say; and the reading that takes warnings for
//! errors gives the same image where the first one warned of nothing, and an error
//! where it did.
#![no_main]
#![forbid(unsafe_code)]

use unround_jpeg::{Image, Options};

fn size(value: u32) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

libfuzzer_sys::fuzz_target!(|bytes: &[u8]| {
    let options = Options {
        max_pixels: 1 << 20,
        max_scans: 64,
        warnings_are_errors: false,
    };
    let Ok(image) = Image::read(bytes, &options) else {
        return;
    };
    assert!(u64::from(image.width()) * u64::from(image.height()) <= options.max_pixels);
    for component in image.components() {
        match (component.coefficients(), component.samples()) {
            (Some(coefficients), None) => assert_eq!(
                coefficients.len(),
                size(component.width_in_blocks()) * size(component.height_in_blocks()) * 64
            ),
            (None, Some(samples)) => assert_eq!(samples.len(), size(component.width()) * size(component.height())),
            _ => panic!("a component holds coefficients or samples, and not both"),
        }
    }
    let strict = Options {
        warnings_are_errors: true,
        ..options
    };
    match Image::read(bytes, &strict) {
        Ok(again) => {
            assert_eq!(image.warnings(), 0);
            assert_eq!(again, image);
        }
        Err(_) => assert!(image.warnings() > 0),
    }
});
