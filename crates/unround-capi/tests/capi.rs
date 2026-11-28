// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! The C interface, called as C calls it: its results are the library's to the last
//! bit, a JPEG file's, a PNG file's and a projection's, its observer stops the solver,
//! and what it refuses it says.

#[path = "../../jpeg-unround/tests/support/files.rs"]
#[allow(dead_code, reason = "the tests here use a part of the files")]
mod files;

use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;
use std::slice;

use files::{File, Layout, read_png};
use jpeg_unround::decode::{self, Input, Method, Settings};
use jpeg_unround::png::{Png, Samples};
use jpeg_unround::{colour, orientation, output, pdhg, picture, rounded, tiff};
use unround_capi as capi;
use unround_capi::jpeg::{COLOR_GRAYSCALE, COLOR_RGB};
use unround_capi::{UnroundInput, UnroundRecord, UnroundResult, UnroundSettings};

/// A greyscale file of 20 x 30 samples, and its levels and table.
fn grey_file() -> (Vec<u8>, Vec<i16>, [u16; 64]) {
    let mut table = [0u16; 64];
    for (index, step) in table.iter_mut().enumerate() {
        *step = u16::try_from(8 + index % 8 + index / 8).expect("fits");
    }
    let mut levels = vec![0i16; 3 * 4 * 64];
    let mut state: u32 = 7;
    for (index, level) in levels.iter_mut().enumerate() {
        state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        let draw = i16::try_from((state >> 16) % 21).expect("fits") - 10;
        *level = if index % 64 == 0 {
            3 * draw
        } else if index % 64 < 10 {
            draw / 3
        } else {
            0
        };
    }
    let file = File {
        width: 30,
        height: 20,
        layout: Layout::Grayscale,
        quant_tables: vec![table],
        progressive: false,
        arithmetic: false,
        icc_profile: Vec::new(),
        exif: Vec::new(),
    };
    let data = file.write(slice::from_ref(&levels)).expect("a file");
    (data, levels, table)
}

/// Settings of the interface from options, or the message that refuses them.
fn settings(options: &[&str]) -> Result<*mut UnroundSettings, String> {
    let owned: Vec<CString> = options
        .iter()
        .map(|option| CString::new(*option).expect("no NUL"))
        .collect();
    let pointers: Vec<*const c_char> = owned.iter().map(|option| option.as_ptr()).collect();
    let mut message = [c_char::default(); 512];
    // SAFETY: the pointers lead to NUL-terminated strings that live for the call, and
    // the message buffer has 512 bytes.
    let made = unsafe { capi::unround_settings_new(pointers.len(), pointers.as_ptr(), message.as_mut_ptr(), 512) };
    if made.is_null() {
        // SAFETY: the interface wrote a NUL-terminated message.
        let text = unsafe { CStr::from_ptr(message.as_ptr()) };
        Err(text.to_string_lossy().into_owned())
    } else {
        Ok(made)
    }
}

fn free_settings(made: *mut UnroundSettings) {
    // SAFETY: made came from unround_settings_new and is freed once.
    unsafe { capi::unround_settings_free(made) };
}

/// A decoding through the interface: its status, its result, and its message.
fn decode_with(
    data: &[u8],
    made: *const UnroundSettings,
    observer: capi::UnroundObserver,
    user: *mut c_void,
) -> (i32, *mut UnroundResult, String) {
    let mut result: *mut UnroundResult = ptr::null_mut();
    let mut message = [c_char::default(); 512];
    // SAFETY: data is valid for its length, made are live settings, the observer is null
    // or callable with user, and result and message are valid for writes.
    let status = unsafe {
        capi::unround_decode(
            data.as_ptr(),
            data.len(),
            made,
            observer,
            user,
            &raw mut result,
            message.as_mut_ptr(),
            512,
        )
    };
    // SAFETY: the interface wrote a NUL-terminated message, or left the buffer zeroed.
    let text = unsafe { CStr::from_ptr(message.as_ptr()) };
    (status, result, text.to_string_lossy().into_owned())
}

fn free_result(result: *mut UnroundResult) {
    // SAFETY: result came from the interface and is freed once.
    unsafe { capi::unround_result_free(result) };
}

/// The picture of a result, as a slice with its sizes.
fn picture_of(result: *const UnroundResult) -> (Vec<f64>, u64, u64, u64) {
    let (mut height, mut width, mut channels) = (0u64, 0u64, 0u64);
    // SAFETY: result is a live result, and the sizes are valid for writes.
    let samples = unsafe { capi::unround_result_picture(result, &raw mut height, &raw mut width, &raw mut channels) };
    let count = usize::try_from(height * width * channels).expect("fits");
    // SAFETY: the interface promised count samples, valid while the result lives.
    let values = unsafe { slice::from_raw_parts(samples, count) }.to_vec();
    (values, height, width, channels)
}

#[test]
fn the_versions_are_those_of_the_header() {
    assert_eq!(capi::unround_abi_version(), 7);
    // SAFETY: the version is a NUL-terminated string of static storage.
    let version = unsafe { CStr::from_ptr(capi::unround_version()) };
    assert!(version.to_string_lossy().starts_with("unround "));
}

#[test]
fn settings_are_made_from_the_options_of_the_command_line() {
    let made = settings(&["--method", "tv", "--mu=0.5", "--iterations", "7"]).expect("settings");
    // The options that give the settings, every value of them: those given, and the
    // defaults of the rest.
    // SAFETY: made are live settings; a null buffer of no bytes is allowed.
    let length = unsafe { capi::unround_settings_options(made, ptr::null_mut(), 0) };
    let mut buffer = vec![c_char::default(); length + 1];
    // SAFETY: the buffer has length + 1 bytes.
    let written = unsafe { capi::unround_settings_options(made, buffer.as_mut_ptr(), buffer.len()) };
    assert_eq!(written, length);
    // SAFETY: the interface wrote a NUL-terminated text.
    let text = unsafe { CStr::from_ptr(buffer.as_ptr()) }
        .to_str()
        .expect("ASCII")
        .to_owned();
    assert_eq!(text.len(), length);
    let options: Vec<&str> = text.split(' ').collect();
    for option in [
        "--method=tv",
        "--mu=0.5",
        "--iterations=7",
        "--alpha=1.0",
        "--record-every=10",
    ] {
        assert!(options.contains(&option), "{option} in {text}");
    }
    // The radius of the free samples follows the samples' bits unless it is given.
    assert!(!text.contains("--free-radius"), "{text}");
    let again = settings(&options).expect("the options give settings");
    // SAFETY: as above, with a buffer too short, which is cut.
    let cut = unsafe { capi::unround_settings_options(again, buffer.as_mut_ptr(), 9) };
    assert_eq!(cut, length);
    // SAFETY: as above.
    assert_eq!(unsafe { CStr::from_ptr(buffer.as_ptr()) }.to_bytes(), b"--method");
    // SAFETY: null settings are allowed.
    let none = unsafe { capi::unround_settings_options(ptr::null(), buffer.as_mut_ptr(), 9) };
    assert_eq!(none, 0);
    free_settings(again);
    free_settings(made);
    let refused = settings(&["--alpha", "0", "--format", "pnm", "--bogus"]).expect_err("refused");
    for fragment in [
        "--alpha is positive",
        "--format is an option of the command line",
        "unknown option --bogus",
    ] {
        assert!(refused.contains(fragment), "{fragment} in {refused}");
    }
    let defaults = settings(&[]).expect("settings");
    free_settings(defaults);
}

#[test]
fn a_file_decodes_as_the_library_decodes_it() {
    let (data, _, _) = grey_file();
    for (method, options) in [
        (Method::Mmse, vec!["--method", "mmse"]),
        (Method::Tv, vec!["--method", "tv", "--iterations", "30"]),
        (Method::Tgv, vec!["--method", "tgv", "--iterations", "30"]),
    ] {
        let made = settings(&options).expect("settings");
        let (status, result, message) = decode_with(&data, made, None, ptr::null_mut());
        assert_eq!(status, capi::OK, "{message}");
        let (values, height, width, channels) = picture_of(result);
        assert_eq!((height, width, channels), (20, 30, 1));
        let library = Settings {
            method,
            pdhg: pdhg::Options {
                iterations: Some(30),
                ..pdhg::Options::default()
            },
            ..Settings::default()
        };
        let expected = decode::decode(&data, &library, None).expect("the file decodes");
        assert_eq!(values, expected.picture);
        // SAFETY: result is a live result.
        assert_eq!(unsafe { capi::unround_result_components(result) }, 1);
        let mut count = 0u64;
        // SAFETY: as above, and count is valid for a write.
        let coefficients = unsafe { capi::unround_result_coefficients(result, 0, &raw mut count) };
        // SAFETY: the interface promised count coefficients.
        let coefficients = unsafe { slice::from_raw_parts(coefficients, usize::try_from(count).expect("fits")) };
        assert_eq!(coefficients, expected.coefficients[0].as_slice());
        // SAFETY: as above.
        let beyond = unsafe { capi::unround_result_coefficients(result, 1, &raw mut count) };
        assert!(beyond.is_null());
        let (mut iterations, mut stop) = (0u64, 0i32);
        // SAFETY: as above, and the pointers are valid for writes.
        let solved = unsafe { capi::unround_result_solver(result, &raw mut iterations, &raw mut stop) };
        assert_eq!(solved, i32::from(method != Method::Mmse));
        if method != Method::Mmse {
            assert_eq!((iterations, stop), (30, 2));
        }
        free_result(result);
        free_settings(made);
    }
}

#[test]
fn components_given_as_arrays_solve_as_their_file() {
    let (data, levels, table) = grey_file();
    let made = settings(&["--method", "tv", "--iterations", "20"]).expect("settings");
    let component = capi::UnroundComponent {
        levels: levels.as_ptr(),
        rows: 3,
        columns: 4,
        h_samp_factor: 1,
        v_samp_factor: 1,
        quant_table: table,
    };
    let input = UnroundInput {
        height: 20,
        width: 30,
        color_space: 1,
        count: 1,
        bits: 8,
        adobe_transform: -1,
        components: &raw const component,
    };
    let mut result: *mut UnroundResult = ptr::null_mut();
    // SAFETY: the input's arrays are valid for their sizes, made are live settings, and
    // result is valid for a write.
    let status = unsafe {
        capi::unround_solve(
            &raw const input,
            made,
            None,
            ptr::null_mut(),
            &raw mut result,
            ptr::null_mut(),
            0,
        )
    };
    assert_eq!(status, capi::OK);
    let (from_arrays, ..) = picture_of(result);
    let (status, from_file, message) = decode_with(&data, made, None, ptr::null_mut());
    assert_eq!(status, capi::OK, "{message}");
    assert_eq!(from_arrays, picture_of(from_file).0);
    free_result(result);
    free_result(from_file);
    free_settings(made);
}

/// Counts the records it is given, and stops the solver at the second.
unsafe extern "C" fn stop_at_the_second(user: *mut c_void, record: *const UnroundRecord) -> i32 {
    // SAFETY: the test gives a pointer to a u64 as user.
    let seen = unsafe { &mut *user.cast::<u64>() };
    // SAFETY: the interface gives a record valid for the call.
    let record = unsafe { &*record };
    assert_eq!((record.channels, record.height, record.width), (1, 24, 32));
    // SAFETY: the canvas has channels x height x width samples, valid for the call.
    let canvas = unsafe { slice::from_raw_parts(record.canvas, 24 * 32) };
    assert!(canvas.iter().all(|sample| sample.is_finite()));
    *seen += 1;
    i32::from(*seen == 2)
}

#[test]
fn an_observer_follows_the_records_and_stops_the_solver() {
    let (data, _, _) = grey_file();
    let made = settings(&["--method", "tgv", "--iterations", "100", "--record-every", "5"]).expect("settings");
    let mut seen = 0u64;
    let (status, result, message) = decode_with(&data, made, Some(stop_at_the_second), (&raw mut seen).cast());
    assert_eq!(status, capi::OK, "{message}");
    assert_eq!(seen, 2);
    let (mut iterations, mut stop) = (0u64, 0i32);
    // SAFETY: result is a live result, and the pointers are valid for writes.
    unsafe { capi::unround_result_solver(result, &raw mut iterations, &raw mut stop) };
    assert_eq!((iterations, stop), (10, 3));
    let mut count = 0u64;
    // SAFETY: as above.
    let recorded = unsafe { capi::unround_result_record_iterations(result, &raw mut count) };
    // SAFETY: the interface promised count iterations.
    let recorded = unsafe { slice::from_raw_parts(recorded, usize::try_from(count).expect("fits")) };
    assert_eq!(recorded, [0, 5, 10]);
    // SAFETY: as above.
    let scaling = unsafe { capi::unround_result_record_values(result, 3, &raw mut count) };
    assert!(!scaling.is_null() && count == 3);
    // SAFETY: as above; a which that is not there gives null.
    assert!(unsafe { capi::unround_result_record_values(result, 9, &raw mut count) }.is_null());
    free_result(result);
    free_settings(made);
}

/// An RGBA picture of 12 x 17 pixels of 8 bits, ramps in every channel, and its PNG
/// file.
fn rgba_file() -> (Vec<u8>, Vec<u8>) {
    let mut levels = Vec::with_capacity(12 * 17 * 4);
    for i in 0..12u8 {
        for j in 0..17u8 {
            levels.extend([30 + 3 * j, 90 + 2 * i, 160 + i + j, 200 + 2 * j]);
        }
    }
    let png = Png {
        width: 17,
        height: 12,
        channels: 4,
        samples: Samples::Eight(&levels),
        compression: None,
        icc_profile: None,
    };
    (jpeg_unround::png::write(&png).expect("a file").bytes, levels)
}

/// `count` values at a pointer of the interface.
fn values<T: Copy>(pointer: *const T, count: u64) -> Vec<T> {
    assert!(!pointer.is_null());
    // SAFETY: the interface promised count values, valid while the result lives.
    unsafe { slice::from_raw_parts(pointer, usize::try_from(count).expect("fits")) }.to_vec()
}

/// A solver of a result as the interface says it: whether there was one, its
/// iterations and stop, and the iterations and primal values of its records.
fn solver_of(result: *const UnroundResult, alpha: bool) -> (i32, u64, i32, Vec<u64>, Vec<f64>) {
    let (mut iterations, mut stop, mut count) = (0u64, 0i32, 0u64);
    let (there, recorded, primal) = if alpha {
        // SAFETY: result is a live result, and the pointers are valid for writes.
        let there = unsafe { capi::unround_result_alpha_solver(result, &raw mut iterations, &raw mut stop) };
        // SAFETY: as above.
        let recorded = unsafe { capi::unround_result_alpha_record_iterations(result, &raw mut count) };
        // SAFETY: as above.
        let primal = unsafe { capi::unround_result_alpha_record_values(result, 1, ptr::null_mut()) };
        (there, recorded, primal)
    } else {
        // SAFETY: as above.
        let there = unsafe { capi::unround_result_solver(result, &raw mut iterations, &raw mut stop) };
        // SAFETY: as above.
        let recorded = unsafe { capi::unround_result_record_iterations(result, &raw mut count) };
        // SAFETY: as above.
        let primal = unsafe { capi::unround_result_record_values(result, 1, ptr::null_mut()) };
        (there, recorded, primal)
    };
    if there == 0 {
        assert!(recorded.is_null() && primal.is_null());
        return (0, 0, 0, Vec::new(), Vec::new());
    }
    (there, iterations, stop, values(recorded, count), values(primal, count))
}

/// The warning of a result, as the interface gives it.
fn warning_of(result: *const UnroundResult) -> String {
    // SAFETY: result is a live result.
    let warning = unsafe { capi::unround_result_warning(result) };
    assert!(!warning.is_null());
    // SAFETY: the interface promised a NUL-terminated string, valid while the result lives.
    let text = unsafe { CStr::from_ptr(warning) };
    text.to_string_lossy().into_owned()
}

/// What a result says of its file: its format, its bits, its colour space, its EXIF
/// orientation and its components.
fn file_of(result: *const UnroundResult) -> (i32, i32, i32, i32, u64) {
    // SAFETY: result is null or a live result, for each call.
    let format = unsafe { capi::unround_result_format(result) };
    // SAFETY: as above.
    let bits = unsafe { capi::unround_result_bits(result) };
    // SAFETY: as above.
    let space = unsafe { capi::unround_result_color_space(result) };
    // SAFETY: as above.
    let orientation = unsafe { capi::unround_result_exif_orientation(result) };
    // SAFETY: as above.
    let components = unsafe { capi::unround_result_components(result) };
    (format, bits, space, orientation, components)
}

#[test]
fn a_png_file_reconstructs_as_the_library_reconstructs_it() {
    let (data, levels) = rgba_file();
    for (method, options) in [
        (Method::Tgv, vec!["--iterations", "40"]),
        (Method::Tv, vec!["--method", "tv", "--iterations", "40"]),
    ] {
        let made = settings(&options).expect("settings");
        let (status, result, message) = decode_with(&data, made, None, ptr::null_mut());
        assert_eq!(status, capi::OK, "{message}");
        let library = Settings {
            method,
            pdhg: pdhg::Options {
                iterations: Some(40),
                ..pdhg::Options::default()
            },
            ..Settings::default()
        };
        let expected = rounded::reconstruct(&data, &library, None).expect("the file is reconstructed");
        let (picture, height, width, channels) = picture_of(result);
        assert_eq!((height, width, channels), (12, 17, 4));
        assert_eq!(picture, expected.picture);
        assert_eq!(file_of(result), (capi::FORMAT_PNG, 8, COLOR_RGB, 0, 0));
        // The planes: the colours', then the alpha's, each the picture's channel.
        let alpha = expected.alpha.as_ref().expect("the file has alpha");
        let mut count = 0u64;
        // SAFETY: result is a live result, and count is valid for a write.
        let planes = values(unsafe { capi::unround_result_planes(result, &raw mut count) }, count);
        assert_eq!(
            planes,
            [expected.colours.picture.as_slice(), alpha.picture.as_slice()].concat()
        );
        let size = 12 * 17;
        for (index, sample) in picture.iter().enumerate() {
            assert_eq!(planes[(index % 4) * size + index / 4].to_bits(), sample.to_bits());
        }
        let (mut layers, mut rows, mut columns) = (0u64, 0u64, 0u64);
        // SAFETY: as above.
        let canvas = unsafe { capi::unround_result_canvas(result, &raw mut layers, &raw mut rows, &raw mut columns) };
        assert_eq!((layers, rows, columns), (4, 12, 17));
        assert_eq!(values(canvas, layers * rows * columns), planes);
        // No components, no profile, no warning.
        // SAFETY: as above.
        let coefficients = unsafe { capi::unround_result_coefficients(result, 0, &raw mut count) };
        // SAFETY: as above.
        let problem = unsafe { capi::unround_result_problem(result, 0, 0, &raw mut count) };
        let none = ptr::null_mut();
        // SAFETY: as above; null pointers are not written.
        let component = unsafe { capi::unround_result_component(result, 0, none, none, none, none) };
        // SAFETY: as above.
        let profile = unsafe { capi::unround_result_icc_profile(result, &raw mut count) };
        assert!(coefficients.is_null() && problem.is_null() && profile.is_null());
        assert_eq!(component, capi::ERROR_ARGUMENT);
        assert_eq!(warning_of(result), "");
        // The colours' solver and the alpha's, as the library's.
        let colours = solver_of(result, false);
        assert_eq!(
            (colours.0, colours.1, colours.3, colours.4),
            (
                1,
                expected.colours.iterations,
                expected.colours.history.iterations.clone(),
                expected.colours.history.primal.clone()
            )
        );
        let alone = solver_of(result, true);
        assert_eq!(
            (alone.0, alone.1, alone.3, alone.4),
            (
                1,
                alpha.iterations,
                alpha.history.iterations.clone(),
                alpha.history.primal.clone()
            )
        );
        // Rounded to 8 bits, the result gives back the file's levels.
        let back = output::eight_bits(&picture, 12, 17, 4, 8, output::Dither::None).expect("finite samples");
        assert_eq!(back, levels);
        free_result(result);
        free_settings(made);
    }
    // A JPEG file's result says so, and has no alpha.
    let (jpeg, _, _) = grey_file();
    let made = settings(&["--method", "mmse"]).expect("settings");
    let (status, result, message) = decode_with(&jpeg, made, None, ptr::null_mut());
    assert_eq!(status, capi::OK, "{message}");
    assert_eq!(file_of(result), (capi::FORMAT_JPEG, 8, COLOR_GRAYSCALE, 0, 1));
    assert_eq!(solver_of(result, true).0, 0);
    assert_eq!(warning_of(result), "");
    free_result(result);
    free_settings(made);
    // A null result has no format, no bits and no warning.
    assert_eq!(file_of(ptr::null()), (0, 0, 0, 0, 0));
    // SAFETY: null is what is asked about; nothing is read.
    assert!(unsafe { capi::unround_result_warning(ptr::null()) }.is_null());
}

/// A projection through the interface: its status, its result, and its message.
fn project_with(
    data: &[u8],
    made: *const UnroundSettings,
    samples: &[f64],
    size: (u64, u64, u64),
) -> (i32, *mut UnroundResult, String) {
    let mut result: *mut UnroundResult = ptr::null_mut();
    let mut message = [c_char::default(); 512];
    // SAFETY: data and samples are valid for their lengths, which the sizes do not
    // exceed where the call is to succeed; made are live settings; result and message
    // are valid for writes.
    let status = unsafe {
        capi::unround_project(
            data.as_ptr(),
            data.len(),
            made,
            samples.as_ptr(),
            size.0,
            size.1,
            size.2,
            &raw mut result,
            message.as_mut_ptr(),
            512,
        )
    };
    // SAFETY: the interface wrote a NUL-terminated message, or left the buffer zeroed.
    let text = unsafe { CStr::from_ptr(message.as_ptr()) };
    (status, result, text.to_string_lossy().into_owned())
}

#[test]
fn a_picture_is_measured_and_projected_as_the_library_does_it() {
    let (data, _, _) = grey_file();
    let made = settings(&[]).expect("settings");
    let mmse = Settings {
        method: Method::Mmse,
        ..Settings::default()
    };
    let mut given = decode::decode(&data, &mmse, None).expect("the file decodes").picture;
    given[7 * 30 + 11] += 1500.0;
    let (status, result, message) = project_with(&data, made, &given, (20, 30, 1));
    assert_eq!(status, capi::OK, "{message}");
    let input = Input::read(&data, &unround_jpeg::Options::default()).expect("the file is read");
    let expected = picture::project(&input, &Settings::default(), &given, 1).expect("a projection");
    let (projected, height, width, channels) = picture_of(result);
    assert_eq!((height, width, channels), (20, 30, 1));
    assert_eq!(projected, expected.decoded.picture);
    let mut count = 0u64;
    // SAFETY: result is a live result, and count is valid for a write.
    let excess = values(unsafe { capi::unround_result_excess(result, 0, &raw mut count) }, count);
    assert_eq!(excess, expected.excess[0]);
    assert!(excess.iter().any(|&value| value > 0.0));
    // SAFETY: as above; a component that is not there gives null.
    assert!(unsafe { capi::unround_result_excess(result, 1, &raw mut count) }.is_null());
    assert_eq!(file_of(result), (capi::FORMAT_JPEG, 8, COLOR_GRAYSCALE, 0, 1));
    assert_eq!(solver_of(result, false).0, 0);
    free_result(result);
    // A reconstruction's result has no excess.
    let (status, decoded, message) = decode_with(&data, made, None, ptr::null_mut());
    assert_eq!(status, capi::OK, "{message}");
    // SAFETY: decoded is a live result, and count is valid for a write.
    assert!(unsafe { capi::unround_result_excess(decoded, 0, &raw mut count) }.is_null());
    free_result(decoded);
    // What is refused: a picture of another size or of other channels, and a PNG file.
    for size in [(19, 30, 1), (20, 30, 3)] {
        let samples = vec![0.0; 20 * 30 * 3];
        let (status, result, message) = project_with(&data, made, &samples, size);
        assert_eq!(status, capi::ERROR_OPTIONS, "{message}");
        assert!(result.is_null() && !message.is_empty());
    }
    let (png, _) = rgba_file();
    let (status, result, message) = project_with(&png, made, &given, (20, 30, 1));
    assert_eq!(status, capi::ERROR_OPTIONS, "{message}");
    assert!(result.is_null());
    free_settings(made);
}

/// Counts the records of the colours (3 channels) and of the alpha (1).
unsafe extern "C" fn count_by_channels(user: *mut c_void, record: *const UnroundRecord) -> i32 {
    // SAFETY: the test gives a pointer to two u64 as user.
    let seen = unsafe { &mut *user.cast::<[u64; 2]>() };
    // SAFETY: the interface gives a record valid for the call.
    let record = unsafe { &*record };
    assert_eq!((record.height, record.width), (12, 17));
    match record.channels {
        3 => seen[0] += 1,
        1 => seen[1] += 1,
        other => panic!("a record of {other} channels"),
    }
    0
}

#[test]
fn an_observer_follows_the_colours_and_the_alpha() {
    let (data, _) = rgba_file();
    let made = settings(&["--iterations", "20", "--tolerance", "0", "--record-every", "5"]).expect("settings");
    let mut seen = [0u64; 2];
    let (status, result, message) = decode_with(&data, made, Some(count_by_channels), (&raw mut seen).cast());
    assert_eq!(status, capi::OK, "{message}");
    // Records at 5, 10, 15 and 20 of each, after the first at 0.
    assert_eq!(seen, [4, 4]);
    free_result(result);
    free_settings(made);
}

#[test]
fn a_jpeg_file_cut_short_is_read_with_a_warning() {
    let (data, _, _) = grey_file();
    let cut = &data[..data.len() - 40];
    let made = settings(&["--method", "mmse"]).expect("settings");
    let (status, result, message) = decode_with(cut, made, None, ptr::null_mut());
    assert_eq!(status, capi::OK, "{message}");
    let warning = warning_of(result);
    assert!(warning.contains("its data ends within it"), "{warning}");
    free_result(result);
    free_settings(made);
    // As an error where warnings are.
    let strict = settings(&["--method", "mmse", "--warnings-are-errors"]).expect("settings");
    let (status, result, message) = decode_with(cut, strict, None, ptr::null_mut());
    assert_eq!(status, capi::ERROR_READ, "{message}");
    assert!(result.is_null());
    free_settings(strict);
}

#[test]
fn what_is_refused_is_said() {
    let made = settings(&[]).expect("settings");
    let (status, result, message) = decode_with(b"not a JPEG file", made, None, ptr::null_mut());
    assert_eq!(status, capi::ERROR_READ);
    assert!(result.is_null());
    assert!(message.contains("not a JPEG file"), "{message}");
    // SAFETY: null pointers are what is being refused; nothing is read or written.
    let status = unsafe {
        capi::unround_decode(
            ptr::null(),
            0,
            made,
            None,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            0,
        )
    };
    assert_eq!(status, capi::ERROR_ARGUMENT);
    // A message cut short keeps whole characters, and its NUL.
    let mut short = [c_char::try_from(b'x').expect("an ASCII letter fits"); 5];
    // SAFETY: the buffer has 5 bytes.
    let status = unsafe {
        capi::unround_decode(
            ptr::null(),
            0,
            made,
            None,
            ptr::null_mut(),
            ptr::null_mut(),
            short.as_mut_ptr(),
            5,
        )
    };
    assert_eq!(status, capi::ERROR_ARGUMENT);
    assert_eq!(short[4], 0);
    free_settings(made);
    // What a PNG file does not take: a method other than TV and TGV, and the data
    // term's options other than --mu and --slack.
    let (png, _) = rgba_file();
    for options in [["--method", "mmse"], ["--centres", "mmse"]] {
        let made = settings(&options).expect("settings");
        let (status, result, message) = decode_with(&png, made, None, ptr::null_mut());
        assert_eq!(status, capi::ERROR_OPTIONS, "{message}");
        assert!(result.is_null() && !message.is_empty());
        free_settings(made);
    }
    // SAFETY: freeing null does nothing.
    unsafe { capi::unround_result_free(ptr::null_mut()) };
}

#[test]
fn the_writers_and_the_conversion_are_the_library_s() {
    let samples: Vec<f64> = (0..2 * 3 * 3).map(|index| f64::from(index) * 17.25 - 20.0).collect();
    for ycbcr in [0, 1] {
        let (mut bytes, mut size) = (ptr::null_mut::<u8>(), 0u64);
        // SAFETY: samples has 2 x 3 x 3 doubles, and bytes and size are valid for writes.
        let status = unsafe {
            capi::unround_tiff(
                samples.as_ptr(),
                2,
                3,
                3,
                ycbcr,
                8,
                ptr::null(),
                0,
                &raw mut bytes,
                &raw mut size,
                ptr::null_mut(),
                0,
            )
        };
        assert_eq!(status, capi::OK);
        // SAFETY: the interface handed over size bytes.
        let written = unsafe { slice::from_raw_parts(bytes, usize::try_from(size).expect("fits")) }.to_vec();
        assert_eq!(
            written,
            tiff::float64(
                &samples,
                2,
                3,
                3,
                if ycbcr == 1 {
                    tiff::Photometric::YCbCr { bits: 8 }
                } else {
                    tiff::Photometric::Plain
                },
                None
            )
            .expect("a file")
            .bytes
        );
        // SAFETY: the bytes are freed once, with their size.
        unsafe { capi::unround_bytes_free(bytes, size) };
    }
    for (dither, made) in [
        (capi::DITHER_NONE, output::Dither::None),
        (capi::DITHER_BLUE_NOISE, output::Dither::BlueNoise),
        (capi::DITHER_BLUE_NOISE_TOGETHER, output::Dither::BlueNoiseTogether),
    ] {
        let (mut bytes, mut size) = (ptr::null_mut::<u8>(), 0u64);
        // SAFETY: as above.
        let status = unsafe {
            capi::unround_pnm(
                samples.as_ptr(),
                2,
                3,
                3,
                8,
                1,
                dither,
                &raw mut bytes,
                &raw mut size,
                ptr::null_mut(),
                0,
            )
        };
        assert_eq!(status, capi::OK);
        // SAFETY: as above.
        let written = unsafe { slice::from_raw_parts(bytes, usize::try_from(size).expect("fits")) }.to_vec();
        let depth = output::Depth {
            sixteen: true,
            dither: made,
        };
        assert_eq!(written, output::pnm(&samples, 2, 3, 3, 8, depth).expect("a file"));
        // SAFETY: as above.
        unsafe { capi::unround_bytes_free(bytes, size) };
    }
    // A dither that is none of them is refused.
    let (mut bytes, mut size) = (ptr::null_mut::<u8>(), 0u64);
    // SAFETY: as above.
    let status = unsafe {
        capi::unround_pnm(
            samples.as_ptr(),
            2,
            3,
            3,
            8,
            0,
            3,
            &raw mut bytes,
            &raw mut size,
            ptr::null_mut(),
            0,
        )
    };
    assert_eq!(status, capi::ERROR_OPTIONS);
    assert!(bytes.is_null());
    let mut rgb = vec![0.0; samples.len()];
    // SAFETY: both arrays have 3 x 2 x 3 doubles.
    let status = unsafe { capi::unround_to_rgb(samples.as_ptr(), 2, 3, 8, rgb.as_mut_ptr()) };
    assert_eq!(status, capi::OK);
    assert_eq!(rgb, colour::to_rgb(&samples, 2, 3, 8).expect("planes"));
    let mut back = vec![0.0; samples.len()];
    // SAFETY: as above.
    let status = unsafe { capi::unround_to_ycbcr(rgb.as_ptr(), 2, 3, 8, back.as_mut_ptr()) };
    assert_eq!(status, capi::OK);
    assert_eq!(back, colour::to_ycbcr(&rgb, 2, 3, 8).expect("a picture"));
}

#[test]
fn the_command_line_runs_through_the_interface() {
    let arguments = [
        CString::new("--alpha").expect("no NUL"),
        CString::new("0").expect("no NUL"),
    ];
    let pointers: Vec<*const c_char> = arguments.iter().map(|argument| argument.as_ptr()).collect();
    // SAFETY: the pointers lead to NUL-terminated strings that live for the call.
    assert_eq!(unsafe { capi::unround_main(pointers.len(), pointers.as_ptr()) }, 2);
}

/// A well-formed ICC profile of version 2, a monitor's, of the data color space
/// given: its header, one tag, and the tag's data.
fn profile(size: usize, space: [u8; 4]) -> Vec<u8> {
    let mut bytes: Vec<u8> = (0..size)
        .map(|index| u8::try_from(index % 241).expect("fits"))
        .collect();
    bytes[..132].fill(0);
    let put = |bytes: &mut Vec<u8>, at: usize, value: u32| bytes[at..at + 4].copy_from_slice(&value.to_be_bytes());
    put(&mut bytes, 0, u32::try_from(size).expect("a small profile"));
    bytes[8] = 2;
    bytes[12..16].copy_from_slice(b"mntr");
    bytes[16..20].copy_from_slice(&space);
    bytes[20..24].copy_from_slice(b"XYZ ");
    bytes[36..40].copy_from_slice(b"acsp");
    put(&mut bytes, 68, 0x0000_F6D6);
    put(&mut bytes, 72, 0x0001_0000);
    put(&mut bytes, 76, 0x0000_D32D);
    put(&mut bytes, 128, 1);
    bytes[132..136].copy_from_slice(b"desc");
    put(&mut bytes, 136, 144);
    put(&mut bytes, 140, u32::try_from(size - 144).expect("a small profile"));
    bytes
}

/// The bytes a writer of the interface handed over, freed; and its message.
fn taken(bytes: *mut u8, size: u64, message: &[c_char]) -> (Vec<u8>, String) {
    // SAFETY: the interface handed over size bytes at bytes.
    let file = unsafe { slice::from_raw_parts(bytes, usize::try_from(size).expect("fits")) }.to_vec();
    // SAFETY: the bytes are freed once, with their size.
    unsafe { capi::unround_bytes_free(bytes, size) };
    // SAFETY: the interface wrote a NUL-terminated message into the buffer.
    let text = unsafe { CStr::from_ptr(message.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    (file, text)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "each call of the interface takes its every argument, one to a line"
)]
fn png_and_the_icc_profile_are_the_library_s() {
    let samples: Vec<f64> = (0..4 * 5 * 3).map(|index| f64::from(index) * 4.5 - 7.0).collect();
    let rgb = profile(420, *b"RGB ");
    let gray = profile(420, *b"GRAY");
    for (icc, sixteen, dither, compression) in [
        (None, 0, capi::DITHER_BLUE_NOISE, -1),
        (Some(&rgb), 1, capi::DITHER_NONE, 9),
        (Some(&gray), 0, capi::DITHER_BLUE_NOISE_TOGETHER, 0),
    ] {
        let (mut bytes, mut size) = (ptr::null_mut::<u8>(), 0u64);
        let mut message: [c_char; 256] = [1; 256];
        let (pointer, length) = icc.map_or((ptr::null(), 0), |icc| (icc.as_ptr(), icc.len()));
        // SAFETY: samples has 4 x 5 x 3 doubles, the profile its length, and bytes,
        // size and message are valid for writes, message for 256 bytes.
        let status = unsafe {
            capi::unround_png(
                samples.as_ptr(),
                4,
                5,
                3,
                8,
                sixteen,
                dither,
                compression,
                pointer,
                u64::try_from(length).expect("fits"),
                &raw mut bytes,
                &raw mut size,
                message.as_mut_ptr(),
                256,
            )
        };
        assert_eq!(status, capi::OK);
        let (file, warning) = taken(bytes, size, &message);
        let depth = output::Depth {
            sixteen: sixteen == 1,
            dither: match dither {
                capi::DITHER_NONE => output::Dither::None,
                capi::DITHER_BLUE_NOISE => output::Dither::BlueNoise,
                _ => output::Dither::BlueNoiseTogether,
            },
        };
        let expected = output::png(
            &samples,
            4,
            5,
            3,
            8,
            depth,
            u8::try_from(compression).ok(),
            icc.map(Vec::as_slice),
        )
        .expect("a file");
        assert_eq!((file.clone(), warning), (expected.bytes, expected.warning.clone()));
        let back = read_png(&file).expect("a PNG file");
        assert_eq!(back.icc_profile.as_ref(), icc.filter(|_| expected.warning.is_empty()));

        // TIFF takes the profile as PNG does.
        let (mut bytes, mut size) = (ptr::null_mut::<u8>(), 0u64);
        // SAFETY: as above.
        let status = unsafe {
            capi::unround_tiff(
                samples.as_ptr(),
                4,
                5,
                3,
                0,
                8,
                pointer,
                u64::try_from(length).expect("fits"),
                &raw mut bytes,
                &raw mut size,
                message.as_mut_ptr(),
                256,
            )
        };
        assert_eq!(status, capi::OK);
        let written =
            tiff::float64(&samples, 4, 5, 3, tiff::Photometric::Plain, icc.map(Vec::as_slice)).expect("a file");
        assert_eq!(taken(bytes, size, &message), (written.bytes, written.warning));
    }

    // A level out of range is refused, and said.
    let (mut bytes, mut size) = (ptr::null_mut::<u8>(), 0u64);
    let mut message: [c_char; 256] = [0; 256];
    // SAFETY: as above.
    let status = unsafe {
        capi::unround_png(
            samples.as_ptr(),
            4,
            5,
            3,
            8,
            0,
            capi::DITHER_BLUE_NOISE,
            10,
            ptr::null(),
            0,
            &raw mut bytes,
            &raw mut size,
            message.as_mut_ptr(),
            256,
        )
    };
    assert_eq!(status, capi::ERROR_OPTIONS);
    assert!(bytes.is_null());
    // SAFETY: the interface wrote a NUL-terminated message.
    let text = unsafe { CStr::from_ptr(message.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    assert!(text.contains("0 to 9"), "{text}");
}

#[test]
fn the_check_of_a_profile_is_the_library_s() {
    let gray = profile(420, *b"GRAY");
    let mut reason: [c_char; 256] = [0; 256];
    // SAFETY: the profile has its length, and reason 256 writable bytes.
    let accepted = unsafe {
        capi::jpeg::unround_check_icc(
            gray.as_ptr(),
            u64::try_from(gray.len()).expect("fits"),
            3,
            reason.as_mut_ptr(),
            256,
        )
    };
    assert_eq!(accepted, 0);
    // SAFETY: the interface wrote a NUL-terminated reason.
    let reason = unsafe { CStr::from_ptr(reason.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    assert_eq!(Err(reason), jpeg_unround::png::check_icc(&gray, 3));
}

#[test]
fn a_picture_turns_as_the_library_turns_it() {
    let samples: Vec<f64> = (0..3 * 4 * 3).map(|index| f64::from(index) + 0.25).collect();
    for orientation_value in 0..=8 {
        let mut turned = vec![0.0; samples.len()];
        let (mut height, mut width) = (0u64, 0u64);
        // SAFETY: both arrays have 3 x 4 x 3 doubles, and the sizes are valid for writes.
        let status = unsafe {
            capi::unround_orient(
                samples.as_ptr(),
                3,
                4,
                3,
                orientation_value,
                turned.as_mut_ptr(),
                &raw mut height,
                &raw mut width,
                ptr::null_mut(),
                0,
            )
        };
        assert_eq!(status, capi::OK);
        let expected = orientation::oriented(&samples, 3, 4, 3, orientation_value).expect("a picture");
        assert_eq!(turned, expected.samples);
        let size = |value: usize| u64::try_from(value).expect("fits");
        assert_eq!((height, width), (size(expected.height), size(expected.width)));
    }
    let mut turned = vec![0.0; samples.len()];
    let mut message: [c_char; 128] = [0; 128];
    // SAFETY: as above, with a message of 128 bytes.
    let status = unsafe {
        capi::unround_orient(
            samples.as_ptr(),
            3,
            4,
            3,
            9,
            turned.as_mut_ptr(),
            ptr::null_mut(),
            ptr::null_mut(),
            message.as_mut_ptr(),
            128,
        )
    };
    assert_eq!(status, capi::ERROR_OPTIONS);
    // SAFETY: the interface wrote a NUL-terminated message.
    let text = unsafe { CStr::from_ptr(message.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    assert!(text.contains("1 to 8"), "{text}");
}

#[test]
fn a_lossless_file_and_a_file_of_inks_say_what_they_are() {
    use unround_jpeg::testing::{self, Component, Data, Entropy, File, Process};
    let one = |id| Component {
        id,
        h: 1,
        v: 1,
        quant_slot: 0,
    };
    // A lossless file of 12 bits and the point transform 2: format 3, its own bits.
    let mut file = File {
        width: 9,
        height: 7,
        precision: 12,
        components: vec![one(1)],
        quant_tables: [None; 4],
        process: Process::Lossless {
            predictor: 2,
            point_transform: 2,
            interleaved: true,
        },
        entropy: Entropy::Huffman { optimized: true },
        ..File::default()
    };
    file.data = Data::Samples(vec![(0..63).map(|index| (index * 52) % 4096).collect()]);
    let data = testing::write(&file).expect("a file");
    let made = settings(&["--method", "tv", "--iterations", "10"]).expect("settings");
    let (status, result, message) = decode_with(&data, made, None, ptr::null_mut());
    assert_eq!(status, capi::OK, "{message}");
    assert_eq!(file_of(result), (capi::FORMAT_LOSSLESS, 12, COLOR_GRAYSCALE, 0, 0));
    free_result(result);
    free_settings(made);
    // A file of four components with Adobe's segment: its inks.
    let mut file = File {
        width: 9,
        height: 7,
        components: (1..=4).map(one).collect(),
        adobe_transform: Some(0),
        process: Process::Sequential { interleaved: true },
        ..File::default()
    };
    let blocks = testing::blocks(&file);
    file.data = Data::Coefficients(
        blocks
            .iter()
            .map(|&(across, down)| vec![0; across * down * 64])
            .collect(),
    );
    let data = testing::write(&file).expect("a file");
    let made = settings(&["--method", "mmse"]).expect("settings");
    let (status, result, message) = decode_with(&data, made, None, ptr::null_mut());
    assert_eq!(status, capi::OK, "{message}");
    assert_eq!(
        file_of(result),
        (capi::FORMAT_JPEG, 8, unround_capi::jpeg::COLOR_CMYK, 0, 4)
    );
    let (mut height, mut width, mut channels) = (0, 0, 0);
    // SAFETY: result is live, and the sizes are valid for writes.
    let picture = unsafe { capi::unround_result_picture(result, &raw mut height, &raw mut width, &raw mut channels) };
    assert_eq!((height, width, channels), (7, 9, 4));
    // SAFETY: the picture holds height x width x channels doubles while the result lives.
    let inks = unsafe { slice::from_raw_parts(picture, 7 * 9 * 4) };
    // Every level 0: the middle, 128, complemented.
    assert!(inks.iter().all(|&ink| (ink - 127.0).abs() < 1e-9), "{:?}", &inks[..4]);
    free_result(result);
    free_settings(made);
}

#[test]
fn a_picture_is_projected_onto_a_lossless_file_s_samples() {
    use unround_jpeg::testing::{self, Component, Data, Entropy, File, Process};
    let mut file = File {
        width: 5,
        height: 3,
        precision: 8,
        components: vec![Component {
            id: 1,
            h: 1,
            v: 1,
            quant_slot: 0,
        }],
        quant_tables: [None; 4],
        process: Process::Lossless {
            predictor: 1,
            point_transform: 0,
            interleaved: true,
        },
        entropy: Entropy::Huffman { optimized: true },
        ..File::default()
    };
    file.data = Data::Samples(vec![(0..15).map(|index| index * 17).collect()]);
    let data = testing::write(&file).expect("a file");
    let picture: Vec<f64> = (0..15)
        .map(|index| f64::from(index * 17) + if index == 7 { -2.0 } else { 0.25 })
        .collect();
    let made = settings(&[]).expect("settings");
    let mut result: *mut UnroundResult = ptr::null_mut();
    let mut message = vec![c_char::default(); 512];
    // SAFETY: the data, the picture and the message are valid for their sizes, made are
    // live settings, and result is valid for a write.
    let status = unsafe {
        capi::unround_project(
            data.as_ptr(),
            data.len(),
            made,
            picture.as_ptr(),
            3,
            5,
            1,
            &raw mut result,
            message.as_mut_ptr(),
            message.len(),
        )
    };
    assert_eq!(status, capi::OK);
    assert_eq!(file_of(result), (capi::FORMAT_LOSSLESS, 8, COLOR_GRAYSCALE, 0, 0));
    let mut count = 0;
    // SAFETY: result is live, and count is valid for a write.
    let excess = unsafe { capi::unround_result_excess(result, 0, &raw mut count) };
    assert_eq!(count, 15);
    // SAFETY: the excess holds count doubles while the result lives.
    let excess = unsafe { slice::from_raw_parts(excess, 15) };
    assert_eq!(excess.iter().filter(|&&value| value > 0.0).count(), 1);
    assert!((excess[7] - 1.5).abs() < 1e-12, "{}", excess[7]);
    free_result(result);
    free_settings(made);
}
