// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! JPEG files read as their coefficients, through the interface: `unround_jpeg_read`
//! and the structures it fills in, `unround_jpeg_image_free`, and the check of an ICC
//! profile, `unround_check_icc`.

use std::ffi::c_char;
use std::ptr;
use std::slice;

use unround_jpeg::{ColorSpace, ErrorKind, Image, Options, Process};

use crate::{ERROR_ARGUMENT, guarded, write_message};

/// A file that could not be read (`UNROUND_JPEG_ERROR_DECODE`).
pub const JPEG_ERROR_DECODE: i32 = 2;
/// A file of a process or a structure that is not read (`UNROUND_JPEG_ERROR_UNSUPPORTED`).
pub const JPEG_ERROR_UNSUPPORTED: i32 = 3;
/// A file larger than the options allow (`UNROUND_JPEG_ERROR_LIMIT`).
pub const JPEG_ERROR_LIMIT: i32 = 4;
/// Memory that could not be had (`UNROUND_JPEG_ERROR_MEMORY`).
pub const JPEG_ERROR_MEMORY: i32 = 5;

/// The colour spaces of `unround_jpeg_color_space`: any other number of components.
pub const COLOR_OTHER: i32 = 0;
/// One component.
pub const COLOR_GRAYSCALE: i32 = 1;
/// Luma and two chroma differences.
pub const COLOR_YCBCR: i32 = 2;
/// Three components without a transform.
pub const COLOR_RGB: i32 = 3;
/// Four components of ink.
pub const COLOR_CMYK: i32 = 4;
/// YCbCr of the complement of three inks, and black.
pub const COLOR_YCCK: i32 = 5;

/// The code of a colour space.
pub(crate) fn color_code(space: ColorSpace) -> i32 {
    match space {
        ColorSpace::Grayscale => COLOR_GRAYSCALE,
        ColorSpace::YCbCr => COLOR_YCBCR,
        ColorSpace::Rgb => COLOR_RGB,
        ColorSpace::Cmyk => COLOR_CMYK,
        ColorSpace::Ycck => COLOR_YCCK,
        ColorSpace::Other => COLOR_OTHER,
    }
}

/// `unround_jpeg_options`: the limits of a reading, 0 for the defaults.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JpegOptions {
    /// The most `width x height` a file may declare.
    pub max_pixels: u64,
    /// The most scans a file may have.
    pub max_scans: i32,
    /// Nonzero: a warning fails the reading.
    pub warnings_are_errors: i32,
}

/// `unround_jpeg_component`: a component of an image that was read.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JpegComponent {
    /// The identifier of the frame header.
    pub id: i32,
    /// The horizontal sampling factor, 1 to 4.
    pub h_samp_factor: i32,
    /// The vertical sampling factor, 1 to 4.
    pub v_samp_factor: i32,
    /// The quantization table slot the frame header names.
    pub quant_table_slot: i32,
    /// Samples of the component that cover the image.
    pub width: u32,
    /// Lines of the component that cover the image.
    pub height: u32,
    /// The blocks across that cover them; 0 in the lossless process.
    pub width_in_blocks: u32,
    /// The blocks down that cover them; 0 in the lossless process.
    pub height_in_blocks: u32,
    /// The table the component was quantized with, in natural order; zeros in the
    /// lossless process.
    pub quant_table: [u16; 64],
    /// `height_in_blocks x width_in_blocks` blocks of 64 in natural order; null in the
    /// lossless process.
    pub coefficients: *mut i16,
    /// How many coefficients there are.
    pub coefficient_count: u64,
    /// `height x width` samples of the lossless process, the point transform undone;
    /// null otherwise.
    pub samples: *mut u16,
    /// How many samples there are.
    pub sample_count: u64,
    /// The point transform of the lossless process; 0 otherwise.
    pub point_transform: i32,
    /// 0.
    pub reserved: i32,
}

/// `unround_jpeg_image`: what a reading returns.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JpegImage {
    /// Samples across.
    pub width: u32,
    /// Lines.
    pub height: u32,
    /// The bits of a sample.
    pub precision: i32,
    /// 0 sequential, 1 progressive, 2 lossless.
    pub process: i32,
    /// 1 for arithmetic coding, 0 for Huffman coding.
    pub arithmetic: i32,
    /// `unround_jpeg_color_space`.
    pub color_space: i32,
    /// How many components there are.
    pub num_components: i32,
    /// The largest horizontal sampling factor.
    pub max_h_samp_factor: i32,
    /// The largest vertical sampling factor.
    pub max_v_samp_factor: i32,
    /// 1 to 8 from the EXIF APP1 marker, or 0.
    pub exif_orientation: i32,
    /// The warnings of the reading.
    pub warnings: i32,
    /// The transform flag of the first Adobe segment, 0 to 2, or -1 where there is
    /// none: a file of four components with one holds the complements of its inks.
    pub adobe_transform: i32,
    /// `num_components` of them.
    pub components: *mut JpegComponent,
    /// The ICC profile, or null.
    pub icc_profile: *mut u8,
    /// Its bytes.
    pub icc_profile_size: u64,
}

impl JpegImage {
    /// An image that holds nothing, which `unround_jpeg_image_free` frees as it is.
    pub const EMPTY: Self = Self {
        width: 0,
        height: 0,
        precision: 0,
        process: 0,
        arithmetic: 0,
        color_space: 0,
        num_components: 0,
        max_h_samp_factor: 0,
        max_v_samp_factor: 0,
        exif_orientation: 0,
        warnings: 0,
        adobe_transform: -1,
        components: ptr::null_mut(),
        icc_profile: ptr::null_mut(),
        icc_profile_size: 0,
    };
}

// The sizes the header asserts, on the 64-bit systems JPEG-Unround supports.
const _: () = assert!(size_of::<JpegOptions>() == 16);
const _: () = assert!(size_of::<JpegComponent>() == 200);
const _: () = assert!(size_of::<JpegImage>() == 72);

/// The values as an array the image owns: its pointer and its length.
fn owned<T>(values: Vec<T>) -> (*mut T, u64) {
    let boxed = values.into_boxed_slice();
    let length = u64::try_from(boxed.len()).unwrap_or(u64::MAX);
    (Box::into_raw(boxed).cast::<T>(), length)
}

/// Frees an array that [`owned`] made.
///
/// # Safety
///
/// `pointer` is null, or what [`owned`] returned with `length`, not freed before.
unsafe fn free_owned<T>(pointer: *mut T, length: u64) {
    if pointer.is_null() {
        return;
    }
    let length = usize::try_from(length).unwrap_or(0);
    // SAFETY: the caller promises the pointer and the length of a boxed slice.
    drop(unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(pointer, length)) });
}

fn to_i32(value: u8) -> i32 {
    i32::from(value)
}

fn component_of(component: &unround_jpeg::Component) -> JpegComponent {
    let (coefficients, coefficient_count) = component
        .coefficients()
        .map_or((ptr::null_mut(), 0), |values| owned(values.to_vec()));
    let (samples, sample_count) = component
        .samples()
        .map_or((ptr::null_mut(), 0), |values| owned(values.to_vec()));
    JpegComponent {
        id: to_i32(component.id()),
        h_samp_factor: to_i32(component.h_samp_factor()),
        v_samp_factor: to_i32(component.v_samp_factor()),
        quant_table_slot: to_i32(component.quant_table_slot()),
        width: component.width(),
        height: component.height(),
        width_in_blocks: component.width_in_blocks(),
        height_in_blocks: component.height_in_blocks(),
        quant_table: component.quant_table().copied().unwrap_or([0; 64]),
        coefficients,
        coefficient_count,
        samples,
        sample_count,
        point_transform: to_i32(component.point_transform()),
        reserved: 0,
    }
}

fn image_of(image: &Image) -> JpegImage {
    let components: Vec<JpegComponent> = image.components().iter().map(component_of).collect();
    let count = i32::try_from(components.len()).unwrap_or(i32::MAX);
    let (components, _) = owned(components);
    let (icc_profile, icc_profile_size) = image
        .icc_profile()
        .map_or((ptr::null_mut(), 0), |profile| owned(profile.to_vec()));
    JpegImage {
        width: image.width(),
        height: image.height(),
        precision: to_i32(image.precision()),
        process: match image.process() {
            Process::Sequential => 0,
            Process::Progressive => 1,
            Process::Lossless => 2,
        },
        arithmetic: i32::from(image.arithmetic()),
        color_space: color_code(image.color_space()),
        num_components: count,
        max_h_samp_factor: to_i32(image.max_h_samp_factor()),
        max_v_samp_factor: to_i32(image.max_v_samp_factor()),
        exif_orientation: to_i32(image.exif_orientation()),
        warnings: i32::try_from(image.warnings()).unwrap_or(i32::MAX),
        adobe_transform: image.adobe_transform().map_or(-1, i32::from),
        components,
        icc_profile,
        icc_profile_size,
    }
}

fn status_of(kind: ErrorKind) -> i32 {
    match kind {
        ErrorKind::Decode => JPEG_ERROR_DECODE,
        ErrorKind::Unsupported => JPEG_ERROR_UNSUPPORTED,
        ErrorKind::Limit => JPEG_ERROR_LIMIT,
        ErrorKind::Memory => JPEG_ERROR_MEMORY,
    }
}

/// Reads a JPEG file of `size` bytes at `data` into `*image`, which
/// [`unround_jpeg_image_free`] frees; the limits of `options`, the defaults where it
/// is null. On success the message holds the first warning, or an empty string.
///
/// # Safety
///
/// `data` is valid for `size` bytes (or null with `size` 0), `options` null or valid,
/// `image` valid for writes, and `message` null or valid for `message_size` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn unround_jpeg_read(
    data: *const u8,
    size: usize,
    options: *const JpegOptions,
    image: *mut JpegImage,
    message: *mut c_char,
    message_size: usize,
) -> i32 {
    if image.is_null() || (message.is_null() && message_size > 0) {
        return ERROR_ARGUMENT;
    }
    // SAFETY: the caller promised an image valid for writes.
    unsafe { image.write(JpegImage::EMPTY) };
    if data.is_null() && size > 0 {
        // SAFETY: the caller promised the message buffer.
        unsafe { write_message(message, message_size, "the data is not addressable as one buffer") };
        return ERROR_ARGUMENT;
    }
    let bytes: &[u8] = if size == 0 {
        &[]
    } else {
        // SAFETY: the caller promised size bytes at data.
        unsafe { slice::from_raw_parts(data, size) }
    };
    let limits = if options.is_null() {
        Options::default()
    } else {
        // SAFETY: the caller promised valid options where they are not null.
        let given = unsafe { options.read() };
        Options {
            max_pixels: given.max_pixels,
            max_scans: u32::try_from(given.max_scans).unwrap_or(0),
            warnings_are_errors: given.warnings_are_errors != 0,
        }
    };
    let mut read = None;
    let status = guarded(message, message_size, || {
        let image =
            Image::read(bytes, &limits).map_err(|error| (status_of(error.kind()), error.message().to_owned()))?;
        read = Some((image_of(&image), image.warning().to_owned()));
        Ok(())
    });
    if let Some((filled, warning)) = read {
        // SAFETY: as above.
        unsafe { image.write(filled) };
        // SAFETY: the caller promised the message buffer.
        unsafe { write_message(message, message_size, &warning) };
    }
    status
}

/// Frees what [`unround_jpeg_read`] filled in, and empties the image; nothing for a
/// null or empty one.
///
/// # Safety
///
/// `image` is null, or an image [`unround_jpeg_read`] filled in (or emptied), its
/// arrays not freed before.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn unround_jpeg_image_free(image: *mut JpegImage) {
    if image.is_null() {
        return;
    }
    // SAFETY: the caller promised an image of unround_jpeg_read's.
    let filled = unsafe { image.read() };
    if !filled.components.is_null() {
        let count = usize::try_from(filled.num_components).unwrap_or(0);
        // SAFETY: unround_jpeg_read made the components as a boxed slice of this length.
        let components = unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(filled.components, count)) };
        for component in &components {
            // SAFETY: each array is one that `owned` made, with its length.
            unsafe { free_owned(component.coefficients, component.coefficient_count) };
            // SAFETY: as above.
            unsafe { free_owned(component.samples, component.sample_count) };
        }
    }
    // SAFETY: as above.
    unsafe { free_owned(filled.icc_profile, filled.icc_profile_size) };
    // SAFETY: the caller promised an image valid for writes.
    unsafe { image.write(JpegImage::EMPTY) };
}

/// Whether an ICC profile goes with a picture of `channels` samples to a pixel (1 or 2
/// gray, 3 or 4 RGB), as the writers of PNG and TIFF take it: 1, or 0 with the reason
/// in `reason`.
///
/// # Safety
///
/// `profile` is valid for `size` bytes, or null; `reason` null or valid for
/// `reason_size` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn unround_check_icc(
    profile: *const u8,
    size: u64,
    channels: i32,
    reason: *mut c_char,
    reason_size: usize,
) -> i32 {
    let verdict = match usize::try_from(size) {
        _ if profile.is_null() => Err("no profile is given".to_owned()),
        Ok(length) => {
            // SAFETY: the caller promised size bytes at profile.
            let bytes = unsafe { slice::from_raw_parts(profile, length) };
            jpeg_unround::png::check_icc(bytes, u32::try_from(channels).unwrap_or(0))
        }
        Err(_) => Err(format!("it is {size} bytes, more than memory holds")),
    };
    let (accepted, text) = match verdict {
        Ok(()) => (1, String::new()),
        Err(text) => (0, text),
    };
    // SAFETY: the caller promised the reason buffer.
    unsafe { write_message(reason, reason_size, &text) };
    accepted
}
