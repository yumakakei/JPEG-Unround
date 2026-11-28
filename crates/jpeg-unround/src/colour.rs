// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! The YCbCr of JFIF and its inverse, in binary64 (docs/MATH.md, 8).
//!
//! The coefficients are the rationals that `K_R = 0.299` and `K_B = 0.114` make,
//! each the double nearest to it (the quotient of two integers that binary64 holds
//! exactly, which one division rounds correctly), and not the six-digit decimals
//! that T.871 prints: those would move a converted block's coefficients by more
//! than 1e-4 of a small step. The operations are in the order docs/MATH.md gives;
//! each product is fused with the sum that takes it where the processor can. The
//! chroma is centred on `2^(b-1)` for samples of `b` bits: 128 of 8 bits, as T.871
//! has it, and 2048 of 12, as libjpeg has it.

use crate::dct::multiply_add;
use crate::error::Error;
use crate::model;

/// `2 (1 - K_R) = 1.402 = 701 / 500`.
pub const RED_FROM_CR: f64 = 701.0 / 500.0;
/// `2 (1 - K_B) = 1.772 = 443 / 250`.
pub const BLUE_FROM_CB: f64 = 443.0 / 250.0;
/// `2 K_B (1 - K_B) / K_G = 25251 / 73375`.
pub const GREEN_FROM_CB: f64 = 25_251.0 / 73_375.0;
/// `2 K_R (1 - K_R) / K_G = 209599 / 293500`.
pub const GREEN_FROM_CR: f64 = 209_599.0 / 293_500.0;
/// `K_R = 299 / 1000`.
pub const Y_FROM_RED: f64 = 299.0 / 1000.0;
/// `K_G = 587 / 1000`.
pub const Y_FROM_GREEN: f64 = 587.0 / 1000.0;
/// `K_B = 114 / 1000`.
pub const Y_FROM_BLUE: f64 = 114.0 / 1000.0;
/// `1 / 1.772 = 250 / 443`.
pub const CB_FROM_BLUE: f64 = 250.0 / 443.0;
/// `1 / 1.402 = 500 / 701`.
pub const CR_FROM_RED: f64 = 500.0 / 701.0;

/// The pixels that [`to_rgb`] converts at a time.
const RUN: usize = 64;

/// The RGB of JFIF of one pixel's Y, Cb and Cr, the chroma centred on `centre`:
/// `R = Y + c_R (Cr - centre)`, `B = Y + c_B (Cb - centre)`,
/// `G = (Y - c_GB (Cb - centre)) - c_GR (Cr - centre)`.
#[inline]
#[must_use]
pub fn rgb_of(luma: f64, blue_difference: f64, red_difference: f64, centre: f64) -> [f64; 3] {
    let cb = blue_difference - centre;
    let cr = red_difference - centre;
    let red = multiply_add(RED_FROM_CR, cr, luma);
    let blue = multiply_add(BLUE_FROM_CB, cb, luma);
    let green = multiply_add(-GREEN_FROM_CR, cr, multiply_add(-GREEN_FROM_CB, cb, luma));
    [red, green, blue]
}

/// The Y, Cb and Cr of JFIF of one RGB pixel, the chroma centred on `centre`:
/// `Y = (k_R R + k_G G) + k_B B`, `Cb = centre + k_Cb (B - Y)`,
/// `Cr = centre + k_Cr (R - Y)`.
#[inline]
#[must_use]
pub fn ycbcr_of(red: f64, green: f64, blue: f64, centre: f64) -> [f64; 3] {
    let luma = multiply_add(Y_FROM_BLUE, blue, multiply_add(Y_FROM_RED, red, Y_FROM_GREEN * green));
    let blue_difference = multiply_add(CB_FROM_BLUE, blue - luma, centre);
    let red_difference = multiply_add(CR_FROM_RED, red - luma, centre);
    [luma, blue_difference, red_difference]
}

/// The RGB of JFIF, `height x width x 3` interleaved, of Y, Cb and Cr planes of
/// `height x width` each, one after another, of samples of `bits` bits.
///
/// # Errors
///
/// [`Error::Options`] unless there are three planes of that size.
pub fn to_rgb(planes: &[f64], height: usize, width: usize, bits: u32) -> Result<Vec<f64>, Error> {
    let centre = model::middle_of_bits(bits);
    let size = height * width;
    if planes.len() != 3 * size {
        return Err(Error::Options(format!(
            "Y, Cb and Cr planes of {height} x {width} are {} samples, not {}",
            3 * size,
            planes.len()
        )));
    }
    let (luma, rest) = planes.split_at(size);
    let (blue, red) = rest.split_at(size);
    let mut picture = vec![0.0; 3 * size];
    // A run of pixels at a time: their R, G and B side by side, and then interleaved.
    let (mut r, mut g, mut b) = ([0.0; RUN], [0.0; RUN], [0.0; RUN]);
    for (((pixels, luma), blue), red) in picture
        .chunks_mut(3 * RUN)
        .zip(luma.chunks(RUN))
        .zip(blue.chunks(RUN))
        .zip(red.chunks(RUN))
    {
        let run = luma.len();
        for ((((r, g), b), (&y, &cb)), &cr) in r[..run]
            .iter_mut()
            .zip(&mut g[..run])
            .zip(&mut b[..run])
            .zip(luma.iter().zip(blue))
            .zip(red)
        {
            [*r, *g, *b] = rgb_of(y, cb, cr, centre);
        }
        for (pixel, ((&r, &g), &b)) in pixels.as_chunks_mut::<3>().0.iter_mut().zip(r.iter().zip(&g).zip(&b)) {
            *pixel = [r, g, b];
        }
    }
    Ok(picture)
}

/// The Y, Cb and Cr planes of JFIF, one after another, of an RGB picture of
/// `height x width x 3` interleaved, of samples of `bits` bits.
///
/// # Errors
///
/// [`Error::Options`] unless the picture has that size.
pub fn to_ycbcr(picture: &[f64], height: usize, width: usize, bits: u32) -> Result<Vec<f64>, Error> {
    let centre = model::middle_of_bits(bits);
    let size = height * width;
    if picture.len() != 3 * size {
        return Err(Error::Options(format!(
            "an RGB picture of {height} x {width} is {} samples, not {}",
            3 * size,
            picture.len()
        )));
    }
    let mut planes = vec![0.0; 3 * size];
    let (luma, rest) = planes.split_at_mut(size);
    let (blue, red) = rest.split_at_mut(size);
    for (((&[r, g, b], y), cb), cr) in picture.as_chunks::<3>().0.iter().zip(luma).zip(blue).zip(red) {
        [*y, *cb, *cr] = ycbcr_of(r, g, b, centre);
    }
    Ok(planes)
}

/// The inks of a file of four components (docs/MATH.md, 8), `height x width x 4`
/// interleaved, of four planes of `height x width` each, one after another, of
/// samples of `bits` bits. Of YCCK (`ycck`), C, M and Y are the RGB of JFIF of the
/// first three planes, the complements of the complements of the inks, and K is the
/// complement of the fourth, `(2^b - 1) - x`; of CMYK, each plane is complemented
/// where `complements` says the file holds the complements of its inks, as Adobe's
/// applications write them, and is taken as it is where it does not.
///
/// # Errors
///
/// [`Error::Options`] unless there are four planes of that size.
pub fn to_inks(
    planes: &[f64],
    height: usize,
    width: usize,
    bits: u32,
    (ycck, complements): (bool, bool),
) -> Result<Vec<f64>, Error> {
    let size = height * width;
    if planes.len() != 4 * size {
        return Err(Error::Options(format!(
            "four planes of {height} x {width} are {} samples, not {}",
            4 * size,
            planes.len()
        )));
    }
    let top = model::top_of_bits(bits);
    let mut inks = vec![0.0; 4 * size];
    if ycck {
        let rgb = to_rgb(&planes[..3 * size], height, width, bits)?;
        for ((pixel, colour), &black) in inks
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(rgb.as_chunks::<3>().0)
            .zip(&planes[3 * size..])
        {
            *pixel = [colour[0], colour[1], colour[2], top - black];
        }
    } else {
        for (channel, plane) in planes.chunks_exact(size).enumerate() {
            for (target, &value) in inks.iter_mut().skip(channel).step_by(4).zip(plane) {
                *target = if complements { top - value } else { value };
            }
        }
    }
    Ok(inks)
}

/// The four planes, one after another, of a file of four components that holds a
/// picture of inks, `height x width x 4` interleaved, of samples of `bits` bits: the
/// inverse of [`to_inks`]. Of YCCK, the Y, Cb and Cr of JFIF of C, M and Y taken as
/// R, G and B, and the complement of K; of CMYK, each ink complemented where
/// `complements` says, or as it is.
///
/// # Errors
///
/// [`Error::Options`] unless the picture has that size.
pub fn from_inks(
    picture: &[f64],
    height: usize,
    width: usize,
    bits: u32,
    (ycck, complements): (bool, bool),
) -> Result<Vec<f64>, Error> {
    let size = height * width;
    if picture.len() != 4 * size {
        return Err(Error::Options(format!(
            "a picture of inks of {height} x {width} is {} samples, not {}",
            4 * size,
            picture.len()
        )));
    }
    let top = model::top_of_bits(bits);
    let mut planes = vec![0.0; 4 * size];
    if ycck {
        let colours: Vec<f64> = picture
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
            .collect();
        planes[..3 * size].copy_from_slice(&to_ycbcr(&colours, height, width, bits)?);
        for (target, pixel) in planes[3 * size..].iter_mut().zip(picture.as_chunks::<4>().0) {
            *target = top - pixel[3];
        }
    } else {
        for (channel, plane) in planes.chunks_exact_mut(size).enumerate() {
            for (target, &ink) in plane.iter_mut().zip(picture.iter().skip(channel).step_by(4)) {
                *target = if complements { top - ink } else { ink };
            }
        }
    }
    Ok(planes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact::quotient;

    #[test]
    fn the_constants_are_the_nearest_doubles_to_their_rationals() {
        assert_eq!(RED_FROM_CR, quotient(701, 500));
        assert_eq!(BLUE_FROM_CB, quotient(443, 250));
        assert_eq!(GREEN_FROM_CB, quotient(25_251, 73_375));
        assert_eq!(GREEN_FROM_CR, quotient(209_599, 293_500));
        assert_eq!(Y_FROM_RED, 0.299);
        assert_eq!(Y_FROM_GREEN, 0.587);
        assert_eq!(Y_FROM_BLUE, 0.114);
        assert_eq!(CB_FROM_BLUE, quotient(250, 443));
        assert_eq!(CR_FROM_RED, quotient(500, 701));
    }

    #[test]
    fn a_grey_is_its_luma() {
        // With Cb and Cr at 128, every product is 0 and R = G = B = Y exactly.
        for luma in [0.0, 17.25, 128.0, 254.5, -3.0, 300.0] {
            assert_eq!(rgb_of(luma, 128.0, 128.0, 128.0), [luma; 3]);
            assert_eq!(rgb_of(16.0 * luma, 2048.0, 2048.0, 2048.0), [16.0 * luma; 3]);
        }
    }
}
