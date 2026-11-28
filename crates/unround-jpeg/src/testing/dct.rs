// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! The DCT-based processes: the zig-zag order, the kinds of scan, the point transforms, and the coding of a scan
//! block by block, dummy blocks included (T.81 A.2, A.4, F.1, G.1).

pub mod arithmetic;
pub mod huffman;

use super::Scan;
use super::layout::Geometry;

/// The natural index (`8 v + u`) of the coefficient at each position of the zig-zag sequence (T.81 Figure A.6).
pub const ZIGZAG: [usize; 64] = zigzag();

/// The zig-zag sequence: the diagonals `u + v = s` in turn, from the top right down for odd s and from the bottom
/// left up for even s.
const fn zigzag() -> [usize; 64] {
    let mut order = [0; 64];
    let mut k = 0;
    let mut sum: usize = 0;
    while sum <= 14 {
        let low = sum.saturating_sub(7);
        let high = if sum < 7 { sum } else { 7 };
        let mut step = 0;
        while step <= high - low {
            let u = if sum % 2 == 1 { high - step } else { low + step };
            order[k] = (sum - u) * 8 + u;
            k += 1;
            step += 1;
        }
        sum += 1;
    }
    order
}

/// What a scan of a DCT process codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Every coefficient, in full (T.81 F.1.2, F.1.4).
    Sequential,
    /// The DC coefficients at the scan's point transform, for the first time (T.81 G.1.2.1, G.1.3).
    DcFirst,
    /// One more bit of the DC coefficients (T.81 G.1.2.1, G.1.3).
    DcRefine,
    /// A band of AC coefficients at the scan's point transform, for the first time (T.81 G.1.2.2, G.1.3).
    AcFirst,
    /// One more bit of a band of AC coefficients (T.81 G.1.2.3, G.1.3).
    AcRefine,
}

impl Kind {
    /// The kind of a scan of a sequential or progressive file.
    pub fn of(progressive: bool, scan: &Scan) -> Self {
        match (progressive, scan.ss, scan.ah) {
            (false, _, _) => Self::Sequential,
            (true, 0, 0) => Self::DcFirst,
            (true, 0, _) => Self::DcRefine,
            (true, _, 0) => Self::AcFirst,
            (true, _, _) => Self::AcRefine,
        }
    }
}

/// A DC coefficient after the point transform of `al`: shifted right arithmetically (T.81 A.4, G.1.2.1).
pub fn dc_shift(value: i16, al: u8) -> i32 {
    i32::from(value) >> al
}

/// An AC coefficient after the point transform of `al`: divided by 2^al, rounded toward zero (T.81 A.4,
/// G.1.2.2), so that its magnitude's bits are coded from the top down and its sign once.
pub fn ac_shift(value: i16, al: u8) -> i32 {
    let magnitude = i32::from(value.unsigned_abs() >> al);
    if value < 0 { -magnitude } else { magnitude }
}

/// The coding of a scan's blocks.
pub trait BlockCoder {
    /// Codes the next block of the component at `slot` in the scan, its coefficients in natural order.
    fn block(&mut self, slot: usize, block: &[i16; 64]) -> Result<(), String>;
    /// Ends a restart interval and starts the next: the coding ends its segment, writes the next `RSTm` marker and
    /// starts afresh, its predictions, EOB run and statistics as at the start of the scan.
    fn restart(&mut self);
    /// Ends the scan's last restart interval.
    fn finish(&mut self);
}

/// Codes a scan of these components of `coefficients` with `coder`, MCU by MCU, a restart every `interval` MCUs
/// (none where it is 0). A dummy block that completes an MCU (T.81 A.2.4) gets the DC coefficient of the block of
/// its component coded before it, and AC coefficients of zero.
pub fn code_scan(
    geometry: &Geometry,
    coefficients: &[Vec<i16>],
    scan: &[usize],
    interval: usize,
    coder: &mut impl BlockCoder,
) -> Result<(), String> {
    let mut last_dc = vec![0; scan.len()];
    for (index, mcu) in geometry.order(scan).iter().enumerate() {
        if interval > 0 && index > 0 && index % interval == 0 {
            coder.restart();
        }
        for unit in mcu {
            let component = scan[unit.slot];
            let mut block = [0; 64];
            if unit.real {
                let start = (unit.y * geometry.components[component].across + unit.x) * 64;
                block.copy_from_slice(&coefficients[component][start..start + 64]);
                last_dc[unit.slot] = block[0];
            } else {
                block[0] = last_dc[unit.slot];
            }
            coder
                .block(unit.slot, &block)
                .map_err(|error| format!("component {component}, block ({}, {}): {error}", unit.x, unit.y))?;
        }
    }
    coder.finish();
    Ok(())
}

/// The coefficients a decoder holds after a progressive script: each as the last scan that coded it left it, the
/// bits below that scan's Al cleared, of its magnitude for an AC coefficient and of its two's complement for a DC
/// one; zero where no scan coded it.
pub fn transmitted(coefficients: &[Vec<i16>], script: &[Scan]) -> Vec<Vec<i16>> {
    let mut last: Vec<[Option<u8>; 64]> = vec![[None; 64]; coefficients.len()];
    for scan in script {
        for &index in &scan.components {
            let band = usize::from(scan.ss)..=usize::from(scan.se);
            for state in last[index].iter_mut().take(*band.end() + 1).skip(*band.start()) {
                *state = Some(scan.al);
            }
        }
    }
    coefficients
        .iter()
        .zip(&last)
        .map(|(values, last)| {
            let mut values = values.clone();
            for block in values.as_chunks_mut::<64>().0 {
                for (k, al) in last.iter().enumerate() {
                    let value = &mut block[ZIGZAG[k]];
                    *value = match *al {
                        None => 0,
                        Some(al) if k == 0 => (*value >> al) << al,
                        Some(al) => i16::try_from(ac_shift(*value, al) << al).unwrap_or(*value),
                    };
                }
            }
            values
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_zigzag_sequence_is_figure_a6() {
        assert_eq!(ZIGZAG[..16], [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5]);
        assert_eq!(ZIGZAG[35..43], [56, 57, 50, 43, 36, 29, 22, 15]);
        let mut seen = [false; 64];
        for &index in &ZIGZAG {
            assert!(!seen[index]);
            seen[index] = true;
        }
        assert_eq!(ZIGZAG[58..], [61, 54, 47, 55, 62, 63]);
    }

    #[test]
    fn point_transforms_follow_a4() {
        assert_eq!((dc_shift(-5, 1), dc_shift(5, 1), dc_shift(-1, 3)), (-3, 2, -1));
        assert_eq!((ac_shift(-5, 1), ac_shift(5, 1), ac_shift(-1, 3)), (-2, 2, 0));
    }
}
