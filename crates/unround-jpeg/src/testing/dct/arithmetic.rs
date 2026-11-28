// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! The arithmetic coding of the blocks of a DCT scan: the statistical models of the sequential process (T.81
//! F.1.4) and of the progressive one (T.81 G.1.3), on the QM-coder.

use super::super::Conditioning;
use super::super::arithmetic::{Context, Encoder};
use super::super::segments::RST0;
use super::{BlockCoder, Kind, ZIGZAG, ac_shift, dc_shift};

/// The statistics bins of a DC table: S0, SS, SP and SN for each of the five classes of the previous difference,
/// at 0, 4, 8, 12 and 16; X1 to X15 at 20 to 34; M2 to M15 at 35 to 48 (T.81 Table F.4).
const DC_BINS: usize = 49;

/// The statistics bins of an AC table: SE, S0 and SN/SP/X1 at `3 (k - 1)` and the two after it for each position
/// k; X2 to X15 and M2 to M15 from 189 for the positions up to Kx, and from 217 for those after (T.81 Table F.5).
const AC_BINS: usize = 245;

/// The DC and AC table destinations of each component of a scan.
pub type Tables = (Vec<usize>, Vec<usize>);

/// The arithmetic-coded data of a scan's blocks.
#[derive(Debug)]
pub struct Coder {
    kind: Kind,
    /// The first and last positions, in zig-zag order, of the AC coefficients the scan codes.
    band: (usize, usize),
    al: u8,
    dc: Vec<usize>,
    ac: Vec<usize>,
    conditioning: Conditioning,
    dc_bins: [[Context; DC_BINS]; 4],
    ac_bins: [[Context; AC_BINS]; 4],
    /// The DC prediction of each component, and the difference it coded last (Da).
    predictions: Vec<i32>,
    differences: Vec<i32>,
    /// The largest DC difference the precision allows: 2047 in 8 bits, 32767 in 12.
    largest: u32,
    encoder: Encoder,
    restarts: u8,
    /// The entropy-coded data so far, restart markers included.
    pub bytes: Vec<u8>,
}

impl Coder {
    /// The coder of a scan of this kind, band and point transform, with these tables and conditioning, at this
    /// precision.
    pub fn new(
        kind: Kind,
        band: (usize, usize),
        al: u8,
        tables: Tables,
        conditioning: Conditioning,
        precision: u8,
    ) -> Self {
        let (dc, ac) = tables;
        Self {
            kind,
            band,
            al,
            predictions: vec![0; dc.len()],
            differences: vec![0; dc.len()],
            dc,
            ac,
            conditioning,
            dc_bins: [[Context::default(); DC_BINS]; 4],
            ac_bins: [[Context::default(); AC_BINS]; 4],
            largest: if precision == 8 { 2047 } else { 32767 },
            encoder: Encoder::new(),
            restarts: 0,
            bytes: Vec::new(),
        }
    }

    /// Codes a DC difference (T.81 F.1.4.1, F.1.4.4.1, G.1.3): whether it is zero, its sign and its magnitude,
    /// with the bins of the class of the difference coded before it for the component.
    fn dc(&mut self, slot: usize, value: i32) -> Result<(), String> {
        let difference = value - self.predictions[slot];
        if difference.unsigned_abs() > self.largest {
            return Err(format!(
                "a DC difference of {difference}, beyond the ±{} that the precision allows",
                self.largest
            ));
        }
        self.predictions[slot] = value;
        let table = self.dc[slot];
        let (lower, upper) = self.conditioning.dc[table];
        let s0 = dc_class(self.differences[slot], lower, upper);
        self.differences[slot] = difference;
        let bins = &mut self.dc_bins[table];
        let encoder = &mut self.encoder;
        if difference == 0 {
            encoder.code(&mut bins[s0], false);
            return Ok(());
        }
        encoder.code(&mut bins[s0], true);
        let negative = difference < 0;
        encoder.code(&mut bins[s0 + 1], negative);
        let first = s0 + 2 + usize::from(negative);
        magnitude(encoder, bins, (first, 20, 21), difference.unsigned_abs() - 1);
        Ok(())
    }

    /// Codes the band of a block's AC coefficients after the point transform (T.81 F.1.4.2, F.1.4.4.2, G.1.3):
    /// before each nonzero coefficient and after the last one, whether the block ends (SE); for each coefficient
    /// up to the next nonzero one, whether it is zero (S0); for that one, its sign at the fixed estimate and its
    /// magnitude.
    fn ac_band(&mut self, slot: usize, block: &[i16; 64]) {
        let (first, last) = self.band;
        let table = self.ac[slot];
        let kx = usize::from(self.conditioning.ac[table]);
        let mut values = [0; 64];
        for (value, &index) in values.iter_mut().zip(&ZIGZAG).take(last + 1).skip(first) {
            *value = ac_shift(block[index], self.al);
        }
        let end = (first..=last).rev().find(|&k| values[k] != 0);
        let bins = &mut self.ac_bins[table];
        let encoder = &mut self.encoder;
        let mut k = first;
        if let Some(end) = end {
            while k <= end {
                encoder.code(&mut bins[3 * (k - 1)], false);
                while values[k] == 0 {
                    encoder.code(&mut bins[3 * (k - 1) + 1], false);
                    k += 1;
                }
                encoder.code(&mut bins[3 * (k - 1) + 1], true);
                encoder.code_fixed(values[k] < 0);
                let x2 = if k <= kx { 189 } else { 217 };
                let s1 = 3 * (k - 1) + 2;
                magnitude(encoder, bins, (s1, s1, x2), values[k].unsigned_abs() - 1);
                k += 1;
            }
        }
        if k <= last {
            encoder.code(&mut bins[3 * (k - 1)], true);
        }
    }

    /// Codes the band of a block in an AC refinement scan (T.81 G.1.3.3): whether the block ends (SE), only past
    /// the last coefficient that was nonzero before; for each coefficient that was zero, whether it becomes nonzero
    /// (S0), and if so its sign at the fixed estimate; for each that was nonzero, its correction bit (SC).
    fn ac_refine(&mut self, slot: usize, block: &[i16; 64]) {
        let (first, last) = self.band;
        let table = self.ac[slot];
        let mut magnitudes = [0; 64];
        for (magnitude, &index) in magnitudes.iter_mut().zip(&ZIGZAG).take(last + 1).skip(first) {
            *magnitude = block[index].unsigned_abs() >> self.al;
        }
        let end = (first..=last).rev().find(|&k| magnitudes[k] != 0);
        let previous_end = (first..=last).rev().find(|&k| magnitudes[k] > 1);
        let bins = &mut self.ac_bins[table];
        let encoder = &mut self.encoder;
        let mut k = first;
        if let Some(end) = end {
            while k <= end {
                if previous_end.is_none_or(|previous_end| k > previous_end) {
                    encoder.code(&mut bins[3 * (k - 1)], false);
                }
                loop {
                    let se = 3 * (k - 1);
                    if magnitudes[k] > 1 {
                        encoder.code(&mut bins[se + 2], magnitudes[k] & 1 == 1);
                        break;
                    }
                    if magnitudes[k] == 1 {
                        encoder.code(&mut bins[se + 1], true);
                        encoder.code_fixed(block[ZIGZAG[k]] < 0);
                        break;
                    }
                    encoder.code(&mut bins[se + 1], false);
                    k += 1;
                }
                k += 1;
            }
        }
        if k <= last {
            encoder.code(&mut bins[3 * (k - 1)], true);
        }
    }

    /// The statistics, predictions and previous differences as at the start of a scan.
    fn reset(&mut self) {
        self.dc_bins = [[Context::default(); DC_BINS]; 4];
        self.ac_bins = [[Context::default(); AC_BINS]; 4];
        self.predictions.fill(0);
        self.differences.fill(0);
    }
}

/// The first of the four bins of the class of the DC difference coded before (T.81 F.1.4.4.1.1, Table F.4): zero
/// where its magnitude is at most 2^(L - 1) (where it is 0, for L = 0), small positive or negative where it is at
/// most 2^U, large positive or negative beyond.
fn dc_class(difference: i32, lower: u8, upper: u8) -> usize {
    let size = difference.unsigned_abs();
    let small = if lower == 0 { 0 } else { 1 << (lower - 1) };
    if size <= small {
        0
    } else if size <= 1 << upper {
        if difference > 0 { 4 } else { 8 }
    } else if difference > 0 {
        12
    } else {
        16
    }
}

/// Codes `excess`, the magnitude of a nonzero value less 1 (T.81 Figures F.8 and F.9): whether it reaches 1, 2, 4,
/// 8 and so on until it does not, the decision for 1 with the first of `bins`, for 2 with the second, and for each
/// larger power of two with the next bin from the third on; then the bits below its leading one, with the bin 14
/// past that of the last decision.
fn magnitude(encoder: &mut Encoder, bins: &mut [Context], (one, two, rest): (usize, usize, usize), excess: u32) {
    encoder.code(&mut bins[one], excess >= 1);
    if excess == 0 {
        return;
    }
    encoder.code(&mut bins[two], excess >= 2);
    if excess == 1 {
        return;
    }
    let mut bin = rest;
    let mut top = 2;
    while excess >= top * 2 {
        encoder.code(&mut bins[bin], true);
        top *= 2;
        bin += 1;
    }
    encoder.code(&mut bins[bin], false);
    let mut bit = top >> 1;
    while bit > 0 {
        encoder.code(&mut bins[bin + 14], excess & bit != 0);
        bit >>= 1;
    }
}

impl BlockCoder for Coder {
    fn block(&mut self, slot: usize, block: &[i16; 64]) -> Result<(), String> {
        match self.kind {
            Kind::Sequential => {
                self.dc(slot, i32::from(block[0]))?;
                self.ac_band(slot, block);
            }
            Kind::DcFirst => self.dc(slot, dc_shift(block[0], self.al))?,
            Kind::DcRefine => self.encoder.code_fixed((block[0] >> self.al) & 1 == 1),
            Kind::AcFirst => self.ac_band(slot, block),
            Kind::AcRefine => self.ac_refine(slot, block),
        }
        Ok(())
    }

    fn restart(&mut self) {
        let encoder = std::mem::replace(&mut self.encoder, Encoder::new());
        self.bytes.extend(encoder.finish());
        self.bytes.extend([0xFF, RST0 + self.restarts]);
        self.restarts = (self.restarts + 1) % 8;
        self.reset();
    }

    fn finish(&mut self) {
        let encoder = std::mem::replace(&mut self.encoder, Encoder::new());
        self.bytes.extend(encoder.finish());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_classes_follow_table_f4() {
        // L = 0, U = 1: zero only for 0; small up to 2; large beyond.
        let classes: Vec<usize> = [0, 1, -1, 2, -2, 3, -3].iter().map(|&d| dc_class(d, 0, 1)).collect();
        assert_eq!(classes, [0, 4, 8, 4, 8, 12, 16]);
        // L = 2, U = 3: zero up to 2; small up to 8.
        let classes: Vec<usize> = [2, -2, 3, 8, -8, 9, -9].iter().map(|&d| dc_class(d, 2, 3)).collect();
        assert_eq!(classes, [0, 0, 4, 4, 8, 12, 16]);
    }
}
