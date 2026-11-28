// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! The Huffman coding of the blocks of a DCT scan into symbols and bits: sequential (T.81 F.1.2) and progressive
//! (T.81 G.1.2), the EOB runs and correction bits of the progressive AC scans included.

use super::super::huffman::{Destination, Event, low16, magnitude};
use super::{BlockCoder, Kind, ZIGZAG, ac_shift, dc_shift};

/// The zero run length symbol: 16 zero coefficients (T.81 F.1.2.2.1, G.1.2.2).
const ZRL: u8 = 0xF0;

/// The largest EOB run, EOB14's (T.81 G.1.2.2).
pub const LONGEST_RUN: u32 = 0x7FFF;

/// The symbols and bits of a scan's blocks.
#[derive(Debug)]
pub struct Coder {
    kind: Kind,
    /// The first and last positions, in zig-zag order, of the AC coefficients the scan codes.
    band: (usize, usize),
    al: u8,
    /// The DC and AC table destinations of each component of the scan.
    dc: Vec<Destination>,
    ac: Vec<Destination>,
    /// The DC prediction of each component: the DC coefficient (after the point transform) coded last.
    predictions: Vec<i32>,
    /// The largest DC difference category the precision allows: 11 in 8 bits, 15 in 12.
    dc_categories: u8,
    /// The blocks of the EOB run under way, and the longest run the AC table has a code for.
    eob_run: u32,
    eob_limit: u32,
    /// The correction bits of the blocks of the EOB run, which follow its code (T.81 G.1.2.3).
    corrections: Vec<bool>,
    /// What the scan codes so far.
    pub events: Vec<Event>,
}

impl Coder {
    /// The coder of a scan of this kind, band and point transform with these DC and AC tables, for 8-bit
    /// precision and EOB runs of up to [`LONGEST_RUN`] blocks until [`Coder::limits`] says otherwise.
    pub fn new(kind: Kind, band: (usize, usize), al: u8, tables: (Vec<Destination>, Vec<Destination>)) -> Self {
        let (dc, ac) = tables;
        Self {
            kind,
            band,
            al,
            predictions: vec![0; dc.len()],
            dc,
            ac,
            dc_categories: 11,
            eob_run: 0,
            eob_limit: LONGEST_RUN,
            corrections: Vec::new(),
            events: Vec::new(),
        }
    }

    /// Sets the precision, 8 or 12, and the longest EOB run the AC table has a code for: a run is coded once it
    /// reaches it.
    pub fn limits(mut self, precision: u8, eob_limit: u32) -> Self {
        self.dc_categories = if precision == 8 { 11 } else { 15 };
        self.eob_limit = eob_limit.clamp(1, LONGEST_RUN);
        self
    }

    fn symbol(&mut self, destination: Destination, symbol: u8) {
        self.events.push(Event::Symbol(destination, symbol));
    }

    fn bits(&mut self, value: u16, count: u8) {
        if count > 0 {
            self.events.push(Event::Bits(value, count));
        }
    }

    /// Codes a DC difference: its category and its bits (T.81 F.1.2.1, G.1.2.1).
    fn dc(&mut self, slot: usize, value: i32) -> Result<(), String> {
        let difference = value - self.predictions[slot];
        self.predictions[slot] = value;
        let (category, bits) = magnitude(difference);
        if category > self.dc_categories {
            return Err(format!(
                "a DC difference of {difference}, of category {category}, beyond the {} that the precision allows \
                 (T.81 F.1.2.1.1)",
                self.dc_categories
            ));
        }
        self.symbol(self.dc[slot], category);
        self.bits(bits, category);
        Ok(())
    }

    /// Codes the AC coefficients of a sequential block: each nonzero one as its run of zeros before it and its
    /// category, with ZRL for each 16 zeros of a longer run, then its bits; EOB where the last coefficient is zero
    /// (T.81 F.1.2.2, Figure F.2).
    fn sequential_ac(&mut self, slot: usize, block: &[i16; 64]) {
        let table = self.ac[slot];
        let mut zeros = 0u8;
        for &index in &ZIGZAG[1..] {
            let value = i32::from(block[index]);
            if value == 0 {
                zeros += 1;
                continue;
            }
            while zeros >= 16 {
                self.symbol(table, ZRL);
                zeros -= 16;
            }
            let (size, bits) = magnitude(value);
            self.symbol(table, (zeros << 4) | size);
            self.bits(bits, size);
            zeros = 0;
        }
        if zeros > 0 {
            self.symbol(table, 0x00);
        }
    }

    /// Codes the band of a block in an AC first scan: as a sequential block, its coefficients after the point
    /// transform, but for the zeros at the end of the band, which make the block part of an EOB run (T.81
    /// G.1.2.2).
    fn ac_first(&mut self, slot: usize, block: &[i16; 64]) {
        let table = self.ac[slot];
        let (first, last) = self.band;
        let mut zeros = 0u8;
        for &index in &ZIGZAG[first..=last] {
            let value = ac_shift(block[index], self.al);
            if value == 0 {
                zeros += 1;
                continue;
            }
            self.end_eob_run();
            while zeros >= 16 {
                self.symbol(table, ZRL);
                zeros -= 16;
            }
            let (size, bits) = magnitude(value);
            self.symbol(table, (zeros << 4) | size);
            self.bits(bits, size);
            zeros = 0;
        }
        if zeros > 0 {
            self.extend_eob_run(Vec::new());
        }
    }

    /// Codes the band of a block in an AC refinement scan (T.81 G.1.2.3). A coefficient that becomes nonzero, of
    /// magnitude 1 at this bit, is coded as the run of zero coefficients before it and size 1, with its sign bit
    /// (1 for positive); a coefficient that was nonzero before is not counted in a run, and its correction bit,
    /// the bit Al of its magnitude, follows the code of the symbol after it: the next newly nonzero coefficient,
    /// or ZRL, or the EOB run that ends the band. ZRL is coded only where a newly nonzero coefficient follows in the
    /// band; past the last one, the zeros and the correction bits all go to the EOB run.
    fn ac_refine(&mut self, slot: usize, block: &[i16; 64]) {
        let table = self.ac[slot];
        let (first, last) = self.band;
        let magnitudes: Vec<u16> = ZIGZAG[first..=last]
            .iter()
            .map(|&index| block[index].unsigned_abs() >> self.al)
            .collect();
        let last_new = magnitudes.iter().rposition(|&magnitude| magnitude == 1);
        let mut zeros = 0u8;
        let mut corrections = Vec::new();
        for (offset, &magnitude) in magnitudes.iter().enumerate() {
            if magnitude == 0 {
                zeros += 1;
                continue;
            }
            if last_new.is_some_and(|last_new| offset <= last_new) {
                while zeros >= 16 {
                    self.end_eob_run();
                    self.symbol(table, ZRL);
                    self.correction_bits(&corrections);
                    corrections.clear();
                    zeros -= 16;
                }
            }
            if magnitude > 1 {
                corrections.push(magnitude & 1 == 1);
                continue;
            }
            self.end_eob_run();
            self.symbol(table, (zeros << 4) | 1);
            self.bits(u16::from(block[ZIGZAG[first + offset]] > 0), 1);
            self.correction_bits(&corrections);
            corrections.clear();
            zeros = 0;
        }
        if zeros > 0 || !corrections.is_empty() {
            self.extend_eob_run(corrections);
        }
    }

    fn correction_bits(&mut self, corrections: &[bool]) {
        for &bit in corrections {
            self.bits(u16::from(bit), 1);
        }
    }

    /// Adds a block to the EOB run, with its correction bits; codes the run where it reaches the longest one the
    /// table can code.
    fn extend_eob_run(&mut self, mut corrections: Vec<bool>) {
        self.eob_run += 1;
        self.corrections.append(&mut corrections);
        if self.eob_run >= self.eob_limit {
            self.end_eob_run();
        }
    }

    /// Codes the EOB run under way, if any: `EOBn`, n being the bit length of the run less one, the run's n low bits,
    /// and the correction bits of its blocks (T.81 G.1.2.2, G.1.2.3).
    fn end_eob_run(&mut self) {
        if self.eob_run == 0 {
            return;
        }
        let mut n = 0u8;
        while self.eob_run >> (n + 1) != 0 {
            n += 1;
        }
        self.symbol(self.ac[0], n << 4);
        self.bits(low16(self.eob_run), n);
        let corrections = std::mem::take(&mut self.corrections);
        self.correction_bits(&corrections);
        self.eob_run = 0;
    }
}

impl BlockCoder for Coder {
    fn block(&mut self, slot: usize, block: &[i16; 64]) -> Result<(), String> {
        match self.kind {
            Kind::Sequential => {
                self.dc(slot, i32::from(block[0]))?;
                self.sequential_ac(slot, block);
            }
            Kind::DcFirst => self.dc(slot, dc_shift(block[0], self.al))?,
            Kind::DcRefine => self.bits(u16::from((block[0] >> self.al) & 1 == 1), 1),
            Kind::AcFirst => self.ac_first(slot, block),
            Kind::AcRefine => self.ac_refine(slot, block),
        }
        Ok(())
    }

    fn restart(&mut self) {
        self.end_eob_run();
        self.events.push(Event::Restart);
        self.predictions.fill(0);
    }

    fn finish(&mut self) {
        self.end_eob_run();
    }
}
