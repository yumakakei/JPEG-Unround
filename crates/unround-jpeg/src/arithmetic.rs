// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! Arithmetic decoding: the QM decoder of T.81 D.2, and the statistical models of
//! the sequential (F.1.4.4, F.2.4) and progressive (G.1.3) DCT processes.

use crate::markers::NATURAL;
use crate::scan::Damage;

/// T.81 Table D.2, the probability estimation state machine: for each state, Qe,
/// the next state after an LPS, the next after an MPS, and whether an LPS
/// exchanges the sense of the MPS.
#[rustfmt::skip]
const STATES: [(u16, u8, u8, bool); 113] = [
    (0x5A1D, 1, 1, true), (0x2586, 14, 2, false), (0x1114, 16, 3, false), (0x080B, 18, 4, false),
    (0x03D8, 20, 5, false), (0x01DA, 23, 6, false), (0x00E5, 25, 7, false), (0x006F, 28, 8, false),
    (0x0036, 30, 9, false), (0x001A, 33, 10, false), (0x000D, 35, 11, false), (0x0006, 9, 12, false),
    (0x0003, 10, 13, false), (0x0001, 12, 13, false), (0x5A7F, 15, 15, true), (0x3F25, 36, 16, false),
    (0x2CF2, 38, 17, false), (0x207C, 39, 18, false), (0x17B9, 40, 19, false), (0x1182, 42, 20, false),
    (0x0CEF, 43, 21, false), (0x09A1, 45, 22, false), (0x072F, 46, 23, false), (0x055C, 48, 24, false),
    (0x0406, 49, 25, false), (0x0303, 51, 26, false), (0x0240, 52, 27, false), (0x01B1, 54, 28, false),
    (0x0144, 56, 29, false), (0x00F5, 57, 30, false), (0x00B7, 59, 31, false), (0x008A, 60, 32, false),
    (0x0068, 62, 33, false), (0x004E, 63, 34, false), (0x003B, 32, 35, false), (0x002C, 33, 9, false),
    (0x5AE1, 37, 37, true), (0x484C, 64, 38, false), (0x3A0D, 65, 39, false), (0x2EF1, 67, 40, false),
    (0x261F, 68, 41, false), (0x1F33, 69, 42, false), (0x19A8, 70, 43, false), (0x1518, 72, 44, false),
    (0x1177, 73, 45, false), (0x0E74, 74, 46, false), (0x0BFB, 75, 47, false), (0x09F8, 77, 48, false),
    (0x0861, 78, 49, false), (0x0706, 79, 50, false), (0x05CD, 48, 51, false), (0x04DE, 50, 52, false),
    (0x040F, 50, 53, false), (0x0363, 51, 54, false), (0x02D4, 52, 55, false), (0x025C, 53, 56, false),
    (0x01F8, 54, 57, false), (0x01A4, 55, 58, false), (0x0160, 56, 59, false), (0x0125, 57, 60, false),
    (0x00F6, 58, 61, false), (0x00CB, 59, 62, false), (0x00AB, 61, 63, false), (0x008F, 61, 32, false),
    (0x5B12, 65, 65, true), (0x4D04, 80, 66, false), (0x412C, 81, 67, false), (0x37D8, 82, 68, false),
    (0x2FE8, 83, 69, false), (0x293C, 84, 70, false), (0x2379, 86, 71, false), (0x1EDF, 87, 72, false),
    (0x1AA9, 87, 73, false), (0x174E, 72, 74, false), (0x1424, 72, 75, false), (0x119C, 74, 76, false),
    (0x0F6B, 74, 77, false), (0x0D51, 75, 78, false), (0x0BB6, 77, 79, false), (0x0A40, 77, 48, false),
    (0x5832, 80, 81, true), (0x4D1C, 88, 82, false), (0x438E, 89, 83, false), (0x3BDD, 90, 84, false),
    (0x34EE, 91, 85, false), (0x2EAE, 92, 86, false), (0x299A, 93, 87, false), (0x2516, 86, 71, false),
    (0x5570, 88, 89, true), (0x4CA9, 95, 90, false), (0x44D9, 96, 91, false), (0x3E22, 97, 92, false),
    (0x3824, 99, 93, false), (0x32B4, 99, 94, false), (0x2E17, 93, 86, false), (0x56A8, 95, 96, true),
    (0x4F46, 101, 97, false), (0x47E5, 102, 98, false), (0x41CF, 103, 99, false), (0x3C3D, 104, 100, false),
    (0x375E, 99, 93, false), (0x5231, 105, 102, false), (0x4C0F, 106, 103, false), (0x4639, 107, 104, false),
    (0x415E, 103, 99, false), (0x5627, 105, 106, true), (0x50E7, 108, 107, false), (0x4B85, 109, 103, false),
    (0x5597, 110, 109, false), (0x504F, 111, 107, false), (0x5A10, 110, 111, true), (0x5522, 112, 109, false),
    (0x59EB, 112, 111, true),
];

/// The estimate a sign, or a bit of DC refinement, is decoded with: Qe = 0x5A1D,
/// the MPS 0, never adapted (T.81 F.1.4.4.1.3 and G.1.3.1).
const FIXED_QE: u32 = 0x5A1D;

/// A statistics bin: the index of its state in [`STATES`], and its MPS. A bin
/// starts at state 0 with MPS 0 (T.81 F.1.4.4).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Bin {
    state: u8,
    mps: bool,
}

/// How a decision moves its bin's estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Estimate {
    AfterMps,
    AfterLps,
}

/// The decoder of one entropy-coded segment (T.81 D.2).
#[derive(Debug)]
pub(crate) struct Decoder<'a> {
    data: &'a [u8],
    /// The next byte to take.
    pos: usize,
    /// The code register: Cx in bits 16 to 31, C-low below.
    c: u32,
    /// The interval register; 0x10000 stands for 1.
    a: u32,
    /// The bits left in C-low before the next byte is taken.
    ct: u32,
    /// Where the marker that ends the segment begins, once reached.
    marker: Option<usize>,
}

impl<'a> Decoder<'a> {
    /// `INITDEC` (T.81 D.2.7): the decoder of the segment that begins at `pos`.
    pub(crate) fn new(data: &'a [u8], pos: usize) -> Self {
        let mut decoder = Self {
            data,
            pos,
            c: 0,
            a: 0x1_0000,
            ct: 0,
            marker: None,
        };
        decoder.byte_in();
        decoder.c <<= 8;
        decoder.byte_in();
        decoder.c <<= 8;
        decoder.ct = 0;
        decoder
    }

    /// `BYTE_IN` (T.81 D.2.6): the next byte into C-low, the 0x00 stuffed after a
    /// 0xFF data byte taken out; zeros once the segment has reached its marker, as
    /// the end of every segment does.
    fn byte_in(&mut self) {
        if self.marker.is_none() {
            match self.data.get(self.pos) {
                Some(&0xFF) if self.data.get(self.pos + 1) == Some(&0) => {
                    self.c += 0xFF00;
                    self.pos += 2;
                }
                Some(&byte) if byte != 0xFF => {
                    self.c += u32::from(byte) << 8;
                    self.pos += 1;
                }
                _ => self.marker = Some(self.pos),
            }
        }
        self.ct = 8;
    }

    /// `RENORM_D` (T.81 D.2.6).
    fn renormalize(&mut self) {
        while self.a < 0x8000 {
            if self.ct == 0 {
                self.byte_in();
            }
            self.a <<= 1;
            self.c <<= 1;
            self.ct -= 1;
        }
    }

    /// `DECODE` (T.81 D.2.3, with the exchanges of D.2.4 and the estimation of D.2.5) with the estimate `qe` and the MPS `mps`: the
    /// decision, and how the estimate moves, where it does.
    fn decide(&mut self, qe: u32, mps: bool) -> (bool, Option<Estimate>) {
        self.a -= qe;
        if self.c >> 16 < self.a {
            if self.a >= 0x8000 {
                return (mps, None);
            }
            let exchanged = self.a < qe;
            self.renormalize();
            return if exchanged {
                (!mps, Some(Estimate::AfterLps))
            } else {
                (mps, Some(Estimate::AfterMps))
            };
        }
        self.c -= self.a << 16;
        let exchanged = self.a < qe;
        self.a = qe;
        self.renormalize();
        if exchanged {
            (mps, Some(Estimate::AfterMps))
        } else {
            (!mps, Some(Estimate::AfterLps))
        }
    }

    /// A decision with the estimate of `bin`, which it then adapts.
    pub(crate) fn decode(&mut self, bin: &mut Bin) -> bool {
        let (qe, less_probable, more_probable, exchange) = STATES[usize::from(bin.state)];
        let (decision, estimate) = self.decide(u32::from(qe), bin.mps);
        match estimate {
            Some(Estimate::AfterMps) => bin.state = more_probable,
            Some(Estimate::AfterLps) => {
                bin.mps ^= exchange;
                bin.state = less_probable;
            }
            None => {}
        }
        decision
    }

    /// A decision with the fixed estimate of a sign or of a bit of refinement.
    pub(crate) fn fixed(&mut self) -> bool {
        self.decide(FIXED_QE, false).0
    }

    /// Where to look for the marker that ends the segment: where it begins, once
    /// reached, or else the first byte not yet taken.
    pub(crate) fn end(&self) -> usize {
        self.marker.unwrap_or(self.pos)
    }
}

/// The bins of the statistics of a DC table (T.81 Table F.4): S0, SS, SP and SN of
/// each of the five contexts at 0, 4, 8, 12 and 16; X1 to X15 at 20 to 34; M2 to
/// M15 at 35 to 48, each 14 after its X.
pub(crate) type DcBins = [Bin; 49];

/// The bins of the statistics of an AC table (T.81 Table F.5): SE, S0 and SP (also
/// X1) of each k from 1 to 63 at `3 (k - 1)` and after; X2 to X15 and M2 to M15 of
/// the k up to Kx at 189 and 203, of the others at 217 and 231.
pub(crate) type AcBins = [Bin; 245];

const X1: usize = 20;
const M_AFTER_X: usize = 14;

fn coefficient(value: i32) -> Result<i16, Damage> {
    i16::try_from(value).map_err(|_| Damage("it makes a coefficient beyond 16 bits"))
}

/// The magnitude bits below the leading one `m` (0 for none), from the bin
/// `M_AFTER_X` after `x` (T.81 F.2.4.3, Figure F.24); the magnitude, 1 more.
fn magnitude(decoder: &mut Decoder<'_>, bins: &mut [Bin], x: usize, m: i32) -> i32 {
    let mut value = m;
    let mut bit = m >> 1;
    while bit != 0 {
        if decoder.decode(&mut bins[x + M_AFTER_X]) {
            value |= bit;
        }
        bit >>= 1;
    }
    value + 1
}

/// A DC difference (T.81 F.2.4.1), and the context its component's next difference
/// is decoded in, from the conditioning `(L, U)` of the table (F.1.4.4.1.2).
pub(crate) fn dc_difference(
    decoder: &mut Decoder<'_>,
    bins: &mut DcBins,
    context: &mut usize,
    (lower, upper): (u8, u8),
) -> Result<i32, Damage> {
    let base = *context;
    if !decoder.decode(&mut bins[base]) {
        *context = 0;
        return Ok(0);
    }
    let negative = decoder.decode(&mut bins[base + 1]);
    let mut m = 0;
    let mut x = base + 2 + usize::from(negative);
    if decoder.decode(&mut bins[x]) {
        m = 1;
        x = X1;
        while decoder.decode(&mut bins[x]) {
            m <<= 1;
            x += 1;
            if m == 0x8000 {
                return Err(Damage("it holds a DC difference of more than 15 bits"));
            }
        }
    }
    let sign = 4 * usize::from(negative);
    *context = if m < (1 << lower) >> 1 {
        0
    } else if m > (1 << upper) >> 1 {
        12 + sign
    } else {
        4 + sign
    };
    let value = magnitude(decoder, bins, x, m);
    Ok(if negative { -value } else { value })
}

/// Adds a DC difference to the prediction and returns the coefficient, shifted
/// left by the successive approximation `al` (0 outside the progressive process).
pub(crate) fn dc(
    decoder: &mut Decoder<'_>,
    bins: &mut DcBins,
    context: &mut usize,
    conditioning: (u8, u8),
    prediction: &mut i32,
    al: u8,
) -> Result<i16, Damage> {
    let difference = dc_difference(decoder, bins, context, conditioning)?;
    *prediction = prediction
        .checked_add(difference)
        .ok_or(Damage("it makes a DC prediction beyond 32 bits"))?;
    coefficient(prediction.checked_mul(1 << al).unwrap_or(i32::MAX))
}

/// The band `ss..=se` of a block's AC coefficients, each shifted left by `al`: the
/// whole block of the sequential process (1 to 63, 0), or the first scan of a band
/// of the progressive process (T.81 F.2.4.2, G.1.3.2). `kx` is the table's Kx.
pub(crate) fn ac_first(
    decoder: &mut Decoder<'_>,
    bins: &mut AcBins,
    kx: u8,
    (ss, se, al): (u8, u8, u8),
    block: &mut [i16; 64],
) -> Result<(), Damage> {
    let (mut k, se) = (usize::from(ss), usize::from(se));
    while k <= se {
        let mut base = 3 * (k - 1);
        if decoder.decode(&mut bins[base]) {
            break;
        }
        while !decoder.decode(&mut bins[base + 1]) {
            k += 1;
            base += 3;
            if k > se {
                return Err(Damage("it holds a run of zeros past the end of its band"));
            }
        }
        let negative = decoder.fixed();
        let mut x = base + 2;
        let mut m = 0;
        if decoder.decode(&mut bins[x]) {
            m = 1;
            if decoder.decode(&mut bins[x]) {
                m = 2;
                x = if k <= usize::from(kx) { 189 } else { 217 };
                while decoder.decode(&mut bins[x]) {
                    m <<= 1;
                    x += 1;
                    if m == 0x8000 {
                        return Err(Damage("it holds an AC coefficient of more than 15 bits"));
                    }
                }
            }
        }
        let value = magnitude(decoder, bins, x, m);
        let value = if negative { -value } else { value };
        block[usize::from(NATURAL[k])] = coefficient(value.checked_mul(1 << al).unwrap_or(i32::MAX))?;
        k += 1;
    }
    Ok(())
}

/// A bit of refinement of a block's DC coefficient (T.81 G.1.3.1).
pub(crate) fn dc_refine(decoder: &mut Decoder<'_>, al: u8, block: &mut [i16; 64]) {
    if decoder.fixed() {
        block[0] |= 1 << al;
    }
}

/// The band `ss..=se` of a block in a refinement scan (T.81 G.1.3.3): a bit more of
/// each coefficient already nonzero, and the coefficients that become nonzero, of
/// magnitude `2^al`.
pub(crate) fn ac_refine(
    decoder: &mut Decoder<'_>,
    bins: &mut AcBins,
    (ss, se, al): (u8, u8, u8),
    block: &mut [i16; 64],
) -> Result<(), Damage> {
    let p1: i16 = 1 << al;
    let (mut k, se) = (usize::from(ss), usize::from(se));
    // EOBx: the last coefficient of the band that the scans before made nonzero.
    let mut last = se;
    while last > 0 && block[usize::from(NATURAL[last])] == 0 {
        last -= 1;
    }
    while k <= se {
        let mut base = 3 * (k - 1);
        if k > last && decoder.decode(&mut bins[base]) {
            break;
        }
        loop {
            let coefficient = &mut block[usize::from(NATURAL[k])];
            if *coefficient != 0 {
                if decoder.decode(&mut bins[base + 2]) {
                    let step = if *coefficient < 0 { -p1 } else { p1 };
                    *coefficient = coefficient
                        .checked_add(step)
                        .ok_or(Damage("it makes a coefficient beyond 16 bits"))?;
                }
                break;
            }
            if decoder.decode(&mut bins[base + 1]) {
                *coefficient = if decoder.fixed() { -p1 } else { p1 };
                break;
            }
            k += 1;
            base += 3;
            if k > se {
                return Err(Damage("it holds a run of zeros past the end of its band"));
            }
        }
        k += 1;
    }
    Ok(())
}
