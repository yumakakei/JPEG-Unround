// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! The arithmetic coder of T.81 Annex D: the encoder of the QM-coder, with its probability estimation.

use std::cmp::Ordering;

/// The probability estimation state machine of T.81 Table D.2: for each index, Qe, `Next_Index_LPS`,
/// `Next_Index_MPS` and `Switch_MPS`.
const ESTIMATES: [(u16, u8, u8, bool); 113] = [
    (0x5A1D, 1, 1, true),
    (0x2586, 14, 2, false),
    (0x1114, 16, 3, false),
    (0x080B, 18, 4, false),
    (0x03D8, 20, 5, false),
    (0x01DA, 23, 6, false),
    (0x00E5, 25, 7, false),
    (0x006F, 28, 8, false),
    (0x0036, 30, 9, false),
    (0x001A, 33, 10, false),
    (0x000D, 35, 11, false),
    (0x0006, 9, 12, false),
    (0x0003, 10, 13, false),
    (0x0001, 12, 13, false),
    (0x5A7F, 15, 15, true),
    (0x3F25, 36, 16, false),
    (0x2CF2, 38, 17, false),
    (0x207C, 39, 18, false),
    (0x17B9, 40, 19, false),
    (0x1182, 42, 20, false),
    (0x0CEF, 43, 21, false),
    (0x09A1, 45, 22, false),
    (0x072F, 46, 23, false),
    (0x055C, 48, 24, false),
    (0x0406, 49, 25, false),
    (0x0303, 51, 26, false),
    (0x0240, 52, 27, false),
    (0x01B1, 54, 28, false),
    (0x0144, 56, 29, false),
    (0x00F5, 57, 30, false),
    (0x00B7, 59, 31, false),
    (0x008A, 60, 32, false),
    (0x0068, 62, 33, false),
    (0x004E, 63, 34, false),
    (0x003B, 32, 35, false),
    (0x002C, 33, 9, false),
    (0x5AE1, 37, 37, true),
    (0x484C, 64, 38, false),
    (0x3A0D, 65, 39, false),
    (0x2EF1, 67, 40, false),
    (0x261F, 68, 41, false),
    (0x1F33, 69, 42, false),
    (0x19A8, 70, 43, false),
    (0x1518, 72, 44, false),
    (0x1177, 73, 45, false),
    (0x0E74, 74, 46, false),
    (0x0BFB, 75, 47, false),
    (0x09F8, 77, 48, false),
    (0x0861, 78, 49, false),
    (0x0706, 79, 50, false),
    (0x05CD, 48, 51, false),
    (0x04DE, 50, 52, false),
    (0x040F, 50, 53, false),
    (0x0363, 51, 54, false),
    (0x02D4, 52, 55, false),
    (0x025C, 53, 56, false),
    (0x01F8, 54, 57, false),
    (0x01A4, 55, 58, false),
    (0x0160, 56, 59, false),
    (0x0125, 57, 60, false),
    (0x00F6, 58, 61, false),
    (0x00CB, 59, 62, false),
    (0x00AB, 61, 63, false),
    (0x008F, 61, 32, false),
    (0x5B12, 65, 65, true),
    (0x4D04, 80, 66, false),
    (0x412C, 81, 67, false),
    (0x37D8, 82, 68, false),
    (0x2FE8, 83, 69, false),
    (0x293C, 84, 70, false),
    (0x2379, 86, 71, false),
    (0x1EDF, 87, 72, false),
    (0x1AA9, 87, 73, false),
    (0x174E, 72, 74, false),
    (0x1424, 72, 75, false),
    (0x119C, 74, 76, false),
    (0x0F6B, 74, 77, false),
    (0x0D51, 75, 78, false),
    (0x0BB6, 77, 79, false),
    (0x0A40, 77, 48, false),
    (0x5832, 80, 81, true),
    (0x4D1C, 88, 82, false),
    (0x438E, 89, 83, false),
    (0x3BDD, 90, 84, false),
    (0x34EE, 91, 85, false),
    (0x2EAE, 92, 86, false),
    (0x299A, 93, 87, false),
    (0x2516, 86, 71, false),
    (0x5570, 88, 89, true),
    (0x4CA9, 95, 90, false),
    (0x44D9, 96, 91, false),
    (0x3E22, 97, 92, false),
    (0x3824, 99, 93, false),
    (0x32B4, 99, 94, false),
    (0x2E17, 93, 86, false),
    (0x56A8, 95, 96, true),
    (0x4F46, 101, 97, false),
    (0x47E5, 102, 98, false),
    (0x41CF, 103, 99, false),
    (0x3C3D, 104, 100, false),
    (0x375E, 99, 93, false),
    (0x5231, 105, 102, false),
    (0x4C0F, 106, 103, false),
    (0x4639, 107, 104, false),
    (0x415E, 103, 99, false),
    (0x5627, 105, 106, true),
    (0x50E7, 108, 107, false),
    (0x4B85, 109, 103, false),
    (0x5597, 110, 109, false),
    (0x504F, 111, 107, false),
    (0x5A10, 110, 111, true),
    (0x5522, 112, 109, false),
    (0x59EB, 112, 111, true),
];

/// The estimate of the decisions coded with a fixed probability of about one half: the sign of an AC coefficient
/// and the refinement bits of DC and of newly nonzero AC coefficients (T.81 F.1.4.4.2, G.1.3). Its MPS is 0 and
/// it never adapts.
const FIXED: u32 = 0x5A1D;

/// A statistics bin: its index into Table D.2 and its more probable symbol (T.81 D.1.5). A new bin has index 0
/// and MPS 0, as Initenc sets every bin at the start of a scan and of each restart interval.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Context {
    index: u8,
    mps: bool,
}

/// The encoder of the QM-coder (T.81 D.1): the interval register A, the code register C, the counter CT of the
/// shifts left before the next byte, the byte B that a carry may still reach, and the count ST of the 0xFF bytes
/// after it that a carry would turn into zeros.
#[derive(Debug)]
pub struct Encoder {
    a: u32,
    c: u32,
    ct: u32,
    pending: Option<u8>,
    stacked: usize,
    bytes: Vec<u8>,
}

impl Encoder {
    /// A new encoder (T.81 Initenc): A = 0x10000, C = 0, CT = 11, no byte yet.
    pub fn new() -> Self {
        Self {
            a: 0x1_0000,
            c: 0,
            ct: 11,
            pending: None,
            stacked: 0,
            bytes: Vec::new(),
        }
    }

    /// Codes the decision `bit` with the statistics of `context`, and adapts them (T.81 `Code_0`, `Code_1`, D.1.4,
    /// D.1.5).
    pub fn code(&mut self, context: &mut Context, bit: bool) {
        let (qe, after_less_probable, after_more_probable, switch) = ESTIMATES[usize::from(context.index)];
        let mps = bit == context.mps;
        if self.split(u32::from(qe), mps) {
            if mps {
                context.index = after_more_probable;
            } else {
                if switch {
                    context.mps = !context.mps;
                }
                context.index = after_less_probable;
            }
            self.renormalize();
        }
    }

    /// Codes the decision `bit` with the fixed estimate [`FIXED`], whose MPS is 0.
    pub fn code_fixed(&mut self, bit: bool) {
        if self.split(FIXED, !bit) {
            self.renormalize();
        }
    }

    /// Narrows the interval to the MPS's sub-interval, the lower one of A - Qe, or to the LPS's, the upper one of
    /// Qe, the two exchanged where the LPS's would be the larger (T.81 `Code_MPS`, `Code_LPS`); says whether A then
    /// needs renormalization, as it does after every LPS.
    fn split(&mut self, qe: u32, mps: bool) -> bool {
        self.a -= qe;
        if mps {
            if self.a >= 0x8000 {
                return false;
            }
            if self.a < qe {
                self.c += self.a;
                self.a = qe;
            }
        } else if self.a >= qe {
            self.c += self.a;
            self.a = qe;
        }
        true
    }

    /// Doubles A and C until A is 0x8000 or more, a byte out every 8 doublings (T.81 `Renorm_e`).
    fn renormalize(&mut self) {
        loop {
            self.a <<= 1;
            self.c <<= 1;
            self.ct -= 1;
            if self.ct == 0 {
                self.byte_out();
                self.ct = 8;
            }
            if self.a >= 0x8000 {
                break;
            }
        }
    }

    /// Takes the byte above the 19 low bits of C out of it (T.81 `Byte_out`): with a carry, into the pending byte,
    /// which is then written with the stacked 0xFF bytes turned to zeros; a 0xFF byte is stacked, as a carry may
    /// still reach it; any other is written after the pending byte and the stacked ones, and is pending in turn.
    fn byte_out(&mut self) {
        let t = self.c >> 19;
        match t.cmp(&0xFF) {
            Ordering::Greater => {
                // The three spacer bits of C keep the pending byte below 0xFF, and the first byte from a carry.
                if let Some(byte) = self.pending {
                    self.emit(byte + 1);
                }
                self.bytes.extend(std::iter::repeat_n(0, self.stacked));
                self.stacked = 0;
                self.pending = Some(t.to_le_bytes()[0]);
            }
            Ordering::Equal => self.stacked += 1,
            Ordering::Less => {
                if let Some(byte) = self.pending {
                    self.emit(byte);
                }
                self.emit_stacked();
                self.pending = Some(t.to_le_bytes()[0]);
            }
        }
        self.c &= 0x7_FFFF;
    }

    /// Writes a byte, and a zero after it where it is 0xFF (T.81 `Stuff_0`).
    fn emit(&mut self, byte: u8) {
        self.bytes.push(byte);
        if byte == 0xFF {
            self.bytes.push(0);
        }
    }

    /// Writes the stacked 0xFF bytes, each with its stuffed zero.
    fn emit_stacked(&mut self) {
        for _ in 0..self.stacked {
            self.bytes.extend([0xFF, 0]);
        }
        self.stacked = 0;
    }

    /// Ends the entropy-coded segment and gives its bytes (T.81 Flush): C set to the value of the interval with
    /// the most trailing zero bits (`Clear_final_bits`), its bytes written out, and the zero bytes at the end, which a
    /// decoder supplies itself, left out, but for the zero stuffed after a final 0xFF.
    pub fn finish(mut self) -> Vec<u8> {
        let top = (self.c + self.a - 1) & 0xFFFF_0000;
        self.c = if top < self.c { top + 0x8000 } else { top };
        self.c <<= self.ct;
        self.byte_out();
        self.c <<= 8;
        self.byte_out();
        if let Some(byte) = self.pending.take() {
            self.emit(byte);
        }
        self.emit_stacked();
        while self.bytes.last() == Some(&0) && !self.bytes.ends_with(&[0xFF, 0]) {
            self.bytes.pop();
        }
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A decoder of the QM-coder written apart from the encoder, a bit at a time: the offset D of the code value
    /// within the interval, compared with A - Qe, as T.81 D.2 decodes. The entropy-coded data ends at a marker,
    /// after which it is zeros.
    struct Decoder<'a> {
        bytes: &'a [u8],
        position: usize,
        byte: u8,
        bits: u8,
        a: u32,
        d: u32,
    }

    impl<'a> Decoder<'a> {
        fn new(bytes: &'a [u8]) -> Self {
            let mut decoder = Self {
                bytes,
                position: 0,
                byte: 0,
                bits: 0,
                a: 0x1_0000,
                d: 0,
            };
            for _ in 0..16 {
                decoder.d = (decoder.d << 1) | decoder.bit();
            }
            decoder
        }

        fn bit(&mut self) -> u32 {
            if self.bits == 0 {
                self.byte = match self.bytes.get(self.position..) {
                    Some([0xFF, 0, ..]) => {
                        self.position += 2;
                        0xFF
                    }
                    Some([0xFF, ..] | []) | None => 0,
                    Some([byte, ..]) => {
                        self.position += 1;
                        *byte
                    }
                };
                self.bits = 8;
            }
            self.bits -= 1;
            u32::from((self.byte >> self.bits) & 1)
        }

        /// Decodes a decision; says it, and whether it was the more probable one and A needs renormalizing.
        fn decide(&mut self, qe: u32, mps: bool) -> (bool, bool, bool) {
            let lower = self.a - qe;
            let (more_probable, renormalize) = if self.d >= lower {
                self.d -= lower;
                let exchanged = lower < qe;
                self.a = qe;
                (exchanged, true)
            } else {
                self.a = lower;
                (lower >= qe || lower >= 0x8000, lower < 0x8000)
            };
            while self.a < 0x8000 {
                self.a <<= 1;
                self.d = (self.d << 1) | self.bit();
            }
            (if more_probable { mps } else { !mps }, more_probable, renormalize)
        }

        fn decode(&mut self, context: &mut Context) -> bool {
            let (qe, after_less_probable, after_more_probable, switch) = ESTIMATES[usize::from(context.index)];
            let (bit, more_probable, renormalized) = self.decide(u32::from(qe), context.mps);
            if !more_probable {
                if switch {
                    context.mps = !context.mps;
                }
                context.index = after_less_probable;
            } else if renormalized {
                context.index = after_more_probable;
            }
            bit
        }

        fn decode_fixed(&mut self) -> bool {
            self.decide(FIXED, false).0
        }
    }

    #[test]
    fn decisions_come_back() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut random = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for round in 0..300 {
            // Contexts that each lean to one side by a chance of their own, many of them strongly, so that long runs
            // of 0xFF bytes and carries through them occur.
            let leanings: Vec<u64> = (0..8).map(|_| random() % 1001).collect();
            let length = usize::try_from(random() % 20_000).unwrap() + round;
            let decisions: Vec<(usize, bool)> = (0..length)
                .map(|_| {
                    let context = usize::try_from(random() % 9).unwrap();
                    let lean = leanings.get(context).copied().unwrap_or(500);
                    (context, random() % 1000 < lean)
                })
                .collect();
            let mut encoder = Encoder::new();
            let mut contexts = [Context::default(); 8];
            for &(context, bit) in &decisions {
                match contexts.get_mut(context) {
                    Some(context) => encoder.code(context, bit),
                    None => encoder.code_fixed(bit),
                }
            }
            let mut bytes = encoder.finish();
            bytes.extend([0xFF, 0xD9]);
            let mut decoder = Decoder::new(&bytes);
            let mut contexts = [Context::default(); 8];
            for (index, &(context, bit)) in decisions.iter().enumerate() {
                let back = match contexts.get_mut(context) {
                    Some(context) => decoder.decode(context),
                    None => decoder.decode_fixed(),
                };
                assert_eq!(back, bit, "round {round}, decision {index}");
            }
        }
    }

    #[test]
    fn table_d2_is_a_state_machine() {
        let switching = [0, 14, 36, 64, 80, 88, 95, 105, 110, 112];
        for (index, &(qe, lps, mps, switch)) in ESTIMATES.iter().enumerate() {
            assert!(qe > 0 && qe < 0x8000, "index {index}");
            assert!(
                usize::from(lps) < ESTIMATES.len() && usize::from(mps) < ESTIMATES.len(),
                "index {index}"
            );
            assert_eq!(switch, switching.contains(&index), "index {index}");
        }
    }
}
