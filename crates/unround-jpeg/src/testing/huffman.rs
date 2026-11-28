// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! Huffman coding (T.81 Annex C, F.1.2, K.2, K.3): the tables, the symbols and bits of a scan as its coding makes
//! them, before its tables are known, and the entropy-coded data they make.

use super::segments::RST0;

/// The class of a Huffman table or of arithmetic conditioning: DC, which the lossless process uses too, or AC
/// (T.81 B.2.4.2, Tc).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Class {
    /// DC coefficients, or lossless differences.
    Dc,
    /// AC coefficients.
    Ac,
}

/// Where a table is defined and from where a scan selects it: its class and its slot, 0 to 3 (T.81 B.2.4.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Destination {
    /// The class.
    pub class: Class,
    /// The slot Th.
    pub slot: u8,
}

impl Destination {
    /// The class in the high four bits and the slot in the low four, as DHT and DAC write them.
    pub fn byte(self) -> u8 {
        (u8::from(self.class == Class::Ac) << 4) | self.slot
    }
}

/// One step of a scan's entropy-coded data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    /// A symbol, coded with the table of this destination.
    Symbol(Destination, u8),
    /// Bits written as they are: the low bits of the value, as many as the count, the most significant first.
    Bits(u16, u8),
    /// The end of a restart interval: 1-bits up to a byte, and the next restart marker.
    Restart,
}

/// The code lengths of T.81 Table K.3 (DC luminance), by category 0 to 11.
const DC_LUMINANCE: [u8; 12] = [2, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9];

/// The code lengths of T.81 Table K.4 (DC chrominance), by category 0 to 11.
const DC_CHROMINANCE: [u8; 12] = [2, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

/// The code lengths of T.81 Table K.5 (AC luminance), by run (row) and size 0 to 10 (column). Size 0 is EOB in run
/// 0 and ZRL in run 15, and has no code in the other runs.
const AC_LUMINANCE: [[u8; 11]; 16] = [
    [4, 2, 2, 3, 4, 5, 7, 8, 10, 16, 16],
    [0, 4, 5, 7, 9, 11, 16, 16, 16, 16, 16],
    [0, 5, 8, 10, 12, 16, 16, 16, 16, 16, 16],
    [0, 6, 9, 12, 16, 16, 16, 16, 16, 16, 16],
    [0, 6, 10, 16, 16, 16, 16, 16, 16, 16, 16],
    [0, 7, 11, 16, 16, 16, 16, 16, 16, 16, 16],
    [0, 7, 12, 16, 16, 16, 16, 16, 16, 16, 16],
    [0, 8, 12, 16, 16, 16, 16, 16, 16, 16, 16],
    [0, 9, 15, 16, 16, 16, 16, 16, 16, 16, 16],
    [0, 9, 16, 16, 16, 16, 16, 16, 16, 16, 16],
    [0, 9, 16, 16, 16, 16, 16, 16, 16, 16, 16],
    [0, 10, 16, 16, 16, 16, 16, 16, 16, 16, 16],
    [0, 10, 16, 16, 16, 16, 16, 16, 16, 16, 16],
    [0, 11, 16, 16, 16, 16, 16, 16, 16, 16, 16],
    [0, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16],
    [11, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16],
];

/// The code lengths of T.81 Table K.6 (AC chrominance), as [`AC_LUMINANCE`].
const AC_CHROMINANCE: [[u8; 11]; 16] = [
    [2, 2, 3, 4, 5, 5, 6, 7, 9, 10, 12],
    [0, 4, 6, 8, 9, 11, 12, 16, 16, 16, 16],
    [0, 5, 8, 10, 12, 15, 16, 16, 16, 16, 16],
    [0, 5, 8, 10, 12, 16, 16, 16, 16, 16, 16],
    [0, 6, 9, 16, 16, 16, 16, 16, 16, 16, 16],
    [0, 6, 10, 16, 16, 16, 16, 16, 16, 16, 16],
    [0, 7, 11, 16, 16, 16, 16, 16, 16, 16, 16],
    [0, 7, 11, 16, 16, 16, 16, 16, 16, 16, 16],
    [0, 8, 16, 16, 16, 16, 16, 16, 16, 16, 16],
    [0, 9, 16, 16, 16, 16, 16, 16, 16, 16, 16],
    [0, 9, 16, 16, 16, 16, 16, 16, 16, 16, 16],
    [0, 9, 16, 16, 16, 16, 16, 16, 16, 16, 16],
    [0, 9, 16, 16, 16, 16, 16, 16, 16, 16, 16],
    [0, 11, 16, 16, 16, 16, 16, 16, 16, 16, 16],
    [0, 14, 16, 16, 16, 16, 16, 16, 16, 16, 16],
    [10, 15, 16, 16, 16, 16, 16, 16, 16, 16, 16],
];

/// A Huffman table as DHT holds it (T.81 B.2.4.2): the number of codes of each length from 1 to 16 (BITS) and the
/// symbols in the order of their codes (HUFFVAL).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Table {
    /// The number of codes of length 1 to 16.
    pub counts: [u8; 16],
    /// The symbols, those with the shortest codes first.
    pub symbols: Vec<u8>,
}

impl Table {
    /// The table whose codes have these lengths, by symbol, 0 where a symbol has no code: its symbols in the order
    /// of their lengths and, within a length, of their values, as T.81 K.3 orders the typical tables.
    fn with_lengths(lengths: &[u8; 256]) -> Self {
        let mut counts = [0; 16];
        let mut symbols = Vec::new();
        for (length, count) in (1..=16).zip(&mut counts) {
            for (symbol, _) in (0..=u8::MAX).zip(lengths).filter(|(_, l)| **l == length) {
                symbols.push(symbol);
                *count += 1;
            }
        }
        Self { counts, symbols }
    }

    /// A typical table of T.81 K.3: for DC differences or AC coefficients of 8-bit precision, of luminance or
    /// chrominance.
    pub fn typical(class: Class, chrominance: bool) -> Self {
        let mut lengths = [0; 256];
        match class {
            Class::Dc => {
                lengths[..12].copy_from_slice(if chrominance { &DC_CHROMINANCE } else { &DC_LUMINANCE });
            }
            Class::Ac => {
                let rows = if chrominance { &AC_CHROMINANCE } else { &AC_LUMINANCE };
                for (run, row) in (0u8..).zip(rows) {
                    for (size, &length) in (0u8..).zip(row) {
                        lengths[usize::from((run << 4) | size)] = length;
                    }
                }
            }
        }
        Self::with_lengths(&lengths)
    }

    /// The table T.81 K.2 makes from the frequencies of the symbols: a Huffman code of the symbols that occur and of
    /// one more code point, so that no symbol's code is all 1-bits, its lengths then limited to 16 bits. A table
    /// whose symbols never occur gets a code for symbol 0, so that it can still be defined.
    pub fn optimal(frequencies: &[u64; 256]) -> Self {
        if frequencies.iter().all(|&frequency| frequency == 0) {
            let mut lengths = [0; 256];
            lengths[0] = 1;
            return Self::with_lengths(&lengths);
        }
        let lengths = code_lengths(frequencies);
        let counts = limited_counts(&lengths);
        // The symbols in the order of their lengths before the limit, then of their values (T.81 Figure K.4).
        let mut symbols: Vec<u8> = (0..=u8::MAX)
            .filter(|&symbol| lengths[usize::from(symbol)] > 0)
            .collect();
        symbols.sort_by_key(|&symbol| lengths[usize::from(symbol)]);
        Self { counts, symbols }
    }

    /// The code of each symbol and its length, 0 for a symbol the table has no code for (T.81 C.2): the codes of
    /// each length in turn, counting up from the last code before them, doubled.
    pub fn codes(&self) -> [(u16, u8); 256] {
        let mut codes = [(0, 0); 256];
        let mut code: u32 = 0;
        let mut symbols = self.symbols.iter();
        for (length, &count) in (1..).zip(&self.counts) {
            for _ in 0..count {
                if let Some(&symbol) = symbols.next() {
                    codes[usize::from(symbol)] = (low16(code), length);
                }
                code += 1;
            }
            code <<= 1;
        }
        codes
    }
}

/// The lengths of the codes of a Huffman code of the symbols that occur, by symbol, and last of the code point that
/// is reserved, 256, with a frequency of 1 (T.81 K.2, Figure K.1): the two least frequent trees merge until one is
/// left, and each merge takes every symbol of both one bit deeper. Of trees equally frequent, that of the larger
/// symbol merges first.
fn code_lengths(frequencies: &[u64; 256]) -> Vec<usize> {
    let mut weights: Vec<u64> = frequencies.iter().copied().chain([1]).collect();
    let mut lengths = vec![0; weights.len()];
    // The symbols of each tree, as a list from its first symbol.
    let mut next: Vec<Option<usize>> = vec![None; weights.len()];
    while let Some(first) = lightest(&weights, None) {
        let Some(second) = lightest(&weights, Some(first)) else {
            break;
        };
        weights[first] += weights[second];
        weights[second] = 0;
        let mut last = first;
        loop {
            lengths[last] += 1;
            match next[last] {
                Some(symbol) => last = symbol,
                None => break,
            }
        }
        next[last] = Some(second);
        let mut symbol = Some(second);
        while let Some(at) = symbol {
            lengths[at] += 1;
            symbol = next[at];
        }
    }
    lengths
}

/// The tree of least positive weight other than `except`, the largest symbol of those of that weight.
fn lightest(weights: &[u64], except: Option<usize>) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (symbol, &weight) in weights.iter().enumerate() {
        if weight > 0 && Some(symbol) != except && best.is_none_or(|best| weight <= weights[best]) {
            best = Some(symbol);
        }
    }
    best
}

/// The number of codes of each length, 1 to 16, of the symbols of these code lengths: the codes longer than 16
/// bits taken up a pair at a time (T.81 Figure K.3), then the code of the reserved code point, one of the longest,
/// taken out.
fn limited_counts(lengths: &[usize]) -> [u8; 16] {
    let longest = lengths.iter().copied().max().unwrap_or(0);
    let mut bits = vec![0usize; longest.max(16) + 1];
    for &length in lengths.iter().filter(|&&length| length > 0) {
        bits[length] += 1;
    }
    let mut i = longest;
    while i > 16 {
        if bits[i] == 0 {
            i -= 1;
            continue;
        }
        // Two codes of length i: one takes the place of their prefix, of length i - 1, and the other goes one
        // level below a shorter code j, which then has a sibling.
        let mut j = i - 2;
        while bits[j] == 0 {
            j -= 1;
        }
        bits[i] -= 2;
        bits[i - 1] += 1;
        bits[j + 1] += 2;
        bits[j] -= 1;
    }
    if let Some(longest) = (1..=16).rev().find(|&length| bits[length] > 0) {
        bits[longest] -= 1;
    }
    let mut counts = [0; 16];
    for (count, &number) in counts.iter_mut().zip(&bits[1..=16]) {
        // A length has at most 255 codes: 256 of one length would leave no room for the reserved code point.
        *count = u8::try_from(number).unwrap_or(u8::MAX);
    }
    counts
}

/// The number of times each symbol of this destination occurs among `events`.
pub fn frequencies(events: &[Event], destination: Destination) -> [u64; 256] {
    let mut frequencies = [0; 256];
    for event in events {
        if let Event::Symbol(at, symbol) = *event
            && at == destination
        {
            frequencies[usize::from(symbol)] += 1;
        }
    }
    frequencies
}

/// The category SSSS of a DC difference, an AC coefficient or a lossless difference, and the bits that follow its
/// code (T.81 F.1.2.1.1, F.1.2.2.1, H.1.2.2): the SSSS low bits of the value, or of the value minus 1 where it is
/// negative. A magnitude of 2^15 or more is category 16, which has no bits after it in the lossless process and
/// does not occur in the DCT ones.
pub fn magnitude(value: i32) -> (u8, u16) {
    let size = value.unsigned_abs();
    if size >= 1 << 15 {
        return (16, 0);
    }
    let mut category = 0;
    let mut rest = size;
    while rest > 0 {
        category += 1;
        rest >>= 1;
    }
    let mask = (1u32 << category) - 1;
    // For a negative value, its low bits less 1 are those of its magnitude, inverted.
    let bits = if value < 0 { !size & mask } else { size };
    (category, low16(bits))
}

/// The low 16 bits of a value.
pub fn low16(value: u32) -> u16 {
    let [low, high, _, _] = value.to_le_bytes();
    u16::from_le_bytes([low, high])
}

/// Bits gathered into bytes, a 0 byte stuffed after each 0xFF one (T.81 F.1.2.3).
#[derive(Debug, Default)]
struct Bits {
    bytes: Vec<u8>,
    buffer: u32,
    count: u8,
}

impl Bits {
    /// Appends the low `count` bits of `value`, at most 16, the most significant first.
    fn put(&mut self, value: u16, count: u8) {
        self.buffer = (self.buffer << count) | (u32::from(value) & ((1 << count) - 1));
        self.count += count;
        while self.count >= 8 {
            self.count -= 8;
            let [byte, ..] = (self.buffer >> self.count).to_le_bytes();
            self.bytes.push(byte);
            if byte == 0xFF {
                self.bytes.push(0);
            }
        }
        self.buffer &= (1 << self.count) - 1;
    }

    /// Fills the last byte with 1-bits (T.81 F.1.2.3).
    fn pad(&mut self) {
        if self.count > 0 {
            self.put(0xFF, 8 - self.count);
        }
    }
}

/// The entropy-coded data of a scan's events with these tables: its segments, each padded with 1-bits to a byte,
/// with the restart markers RST0 to RST7 between them in turn.
pub fn encode(events: &[Event], tables: &[(Destination, Table)]) -> Result<Vec<u8>, String> {
    let codes: Vec<(Destination, [(u16, u8); 256])> = tables
        .iter()
        .map(|(destination, table)| (*destination, table.codes()))
        .collect();
    let mut bits = Bits::default();
    let mut restarts = 0;
    for event in events {
        match *event {
            Event::Symbol(destination, symbol) => {
                let (code, length) = codes
                    .iter()
                    .find(|(at, _)| *at == destination)
                    .map_or((0, 0), |(_, codes)| codes[usize::from(symbol)]);
                if length == 0 {
                    return Err(format!(
                        "the Huffman table {destination:?} has no code for the symbol 0x{symbol:02X}"
                    ));
                }
                bits.put(code, length);
            }
            Event::Bits(value, count) => bits.put(value, count),
            Event::Restart => {
                bits.pad();
                bits.bytes.extend([0xFF, RST0 + restarts]);
                restarts = (restarts + 1) % 8;
            }
        }
    }
    bits.pad();
    Ok(bits.bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The code of a symbol as a string of bits.
    fn code(table: &Table, symbol: u8) -> String {
        let (code, length) = table.codes()[usize::from(symbol)];
        (0..length)
            .rev()
            .map(|bit| if (code >> bit) & 1 == 1 { '1' } else { '0' })
            .collect()
    }

    #[test]
    fn the_typical_tables_have_the_codes_of_k3() {
        let dc = Table::typical(Class::Dc, false);
        assert_eq!(dc.counts, [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(
            (code(&dc, 0), code(&dc, 5), code(&dc, 11)),
            ("00".into(), "110".into(), "111111110".into())
        );
        let dc = Table::typical(Class::Dc, true);
        assert_eq!(dc.counts, [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]);
        assert_eq!(code(&dc, 11), "11111111110");
        let ac = Table::typical(Class::Ac, false);
        assert_eq!(ac.counts, [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D]);
        assert_eq!(ac.symbols[..8], [0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12]);
        assert_eq!(
            (code(&ac, 0x00), code(&ac, 0x01), code(&ac, 0xF0)),
            ("1010".into(), "00".into(), "11111111001".into())
        );
        assert_eq!(code(&ac, 0xFA), "1111111111111110");
        let ac = Table::typical(Class::Ac, true);
        assert_eq!(ac.counts, [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77]);
        assert_eq!((code(&ac, 0x00), code(&ac, 0xF0)), ("00".into(), "1111111010".into()));
    }

    /// Checks that a table's codes are a prefix code of at most 16 bits with no code of all 1-bits, for exactly
    /// the symbols that occur.
    fn check(table: &Table, frequencies: &[u64; 256]) {
        let codes = table.codes();
        let mut kraft = 0u64;
        for (symbol, &(code, length)) in codes.iter().enumerate() {
            assert_eq!(length > 0, frequencies[symbol] > 0, "symbol {symbol}");
            if length > 0 {
                assert!(length <= 16);
                assert_ne!(
                    u32::from(code),
                    (1 << length) - 1,
                    "symbol {symbol} has the code of all 1-bits"
                );
                kraft += 1 << (16 - length);
            }
        }
        assert!(kraft < 1 << 16);
        for (a, &(code_a, length_a)) in codes.iter().enumerate().filter(|(_, (_, length))| *length > 0) {
            for &(code_b, length_b) in codes.iter().skip(a + 1).filter(|(_, length)| *length > 0) {
                let shorter = length_a.min(length_b);
                assert_ne!(
                    code_a >> (length_a - shorter),
                    code_b >> (length_b - shorter),
                    "a prefix"
                );
            }
        }
    }

    #[test]
    fn optimal_tables_are_prefix_codes_of_at_most_16_bits() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut random = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for round in 0..200 {
            let mut frequencies = [0; 256];
            let used = 1 + random() % 256;
            for _ in 0..used {
                let symbol = usize::try_from(random() % 256).unwrap();
                frequencies[symbol] += 1 + random() % (1 << (round % 40));
            }
            check(&Table::optimal(&frequencies), &frequencies);
        }
        // Frequencies that grow as the Fibonacci numbers make a Huffman code as deep as there are symbols.
        let mut frequencies = [0; 256];
        let (mut a, mut b) = (1u64, 1u64);
        for frequency in frequencies.iter_mut().take(40) {
            *frequency = a;
            (a, b) = (b, a + b);
        }
        check(&Table::optimal(&frequencies), &frequencies);
        let mut frequencies = [0; 256];
        frequencies[7] = 5;
        let table = Table::optimal(&frequencies);
        assert_eq!((table.counts[0], table.symbols.as_slice()), (1, [7].as_slice()));
    }

    #[test]
    fn magnitudes_follow_f1_2_1_1() {
        assert_eq!(magnitude(0), (0, 0));
        assert_eq!(magnitude(1), (1, 1));
        assert_eq!(magnitude(-1), (1, 0));
        assert_eq!(magnitude(-5), (3, 0b010));
        assert_eq!(magnitude(2047), (11, 2047));
        assert_eq!(magnitude(-2047), (11, 0));
        assert_eq!(magnitude(32767), (15, 32767));
        assert_eq!(magnitude(32768), (16, 0));
    }

    #[test]
    fn bits_are_stuffed_and_padded() {
        let events = [
            Event::Bits(0xFF, 8),
            Event::Bits(0b101, 3),
            Event::Restart,
            Event::Bits(0x7F, 7),
        ];
        assert_eq!(
            encode(&events, &[]).unwrap(),
            [0xFF, 0x00, 0b1011_1111, 0xFF, 0xD0, 0xFF, 0x00]
        );
    }
}
