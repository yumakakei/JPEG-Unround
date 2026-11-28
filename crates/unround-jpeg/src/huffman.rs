// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! Huffman tables (T.81 Annex C), the typical tables of Annex K.3 that a scan
//! without its own takes, and the Huffman decoding procedures of the sequential
//! (F.2.2), progressive (G.1.2) and lossless (H.1.2.2) processes.

use crate::bits::Bits;
use crate::markers::NATURAL;
use crate::scan::Damage;

/// The bits a code is looked up by at once; longer codes are found length by length.
const LOOKAHEAD: u32 = 9;

const BAD_CODE: Damage = Damage("it holds a code that its Huffman table does not have");

/// A Huffman table of a DHT segment, as decoding looks codes up.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Table {
    /// For each value of the next [`LOOKAHEAD`] bits, the code they begin with, as
    /// its length times 256 plus its value, where the code is that short; else 0.
    fast: Vec<u16>,
    /// For each length 1 to 16, the largest code of that length, or -1.
    largest: [i32; 17],
    /// For each length, the index in `values` of a code's value less the code.
    offset: [i32; 17],
    values: Vec<u8>,
}

impl Table {
    /// The table of the counts of codes of each length 1 to 16 and the values in
    /// the order of their codes (T.81 C.1, C.2), or why it is not a table.
    pub(crate) fn new(counts: &[u8; 16], values: &[u8]) -> Result<Self, &'static str> {
        let mut table = Self {
            fast: vec![0; 1 << LOOKAHEAD],
            largest: [-1; 17],
            offset: [0; 17],
            values: values.to_vec(),
        };
        // The codes of each length count up from twice the one after the last code
        // of the length before (T.81 C.2); 2^16 codes at most, so i32 holds them.
        let mut code: i32 = 0;
        let mut index: i32 = 0;
        for (length, &count) in (1u32..).zip(counts) {
            let at = usize::try_from(length).map_err(|_| "is not a table")?;
            let count = i32::from(count);
            if code + count > 1 << length {
                return Err("has more codes of some length than there are");
            }
            if count > 0 {
                table.largest[at] = code + count - 1;
                table.offset[at] = index - code;
            }
            let first = usize::try_from(index).map_err(|_| "is not a table")?;
            let last = usize::try_from(index + count).map_err(|_| "is not a table")?;
            let codes = values.get(first..last).ok_or("has fewer values than codes")?;
            if length <= LOOKAHEAD {
                let shift = LOOKAHEAD - length;
                let entry = u16::try_from(length << 8).map_err(|_| "is not a table")?;
                for (offset, &value) in codes.iter().enumerate() {
                    let start = (usize::try_from(code).map_err(|_| "is not a table")? + offset) << shift;
                    table.fast[start..start + (1 << shift)].fill(entry | u16::from(value));
                }
            }
            code += count;
            index += count;
            code <<= 1;
        }
        Ok(table)
    }

    /// The value of the next code, or `None` where no code of the table begins the
    /// bits.
    pub(crate) fn decode(&self, bits: &mut Bits<'_>) -> Option<u8> {
        let peek = bits.peek(LOOKAHEAD);
        let entry = self.fast[usize::try_from(peek).ok()?];
        if entry != 0 {
            bits.skip(u32::from(entry >> 8));
            return u8::try_from(entry & 0xFF).ok();
        }
        for length in LOOKAHEAD + 1..=16 {
            let code = i32::try_from(bits.peek(length)).ok()?;
            let at = usize::try_from(length).ok()?;
            if code <= self.largest[at] {
                bits.skip(length);
                return self.values.get(usize::try_from(code + self.offset[at]).ok()?).copied();
            }
        }
        None
    }
}

/// The counts and values of T.81 Tables K.3 to K.6: the typical tables of the
/// luminance DC, chrominance DC, luminance AC and chrominance AC differences and
/// coefficients, which the motion JPEG of AVI files leaves out and decoders supply.
const TYPICAL: [([u8; 16], &[u8]); 4] = [
    (
        [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    ),
    (
        [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    ),
    (
        [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D],
        &[
            0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71,
            0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72,
            0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37,
            0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
            0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83,
            0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3,
            0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
            0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
            0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
        ],
    ),
    (
        [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77],
        &[
            0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13, 0x22,
            0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0, 0x15, 0x62, 0x72, 0xD1,
            0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x35, 0x36,
            0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
            0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A,
            0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A,
            0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA,
            0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
            0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
        ],
    ),
];

/// The typical table for a DC (`ac` false) or AC destination 0 (luminance) or 1
/// (chrominance), or `None` for the others.
pub(crate) fn typical(ac: bool, destination: u8) -> Option<Table> {
    if destination > 1 {
        return None;
    }
    let (counts, values) = &TYPICAL[usize::from(destination) + if ac { 2 } else { 0 }];
    Table::new(counts, values).ok()
}

/// The largest magnitude categories of DC differences and AC coefficients that
/// samples of a precision allow (T.81 F.1.2.1 and F.1.2.2; Tables F.1 and F.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Categories {
    pub(crate) dc: u8,
    pub(crate) ac: u8,
}

impl Categories {
    pub(crate) fn of(precision: u8) -> Self {
        Self {
            dc: precision + 3,
            ac: precision + 2,
        }
    }
}

fn coefficient(value: i32) -> Result<i16, Damage> {
    i16::try_from(value).map_err(|_| Damage("it makes a coefficient beyond 16 bits"))
}

/// A DC difference (T.81 F.2.2.1).
pub(crate) fn dc_difference(bits: &mut Bits<'_>, table: &Table, largest: u8) -> Result<i32, Damage> {
    let category = table.decode(bits).ok_or(BAD_CODE)?;
    if category > largest {
        return Err(Damage(
            "it holds a DC difference of more bits than its precision allows",
        ));
    }
    Ok(bits.value(category))
}

/// Adds a DC difference to the prediction and returns the coefficient, shifted
/// left by the successive approximation `al` (0 outside the progressive process).
pub(crate) fn dc(bits: &mut Bits<'_>, table: &Table, largest: u8, prediction: &mut i32, al: u8) -> Result<i16, Damage> {
    let difference = dc_difference(bits, table, largest)?;
    *prediction = prediction
        .checked_add(difference)
        .ok_or(Damage("it makes a DC prediction beyond 32 bits"))?;
    coefficient(prediction.checked_mul(1 << al).unwrap_or(i32::MAX))
}

/// The AC coefficients of a block of the sequential process (T.81 F.2.2.2).
pub(crate) fn ac_sequential(
    bits: &mut Bits<'_>,
    table: &Table,
    largest: u8,
    block: &mut [i16; 64],
) -> Result<(), Damage> {
    let mut k = 1;
    while k < 64 {
        let symbol = table.decode(bits).ok_or(BAD_CODE)?;
        let (run, size) = (usize::from(symbol >> 4), symbol & 15);
        if size == 0 {
            if run != 15 {
                break;
            }
            k += 16;
            if k > 64 {
                return Err(Damage("it holds a run of zeros past the end of a block"));
            }
            continue;
        }
        k += run;
        if k > 63 {
            return Err(Damage("it holds a run of zeros past the end of a block"));
        }
        if size > largest {
            return Err(Damage(
                "it holds an AC coefficient of more bits than its precision allows",
            ));
        }
        block[usize::from(NATURAL[k])] = coefficient(bits.value(size))?;
        k += 1;
    }
    Ok(())
}

/// The band `ss..=se` of a block in the first scan of an AC band of the
/// progressive process, or a block of a run that ends its band at once (T.81
/// G.1.2.2).
pub(crate) fn ac_first(
    bits: &mut Bits<'_>,
    table: &Table,
    largest: u8,
    band: (u8, u8, u8),
    run: &mut u32,
    block: &mut [i16; 64],
) -> Result<(), Damage> {
    let (ss, se, al) = band;
    if *run > 0 {
        *run -= 1;
        return Ok(());
    }
    let (mut k, se) = (usize::from(ss), usize::from(se));
    while k <= se {
        let symbol = table.decode(bits).ok_or(BAD_CODE)?;
        let (zeros, size) = (symbol >> 4, symbol & 15);
        if size == 0 {
            if zeros < 15 {
                *run = (1 << zeros) + bits.bits(u32::from(zeros)) - 1;
                break;
            }
            k += 16;
            continue;
        }
        k += usize::from(zeros);
        if k > se {
            return Err(Damage("it holds a run of zeros past the end of its band"));
        }
        if size > largest {
            return Err(Damage(
                "it holds an AC coefficient of more bits than its precision allows",
            ));
        }
        block[usize::from(NATURAL[k])] = coefficient(bits.value(size).checked_mul(1 << al).unwrap_or(i32::MAX))?;
        k += 1;
    }
    Ok(())
}

/// The bit `p1` added to the magnitude of a coefficient where its correction bit
/// says so, once: T.81 G.1.2.3's refinement of a coefficient already nonzero.
fn correct(bits: &mut Bits<'_>, coefficient: &mut i16, p1: i16) -> Result<(), Damage> {
    if bits.bit() && *coefficient & p1 == 0 {
        let step = if *coefficient >= 0 { p1 } else { -p1 };
        *coefficient = coefficient
            .checked_add(step)
            .ok_or(Damage("it makes a coefficient beyond 16 bits"))?;
    }
    Ok(())
}

/// The band `ss..=se` of a block in a refinement scan of an AC band of the
/// progressive process (T.81 G.1.2.3): a bit more of each coefficient already
/// nonzero, and the coefficients that become nonzero, of magnitude `2^al`.
pub(crate) fn ac_refine(
    bits: &mut Bits<'_>,
    table: &Table,
    band: (u8, u8, u8),
    run: &mut u32,
    block: &mut [i16; 64],
) -> Result<(), Damage> {
    let (ss, se, al) = band;
    let p1: i16 = 1 << al;
    let (mut k, se) = (usize::from(ss), usize::from(se));
    if *run == 0 {
        while k <= se {
            let symbol = table.decode(bits).ok_or(BAD_CODE)?;
            let (mut zeros, size) = (symbol >> 4, symbol & 15);
            let mut value = 0;
            if size != 0 {
                if size != 1 {
                    return Err(Damage("it holds a refinement of more than one bit"));
                }
                value = if bits.bit() { p1 } else { -p1 };
            } else if zeros != 15 {
                *run = (1 << zeros) + bits.bits(u32::from(zeros));
                break;
            }
            // Past the coefficients already nonzero, each with its correction bit,
            // and `zeros` of those still zero, to the one that the value goes to.
            while k <= se {
                let coefficient = &mut block[usize::from(NATURAL[k])];
                if *coefficient != 0 {
                    correct(bits, coefficient, p1)?;
                } else if zeros == 0 {
                    break;
                } else {
                    zeros -= 1;
                }
                k += 1;
            }
            if value != 0 {
                if k > se {
                    return Err(Damage("it holds a run of zeros past the end of its band"));
                }
                block[usize::from(NATURAL[k])] = value;
            }
            k += 1;
        }
    }
    if *run > 0 {
        // A block of a run that ends the band: the rest of its band holds no new
        // coefficient, and a correction bit for each one already nonzero.
        while k <= se {
            let coefficient = &mut block[usize::from(NATURAL[k])];
            if *coefficient != 0 {
                correct(bits, coefficient, p1)?;
            }
            k += 1;
        }
        *run -= 1;
    }
    Ok(())
}

/// A difference of the lossless process (T.81 H.1.2.2): of category 0 to 16, where
/// 16 is 32768 without further bits.
pub(crate) fn lossless_difference(bits: &mut Bits<'_>, table: &Table) -> Result<i32, Damage> {
    match table.decode(bits).ok_or(BAD_CODE)? {
        16 => Ok(32768),
        category @ 0..=15 => Ok(bits.value(category)),
        _ => Err(Damage("it holds a difference of more than 16 bits")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_are_assigned_by_length() {
        // Two codes of 2 bits (00, 01), one of 3 (100), two of 4 (1010, 1011).
        let mut counts = [0; 16];
        counts[1] = 2;
        counts[2] = 1;
        counts[3] = 2;
        let table = Table::new(&counts, &[7, 8, 9, 10, 11]).expect("a table");
        let data = [0b0001_1001, 0b0101_0111];
        let mut bits = Bits::new(&data, 0);
        let decoded: Vec<_> = (0..5).map(|_| table.decode(&mut bits)).collect();
        assert_eq!(decoded, [Some(7), Some(8), Some(9), Some(10), Some(11)]);
    }

    #[test]
    fn long_codes_are_found_past_the_lookahead() {
        // One code of each length 1 to 15, then two of 16: 0, 10, 110, ...
        let mut counts = [1; 16];
        counts[15] = 2;
        let values: Vec<u8> = (0..17).collect();
        let table = Table::new(&counts, &values).expect("a table");
        // 1111 1111 1111 1110 is the first code of 16 bits; then 1111 1111 1111 1111.
        let data = [0xFF, 0x00, 0xFE, 0xFF, 0x00, 0xFF, 0x00];
        let mut bits = Bits::new(&data, 0);
        assert_eq!(table.decode(&mut bits), Some(15));
        assert_eq!(table.decode(&mut bits), Some(16));
    }

    #[test]
    fn overfull_tables_are_refused() {
        let mut counts = [0; 16];
        counts[0] = 3;
        assert!(Table::new(&counts, &[1, 2, 3]).is_err());
        counts[0] = 2;
        assert!(Table::new(&counts, &[1]).is_err());
    }

    #[test]
    fn typical_tables_are_tables() {
        for ac in [false, true] {
            assert!(typical(ac, 0).is_some());
            assert!(typical(ac, 1).is_some());
            assert!(typical(ac, 2).is_none());
        }
    }

    #[test]
    fn values_of_a_category_extend_to_negatives() {
        // Category 3: 000 is -7, 011 is -4, 100 is 4, 111 is 7.
        let data = [0b0000_1110, 0b0111_1111];
        let mut bits = Bits::new(&data, 0);
        assert_eq!(bits.value(3), -7);
        assert_eq!(bits.value(3), -4);
        assert_eq!(bits.value(3), 4);
        assert_eq!(bits.value(3), 7);
        assert!(!bits.beyond());
    }

    #[test]
    fn reading_past_the_segment_is_noted() {
        let data = [0xAB, 0xFF, 0xD9];
        let mut bits = Bits::new(&data, 0);
        assert_eq!(bits.bits(8), 0xAB);
        assert!(!bits.beyond());
        assert_eq!(bits.bits(4), 0);
        assert!(bits.beyond());
        assert_eq!(bits.end(), 1);
    }
}
