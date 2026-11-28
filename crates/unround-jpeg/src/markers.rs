// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! The markers of T.81 Annex B: finding them in the data, and the frame and scan
//! headers and the tables their segments carry.

use crate::huffman;
use crate::{Error, ErrorKind};

// Marker codes, T.81 Table B.1.
pub(crate) const SOF0: u8 = 0xC0;
pub(crate) const SOF1: u8 = 0xC1;
pub(crate) const SOF2: u8 = 0xC2;
pub(crate) const SOF3: u8 = 0xC3;
pub(crate) const DHT: u8 = 0xC4;
pub(crate) const SOF9: u8 = 0xC9;
pub(crate) const SOF10: u8 = 0xCA;
pub(crate) const SOF11: u8 = 0xCB;
pub(crate) const DAC: u8 = 0xCC;
pub(crate) const RST0: u8 = 0xD0;
pub(crate) const RST7: u8 = 0xD7;
pub(crate) const SOI: u8 = 0xD8;
pub(crate) const EOI: u8 = 0xD9;
pub(crate) const SOS: u8 = 0xDA;
pub(crate) const DQT: u8 = 0xDB;
pub(crate) const DNL: u8 = 0xDC;
pub(crate) const DRI: u8 = 0xDD;
pub(crate) const DHP: u8 = 0xDE;
pub(crate) const EXP: u8 = 0xDF;
pub(crate) const APP0: u8 = 0xE0;
pub(crate) const APP1: u8 = 0xE1;
pub(crate) const APP2: u8 = 0xE2;
pub(crate) const APP14: u8 = 0xEE;
pub(crate) const APP15: u8 = 0xEF;
pub(crate) const COM: u8 = 0xFE;
pub(crate) const TEM: u8 = 0x01;

/// The natural index (`v x 8 + u`) of each coefficient in zig-zag order, the order
/// in which the coefficients and quantization tables are coded (T.81 Figure A.6).
pub(crate) const NATURAL: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21,
    28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54,
    47, 55, 62, 63,
];

/// A marker segment that cannot be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Bad {
    /// It runs past the end of the data.
    Truncated,
    /// Its length is less than the two bytes of the length itself.
    Short(u16),
}

/// The data, and the position up to which it has been read.
#[derive(Debug)]
pub(crate) struct Stream<'a> {
    pub(crate) data: &'a [u8],
    pub(crate) pos: usize,
}

/// A marker found by [`Stream::next_marker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Found {
    /// The marker's code, the byte after its 0xFF.
    pub(crate) code: u8,
    /// The bytes before it that were not part of a marker.
    pub(crate) skipped: usize,
}

impl<'a> Stream<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// The next marker, and how many bytes before it were not part of one; the
    /// position is then after its code. Fill bytes, 0xFF before a code, are part of
    /// the marker (T.81 B.1.1.2), and 0xFF 0x00 is not a marker. `None` at the end of
    /// the data.
    pub(crate) fn next_marker(&mut self) -> Option<Found> {
        let start = self.pos;
        loop {
            let first = self.pos + self.data.get(self.pos..)?.iter().position(|&byte| byte == 0xFF)?;
            let mut at = first + 1;
            while self.data.get(at) == Some(&0xFF) {
                at += 1;
            }
            match self.data.get(at) {
                None => {
                    self.pos = self.data.len();
                    return None;
                }
                Some(0) => self.pos = at + 1,
                Some(&code) => {
                    self.pos = at + 1;
                    return Some(Found {
                        code,
                        skipped: first - start,
                    });
                }
            }
        }
    }

    /// The payload of the segment whose marker was just read: the bytes after its
    /// length, as many as the length says. The position is then after it.
    pub(crate) fn segment(&mut self) -> Result<&'a [u8], Bad> {
        let bytes = self.data.get(self.pos..self.pos + 2).ok_or(Bad::Truncated)?;
        let length = u16::from_be_bytes([bytes[0], bytes[1]]);
        if length < 2 {
            return Err(Bad::Short(length));
        }
        let end = self.pos + usize::from(length);
        let payload = self.data.get(self.pos + 2..end).ok_or(Bad::Truncated)?;
        self.pos = end;
        Ok(payload)
    }
}

/// One component of a frame header (T.81 B.2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ComponentHeader {
    pub(crate) id: u8,
    pub(crate) h: u8,
    pub(crate) v: u8,
    pub(crate) slot: u8,
}

/// A frame header (T.81 B.2.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FrameHeader {
    /// The SOF marker's code.
    pub(crate) marker: u8,
    pub(crate) precision: u8,
    pub(crate) lines: u16,
    pub(crate) samples: u16,
    pub(crate) components: Vec<ComponentHeader>,
}

impl FrameHeader {
    pub(crate) fn lossless(&self) -> bool {
        self.marker == SOF3
    }

    pub(crate) fn progressive(&self) -> bool {
        matches!(self.marker, SOF2 | SOF10)
    }

    pub(crate) fn arithmetic(&self) -> bool {
        matches!(self.marker, SOF9 | SOF10)
    }
}

fn be16(bytes: &[u8], at: usize) -> u16 {
    u16::from_be_bytes([bytes[at], bytes[at + 1]])
}

/// The frame header of an SOF segment of one of the processes this crate reads.
pub(crate) fn frame(marker: u8, payload: &[u8]) -> Result<FrameHeader, Error> {
    if payload.len() < 6 {
        return Err(Error::decode(format!(
            "the frame header is {} bytes, fewer than the 6 before its components",
            payload.len()
        )));
    }
    let count = usize::from(payload[5]);
    if payload.len() != 6 + 3 * count {
        return Err(Error::decode(format!(
            "the frame header is {} bytes, not the {} of its {count} components",
            payload.len(),
            6 + 3 * count
        )));
    }
    let header = FrameHeader {
        marker,
        precision: payload[0],
        lines: be16(payload, 1),
        samples: be16(payload, 3),
        components: payload[6..]
            .as_chunks::<3>()
            .0
            .iter()
            .map(|bytes| ComponentHeader {
                id: bytes[0],
                h: bytes[1] >> 4,
                v: bytes[1] & 15,
                slot: bytes[2],
            })
            .collect(),
    };
    check_frame(&header)?;
    Ok(header)
}

fn check_frame(header: &FrameHeader) -> Result<(), Error> {
    let precision = header.precision;
    if header.lossless() {
        if !(2..=16).contains(&precision) {
            return Err(Error::decode(format!(
                "the lossless frame has samples of {precision} bits, not 2 to 16"
            )));
        }
    } else if precision != 8 && precision != 12 {
        return Err(Error::new(
            ErrorKind::Unsupported,
            format!("a DCT frame of {precision}-bit samples is not read: T.81 has 8 and 12"),
        ));
    }
    if header.lines == 0 {
        return Err(Error::new(
            ErrorKind::Unsupported,
            "the frame leaves its number of lines to a DNL marker, which is not read",
        ));
    }
    if header.samples == 0 {
        return Err(Error::decode("the frame has no samples across"));
    }
    if header.components.is_empty() {
        return Err(Error::decode("the frame has no components"));
    }
    for (index, component) in header.components.iter().enumerate() {
        if !(1..=4).contains(&component.h) || !(1..=4).contains(&component.v) {
            return Err(Error::decode(format!(
                "component {} has sampling factors {} x {}, not 1 to 4",
                component.id, component.h, component.v
            )));
        }
        if !header.lossless() && component.slot > 3 {
            return Err(Error::decode(format!(
                "component {} names quantization table {}, not 0 to 3",
                component.id, component.slot
            )));
        }
        if header.components[..index].iter().any(|other| other.id == component.id) {
            return Err(Error::decode(format!(
                "two components of the frame have the identifier {}",
                component.id
            )));
        }
    }
    Ok(())
}

/// One component of a scan header: its index in the frame and its tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScanComponent {
    pub(crate) index: usize,
    pub(crate) dc: u8,
    pub(crate) ac: u8,
}

/// A scan header (T.81 B.2.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ScanHeader {
    pub(crate) components: Vec<ScanComponent>,
    pub(crate) ss: u8,
    pub(crate) se: u8,
    pub(crate) ah: u8,
    pub(crate) al: u8,
}

/// The scan header of an SOS segment, its components looked up in the frame.
pub(crate) fn scan(payload: &[u8], frame: &FrameHeader) -> Result<ScanHeader, Error> {
    let count = usize::from(*payload.first().unwrap_or(&0));
    if !(1..=4).contains(&count) {
        return Err(Error::decode(format!("the scan has {count} components, not 1 to 4")));
    }
    if payload.len() != 4 + 2 * count {
        return Err(Error::decode(format!(
            "the scan header is {} bytes, not the {} of its {count} components",
            payload.len(),
            4 + 2 * count
        )));
    }
    let mut components: Vec<ScanComponent> = Vec::with_capacity(count);
    for bytes in payload[1..=2 * count].as_chunks::<2>().0 {
        let id = bytes[0];
        let index = frame
            .components
            .iter()
            .position(|component| component.id == id)
            .ok_or_else(|| Error::decode(format!("the scan names component {id}, which the frame does not have")))?;
        if components.iter().any(|component| component.index == index) {
            return Err(Error::decode(format!("the scan names component {id} twice")));
        }
        let (dc, ac) = (bytes[1] >> 4, bytes[1] & 15);
        if dc > 3 || ac > 3 {
            return Err(Error::decode(format!(
                "the scan gives component {id} the entropy tables {dc} and {ac}, not 0 to 3"
            )));
        }
        components.push(ScanComponent { index, dc, ac });
    }
    let tail = &payload[1 + 2 * count..];
    Ok(ScanHeader {
        components,
        ss: tail[0],
        se: tail[1],
        ah: tail[2] >> 4,
        al: tail[2] & 15,
    })
}

/// Reads the tables of a DQT segment into their slots (T.81 B.2.4.1).
pub(crate) fn quantization(payload: &[u8], slots: &mut [Option<[u16; 64]>; 4]) -> Result<(), Error> {
    let mut rest = payload;
    while let Some(&first) = rest.first() {
        let (precision, slot) = (first >> 4, usize::from(first & 15));
        let size = match precision {
            0 => 64,
            1 => 128,
            _ => {
                return Err(Error::decode(format!(
                    "a DQT table has precision {precision}, not 0 or 1"
                )));
            }
        };
        if slot > 3 {
            return Err(Error::decode(format!("a DQT table is for slot {slot}, not 0 to 3")));
        }
        let entries = rest
            .get(1..=size)
            .ok_or_else(|| Error::decode("a DQT table is cut short"))?;
        let mut table = [0; 64];
        for (k, &natural) in NATURAL.iter().enumerate() {
            table[usize::from(natural)] = if precision == 0 {
                u16::from(entries[k])
            } else {
                be16(entries, 2 * k)
            };
        }
        slots[slot] = Some(table);
        rest = &rest[1 + size..];
    }
    Ok(())
}

/// The Huffman tables of the scans to come, by class and destination.
#[derive(Debug, Clone, Default)]
pub(crate) struct HuffmanTables {
    pub(crate) dc: [Option<huffman::Table>; 4],
    pub(crate) ac: [Option<huffman::Table>; 4],
}

/// Reads the tables of a DHT segment into their destinations (T.81 B.2.4.2).
pub(crate) fn huffman_tables(payload: &[u8], tables: &mut HuffmanTables) -> Result<(), Error> {
    let mut rest = payload;
    while let Some(&first) = rest.first() {
        let (class, destination) = (first >> 4, usize::from(first & 15));
        if class > 1 || destination > 3 {
            return Err(Error::decode(format!(
                "a DHT table is of class {class} and destination {destination}, not 0 or 1 and 0 to 3"
            )));
        }
        let counts: [u8; 16] = rest
            .get(1..17)
            .and_then(|bytes| bytes.try_into().ok())
            .ok_or_else(|| Error::decode("a DHT table is cut short"))?;
        let total: usize = counts.iter().map(|&count| usize::from(count)).sum();
        let values = rest
            .get(17..17 + total)
            .ok_or_else(|| Error::decode("a DHT table is cut short"))?;
        let table = huffman::Table::new(&counts, values).map_err(|why| Error::decode(format!("a DHT table {why}")))?;
        if class == 0 {
            tables.dc[destination] = Some(table);
        } else {
            tables.ac[destination] = Some(table);
        }
        rest = &rest[17 + total..];
    }
    Ok(())
}

/// The conditioning of the arithmetic coder's statistics (T.81 B.2.4.3, F.1.4.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Conditioning {
    /// (L, U) of each DC table.
    pub(crate) dc: [(u8, u8); 4],
    /// Kx of each AC table.
    pub(crate) ac: [u8; 4],
}

impl Default for Conditioning {
    /// T.81 F.1.4.4's defaults: L = 0, U = 1, Kx = 5.
    fn default() -> Self {
        Self {
            dc: [(0, 1); 4],
            ac: [5; 4],
        }
    }
}

/// Reads the conditioning of a DAC segment (T.81 B.2.4.3).
pub(crate) fn conditioning(payload: &[u8], conditioning: &mut Conditioning) -> Result<(), Error> {
    if !payload.len().is_multiple_of(2) {
        return Err(Error::decode("a DAC segment has an odd number of bytes"));
    }
    for pair in payload.as_chunks::<2>().0 {
        let (class, destination, value) = (pair[0] >> 4, usize::from(pair[0] & 15), pair[1]);
        if destination > 3 {
            return Err(Error::decode(format!(
                "a DAC value is for table {destination}, not 0 to 3"
            )));
        }
        match class {
            0 => {
                let (lower, upper) = (value & 15, value >> 4);
                if lower > upper {
                    return Err(Error::decode(format!(
                        "a DAC value gives DC table {destination} the bounds L = {lower} above U = {upper}"
                    )));
                }
                conditioning.dc[destination] = (lower, upper);
            }
            1 => {
                if !(1..=63).contains(&value) {
                    return Err(Error::decode(format!(
                        "a DAC value gives AC table {destination} Kx = {value}, not 1 to 63"
                    )));
                }
                conditioning.ac[destination] = value;
            }
            _ => return Err(Error::decode(format!("a DAC value is of class {class}, not 0 or 1"))),
        }
    }
    Ok(())
}

/// The restart interval of a DRI segment, in MCUs (T.81 B.2.4.4).
pub(crate) fn restart_interval(payload: &[u8]) -> Result<u16, Error> {
    if payload.len() != 2 {
        return Err(Error::decode(format!(
            "the DRI segment holds {} bytes, not 2",
            payload.len()
        )));
    }
    Ok(be16(payload, 0))
}
