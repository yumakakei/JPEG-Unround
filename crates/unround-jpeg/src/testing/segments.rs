// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! Markers and the parameters of marker segments (T.81 B.1.1, B.2).

use super::dct::ZIGZAG;
use super::huffman::{Destination, Table};
use super::{File, Scan};

/// Start of image (T.81 Table B.1).
pub const SOI: u8 = 0xD8;
/// End of image.
pub const EOI: u8 = 0xD9;
/// Start of scan.
pub const SOS: u8 = 0xDA;
/// Define quantization tables.
pub const DQT: u8 = 0xDB;
/// Define restart interval.
pub const DRI: u8 = 0xDD;
/// Define Huffman tables.
pub const DHT: u8 = 0xC4;
/// Define arithmetic coding conditioning.
pub const DAC: u8 = 0xCC;
/// The application segments the writer writes: APP0, APP1, APP2 and APP14.
pub const APP0: u8 = 0xE0;
/// APP1.
pub const APP1: u8 = 0xE1;
/// APP2.
pub const APP2: u8 = 0xE2;
/// APP14.
pub const APP14: u8 = 0xEE;
/// The first restart marker, RST0; `RSTm` is `RST0 + m`.
pub const RST0: u8 = 0xD0;

/// The largest part of an ICC profile an APP2 segment holds: 65535 bytes less the length field and the 14 bytes of
/// its signature and its numbering.
pub const ICC_CHUNK: usize = 65519;

/// Appends a marker that stands alone, as SOI, EOI and `RSTm` do.
pub fn marker(out: &mut Vec<u8>, code: u8) {
    out.extend([0xFF, code]);
}

/// Appends a marker segment: the marker, the length of the segment without the marker, and the parameters
/// (T.81 B.1.1.4).
pub fn segment(out: &mut Vec<u8>, code: u8, parameters: &[u8]) -> Result<(), String> {
    let length = u16::try_from(parameters.len() + 2).map_err(|_| {
        format!(
            "a segment of marker 0xFF{code:02X} with {} bytes of parameters, beyond the 65533 its length allows",
            parameters.len()
        )
    })?;
    marker(out, code);
    out.extend(length.to_be_bytes());
    out.extend_from_slice(parameters);
    Ok(())
}

/// The parameters of APP0 `JFIF`: version 1.02, no units, a density of 1 by 1 and no thumbnail.
pub fn jfif() -> Vec<u8> {
    let mut parameters = b"JFIF\0".to_vec();
    parameters.extend([1, 2, 0, 0, 1, 0, 1, 0, 0]);
    parameters
}

/// The parameters of APP14 `Adobe`: version 100, no flags, and this transform.
pub fn adobe(transform: u8) -> Vec<u8> {
    let mut parameters = b"Adobe".to_vec();
    parameters.extend([0, 100, 0, 0, 0, 0, transform]);
    parameters
}

/// The parameters of the APP2 segments `ICC_PROFILE` that hold `profile`: chunks of at most [`ICC_CHUNK`] bytes,
/// numbered from 1, each with the number of chunks.
pub fn icc(profile: &[u8]) -> Vec<Vec<u8>> {
    let chunks: Vec<&[u8]> = profile.chunks(ICC_CHUNK).collect();
    let count = u8::try_from(chunks.len()).unwrap_or(u8::MAX);
    (1..=u8::MAX)
        .zip(chunks)
        .map(|(number, chunk)| {
            let mut parameters = b"ICC_PROFILE\0".to_vec();
            parameters.extend([number, count]);
            parameters.extend_from_slice(chunk);
            parameters
        })
        .collect()
}

/// The parameters of DQT: for each table, its precision Pq (1 for 16-bit entries) and destination Tq, then its
/// entries in zig-zag order (T.81 B.2.4.1).
pub fn dqt(tables: &[(u8, [u16; 64], bool)]) -> Vec<u8> {
    let mut parameters = Vec::new();
    for (slot, table, sixteen) in tables {
        parameters.push((u8::from(*sixteen) << 4) | slot);
        for &index in &ZIGZAG {
            let [high, low] = table[index].to_be_bytes();
            if *sixteen {
                parameters.push(high);
            }
            parameters.push(low);
        }
    }
    parameters
}

/// The parameters of the frame header: P, Y, X, Nf, and each component's Ci, Hi, Vi and Tqi (T.81 B.2.2).
pub fn frame(file: &File) -> Vec<u8> {
    let mut parameters = vec![file.precision];
    parameters.extend(file.height.to_be_bytes());
    parameters.extend(file.width.to_be_bytes());
    parameters.push(u8::try_from(file.components.len()).unwrap_or(u8::MAX));
    for component in &file.components {
        parameters.extend([component.id, (component.h << 4) | component.v, component.quant_slot]);
    }
    parameters
}

/// The parameters of DHT: for each table, its class Tc and destination Th, the number of codes of each length
/// and the symbols (T.81 B.2.4.2).
pub fn dht(tables: &[(Destination, Table)]) -> Vec<u8> {
    let mut parameters = Vec::new();
    for (destination, table) in tables {
        parameters.push(destination.byte());
        parameters.extend(table.counts);
        parameters.extend(&table.symbols);
    }
    parameters
}

/// The parameters of DAC: for each table, its class Tc and destination Tb, and its conditioning value Cs
/// (T.81 B.2.4.3).
pub fn dac(entries: &[(Destination, u8)]) -> Vec<u8> {
    entries
        .iter()
        .flat_map(|(destination, value)| [destination.byte(), *value])
        .collect()
}

/// The parameters of a scan header: Ns, each component's Csj with its DC and AC table selectors Tdj and Taj,
/// Ss, Se, Ah and Al (T.81 B.2.3).
pub fn scan(file: &File, scan: &Scan, selectors: &[(u8, u8)]) -> Vec<u8> {
    let mut parameters = vec![u8::try_from(scan.components.len()).unwrap_or(u8::MAX)];
    for (&index, &(dc, ac)) in scan.components.iter().zip(selectors) {
        parameters.extend([file.components[index].id, (dc << 4) | ac]);
    }
    parameters.extend([scan.ss, scan.se, (scan.ah << 4) | scan.al]);
    parameters
}
