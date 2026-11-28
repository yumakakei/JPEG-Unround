// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! The assembly of a file: each scan coded, then the segments in their order.

use super::check::{self, Rules};
use super::dct::{self, Kind};
use super::huffman::{self, Class, Destination, Event, Table, frequencies};
use super::layout::{Geometry, scans};
use super::lossless::{self, Model};
use super::segments::{self, APP0, APP1, APP2, APP14, DAC, DHT, DQT, DRI, EOI, SOI, SOS, segment};
use super::{Data, Entropy, File, Process, Scan};

/// Huffman tables, each with its destination.
type Tables = Vec<(Destination, Table)>;

/// A scan, coded.
struct Coded {
    /// The DC and AC table destinations of each component, as the scan header names them.
    selectors: Vec<(u8, u8)>,
    /// The destinations whose tables or conditioning the scan uses.
    destinations: Vec<Destination>,
    /// The Huffman tables defined right before the scan: its own, where they are optimized.
    tables: Tables,
    /// The entropy-coded data, restart markers included.
    data: Vec<u8>,
}

/// The bytes of `file`, checked with these rules.
pub fn write(file: &File, rules: Rules) -> Result<Vec<u8>, String> {
    check::file(file, rules)?;
    let scans = scans(file);
    let mut coded = Vec::with_capacity(scans.len());
    for (index, scan) in scans.iter().enumerate() {
        coded.push(code(file, scan).map_err(|error| format!("scan {index}: {error}"))?);
    }
    let mut out = Vec::new();
    segments::marker(&mut out, SOI);
    header(file, &mut out)?;
    shared_tables(file, &coded, &mut out)?;
    if file.restart_interval > 0 {
        segment(&mut out, DRI, &file.restart_interval.to_be_bytes())?;
    }
    for (index, (scan, coded)) in scans.iter().zip(&coded).enumerate() {
        if !coded.tables.is_empty() {
            segment(&mut out, DHT, &segments::dht(&coded.tables))?;
        }
        for (_, raw) in file.before_scan.iter().filter(|(at, _)| *at == index) {
            out.extend_from_slice(raw);
        }
        segment(&mut out, SOS, &segments::scan(file, scan, &coded.selectors))?;
        out.extend_from_slice(&coded.data);
    }
    segments::marker(&mut out, EOI);
    Ok(out)
}

/// The application segments, the segments before the frame, the quantization tables and the frame header.
fn header(file: &File, out: &mut Vec<u8>) -> Result<(), String> {
    if file.jfif {
        segment(out, APP0, &segments::jfif())?;
    }
    if let Some(transform) = file.adobe_transform {
        segment(out, APP14, &segments::adobe(transform))?;
    }
    if !file.app1.is_empty() {
        segment(out, APP1, &file.app1)?;
    }
    for chunk in segments::icc(&file.icc_profile) {
        segment(out, APP2, &chunk)?;
    }
    for raw in &file.before_frame {
        out.extend_from_slice(raw);
    }
    let tables = quantization_tables(file);
    if !tables.is_empty() {
        segment(out, DQT, &segments::dqt(&tables))?;
    }
    segment(out, frame_marker(file), &segments::frame(file))
}

/// The quantization tables the components use, by destination, each with whether DQT holds it in 16 bits.
fn quantization_tables(file: &File) -> Vec<(u8, [u16; 64], bool)> {
    if matches!(file.process, Process::Lossless { .. }) {
        return Vec::new();
    }
    let mut slots: Vec<u8> = file.components.iter().map(|component| component.quant_slot).collect();
    slots.sort_unstable();
    slots.dedup();
    slots
        .into_iter()
        .filter_map(|slot| {
            let table = file.quant_tables[usize::from(slot)]?;
            Some((
                slot,
                table,
                file.precision != 8 || table.iter().any(|&entry| entry > 255),
            ))
        })
        .collect()
}

/// The marker of the frame header (T.81 Table B.1): SOF0 for a baseline file, SOF1 for other sequential Huffman
/// coding, SOF2 for progressive, SOF3 for lossless, SOF9 and SOF10 for sequential and progressive arithmetic
/// coding.
fn frame_marker(file: &File) -> u8 {
    match (&file.process, file.entropy) {
        (Process::Lossless { .. }, _) => 0xC3,
        (Process::Progressive(_), Entropy::Huffman { .. }) => 0xC2,
        (Process::Progressive(_), Entropy::Arithmetic { .. }) => 0xCA,
        (Process::Sequential { .. }, Entropy::Arithmetic { .. }) => 0xC9,
        (Process::Sequential { .. }, Entropy::Huffman { .. }) => {
            let eight_bit_tables = quantization_tables(file).iter().all(|(_, _, sixteen)| !sixteen);
            let two_tables = (0..file.components.len()).all(|index| table_slot(file, index) <= 1);
            if file.precision == 8 && eight_bit_tables && two_tables {
                0xC0
            } else {
                0xC1
            }
        }
    }
}

/// The Huffman table destination, or arithmetic conditioning destination, of the component of this index: its
/// index modulo 4, but with the typical Huffman tables 0 for the first component and 1 for the others.
pub fn table_slot(file: &File, index: usize) -> u8 {
    match file.entropy {
        Entropy::Huffman { optimized: false } => u8::from(index > 0),
        _ => [0, 1, 2, 3][index % 4],
    }
}

/// Whether a scan codes with DC tables (or DC conditioning) and with AC ones: a sequential scan with both, a
/// lossless one with DC tables, a DC first scan with DC ones, an AC scan with AC ones, a DC refinement with none.
fn usage(file: &File, scan: &Scan) -> (bool, bool) {
    match &file.process {
        Process::Sequential { .. } => (true, true),
        Process::Lossless { .. } => (true, false),
        Process::Progressive(_) if scan.ss == 0 => (scan.ah == 0, false),
        Process::Progressive(_) => (false, true),
    }
}

/// The table selectors of a scan's header, 0 where the scan uses no table, and the destinations it uses.
fn selectors(file: &File, scan: &Scan) -> (Vec<(u8, u8)>, Vec<Destination>) {
    let (dc, ac) = usage(file, scan);
    let mut selectors = Vec::new();
    let mut destinations = Vec::new();
    for &index in &scan.components {
        let slot = table_slot(file, index);
        selectors.push((if dc { slot } else { 0 }, if ac { slot } else { 0 }));
        for (used, class) in [(dc, Class::Dc), (ac, Class::Ac)] {
            let destination = Destination { class, slot };
            if used && !destinations.contains(&destination) {
                destinations.push(destination);
            }
        }
    }
    destinations.sort_unstable();
    (selectors, destinations)
}

/// One scan, coded.
fn code(file: &File, scan: &Scan) -> Result<Coded, String> {
    let (selectors, destinations) = selectors(file, scan);
    let interval = usize::from(file.restart_interval);
    let tables_of = |class| -> Vec<Destination> {
        let slot = |&index| table_slot(file, index);
        scan.components
            .iter()
            .map(|index| Destination {
                class,
                slot: slot(index),
            })
            .collect()
    };
    let (dc, ac) = (tables_of(Class::Dc), tables_of(Class::Ac));
    let (tables, data) = match (&file.data, &file.process, file.entropy) {
        (
            Data::Samples(samples),
            &Process::Lossless {
                predictor,
                point_transform,
                ..
            },
            _,
        ) => {
            let model = Model {
                predictor,
                point_transform,
                precision: file.precision,
            };
            let events = lossless::code(&Geometry::new(file, 1), samples, &scan.components, &dc, model, interval);
            huffman_coded(&events, &destinations, true)?
        }
        (Data::Coefficients(coefficients), process, Entropy::Huffman { optimized }) => {
            let kind = Kind::of(matches!(process, Process::Progressive(_)), scan);
            let longest = if optimized { dct::huffman::LONGEST_RUN } else { 1 };
            let mut coder =
                dct::huffman::Coder::new(kind, band(kind, scan), scan.al, (dc, ac)).limits(file.precision, longest);
            dct::code_scan(
                &Geometry::new(file, 8),
                coefficients,
                &scan.components,
                interval,
                &mut coder,
            )?;
            huffman_coded(&coder.events, &destinations, optimized)?
        }
        (Data::Coefficients(coefficients), process, Entropy::Arithmetic { conditioning }) => {
            let kind = Kind::of(matches!(process, Process::Progressive(_)), scan);
            let slots = |list: &[Destination]| list.iter().map(|destination| usize::from(destination.slot)).collect();
            let tables = (slots(&dc), slots(&ac));
            let conditioning = conditioning.unwrap_or_default();
            let mut coder =
                dct::arithmetic::Coder::new(kind, band(kind, scan), scan.al, tables, conditioning, file.precision);
            dct::code_scan(
                &Geometry::new(file, 8),
                coefficients,
                &scan.components,
                interval,
                &mut coder,
            )?;
            (Vec::new(), coder.bytes)
        }
        (Data::Samples(_), _, _) => return Err(String::from("samples to code with a DCT process")),
    };
    Ok(Coded {
        selectors,
        destinations,
        tables,
        data,
    })
}

/// The Huffman tables and the entropy-coded data of a scan's events: tables made from the frequencies of its
/// symbols where they are optimized, which the scan defines before it; the typical ones otherwise, which every scan
/// shares and none defines on its own.
fn huffman_coded(events: &[Event], destinations: &[Destination], optimized: bool) -> Result<(Tables, Vec<u8>), String> {
    let tables: Tables = destinations
        .iter()
        .map(|&destination| {
            let table = if optimized {
                Table::optimal(&frequencies(events, destination))
            } else {
                Table::typical(destination.class, destination.slot == 1)
            };
            (destination, table)
        })
        .collect();
    let data = huffman::encode(events, &tables)?;
    Ok((if optimized { tables } else { Vec::new() }, data))
}

/// The positions, in zig-zag order, of the AC coefficients a scan codes: 1 to 63 in the sequential process, the
/// band Ss to Se in an AC scan, none in a DC one.
fn band(kind: Kind, scan: &Scan) -> (usize, usize) {
    match kind {
        Kind::Sequential => (1, 63),
        Kind::AcFirst | Kind::AcRefine => (usize::from(scan.ss), usize::from(scan.se)),
        Kind::DcFirst | Kind::DcRefine => (1, 0),
    }
}

/// The tables every scan shares, after the frame header: the typical Huffman tables the scans use, or the
/// arithmetic conditioning of the destinations they use, where it is given.
fn shared_tables(file: &File, coded: &[Coded], out: &mut Vec<u8>) -> Result<(), String> {
    let mut used: Vec<Destination> = coded
        .iter()
        .flat_map(|coded| coded.destinations.iter().copied())
        .collect();
    used.sort_unstable();
    used.dedup();
    if used.is_empty() {
        return Ok(());
    }
    match file.entropy {
        Entropy::Huffman { optimized: false } => {
            let tables: Vec<(Destination, Table)> = used
                .iter()
                .map(|&destination| (destination, Table::typical(destination.class, destination.slot == 1)))
                .collect();
            segment(out, DHT, &segments::dht(&tables))
        }
        Entropy::Arithmetic {
            conditioning: Some(conditioning),
        } => {
            let entries: Vec<(Destination, u8)> = used
                .iter()
                .map(|&destination| {
                    let slot = usize::from(destination.slot);
                    let value = match destination.class {
                        Class::Dc => conditioning.dc[slot].0 | (conditioning.dc[slot].1 << 4),
                        Class::Ac => conditioning.ac[slot],
                    };
                    (destination, value)
                })
                .collect();
            segment(out, DAC, &segments::dac(&entries))
        }
        _ => Ok(()),
    }
}
