// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! The lossless process (T.81 H.1): each sample predicted from its neighbours, and the difference Huffman-coded.

use super::huffman::{Destination, Event, magnitude};
use super::layout::{Extent, Geometry};

/// How a lossless scan predicts: its predictor (T.81 Table H.1), its point transform Pt, and the precision P.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Model {
    /// The predictor, 1 to 7.
    pub predictor: u8,
    /// The point transform.
    pub point_transform: u8,
    /// The precision.
    pub precision: u8,
}

/// A component's samples after the point transform, on the grid its scan codes: the component itself in a scan of
/// its own, the component extended to whole MCUs in an interleaved one, the dummy samples repeating the nearest
/// sample of the component.
struct Grid {
    wide: usize,
    values: Vec<i32>,
}

impl Grid {
    fn new(extent: &Extent, samples: &[u16], (wide, high): (usize, usize), point_transform: u8) -> Self {
        let mut values = Vec::with_capacity(wide * high);
        for y in 0..high {
            let row = &samples[y.min(extent.height - 1) * extent.width..][..extent.width];
            values.extend((0..wide).map(|x| i32::from(row[x.min(extent.width - 1)] >> point_transform)));
        }
        Self { wide, values }
    }

    fn at(&self, x: usize, y: usize) -> i32 {
        self.values[y * self.wide + x]
    }
}

/// The prediction of the sample at (`x`, `y`) of a grid (T.81 H.1.2.1): on the first line of a restart interval
/// (or of the scan), `initial` for its first sample and the sample to the left for the others; on the lines after
/// it, the sample above for the first sample of a line and the predictor's combination of the samples to the left
/// (Ra), above (Rb) and above left (Rc) for the others.
fn predict(grid: &Grid, (x, y): (usize, usize), first_line: usize, predictor: u8, initial: i32) -> i32 {
    if y == first_line {
        return if x == 0 { initial } else { grid.at(x - 1, y) };
    }
    if x == 0 {
        return grid.at(x, y - 1);
    }
    let (ra, rb, rc) = (grid.at(x - 1, y), grid.at(x, y - 1), grid.at(x - 1, y - 1));
    match predictor {
        1 => ra,
        2 => rb,
        3 => rc,
        4 => ra + rb - rc,
        5 => ra + ((rb - rc) >> 1),
        6 => rb + ((ra - rc) >> 1),
        _ => (ra + rb) >> 1,
    }
}

/// The symbols and bits of a lossless scan of these components of `samples`, with these DC table destinations and
/// a restart every `interval` MCUs (none for 0): for each sample, the difference from its prediction, modulo 2^16
/// and taken in -32767 to 32768, as its category and, but for 32768, its bits (T.81 H.1.2.2).
pub fn code(
    geometry: &Geometry,
    samples: &[Vec<u16>],
    scan: &[usize],
    tables: &[Destination],
    model: Model,
    interval: usize,
) -> Vec<Event> {
    let initial = 1 << (model.precision - model.point_transform - 1);
    let (columns, rows) = geometry.mcus(scan);
    let grids: Vec<Grid> = scan
        .iter()
        .map(|&index| {
            let extent = &geometry.components[index];
            let size = if scan.len() == 1 {
                (extent.width, extent.height)
            } else {
                (columns * extent.h, rows * extent.v)
            };
            Grid::new(extent, &samples[index], size, model.point_transform)
        })
        .collect();
    let mut events = Vec::new();
    // The line each component's restart interval starts on, once it has started.
    let mut first_lines: Vec<Option<usize>> = vec![None; scan.len()];
    for (index, mcu) in geometry.order(scan).iter().enumerate() {
        if interval > 0 && index > 0 && index % interval == 0 {
            events.push(Event::Restart);
            first_lines.fill(None);
        }
        for unit in mcu {
            let grid = &grids[unit.slot];
            let first_line = *first_lines[unit.slot].get_or_insert(unit.y);
            let prediction = predict(grid, (unit.x, unit.y), first_line, model.predictor, initial);
            let mut difference = (grid.at(unit.x, unit.y) - prediction).rem_euclid(1 << 16);
            if difference > 1 << 15 {
                difference -= 1 << 16;
            }
            let (category, bits) = magnitude(difference);
            events.push(Event::Symbol(tables[unit.slot], category));
            if (1..=15).contains(&category) {
                events.push(Event::Bits(bits, category));
            }
        }
    }
    events
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predictions_follow_table_h1() {
        // 12  7 30
        // 25 50  3
        let grid = Grid {
            wide: 3,
            values: vec![12, 7, 30, 25, 50, 3],
        };
        assert_eq!(predict(&grid, (0, 0), 0, 4, 64), 64);
        assert_eq!(predict(&grid, (2, 0), 0, 4, 64), 7);
        assert_eq!(predict(&grid, (0, 1), 0, 4, 64), 12);
        // At (1, 1): a = 25, b = 7, c = 12; (b - c) / 2 rounds down to -3.
        let expected = [25, 7, 12, 20, 22, 13, 16];
        for (predictor, expected) in (1..=7).zip(expected) {
            assert_eq!(
                predict(&grid, (1, 1), 0, predictor, 64),
                expected,
                "predictor {predictor}"
            );
        }
        // The first line of a restart interval that starts on the second line.
        assert_eq!(predict(&grid, (0, 1), 1, 4, 64), 64);
        assert_eq!(predict(&grid, (1, 1), 1, 4, 64), 25);
    }
}
