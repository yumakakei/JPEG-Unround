// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! The geometry of a frame and the order in which a scan codes its data units (T.81 A.1.1, A.2).

use super::{Component, File, Process, Scan};

/// The extent of a component (T.81 A.1.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extent {
    /// The horizontal sampling factor Hi.
    pub h: usize,
    /// The vertical sampling factor Vi.
    pub v: usize,
    /// The samples across, xi.
    pub width: usize,
    /// The samples down, yi.
    pub height: usize,
    /// The data units across: blocks of 8 by 8 samples in the DCT processes, samples in the lossless one.
    pub across: usize,
    /// The data units down.
    pub down: usize,
}

/// The dimensions of a frame, its largest sampling factors and the extent of each of its components.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Geometry {
    /// The samples per line X.
    pub width: usize,
    /// The lines Y.
    pub height: usize,
    /// The largest horizontal sampling factor Hmax.
    pub hmax: usize,
    /// The largest vertical sampling factor Vmax.
    pub vmax: usize,
    /// The side of a data unit in samples: 8, or 1 in the lossless process.
    pub unit: usize,
    /// The components, in the frame's order.
    pub components: Vec<Extent>,
}

/// A data unit of a scan: the place of its component in the scan, its column and row among the data units of
/// the component, and whether it is one of the component's or a dummy one that completes an MCU (T.81 A.2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unit {
    /// The index of the component in the scan.
    pub slot: usize,
    /// The column.
    pub x: usize,
    /// The row.
    pub y: usize,
    /// Whether the unit is within the component.
    pub real: bool,
}

impl Geometry {
    /// The geometry of `file` with data units of `unit` by `unit` samples. A sampling factor of 0 gives a
    /// component of no samples rather than a failure, so that what is asked of a file that is not valid is
    /// still answered.
    pub fn new(file: &File, unit: usize) -> Self {
        let largest = |factor: fn(&Component) -> u8| {
            file.components
                .iter()
                .map(|component| usize::from(factor(component)))
                .max()
                .unwrap_or(1)
                .max(1)
        };
        let (hmax, vmax) = (largest(|component| component.h), largest(|component| component.v));
        let (width, height) = (usize::from(file.width), usize::from(file.height));
        let components = file
            .components
            .iter()
            .map(|component| {
                let (h, v) = (usize::from(component.h), usize::from(component.v));
                let (samples_across, samples_down) = ((width * h).div_ceil(hmax), (height * v).div_ceil(vmax));
                Extent {
                    h,
                    v,
                    width: samples_across,
                    height: samples_down,
                    across: samples_across.div_ceil(unit),
                    down: samples_down.div_ceil(unit),
                }
            })
            .collect();
        Self {
            width,
            height,
            hmax,
            vmax,
            unit,
            components,
        }
    }

    /// The MCUs across and down a scan of these components: the component's data units where it is alone
    /// (T.81 A.2.2), the frame divided into regions of `unit Hmax` by `unit Vmax` samples where they are
    /// interleaved (T.81 A.2.3).
    pub fn mcus(&self, scan: &[usize]) -> (usize, usize) {
        if let [only] = scan {
            let extent = &self.components[*only];
            (extent.across, extent.down)
        } else {
            (
                self.width.div_ceil(self.unit * self.hmax),
                self.height.div_ceil(self.unit * self.vmax),
            )
        }
    }

    /// The data units of a scan of these components in the order it codes them, MCU by MCU: in an interleaved
    /// scan, Hi by Vi units of each component in turn, in raster order within the MCU, dummy units included.
    pub fn order(&self, scan: &[usize]) -> Vec<Vec<Unit>> {
        let (columns, rows) = self.mcus(scan);
        let mut mcus = Vec::with_capacity(columns * rows);
        for row in 0..rows {
            for column in 0..columns {
                if scan.len() == 1 {
                    mcus.push(vec![Unit {
                        slot: 0,
                        x: column,
                        y: row,
                        real: true,
                    }]);
                    continue;
                }
                let mut units = Vec::new();
                for (slot, &index) in scan.iter().enumerate() {
                    let extent = &self.components[index];
                    for dy in 0..extent.v {
                        for dx in 0..extent.h {
                            let (x, y) = (column * extent.h + dx, row * extent.v + dy);
                            let real = x < extent.across && y < extent.down;
                            units.push(Unit { slot, x, y, real });
                        }
                    }
                }
                mcus.push(units);
            }
        }
        mcus
    }
}

/// The scans that code `file`: its script, in the progressive process; one scan for each group of interleaved
/// components or for each component otherwise.
pub fn scans(file: &File) -> Vec<Scan> {
    match &file.process {
        Process::Progressive(script) => script.clone(),
        Process::Sequential { interleaved } => groups(&file.components, *interleaved)
            .into_iter()
            .map(|components| Scan {
                components,
                ss: 0,
                se: 63,
                ah: 0,
                al: 0,
            })
            .collect(),
        Process::Lossless {
            predictor,
            point_transform,
            interleaved,
        } => groups(&file.components, *interleaved)
            .into_iter()
            .map(|components| Scan {
                components,
                ss: *predictor,
                se: 0,
                ah: 0,
                al: *point_transform,
            })
            .collect(),
    }
}

/// The components gathered into scans: one each, or, where they are interleaved, in frame order into scans of at
/// most 4 components and MCUs of at most 10 data units (T.81 B.2.3), each component joining the scan before it
/// where it can and starting a new one where it cannot.
fn groups(components: &[Component], interleaved: bool) -> Vec<Vec<usize>> {
    if !interleaved {
        return (0..components.len()).map(|index| vec![index]).collect();
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut units = 0;
    for (index, component) in components.iter().enumerate() {
        let size = usize::from(component.h) * usize::from(component.v);
        match groups.last_mut() {
            Some(group) if group.len() < 4 && units + size <= 10 => {
                group.push(index);
                units += size;
            }
            _ => {
                groups.push(vec![index]);
                units = size;
            }
        }
    }
    groups
}
