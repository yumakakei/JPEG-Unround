// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! The reading of a file: its markers in order (T.81 B.2, B.3), the frame and each
//! scan set up and decoded, and the image they make.

use crate::huffman::{self, Table};
use crate::lossless::Grid;
use crate::markers::{
    self, APP0, APP1, APP2, APP14, APP15, Bad, COM, Conditioning, DAC, DHP, DHT, DNL, DQT, DRI, EOI, EXP, FrameHeader,
    HuffmanTables, RST0, RST7, SOF0, SOF1, SOF2, SOF3, SOF9, SOF10, SOF11, SOI, SOS, ScanHeader, Stream, TEM,
};
use crate::metadata;
use crate::scan::{self, Frame, Kind, Member, Part, Scan};
use crate::{Component, DEFAULT_MAX_PIXELS, DEFAULT_MAX_SCANS, Error, ErrorKind, Image, Options, Process, Units};

/// The warnings of a read: how many, and the first.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Warnings {
    count: u32,
    first: String,
    fatal: bool,
}

impl Warnings {
    /// Counts a warning, whose message is made only if it is the first; or ends the
    /// read with it where warnings are errors.
    pub(crate) fn warn(&mut self, message: impl FnOnce() -> String) -> Result<(), Error> {
        self.count = self.count.saturating_add(1);
        if self.first.is_empty() {
            self.first = message();
        }
        if self.fatal {
            return Err(Error::decode(self.first.clone()));
        }
        Ok(())
    }
}

/// What the markers read so far have set up.
#[derive(Debug)]
struct Reading<'a> {
    stream: Stream<'a>,
    max_pixels: u64,
    max_scans: u32,
    warnings: Warnings,
    quantization: [Option<[u16; 64]>; 4],
    huffman: HuffmanTables,
    conditioning: Conditioning,
    restart_interval: u16,
    header: Option<FrameHeader>,
    frame: Option<Frame>,
    scans: u32,
    jfif: bool,
    adobe: Option<u8>,
    orientation: u8,
    icc: Vec<(u8, u8, &'a [u8])>,
}

fn limit(message: String) -> Error {
    Error::new(ErrorKind::Limit, message)
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

/// Memory for `count` values, or an error that says it could not be had.
fn allocate<T: Clone + Default>(count: usize) -> Result<Vec<T>, Error> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| Error::new(ErrorKind::Memory, format!("memory for {count} values could not be had")))?;
    values.resize(count, T::default());
    Ok(values)
}

pub(crate) fn read(data: &[u8], options: &Options) -> Result<Image, Error> {
    match data {
        [] => return Err(Error::decode("the data is empty")),
        [0xFF, SOI, ..] => {}
        _ => {
            return Err(Error::decode(
                "the data is not a JPEG file: it does not begin with an SOI marker",
            ));
        }
    }
    let mut reading = Reading {
        stream: Stream::new(data),
        max_pixels: if options.max_pixels == 0 {
            DEFAULT_MAX_PIXELS
        } else {
            options.max_pixels
        },
        max_scans: if options.max_scans == 0 {
            DEFAULT_MAX_SCANS
        } else {
            options.max_scans
        },
        warnings: Warnings {
            fatal: options.warnings_are_errors,
            ..Warnings::default()
        },
        quantization: [None; 4],
        huffman: HuffmanTables::default(),
        conditioning: Conditioning::default(),
        restart_interval: 0,
        header: None,
        frame: None,
        scans: 0,
        jfif: false,
        adobe: None,
        orientation: 0,
        icc: Vec::new(),
    };
    reading.stream.pos = 2;
    while reading.next()? {}
    reading.image()
}

impl<'a> Reading<'a> {
    /// Reads the next marker and its segment; false once the file has ended.
    fn next(&mut self) -> Result<bool, Error> {
        let Some(found) = self.stream.next_marker() else {
            if self.scans == 0 {
                return Err(Error::decode("the file ends before its first scan"));
            }
            self.warnings.warn(|| "the file ends without an EOI marker".into())?;
            return Ok(false);
        };
        let code = found.code;
        if found.skipped > 0 {
            self.warnings.warn(|| {
                format!(
                    "{} bytes before the marker 0xFF{code:02X} are not part of a segment",
                    found.skipped
                )
            })?;
        }
        match code {
            EOI => return Ok(false),
            SOI => return Err(Error::decode("the file has a second SOI marker")),
            RST0..=RST7 | TEM => {}
            0xC5..=0xC7 | 0xCD..=0xCF | DHP | EXP => {
                return Err(unsupported(format!(
                    "the marker 0xFF{code:02X} is of the hierarchical process, which is not read"
                )));
            }
            SOF11 => {
                return Err(unsupported(
                    "lossless coding with arithmetic coding (SOF11) is not read: no decoder or file of it is known to check one against",
                ));
            }
            0xF7 => return Err(unsupported("the file is JPEG-LS (SOF55), not JPEG")),
            _ => {
                let Some(payload) = self.segment(code)? else {
                    return Ok(false);
                };
                self.segment_of(code, payload)?;
            }
        }
        Ok(true)
    }

    /// The payload of the segment of `code`; `None` where it runs past the end of a
    /// file whose scans have begun, which then ends there.
    fn segment(&mut self, code: u8) -> Result<Option<&'a [u8]>, Error> {
        match self.stream.segment() {
            Ok(payload) => Ok(Some(payload)),
            Err(Bad::Short(length)) => Err(Error::decode(format!(
                "the marker 0xFF{code:02X} has a length of {length}, less than its own two bytes"
            ))),
            Err(Bad::Truncated) if self.scans > 0 => {
                self.warnings
                    .warn(|| format!("the file ends within the segment of the marker 0xFF{code:02X}"))?;
                Ok(None)
            }
            Err(Bad::Truncated) => Err(Error::decode(format!(
                "the file ends within the segment of the marker 0xFF{code:02X}"
            ))),
        }
    }

    fn segment_of(&mut self, code: u8, payload: &'a [u8]) -> Result<(), Error> {
        match code {
            SOF0 | SOF1 | SOF2 | SOF3 | SOF9 | SOF10 => self.frame(code, payload),
            SOS => self.scan(payload),
            DQT => markers::quantization(payload, &mut self.quantization),
            DHT => markers::huffman_tables(payload, &mut self.huffman),
            DAC => markers::conditioning(payload, &mut self.conditioning),
            DRI => {
                self.restart_interval = markers::restart_interval(payload)?;
                Ok(())
            }
            APP0..=APP15 => {
                self.application(code, payload);
                Ok(())
            }
            COM | DNL => Ok(()),
            _ => self
                .warnings
                .warn(|| format!("the segment of the unknown marker 0xFF{code:02X} is skipped")),
        }
    }

    fn application(&mut self, code: u8, payload: &'a [u8]) {
        match code {
            APP0 => self.jfif |= metadata::is_jfif(payload),
            APP1 if self.orientation == 0 => self.orientation = metadata::exif_orientation(payload),
            APP2 => {
                if let Some(chunk) = metadata::icc_chunk(payload) {
                    self.icc.push(chunk);
                }
            }
            APP14 if self.adobe.is_none() => self.adobe = metadata::adobe_transform(payload),
            _ => {}
        }
    }

    /// Sets up the frame of an SOF segment, its components' memory included.
    fn frame(&mut self, code: u8, payload: &[u8]) -> Result<(), Error> {
        if self.header.is_some() {
            return Err(Error::decode("the file has a second frame header"));
        }
        let header = markers::frame(code, payload)?;
        let (width, height) = (usize::from(header.samples), usize::from(header.lines));
        let pixels = u64::from(header.samples) * u64::from(header.lines);
        if pixels > self.max_pixels {
            return Err(limit(format!(
                "the image has {width} x {height} pixels, more than the {} the options allow",
                self.max_pixels
            )));
        }
        let lossless = header.lossless();
        let max_h = header.components.iter().map(|c| usize::from(c.h)).max().unwrap_or(1);
        let max_v = header.components.iter().map(|c| usize::from(c.v)).max().unwrap_or(1);
        let unit = if lossless { 1 } else { 8 };
        let (mcus_x, mcus_y) = (width.div_ceil(unit * max_h), height.div_ceil(unit * max_v));
        let mut values: u64 = 0;
        let mut parts = Vec::with_capacity(header.components.len());
        for component in &header.components {
            let (h, v) = (usize::from(component.h), usize::from(component.v));
            let (own_width, own_height) = ((width * h).div_ceil(max_h), (height * v).div_ceil(max_v));
            let (wide, high) = if lossless {
                (0, 0)
            } else {
                (own_width.div_ceil(8), own_height.div_ceil(8))
            };
            let count = if lossless {
                mcus_x * h * mcus_y * v
            } else {
                wide * high * 64
            };
            values = values.saturating_add(u64::try_from(count).unwrap_or(u64::MAX));
            parts.push(Part {
                header: *component,
                width: own_width,
                height: own_height,
                wide,
                high,
                table: None,
                scans: 0,
                coefficients: Vec::new(),
                grid: None,
                point_transform: 0,
                progression: [-1; 64],
            });
        }
        if values > self.max_pixels.saturating_mul(4) {
            return Err(limit(format!(
                "the components of the image hold {values} values, more than the {} that {} pixels allow",
                self.max_pixels.saturating_mul(4),
                self.max_pixels
            )));
        }
        if !lossless {
            for part in &mut parts {
                part.coefficients = allocate(part.wide * part.high * 64)?;
            }
        }
        self.frame = Some(Frame {
            precision: header.precision,
            lossless,
            arithmetic: header.arithmetic(),
            mcus_x,
            mcus_y,
            parts,
        });
        self.header = Some(header);
        Ok(())
    }

    /// Sets up the scan of an SOS segment and decodes it.
    fn scan(&mut self, payload: &[u8]) -> Result<(), Error> {
        let (Some(header), Some(frame)) = (self.header.as_ref(), self.frame.as_mut()) else {
            return Err(Error::decode("a scan comes before the frame header"));
        };
        self.scans += 1;
        if self.scans > self.max_scans {
            return Err(limit(format!(
                "the file has more than the {} scans the options allow",
                self.max_scans
            )));
        }
        let scan_header = markers::scan(payload, header)?;
        let number = self.scans;
        if scan_header.components.len() > 1 {
            let units: usize = scan_header
                .components
                .iter()
                .map(|c| usize::from(frame.parts[c.index].header.h) * usize::from(frame.parts[c.index].header.v))
                .sum();
            if units > 10 {
                return Err(Error::decode(format!(
                    "scan {number} has MCUs of {units} blocks or samples, more than 10"
                )));
            }
        }
        let (kind, band) = kind_of(header, &scan_header, number, &mut self.warnings)?;
        if header.progressive() {
            progression(frame, &scan_header, number, &mut self.warnings)?;
        }
        let mut members = Vec::with_capacity(scan_header.components.len());
        for component in &scan_header.components {
            let part = &mut frame.parts[component.index];
            let id = part.header.id;
            if part.scans > 0 && !header.progressive() {
                return Err(Error::decode(format!(
                    "component {id} is in two scans of a frame that is not progressive"
                )));
            }
            part.scans += 1;
            if frame.lossless {
                let interleaved = scan_header.components.len() > 1;
                let (wide, high) = if interleaved {
                    (
                        frame.mcus_x * usize::from(part.header.h),
                        frame.mcus_y * usize::from(part.header.v),
                    )
                } else {
                    (part.width, part.height)
                };
                part.grid = Some(Grid {
                    wide,
                    high,
                    values: allocate(wide * high)?,
                });
                part.point_transform = band.2;
            } else if part.table.is_none() {
                let slot = part.header.slot;
                part.table = Some(self.quantization[usize::from(slot)].ok_or_else(|| {
                    Error::decode(format!(
                        "component {id} takes quantization table {slot}, which no DQT segment defines"
                    ))
                })?);
            }
            let (dc, ac) = tables(&self.huffman, header, kind, component.dc, component.ac, id)?;
            members.push(Member::new(
                component.index,
                usize::from(component.dc),
                usize::from(component.ac),
                dc,
                ac,
            ));
        }
        let mut decoding = Scan::new(number, kind, band, members, self.restart_interval, self.conditioning);
        scan::decode(&mut self.stream, frame, &mut decoding, &mut self.warnings)
    }

    /// The image the frame and the scans have made.
    fn image(mut self) -> Result<Image, Error> {
        let (Some(header), Some(frame)) = (self.header.take(), self.frame.take()) else {
            return Err(Error::decode("the file has no frame header"));
        };
        if let Some(part) = frame.parts.iter().find(|part| part.scans == 0) {
            return Err(Error::decode(format!(
                "component {} has no scan: the file ends before the data of every component",
                part.header.id
            )));
        }
        let icc_profile = match metadata::icc_profile(&self.icc) {
            Ok(profile) => profile,
            Err(why) => {
                self.warnings.warn(|| format!("the ICC profile is left out: {why}"))?;
                None
            }
        };
        let ids: Vec<u8> = header.components.iter().map(|c| c.id).collect();
        let process = if header.lossless() {
            Process::Lossless
        } else if header.progressive() {
            Process::Progressive
        } else {
            Process::Sequential
        };
        let components = frame
            .parts
            .into_iter()
            .map(component)
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(Image {
            width: u32::from(header.samples),
            height: u32::from(header.lines),
            precision: header.precision,
            process,
            arithmetic: header.arithmetic(),
            color_space: metadata::color_space(&ids, self.jfif, self.adobe),
            max_h: header.components.iter().map(|c| c.h).max().unwrap_or(1),
            max_v: header.components.iter().map(|c| c.v).max().unwrap_or(1),
            components,
            icc_profile,
            exif_orientation: self.orientation,
            adobe_transform: self.adobe,
            warnings: self.warnings.count,
            warning: self.warnings.first,
        })
    }
}

fn to_u32(value: usize) -> u32 {
    // Within 65535 x 4 / 1, as the frame's dimensions are 16-bit.
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// A component of the image, from what the scans made of it.
fn component(part: Part) -> Result<Component, Error> {
    let units = if let Some(grid) = part.grid {
        let mut values = allocate(part.width * part.height)?;
        for (row, target) in values.chunks_exact_mut(part.width.max(1)).enumerate() {
            let source = &grid.values[row * grid.wide..row * grid.wide + part.width];
            for (target, &value) in target.iter_mut().zip(source) {
                *target = u16::try_from((u32::from(value) << part.point_transform) & 0xFFFF).unwrap_or(0);
            }
        }
        Units::Samples {
            point_transform: part.point_transform,
            values,
        }
    } else {
        Units::Coefficients {
            table: part.table.unwrap_or([0; 64]),
            values: part.coefficients,
        }
    };
    Ok(Component {
        id: part.header.id,
        h: part.header.h,
        v: part.header.v,
        slot: part.header.slot,
        width: to_u32(part.width),
        height: to_u32(part.height),
        blocks_wide: to_u32(part.wide),
        blocks_high: to_u32(part.high),
        units,
    })
}

/// What a scan codes, and its band and successive approximation: as T.81 B.2.3 and
/// G.1.1.1.1 allow, or as the sequential process takes any scan.
fn kind_of(
    frame: &FrameHeader,
    scan: &ScanHeader,
    number: u32,
    warnings: &mut Warnings,
) -> Result<(Kind, (u8, u8, u8)), Error> {
    let (ss, se, ah, al) = (scan.ss, scan.se, scan.ah, scan.al);
    if frame.lossless() {
        if !(1..=7).contains(&ss) {
            return Err(Error::decode(format!(
                "scan {number} names the predictor {ss}, not 1 to 7"
            )));
        }
        if al >= frame.precision {
            return Err(Error::decode(format!(
                "scan {number} has the point transform {al}, not less than the {} bits of a sample",
                frame.precision
            )));
        }
        return Ok((Kind::Lossless(ss), (ss, se, al)));
    }
    if !frame.progressive() {
        if (ss, se, ah, al) != (0, 63, 0, 0) {
            warnings.warn(|| {
                format!("scan {number} has the parameters Ss {ss}, Se {se}, Ah {ah}, Al {al}, not those of a sequential scan")
            })?;
        }
        return Ok((Kind::Sequential, (0, 63, 0)));
    }
    let bad = |what: &str| Error::decode(format!("scan {number} {what}"));
    if ss > se || se > 63 {
        return Err(bad("has a band that is not a band of 0 to 63"));
    }
    if ss == 0 && se != 0 {
        return Err(bad("codes DC and AC coefficients together"));
    }
    if ss > 0 && scan.components.len() > 1 {
        return Err(bad("codes AC coefficients of more than one component"));
    }
    if ah > 13 || al > 13 {
        return Err(bad("has a successive approximation past bit 13"));
    }
    if ah != 0 && al + 1 != ah {
        return Err(bad("refines by other than one bit"));
    }
    let kind = match (ss == 0, ah == 0) {
        (true, true) => Kind::DcFirst,
        (true, false) => Kind::DcRefine,
        (false, true) => Kind::AcFirst,
        (false, false) => Kind::AcRefine,
    };
    Ok((kind, (ss, se, al)))
}

/// Follows the progression of the progressive process, and warns of a scan that
/// does not follow T.81 G.1.1.1.1: a band coded twice from its start, a refinement
/// of bits not yet coded, an AC band before the DC.
fn progression(frame: &mut Frame, scan: &ScanHeader, number: u32, warnings: &mut Warnings) -> Result<(), Error> {
    let (ss, se) = (usize::from(scan.ss), usize::from(scan.se));
    for component in &scan.components {
        let part = &mut frame.parts[component.index];
        let id = part.header.id;
        if ss > 0 && part.progression[0] < 0 {
            warnings.warn(|| format!("scan {number} codes AC coefficients of component {id} before its DC"))?;
        }
        let ah = i8::try_from(scan.ah).unwrap_or(i8::MAX);
        let followed = part.progression[ss..=se]
            .iter()
            .all(|&bit| if scan.ah == 0 { bit < 0 } else { bit == ah });
        if !followed {
            warnings
                .warn(|| format!("scan {number} codes bits of component {id} that the scans before do not lead to"))?;
        }
        part.progression[ss..=se].fill(i8::try_from(scan.al).unwrap_or(i8::MAX));
    }
    Ok(())
}

/// The Huffman tables a scan's component takes, where it takes them: those of the
/// DHT segments, or for the DCT processes the typical ones of Annex K.3 that a file
/// leaves out (as motion JPEG does).
fn tables(
    defined: &HuffmanTables,
    frame: &FrameHeader,
    kind: Kind,
    dc: u8,
    ac: u8,
    id: u8,
) -> Result<(Option<Table>, Option<Table>), Error> {
    if frame.arithmetic() {
        return Ok((None, None));
    }
    let needs = match kind {
        Kind::Sequential => (true, true),
        Kind::DcFirst | Kind::Lossless(_) => (true, false),
        Kind::DcRefine => (false, false),
        Kind::AcFirst | Kind::AcRefine => (false, true),
    };
    let take = |needed: bool, own: &Option<Table>, ac: bool, destination: u8| -> Result<Option<Table>, Error> {
        if !needed {
            return Ok(None);
        }
        let typical = || {
            if frame.lossless() {
                None
            } else {
                huffman::typical(ac, destination)
            }
        };
        own.clone().or_else(typical).map(Some).ok_or_else(|| {
            let class = if ac { "AC" } else { "DC" };
            Error::decode(format!(
                "component {id} takes the {class} Huffman table {destination}, which no DHT segment defines"
            ))
        })
    };
    Ok((
        take(needs.0, &defined.dc[usize::from(dc)], false, dc)?,
        take(needs.1, &defined.ac[usize::from(ac)], true, ac)?,
    ))
}
