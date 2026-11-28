// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! A scan: its MCUs in order (T.81 A.2), its restart intervals, and the decoding
//! of each MCU's blocks or samples, with what is done where the data is damaged:
//! an MCU that cannot be decoded is left as the scans before left it, and so is
//! the rest of its restart interval.

use crate::Error;
use crate::arithmetic::{self, AcBins, DcBins};
use crate::bits::Bits;
use crate::huffman::{self, Categories, Table};
use crate::lossless::{self, Fresh, Grid};
use crate::markers::{ComponentHeader, Conditioning, RST0, RST7, Stream};
use crate::reader::Warnings;

/// Why an MCU could not be decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Damage(pub(crate) &'static str);

/// A component of the frame, and what its scans make of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Part {
    pub(crate) header: ComponentHeader,
    /// Samples and lines that cover the image (T.81 A.1.1).
    pub(crate) width: usize,
    pub(crate) height: usize,
    /// The blocks that cover them, in the DCT processes.
    pub(crate) wide: usize,
    pub(crate) high: usize,
    /// The quantization table of its slot when its first scan began.
    pub(crate) table: Option<[u16; 64]>,
    /// The scans it has been in.
    pub(crate) scans: u32,
    /// Its coefficients, in the DCT processes: `high x wide` blocks of 64.
    pub(crate) coefficients: Vec<i16>,
    /// Its samples, in the lossless process, once its scan has begun.
    pub(crate) grid: Option<Grid>,
    pub(crate) point_transform: u8,
    /// For each coefficient, the bit its scans have coded it down to, or -1 before
    /// its first scan: the progression of the progressive process.
    pub(crate) progression: [i8; 64],
}

/// The frame, and the components its scans fill in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Frame {
    pub(crate) precision: u8,
    pub(crate) lossless: bool,
    pub(crate) arithmetic: bool,
    /// MCUs across and down of a scan of several components (T.81 A.2.3).
    pub(crate) mcus_x: usize,
    pub(crate) mcus_y: usize,
    pub(crate) parts: Vec<Part>,
}

/// What a scan codes of each block or sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// The sequential process: each block whole.
    Sequential,
    /// The progressive process: the first bits of the DC coefficients, or one more.
    DcFirst,
    DcRefine,
    /// The progressive process: the first bits of a band of AC coefficients, or one more.
    AcFirst,
    AcRefine,
    /// The lossless process, with its predictor.
    Lossless(u8),
}

/// A component of a scan, the tables it takes, and its state within an interval.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Member {
    pub(crate) part: usize,
    pub(crate) dc: Option<Table>,
    pub(crate) ac: Option<Table>,
    /// The destinations of its tables, which also name its arithmetic statistics.
    pub(crate) dc_slot: usize,
    pub(crate) ac_slot: usize,
    prediction: i32,
    context: usize,
    fresh: Fresh,
}

impl Member {
    pub(crate) fn new(part: usize, dc_slot: usize, ac_slot: usize, dc: Option<Table>, ac: Option<Table>) -> Self {
        Self {
            part,
            dc,
            ac,
            dc_slot,
            ac_slot,
            prediction: 0,
            context: 0,
            fresh: Fresh { x: 0, y: 0 },
        }
    }
}

/// A scan, set up: what it codes, its components, and the arithmetic coder's
/// statistics and conditioning.
#[derive(Debug, Clone)]
pub(crate) struct Scan {
    pub(crate) number: u32,
    pub(crate) kind: Kind,
    /// Ss, Se and Al.
    pub(crate) band: (u8, u8, u8),
    pub(crate) members: Vec<Member>,
    pub(crate) restart_interval: u16,
    pub(crate) conditioning: Conditioning,
    run: u32,
    dc_bins: Vec<DcBins>,
    ac_bins: Vec<AcBins>,
}

impl Scan {
    pub(crate) fn new(
        number: u32,
        kind: Kind,
        band: (u8, u8, u8),
        members: Vec<Member>,
        restart_interval: u16,
        conditioning: Conditioning,
    ) -> Self {
        Self {
            number,
            kind,
            band,
            members,
            restart_interval,
            conditioning,
            run: 0,
            dc_bins: vec![[arithmetic::Bin::default(); 49]; 4],
            ac_bins: vec![[arithmetic::Bin::default(); 245]; 4],
        }
    }

    /// The state at the start of an interval whose first MCU is `mcu` (T.81 F.1.1.5.2,
    /// F.1.4.4, G.1.2.2, H.1.2.1): predictions 0, no run of blocks, the arithmetic
    /// statistics as at the start, and prediction afresh in the lossless process.
    fn restart(&mut self, frame: &Frame, mcu: usize) {
        self.run = 0;
        for bins in &mut self.dc_bins {
            bins.fill(arithmetic::Bin::default());
        }
        for bins in &mut self.ac_bins {
            bins.fill(arithmetic::Bin::default());
        }
        let interleaved = self.members.len() > 1;
        for member in &mut self.members {
            member.prediction = 0;
            member.context = 0;
            let part = &frame.parts[member.part];
            member.fresh = if interleaved {
                let (h, v) = (usize::from(part.header.h), usize::from(part.header.v));
                Fresh {
                    x: (mcu % frame.mcus_x) * h,
                    y: (mcu / frame.mcus_x) * v,
                }
            } else {
                Fresh {
                    x: mcu % part.width.max(1),
                    y: mcu / part.width.max(1),
                }
            };
        }
    }
}

/// The entropy decoder of an interval's segment.
#[derive(Debug)]
enum Coder<'a> {
    Huffman(Bits<'a>),
    Arithmetic(arithmetic::Decoder<'a>),
}

impl<'a> Coder<'a> {
    fn new(arithmetic: bool, data: &'a [u8], pos: usize) -> Self {
        if arithmetic {
            Self::Arithmetic(arithmetic::Decoder::new(data, pos))
        } else {
            Self::Huffman(Bits::new(data, pos))
        }
    }

    fn end(&self) -> usize {
        match self {
            Self::Huffman(bits) => bits.end(),
            Self::Arithmetic(decoder) => decoder.end(),
        }
    }

    /// Whether Huffman decoding has read past the segment's data. Arithmetic decoding
    /// reads zeros past the end of every segment (T.81 D.2.6): it is no sign there.
    fn beyond(&self) -> bool {
        match self {
            Self::Huffman(bits) => bits.beyond(),
            Self::Arithmetic(_) => false,
        }
    }
}

/// The MCUs of a scan (T.81 A.2.2, A.2.3).
fn mcu_count(frame: &Frame, scan: &Scan) -> usize {
    match scan.members.as_slice() {
        [only] => {
            let part = &frame.parts[only.part];
            if frame.lossless {
                part.width * part.height
            } else {
                part.wide * part.high
            }
        }
        _ => frame.mcus_x * frame.mcus_y,
    }
}

/// The blocks, or samples, of MCU `mcu` in their order: for each, its member, and
/// its index in its component's array of blocks or on its grid; `None` for a dummy
/// block, which completes an MCU of several components past the image.
fn units(frame: &Frame, scan: &Scan, mcu: usize, out: &mut Vec<(usize, Option<usize>)>) {
    out.clear();
    if scan.members.len() == 1 {
        // One component: its blocks, or samples, one at a time (T.81 A.2.2).
        out.push((0, Some(mcu)));
        return;
    }
    let (mx, my) = (mcu % frame.mcus_x, mcu / frame.mcus_x);
    for (index, member) in scan.members.iter().enumerate() {
        let part = &frame.parts[member.part];
        let (h, v) = (usize::from(part.header.h), usize::from(part.header.v));
        for row in 0..v {
            for column in 0..h {
                let (x, y) = (mx * h + column, my * v + row);
                let unit = if frame.lossless {
                    Some(y * mcu_wide(frame, part) + x)
                } else if x < part.wide && y < part.high {
                    Some(y * part.wide + x)
                } else {
                    None
                };
                out.push((index, unit));
            }
        }
    }
}

/// The width of the grid a lossless component's interleaved scan covers.
fn mcu_wide(frame: &Frame, part: &Part) -> usize {
    frame.mcus_x * usize::from(part.header.h)
}

/// Decodes one block of a DCT scan.
fn block(
    coder: &mut Coder<'_>,
    scan: &mut Scan,
    categories: Categories,
    member: usize,
    block: &mut [i16; 64],
) -> Result<(), Damage> {
    let (ss, se, al) = scan.band;
    let state = &mut scan.members[member];
    let missing = Damage("it takes a table that is not defined");
    match coder {
        Coder::Huffman(bits) => match scan.kind {
            Kind::Sequential => {
                let dc = state.dc.as_ref().ok_or(missing)?;
                block[0] = huffman::dc(bits, dc, categories.dc, &mut state.prediction, 0)?;
                huffman::ac_sequential(bits, state.ac.as_ref().ok_or(missing)?, categories.ac, block)
            }
            Kind::DcFirst => {
                let dc = state.dc.as_ref().ok_or(missing)?;
                block[0] = huffman::dc(bits, dc, categories.dc, &mut state.prediction, al)?;
                Ok(())
            }
            Kind::DcRefine => {
                if bits.bit() {
                    block[0] |= 1 << al;
                }
                Ok(())
            }
            Kind::AcFirst => {
                let ac = state.ac.as_ref().ok_or(missing)?;
                huffman::ac_first(bits, ac, categories.ac, (ss, se, al), &mut scan.run, block)
            }
            Kind::AcRefine => huffman::ac_refine(
                bits,
                state.ac.as_ref().ok_or(missing)?,
                (ss, se, al),
                &mut scan.run,
                block,
            ),
            Kind::Lossless(_) => Err(missing),
        },
        Coder::Arithmetic(decoder) => {
            let dc_bins = &mut scan.dc_bins[state.dc_slot];
            let ac_bins = &mut scan.ac_bins[state.ac_slot];
            let dc_conditioning = scan.conditioning.dc[state.dc_slot];
            let kx = scan.conditioning.ac[state.ac_slot];
            match scan.kind {
                Kind::Sequential => {
                    block[0] = arithmetic::dc(
                        decoder,
                        dc_bins,
                        &mut state.context,
                        dc_conditioning,
                        &mut state.prediction,
                        0,
                    )?;
                    arithmetic::ac_first(decoder, ac_bins, kx, (1, 63, 0), block)
                }
                Kind::DcFirst => {
                    block[0] = arithmetic::dc(
                        decoder,
                        dc_bins,
                        &mut state.context,
                        dc_conditioning,
                        &mut state.prediction,
                        al,
                    )?;
                    Ok(())
                }
                Kind::DcRefine => {
                    arithmetic::dc_refine(decoder, al, block);
                    Ok(())
                }
                Kind::AcFirst => arithmetic::ac_first(decoder, ac_bins, kx, (ss, se, al), block),
                Kind::AcRefine => arithmetic::ac_refine(decoder, ac_bins, (ss, se, al), block),
                Kind::Lossless(_) => Err(missing),
            }
        }
    }
}

/// The block of index `unit` of a component's coefficients.
fn block_at(coefficients: &mut [i16], unit: usize) -> Option<&mut [i16; 64]> {
    coefficients.get_mut(unit * 64..unit * 64 + 64)?.try_into().ok()
}

/// Decodes the MCU of a DCT scan whose units are given; leaves its blocks as they
/// were where it is damaged.
fn dct_mcu(
    coder: &mut Coder<'_>,
    frame: &mut Frame,
    scan: &mut Scan,
    units: &[(usize, Option<usize>)],
    before: &mut Vec<(usize, usize, [i16; 64])>,
) -> Result<(), Damage> {
    let categories = Categories::of(frame.precision);
    before.clear();
    let mut outcome = Ok(());
    for &(member, unit) in units {
        let part = scan.members[member].part;
        let mut dummy = [0; 64];
        let target = match unit.and_then(|unit| block_at(&mut frame.parts[part].coefficients, unit)) {
            Some(target) => {
                before.push((part, unit.unwrap_or(0), *target));
                target
            }
            None => &mut dummy,
        };
        outcome = block(coder, scan, categories, member, target);
        if outcome.is_err() {
            break;
        }
    }
    if outcome.is_ok() && coder.beyond() {
        outcome = Err(Damage("its data ends within it"));
    }
    if outcome.is_err() {
        for &(part, unit, old) in before.iter() {
            if let Some(target) = block_at(&mut frame.parts[part].coefficients, unit) {
                *target = old;
            }
        }
    }
    outcome
}

/// Decodes the MCU of a lossless scan whose units are given; leaves its samples as
/// they were where it is damaged.
fn lossless_mcu(
    coder: &mut Coder<'_>,
    frame: &mut Frame,
    scan: &Scan,
    units: &[(usize, Option<usize>)],
    before: &mut Vec<(usize, usize, u16)>,
) -> Result<(), Damage> {
    let Coder::Huffman(bits) = coder else {
        return Err(Damage("it is of lossless arithmetic coding, which is not read"));
    };
    let Kind::Lossless(predictor) = scan.kind else {
        return Err(Damage("it is a lossless MCU in a DCT scan"));
    };
    let initial = 1i32 << (frame.precision - scan.band.2 - 1);
    before.clear();
    let mut outcome = Ok(());
    for &(member, unit) in units {
        let state = &scan.members[member];
        let (Some(index), Some(grid)) = (unit, frame.parts[state.part].grid.as_mut()) else {
            outcome = Err(Damage("it holds a sample outside its component"));
            break;
        };
        before.push((state.part, index, grid.values[index]));
        let difference = match state.dc.as_ref() {
            Some(table) => huffman::lossless_difference(bits, table),
            None => Err(Damage("it takes a table that is not defined")),
        };
        match difference {
            Ok(difference) => {
                let (x, y) = (index % grid.wide, index / grid.wide);
                let prediction = lossless::predict(grid, x, y, state.fresh, predictor, initial);
                grid.values[index] = lossless::sample(prediction, difference);
            }
            Err(damage) => {
                outcome = Err(damage);
                break;
            }
        }
    }
    if outcome.is_ok() && bits.beyond() {
        outcome = Err(Damage("its data ends within it"));
    }
    if outcome.is_err() {
        for &(part, index, old) in before.iter() {
            if let Some(grid) = frame.parts[part].grid.as_mut() {
                grid.values[index] = old;
            }
        }
    }
    outcome
}

/// Where the marker after `from` begins, and its code: the next 0xFF that neither a
/// 0x00 nor another 0xFF follows, with the fill bytes before it. `None` at the end
/// of the data.
fn marker_after(data: &[u8], from: usize) -> Option<(usize, u8)> {
    let mut stream = Stream { data, pos: from };
    let found = stream.next_marker()?;
    Some((stream.pos - 2, found.code))
}

/// Where the data after a restart interval goes on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Resync {
    /// The interval after the restart marker at `start`, of `number`, after `lost`
    /// intervals whose data is missing.
    Interval { start: usize, number: u8, lost: usize },
    /// The scan's data ends at the marker there, or at the end of the data.
    End(Option<usize>),
}

/// The next interval after the data that ends at `from`, whose restart marker
/// should be RST`expected` (T.81 B.2.1, F.1.1.5.2: the markers count the intervals
/// modulo 8). Where another stands, one or two ahead tells that as many intervals
/// are lost; one or two behind, that it repeats an earlier one, which is skipped
/// with its data; further off, that its number is wrong, and its interval is taken
/// as the one expected.
fn resync(data: &[u8], from: usize, expected: u8, number: u32, warnings: &mut Warnings) -> Result<Resync, Error> {
    let mut from = from;
    loop {
        let Some((at, code)) = marker_after(data, from).filter(|&(_, code)| (RST0..=RST7).contains(&code)) else {
            return Ok(Resync::End(marker_after(data, from).map(|(at, _)| at)));
        };
        let found = code - RST0;
        let ahead = (found + 8 - expected) % 8;
        let what = match ahead {
            0 => {
                return Ok(Resync::Interval {
                    start: at + 2,
                    number: found,
                    lost: 0,
                });
            }
            1 | 2 => "the restart intervals between are lost and left out",
            6 | 7 => "it repeats an earlier one, and it and its data are skipped",
            _ => "its interval is taken as the one expected",
        };
        warnings.warn(|| {
            format!("scan {number}: the restart marker RST{found} stands where RST{expected} should; {what}")
        })?;
        match ahead {
            1 | 2 => {
                return Ok(Resync::Interval {
                    start: at + 2,
                    number: found,
                    lost: usize::from(ahead),
                });
            }
            6 | 7 => from = at + 2,
            _ => {
                return Ok(Resync::Interval {
                    start: at + 2,
                    number: expected,
                    lost: 0,
                });
            }
        }
    }
}

/// Decodes the MCUs `mcu..end` of an interval; returns the MCU after the last one
/// decoded, which is `end`, also where one is damaged and the rest left out.
fn interval(
    coder: &mut Coder<'_>,
    frame: &mut Frame,
    scan: &mut Scan,
    (mcu, end, total): (usize, usize, usize),
    warnings: &mut Warnings,
) -> Result<usize, Error> {
    let mut units_of = Vec::new();
    let mut coefficients_before = Vec::new();
    let mut samples_before = Vec::new();
    for mcu in mcu..end {
        units(frame, scan, mcu, &mut units_of);
        let outcome = if frame.lossless {
            lossless_mcu(coder, frame, scan, &units_of, &mut samples_before)
        } else {
            dct_mcu(coder, frame, scan, &units_of, &mut coefficients_before)
        };
        if let Err(Damage(why)) = outcome {
            let rest = if scan.restart_interval == 0 {
                "scan"
            } else {
                "restart interval"
            };
            warnings.warn(|| {
                format!(
                    "scan {}: MCU {mcu} of {total} cannot be decoded: {why}; it and the rest of its {rest} are left out",
                    scan.number
                )
            })?;
            break;
        }
    }
    Ok(end)
}

/// Decodes a scan whose entropy-coded data begins at the stream's position, and
/// leaves the stream at the marker after it.
pub(crate) fn decode(
    stream: &mut Stream<'_>,
    frame: &mut Frame,
    scan: &mut Scan,
    warnings: &mut Warnings,
) -> Result<(), Error> {
    let total = mcu_count(frame, scan);
    let length = if scan.restart_interval == 0 {
        total
    } else {
        usize::from(scan.restart_interval)
    };
    let mut start = stream.pos;
    let mut mcu = 0;
    let mut expected = 0u8;
    while mcu < total {
        scan.restart(frame, mcu);
        let mut coder = Coder::new(frame.arithmetic, stream.data, start);
        mcu = interval(&mut coder, frame, scan, (mcu, total.min(mcu + length), total), warnings)?;
        if mcu >= total {
            stream.pos = coder.end();
            break;
        }
        match resync(stream.data, coder.end(), expected, scan.number, warnings)? {
            Resync::Interval {
                start: next,
                number,
                lost,
            } => {
                mcu = total.min(mcu + lost * length);
                expected = (number + 1) % 8;
                start = next;
            }
            Resync::End(at) => {
                warnings.warn(|| {
                    format!(
                        "scan {}: its data ends after {mcu} of its {total} MCUs; the rest are left out",
                        scan.number
                    )
                })?;
                stream.pos = at.unwrap_or(stream.data.len());
                return Ok(());
            }
        }
    }
    finish(stream, scan.number, frame.arithmetic, warnings)
}

/// Leaves the stream at the first marker after the scan's data that is not a
/// restart marker; restart markers past the scan's last interval are a warning.
fn finish(stream: &mut Stream<'_>, number: u32, arithmetic: bool, warnings: &mut Warnings) -> Result<(), Error> {
    let mut from = stream.pos;
    let mut extra = 0;
    loop {
        match marker_after(stream.data, from) {
            Some((at, code)) if (RST0..=RST7).contains(&code) => {
                extra += 1;
                from = at + 2;
            }
            Some((at, _)) => {
                stream.pos = at;
                break;
            }
            None => {
                stream.pos = stream.data.len();
                if arithmetic {
                    // Arithmetic decoding reads zeros past the end of a segment, and a
                    // scan cut short cannot be told from one that is whole.
                    warnings.warn(|| {
                        format!("scan {number}: the file ends within its data or right after it, which an arithmetic-coded scan does not show: its last MCUs may be decoded from zeros")
                    })?;
                }
                break;
            }
        }
    }
    if extra > 0 {
        warnings.warn(|| format!("scan {number}: {extra} restart markers follow its last MCU"))?;
    }
    Ok(())
}
