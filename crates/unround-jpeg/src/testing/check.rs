// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! The checks a file passes before it is written: what T.81 allows, what the writer covers, and what the data must
//! be for the coding to carry it. The one check left to the coding is that of the DC differences, which depend on
//! the order of the blocks in the scans.

use super::layout::{Geometry, scans};
use super::{Data, Entropy, File, Process, Scan};

/// How strictly a progressive scan script is checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rules {
    /// Every rule of T.81 B.2.3 and G.1.1.1.1.
    Strict,
    /// Only what the coding of each scan needs: the rules of progression across scans, the frame order of a scan's
    /// components and the bound of 13 on Ah and Al are not checked.
    Lenient,
}

/// Checks everything about `file` but its DC differences.
pub fn file(file: &File, rules: Rules) -> Result<(), String> {
    frame(file)?;
    components(file)?;
    entropy(file)?;
    quantization(file)?;
    let lossless = matches!(file.process, Process::Lossless { .. });
    let geometry = Geometry::new(file, if lossless { 1 } else { 8 });
    data(file, &geometry)?;
    match &file.process {
        Process::Sequential { .. } => {}
        Process::Progressive(script) => progressive(file, script, rules)?,
        Process::Lossless {
            predictor,
            point_transform,
            ..
        } => lossless_process(file, &geometry, *predictor, *point_transform)?,
    }
    segments(file)
}

/// The dimensions, the precision and the number of components (T.81 B.2.2).
fn frame(file: &File) -> Result<(), String> {
    if file.width == 0 || file.height == 0 {
        return Err(format!(
            "a frame of {} by {} samples: both must be 1 or more (a frame whose lines a DNL marker counts is not \
             written)",
            file.width, file.height
        ));
    }
    let precision = file.precision;
    match file.process {
        Process::Lossless { .. } if !(2..=16).contains(&precision) => {
            return Err(format!(
                "a precision of {precision} bits: the lossless process has 2 to 16 (T.81 B.2.2)"
            ));
        }
        Process::Sequential { .. } | Process::Progressive(_) if precision != 8 && precision != 12 => {
            return Err(format!(
                "a precision of {precision} bits: the DCT processes have 8 or 12 (T.81 B.2.2)"
            ));
        }
        _ => {}
    }
    let count = file.components.len();
    let most = if matches!(file.process, Process::Progressive(_)) {
        4
    } else {
        255
    };
    if count == 0 || count > most {
        return Err(format!(
            "{count} components: a frame of this process has 1 to {most} (T.81 B.2.2)"
        ));
    }
    Ok(())
}

/// The identifiers, sampling factors and quantization table destinations of the components (T.81 B.2.2).
fn components(file: &File) -> Result<(), String> {
    let lossless = matches!(file.process, Process::Lossless { .. });
    for (index, component) in file.components.iter().enumerate() {
        if file.components[..index].iter().any(|other| other.id == component.id) {
            return Err(format!(
                "component {index}: its identifier {} is another component's too",
                component.id
            ));
        }
        if !(1..=4).contains(&component.h) || !(1..=4).contains(&component.v) {
            return Err(format!(
                "component {index}: sampling factors {} by {}, where each is 1 to 4 (T.81 B.2.2)",
                component.h, component.v
            ));
        }
        if lossless && component.quant_slot != 0 {
            return Err(format!(
                "component {index}: quantization table {} in the lossless process, whose Tq is 0 (T.81 B.2.2)",
                component.quant_slot
            ));
        }
        if component.quant_slot > 3 {
            return Err(format!(
                "component {index}: quantization table {}, where there are 4, 0 to 3 (T.81 B.2.2)",
                component.quant_slot
            ));
        }
    }
    Ok(())
}

/// The entropy coding: what applies to the process, and the conditioning values (T.81 B.2.4.3).
fn entropy(file: &File) -> Result<(), String> {
    let lossless = matches!(file.process, Process::Lossless { .. });
    match file.entropy {
        Entropy::Huffman { optimized: false } if lossless => Err(String::from(
            "the typical Huffman tables of T.81 K.3 are for the DCT processes: lossless coding needs optimized tables",
        )),
        Entropy::Huffman { optimized: false } if file.precision != 8 => Err(format!(
            "the typical Huffman tables of T.81 K.3 have codes for 8-bit precision only, not {}: {}-bit coding needs \
             optimized tables",
            file.precision, file.precision
        )),
        Entropy::Arithmetic { .. } if lossless => {
            Err(String::from("lossless arithmetic coding (SOF11) is not written"))
        }
        Entropy::Arithmetic {
            conditioning: Some(conditioning),
        } => {
            for (slot, &(lower, upper)) in conditioning.dc.iter().enumerate() {
                if lower > upper || upper > 15 {
                    return Err(format!(
                        "DC conditioning {slot}: L = {lower} and U = {upper}, where 0 <= L <= U <= 15 (T.81 B.2.4.3)"
                    ));
                }
            }
            for (slot, &kx) in conditioning.ac.iter().enumerate() {
                if !(1..=63).contains(&kx) {
                    return Err(format!(
                        "AC conditioning {slot}: Kx = {kx}, where it is 1 to 63 (T.81 B.2.4.3)"
                    ));
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// The quantization tables the components use: given, with entries of 1 or more (T.81 B.2.4.1).
fn quantization(file: &File) -> Result<(), String> {
    if matches!(file.process, Process::Lossless { .. }) {
        return Ok(());
    }
    for (index, component) in file.components.iter().enumerate() {
        let slot = component.quant_slot;
        let Some(table) = &file.quant_tables[usize::from(slot)] else {
            return Err(format!(
                "component {index} uses quantization table {slot}, which is not given"
            ));
        };
        if let Some(position) = table.iter().position(|&entry| entry == 0) {
            return Err(format!(
                "quantization table {slot}: entry {position} is 0, where entries are 1 or more (T.81 B.2.4.1)"
            ));
        }
    }
    Ok(())
}

/// The shape of the data, and the values the coding carries.
fn data(file: &File, geometry: &Geometry) -> Result<(), String> {
    match (&file.data, &file.process) {
        (Data::Coefficients(coefficients), Process::Sequential { .. } | Process::Progressive(_)) => {
            coefficients_fit(file, geometry, coefficients)
        }
        (Data::Samples(samples), Process::Lossless { point_transform, .. }) => {
            samples_fit(file, geometry, samples, *point_transform)
        }
        (Data::Samples(_), _) => Err(String::from("the DCT processes code coefficients, not samples")),
        (Data::Coefficients(_), _) => Err(String::from("the lossless process codes samples, not coefficients")),
    }
}

/// One block of coefficients for each block of each component, and AC coefficients within what the coding of
/// the precision carries: categories up to 10 in 8 bits and 14 in 12 bits (T.81 F.1.2.2.1, F.1.4.4.2).
fn coefficients_fit(file: &File, geometry: &Geometry, coefficients: &[Vec<i16>]) -> Result<(), String> {
    if coefficients.len() != file.components.len() {
        return Err(format!(
            "coefficients for {} components, where the frame has {}",
            coefficients.len(),
            file.components.len()
        ));
    }
    let limit: u16 = if file.precision == 8 { 1023 } else { 16383 };
    for (index, (extent, values)) in geometry.components.iter().zip(coefficients).enumerate() {
        let expected = extent.across * extent.down * 64;
        if values.len() != expected {
            return Err(format!(
                "component {index} has {} coefficients, where its {} by {} blocks hold {expected}",
                values.len(),
                extent.across,
                extent.down
            ));
        }
        for (block, coefficients) in values.as_chunks::<64>().0.iter().enumerate() {
            if let Some((position, value)) = coefficients
                .iter()
                .enumerate()
                .skip(1)
                .find(|(_, value)| value.unsigned_abs() > limit)
            {
                return Err(format!(
                    "component {index}, block {block}: the AC coefficient {value} at index {position} is beyond \
                     ±{limit}, which {}-bit coding carries",
                    file.precision
                ));
            }
        }
    }
    Ok(())
}

/// One sample for each sample of each component, each below 2^P and a multiple of 2^Pt (T.81 H.1.2.1).
fn samples_fit(file: &File, geometry: &Geometry, samples: &[Vec<u16>], point_transform: u8) -> Result<(), String> {
    if samples.len() != file.components.len() {
        return Err(format!(
            "samples for {} components, where the frame has {}",
            samples.len(),
            file.components.len()
        ));
    }
    let top = (1u32 << file.precision) - 1;
    let step = 1u32 << point_transform.min(16);
    for (index, (extent, values)) in geometry.components.iter().zip(samples).enumerate() {
        let expected = extent.width * extent.height;
        if values.len() != expected {
            return Err(format!(
                "component {index} has {} samples, where its {} by {} samples are {expected}",
                values.len(),
                extent.width,
                extent.height
            ));
        }
        if let Some((position, value)) = values
            .iter()
            .enumerate()
            .find(|(_, value)| u32::from(**value) > top || u32::from(**value) % step != 0)
        {
            return Err(format!(
                "component {index}, sample {position}: {value} is beyond {top} or not a multiple of 2^{point_transform}"
            ));
        }
    }
    Ok(())
}

/// The predictor, the point transform and the restart interval of the lossless process (T.81 H.1.2.1).
fn lossless_process(file: &File, geometry: &Geometry, predictor: u8, point_transform: u8) -> Result<(), String> {
    if !(1..=7).contains(&predictor) {
        return Err(format!(
            "predictor {predictor}: the lossless process predicts with 1 to 7 (T.81 Table H.1; 0 is the hierarchical \
             process's)"
        ));
    }
    if point_transform >= file.precision {
        return Err(format!(
            "a point transform of {point_transform} leaves nothing of {}-bit samples: Pt is below P (T.81 H.1.2.1)",
            file.precision
        ));
    }
    let interval = usize::from(file.restart_interval);
    if interval > 0 {
        for (index, scan) in scans(file).iter().enumerate() {
            let (columns, _) = geometry.mcus(&scan.components);
            if interval % columns != 0 {
                return Err(format!(
                    "a restart interval of {interval} MCUs: in the lossless process it is whole lines of MCUs, as \
                     prediction restarts at a line (T.81 H.1.2.1), but scan {index} has {columns} MCUs to a line"
                ));
            }
        }
    }
    Ok(())
}

/// A progressive scan script: each scan as T.81 B.2.3 and G.1.1.1.1 have it, and, under the strict rules, the scans
/// in an order of progression G.1.1.1.1 allows.
fn progressive(file: &File, script: &[Scan], rules: Rules) -> Result<(), String> {
    if script.is_empty() {
        return Err(String::from("a progressive file has at least one scan"));
    }
    // For each component and each coefficient (in zig-zag order), the Al the scans so far left it at.
    let mut coded: Vec<[Option<u8>; 64]> = vec![[None; 64]; file.components.len()];
    for (index, scan) in script.iter().enumerate() {
        let checked = shape(file, scan, rules).and_then(|()| match rules {
            Rules::Strict => progression(&mut coded, scan),
            Rules::Lenient => Ok(()),
        });
        checked.map_err(|error| format!("scan {index}: {error}"))?;
    }
    Ok(())
}

/// A scan on its own: its components, its spectral selection and its successive approximation.
fn shape(file: &File, scan: &Scan, rules: Rules) -> Result<(), String> {
    let count = scan.components.len();
    if count == 0 || count > 4 {
        return Err(format!("{count} components, where a scan has 1 to 4 (T.81 B.2.3)"));
    }
    for (position, &index) in scan.components.iter().enumerate() {
        if index >= file.components.len() {
            return Err(format!("component {index}, which the frame does not have"));
        }
        if scan.components[..position].contains(&index) {
            return Err(format!("component {index} twice"));
        }
        if rules == Rules::Strict && position > 0 && index < scan.components[position - 1] {
            return Err(String::from(
                "components in another order than the frame's (T.81 B.2.3)",
            ));
        }
    }
    if scan.ss == 0 {
        if scan.se != 0 {
            return Err(format!(
                "a DC scan (Ss = 0) with Se = {}, where it is 0 (T.81 G.1.1.1.1)",
                scan.se
            ));
        }
        let units: usize = scan
            .components
            .iter()
            .map(|&index| usize::from(file.components[index].h) * usize::from(file.components[index].v))
            .sum();
        if count > 1 && units > 10 {
            return Err(format!(
                "MCUs of {units} blocks, where an interleaved scan has at most 10 (T.81 B.2.3)"
            ));
        }
    } else {
        if scan.se < scan.ss || scan.se > 63 {
            return Err(format!(
                "an AC band from {} to {}, where 1 <= Ss <= Se <= 63 (T.81 G.1.1.1.1)",
                scan.ss, scan.se
            ));
        }
        if count != 1 {
            return Err(format!(
                "an AC scan of {count} components, where it has one (T.81 G.1.1.1.1)"
            ));
        }
    }
    let most = if rules == Rules::Strict { 13 } else { 15 };
    if scan.ah > most || scan.al > most {
        return Err(format!(
            "Ah = {} and Al = {}, where each is 0 to {most} (T.81 B.2.3)",
            scan.ah, scan.al
        ));
    }
    if scan.ah != 0 && scan.al + 1 != scan.ah {
        return Err(format!(
            "a refinement from Ah = {} to Al = {}, where Al = Ah - 1 (T.81 G.1.1.1.1)",
            scan.ah, scan.al
        ));
    }
    Ok(())
}

/// A scan in the progression: an AC scan after the first DC scan of its component, the first scan of each
/// coefficient with Ah = 0 and each later one with Ah = the Al the one before left it at (T.81 G.1.1.1.1).
fn progression(coded: &mut [[Option<u8>; 64]], scan: &Scan) -> Result<(), String> {
    let band = usize::from(scan.ss)..=usize::from(scan.se);
    for &index in &scan.components {
        let history = &mut coded[index];
        if scan.ss > 0 && history[0].is_none() {
            return Err(format!(
                "component {index}: AC coefficients before its first DC scan (T.81 G.1.1.1.1)"
            ));
        }
        for (position, state) in history.iter_mut().enumerate().take(*band.end() + 1).skip(*band.start()) {
            match (scan.ah, *state) {
                (0, None) => {}
                (ah, Some(al)) if ah != 0 && ah == al => {}
                (0, Some(al)) => {
                    return Err(format!(
                        "component {index}, coefficient {position}: a second first scan, after one that took it to \
                         Al = {al} (T.81 G.1.1.1.1)"
                    ));
                }
                (ah, Some(al)) => {
                    return Err(format!(
                        "component {index}, coefficient {position}: a refinement from Ah = {ah}, where the scans \
                         before took it to Al = {al} (T.81 G.1.1.1.1)"
                    ));
                }
                (ah, None) => {
                    return Err(format!(
                        "component {index}, coefficient {position}: a refinement from Ah = {ah} before its first scan \
                         (T.81 G.1.1.1.1)"
                    ));
                }
            }
            *state = Some(scan.al);
        }
    }
    Ok(())
}

/// The segments' lengths and the scans [`File::before_scan`] names.
fn segments(file: &File) -> Result<(), String> {
    if file.icc_profile.len() > 255 * 65519 {
        return Err(format!(
            "an ICC profile of {} bytes, beyond the 255 chunks of 65519 bytes that APP2 segments hold",
            file.icc_profile.len()
        ));
    }
    if file.app1.len() > 65533 {
        return Err(format!(
            "an APP1 payload of {} bytes, beyond the 65533 that a segment holds",
            file.app1.len()
        ));
    }
    let count = scans(file).len();
    if let Some((index, _)) = file.before_scan.iter().find(|(index, _)| *index >= count) {
        return Err(format!(
            "segments before scan {index}, where the file has {count} scans"
        ));
    }
    Ok(())
}
