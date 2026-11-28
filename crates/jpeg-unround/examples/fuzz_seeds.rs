// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! The seed inputs of the fuzz targets (fuzz/libfuzzer), written into
//! `<directory>/<target>/`: small JPEG files of every coding process that
//! `unround_jpeg::testing` writes, for `jpeg`; PNG files of every layout that
//! `jpeg_unround::png` writes, for `png`; and pictures in the form `png_write` takes.
//!
//!     cargo run --release --locked -p jpeg-unround --example fuzz_seeds -- <directory>

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use jpeg_unround::png::{self, Png, Samples};
use unround_jpeg::testing::{self, Component, Data, Entropy, File, Process, Scan};

/// xorshift64, for the seeds' coefficients and samples.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }
}

fn component(id: u8, h: u8, v: u8, quant_slot: u8) -> Component {
    Component { id, h, v, quant_slot }
}

fn progression(components: usize) -> Vec<Scan> {
    let scan = |components: &[usize], ss: u8, se: u8, ah: u8, al: u8| Scan {
        components: components.to_vec(),
        ss,
        se,
        ah,
        al,
    };
    let all: Vec<usize> = (0..components).collect();
    let mut scans = vec![scan(&all, 0, 0, 0, 1)];
    for index in 0..components {
        scans.push(scan(&[index], 1, 5, 0, 1));
        scans.push(scan(&[index], 6, 63, 0, 1));
    }
    scans.push(scan(&all, 0, 0, 1, 0));
    for index in 0..components {
        scans.push(scan(&[index], 1, 63, 1, 0));
    }
    scans
}

/// A file of these components and coding, its coefficients or samples random.
fn jpeg(numbers: &mut Numbers, components: Vec<Component>, precision: u8, process: Process, entropy: Entropy) -> File {
    let lossless = matches!(process, Process::Lossless { .. });
    let mut quant_tables = [None; 4];
    if !lossless {
        for slot in &mut quant_tables {
            let mut table = [0u16; 64];
            for step in &mut table {
                *step = u16::try_from(1 + numbers.below(60)).unwrap_or(1);
            }
            *slot = Some(table);
        }
    }
    let mut spec = File {
        width: u16::try_from(1 + numbers.below(40)).unwrap_or(1),
        height: u16::try_from(1 + numbers.below(40)).unwrap_or(1),
        precision,
        components,
        quant_tables,
        data: Data::Coefficients(Vec::new()),
        process,
        entropy,
        restart_interval: u16::try_from(numbers.below(3)).unwrap_or(0) * 2,
        jfif: numbers.below(2) == 0,
        adobe_transform: None,
        icc_profile: Vec::new(),
        app1: Vec::new(),
        before_frame: Vec::new(),
        before_scan: Vec::new(),
    };
    let point = match spec.process {
        Process::Lossless { point_transform, .. } => point_transform,
        _ => 0,
    };
    if lossless {
        // Whole lines of MCUs, as lossless restarts are (T.81 H.1.2.1): the
        // components are interleaved and sampled 1 by 1, one MCU to a column.
        spec.restart_interval = spec.restart_interval / 2 * spec.width;
    }
    spec.data = if lossless {
        Data::Samples(
            testing::samples(&spec)
                .into_iter()
                .map(|(wide, high)| {
                    (0..wide * high)
                        .map(|_| u16::try_from(numbers.below(1 << (precision - point)) << point).unwrap_or(0))
                        .collect()
                })
                .collect(),
        )
    } else {
        Data::Coefficients(
            testing::blocks(&spec)
                .into_iter()
                .map(|(across, down)| {
                    (0..across * down * 64)
                        .map(|index| {
                            let bound = if index % 64 == 0 { 200 } else { 9 };
                            i16::try_from(
                                i64::try_from(numbers.below(2 * bound + 1)).unwrap_or(0)
                                    - i64::try_from(bound).unwrap_or(0),
                            )
                            .unwrap_or(0)
                        })
                        .collect()
                })
                .collect(),
        )
    };
    spec
}

fn write(directory: &Path, name: &str, bytes: &[u8]) -> Result<(), String> {
    std::fs::write(directory.join(name), bytes).map_err(|error| format!("{}: {error}", directory.display()))
}

fn jpeg_seeds(directory: &Path) -> Result<usize, String> {
    let mut numbers = Numbers(0x5EED);
    let layouts = [
        vec![component(1, 1, 1, 0)],
        vec![component(1, 2, 2, 0), component(2, 1, 1, 1), component(3, 1, 1, 1)],
        vec![component(1, 2, 1, 0), component(2, 1, 1, 1), component(3, 1, 1, 1)],
        vec![
            component(1, 1, 1, 0),
            component(2, 1, 1, 0),
            component(3, 1, 1, 0),
            component(4, 1, 1, 0),
        ],
    ];
    let mut count = 0;
    for (index, components) in layouts.iter().enumerate() {
        let entropies = [
            Entropy::Huffman { optimized: true },
            Entropy::Arithmetic { conditioning: None },
        ];
        for (coding, entropy) in entropies.into_iter().enumerate() {
            for precision in [8, 12] {
                let sequential = jpeg(
                    &mut numbers,
                    components.clone(),
                    precision,
                    Process::Sequential { interleaved: true },
                    entropy,
                );
                write(
                    directory,
                    &format!("sequential-{index}-{coding}-{precision}.jpg"),
                    &testing::write(&sequential)?,
                )?;
                let progressive = jpeg(
                    &mut numbers,
                    components.clone(),
                    precision,
                    Process::Progressive(progression(components.len())),
                    entropy,
                );
                write(
                    directory,
                    &format!("progressive-{index}-{coding}-{precision}.jpg"),
                    &testing::write(&progressive)?,
                )?;
                count += 2;
            }
        }
        if index < 2 {
            for predictor in [1, 4, 7] {
                let process = Process::Lossless {
                    predictor,
                    point_transform: 1,
                    interleaved: true,
                };
                let components = components.iter().map(|c| component(c.id, 1, 1, 0)).collect();
                let lossless = jpeg(
                    &mut numbers,
                    components,
                    12,
                    process,
                    Entropy::Huffman { optimized: true },
                );
                write(
                    directory,
                    &format!("lossless-{index}-{predictor}.jpg"),
                    &testing::write(&lossless)?,
                )?;
                count += 1;
            }
        }
    }
    Ok(count)
}

fn png_seeds(directory: &Path) -> Result<usize, String> {
    let mut numbers = Numbers(0xB1A5);
    let mut count = 0;
    for channels in 1..=4u32 {
        for sixteen in [false, true] {
            let (width, height) = (5 + channels, 3 + channels);
            let length = usize::try_from(width * height * channels).unwrap_or(0);
            let eight: Vec<u8> = (0..length)
                .map(|_| u8::try_from(numbers.below(256)).unwrap_or(0))
                .collect();
            let words: Vec<u16> = (0..length)
                .map(|_| u16::try_from(numbers.below(65536)).unwrap_or(0))
                .collect();
            let samples = if sixteen {
                Samples::Sixteen(&words)
            } else {
                Samples::Eight(&eight)
            };
            let picture = Png {
                width,
                height,
                channels,
                samples,
                compression: Some(6),
                icc_profile: None,
            };
            let written = png::write(&picture).map_err(|error| error.to_string())?;
            write(
                directory,
                &format!("picture-{channels}-{}.png", if sixteen { 16 } else { 8 }),
                &written.bytes,
            )?;
            count += 1;
        }
    }
    Ok(count)
}

fn png_write_seeds(directory: &Path) -> Result<usize, String> {
    let seeds: [&[u8]; 4] = [
        &[0, 0, 0, 0, 6, 128],
        &[7, 4, 2, 1, 9, 1, 2, 3, 4, 5, 6, 7, 8],
        &[63, 63, 3, 0, 0, 255, 0, 255, 0],
        &[12, 30, 1, 1, 1, 0, 1, 0, 2, 0, 4, 0, 8],
    ];
    for (index, seed) in seeds.iter().enumerate() {
        write(directory, &format!("picture-{index}.bin"), seed)?;
    }
    Ok(seeds.len())
}

/// What writes a target's seed inputs into a directory, and says how many.
type Seeds = fn(&Path) -> Result<usize, String>;

fn main() -> ExitCode {
    let Some(root) = std::env::args_os().nth(1).map(PathBuf::from) else {
        eprintln!("usage: fuzz_seeds <directory>");
        return ExitCode::from(2);
    };
    let targets: [(&str, Seeds); 3] = [("jpeg", jpeg_seeds), ("png", png_seeds), ("png_write", png_write_seeds)];
    for (target, seeds) in targets {
        let directory = root.join(target);
        let made = std::fs::create_dir_all(&directory)
            .map_err(|error| format!("{}: {error}", directory.display()))
            .and_then(|()| seeds(&directory));
        match made {
            Ok(count) => println!("{target}: {count} seed inputs in {}", directory.display()),
            Err(error) => {
                eprintln!("fuzz_seeds: {error}");
                return ExitCode::FAILURE;
            }
        }
    }
    ExitCode::SUCCESS
}
