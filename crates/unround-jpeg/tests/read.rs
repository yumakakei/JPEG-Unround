// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! The reader against the writer of `unround_jpeg::testing`: files of every coding
//! process read back as the coefficients or samples, tables, sampling factors and
//! metadata that went in; damaged files read as far as they go, with warnings; and
//! what is refused, refused with the kind of error it is.

use unround_jpeg::testing::{self, Component, Conditioning, Data, Entropy, File, Process, Scan};
use unround_jpeg::{ColorSpace, ErrorKind, Image, Options};

/// xorshift64, for coefficients and samples of fixed seeds.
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

    /// A value in `-magnitude..=magnitude`, zero half the time.
    fn level(&mut self, magnitude: i64) -> i16 {
        if self.below(2) == 0 {
            return 0;
        }
        let span = u64::try_from(2 * magnitude + 1).expect("a span");
        i16::try_from(i64::try_from(self.below(span)).expect("small") - magnitude).expect("a level")
    }
}

fn component(id: u8, h: u8, v: u8, quant_slot: u8) -> Component {
    Component { id, h, v, quant_slot }
}

/// A file of the components given, with random tables and coefficients (or samples)
/// of the precision, coded as `process` and `entropy` say.
fn file(
    numbers: &mut Numbers,
    (width, height): (u16, u16),
    components: Vec<Component>,
    precision: u8,
    process: Process,
    entropy: Entropy,
) -> File {
    let mut quant_tables = [None; 4];
    let lossless = matches!(process, Process::Lossless { .. });
    if !lossless {
        for slot in &mut quant_tables {
            let top = if precision == 8 { 255 } else { 4095 };
            let mut table = [0u16; 64];
            for step in &mut table {
                *step = u16::try_from(1 + numbers.below(top)).expect("a step");
            }
            *slot = Some(table);
        }
    }
    let mut spec = File {
        width,
        height,
        precision,
        components,
        quant_tables,
        data: Data::Coefficients(Vec::new()),
        process,
        entropy,
        restart_interval: 0,
        jfif: false,
        adobe_transform: None,
        icc_profile: Vec::new(),
        app1: Vec::new(),
        before_frame: Vec::new(),
        before_scan: Vec::new(),
    };
    if lossless {
        let point = match spec.process {
            Process::Lossless { point_transform, .. } => point_transform,
            _ => 0,
        };
        let samples = testing::samples(&spec)
            .into_iter()
            .map(|(wide, high)| {
                (0..wide * high)
                    .map(|_| {
                        let level = numbers.below(1 << (precision - point));
                        u16::try_from(level << point).expect("a sample")
                    })
                    .collect()
            })
            .collect();
        spec.data = Data::Samples(samples);
    } else {
        // AC within what 8 or 12 bits allow, and DC kept small enough that the
        // differences between neighbouring blocks fit their categories.
        let (dc, ac) = if precision == 8 { (500, 1023) } else { (8000, 16383) };
        let coefficients = testing::blocks(&spec)
            .into_iter()
            .map(|(across, down)| {
                (0..across * down * 64)
                    .map(|index| {
                        let magnitude = if index % 64 == 0 {
                            dc
                        } else if numbers.below(8) == 0 {
                            ac
                        } else {
                            30
                        };
                        numbers.level(magnitude)
                    })
                    .collect()
            })
            .collect();
        spec.data = Data::Coefficients(coefficients);
    }
    spec
}

/// Reads a file written from `spec`, and checks that it is what went in.
fn round_trip(spec: &File) -> Image {
    let bytes = testing::write(spec).expect("the writer writes the file");
    let image = Image::read(&bytes, &Options::default()).expect("the file reads back");
    assert_eq!(
        (image.width(), image.height()),
        (u32::from(spec.width), u32::from(spec.height))
    );
    assert_eq!(image.precision(), spec.precision);
    assert_eq!(image.warnings(), 0, "{}", image.warning());
    assert_eq!(image.components().len(), spec.components.len());
    for (index, (read, given)) in image.components().iter().zip(&spec.components).enumerate() {
        assert_eq!(
            (read.id(), read.h_samp_factor(), read.v_samp_factor()),
            (given.id, given.h, given.v)
        );
        match &spec.data {
            Data::Coefficients(coefficients) => {
                assert_eq!(
                    read.coefficients(),
                    Some(coefficients[index].as_slice()),
                    "component {index}"
                );
                assert_eq!(
                    read.quant_table(),
                    spec.quant_tables[usize::from(given.quant_slot)].as_ref()
                );
            }
            Data::Samples(samples) => {
                assert_eq!(read.samples(), Some(samples[index].as_slice()), "component {index}");
            }
        }
    }
    image
}

/// libjpeg's simple progression for one component or three.
fn simple_progression(components: usize) -> Vec<Scan> {
    let scan = |components: &[usize], ss: u8, se: u8, ah: u8, al: u8| Scan {
        components: components.to_vec(),
        ss,
        se,
        ah,
        al,
    };
    if components == 1 {
        return vec![
            scan(&[0], 0, 0, 0, 1),
            scan(&[0], 1, 5, 0, 2),
            scan(&[0], 6, 63, 0, 2),
            scan(&[0], 1, 63, 2, 1),
            scan(&[0], 0, 0, 1, 0),
            scan(&[0], 1, 63, 1, 0),
        ];
    }
    vec![
        scan(&[0, 1, 2], 0, 0, 0, 1),
        scan(&[0], 1, 5, 0, 2),
        scan(&[2], 1, 63, 0, 1),
        scan(&[1], 1, 63, 0, 1),
        scan(&[0], 6, 63, 0, 2),
        scan(&[0], 1, 63, 2, 1),
        scan(&[0, 1, 2], 0, 0, 1, 0),
        scan(&[2], 1, 63, 1, 0),
        scan(&[1], 1, 63, 1, 0),
        scan(&[0], 1, 63, 1, 0),
    ]
}

fn layouts() -> Vec<Vec<Component>> {
    vec![
        vec![component(1, 1, 1, 0)],
        vec![component(1, 2, 2, 0)],
        vec![component(1, 1, 1, 0), component(2, 1, 1, 1), component(3, 1, 1, 1)],
        vec![component(1, 2, 1, 0), component(2, 1, 1, 1), component(3, 1, 1, 1)],
        vec![component(1, 2, 2, 0), component(2, 1, 1, 1), component(3, 1, 1, 2)],
        vec![component(1, 1, 2, 0), component(2, 1, 1, 1), component(3, 1, 1, 1)],
        vec![component(1, 4, 1, 0), component(2, 1, 1, 1), component(3, 1, 1, 1)],
        vec![component(1, 1, 1, 0), component(2, 2, 2, 1), component(3, 1, 1, 1)],
    ]
}

const SIZES: [(u16, u16); 4] = [(1, 1), (17, 9), (40, 30), (8, 64)];

#[test]
fn sequential_files_read_back_in_every_layout_and_coding() {
    let mut numbers = Numbers(1);
    for components in layouts() {
        for size in SIZES {
            for precision in [8, 12] {
                for entropy in [
                    Entropy::Huffman { optimized: true },
                    Entropy::Arithmetic { conditioning: None },
                ] {
                    for interleaved in [true, false] {
                        let mut spec = file(
                            &mut numbers,
                            size,
                            components.clone(),
                            precision,
                            Process::Sequential { interleaved },
                            entropy,
                        );
                        spec.restart_interval = [0, 1, 7][usize::try_from(numbers.below(3)).expect("small")];
                        let image = round_trip(&spec);
                        assert!(!image.progressive() && !image.lossless());
                        assert_eq!(image.arithmetic(), matches!(entropy, Entropy::Arithmetic { .. }));
                    }
                }
            }
        }
    }
}

#[test]
fn progressive_files_read_back_by_every_script() {
    let mut numbers = Numbers(2);
    for components in layouts() {
        let count = components.len();
        for size in SIZES {
            for precision in [8, 12] {
                for entropy in [
                    Entropy::Huffman { optimized: true },
                    Entropy::Arithmetic { conditioning: None },
                ] {
                    let mut spec = file(
                        &mut numbers,
                        size,
                        components.clone(),
                        precision,
                        Process::Progressive(simple_progression(count)),
                        entropy,
                    );
                    spec.restart_interval = [0, 1, 5][usize::try_from(numbers.below(3)).expect("small")];
                    let image = round_trip(&spec);
                    assert!(image.progressive());
                }
            }
        }
    }
}

/// Arithmetic coding conditioned by a DAC segment (T.81 B.2.4.3, F.1.4.4): bounds L
/// and U of the DC model from 0 to 15, and Kx of the AC model from 1 to 63, each
/// table destination its own, in the sequential and the progressive process.
#[test]
fn arithmetic_files_read_back_however_they_are_conditioned() {
    let mut numbers = Numbers(7);
    let mut small = |bound: u64| u8::try_from(numbers.below(bound)).expect("small");
    let mut conditionings = vec![
        Conditioning {
            dc: [(0, 0); 4],
            ac: [1; 4],
        },
        Conditioning {
            dc: [(15, 15); 4],
            ac: [63; 4],
        },
    ];
    for _ in 0..6 {
        let mut conditioning = Conditioning::default();
        for (dc, ac) in conditioning.dc.iter_mut().zip(&mut conditioning.ac) {
            let low = small(16);
            *dc = (low, low + small(u64::from(16 - low)));
            *ac = 1 + small(63);
        }
        conditionings.push(conditioning);
    }
    let mut numbers = Numbers(8);
    for conditioning in conditionings {
        let entropy = Entropy::Arithmetic {
            conditioning: Some(conditioning),
        };
        for components in layouts() {
            let count = components.len();
            for precision in [8, 12] {
                for process in [
                    Process::Sequential { interleaved: true },
                    Process::Progressive(simple_progression(count)),
                ] {
                    let mut spec = file(&mut numbers, (40, 30), components.clone(), precision, process, entropy);
                    spec.restart_interval = [0, 3][usize::try_from(numbers.below(2)).expect("small")];
                    assert!(round_trip(&spec).arithmetic(), "{conditioning:?}");
                }
            }
        }
    }
}

/// The fewest MCUs that are whole lines in every scan of a lossless file, which its
/// restart interval is a multiple of (T.81 H.1.2.1): a line of a scan of one
/// component is its samples across, one to an MCU, and a line of an interleaved scan
/// is `ceil(X / Hmax)` MCUs (T.81 A.2.3).
fn lossless_line(spec: &File) -> u16 {
    let h_max = spec
        .components
        .iter()
        .map(|component| component.h)
        .max()
        .expect("a component");
    let width = u32::from(spec.width);
    let line = testing::scans(spec)
        .iter()
        .map(|scan| match scan.components.as_slice() {
            [one] => (width * u32::from(spec.components[*one].h)).div_ceil(u32::from(h_max)),
            _ => width.div_ceil(u32::from(h_max)),
        })
        .fold(1, |line, mcus| {
            let (mut a, mut b) = (line, mcus);
            while b != 0 {
                (a, b) = (b, a % b);
            }
            line / a * mcus
        });
    u16::try_from(line).expect("a restart interval")
}

#[test]
fn lossless_files_read_back_with_every_predictor() {
    let mut numbers = Numbers(3);
    for components in [
        vec![component(1, 1, 1, 0)],
        vec![component(1, 1, 1, 0), component(2, 1, 1, 0), component(3, 1, 1, 0)],
        vec![component(1, 2, 2, 0), component(2, 1, 1, 0), component(3, 1, 1, 0)],
    ] {
        for predictor in 1..=7 {
            for precision in [2, 8, 12, 16] {
                let point_transform = u8::try_from(numbers.below(u64::from(precision.min(5)))).expect("small");
                for interleaved in [true, false] {
                    let mut spec = file(
                        &mut numbers,
                        (19, 13),
                        components.clone(),
                        precision,
                        Process::Lossless {
                            predictor,
                            point_transform,
                            interleaved,
                        },
                        Entropy::Huffman { optimized: true },
                    );
                    spec.restart_interval = if numbers.below(2) == 0 { 0 } else { lossless_line(&spec) };
                    let image = round_trip(&spec);
                    assert!(image.lossless());
                    for read in image.components() {
                        assert_eq!(read.point_transform(), point_transform);
                        assert_eq!(read.quant_table(), None);
                        assert_eq!(read.coefficients(), None);
                    }
                }
            }
        }
    }
}

#[test]
fn colour_spaces_follow_the_markers() {
    let mut numbers = Numbers(4);
    let three = vec![component(1, 1, 1, 0), component(2, 1, 1, 1), component(3, 1, 1, 1)];
    let process = Process::Sequential { interleaved: true };
    let entropy = Entropy::Huffman { optimized: true };
    let mut spec = file(&mut numbers, (16, 16), three.clone(), 8, process.clone(), entropy);
    let image = round_trip(&spec);
    assert_eq!(
        (image.color_space(), image.adobe_transform()),
        (ColorSpace::YCbCr, None)
    );
    spec.adobe_transform = Some(0);
    let image = round_trip(&spec);
    assert_eq!(
        (image.color_space(), image.adobe_transform()),
        (ColorSpace::Rgb, Some(0))
    );
    spec.jfif = true;
    assert_eq!(round_trip(&spec).color_space(), ColorSpace::YCbCr);
    let rgb = b"RGB".iter().map(|&id| component(id, 1, 1, 0)).collect();
    let spec = file(&mut numbers, (16, 16), rgb, 8, process.clone(), entropy);
    assert_eq!(round_trip(&spec).color_space(), ColorSpace::Rgb);
    let four: Vec<Component> = (1..=4).map(|id| component(id, 1, 1, 0)).collect();
    let mut spec = file(&mut numbers, (16, 16), four, 8, process.clone(), entropy);
    assert_eq!(round_trip(&spec).color_space(), ColorSpace::Cmyk);
    spec.adobe_transform = Some(2);
    let image = round_trip(&spec);
    assert_eq!(
        (image.color_space(), image.adobe_transform()),
        (ColorSpace::Ycck, Some(2))
    );
    let many: Vec<Component> = (1..=6).map(|id| component(id, 1, 1, 0)).collect();
    let spec = file(
        &mut numbers,
        (9, 9),
        many,
        8,
        Process::Sequential { interleaved: false },
        entropy,
    );
    assert_eq!(round_trip(&spec).color_space(), ColorSpace::Other);
}

#[test]
fn the_metadata_is_read() {
    let mut numbers = Numbers(5);
    let mut spec = file(
        &mut numbers,
        (24, 16),
        vec![component(1, 1, 1, 0)],
        8,
        Process::Sequential { interleaved: true },
        Entropy::Huffman { optimized: false },
    );
    // An EXIF APP1 marker that says 6, big-endian.
    spec.app1 = b"Exif\0\0MM\0\x2A\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0".to_vec();
    // A profile of more than one APP2 marker.
    spec.icc_profile = (0..150_000)
        .map(|index| u8::try_from(index % 251).expect("a byte"))
        .collect();
    let image = round_trip(&spec);
    assert_eq!(image.exif_orientation(), 6);
    assert_eq!(image.icc_profile(), Some(spec.icc_profile.as_slice()));
}

fn grey(numbers: &mut Numbers, restart_interval: u16) -> (File, Vec<u8>) {
    let mut spec = file(
        numbers,
        (64, 48),
        vec![component(1, 1, 1, 0)],
        8,
        Process::Sequential { interleaved: true },
        Entropy::Huffman { optimized: false },
    );
    spec.restart_interval = restart_interval;
    let bytes = testing::write(&spec).expect("a file");
    (spec, bytes)
}

/// Where the first byte of entropy-coded data begins, after the first SOS segment.
fn data_start(bytes: &[u8]) -> usize {
    let sos = bytes
        .windows(2)
        .position(|pair| pair == [0xFF, 0xDA])
        .expect("an SOS marker");
    sos + 2 + usize::from(u16::from_be_bytes([bytes[sos + 2], bytes[sos + 3]]))
}

#[test]
fn a_file_cut_short_keeps_what_comes_before_the_cut() {
    let mut numbers = Numbers(6);
    let (spec, bytes) = grey(&mut numbers, 0);
    let start = data_start(&bytes);
    let cut = &bytes[..start + (bytes.len() - start) / 2];
    let image = Image::read(cut, &Options::default()).expect("a file cut short reads");
    assert!(image.warnings() > 0);
    assert!(image.warning().contains("ends"), "{}", image.warning());
    let Data::Coefficients(coefficients) = &spec.data else {
        panic!("coefficients")
    };
    let read = image
        .component(0)
        .and_then(|component| component.coefficients())
        .expect("coefficients");
    // The first blocks are those written; past the damaged MCU, zeros.
    assert_eq!(&read[..64 * 4], &coefficients[0][..64 * 4]);
    assert!(read[read.len() - 64..].iter().all(|&value| value == 0));
    let strict = Options {
        warnings_are_errors: true,
        ..Options::default()
    };
    assert_eq!(Image::read(cut, &strict).expect_err("strict").kind(), ErrorKind::Decode);
    // Cut within the headers, before any scan: nothing to read.
    assert_eq!(
        Image::read(&bytes[..20], &Options::default())
            .expect_err("no scan")
            .kind(),
        ErrorKind::Decode
    );
}

#[test]
fn a_lost_restart_interval_is_left_out_and_the_rest_read() {
    let mut numbers = Numbers(7);
    let (spec, bytes) = grey(&mut numbers, 8);
    let Data::Coefficients(coefficients) = &spec.data else {
        panic!("coefficients")
    };
    // The second interval's data lies between RST0 and RST1; taking it out with
    // RST0 leaves RST1 where RST0 should stand: one interval lost.
    let start = data_start(&bytes);
    let markers: Vec<usize> = (start..bytes.len() - 1)
        .filter(|&at| bytes[at] == 0xFF && (0xD0..=0xD7).contains(&bytes[at + 1]))
        .collect();
    let damaged = [&bytes[..markers[0]], &bytes[markers[1]..]].concat();
    let image = Image::read(&damaged, &Options::default()).expect("the file reads");
    assert_eq!(image.warnings(), 1, "{}", image.warning());
    assert!(image.warning().contains("RST1"), "{}", image.warning());
    let read = image
        .component(0)
        .and_then(|component| component.coefficients())
        .expect("coefficients");
    // 8 blocks to an interval: the first interval as written, the second zeros, the
    // rest as written.
    assert_eq!(&read[..8 * 64], &coefficients[0][..8 * 64]);
    assert!(read[8 * 64..16 * 64].iter().all(|&value| value == 0));
    assert_eq!(&read[16 * 64..], &coefficients[0][16 * 64..]);
}

#[test]
fn bytes_between_segments_are_skipped_with_a_warning() {
    let mut numbers = Numbers(8);
    let (_, bytes) = grey(&mut numbers, 0);
    let sos = bytes
        .windows(2)
        .position(|pair| pair == [0xFF, 0xDA])
        .expect("an SOS marker");
    let damaged = [&bytes[..sos], b"junk", &bytes[sos..]].concat();
    let image = Image::read(&damaged, &Options::default()).expect("the file reads");
    assert_eq!(image.warnings(), 1);
    assert_eq!(
        Image::read(&bytes, &Options::default()).expect("the file").components(),
        image.components()
    );
}

#[test]
fn a_table_is_the_one_of_the_slot_when_the_first_scan_begins() {
    let mut numbers = Numbers(9);
    let mut spec = file(
        &mut numbers,
        (16, 16),
        vec![component(1, 1, 1, 0), component(2, 1, 1, 0), component(3, 1, 1, 0)],
        8,
        Process::Sequential { interleaved: false },
        Entropy::Huffman { optimized: true },
    );
    // Slot 0 holds another table from the second scan on.
    let mut segment = vec![0xFF, 0xDB, 0x00, 0x43, 0x00];
    segment.extend(std::iter::repeat_n(7u8, 64));
    spec.before_scan = vec![(1, segment)];
    let bytes = testing::write(&spec).expect("a file");
    let image = Image::read(&bytes, &Options::default()).expect("the file reads");
    assert_eq!(
        image.component(0).and_then(|c| c.quant_table()),
        spec.quant_tables[0].as_ref()
    );
    for index in [1, 2] {
        assert_eq!(image.component(index).and_then(|c| c.quant_table()), Some(&[7; 64]));
    }
}

#[test]
fn a_file_without_huffman_tables_takes_the_typical_ones() {
    let mut numbers = Numbers(10);
    let (spec, bytes) = grey(&mut numbers, 0);
    // Take every DHT segment out, as motion JPEG does.
    let mut stripped = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        if bytes[at] == 0xFF && bytes.get(at + 1) == Some(&0xC4) {
            let length = usize::from(u16::from_be_bytes([bytes[at + 2], bytes[at + 3]]));
            at += 2 + length;
            continue;
        }
        stripped.push(bytes[at]);
        at += 1;
    }
    assert!(stripped.len() < bytes.len());
    let image = Image::read(&stripped, &Options::default()).expect("the file reads");
    let Data::Coefficients(coefficients) = &spec.data else {
        panic!("coefficients")
    };
    assert_eq!(
        image.component(0).and_then(|c| c.coefficients()),
        Some(coefficients[0].as_slice())
    );
}

#[test]
fn what_is_not_read_is_refused() {
    let mut numbers = Numbers(11);
    let (_, bytes) = grey(&mut numbers, 0);
    let read = |data: &[u8]| Image::read(data, &Options::default()).expect_err("refused").kind();
    assert_eq!(read(b""), ErrorKind::Decode);
    assert_eq!(read(b"not a JPEG file"), ErrorKind::Decode);
    let sof = bytes
        .windows(2)
        .position(|pair| pair[0] == 0xFF && (0xC0..=0xC1).contains(&pair[1]))
        .expect("an SOF");
    let with = |marker: u8, precision: u8, lines: Option<u16>| {
        let mut changed = bytes.clone();
        changed[sof + 1] = marker;
        changed[sof + 4] = precision;
        if let Some(lines) = lines {
            changed[sof + 5..sof + 7].copy_from_slice(&lines.to_be_bytes());
        }
        changed
    };
    assert_eq!(read(&with(0xC5, 8, None)), ErrorKind::Unsupported, "hierarchical");
    assert_eq!(
        read(&with(0xCB, 8, None)),
        ErrorKind::Unsupported,
        "lossless arithmetic"
    );
    assert_eq!(read(&with(0xF7, 8, None)), ErrorKind::Unsupported, "JPEG-LS");
    assert_eq!(read(&with(0xC1, 16, None)), ErrorKind::Unsupported, "16-bit DCT");
    assert_eq!(read(&with(0xC0, 8, Some(0))), ErrorKind::Unsupported, "DNL");
    let twice = [&bytes[..2], &bytes[..]].concat();
    assert_eq!(read(&twice), ErrorKind::Decode, "a second SOI");
}

#[test]
fn the_limits_are_kept() {
    let mut numbers = Numbers(12);
    let (_, bytes) = grey(&mut numbers, 0);
    let limited = |max_pixels: u64, max_scans: u32| Options {
        max_pixels,
        max_scans,
        warnings_are_errors: false,
    };
    assert_eq!(
        Image::read(&bytes, &limited(64 * 48 - 1, 0))
            .expect_err("too large")
            .kind(),
        ErrorKind::Limit
    );
    assert!(Image::read(&bytes, &limited(64 * 48, 0)).is_ok());
    let spec = file(
        &mut numbers,
        (40, 30),
        vec![component(1, 2, 2, 0), component(2, 1, 1, 1), component(3, 1, 1, 1)],
        8,
        Process::Progressive(simple_progression(3)),
        Entropy::Huffman { optimized: true },
    );
    let progressive = testing::write(&spec).expect("a file");
    assert_eq!(
        Image::read(&progressive, &limited(0, 9))
            .expect_err("too many scans")
            .kind(),
        ErrorKind::Limit
    );
    assert!(Image::read(&progressive, &limited(0, 10)).is_ok());
}

#[test]
fn any_bytes_give_an_image_or_an_error() {
    let mut numbers = Numbers(13);
    let (_, bytes) = grey(&mut numbers, 4);
    let options = Options {
        max_pixels: 1 << 16,
        max_scans: 16,
        warnings_are_errors: false,
    };
    for _ in 0..2000 {
        let mut damaged = bytes.clone();
        for _ in 0..=numbers.below(8) {
            let at = usize::try_from(numbers.below(u64::try_from(damaged.len()).expect("small"))).expect("small");
            damaged[at] = u8::try_from(numbers.below(256)).expect("a byte");
        }
        let end = usize::try_from(numbers.below(u64::try_from(damaged.len()).expect("small"))).expect("small") + 1;
        let _ = Image::read(&damaged[..end], &options);
    }
    for _ in 0..2000 {
        let length = usize::try_from(numbers.below(300)).expect("small");
        let mut random: Vec<u8> = (0..length)
            .map(|_| u8::try_from(numbers.below(256)).expect("a byte"))
            .collect();
        if random.len() >= 2 {
            random[..2].copy_from_slice(&[0xFF, 0xD8]);
        }
        let _ = Image::read(&random, &options);
    }
}
