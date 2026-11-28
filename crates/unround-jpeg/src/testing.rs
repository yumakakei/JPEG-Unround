// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! JPEG files written from chosen quantized DCT coefficients, or, in the lossless process, from chosen samples,
//! for the tests of this crate's reader and of the crates that read files with it (the feature `testing`). A test
//! describes a file as a [`File`], writes it with [`write()`], reads the bytes back with the reader and checks that
//! the reader returns what went in, which [`decoded`] states.
//!
//! The writer covers the processes of ITU-T T.81 (ISO/IEC 10918-1) but the hierarchical ones and lossless coding
//! with arithmetic coding (SOF11):
//!
//! - sequential DCT of 8 or 12 bits, Huffman-coded (SOF0 where the file is a baseline one, SOF1 otherwise) or
//!   arithmetic-coded (SOF9);
//! - progressive DCT of 8 or 12 bits, Huffman-coded (SOF2) or arithmetic-coded (SOF10), from any scan script
//!   that T.81 G.1.1.1.1 allows, or, through [`write_unchecked`], from scripts that break its rules of progression;
//! - lossless of 2 to 16 bits, Huffman-coded (SOF3), with any of the predictors 1 to 7 and any point transform.
//!
//! A frame has 1 to 255 components (1 to 4 in the progressive process), each with sampling factors of 1 to 4.
//!
//! # Coefficients and samples
//!
//! [`Data`] holds one vector per component of the frame, in the frame's order. A component of a frame of X by Y
//! samples whose largest sampling factors are Hmax and Vmax has `xi = ceil(X Hi / Hmax)` by `yi = ceil(Y Vi /
//! Vmax)` samples (T.81 A.1.1), as [`samples`] says. Its coefficients are those of the `ceil(xi / 8)` by
//! `ceil(yi / 8)` blocks that cover them ([`blocks`]), block rows from the top and blocks from the left, 64 to a
//! block in natural order: index `8 v + u` holds the coefficient of vertical frequency v and horizontal frequency
//! u, index 0 the DC coefficient. Its samples are its `xi yi` values in raster order, each as a decoder outputs
//! it, with the point transform undone (shifted left by Pt).
//!
//! The dummy blocks that complete the MCUs of an interleaved scan (T.81 A.2.4) are not part of [`Data`]: the
//! writer gives each the DC coefficient of the block of its component coded just before it, so that its DC
//! difference is zero, and AC coefficients of zero. The dummy samples that complete the MCUs of an interleaved
//! lossless scan repeat the nearest sample of their component: the last of their line, or of the last line.
//!
//! # The file
//!
//! [`write()`] puts the segments in this order: SOI; APP0 `JFIF` ([`File::jfif`]); APP14 `Adobe`
//! ([`File::adobe_transform`]); APP1 ([`File::app1`]); the APP2 `ICC_PROFILE` chunks ([`File::icc_profile`]);
//! the segments of [`File::before_frame`]; one DQT segment with the quantization tables the components use, in the
//! DCT processes; the frame header; one DHT segment with the typical Huffman tables, or one DAC segment with the
//! arithmetic conditioning, where they apply; DRI where there are restarts; then, for each scan, one DHT segment
//! with its own Huffman tables where they are optimized, the segments of [`File::before_scan`] for it, its header
//! and its entropy-coded data; EOI.
//!
//! The frame header is SOF0 where the file is a baseline one: 8-bit, sequential, Huffman-coded, with its
//! quantization tables in 8 bits and no Huffman table destination above 1. The DQT segment holds a table in 8 bits
//! where the precision is 8 and every entry fits, and in 16 bits otherwise.
//!
//! A component's Huffman tables, or arithmetic conditioning, are those of the destination equal to its index in
//! the frame modulo 4; but with the typical Huffman tables of T.81 K.3 the first component uses destination 0,
//! which holds the luminance tables, and the others destination 1, which holds the chrominance tables. A scan
//! header names destination 0 for a table its scan does not use.
//!
//! Where the sequential or the lossless process asks for interleaved scans, the writer gathers the components, in
//! frame order, into as few scans as T.81 B.2.3 lets it: a scan takes the next component as long as it then holds
//! at most 4 components and MCUs of at most 10 data units; a component that cannot join the scan before starts the
//! next one, and a scan of one component is a non-interleaved one. [`scans`] lists the scans that result.

mod arithmetic;
mod check;
mod dct;
mod huffman;
mod layout;
mod lossless;
mod segments;
mod writer;

use check::Rules;

/// A component of the frame: its identifier, its sampling factors and its quantization table (T.81 B.2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Component {
    /// The component identifier Ci, distinct from those of the other components.
    pub id: u8,
    /// The horizontal sampling factor Hi, 1 to 4.
    pub h: u8,
    /// The vertical sampling factor Vi, 1 to 4.
    pub v: u8,
    /// The quantization table destination Tqi, 0 to 3, whose table is in [`File::quant_tables`]; 0 in the
    /// lossless process, which quantizes nothing.
    pub quant_slot: u8,
}

/// What the scans code: one vector per component of the frame, in the frame's order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Data {
    /// The quantized DCT coefficients of each component, in the DCT processes: its blocks in raster order, 64
    /// coefficients each in natural order (index `8 v + u`), without the dummy blocks that complete MCUs.
    Coefficients(Vec<Vec<i16>>),
    /// The samples of each component, in the lossless process: `xi yi` of them in raster order, each as a
    /// decoder outputs it, a multiple of 2^Pt below 2^P.
    Samples(Vec<Vec<u16>>),
}

/// The entropy coding of every scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Entropy {
    /// Huffman coding (T.81 F.1.2, G.1.2, H.1.2.2).
    Huffman {
        /// Whether each scan gets tables of its own, made from the frequencies of its symbols (T.81 K.2), in a
        /// DHT segment just before it; otherwise the typical tables of T.81 K.3 serve every scan, which only the
        /// DCT processes of 8 bits allow. With them an EOB run in a progressive AC scan covers one block, the
        /// one run K.3 has a code for.
        optimized: bool,
    },
    /// Arithmetic coding (T.81 Annex D, F.1.4, G.1.3).
    Arithmetic {
        /// The conditioning of the statistical models, written in a DAC segment; without it, the defaults of
        /// T.81 F.1.4.4: L = 0 and U = 1 for DC, Kx = 5 for AC.
        conditioning: Option<Conditioning>,
    },
}

/// The conditioning of arithmetic coding for each table destination (T.81 B.2.4.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Conditioning {
    /// The bounds (L, U) of the DC statistical model, `0 <= L <= U <= 15`, by DC destination.
    pub dc: [(u8, u8); 4],
    /// The value Kx of the AC statistical model, 1 to 63, by AC destination.
    pub ac: [u8; 4],
}

impl Default for Conditioning {
    /// The conditioning that applies without a DAC segment: L = 0 and U = 1, Kx = 5.
    fn default() -> Self {
        Self {
            dc: [(0, 1); 4],
            ac: [5; 4],
        }
    }
}

/// A scan of a progressive scan script (T.81 B.2.3, G.1.1.1.1).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Scan {
    /// The components the scan codes, as indices into [`File::components`], in the order of their MCUs.
    pub components: Vec<usize>,
    /// The start of the spectral selection Ss: 0 for the DC coefficient, 1 to 63 for a band of AC coefficients;
    /// in the lossless process, the predictor.
    pub ss: u8,
    /// The end of the spectral selection Se.
    pub se: u8,
    /// The bit position Ah the scan refines from, 0 for the first scan of its coefficients.
    pub ah: u8,
    /// The bit position Al (the point transform) the scan codes down to.
    pub al: u8,
}

/// The coding process and the structure of its scans.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Process {
    /// Sequential DCT (T.81 F.1): every component in one scan, or in as few interleaved scans as T.81 B.2.3
    /// allows, or each component in a scan of its own.
    Sequential {
        /// Whether the components share interleaved scans.
        interleaved: bool,
    },
    /// Progressive DCT (T.81 G.1), with this scan script.
    Progressive(Vec<Scan>),
    /// Lossless (T.81 H.1).
    Lossless {
        /// The predictor, 1 to 7 (T.81 Table H.1).
        predictor: u8,
        /// The point transform Pt, below the precision.
        point_transform: u8,
        /// Whether the components share interleaved scans, as in [`Process::Sequential`].
        interleaved: bool,
    },
}

/// A JPEG file to write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct File {
    /// The number of samples per line X, 1 or more.
    pub width: u16,
    /// The number of lines Y, 1 or more.
    pub height: u16,
    /// The sample precision P: 8 or 12 in the DCT processes, 2 to 16 in the lossless one.
    pub precision: u8,
    /// The components of the frame.
    pub components: Vec<Component>,
    /// The quantization tables by destination, each in natural order, its entries 1 or more. DQT holds those the
    /// components use: in 8 bits where the precision is 8 and every entry fits, in 16 bits otherwise. A table with
    /// an entry above 255 at 8-bit precision is thus written in 16 bits, as libjpeg writes it, although T.81
    /// B.2.4.1 has 8-bit precision use 8-bit tables; such a file is not a baseline one (SOF1).
    pub quant_tables: [Option<[u16; 64]>; 4],
    /// The coefficients or the samples.
    pub data: Data,
    /// The coding process.
    pub process: Process,
    /// The entropy coding.
    pub entropy: Entropy,
    /// The number of MCUs of a restart interval, written in a DRI segment; 0 for no restarts. In the lossless
    /// process, a multiple of the MCUs of a line of every scan, as T.81 H.1.2.1 restarts prediction at a line.
    pub restart_interval: u16,
    /// Whether an APP0 segment `JFIF` (version 1.02, no density, no thumbnail) follows SOI.
    pub jfif: bool,
    /// The transform flag of an APP14 segment `Adobe`, where there is one.
    pub adobe_transform: Option<u8>,
    /// An ICC profile, in APP2 segments `ICC_PROFILE` of at most 65519 bytes of it each, numbered 1 to N of N;
    /// none where it is empty.
    pub icc_profile: Vec<u8>,
    /// The payload of an APP1 segment (an EXIF one, for one); none where it is empty.
    pub app1: Vec<u8>,
    /// Segments written as they are, markers included, after the `APPn` segments and before the tables and the
    /// frame header.
    pub before_frame: Vec<Vec<u8>>,
    /// Segments written as they are right before the header of the scan of the index they come with, the first
    /// scan being 0, after the tables written for that scan. The writer does not read them: a table or a DRI
    /// segment here changes how a decoder reads the scans, not how the writer codes them.
    pub before_scan: Vec<(usize, Vec<u8>)>,
}

impl Default for File {
    /// A grey file of one sample: 8-bit sequential DCT, Huffman-coded with the typical tables, whose one block is
    /// zero and quantized with a table of ones.
    fn default() -> Self {
        Self {
            width: 1,
            height: 1,
            precision: 8,
            components: vec![Component {
                id: 1,
                h: 1,
                v: 1,
                quant_slot: 0,
            }],
            quant_tables: [Some([1; 64]), None, None, None],
            data: Data::Coefficients(vec![vec![0; 64]]),
            process: Process::Sequential { interleaved: false },
            entropy: Entropy::Huffman { optimized: false },
            restart_interval: 0,
            jfif: false,
            adobe_transform: None,
            icc_profile: Vec::new(),
            app1: Vec::new(),
            before_frame: Vec::new(),
            before_scan: Vec::new(),
        }
    }
}

/// The bytes of the JPEG file that `file` describes.
///
/// # Errors
///
/// A message that says what is wrong where `file` breaks a rule of T.81 or asks for what the writer does not
/// write: a process, precision, number of components or sampling factor out of range, a component that names a
/// missing quantization table, data whose shape does not follow the frame's, a coefficient beyond what its
/// precision's coding carries (an AC coefficient beyond ±1023 in 8 bits or ±16383 in 12 bits, a DC difference
/// beyond ±2047 or ±32767), a sample beyond its precision or not a multiple of 2^Pt, a progressive scan script
/// that T.81 G.1.1.1.1 does not allow, typical Huffman tables where they do not apply, lossless arithmetic coding,
/// a lossless restart interval that is not whole lines of MCUs, or a segment too long for its length field.
pub fn write(file: &File) -> Result<Vec<u8>, String> {
    writer::write(file, Rules::Strict)
}

/// The bytes of the JPEG file that `file` describes, its progressive scan script written without the rules of
/// progression of T.81 G.1.1.1.1, for tests of how a reader copes with a script that breaks them: an AC scan
/// before the first DC scan of its component, a first scan of coefficients that already had one, a refinement
/// whose Ah is not the Al the scans before left its coefficients at, components in another order than the
/// frame's. Each scan is coded as its header says: a refinement takes a coefficient to have been nonzero before it
/// where its magnitude is at least 2^Ah. Ah and Al may be as large as their 4 bits allow.
///
/// # Errors
///
/// As [`write()`], but for the rules above. What cannot be coded at all is still refused: a scan of no component,
/// of more than 4, or of one twice; a DC scan whose Se is not 0, or whose MCUs would hold more than 10 blocks; an
/// AC scan of more than one component, or whose band is not within 1 to 63; a refinement whose Al is not Ah - 1.
pub fn write_unchecked(file: &File) -> Result<Vec<u8>, String> {
    writer::write(file, Rules::Lenient)
}

/// The coefficients or samples a decoder reconstructs from [`write()`]'s bytes: [`File::data`] itself, but for a
/// progressive scan script that leaves bits untransmitted, after which a coefficient holds what the last scan
/// that coded it left: its magnitude's bits below that scan's Al cleared, for an AC coefficient, or the bits below
/// Al of its two's complement, for a DC one (T.81 A.4, G.1.2), and zero where no scan coded it.
///
/// # Errors
///
/// As [`write()`].
pub fn decoded(file: &File) -> Result<Data, String> {
    write(file)?;
    Ok(match (&file.process, &file.data) {
        (Process::Progressive(script), Data::Coefficients(coefficients)) => {
            Data::Coefficients(dct::transmitted(coefficients, script))
        }
        (_, data) => data.clone(),
    })
}

/// The number of blocks across and down each component, in the frame's order: `ceil(xi / 8)` by `ceil(yi / 8)`,
/// the blocks [`Data::Coefficients`] holds (T.81 A.1.1, A.2.2). The dimensions are computed as they stand, even
/// where `file` is not one that [`write()`] accepts.
#[must_use]
pub fn blocks(file: &File) -> Vec<(usize, usize)> {
    let geometry = layout::Geometry::new(file, 8);
    geometry
        .components
        .iter()
        .map(|extent| (extent.across, extent.down))
        .collect()
}

/// The number of samples across and down each component, in the frame's order: xi by yi, the samples
/// [`Data::Samples`] holds (T.81 A.1.1). The dimensions are computed as they stand, even where `file` is not one
/// that [`write()`] accepts.
#[must_use]
pub fn samples(file: &File) -> Vec<(usize, usize)> {
    let geometry = layout::Geometry::new(file, 1);
    geometry
        .components
        .iter()
        .map(|extent| (extent.width, extent.height))
        .collect()
}

/// The scans [`write()`] writes, in order, the first being scan 0 of [`File::before_scan`]: the script of a
/// progressive file; for the sequential and the lossless processes, one scan for each group of interleaved
/// components (see the crate's documentation) or for each component, with Ss = 0, Se = 63 and Ah = Al = 0 in the
/// sequential process, and Ss = the predictor, Se = Ah = 0 and Al = Pt in the lossless one.
#[must_use]
pub fn scans(file: &File) -> Vec<Scan> {
    layout::scans(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grey(width: u16, height: u16) -> File {
        let mut file = File {
            width,
            height,
            ..File::default()
        };
        let (across, down) = blocks(&file)[0];
        file.data = Data::Coefficients(vec![vec![0; across * down * 64]]);
        file
    }

    #[test]
    fn the_default_file_is_written() {
        let bytes = write(&File::default()).unwrap();
        assert_eq!(bytes[..4], [0xFF, 0xD8, 0xFF, 0xDB]);
        assert_eq!(bytes[bytes.len() - 2..], [0xFF, 0xD9]);
        assert_eq!(decoded(&File::default()).unwrap(), File::default().data);
    }

    #[test]
    fn dimensions_follow_a_1_1() {
        // The example of T.81 A.1.1: X = 512, Y = 512, sampling factors 4 x 1, 2 x 2 and 1 x 1.
        let factors = [(4, 1), (2, 2), (1, 1)];
        let file = File {
            width: 512,
            height: 512,
            components: (1..)
                .zip(factors)
                .map(|(id, (h, v))| Component {
                    id,
                    h,
                    v,
                    quant_slot: 0,
                })
                .collect(),
            ..File::default()
        };
        assert_eq!(samples(&file), [(512, 256), (256, 512), (128, 256)]);
        assert_eq!(blocks(&file), [(64, 32), (32, 64), (16, 32)]);
    }

    #[test]
    fn the_sequential_process_gathers_interleaved_components() {
        let factors = [
            (4, 4),
            (1, 1),
            (1, 1),
            (2, 2),
            (2, 2),
            (3, 2),
            (1, 1),
            (1, 1),
            (1, 1),
            (1, 1),
        ];
        let file = File {
            components: (1..)
                .zip(factors)
                .map(|(id, (h, v))| Component {
                    id,
                    h,
                    v,
                    quant_slot: 0,
                })
                .collect(),
            process: Process::Sequential { interleaved: true },
            ..File::default()
        };
        let groups: Vec<Vec<usize>> = scans(&file).into_iter().map(|scan| scan.components).collect();
        // 16 units alone; 1 + 1 + 4 + 4 = 10; 6 + 1 + 1 + 1 = 9 in four components; the last one alone.
        assert_eq!(groups, [vec![0], vec![1, 2, 3, 4], vec![5, 6, 7, 8], vec![9]]);
    }

    #[test]
    fn write_refuses_what_t81_does_not_allow() {
        let mut file = grey(9, 9);
        file.components[0].h = 5;
        assert!(write(&file).unwrap_err().contains("sampling"));

        let mut file = grey(9, 9);
        file.precision = 12;
        assert!(write(&file).unwrap_err().contains("typical"));

        let mut file = grey(9, 9);
        file.quant_tables[0] = None;
        assert!(write(&file).unwrap_err().contains("quantization table"));

        let mut file = grey(8, 8);
        file.data = Data::Coefficients(vec![vec![0; 63]]);
        assert!(write(&file).unwrap_err().contains("coefficients"));

        let mut file = grey(8, 8);
        if let Data::Coefficients(coefficients) = &mut file.data {
            coefficients[0][9] = 1024;
        }
        assert!(write(&file).unwrap_err().contains("1024"));

        let mut file = grey(16, 8);
        if let Data::Coefficients(coefficients) = &mut file.data {
            coefficients[0][0] = -1024;
            coefficients[0][64] = 1024;
        }
        assert!(write(&file).unwrap_err().contains("2048"));
        file.restart_interval = 1;
        assert!(write(&file).is_ok());
    }

    #[test]
    fn write_refuses_scripts_t81_does_not_allow() {
        let scan = |components: Vec<usize>, ss, se, ah, al| Scan {
            components,
            ss,
            se,
            ah,
            al,
        };
        let mut file = grey(16, 16);
        file.entropy = Entropy::Huffman { optimized: true };
        let refused = [
            vec![scan(vec![0], 1, 63, 0, 0)],
            vec![scan(vec![0], 0, 0, 0, 1), scan(vec![0], 0, 0, 0, 0)],
            vec![scan(vec![0], 0, 0, 0, 2), scan(vec![0], 0, 0, 1, 0)],
            vec![scan(vec![0], 0, 0, 0, 0), scan(vec![0], 1, 63, 1, 0)],
            vec![scan(vec![0], 0, 5, 0, 0)],
            vec![scan(vec![0], 0, 0, 0, 0), scan(vec![0], 9, 8, 0, 0)],
            vec![scan(vec![0], 0, 0, 0, 14)],
        ];
        for script in refused {
            file.process = Process::Progressive(script.clone());
            assert!(write(&file).is_err(), "{script:?}");
        }
        for script in [
            vec![scan(vec![0], 1, 63, 0, 0)],
            vec![scan(vec![0], 0, 0, 0, 1), scan(vec![0], 0, 0, 0, 0)],
            vec![scan(vec![0], 0, 0, 0, 0), scan(vec![0], 1, 63, 1, 0)],
            vec![scan(vec![0], 0, 0, 0, 15), scan(vec![0], 0, 0, 15, 14)],
        ] {
            file.process = Process::Progressive(script.clone());
            assert!(write_unchecked(&file).is_ok(), "{script:?}");
        }
        for script in [vec![scan(vec![0], 0, 5, 0, 0)], vec![scan(vec![0], 0, 0, 2, 0)]] {
            file.process = Process::Progressive(script.clone());
            assert!(write_unchecked(&file).is_err(), "{script:?}");
        }
    }

    #[test]
    fn a_script_may_leave_bits_out() {
        let mut file = grey(8, 8);
        file.entropy = Entropy::Arithmetic { conditioning: None };
        let mut block = vec![0; 64];
        block[0] = -7;
        block[1] = -7;
        block[8] = 6;
        block[9] = 5;
        file.data = Data::Coefficients(vec![block]);
        file.process = Process::Progressive(vec![
            Scan {
                components: vec![0],
                ss: 0,
                se: 0,
                ah: 0,
                al: 2,
            },
            Scan {
                components: vec![0],
                ss: 1,
                se: 2,
                ah: 0,
                al: 1,
            },
        ]);
        let Data::Coefficients(decoded) = decoded(&file).unwrap() else {
            panic!("coefficients");
        };
        let mut expected = vec![0; 64];
        expected[0] = -8;
        expected[1] = -6;
        expected[8] = 6;
        assert_eq!(decoded, [expected]);
    }

    #[test]
    fn lossless_files_refuse_what_their_coding_cannot_carry() {
        let file = File {
            width: 4,
            height: 2,
            precision: 6,
            data: Data::Samples(vec![vec![4, 8, 12, 60, 0, 4, 8, 63]]),
            process: Process::Lossless {
                predictor: 7,
                point_transform: 2,
                interleaved: false,
            },
            entropy: Entropy::Huffman { optimized: true },
            ..File::default()
        };
        assert!(write(&file).unwrap_err().contains("63"));
        let mut fixed = file.clone();
        fixed.data = Data::Samples(vec![vec![4, 8, 12, 60, 0, 4, 8, 60]]);
        assert!(write(&fixed).is_ok());
        let mut restarted = fixed.clone();
        restarted.restart_interval = 3;
        assert!(write(&restarted).unwrap_err().contains("restart"));
        restarted.restart_interval = 8;
        assert!(write(&restarted).is_ok());
        let mut arithmetic = fixed;
        arithmetic.entropy = Entropy::Arithmetic { conditioning: None };
        assert!(write(&arithmetic).unwrap_err().contains("SOF11"));
    }
}
