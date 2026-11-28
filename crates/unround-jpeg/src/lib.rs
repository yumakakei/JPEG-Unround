// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! JPEG files read as JPEG-Unround reconstructs them: the quantized DCT
//! coefficients of each component and the table each was quantized with, or, in
//! the lossless process, each component's samples; with the sampling factors, the
//! colour space, the ICC profile and the EXIF orientation.
//!
//! [`Image::read`] reads every coding process of ITU-T T.81 but the hierarchical
//! ones: sequential DCT, baseline and extended, and progressive DCT, of 8 or 12
//! bits, Huffman- or arithmetic-coded; and lossless, Huffman-coded, of 2 to 16
//! bits. A frame has 1 to 255 components, each with sampling factors of 1 to 4.
//! Refused, as [`ErrorKind::Unsupported`]: the hierarchical processes, lossless
//! coding with arithmetic coding (SOF11, which no decoder or file is known to
//! check a reader against), a frame whose number of lines is left to a DNL marker,
//! and the markers T.81 reserves for extensions (JPEG-LS among them).
//!
//! Damaged data is read as far as it goes, and every place it does not is a
//! warning ([`Image::warnings`]), or an error where [`Options::warnings_are_errors`]
//! asks for one:
//!
//! - An MCU whose entropy-coded data cannot be decoded -- a code no table has, a
//!   value beyond what its precision allows, a run past the end of its band, or,
//!   in Huffman coding, more bits than its segment holds -- is left as the scans
//!   before left it (zero in its first scan), and so is the rest of its restart
//!   interval, or of its scan where there are no restarts.
//! - A restart marker other than the one expected is taken as the start of the
//!   interval of its number: the intervals between are left as they are. A scan
//!   that ends before its last interval leaves the rest as it is.
//! - Bytes between segments that are not a marker are skipped; a file that ends
//!   without an EOI marker ends there; an ICC profile whose APP2 markers do not
//!   fit together is left out.
//! - A progressive file whose scans do not follow T.81's rules of progression is
//!   read scan by scan as each says.
//!
//! What cannot be read at all -- a header that does not parse, a table a scan
//! needs that was never defined, a component with no scan -- is an error.
//! [`Options`] bounds what a file may make the reader do: its pixels, its
//! coefficients or samples, and its scans.
#![forbid(unsafe_code)]

mod arithmetic;
mod bits;
mod huffman;
mod lossless;
mod markers;
mod metadata;
mod reader;
mod scan;
#[cfg(feature = "testing")]
pub mod testing;

use std::fmt;

/// What went wrong.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    /// Data that is not a JPEG file, or not one that can be read.
    Decode,
    /// A JPEG file of a process or a structure this crate does not read.
    Unsupported,
    /// A file that asks for more than the options allow.
    Limit,
    /// Memory for the coefficients or samples that could not be had.
    Memory,
}

impl ErrorKind {
    fn name(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::Unsupported => "unsupported",
            Self::Limit => "limit",
            Self::Memory => "memory",
        }
    }
}

/// Why a file was not read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    kind: ErrorKind,
    message: String,
}

impl Error {
    pub(crate) fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    pub(crate) fn decode(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Decode, message)
    }

    /// What went wrong.
    #[must_use]
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// A description of it.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} ({})", self.message, self.kind.name())
    }
}

impl std::error::Error for Error {}

/// The limits of a read. Zero means the default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Options {
    /// The most `width x height` a frame may declare; 2^28 by default. The
    /// components' coefficients, or samples, may then be at most four times as many
    /// values together.
    pub max_pixels: u64,
    /// The most scans a file may have; 500 by default. Each scan of a progressive
    /// file is a pass over the coefficients of its components.
    pub max_scans: u32,
    /// Whether a warning ends the read, as an [`ErrorKind::Decode`] error.
    pub warnings_are_errors: bool,
}

/// The default of [`Options::max_pixels`].
pub const DEFAULT_MAX_PIXELS: u64 = 1 << 28;

/// The default of [`Options::max_scans`].
pub const DEFAULT_MAX_SCANS: u32 = 500;

/// The colour space of the components, as the file declares it or as the
/// conventions of JFIF and Adobe take it to be.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorSpace {
    /// One component.
    Grayscale,
    /// Three components: luma and two chroma differences.
    YCbCr,
    /// Three components stored without a colour transform.
    Rgb,
    /// Four components of ink, stored without a transform.
    Cmyk,
    /// Four components: YCbCr of the complement of the first three inks, and black.
    Ycck,
    /// Any other number of components.
    Other,
}

/// The coding process of the frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Process {
    /// Sequential DCT, baseline or extended: each component's coefficients in one scan.
    Sequential,
    /// Progressive DCT: the coefficients in bands and bits over several scans.
    Progressive,
    /// Lossless: the samples by prediction, each component in one scan.
    Lossless,
}

/// The coefficients and the metadata of a JPEG file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    width: u32,
    height: u32,
    precision: u8,
    process: Process,
    arithmetic: bool,
    color_space: ColorSpace,
    max_h: u8,
    max_v: u8,
    components: Vec<Component>,
    icc_profile: Option<Vec<u8>>,
    exif_orientation: u8,
    adobe_transform: Option<u8>,
    warnings: u32,
    warning: String,
}

impl Image {
    /// Reads a JPEG file in memory.
    ///
    /// # Errors
    ///
    /// An [`Error`] when the data is not a JPEG file this crate reads, asks for more
    /// than `options` allow, or holds damage that a warning would report and
    /// `options` make warnings errors.
    pub fn read(data: &[u8], options: &Options) -> Result<Self, Error> {
        reader::read(data, options)
    }

    /// Samples across.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Lines.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The bits of a sample: 8 or 12 for the DCT processes, 2 to 16 for lossless.
    #[must_use]
    pub fn precision(&self) -> u8 {
        self.precision
    }

    /// The coding process.
    #[must_use]
    pub fn process(&self) -> Process {
        self.process
    }

    /// Whether the file is progressive.
    #[must_use]
    pub fn progressive(&self) -> bool {
        self.process == Process::Progressive
    }

    /// Whether the file is lossless.
    #[must_use]
    pub fn lossless(&self) -> bool {
        self.process == Process::Lossless
    }

    /// Whether the file is arithmetic-coded.
    #[must_use]
    pub fn arithmetic(&self) -> bool {
        self.arithmetic
    }

    /// The colour space of the components.
    #[must_use]
    pub fn color_space(&self) -> ColorSpace {
        self.color_space
    }

    /// The largest horizontal sampling factor of the components.
    #[must_use]
    pub fn max_h_samp_factor(&self) -> u8 {
        self.max_h
    }

    /// The largest vertical sampling factor of the components.
    #[must_use]
    pub fn max_v_samp_factor(&self) -> u8 {
        self.max_v
    }

    /// The components, in the order of the frame header.
    #[must_use]
    pub fn components(&self) -> &[Component] {
        &self.components
    }

    /// One component, when there is one of that index.
    #[must_use]
    pub fn component(&self, index: usize) -> Option<&Component> {
        self.components.get(index)
    }

    /// The ICC profile of the APP2 markers, when the file has one whose markers fit
    /// together.
    #[must_use]
    pub fn icc_profile(&self) -> Option<&[u8]> {
        self.icc_profile.as_deref()
    }

    /// 1 to 8 from the first EXIF APP1 marker that says, or 0 when none does.
    #[must_use]
    pub fn exif_orientation(&self) -> u8 {
        self.exif_orientation
    }

    /// The transform flag of the first APP14 `Adobe` segment, where the file has one:
    /// 0 for none (RGB or CMYK), 1 for YCbCr, 2 for YCCK. A file of four components
    /// with this segment holds the complements of its inks, as Adobe's applications
    /// write them.
    #[must_use]
    pub fn adobe_transform(&self) -> Option<u8> {
        self.adobe_transform
    }

    /// The warnings of the read: places where the data is damaged and was read as
    /// far as it goes.
    #[must_use]
    pub fn warnings(&self) -> u32 {
        self.warnings
    }

    /// The first of those warnings, or an empty string.
    #[must_use]
    pub fn warning(&self) -> &str {
        &self.warning
    }
}

/// What a component holds: coefficients, or samples.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Units {
    Coefficients { table: [u16; 64], values: Vec<i16> },
    Samples { point_transform: u8, values: Vec<u16> },
}

/// One component of an [`Image`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Component {
    id: u8,
    h: u8,
    v: u8,
    slot: u8,
    width: u32,
    height: u32,
    blocks_wide: u32,
    blocks_high: u32,
    units: Units,
}

impl Component {
    /// The component identifier of the frame header.
    #[must_use]
    pub fn id(&self) -> u8 {
        self.id
    }

    /// The horizontal sampling factor, 1 to 4.
    #[must_use]
    pub fn h_samp_factor(&self) -> u8 {
        self.h
    }

    /// The vertical sampling factor, 1 to 4.
    #[must_use]
    pub fn v_samp_factor(&self) -> u8 {
        self.v
    }

    /// 0 to 3: the quantization table slot the frame header names for the
    /// component (0 in the lossless process, where it means nothing).
    #[must_use]
    pub fn quant_table_slot(&self) -> u8 {
        self.slot
    }

    /// Samples of the component that cover the image: `ceil(width x h / max h)`.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Lines of the component that cover the image: `ceil(height x v / max v)`.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// `ceil(width / 8)`: the blocks across that carry image data (0 in the lossless
    /// process).
    #[must_use]
    pub fn width_in_blocks(&self) -> u32 {
        self.blocks_wide
    }

    /// `ceil(height / 8)` (0 in the lossless process).
    #[must_use]
    pub fn height_in_blocks(&self) -> u32 {
        self.blocks_high
    }

    /// The quantization table the component was quantized with, in natural order
    /// (entry `v x 8 + u` for vertical frequency v and horizontal frequency u): the
    /// table of its slot when its first scan began. `None` in the lossless process.
    #[must_use]
    pub fn quant_table(&self) -> Option<&[u16; 64]> {
        match &self.units {
            Units::Coefficients { table, .. } => Some(table),
            Units::Samples { .. } => None,
        }
    }

    /// The coefficients: `height_in_blocks x width_in_blocks` blocks, block rows from
    /// the top and blocks from the left, each 64 in natural order. The dummy blocks
    /// that complete an MCU are not among them. `None` in the lossless process.
    #[must_use]
    pub fn coefficients(&self) -> Option<&[i16]> {
        match &self.units {
            Units::Coefficients { values, .. } => Some(values),
            Units::Samples { .. } => None,
        }
    }

    /// The 64 coefficients of the block in block column `x` and block row `y`.
    #[must_use]
    pub fn block(&self, x: u32, y: u32) -> Option<&[i16; 64]> {
        if x >= self.blocks_wide || y >= self.blocks_high {
            return None;
        }
        let index = usize::try_from(y)
            .ok()?
            .checked_mul(usize::try_from(self.blocks_wide).ok()?)?
            .checked_add(usize::try_from(x).ok()?)?;
        let start = index.checked_mul(64)?;
        self.coefficients()?.get(start..start.checked_add(64)?)?.try_into().ok()
    }

    /// The samples of the lossless process: `height x width`, lines from the top and
    /// samples from the left, each the value the decoder outputs, the point
    /// transform undone (shifted left by it). `None` in the DCT processes.
    #[must_use]
    pub fn samples(&self) -> Option<&[u16]> {
        match &self.units {
            Units::Samples { values, .. } => Some(values),
            Units::Coefficients { .. } => None,
        }
    }

    /// The point transform of the lossless process: the low bits of every sample
    /// that the file does not code, 0 to 15. 0 in the DCT processes.
    #[must_use]
    pub fn point_transform(&self) -> u8 {
        match &self.units {
            Units::Samples { point_transform, .. } => *point_transform,
            Units::Coefficients { .. } => 0,
        }
    }
}
