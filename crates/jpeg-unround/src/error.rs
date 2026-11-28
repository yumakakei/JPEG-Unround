// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! What goes wrong.

use std::fmt;

/// Why a file was not reconstructed, or a value not taken.
#[derive(Debug)]
pub enum Error {
    /// A JPEG file that could not be read, or would not.
    Read(unround_jpeg::Error),
    /// A PNG file that could not be read.
    ReadPng(crate::png::Error),
    /// A file whose layout JPEG-Unround does not take: sampling factors that are not
    /// whole multiples of one another, say.
    Unsupported(String),
    /// Options, or arrays given, out of their ranges: every one that is, in one
    /// message.
    Options(String),
    /// A file that could not be written or read.
    Io(std::io::Error),
    /// A PNG file that could not be written.
    Write(crate::png::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read(error) => write!(formatter, "the file is not read: {error}"),
            Self::ReadPng(error) => write!(formatter, "the file is not read: {error}"),
            Self::Unsupported(message) | Self::Options(message) => formatter.write_str(message),
            Self::Io(error) => write!(formatter, "{error}"),
            Self::Write(error) => write!(formatter, "the file is not written: {error}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Read(error) => Some(error),
            Self::ReadPng(error) | Self::Write(error) => Some(error),
            Self::Io(error) => Some(error),
            Self::Unsupported(_) | Self::Options(_) => None,
        }
    }
}

impl From<unround_jpeg::Error> for Error {
    fn from(error: unround_jpeg::Error) -> Self {
        Self::Read(error)
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}
