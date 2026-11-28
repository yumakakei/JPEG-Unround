// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! The entropy-coded data of a scan as Huffman decoding reads it: bits, the most
//! significant first, without the 0x00 stuffed after each 0xFF data byte
//! (T.81 F.1.2.3), and zeros once the segment ends at a marker, with a note of
//! whether any of them was read.

/// A segment of entropy-coded data, read a bit at a time.
#[derive(Debug)]
pub(crate) struct Bits<'a> {
    data: &'a [u8],
    /// The next byte to take into the buffer.
    pos: usize,
    /// The bits taken and not yet read, in the high bits, the next one highest.
    buffer: u64,
    /// How many bits the buffer holds.
    count: u32,
    /// How many of those are zeros put in after the segment's end.
    padding: u32,
    /// Where the marker that ends the segment begins, once the buffer reaches it.
    marker: Option<usize>,
    /// Whether a bit past the segment's end was read.
    beyond: bool,
}

impl<'a> Bits<'a> {
    /// The segment that begins at `pos`.
    pub(crate) fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            buffer: 0,
            count: 0,
            padding: 0,
            marker: None,
            beyond: false,
        }
    }

    /// Takes bytes until the buffer holds more than 56 bits, or zeros where the
    /// segment has ended. A 0xFF that a 0x00 does not follow begins the marker that
    /// ends the segment, and so does the end of the data.
    fn fill(&mut self) {
        while self.count <= 56 {
            if self.marker.is_none() {
                match self.data.get(self.pos) {
                    Some(&0xFF) if self.data.get(self.pos + 1) == Some(&0) => {
                        self.push(0xFF);
                        self.pos += 2;
                        continue;
                    }
                    Some(&byte) if byte != 0xFF => {
                        self.push(byte);
                        self.pos += 1;
                        continue;
                    }
                    _ => self.marker = Some(self.pos),
                }
            }
            self.padding += 64 - self.count;
            self.count = 64;
        }
    }

    fn push(&mut self, byte: u8) {
        self.buffer |= u64::from(byte) << (56 - self.count);
        self.count += 8;
    }

    /// The next `n` bits, 0 to 32, as a number, without reading them.
    pub(crate) fn peek(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        if self.count < n {
            self.fill();
        }
        u32::try_from(self.buffer >> (64 - n)).unwrap_or(u32::MAX)
    }

    /// Reads `n` bits that [`Bits::peek`] has looked at.
    pub(crate) fn skip(&mut self, n: u32) {
        if n == 0 {
            return;
        }
        if self.count < n {
            self.fill();
        }
        self.buffer = if n < 64 { self.buffer << n } else { 0 };
        self.count -= n;
        if self.count < self.padding {
            self.beyond = true;
            self.padding = self.count;
        }
    }

    /// Reads `n` bits, 0 to 16, as a number.
    pub(crate) fn bits(&mut self, n: u32) -> u32 {
        let value = self.peek(n);
        self.skip(n);
        value
    }

    /// Reads one bit.
    pub(crate) fn bit(&mut self) -> bool {
        self.bits(1) == 1
    }

    /// Reads the value of a magnitude category `s`, 0 to 15: its `s` bits, the
    /// negative ones below `2^(s - 1)` (T.81 F.2.2.1, RECEIVE and EXTEND).
    pub(crate) fn value(&mut self, s: u8) -> i32 {
        if s == 0 {
            return 0;
        }
        let bits = i32::try_from(self.bits(u32::from(s))).unwrap_or(0);
        if bits < 1 << (s - 1) { bits - (1 << s) + 1 } else { bits }
    }

    /// Whether a bit past the segment's end has been read: the segment's data ends
    /// before what was decoded from it.
    pub(crate) fn beyond(&self) -> bool {
        self.beyond
    }

    /// Where to look for the marker that ends the segment: where it begins, once the
    /// buffer has reached it, or else the first byte not yet taken.
    pub(crate) fn end(&self) -> usize {
        self.marker.unwrap_or(self.pos)
    }
}
