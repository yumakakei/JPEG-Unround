// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! What the tests share: exact arithmetic, bounds of rounding error, small
//! problems made with fixed seeds, what a JPEG file carries besides its picture,
//! and the files the tests write and read. Each test file uses a part of it.
#![allow(dead_code, reason = "each test file uses a part of the support")]

pub mod exact;
pub mod files;
pub mod metadata;
pub mod rounding;
pub mod synthetic;
