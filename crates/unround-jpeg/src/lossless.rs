// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! The prediction of the lossless process (T.81 H.1.2.1).

/// A component's samples as the lossless process decodes them: on the grid its
/// scan covers, the MCUs' dummy samples included, each before the point transform
/// is undone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Grid {
    pub(crate) wide: usize,
    pub(crate) high: usize,
    pub(crate) values: Vec<u16>,
}

/// Where prediction starts afresh: the first sample of the scan, or of a restart
/// interval, and the line it is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Fresh {
    pub(crate) x: usize,
    pub(crate) y: usize,
}

/// The prediction of the sample at (`x`, `y`) of the grid (T.81 H.1.2.1 and Table
/// H.1): `2^(P - Pt - 1)` for the first sample after a fresh start, the sample to
/// the left on the rest of its line, the sample above at the start of the lines
/// after, and the predictor's combination of the left (a), above (b) and above
/// left (c) elsewhere.
pub(crate) fn predict(grid: &Grid, x: usize, y: usize, fresh: Fresh, predictor: u8, initial: i32) -> i32 {
    let at = |x: usize, y: usize| i32::from(grid.values[y * grid.wide + x]);
    if y == fresh.y {
        return if x == fresh.x { initial } else { at(x - 1, y) };
    }
    if x == 0 {
        return at(x, y - 1);
    }
    let (a, b, c) = (at(x - 1, y), at(x, y - 1), at(x - 1, y - 1));
    match predictor {
        1 => a,
        2 => b,
        3 => c,
        4 => a + b - c,
        5 => a + ((b - c) >> 1),
        6 => b + ((a - c) >> 1),
        _ => (a + b) >> 1,
    }
}

/// The sample of a prediction and a difference: their sum modulo 2^16 (T.81
/// H.1.2.1).
pub(crate) fn sample(prediction: i32, difference: i32) -> u16 {
    u16::try_from((prediction + difference) & 0xFFFF).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid() -> Grid {
        // 10 20 30
        // 40 50 60
        Grid {
            wide: 3,
            high: 2,
            values: vec![10, 20, 30, 40, 50, 60],
        }
    }

    #[test]
    fn predictors_combine_the_neighbours_as_table_h1_says() {
        let grid = grid();
        let fresh = Fresh { x: 0, y: 0 };
        // At (1, 1): a = 40, b = 20, c = 10.
        let expected = [40, 20, 10, 50, 45, 35, 30];
        for (predictor, expected) in (1..=7).zip(expected) {
            assert_eq!(
                predict(&grid, 1, 1, fresh, predictor, 128),
                expected,
                "predictor {predictor}"
            );
        }
        // A negative difference halves towards minus infinity: a + ((b - c) >> 1)
        // with b - c = -3 at (2, 1) of a grid whose above row falls.
        let falling = Grid {
            wide: 3,
            high: 2,
            values: vec![9, 6, 3, 40, 50, 60],
        };
        assert_eq!(predict(&falling, 2, 1, fresh, 5, 128), 50 - 2);
    }

    #[test]
    fn the_edges_take_the_initial_value_the_left_and_the_above() {
        let grid = grid();
        let fresh = Fresh { x: 0, y: 0 };
        assert_eq!(predict(&grid, 0, 0, fresh, 4, 128), 128);
        assert_eq!(predict(&grid, 2, 0, fresh, 4, 128), 20);
        assert_eq!(predict(&grid, 0, 1, fresh, 4, 128), 10);
        // After a restart at the start of the second line.
        let restarted = Fresh { x: 0, y: 1 };
        assert_eq!(predict(&grid, 0, 1, restarted, 4, 128), 128);
        assert_eq!(predict(&grid, 1, 1, restarted, 4, 128), 40);
    }

    #[test]
    fn samples_wrap_modulo_2_16() {
        assert_eq!(sample(65535, 1), 0);
        assert_eq!(sample(0, -1), 65535);
        assert_eq!(sample(32768, 32768), 0);
    }
}
