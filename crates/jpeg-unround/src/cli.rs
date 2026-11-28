// SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This file is part of JPEG-Unround. The SPDX lines name its copyright holder
// and its license, in the machine-readable form of the REUSE specification: the
// GNU General Public License, version 3 or any later version
// (LICENSES/GPL-3.0-or-later.txt).

//! The command line, `unround [OPTIONS] INPUT [OUTPUT]` and `unround [OPTIONS]
//! --project-only PICTURE INPUT [OUTPUT]`, as docs/CLI.md states it.
//!
//! The options have the names of the library's settings, and every value of the
//! model and of the solvers can be given. The command line is checked as a whole:
//! every option that is refused is named at once.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fmt::Write as _;
use std::io::{Read, Write};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use crate::decode::{self, Decoded, Input, Method, Settings};
use crate::error::Error;
use crate::model::{Centres, DataTerm};
use crate::orientation;
use crate::output::{self, Depth, Dither, Written};
use crate::pdhg::Record;
use crate::picture::{self, Summary};
use crate::results::{History, Stop};
use crate::rounded::{self, Reconstructed};
use crate::tiff::{self, Photometric};
use unround_jpeg::{ColorSpace, Image};

/// The version of JPEG-Unround and the implementation that runs.
pub const VERSION: &str = concat!("unround ", env!("CARGO_PKG_VERSION"), " (Rust)");

const HELP: &str = "\
Usage: unround [OPTIONS] INPUT [OUTPUT]
       unround [OPTIONS] --project-only PICTURE INPUT [OUTPUT]

Reconstructs the JPEG file INPUT within its quantization intervals, or the PNG
file INPUT within the intervals of its rounded samples, and writes the result to
OUTPUT (by default next to INPUT). With --project-only, projects the PNG file
PICTURE, a picture of the JPEG file INPUT made elsewhere, onto INPUT's intervals
instead. INPUT, PICTURE and OUTPUT may be - for the standard input and output.
docs/CLI.md states every option and its default.

Output:      --format tiff|png|pnm  --bits 8|16  --dither blue-noise|none
             --dither-channels apart|together  --compression 0-9  --ycbcr
             --orientation apply|keep  --no-icc  --overwrite
Method:      --method mmse|tv|tgv|subgradient  --alpha A  --alpha1 A  --alpha0 A
             --channel-weights G,G,G  --channels coupled|apart
Data term:   --mu X|rule  --mu-scale S  --mu-power R  --mu-chroma K  --weight-power P
             --dc-weight W  --centres mmse|midpoint  --slack S  --slack-cost B
             --flat-weight F  --flat-levels N  --flat-dc D|any
             (one value, or one per component)
Solver:      --iterations N  --tolerance X  --relative-tolerance X  --partial-tolerance X
             --partial-radius X  --step-ratio X  --relaxation X  --step-product X
             --norm-squared X  --no-weight-scaling  --record-every N  --free-radius R
             --threads N
Subgradient: --subgradient-iterations N  --subgradient-step X  --subgradient-decay X
             --no-momentum  --subgradient-record-every N
Reading:     --max-pixels N  --max-scans N  --warnings-are-errors
Projection:  --project-only PICTURE, with --slack and the options of reading
Reports:     -v, --verbose  -q, --quiet  --report PATH  --version  -h, --help
";

/// The options that take a value.
const VALUED: &[&str] = &[
    "format",
    "bits",
    "dither",
    "dither-channels",
    "compression",
    "orientation",
    "method",
    "alpha",
    "alpha1",
    "alpha0",
    "channel-weights",
    "channels",
    "mu",
    "mu-scale",
    "mu-power",
    "mu-chroma",
    "weight-power",
    "dc-weight",
    "centres",
    "slack",
    "slack-cost",
    "flat-weight",
    "flat-levels",
    "flat-dc",
    "iterations",
    "tolerance",
    "relative-tolerance",
    "partial-tolerance",
    "partial-radius",
    "step-ratio",
    "relaxation",
    "step-product",
    "norm-squared",
    "record-every",
    "free-radius",
    "threads",
    "subgradient-iterations",
    "subgradient-step",
    "subgradient-decay",
    "subgradient-record-every",
    "max-pixels",
    "max-scans",
    "report",
    "project-only",
];

/// The options that take none.
const FLAGS: &[&str] = &[
    "ycbcr",
    "no-icc",
    "overwrite",
    "no-weight-scaling",
    "no-momentum",
    "warnings-are-errors",
    "verbose",
    "quiet",
    "version",
    "help",
];

/// The format of the result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// TIFF of binary64 samples, bit for bit.
    Tiff,
    /// PNG of 8 or 16 bits.
    Png,
    /// PNM of 8 or 16 bits.
    Pnm,
}

/// The bits of a sample of PNG and PNM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bits {
    /// 8 bits, 0 to 255.
    Eight,
    /// 16 bits, 0 to 65535, where 255 is 65535.
    Sixteen,
}

/// How the result is turned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Orientation {
    /// Upright, as the file's EXIF orientation says.
    Apply,
    /// As the file stores the picture.
    Keep,
}

/// What goes to standard error besides errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verbosity {
    /// Nothing.
    Quiet,
    /// The iterations the solver took, and why it stopped.
    Normal,
    /// Every record as well.
    Verbose,
}

/// What the command line asks for.
#[derive(Debug, Clone, PartialEq)]
pub struct Command {
    /// The file to read, or `-`.
    pub input: PathBuf,
    /// Where the result goes, or `-`.
    pub output: PathBuf,
    /// The format of the result.
    pub format: Format,
    /// The bits of PNG and PNM samples.
    pub bits: Bits,
    /// How PNG and PNM samples are made.
    pub dither: Dither,
    /// zlib's level of PNG, 0 to 9, or `None` for zlib's default.
    pub compression: Option<u8>,
    /// Whether TIFF holds the Y, Cb and Cr of the solution.
    pub ycbcr: bool,
    /// Whether the result is turned upright as the file's EXIF orientation says.
    pub orientation: Orientation,
    /// Whether the file's ICC profile goes into TIFF and PNG.
    pub icc: bool,
    /// Whether a file that exists may be overwritten.
    pub overwrite: bool,
    /// The method, the model and the solvers' options.
    pub settings: Settings,
    /// The picture made elsewhere that `--project-only` projects onto the intervals of
    /// the input, in place of a reconstruction, where it is given.
    pub picture: Option<PathBuf>,
    /// Where the report goes, where one is asked for.
    pub report: Option<PathBuf>,
    /// What goes to standard error besides errors.
    pub verbosity: Verbosity,
}

/// What the arguments ask for: a command, or only the help or the version.
#[derive(Debug, Clone, PartialEq)]
pub enum Request {
    /// Reconstruct a file.
    Run(Box<Command>),
    /// Print the options.
    Help,
    /// Print the version.
    Version,
}

/// The options given, by name, and the positional arguments.
#[derive(Debug, Default)]
struct Given {
    values: BTreeMap<String, String>,
    flags: BTreeSet<String>,
    positional: Vec<OsString>,
}

fn split(arguments: Vec<OsString>, errors: &mut Vec<String>) -> Given {
    let mut given = Given::default();
    let mut rest = arguments.into_iter();
    let mut options_ended = false;
    while let Some(argument) = rest.next() {
        let text = argument.to_str().map(str::to_owned);
        let option = match &text {
            Some(text) if !options_ended && text == "--" => {
                options_ended = true;
                continue;
            }
            Some(text) if !options_ended && text.starts_with("--") => text[2..].to_owned(),
            Some(text) if !options_ended && text == "-v" => "verbose".to_owned(),
            Some(text) if !options_ended && text == "-q" => "quiet".to_owned(),
            Some(text) if !options_ended && text == "-h" => "help".to_owned(),
            Some(text) if !options_ended && text.starts_with('-') && text != "-" => {
                errors.push(format!("unknown option {text}"));
                continue;
            }
            _ => {
                given.positional.push(argument);
                continue;
            }
        };
        let (name, inline) = match option.split_once('=') {
            Some((name, value)) => (name.to_owned(), Some(value.to_owned())),
            None => (option, None),
        };
        if FLAGS.contains(&name.as_str()) {
            if inline.is_some() {
                errors.push(format!("--{name} takes no value"));
            } else if !given.flags.insert(name.clone()) {
                errors.push(format!("--{name} is given twice"));
            }
        } else if VALUED.contains(&name.as_str()) {
            let value = match inline {
                Some(value) => Some(value),
                None => rest.next().and_then(|value| value.into_string().ok()),
            };
            match value {
                None => errors.push(format!("--{name} needs a value")),
                Some(value) => {
                    if given.values.insert(name.clone(), value).is_some() {
                        errors.push(format!("--{name} is given twice"));
                    }
                }
            }
        } else {
            errors.push(format!("unknown option --{name}"));
        }
    }
    given
}

/// Reads the values of the options, and gathers every one that is refused.
struct Reader<'a> {
    given: &'a Given,
    errors: &'a mut Vec<String>,
}

impl Reader<'_> {
    fn text(&self, name: &str) -> Option<&str> {
        self.given.values.get(name).map(String::as_str)
    }

    fn flag(&self, name: &str) -> bool {
        self.given.flags.contains(name)
    }

    fn number(&mut self, name: &str, valid: impl Fn(f64) -> bool, range: &str) -> Option<f64> {
        let text = self.text(name)?;
        match text.parse::<f64>() {
            Ok(value) if valid(value) => Some(value),
            _ => {
                self.errors.push(format!("--{name} is {range}, not {text}"));
                None
            }
        }
    }

    fn count(&mut self, name: &str, least: u64) -> Option<u64> {
        let text = self.text(name)?;
        match text.parse::<u64>() {
            Ok(value) if value >= least => Some(value),
            _ => {
                self.errors
                    .push(format!("--{name} is a whole number of at least {least}, not {text}"));
                None
            }
        }
    }

    fn choice<T: Copy>(&mut self, name: &str, choices: &[(&str, T)]) -> Option<T> {
        let text = self.text(name)?;
        if let Some(&(_, value)) = choices.iter().find(|(word, _)| *word == text) {
            return Some(value);
        }
        let words: Vec<&str> = choices.iter().map(|&(word, _)| word).collect();
        self.errors
            .push(format!("--{name} is one of {}, not {text}", words.join(", ")));
        None
    }

    /// A value for every component, or a comma-separated list of one for each.
    fn list<T>(&mut self, name: &str, parse: impl Fn(&str) -> Option<T>, range: &str) -> Option<Vec<T>> {
        let text = self.text(name)?.to_owned();
        let mut values = Vec::new();
        for item in text.split(',') {
            if let Some(value) = parse(item.trim()) {
                values.push(value);
            } else {
                self.errors.push(format!("--{name} is {range}, not {item}"));
                return None;
            }
        }
        Some(values)
    }
}

fn at_least_zero(value: f64) -> bool {
    (0.0..f64::INFINITY).contains(&value)
}

fn positive(value: f64) -> bool {
    value > 0.0 && value.is_finite()
}

fn number_list(text: &str, valid: impl Fn(f64) -> bool) -> Option<f64> {
    text.parse::<f64>().ok().filter(|&value| valid(value))
}

/// A list of values at least 0 and finite.
fn at_least_zero_list(reader: &mut Reader<'_>, name: &str) -> Option<Vec<f64>> {
    reader.list(name, |item| number_list(item, at_least_zero), "at least 0 and finite")
}

/// Component `index`'s value of a list: its only value, or its own; or the default
/// where the list is not given.
fn pick<T: Copy>(values: Option<&Vec<T>>, index: usize, default: T) -> T {
    values.map_or(default, |values| values[if values.len() == 1 { 0 } else { index }])
}

/// The options of `G` for each component, from the lists of the data term.
fn data_terms(reader: &mut Reader<'_>) -> Vec<DataTerm> {
    let mu = reader.list(
        "mu",
        |item| {
            if item == "rule" {
                Some(None)
            } else {
                number_list(item, at_least_zero).map(Some)
            }
        },
        "at least 0 and finite, or rule",
    );
    let mu_scale = at_least_zero_list(reader, "mu-scale");
    let mu_power = reader.list("mu-power", |item| number_list(item, f64::is_finite), "finite");
    let mu_chroma = at_least_zero_list(reader, "mu-chroma");
    let power = at_least_zero_list(reader, "weight-power");
    let dc_weight = at_least_zero_list(reader, "dc-weight");
    let slack = at_least_zero_list(reader, "slack");
    let slack_cost = at_least_zero_list(reader, "slack-cost");
    let centres = reader.list(
        "centres",
        |item| match item {
            "mmse" => Some(Centres::Mmse),
            "midpoint" => Some(Centres::Midpoint),
            _ => None,
        },
        "mmse or midpoint",
    );
    let flat_weight = at_least_zero_list(reader, "flat-weight");
    let flat_levels = reader.list(
        "flat-levels",
        |item| item.parse::<u32>().ok().filter(|&count| count <= 63),
        "an integer from 0 to 63",
    );
    let flat_dc = reader.list(
        "flat-dc",
        |item| {
            if item == "any" {
                Some(None)
            } else {
                item.parse::<u32>().ok().map(Some)
            }
        },
        "a whole number or any",
    );
    let lengths: BTreeSet<usize> = [
        mu.as_ref().map(Vec::len),
        mu_scale.as_ref().map(Vec::len),
        mu_power.as_ref().map(Vec::len),
        mu_chroma.as_ref().map(Vec::len),
        power.as_ref().map(Vec::len),
        dc_weight.as_ref().map(Vec::len),
        slack.as_ref().map(Vec::len),
        slack_cost.as_ref().map(Vec::len),
        centres.as_ref().map(Vec::len),
        flat_weight.as_ref().map(Vec::len),
        flat_levels.as_ref().map(Vec::len),
        flat_dc.as_ref().map(Vec::len),
    ]
    .into_iter()
    .flatten()
    .filter(|&length| length > 1)
    .collect();
    if lengths.len() > 1 {
        reader.errors.push(format!(
            "the lists of the data term have one value for each component, and so one length, not {lengths:?}"
        ));
    }
    let count = lengths.into_iter().next().unwrap_or(1);
    let defaults = DataTerm::default();
    (0..count)
        .map(|index| DataTerm {
            mu: pick(mu.as_ref(), index, defaults.mu),
            mu_scale: pick(mu_scale.as_ref(), index, defaults.mu_scale),
            mu_power: pick(mu_power.as_ref(), index, defaults.mu_power),
            mu_chroma: pick(mu_chroma.as_ref(), index, defaults.mu_chroma),
            slack: pick(slack.as_ref(), index, defaults.slack),
            dc_weight: pick(dc_weight.as_ref(), index, defaults.dc_weight),
            centres: pick(centres.as_ref(), index, defaults.centres),
            power: pick(power.as_ref(), index, defaults.power),
            slack_cost: pick(slack_cost.as_ref(), index, defaults.slack_cost),
            flat_weight: pick(flat_weight.as_ref(), index, defaults.flat_weight),
            flat_levels: pick(flat_levels.as_ref(), index, defaults.flat_levels),
            flat_dc: pick(flat_dc.as_ref(), index, defaults.flat_dc),
        })
        .collect()
}

fn settings(reader: &mut Reader<'_>) -> Settings {
    let mut settings = Settings::default();
    if let Some(method) = reader.choice(
        "method",
        &[
            ("mmse", Method::Mmse),
            ("tv", Method::Tv),
            ("tgv", Method::Tgv),
            ("subgradient", Method::Subgradient),
        ],
    ) {
        settings.method = method;
    }
    if let Some(alpha) = reader.number("alpha", positive, "positive and finite") {
        settings.tv.alpha = alpha;
    }
    if let Some(alpha1) = reader.number("alpha1", positive, "positive and finite") {
        settings.tgv.alpha1 = alpha1;
    }
    if let Some(alpha0) = reader.number("alpha0", positive, "positive and finite") {
        settings.tgv.alpha0 = alpha0;
    }
    let gammas = reader.list(
        "channel-weights",
        |item| number_list(item, positive),
        "a list of positive, finite weights",
    );
    settings.tv.channel_weights.clone_from(&gammas);
    settings.tgv.channel_weights = gammas;
    if let Some(coupled) = reader.choice("channels", &[("coupled", true), ("apart", false)]) {
        settings.tv.coupled = coupled;
        settings.tgv.coupled = coupled;
    }
    settings.data = data_terms(reader);
    let solver = &mut settings.pdhg;
    solver.iterations = reader.count("iterations", 0);
    solver.tolerance = reader.number("tolerance", at_least_zero, "at least 0 and finite");
    if let Some(value) = reader.number("relative-tolerance", at_least_zero, "at least 0 and finite") {
        solver.relative_tolerance = value;
    }
    if let Some(value) = reader.number("partial-tolerance", at_least_zero, "at least 0 and finite") {
        solver.partial_tolerance = value;
    }
    solver.partial_radius = reader.number("partial-radius", at_least_zero, "at least 0 and finite");
    solver.step_ratio = reader.number("step-ratio", positive, "positive and finite");
    solver.relaxation = reader.number("relaxation", |value| value > 0.0 && value < 2.0, "in (0, 2)");
    if let Some(value) = reader.number("step-product", |value| value > 0.0 && value < 1.0, "in (0, 1)") {
        solver.step_product = value;
    }
    solver.norm_squared = reader.number("norm-squared", positive, "positive and finite");
    solver.scale_with_weight = !reader.flag("no-weight-scaling");
    if let Some(value) = reader.count("record-every", 0) {
        solver.record_every = value;
    }
    solver.free_radius = reader.number("free-radius", at_least_zero, "at least 0 and finite");
    if let Some(value) = reader.count("threads", 0) {
        solver.threads = usize::try_from(value).unwrap_or(usize::MAX);
    }
    let subgradient = &mut settings.subgradient;
    if let Some(value) = reader.count("subgradient-iterations", 0) {
        subgradient.iterations = value;
    }
    if let Some(value) = reader.number("subgradient-step", positive, "positive and finite") {
        subgradient.step = value;
    }
    if let Some(value) = reader.number("subgradient-decay", at_least_zero, "at least 0 and finite") {
        subgradient.decay = value;
    }
    subgradient.momentum = !reader.flag("no-momentum");
    if let Some(value) = reader.count("subgradient-record-every", 0) {
        subgradient.record_every = value;
    }
    if let Some(value) = reader.count("max-pixels", 1) {
        settings.read.max_pixels = value;
    }
    if let Some(value) = reader.count("max-scans", 1) {
        settings.read.max_scans = u32::try_from(value).unwrap_or(u32::MAX);
    }
    settings.read.warnings_are_errors = reader.flag("warnings-are-errors");
    settings
}

/// The options of the command line that are not settings: what the program writes,
/// and where.
const OUTPUT_OPTIONS: &[&str] = &[
    "format",
    "bits",
    "dither",
    "dither-channels",
    "compression",
    "ycbcr",
    "orientation",
    "no-icc",
    "overwrite",
    "report",
    "verbose",
    "quiet",
    "version",
    "help",
    "project-only",
];

/// The settings that a projection takes: the slack of the intervals, and the
/// options of reading.
const PROJECTION_SETTINGS: &[&str] = &["slack", "max-pixels", "max-scans", "warnings-are-errors"];

/// The settings of options given by name as the command line takes them, without
/// files and without the options of the output: the settings that the library, the C
/// interface and the Python package take, under the command line's names.
///
/// # Errors
///
/// Every option that is refused, one message each.
pub fn settings_of(options: Vec<OsString>) -> Result<Settings, Vec<String>> {
    let mut errors = Vec::new();
    let given = split(options, &mut errors);
    for name in given.values.keys().chain(given.flags.iter()) {
        if OUTPUT_OPTIONS.contains(&name.as_str()) {
            errors.push(format!("--{name} is an option of the command line, not a setting"));
        }
    }
    if !given.positional.is_empty() {
        errors.push("settings are options alone, without files".into());
    }
    let mut reader = Reader {
        given: &given,
        errors: &mut errors,
    };
    let settings = settings(&mut reader);
    if errors.is_empty() { Ok(settings) } else { Err(errors) }
}

/// A number as the options give it: the shortest decimal that reads back as the same
/// double.
fn decimal(value: f64) -> String {
    format!("{value:?}")
}

/// An option of the data terms, and its value of one term.
type Field<'a> = (&'a str, &'a dyn Fn(&DataTerm) -> String);

/// One value of the data terms, where every component has it, or a list of one value
/// for each; nothing for no data terms.
fn listed(terms: &[DataTerm], value: impl Fn(&DataTerm) -> String) -> Option<String> {
    let values: Vec<String> = terms.iter().map(value).collect();
    let first = values.first()?;
    Some(if values.iter().all(|other| other == first) {
        first.clone()
    } else {
        values.join(",")
    })
}

/// The options that give the settings, as [`settings_of`] takes them: every value of
/// the settings, `--name=value` or `--flag`, each number as the shortest decimal that
/// reads back as the same double. The weights of the channels, and whether they are
/// coupled, are one option: the method's model's, TGV's for TGV and TV's otherwise.
#[must_use]
#[expect(clippy::too_many_lines, reason = "every option of the settings, one after another")]
pub fn options_of(settings: &Settings) -> Vec<String> {
    let mut options = Vec::new();
    let mut put = |name: &str, value: String| options.push(format!("--{name}={value}"));
    let method = match settings.method {
        Method::Mmse => "mmse",
        Method::Tv => "tv",
        Method::Tgv => "tgv",
        Method::Subgradient => "subgradient",
    };
    put("method", method.to_owned());
    put("alpha", decimal(settings.tv.alpha));
    put("alpha1", decimal(settings.tgv.alpha1));
    put("alpha0", decimal(settings.tgv.alpha0));
    let (gammas, coupled) = if settings.method == Method::Tgv {
        (&settings.tgv.channel_weights, settings.tgv.coupled)
    } else {
        (&settings.tv.channel_weights, settings.tv.coupled)
    };
    if let Some(gammas) = gammas {
        let values: Vec<String> = gammas.iter().copied().map(decimal).collect();
        put("channel-weights", values.join(","));
    }
    put("channels", (if coupled { "coupled" } else { "apart" }).to_owned());
    let terms = &settings.data;
    let fields: [Field<'_>; 12] = [
        ("mu", &|term| term.mu.map_or_else(|| "rule".to_owned(), decimal)),
        ("mu-scale", &|term| decimal(term.mu_scale)),
        ("mu-power", &|term| decimal(term.mu_power)),
        ("mu-chroma", &|term| decimal(term.mu_chroma)),
        ("weight-power", &|term| decimal(term.power)),
        ("dc-weight", &|term| decimal(term.dc_weight)),
        ("centres", &|term| {
            match term.centres {
                Centres::Mmse => "mmse",
                Centres::Midpoint => "midpoint",
            }
            .to_owned()
        }),
        ("slack", &|term| decimal(term.slack)),
        ("slack-cost", &|term| decimal(term.slack_cost)),
        ("flat-weight", &|term| decimal(term.flat_weight)),
        ("flat-levels", &|term| term.flat_levels.to_string()),
        ("flat-dc", &|term| {
            term.flat_dc.map_or_else(|| "any".to_owned(), |limit| limit.to_string())
        }),
    ];
    for (name, value) in fields {
        if let Some(value) = listed(terms, value) {
            put(name, value);
        }
    }
    let solver = &settings.pdhg;
    if let Some(iterations) = solver.iterations {
        put("iterations", iterations.to_string());
    }
    if let Some(tolerance) = solver.tolerance {
        put("tolerance", decimal(tolerance));
    }
    put("relative-tolerance", decimal(solver.relative_tolerance));
    put("partial-tolerance", decimal(solver.partial_tolerance));
    if let Some(radius) = solver.partial_radius {
        put("partial-radius", decimal(radius));
    }
    if let Some(ratio) = solver.step_ratio {
        put("step-ratio", decimal(ratio));
    }
    if let Some(relaxation) = solver.relaxation {
        put("relaxation", decimal(relaxation));
    }
    put("step-product", decimal(solver.step_product));
    if let Some(norm_squared) = solver.norm_squared {
        put("norm-squared", decimal(norm_squared));
    }
    put("record-every", solver.record_every.to_string());
    if let Some(radius) = solver.free_radius {
        put("free-radius", decimal(radius));
    }
    put("threads", solver.threads.to_string());
    let method = &settings.subgradient;
    put("subgradient-iterations", method.iterations.to_string());
    put("subgradient-step", decimal(method.step));
    put("subgradient-decay", decimal(method.decay));
    put("subgradient-record-every", method.record_every.to_string());
    let read = &settings.read;
    if read.max_pixels != 0 {
        put("max-pixels", read.max_pixels.to_string());
    }
    if read.max_scans != 0 {
        put("max-scans", read.max_scans.to_string());
    }
    let flags = [
        ("no-weight-scaling", !solver.scale_with_weight),
        ("no-momentum", !method.momentum),
        ("warnings-are-errors", read.warnings_are_errors),
    ];
    options.extend(
        flags
            .into_iter()
            .filter(|&(_, on)| on)
            .map(|(name, _)| format!("--{name}")),
    );
    options
}

fn format_of(path: &Path) -> Option<Format> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    match extension.as_str() {
        "tif" | "tiff" => Some(Format::Tiff),
        "png" => Some(Format::Png),
        "pgm" | "ppm" | "pnm" => Some(Format::Pnm),
        _ => None,
    }
}

/// The options of integer samples as they are given: their bits, whether they are
/// dithered, and whether the channels are dithered together.
struct Integers {
    bits: Option<Bits>,
    dithered: Option<bool>,
    together: Option<bool>,
}

impl Integers {
    fn read(reader: &mut Reader<'_>) -> Self {
        Self {
            bits: reader.choice("bits", &[("8", Bits::Eight), ("16", Bits::Sixteen)]),
            dithered: reader.choice("dither", &[("blue-noise", true), ("none", false)]),
            together: reader.choice("dither-channels", &[("apart", false), ("together", true)]),
        }
    }

    /// The errors of options given where a format of binary64 holds no integers, and of
    /// the channels of no dither.
    fn check(&self, format: Format, errors: &mut Vec<String>) {
        if self.bits.is_some() && format == Format::Tiff {
            errors.push("--bits is for PNG and PNM".into());
        }
        if self.dithered.is_some() && format == Format::Tiff {
            errors.push("--dither is for PNG and PNM".into());
        }
        if self.together.is_some() && (format == Format::Tiff || self.dithered == Some(false)) {
            errors.push("--dither-channels is for PNG and PNM with --dither blue-noise".into());
        }
    }

    fn dither(&self) -> Dither {
        match (self.dithered.unwrap_or(true), self.together.unwrap_or(false)) {
            (false, _) => Dither::None,
            (true, false) => Dither::BlueNoise,
            (true, true) => Dither::BlueNoiseTogether,
        }
    }
}

/// zlib's level that `--compression` gives, 0 to 9.
fn compression_of(reader: &mut Reader<'_>) -> Option<u8> {
    let text = reader.text("compression")?.to_owned();
    match text.parse::<u8>() {
        Ok(level) if level <= 9 => Some(level),
        _ => {
            reader
                .errors
                .push(format!("--compression is a whole number from 0 to 9, not {text}"));
            None
        }
    }
}

/// The errors of the settings given with `--project-only` that a projection does not
/// take: all but those of [`PROJECTION_SETTINGS`].
fn refuse_for_projection(given: &Given, errors: &mut Vec<String>) {
    for name in given.values.keys().chain(given.flags.iter()) {
        if !OUTPUT_OPTIONS.contains(&name.as_str()) && !PROJECTION_SETTINGS.contains(&name.as_str()) {
            errors.push(format!(
                "--{name} is not taken with --project-only, which takes --slack and the options of reading"
            ));
        }
    }
}

/// What the arguments (without the program's name) ask for.
///
/// # Errors
///
/// Every option that is refused, one message each.
pub fn parse(arguments: Vec<OsString>) -> Result<Request, Vec<String>> {
    let mut errors = Vec::new();
    let given = split(arguments, &mut errors);
    if given.flags.contains("help") {
        return Ok(Request::Help);
    }
    if given.flags.contains("version") {
        return Ok(Request::Version);
    }
    let mut reader = Reader {
        given: &given,
        errors: &mut errors,
    };
    let settings = settings(&mut reader);
    let format = reader.choice(
        "format",
        &[("tiff", Format::Tiff), ("png", Format::Png), ("pnm", Format::Pnm)],
    );
    let integers = Integers::read(&mut reader);
    let compression = compression_of(&mut reader);
    let orientation = reader
        .choice(
            "orientation",
            &[("apply", Orientation::Apply), ("keep", Orientation::Keep)],
        )
        .unwrap_or(Orientation::Apply);
    let (ycbcr, overwrite, icc) = (reader.flag("ycbcr"), reader.flag("overwrite"), !reader.flag("no-icc"));
    let (verbose, quiet) = (reader.flag("verbose"), reader.flag("quiet"));
    let report = reader.text("report").map(PathBuf::from);
    let picture = reader.text("project-only").map(PathBuf::from);
    if verbose && quiet {
        errors.push("--verbose and --quiet do not go together".into());
    }
    if picture.is_some() {
        refuse_for_projection(&given, &mut errors);
    }
    let mut positional = given.positional.into_iter().map(PathBuf::from);
    let input = positional.next();
    let named = positional.next();
    if positional.next().is_some() {
        errors.push("one INPUT and at most one OUTPUT".into());
    }
    let Some(input) = input else {
        errors.push("an INPUT file to read".into());
        return Err(errors);
    };
    if input == Path::new("-") && picture.as_deref() == Some(Path::new("-")) {
        errors.push("INPUT and PICTURE are not both the standard input".into());
    }
    let format = format
        .or_else(|| named.as_deref().and_then(format_of))
        .unwrap_or(Format::Tiff);
    if ycbcr && format != Format::Tiff {
        errors.push("--ycbcr is for TIFF".into());
    }
    integers.check(format, &mut errors);
    if given.values.contains_key("compression") && format != Format::Png {
        errors.push("--compression is for PNG".into());
    }
    let output = named.unwrap_or_else(|| {
        let extension = match format {
            Format::Tiff => "tif",
            Format::Png => "png",
            Format::Pnm => "pnm",
        };
        if input == Path::new("-") {
            PathBuf::from("-")
        } else {
            input.with_extension(extension)
        }
    });
    if !errors.is_empty() {
        return Err(errors);
    }
    Ok(Request::Run(Box::new(Command {
        input,
        output,
        format,
        bits: integers.bits.unwrap_or(Bits::Eight),
        dither: integers.dither(),
        compression,
        ycbcr,
        orientation,
        icc,
        overwrite,
        settings,
        picture,
        report,
        verbosity: match (verbose, quiet) {
            (true, _) => Verbosity::Verbose,
            (false, true) => Verbosity::Quiet,
            (false, false) => Verbosity::Normal,
        },
    })))
}

fn json_number(value: f64) -> String {
    if value.is_finite() {
        format!("{value:?}")
    } else {
        "null".to_owned()
    }
}

fn json_string(text: &str) -> String {
    let mut quoted = String::from("\"");
    for character in text.chars() {
        match character {
            '"' => quoted.push_str("\\\""),
            '\\' => quoted.push_str("\\\\"),
            '\n' => quoted.push_str("\\n"),
            character if u32::from(character) < 0x20 => {
                let _ = write!(quoted, "\\u{:04x}", u32::from(character));
            }
            character => quoted.push(character),
        }
    }
    quoted.push('"');
    quoted
}

/// Why a solver stopped, as the report and the summary on standard error name it.
fn stop_name(stop: Stop) -> &'static str {
    match stop {
        Stop::Converged => "converged",
        Stop::Iterations => "iterations",
        Stop::Observer => "observer",
        Stop::Stationary => "stationary",
    }
}

/// How the report names the making of the samples: `null` for TIFF, which holds the
/// result itself.
fn dither_json(command: &Command) -> String {
    match (command.format, command.dither) {
        (Format::Tiff, _) => "null".to_owned(),
        (_, Dither::BlueNoise) => json_string("blue-noise"),
        (_, Dither::BlueNoiseTogether) => json_string("blue-noise-together"),
        (_, Dither::None) => json_string("none"),
    }
}

fn json_list(values: &[f64]) -> String {
    let items: Vec<String> = values.iter().map(|&value| json_number(value)).collect();
    format!("[{}]", items.join(", "))
}

/// What the writing of the result did besides: whether it turned the picture,
/// whether the file holds the ICC profile, and its warnings.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Outcome {
    /// Whether the picture was turned upright.
    pub oriented: bool,
    /// Whether the file holds the ICC profile.
    pub icc_profile: bool,
    /// The warnings of the writing.
    pub warnings: Vec<String>,
}

/// The report of a reconstruction, as a JSON object (docs/CLI.md).
#[must_use]
pub fn report(command: &Command, decoded: &Decoded, outcome: &Outcome) -> String {
    let method = match command.settings.method {
        Method::Mmse => "mmse",
        Method::Tv => "tv",
        Method::Tgv => "tgv",
        Method::Subgradient => "subgradient",
    };
    let space = space_name(decoded.color_space);
    let mut text = String::from("{\n");
    let _ = writeln!(text, "  \"version\": {},", json_string(VERSION));
    let _ = writeln!(text, "  \"input\": {},", json_string(&command.input.to_string_lossy()));
    let _ = writeln!(text, "  \"height\": {},", decoded.height);
    let _ = writeln!(text, "  \"width\": {},", decoded.width);
    let _ = writeln!(text, "  \"color_space\": {},", json_string(space));
    let _ = writeln!(text, "  \"bits\": {},", decoded.bits);
    let _ = writeln!(text, "  \"exif_orientation\": {},", decoded.exif_orientation);
    let _ = writeln!(text, "  \"oriented\": {},", outcome.oriented);
    let _ = writeln!(text, "  \"icc_profile\": {},", outcome.icc_profile);
    let _ = writeln!(text, "  \"dither\": {},", dither_json(command));
    let warnings: Vec<String> = outcome.warnings.iter().map(|warning| json_string(warning)).collect();
    let _ = writeln!(text, "  \"warnings\": [{}],", warnings.join(", "));
    let _ = writeln!(text, "  \"method\": {},", json_string(method));
    let settings: Vec<String> = options_of(&command.settings)
        .iter()
        .map(|option| json_string(option))
        .collect();
    let _ = write!(text, "  \"settings\": [{}]", settings.join(", "));
    if let Some(result) = &decoded.result {
        let History {
            iterations,
            seconds,
            primal,
            dual,
            scaling,
            partial_gap,
        } = &result.history;
        let counts: Vec<String> = iterations.iter().map(u64::to_string).collect();
        let _ = write!(
            text,
            ",\n  \"iterations\": {},\n  \"stop\": {},\n  \"records\": {{\n    \"iterations\": [{}],\n    \
             \"seconds\": {},\n    \"primal\": {},\n    \"dual\": {},\n    \"scaling\": {},\n    \
             \"partial_gap\": {}\n  }}",
            result.iterations,
            json_string(stop_name(result.stop)),
            counts.join(", "),
            json_list(seconds),
            json_list(primal),
            json_list(dual),
            json_list(scaling),
            json_list(partial_gap),
        );
    }
    text.push_str("\n}\n");
    text
}

fn read_input(path: &Path) -> Result<Vec<u8>, Error> {
    if path == Path::new("-") {
        let mut data = Vec::new();
        std::io::stdin().read_to_end(&mut data)?;
        Ok(data)
    } else {
        Ok(std::fs::read(path)?)
    }
}

fn write_output(path: &Path, bytes: &[u8], overwrite: bool) -> Result<(), Error> {
    if path == Path::new("-") {
        let mut stdout = std::io::stdout().lock();
        stdout.write_all(bytes)?;
        stdout.flush()?;
        return Ok(());
    }
    if overwrite {
        std::fs::write(path, bytes)?;
    } else {
        let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(path)?;
        file.write_all(bytes)?;
    }
    Ok(())
}

/// The file of the result, as the command asks for it, and what its writing did.
/// A picture to write: its samples, interleaved, its size, the bits whose units they
/// are in, what they are, and what the file says of it.
struct Picture<'a> {
    samples: Cow<'a, [f64]>,
    height: usize,
    width: usize,
    channels: usize,
    bits: u32,
    photometric: Photometric,
    icc_profile: Option<&'a [u8]>,
    exif_orientation: i32,
}

/// The file of a picture, as the command asks for it, turned upright where the
/// command and the picture's orientation say, and whether it was turned. A picture of
/// inks is written as TIFF alone.
fn write_picture(command: &Command, picture: Picture<'_>) -> Result<(Written, bool, bool), (u8, String)> {
    let failed = |error: Error| (3, error.to_string());
    let Picture {
        samples,
        height,
        width,
        channels,
        bits,
        photometric,
        icc_profile,
        exif_orientation,
    } = picture;
    if photometric == Photometric::Inks && command.format != Format::Tiff {
        return Err((
            2,
            "a picture of inks (CMYK) is written as TIFF alone: PNG and PNM hold no inks, and what colour they make is \
             the ICC profile's to say"
                .into(),
        ));
    }
    let turn = command.orientation == Orientation::Apply && !matches!(exif_orientation, 0 | 1);
    let (samples, height, width) = if turn {
        let turned = orientation::oriented(&samples, height, width, channels, exif_orientation).map_err(failed)?;
        (Cow::Owned(turned.samples), turned.height, turned.width)
    } else {
        (samples, height, width)
    };
    let icc_profile = icc_profile.filter(|_| command.icc);
    let depth = Depth {
        sixteen: command.bits == Bits::Sixteen,
        dither: command.dither,
    };
    let written = match command.format {
        Format::Tiff => tiff::float64(&samples, height, width, channels, photometric, icc_profile),
        Format::Png => output::png(
            &samples,
            height,
            width,
            channels,
            bits,
            depth,
            command.compression,
            icc_profile,
        ),
        Format::Pnm => output::pnm(&samples, height, width, channels, bits, depth).map(|bytes| Written {
            bytes,
            warning: if icc_profile.is_some() {
                "PNM holds no ICC profile: the file's is not written".to_owned()
            } else {
                String::new()
            },
        }),
    }
    .map_err(failed)?;
    // Both writers leave out a profile that their check refuses.
    let profile = command.format != Format::Pnm
        && icc_profile.is_some_and(|profile| {
            if photometric == Photometric::Inks {
                tiff::check_inks_icc(profile).is_ok()
            } else {
                crate::png::check_icc(profile, u32::try_from(channels).unwrap_or(u32::MAX)).is_ok()
            }
        });
    Ok((written, turn, profile))
}

/// The file of a JPEG file's result, as the command asks for it, and what its writing
/// did.
fn write(command: &Command, decoded: &Decoded) -> Result<(Written, Outcome), (u8, String)> {
    let (samples, channels, photometric) = if command.ycbcr {
        if decoded.color_space != ColorSpace::YCbCr {
            return Err((2, "--ycbcr is for files in YCbCr".into()));
        }
        // The planes, interleaved as a TIFF of chunky samples holds them.
        let size = decoded.height * decoded.width;
        let mut interleaved = Vec::with_capacity(3 * size);
        for pixel in 0..size {
            for channel in 0..3 {
                interleaved.push(decoded.planes[channel * size + pixel]);
            }
        }
        (Cow::Owned(interleaved), 3, Photometric::YCbCr { bits: decoded.bits })
    } else {
        let photometric = if matches!(decoded.color_space, ColorSpace::Cmyk | ColorSpace::Ycck) {
            Photometric::Inks
        } else {
            Photometric::Plain
        };
        (Cow::Borrowed(decoded.picture.as_slice()), decoded.channels, photometric)
    };
    let (written, oriented, icc_profile) = write_picture(
        command,
        Picture {
            samples,
            height: decoded.height,
            width: decoded.width,
            channels,
            bits: decoded.bits,
            photometric,
            icc_profile: decoded.icc_profile.as_deref(),
            exif_orientation: decoded.exif_orientation,
        },
    )?;
    let outcome = Outcome {
        oriented,
        icc_profile,
        // The reading's, then the writing's.
        warnings: [&decoded.warning, &written.warning]
            .into_iter()
            .filter(|warning| !warning.is_empty())
            .cloned()
            .collect(),
    };
    Ok((written, outcome))
}

/// Runs a command: reads, reconstructs, and writes.
///
/// # Errors
///
/// The status of docs/CLI.md with its message: 1 where the file is not read or not
/// taken, 3 where the result is not written.
pub fn run(command: &Command) -> Result<(), (u8, String)> {
    let data = read_input(&command.input).map_err(|error| (1, format!("{}: {error}", command.input.display())))?;
    if let Some(picture) = &command.picture {
        return run_projection(command, picture, &data);
    }
    let mut verbose = |record: &Record<'_>| {
        eprintln!(
            "{:>6}  gap/sample {:.6e}  primal {:.10e}  dual {:.10e}",
            record.iteration, record.gap, record.primal, record.dual
        );
        ControlFlow::Continue(())
    };
    let observer: Option<&mut crate::pdhg::Observer<'_>> = if command.verbosity == Verbosity::Verbose {
        Some(&mut verbose)
    } else {
        None
    };
    let failed = |error: Error| {
        let status = match error {
            Error::Options(_) => 2,
            _ => 1,
        };
        (status, format!("{}: {error}", command.input.display()))
    };
    if rounded::is_png(&data) {
        return run_rounded(command, Source::Png(&data), observer);
    }
    let image = Image::read(&data, &command.settings.read).map_err(|error| failed(Error::Read(error)))?;
    if image.lossless() {
        return run_rounded(command, Source::Lossless(&image), observer);
    }
    let input = Input::of_image(&image).map_err(failed)?;
    let decoded = decode::solve(&input, &command.settings, observer).map_err(failed)?;
    let (written, outcome) = write(command, &decoded)?;
    write_output(&command.output, &written.bytes, command.overwrite)
        .map_err(|error| (3, format!("{}: {error}", command.output.display())))?;
    if command.verbosity != Verbosity::Quiet {
        for warning in &outcome.warnings {
            eprintln!("unround: {}: {warning}", command.output.display());
        }
    }
    if let Some(path) = &command.report {
        write_output(path, report(command, &decoded, &outcome).as_bytes(), true)
            .map_err(|error| (3, format!("{}: {error}", path.display())))?;
    }
    if command.verbosity != Verbosity::Quiet
        && command.output != Path::new("-")
        && let Some(result) = &decoded.result
    {
        eprintln!(
            "{}: {} iterations, {}",
            command.output.display(),
            result.iterations,
            stop_name(result.stop)
        );
    }
    Ok(())
}

/// The file of a picture of rounded samples' result, as the command asks for it, and
/// what its writing did: a PNG file's is not turned, its orientation is not read; a
/// lossless JPEG file's is, as a JPEG file's.
fn write_rounded(command: &Command, reconstructed: &Reconstructed) -> Result<(Written, Outcome), (u8, String)> {
    let photometric = if matches!(reconstructed.color_space, ColorSpace::Cmyk | ColorSpace::Ycck) {
        Photometric::Inks
    } else {
        Photometric::Plain
    };
    let (written, oriented, icc_profile) = write_picture(
        command,
        Picture {
            samples: Cow::Borrowed(reconstructed.picture.as_slice()),
            height: reconstructed.height,
            width: reconstructed.width,
            channels: reconstructed.channels,
            bits: reconstructed.bits,
            photometric,
            icc_profile: reconstructed.icc_profile.as_deref(),
            exif_orientation: reconstructed.exif_orientation,
        },
    )?;
    let warnings = [&reconstructed.warning, &written.warning]
        .into_iter()
        .filter(|warning| !warning.is_empty())
        .cloned()
        .collect();
    Ok((
        written,
        Outcome {
            oriented,
            icc_profile,
            warnings,
        },
    ))
}

/// The report of a PNG file's reconstruction, as a JSON object (docs/CLI.md): that of
/// a JPEG file's, with the colours' records, and the alpha's iterations and stop.
fn report_rounded(command: &Command, reconstructed: &Reconstructed, outcome: &Outcome) -> String {
    let space = space_name(reconstructed.color_space);
    let method = match command.settings.method {
        Method::Tv => "tv",
        _ => "tgv",
    };
    let format = match reconstructed.origin {
        rounded::Origin::Png => "png",
        rounded::Origin::Lossless => "jpeg",
    };
    let mut text = String::from("{\n");
    let _ = writeln!(text, "  \"version\": {},", json_string(VERSION));
    let _ = writeln!(text, "  \"input\": {},", json_string(&command.input.to_string_lossy()));
    let _ = writeln!(text, "  \"input_format\": {},", json_string(format));
    let _ = writeln!(text, "  \"height\": {},", reconstructed.height);
    let _ = writeln!(text, "  \"width\": {},", reconstructed.width);
    let _ = writeln!(text, "  \"color_space\": {},", json_string(space));
    let _ = writeln!(text, "  \"bits\": {},", reconstructed.bits);
    if reconstructed.origin == rounded::Origin::Lossless {
        let _ = writeln!(text, "  \"point_transform\": {},", reconstructed.point_transform);
    }
    let _ = writeln!(text, "  \"alpha\": {},", reconstructed.alpha.is_some());
    let _ = writeln!(text, "  \"exif_orientation\": {},", reconstructed.exif_orientation);
    let _ = writeln!(text, "  \"oriented\": {},", outcome.oriented);
    let _ = writeln!(text, "  \"icc_profile\": {},", outcome.icc_profile);
    let _ = writeln!(text, "  \"dither\": {},", dither_json(command));
    let warnings: Vec<String> = outcome.warnings.iter().map(|warning| json_string(warning)).collect();
    let _ = writeln!(text, "  \"warnings\": [{}],", warnings.join(", "));
    let _ = writeln!(text, "  \"method\": {},", json_string(method));
    let settings: Vec<String> = options_of(&command.settings)
        .iter()
        .map(|option| json_string(option))
        .collect();
    let _ = writeln!(text, "  \"settings\": [{}],", settings.join(", "));
    if let Some(alpha) = &reconstructed.alpha {
        let _ = writeln!(
            text,
            "  \"alpha_solver\": {{\"iterations\": {}, \"stop\": {}}},",
            alpha.iterations,
            json_string(stop_name(alpha.stop))
        );
    }
    let colours = &reconstructed.colours;
    let History {
        iterations,
        seconds,
        primal,
        dual,
        scaling,
        partial_gap,
    } = &colours.history;
    let counts: Vec<String> = iterations.iter().map(u64::to_string).collect();
    let _ = write!(
        text,
        "  \"iterations\": {},\n  \"stop\": {},\n  \"records\": {{\n    \"iterations\": [{}],\n    \
         \"seconds\": {},\n    \"primal\": {},\n    \"dual\": {},\n    \"scaling\": {},\n    \
         \"partial_gap\": {}\n  }}",
        colours.iterations,
        json_string(stop_name(colours.stop)),
        counts.join(", "),
        json_list(seconds),
        json_list(primal),
        json_list(dual),
        json_list(scaling),
        json_list(partial_gap),
    );
    text.push_str("\n}\n");
    text
}

/// A picture of rounded samples: a PNG file's bytes, or a lossless JPEG file read.
#[derive(Clone, Copy)]
enum Source<'a> {
    Png(&'a [u8]),
    Lossless(&'a Image),
}

/// Runs a command on a picture of rounded samples, a PNG file or a lossless JPEG file:
/// reconstructs it within the intervals of its samples, and writes the result.
fn run_rounded(
    command: &Command,
    source: Source<'_>,
    observer: Option<&mut crate::pdhg::Observer<'_>>,
) -> Result<(), (u8, String)> {
    if command.ycbcr {
        return Err((2, "--ycbcr is for JPEG files of the DCT in YCbCr".into()));
    }
    let reconstructed = match source {
        Source::Png(data) => rounded::reconstruct(data, &command.settings, observer),
        Source::Lossless(image) => rounded::reconstruct_lossless(image, &command.settings, observer),
    }
    .map_err(|error| {
        let status = match error {
            Error::Options(_) => 2,
            _ => 1,
        };
        (status, format!("{}: {error}", command.input.display()))
    })?;
    let (written, outcome) = write_rounded(command, &reconstructed)?;
    write_output(&command.output, &written.bytes, command.overwrite)
        .map_err(|error| (3, format!("{}: {error}", command.output.display())))?;
    if command.verbosity != Verbosity::Quiet {
        for warning in &outcome.warnings {
            eprintln!("unround: {}: {warning}", command.output.display());
        }
    }
    if let Some(path) = &command.report {
        write_output(path, report_rounded(command, &reconstructed, &outcome).as_bytes(), true)
            .map_err(|error| (3, format!("{}: {error}", path.display())))?;
    }
    if command.verbosity != Verbosity::Quiet && command.output != Path::new("-") {
        let colours = &reconstructed.colours;
        eprintln!(
            "{}: {} iterations, {}",
            command.output.display(),
            colours.iterations,
            stop_name(colours.stop)
        );
        if let Some(alpha) = &reconstructed.alpha {
            eprintln!(
                "{}: alpha: {} iterations, {}",
                command.output.display(),
                alpha.iterations,
                stop_name(alpha.stop)
            );
        }
    }
    Ok(())
}

/// The samples of a PNG file's levels in the units of samples of `target` bits, 0 to
/// `2^t - 1`: level `v` of `bits` bits is the double nearest to
/// `v (2^t - 1) / (2^bits - 1)`, a quotient of integers that doubles hold, which the
/// division rounds once (and nothing where the bits are the same).
fn scaled(levels: &[u16], bits: u32, target: u32) -> Vec<f64> {
    let top = f64::from((1_u32 << bits) - 1);
    let range = (1_u32 << target) - 1;
    levels
        .iter()
        .map(|&level| f64::from(u32::from(level) * range) / top)
        .collect()
}

/// `PICTURE` as a projection takes it (docs/CLI.md): its samples as the file stores
/// the picture, of the file's channels, interleaved, and the first warning of its
/// reading; status 1 where it is not read, or not taken.
/// What a picture to project is measured against: the file's size, the bits of its
/// samples, its channels and its EXIF orientation.
struct Target {
    height: usize,
    width: usize,
    bits: u32,
    channels: usize,
    exif_orientation: i32,
}

impl Target {
    fn of_input(input: &Input) -> Self {
        Self {
            height: input.height,
            width: input.width,
            bits: input.bits,
            channels: picture::channels_of(input),
            exif_orientation: input.exif_orientation,
        }
    }
}

fn picture_of(command: &Command, path: &Path, input: &Target) -> Result<(Vec<f64>, String), (u8, String)> {
    let not_taken = |message: String| (1, format!("{}: {message}", path.display()));
    let data = read_input(path).map_err(|error| not_taken(error.to_string()))?;
    if !rounded::is_png(&data) {
        return Err(not_taken("the picture to project is a PNG file".into()));
    }
    let png = crate::png::read(&data, command.settings.read.max_pixels)
        .map_err(|error| not_taken(format!("the picture is not read: {error}")))?;
    let channels = input.channels;
    if channels == 4 {
        return Err(not_taken(
            "a picture of inks is not taken: the picture to project is a PNG file, which holds no inks".into(),
        ));
    }
    let levels = match (usize::try_from(png.channels).unwrap_or(0), channels) {
        (1, 1) | (3, 3) => png.samples,
        (3, 1)
            if png
                .samples
                .as_chunks::<3>()
                .0
                .iter()
                .all(|&[red, green, blue]| red == green && green == blue) =>
        {
            png.samples.iter().step_by(3).copied().collect()
        }
        (2 | 4, _) => return Err(not_taken("a picture with alpha is not a JPEG file's".into())),
        (_, 1) => {
            return Err(not_taken(
                "a greyscale file's picture is grey, or RGB of three channels alike".into(),
            ));
        }
        _ => return Err(not_taken("a colour file's picture is RGB".into())),
    };
    // The picture is turned as the result is.
    let orientation = input.exif_orientation;
    let turn = command.orientation == Orientation::Apply && !matches!(orientation, 0 | 1);
    let transposed = orientation::transposes(orientation);
    let (height, width) = if turn && transposed {
        (input.width, input.height)
    } else {
        (input.height, input.width)
    };
    let size = (
        usize::try_from(png.height).unwrap_or(0),
        usize::try_from(png.width).unwrap_or(0),
    );
    if size != (height, width) {
        let hint = if transposed && size == (width, height) {
            if turn {
                ", as the file stores it, which --orientation keep takes"
            } else {
                ", turned upright, which --orientation apply takes"
            }
        } else {
            ""
        };
        return Err(not_taken(format!(
            "a picture of the file is {height} x {width} pixels, not {} x {}{hint}",
            size.0, size.1
        )));
    }
    let samples = scaled(&levels, png.bits, input.bits);
    if !turn {
        return Ok((samples, png.warning));
    }
    let stored = orientation::oriented(&samples, height, width, channels, orientation::inverse(orientation))
        .map_err(|error| not_taken(error.to_string()))?;
    Ok((stored.samples, png.warning))
}

/// The name of a colour space in a report.
fn space_name(space: ColorSpace) -> &'static str {
    match space {
        ColorSpace::Grayscale => "grayscale",
        ColorSpace::YCbCr => "ycbcr",
        ColorSpace::Rgb => "rgb",
        ColorSpace::Cmyk => "cmyk",
        ColorSpace::Ycck => "ycck",
        ColorSpace::Other => "other",
    }
}

/// The names of a file's components on standard error: none of a greyscale file's.
fn component_names(space: ColorSpace) -> &'static [&'static str] {
    match space {
        ColorSpace::Grayscale | ColorSpace::Other => &[""],
        ColorSpace::YCbCr => &["Y", "Cb", "Cr"],
        ColorSpace::Rgb => &["R", "G", "B"],
        ColorSpace::Cmyk => &["C", "M", "Y", "K"],
        ColorSpace::Ycck => &["Y", "Cb", "Cr", "K"],
    }
}

/// What standard error says of a component's excess.
fn excess_line(output: &Path, name: &str, summary: &Summary, lossless: bool) -> String {
    let (values, unit) = if lossless {
        ("samples", "levels")
    } else {
        ("coefficients", "steps")
    };
    let mut line = format!("{}: ", output.display());
    if !name.is_empty() {
        let _ = write!(line, "{name}: ");
    }
    let _ = write!(
        line,
        "{} of {} {values} of the picture lay outside their intervals",
        summary.outside, summary.count
    );
    if summary.outside > 0 {
        let _ = write!(line, ", by at most {:.3e} {unit}", summary.largest);
    }
    line
}

/// What a projection's report and standard error say of the file projected onto.
struct Projected<'a> {
    height: usize,
    width: usize,
    color_space: ColorSpace,
    bits: u32,
    exif_orientation: i32,
    lossless: bool,
    warning: &'a str,
}

/// The report of a projection, as a JSON object (docs/CLI.md): the picture, the
/// settings taken, and the excess of each component, in place of a solver's.
fn report_projection(
    command: &Command,
    picture: &Path,
    decoded: &Projected<'_>,
    summaries: &[Summary],
    outcome: &Outcome,
) -> String {
    let space = space_name(decoded.color_space);
    let mut text = String::from("{\n");
    let _ = writeln!(text, "  \"version\": {},", json_string(VERSION));
    let _ = writeln!(text, "  \"input\": {},", json_string(&command.input.to_string_lossy()));
    let _ = writeln!(text, "  \"picture\": {},", json_string(&picture.to_string_lossy()));
    let _ = writeln!(text, "  \"height\": {},", decoded.height);
    let _ = writeln!(text, "  \"width\": {},", decoded.width);
    let _ = writeln!(text, "  \"color_space\": {},", json_string(space));
    let _ = writeln!(text, "  \"bits\": {},", decoded.bits);
    let _ = writeln!(text, "  \"exif_orientation\": {},", decoded.exif_orientation);
    let _ = writeln!(text, "  \"oriented\": {},", outcome.oriented);
    let _ = writeln!(text, "  \"icc_profile\": {},", outcome.icc_profile);
    let _ = writeln!(text, "  \"dither\": {},", dither_json(command));
    let warnings: Vec<String> = outcome.warnings.iter().map(|warning| json_string(warning)).collect();
    let _ = writeln!(text, "  \"warnings\": [{}],", warnings.join(", "));
    let _ = writeln!(text, "  \"method\": \"projection\",");
    let settings: Vec<String> = options_of(&command.settings)
        .iter()
        .filter(|option| {
            let name = option.trim_start_matches('-');
            PROJECTION_SETTINGS.contains(&name.split_once('=').map_or(name, |(name, _)| name))
        })
        .map(|option| json_string(option))
        .collect();
    let _ = writeln!(text, "  \"settings\": [{}],", settings.join(", "));
    let components: Vec<String> = summaries
        .iter()
        .map(|summary| {
            format!(
                "{{\"{}\": {}, \"outside\": {}, \"largest\": {}}}",
                if decoded.lossless { "samples" } else { "coefficients" },
                summary.count,
                summary.outside,
                json_number(summary.largest)
            )
        })
        .collect();
    let _ = write!(text, "  \"excess\": [{}]", components.join(", "));
    text.push_str("\n}\n");
    text
}

/// Runs a command of `--project-only` (docs/CLI.md): reads the JPEG file and the
/// picture, projects the picture onto the file's intervals, and writes the result.
fn run_projection(command: &Command, picture_path: &Path, data: &[u8]) -> Result<(), (u8, String)> {
    let named = |error: Error| {
        let status = match error {
            Error::Options(_) => 2,
            _ => 1,
        };
        (status, format!("{}: {error}", command.input.display()))
    };
    if rounded::is_png(data) {
        return Err((
            2,
            format!(
                "{}: --project-only projects onto the intervals of a JPEG file, not of a PNG file",
                command.input.display()
            ),
        ));
    }
    let image = Image::read(data, &command.settings.read).map_err(|error| named(Error::Read(error)))?;
    if image.lossless() {
        return run_lossless_projection(command, picture_path, &image);
    }
    let input = Input::of_image(&image).map_err(named)?;
    let (samples, warning) = picture_of(command, picture_path, &Target::of_input(&input))?;
    let projection =
        picture::project(&input, &command.settings, &samples, picture::channels_of(&input)).map_err(named)?;
    let (written, outcome) = write(command, &projection.decoded)?;
    let decoded = &projection.decoded;
    let projected = Projected {
        height: decoded.height,
        width: decoded.width,
        color_space: decoded.color_space,
        bits: decoded.bits,
        exif_orientation: decoded.exif_orientation,
        lossless: false,
        warning: &decoded.warning,
    };
    finish_projection(
        command,
        picture_path,
        (&written, outcome, &warning),
        &projected,
        &projection.excess,
    )
}

/// Runs a command of `--project-only` onto a lossless file: the picture's components
/// clipped to the intervals of its samples.
fn run_lossless_projection(command: &Command, picture_path: &Path, image: &Image) -> Result<(), (u8, String)> {
    let named = |error: Error| {
        let status = match error {
            Error::Options(_) => 2,
            _ => 1,
        };
        (status, format!("{}: {error}", command.input.display()))
    };
    let channels = match image.color_space() {
        ColorSpace::Grayscale => 1,
        ColorSpace::Cmyk | ColorSpace::Ycck => 4,
        _ => 3,
    };
    let target = Target {
        height: usize::try_from(image.height()).unwrap_or(0),
        width: usize::try_from(image.width()).unwrap_or(0),
        bits: u32::from(image.precision()),
        channels,
        exif_orientation: i32::from(image.exif_orientation()),
    };
    let (samples, warning) = picture_of(command, picture_path, &target)?;
    let clipped = picture::project_lossless(image, &command.settings, &samples, channels).map_err(named)?;
    let (written, oriented, icc_profile) = write_picture(
        command,
        Picture {
            samples: Cow::Borrowed(clipped.picture.as_slice()),
            height: clipped.height,
            width: clipped.width,
            channels: clipped.channels,
            bits: clipped.bits,
            photometric: Photometric::Plain,
            icc_profile: clipped.icc_profile.as_deref(),
            exif_orientation: clipped.exif_orientation,
        },
    )?;
    let outcome = Outcome {
        oriented,
        icc_profile,
        warnings: [&clipped.warning, &written.warning]
            .into_iter()
            .filter(|warning| !warning.is_empty())
            .cloned()
            .collect(),
    };
    let projected = Projected {
        height: clipped.height,
        width: clipped.width,
        color_space: clipped.color_space,
        bits: clipped.bits,
        exif_orientation: clipped.exif_orientation,
        lossless: true,
        warning: &clipped.warning,
    };
    finish_projection(
        command,
        picture_path,
        (&written, outcome, &warning),
        &projected,
        &clipped.excess,
    )
}

/// Writes a projection's file and report, and says on standard error its warnings and
/// how much of each component lay outside its intervals. The picture's warning comes
/// after the file's own, and before the writing's.
fn finish_projection(
    command: &Command,
    picture_path: &Path,
    (written, mut outcome, warning): (&Written, Outcome, &str),
    projected: &Projected<'_>,
    excess: &[Vec<f64>],
) -> Result<(), (u8, String)> {
    if !warning.is_empty() {
        let at = usize::from(!projected.warning.is_empty());
        outcome
            .warnings
            .insert(at, format!("{}: {warning}", picture_path.display()));
    }
    write_output(&command.output, &written.bytes, command.overwrite)
        .map_err(|error| (3, format!("{}: {error}", command.output.display())))?;
    if command.verbosity != Verbosity::Quiet {
        for warning in &outcome.warnings {
            eprintln!("unround: {}: {warning}", command.output.display());
        }
    }
    let summaries: Vec<Summary> = excess.iter().map(|values| picture::summary(values)).collect();
    if let Some(path) = &command.report {
        let report = report_projection(command, picture_path, projected, &summaries, &outcome);
        write_output(path, report.as_bytes(), true).map_err(|error| (3, format!("{}: {error}", path.display())))?;
    }
    if command.verbosity != Verbosity::Quiet && command.output != Path::new("-") {
        for (name, summary) in component_names(projected.color_space).iter().zip(&summaries) {
            eprintln!("{}", excess_line(&command.output, name, summary, projected.lossless));
        }
    }
    Ok(())
}

/// The program on these arguments, without the program's name: its exit status
/// (docs/CLI.md).
#[must_use]
pub fn main_with(arguments: Vec<OsString>) -> u8 {
    match parse(arguments) {
        Ok(Request::Help) => {
            print!("{HELP}");
            0
        }
        Ok(Request::Version) => {
            println!("{VERSION}");
            0
        }
        Ok(Request::Run(command)) => match run(&command) {
            Ok(()) => 0,
            Err((status, message)) => {
                eprintln!("unround: {message}");
                status
            }
        },
        Err(errors) => {
            for error in errors {
                eprintln!("unround: {error}");
            }
            eprintln!("unround: --help gives the options");
            2
        }
    }
}

/// The program: the arguments of the process, and its exit status, which is
/// `#[must_use]` as `ExitCode` is.
pub fn main() -> ExitCode {
    ExitCode::from(main_with(std::env::args_os().skip(1).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Tgv, Tv};
    use crate::{pdhg, subgradient};

    fn arguments(text: &str) -> Vec<OsString> {
        text.split_whitespace().map(OsString::from).collect()
    }

    #[test]
    #[expect(clippy::float_cmp, reason = "values are read as they are written")]
    fn the_options_reach_the_settings() {
        let Ok(Request::Run(command)) = parse(arguments(
            "--method tv --alpha 2 --mu 0.01,rule,0.5 --mu-scale 9 --mu-chroma 0.5 --centres midpoint --slack 0.5 \
             --flat-weight 0.2 --flat-levels 1,0,63 --flat-dc 1,any,2 --iterations 300 --tolerance=1e-5 --relaxation 1.5 \
             --record-every 5 \
             --no-weight-scaling in.jpg out.tif",
        )) else {
            panic!("the arguments are taken");
        };
        assert_eq!(command.settings.method, Method::Tv);
        assert_eq!(command.settings.tv.alpha, 2.0);
        assert_eq!(command.settings.data.len(), 3);
        assert_eq!(command.settings.data[0].mu, Some(0.01));
        assert_eq!(command.settings.data[1].mu, None);
        assert_eq!(command.settings.data[1].mu_scale, 9.0);
        assert_eq!(command.settings.data[1].mu_chroma, 0.5);
        assert_eq!(command.settings.data[2].centres, Centres::Midpoint);
        assert_eq!(command.settings.data[2].slack, 0.5);
        assert!(command.settings.data.iter().all(|term| term.flat_weight == 0.2));
        let counts: Vec<u32> = command.settings.data.iter().map(|term| term.flat_levels).collect();
        assert_eq!(counts, [1, 0, 63]);
        let bounds: Vec<Option<u32>> = command.settings.data.iter().map(|term| term.flat_dc).collect();
        assert_eq!(bounds, [Some(1), None, Some(2)]);
        assert_eq!(command.settings.pdhg.iterations, Some(300));
        assert_eq!(command.settings.pdhg.tolerance, Some(1e-5));
        assert_eq!(command.settings.pdhg.relaxation, Some(1.5));
        assert_eq!(command.settings.pdhg.record_every, 5);
        assert!(!command.settings.pdhg.scale_with_weight);
        assert_eq!(command.format, Format::Tiff);
        assert_eq!(command.output, PathBuf::from("out.tif"));
    }

    #[test]
    fn every_refused_option_is_named() {
        let Err(errors) = parse(arguments(
            "--alpha0 -1 --relaxation 2 --mu 1,2 --slack 0,0,0 --bogus --iterations x --alpha 1 --alpha 3 \
             --flat-weight -1 --flat-levels 64 --flat-dc -1 in.jpg",
        )) else {
            panic!("the arguments are refused");
        };
        let all = errors.join("\n");
        for fragment in [
            "--alpha0 is positive",
            "--relaxation is in (0, 2)",
            "one length",
            "unknown option --bogus",
            "--iterations is a whole number",
            "--alpha is given twice",
            "--flat-weight is at least 0 and finite, not -1",
            "--flat-levels is an integer from 0 to 63, not 64",
            "--flat-dc is a whole number or any, not -1",
        ] {
            assert!(all.contains(fragment), "{fragment} in {all}");
        }
    }

    #[test]
    fn the_settings_alone_are_the_command_line_s() {
        let settings = settings_of(arguments("--method tv --mu 0.5")).expect("settings");
        assert_eq!(settings.method, Method::Tv);
        assert_eq!(settings.data[0].mu, Some(0.5));
        let errors = settings_of(arguments("--format pnm --alpha 0 in.jpg")).expect_err("refused");
        let all = errors.join("\n");
        for fragment in [
            "--format is an option of the command line",
            "--alpha is positive",
            "without files",
        ] {
            assert!(all.contains(fragment), "{fragment} in {all}");
        }
    }

    #[test]
    fn a_projection_takes_the_slack_and_the_reading_alone() {
        let Ok(Request::Run(command)) = parse(arguments(
            "--project-only made.png --slack 0.5,0,0 --max-pixels 100 --warnings-are-errors --format png in.jpg",
        )) else {
            panic!("the arguments are taken");
        };
        assert_eq!(command.picture, Some(PathBuf::from("made.png")));
        let slacks: Vec<f64> = command.settings.data.iter().map(|term| term.slack).collect();
        assert_eq!(slacks, [0.5, 0.0, 0.0]);
        assert_eq!(command.settings.read.max_pixels, 100);
        assert_eq!(command.output, PathBuf::from("in.png"));
        let Ok(Request::Run(command)) = parse(arguments("in.jpg")) else {
            panic!("the arguments are taken");
        };
        assert_eq!(command.picture, None);
        let Err(errors) = parse(arguments(
            "--project-only made.png --mu 0.1 --no-momentum --tolerance 1 --orientation keep in.jpg",
        )) else {
            panic!("the arguments are refused");
        };
        let all = errors.join("\n");
        for name in ["--mu", "--no-momentum", "--tolerance"] {
            let fragment = format!("{name} is not taken with --project-only");
            assert!(all.contains(&fragment), "{fragment} in {all}");
        }
        assert!(!all.contains("--orientation"), "{all}");
        let Err(errors) = parse(arguments("--project-only - -")) else {
            panic!("the arguments are refused");
        };
        assert!(errors.join("\n").contains("not both the standard input"), "{errors:?}");
        // It is an option of the command line, not a setting.
        assert!(settings_of(arguments("--project-only made.png")).is_err());
    }

    fn given_back(settings: &Settings) -> Result<Settings, Vec<String>> {
        settings_of(options_of(settings).into_iter().map(OsString::from).collect())
    }

    #[test]
    fn the_options_of_settings_give_them_back() {
        assert_eq!(given_back(&Settings::default()), Ok(Settings::default()));
        let gammas = Some(vec![1.0, 1e-7, 3.0]);
        let settings = Settings {
            method: Method::Tv,
            data: vec![
                DataTerm {
                    mu: None,
                    mu_scale: 2.5e-3,
                    ..DataTerm::default()
                },
                DataTerm {
                    mu: Some(1e300),
                    mu_power: -0.5,
                    mu_chroma: 0.1 + 0.2,
                    slack: 0.5,
                    dc_weight: 3.0,
                    centres: Centres::Mmse,
                    power: 1.0,
                    slack_cost: 7.0,
                    flat_weight: 0.1 + 0.2,
                    flat_levels: 5,
                    flat_dc: Some(7),
                    ..DataTerm::default()
                },
                DataTerm::default(),
            ],
            tv: Tv {
                alpha: 0.1 + 0.2,
                channel_weights: gammas.clone(),
                coupled: false,
            },
            tgv: Tgv {
                alpha1: 1.0 / 3.0,
                alpha0: 5e-324,
                channel_weights: gammas,
                coupled: false,
            },
            pdhg: pdhg::Options {
                iterations: Some(12_345),
                tolerance: Some(0.0),
                relative_tolerance: 1e-4,
                partial_tolerance: 0.0,
                step_ratio: Some(f64::MIN_POSITIVE),
                relaxation: Some(1.0 - f64::EPSILON / 2.0),
                step_product: 0.5,
                norm_squared: Some(8.5),
                scale_with_weight: false,
                record_every: 0,
                partial_radius: None,
                free_radius: Some(300.0),
                threads: 3,
            },
            subgradient: subgradient::Options {
                iterations: 7,
                record_every: 3,
                step: 0.25,
                decay: 0.0,
                momentum: false,
            },
            read: unround_jpeg::Options {
                max_pixels: 1 << 20,
                max_scans: 9,
                warnings_are_errors: true,
            },
        };
        assert_eq!(given_back(&settings), Ok(settings));
        let tgv = Settings {
            method: Method::Tgv,
            pdhg: pdhg::Options {
                partial_radius: Some(20.0),
                partial_tolerance: 1e-2,
                ..pdhg::Options::default()
            },
            ..Settings::default()
        };
        assert_eq!(given_back(&tgv), Ok(tgv));
    }

    #[test]
    fn the_output_follows_the_input_and_the_format() {
        let Ok(Request::Run(command)) = parse(arguments("--format pnm --bits 16 picture.jpg")) else {
            panic!("the arguments are taken");
        };
        assert_eq!(command.output, PathBuf::from("picture.pnm"));
        assert_eq!(command.bits, Bits::Sixteen);
        assert_eq!(command.orientation, Orientation::Apply);
        assert!(command.icc);
        assert_eq!(parse(arguments("--version")), Ok(Request::Version));
        assert!(parse(arguments("--ycbcr --format pnm in.jpg")).is_err());

        let Ok(Request::Run(command)) = parse(arguments(
            "--compression 9 --bits 16 --orientation keep --no-icc picture.jpg out.PNG",
        )) else {
            panic!("the arguments are taken");
        };
        assert_eq!(command.format, Format::Png);
        assert_eq!(command.compression, Some(9));
        assert_eq!(command.orientation, Orientation::Keep);
        assert!(!command.icc);
        let Ok(Request::Run(command)) = parse(arguments("--format png picture.jpg")) else {
            panic!("the arguments are taken");
        };
        assert_eq!(command.output, PathBuf::from("picture.png"));
        assert_eq!(command.compression, None);
        let Ok(Request::Run(command)) = parse(arguments("picture.jpg")) else {
            panic!("the arguments are taken");
        };
        assert_eq!(
            (command.format, command.output),
            (Format::Tiff, PathBuf::from("picture.tif"))
        );
        let Err(errors) = parse(arguments(
            "--compression 10 --orientation upright --bits 16 in.jpg out.tif",
        )) else {
            panic!("the arguments are refused");
        };
        let all = errors.join("\n");
        for fragment in [
            "--compression is a whole number from 0 to 9",
            "--orientation is one of apply, keep",
            "--compression is for PNG",
            "--bits is for PNG and PNM",
        ] {
            assert!(all.contains(fragment), "{fragment} in {all}");
        }
    }

    #[test]
    fn the_samples_are_dithered_unless_asked_otherwise() {
        let dither_of = |text: &str| match parse(arguments(text)) {
            Ok(Request::Run(command)) => command.dither,
            other => panic!("{text}: {other:?}"),
        };
        assert_eq!(dither_of("in.jpg out.png"), Dither::BlueNoise);
        assert_eq!(dither_of("in.jpg out.tif"), Dither::BlueNoise);
        assert_eq!(dither_of("--dither blue-noise in.jpg out.ppm"), Dither::BlueNoise);
        assert_eq!(
            dither_of("--dither-channels together in.jpg out.png"),
            Dither::BlueNoiseTogether
        );
        assert_eq!(dither_of("--dither none --bits 16 in.jpg out.png"), Dither::None);
        let Err(errors) = parse(arguments(
            "--dither ordered --dither-channels together --dither-channels apart in.jpg out.png",
        )) else {
            panic!("the arguments are refused");
        };
        let all = errors.join("\n");
        assert!(
            all.contains("--dither is one of blue-noise, none, not ordered"),
            "{all}"
        );
        let misplaced = "--dither-channels is for PNG and PNM";
        for (text, fragment) in [
            ("--dither none in.jpg out.tif", "--dither is for PNG and PNM"),
            ("--dither none --dither-channels apart in.jpg out.png", misplaced),
            ("--dither-channels apart in.jpg out.tif", misplaced),
        ] {
            let Err(errors) = parse(arguments(text)) else {
                panic!("{text} is refused");
            };
            assert!(errors.join("\n").contains(fragment), "{fragment} in {errors:?}");
        }
        // They are options of the command line, not settings.
        let Err(errors) = settings_of(arguments("--dither none")) else {
            panic!("--dither is not a setting");
        };
        assert!(errors[0].contains("an option of the command line"), "{errors:?}");
    }
}
