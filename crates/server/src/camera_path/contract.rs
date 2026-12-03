//! The camera-path preset contract: the field checks and the named
//! rejections of `TASK-camera-path-schema`.
//!
//! The preset is JSON, so the model gate's magic BYTES become a magic
//! STRING and the version becomes a field: both are checked before any
//! structural field is read, and every later failure names the field it
//! found wrong.
//!
//! # Why the numbers are read from the RAW text
//!
//! `serde_json` refuses a magnitude outside the `f64` range while it
//! parses, so a parsed `Value` can never hold a non-finite number — the
//! overflowing literal would be reported as a malformed DOCUMENT, with no
//! field to name. Reading the raw JSON text instead (the `raw_value`
//! capture) keeps the offending text with its field: the contract can say
//! which field carried `1e400` and can reject it as the non-finite number
//! it is.

use std::collections::BTreeMap;

use serde_json::value::RawValue;

use super::{CAMERA_PATH_MAGIC, CAMERA_PATH_VERSION};

/// The most keyframes a preset may carry.
pub(crate) const MAX_KEYFRAMES: usize = 100_000;

/// The largest frame rate a preset may declare.
pub(crate) const MAX_FPS: f64 = 1000.0;

/// The largest keyframe time, in seconds.
pub(crate) const MAX_TIME_SECONDS: f64 = 86_400.0;

/// The largest absolute coordinate a preset may name.
pub(crate) const MAX_COORDINATE: f64 = 1.0e6;

/// The fields a preset may carry at the top level.
const TOP_FIELDS: [&str; 4] = ["magic", "version", "fps", "keyframes"];

/// The fields a keyframe may carry.
const KEY_FIELDS: [&str; 3] = ["time", "position", "lookat"];

/// A preset field kept as its raw JSON text.
type RawMap = BTreeMap<String, Box<RawValue>>;

/// One keyframe of a camera path.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Keyframe {
    /// The keyframe time in seconds.
    pub time_seconds: f64,
    /// The camera position `[x, y, z]`.
    pub position: [f64; 3],
    /// The look-at target `[x, y, z]`.
    pub lookat: [f64; 3],
}

/// Everything that can reject a camera-path preset — the gate's whole
/// admission vocabulary. Every variant names the field it is about.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum PathReject {
    /// The bytes are not JSON at all.
    MalformedJson,
    /// The JSON is not an object.
    NotAnObject,
    /// A field the contract does not define is present.
    UnknownField {
        /// The offending field path.
        field: String,
    },
    /// A required field is missing.
    MissingField {
        /// The missing field path.
        field: String,
    },
    /// A field holds the wrong JSON type (or the wrong arity).
    WrongType {
        /// The offending field path.
        field: String,
    },
    /// The magic string is not this contract's.
    BadMagic {
        /// The magic the preset carried.
        found: String,
    },
    /// The contract version is not the one this validator speaks.
    UnsupportedVersion {
        /// The version the preset carried.
        found: u64,
    },
    /// The frame rate is outside `(0, MAX_FPS]`.
    BadFps {
        /// The frame rate the preset carried.
        value: f64,
    },
    /// The path carries no keyframes.
    Empty,
    /// The path carries more keyframes than the limit allows.
    TooManyKeyframes {
        /// The keyframe limit.
        limit: usize,
        /// The number of keyframes found.
        found: usize,
    },
    /// A number is not finite.
    NonFinite {
        /// The offending field path.
        field: String,
    },
    /// A number is outside the contract's bounds.
    OutOfBounds {
        /// The offending field path.
        field: String,
        /// The value found.
        value: f64,
        /// The bound it broke.
        limit: f64,
    },
    /// A keyframe time is negative.
    NegativeTime {
        /// The offending field path.
        field: String,
        /// The value found.
        value: f64,
    },
    /// A keyframe does not advance past the previous one.
    NonMonotonicTime {
        /// The offending field path.
        field: String,
        /// The index of the keyframe.
        index: usize,
    },
}

impl PathReject {
    /// The stable error code for the route layer.
    pub(crate) fn code(&self) -> &'static str {
        match self {
            Self::MalformedJson => "camera_path_malformed_json",
            Self::NotAnObject => "camera_path_not_an_object",
            Self::UnknownField { .. } => "camera_path_unknown_field",
            Self::MissingField { .. } => "camera_path_missing_field",
            Self::WrongType { .. } => "camera_path_wrong_type",
            Self::BadMagic { .. } => "camera_path_bad_magic",
            Self::UnsupportedVersion { .. } => "camera_path_unsupported_version",
            Self::BadFps { .. } => "camera_path_bad_fps",
            Self::Empty => "camera_path_empty",
            Self::TooManyKeyframes { .. } => "camera_path_too_many_keyframes",
            Self::NonFinite { .. } => "camera_path_non_finite",
            Self::OutOfBounds { .. } => "camera_path_out_of_bounds",
            Self::NegativeTime { .. } => "camera_path_negative_time",
            Self::NonMonotonicTime { .. } => "camera_path_non_monotonic_time",
        }
    }

    /// Human-readable detail — always names the field it is about, so a
    /// malformed path fails with the field named.
    pub(crate) fn detail(&self) -> String {
        match self {
            Self::MalformedJson => "the camera path preset is not valid JSON".to_owned(),
            Self::NotAnObject => "the camera path preset is not a JSON object".to_owned(),
            Self::UnknownField { field } => {
                format!("the camera path preset carries the unknown field `{field}`")
            }
            Self::MissingField { field } => {
                format!("the camera path preset is missing the field `{field}`")
            }
            Self::WrongType { field } => {
                format!("the camera path field `{field}` has the wrong type or arity")
            }
            Self::BadMagic { found } => {
                format!("the camera path magic is `{found}`, expected `{CAMERA_PATH_MAGIC}`")
            }
            Self::UnsupportedVersion { found } => {
                format!("the camera path version is {found}, expected {CAMERA_PATH_VERSION}")
            }
            Self::BadFps { value } => {
                format!("the camera path frame rate {value} is outside (0, {MAX_FPS}]")
            }
            Self::Empty => "the camera path carries no keyframes".to_owned(),
            Self::TooManyKeyframes { limit, found } => {
                format!("the camera path carries {found} keyframes, over the limit of {limit}")
            }
            Self::NonFinite { field } => {
                format!("the camera path field `{field}` is not a finite number")
            }
            Self::OutOfBounds {
                field,
                value,
                limit,
            } => {
                format!("the camera path field `{field}` is {value}, outside the bound {limit}")
            }
            Self::NegativeTime { field, value } => {
                format!("the camera path field `{field}` is {value}, but a time cannot be negative")
            }
            Self::NonMonotonicTime { field, index } => format!(
                "the camera path keyframe {index} field `{field}` does not advance past the previous keyframe"
            ),
        }
    }
}

/// Parse and check a camera-path preset.
///
/// Returns the declared frame rate and the keyframes in time order, or the
/// named rejection that stopped the parse.
pub(crate) fn parse(bytes: &[u8]) -> Result<(f64, Vec<Keyframe>), PathReject> {
    let text = std::str::from_utf8(bytes).map_err(|_| PathReject::MalformedJson)?;
    let trimmed = text.trim_start();
    if trimmed.is_empty() {
        return Err(PathReject::MalformedJson);
    }
    let root: RawMap = match serde_json::from_str(text) {
        Ok(root) => root,
        Err(_) if trimmed.starts_with('{') => return Err(PathReject::MalformedJson),
        Err(_) => return Err(PathReject::NotAnObject),
    };
    for field in root.keys() {
        if !TOP_FIELDS.contains(&field.as_str()) {
            return Err(PathReject::UnknownField {
                field: field.clone(),
            });
        }
    }
    let magic = required(&root, "magic", "magic")?;
    let magic = serde_json::from_str::<String>(magic.get()).map_err(|_| PathReject::WrongType {
        field: "magic".to_owned(),
    })?;
    if magic != CAMERA_PATH_MAGIC {
        return Err(PathReject::BadMagic { found: magic });
    }
    let version = required(&root, "version", "version")?;
    let version =
        serde_json::from_str::<u64>(version.get()).map_err(|_| PathReject::WrongType {
            field: "version".to_owned(),
        })?;
    if version != CAMERA_PATH_VERSION {
        return Err(PathReject::UnsupportedVersion { found: version });
    }
    let fps = number(required(&root, "fps", "fps")?, "fps")?;
    if fps <= 0.0 || fps > MAX_FPS {
        return Err(PathReject::BadFps { value: fps });
    }
    let frames = required(&root, "keyframes", "keyframes")?;
    let frames: Vec<RawMap> =
        serde_json::from_str(frames.get()).map_err(|_| PathReject::WrongType {
            field: "keyframes".to_owned(),
        })?;
    if frames.is_empty() {
        return Err(PathReject::Empty);
    }
    if frames.len() > MAX_KEYFRAMES {
        return Err(PathReject::TooManyKeyframes {
            limit: MAX_KEYFRAMES,
            found: frames.len(),
        });
    }
    let mut keyframes = Vec::with_capacity(frames.len());
    let mut previous: Option<f64> = None;
    for (index, frame) in frames.iter().enumerate() {
        let keyframe = parse_keyframe(frame, index)?;
        if let Some(before) = previous
            && keyframe.time_seconds <= before
        {
            return Err(PathReject::NonMonotonicTime {
                field: format!("keyframes[{index}].time"),
                index,
            });
        }
        previous = Some(keyframe.time_seconds);
        keyframes.push(keyframe);
    }
    Ok((fps, keyframes))
}

/// Check one keyframe: its exact field set, its time and its two vectors.
fn parse_keyframe(frame: &RawMap, index: usize) -> Result<Keyframe, PathReject> {
    let scope = format!("keyframes[{index}]");
    for field in frame.keys() {
        if !KEY_FIELDS.contains(&field.as_str()) {
            return Err(PathReject::UnknownField {
                field: format!("{scope}.{field}"),
            });
        }
    }
    let time_field = format!("{scope}.time");
    let time = number(required(frame, "time", &time_field)?, &time_field)?;
    if time < 0.0 {
        return Err(PathReject::NegativeTime {
            field: time_field,
            value: time,
        });
    }
    if time > MAX_TIME_SECONDS {
        return Err(PathReject::OutOfBounds {
            field: time_field,
            value: time,
            limit: MAX_TIME_SECONDS,
        });
    }
    let position = vector(
        frame.get("position").map(AsRef::as_ref),
        &format!("{scope}.position"),
    )?;
    let lookat = vector(
        frame.get("lookat").map(AsRef::as_ref),
        &format!("{scope}.lookat"),
    )?;
    Ok(Keyframe {
        time_seconds: time,
        position,
        lookat,
    })
}

/// Read a required field.
fn required<'a>(map: &'a RawMap, key: &str, name: &str) -> Result<&'a RawValue, PathReject> {
    map.get(key)
        .map(AsRef::as_ref)
        .ok_or_else(|| PathReject::MissingField {
            field: name.to_owned(),
        })
}

/// Read a finite number from its raw JSON text.
///
/// The raw text is the only way to see an overflowing literal: `serde_json`
/// refuses it while parsing, and Rust's own parser saturates it to an
/// infinity, which the contract rejects by name.
fn number(raw: &RawValue, field: &str) -> Result<f64, PathReject> {
    let text = raw.get().trim();
    if text.starts_with('"') {
        return Err(PathReject::WrongType {
            field: field.to_owned(),
        });
    }
    let value = text.parse::<f64>().map_err(|_| PathReject::WrongType {
        field: field.to_owned(),
    })?;
    if !value.is_finite() {
        return Err(PathReject::NonFinite {
            field: field.to_owned(),
        });
    }
    Ok(value)
}

/// Read a three-coordinate vector with every coordinate in bounds.
fn vector(raw: Option<&RawValue>, field: &str) -> Result<[f64; 3], PathReject> {
    let raw = raw.ok_or_else(|| PathReject::MissingField {
        field: field.to_owned(),
    })?;
    let items: Vec<Box<RawValue>> =
        serde_json::from_str(raw.get()).map_err(|_| PathReject::WrongType {
            field: field.to_owned(),
        })?;
    if items.len() != 3 {
        return Err(PathReject::WrongType {
            field: field.to_owned(),
        });
    }
    let mut out = [0.0_f64; 3];
    for (index, item) in items.iter().enumerate() {
        let name = format!("{field}[{index}]");
        let value = number(item.as_ref(), &name)?;
        if value.abs() > MAX_COORDINATE {
            return Err(PathReject::OutOfBounds {
                field: name,
                value,
                limit: MAX_COORDINATE,
            });
        }
        out[index] = value;
    }
    Ok(out)
}
