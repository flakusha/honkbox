//! PBR map-set check for role-tagged workflow templates
//! (`TASK-comfy-texture-workflow-templates`). A template's map set is derived
//! at load, and the maps it produced are held to the landed map-set rules
//! before the bundle manifest is written, so a series that disagrees never
//! publishes.
use super::workflow_templates::{TemplateError, WorkflowOutput};
use honkbox_external_tools::{
    InputMap, MapRole, MapSetReport, check_generated_map_set, validate_map_set,
};

/// A declared output role: a known PBR map role.
pub(crate) fn role(raw: &str) -> Result<MapRole, TemplateError> {
    serde_json::from_value::<MapRole>(serde_json::Value::String(raw.to_owned()))
        .map_err(|_| TemplateError::Invalid("unknown map role"))
}

/// A template's map set: every output tagged with a distinct role, or none.
pub(crate) fn map_set(outputs: &[WorkflowOutput]) -> Result<Option<Vec<MapRole>>, TemplateError> {
    let roles: Vec<Option<MapRole>> = outputs.iter().map(|output| output.role).collect();
    match roles.iter().filter(|role| role.is_some()).count() {
        0 => Ok(None),
        count if count == roles.len() => {
            let maps: Vec<InputMap> = roles
                .into_iter()
                .flatten()
                .map(|role| InputMap {
                    role,
                    path: std::path::PathBuf::new(),
                    colorspace: None,
                })
                .collect();
            validate_map_set(&maps)
                .map_err(|_| TemplateError::Invalid("duplicate map role"))
                .map(|_| maps.into_iter().map(|map| map.role).collect())
                .map(Some)
        }
        _ => Err(TemplateError::Invalid("map roles must cover every output")),
    }
}

/// A PNG header probe: `(width, height, bit depth)`.
pub(crate) type Header = (u32, u32, Option<String>);

/// Read `(width, height, bit depth)` from a PNG `IHDR`; `None` for anything
/// else. The depth is the header's own claim, so a PNG series is checked for
/// depth agreement and nothing is claimed for other bytes.
pub(crate) fn png_header(bytes: &[u8]) -> Option<Header> {
    const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    if bytes.len() < 33 || bytes[..8] != SIGNATURE || &bytes[8..16] != b"\0\0\0\x0dIHDR" {
        return None;
    }
    let word =
        |at: usize| u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
    let (width, height) = (word(16), word(20));
    let depth = bytes[24];
    (width > 0 && height > 0 && [1, 2, 4, 8, 16].contains(&depth))
        .then(|| (width, height, Some(depth.to_string())))
}

/// Check the maps a role-tagged template produced: one per declared output,
/// each a PNG, dimensions and depths agreeing. Every message is already the
/// client-facing reason and names a role, never a host path.
pub(crate) fn validate(
    roles: &[MapRole],
    probed: &[Option<Header>],
) -> Result<MapSetReport, String> {
    if roles.len() != probed.len() {
        return Err(format!(
            "invalid PBR map set: {} map outputs were declared but {} were produced",
            roles.len(),
            probed.len()
        ));
    }
    let maps: Vec<InputMap> = roles
        .iter()
        .map(|&role| InputMap {
            role,
            path: std::path::PathBuf::new(),
            colorspace: None,
        })
        .collect();
    let headers: Vec<Header> = probed
        .iter()
        .zip(roles)
        .map(|(header, role)| {
            header
                .to_owned()
                .ok_or_else(|| format!("invalid PBR map set: {role} output is not a PNG"))
        })
        .collect::<Result<_, _>>()?;
    check_generated_map_set(&maps, &headers).map_err(|error| error.to_string())
}

/// Tag each output row with its map's role, colorspace and dimensions.
pub(crate) fn tag(rows: &mut [serde_json::Value], roles: &[MapRole], probed: &[Option<Header>]) {
    for (row, (role, header)) in rows.iter_mut().zip(roles.iter().zip(probed)) {
        if let Some((width, height, _)) = header {
            row["role"] = serde_json::json!(role.as_str());
            row["colorspace"] = serde_json::json!(role.colorspace().as_str());
            row["width"] = serde_json::json!(width);
            row["height"] = serde_json::json!(height);
        }
    }
}

/// The manifest's `pbr_map_set` record: which required roles the set left
/// out and which roles' depth was never probed, as role names.
pub(crate) fn record(report: &MapSetReport) -> serde_json::Value {
    let names = |roles: &[MapRole]| -> Vec<&'static str> {
        roles.iter().copied().map(MapRole::as_str).collect()
    };
    serde_json::json!({
        "missing_required_maps": names(&report.missing_required_maps),
        "bit_depth_unvalidated": names(&report.bit_depth_unvalidated),
    })
}
