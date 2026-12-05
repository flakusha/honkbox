//! Per-module placement grammar for SD image jobs
//! (`TASK-ash-placement-grammar`): `te=<device>,vae=<device>,diffusion=<device>`
//! with the `all=<device>` shorthand, mirroring the per-module assignment
//! observed in `leejet/stable-diffusion.cpp`
//! (`--backend te=cpu,vae=cuda0,diffusion=vulkan0`, MIT). Method: white-room;
//! no upstream code is copied.
//!
//! The grammar parses and records today; admission stays single-device. A
//! multi-device spread is recorded as requested and admitted onto the one
//! device the process runs its SD pipeline on - nothing is spilled, so the
//! single-device invariant holds. Every refusal is a named
//! [`PlacementError`] whose [`PlacementError::code`] is the wire vocabulary.
//! [`record`] holds the per-job requested/admitted/residency triple.

use std::fmt;

use serde_json::{Value, json};

#[cfg(test)]
#[path = "placement/tests.rs"]
mod tests;

/// Per-job placement record: what was requested, what the single-device
/// policy admitted, and the lease it runs under.
pub mod record;
pub use record::{PlacementAdmission, PlacementRecord, PlacementResidency};

/// SD module a placement assignment can name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlacementModule {
    /// Text encoder (`te`).
    Te,
    /// VAE decoder (`vae`).
    Vae,
    /// Denoising U-Net (`diffusion`).
    Diffusion,
}

impl PlacementModule {
    /// Every module, in grammar order.
    pub const ALL: [Self; 3] = [Self::Te, Self::Vae, Self::Diffusion];

    /// Grammar key of the module.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Te => "te",
            Self::Vae => "vae",
            Self::Diffusion => "diffusion",
        }
    }

    /// The module a grammar key names; `None` for `all` or an unknown key.
    fn parse(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|module| module.name() == key)
    }
}

/// Device a module can be placed on, by grammar spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlacementDevice {
    /// Host memory (`cpu`).
    Cpu,
    /// The first Vulkan device (`vulkan0`).
    Vulkan0,
    /// The first CUDA device (`cuda0`).
    Cuda0,
}

impl PlacementDevice {
    /// Every device the grammar can name.
    pub const ALL: [Self; 3] = [Self::Cpu, Self::Vulkan0, Self::Cuda0];

    /// Grammar spelling of the device.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Vulkan0 => "vulkan0",
            Self::Cuda0 => "cuda0",
        }
    }

    /// The device a grammar spelling names; `None` for any other spelling.
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|device| device.name() == name)
    }
}

/// Per-module device assignments: at most one device per module.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlacementPlan {
    te: Option<PlacementDevice>,
    vae: Option<PlacementDevice>,
    diffusion: Option<PlacementDevice>,
}

impl PlacementPlan {
    /// Parse the placement grammar: comma-separated `<module>=<device>`
    /// assignments with surrounding whitespace tolerated, each module assigned
    /// at most once. `all=<device>` assigns every module; repeating a module
    /// (directly or through `all`) is [`PlacementError::DuplicateModule`].
    pub fn parse(grammar: &str) -> Result<Self, PlacementError> {
        let mut plan = Self::default();
        for assignment in grammar.split(',') {
            let assignment = assignment.trim();
            if assignment.is_empty() {
                return Err(PlacementError::Malformed(assignment.to_owned()));
            }
            let (key, device_name) = assignment
                .split_once('=')
                .ok_or_else(|| PlacementError::Malformed(assignment.to_owned()))?;
            let key = key.trim();
            let device_name = device_name.trim();
            if key.is_empty() || device_name.is_empty() {
                return Err(PlacementError::Malformed(assignment.to_owned()));
            }
            let single = PlacementModule::parse(key);
            if single.is_none() && key != "all" {
                return Err(PlacementError::UnknownModule(key.to_owned()));
            }
            let device = PlacementDevice::parse(device_name).ok_or_else(|| {
                PlacementError::UnknownDevice {
                    key: key.to_owned(),
                    device: device_name.to_owned(),
                }
            })?;
            for module in PlacementModule::ALL {
                if key != "all" && Some(module) != single {
                    continue;
                }
                if plan.slot_mut(module).replace(device).is_some() {
                    return Err(PlacementError::DuplicateModule(module));
                }
            }
        }
        Ok(plan)
    }

    /// The device assigned to `module`, if the plan assigns one.
    pub const fn device(&self, module: PlacementModule) -> Option<PlacementDevice> {
        match module {
            PlacementModule::Te => self.te,
            PlacementModule::Vae => self.vae,
            PlacementModule::Diffusion => self.diffusion,
        }
    }

    /// `true` when the plan names more than one device (a multi-device spread).
    pub fn is_spread(&self) -> bool {
        let mut devices = [self.te, self.vae, self.diffusion].into_iter().flatten();
        let first = devices.next();
        first.is_some() && devices.any(|device| Some(device) != first)
    }

    /// Single-device admission policy for a plan whose process runs its SD
    /// pipeline on `home`. Every module is admitted on `home`: a `te`/`vae`
    /// spread is recorded as requested and pinned, nothing is spilled. An
    /// explicit `diffusion=` or `all=` assignment naming another device is
    /// [`PlacementError::DeviceUnavailable`], because the diffusion device is
    /// the one the whole job is admitted on and this process cannot grant it.
    pub fn admit_single_device(&self, home: PlacementDevice) -> Result<Self, PlacementError> {
        if let Some(device) = self.diffusion
            && device != home
        {
            return Err(PlacementError::DeviceUnavailable { device });
        }
        Ok(Self {
            te: Some(home),
            vae: Some(home),
            diffusion: Some(home),
        })
    }

    /// JSON object of the assignments: module key to device name, with
    /// unassigned modules omitted.
    pub fn to_json(&self) -> Value {
        let mut object = serde_json::Map::new();
        for module in PlacementModule::ALL {
            if let Some(device) = self.device(module) {
                object.insert(module.name().to_owned(), json!(device.name()));
            }
        }
        Value::Object(object)
    }

    /// Decode [`Self::to_json`]; `Err` names the first bad member.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let object = value
            .as_object()
            .ok_or_else(|| "placement plan must be an object".to_owned())?;
        let mut plan = Self::default();
        for module in PlacementModule::ALL {
            let Some(member) = object.get(module.name()) else {
                continue;
            };
            let name = member
                .as_str()
                .ok_or_else(|| format!("placement {} must be a device name", module.name()))?;
            let device = PlacementDevice::parse(name).ok_or_else(|| {
                format!("placement {} names unknown device {name:?}", module.name())
            })?;
            *plan.slot_mut(module) = Some(device);
        }
        Ok(plan)
    }

    fn slot_mut(&mut self, module: PlacementModule) -> &mut Option<PlacementDevice> {
        match module {
            PlacementModule::Te => &mut self.te,
            PlacementModule::Vae => &mut self.vae,
            PlacementModule::Diffusion => &mut self.diffusion,
        }
    }
}

/// Why a placement grammar was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlacementError {
    /// A key that is not `te`, `vae`, `diffusion` or `all`.
    UnknownModule(String),
    /// A module assigned more than once (directly or through `all`).
    DuplicateModule(PlacementModule),
    /// A device outside `cpu`, `vulkan0`, `cuda0`.
    UnknownDevice {
        /// The key that carried the device.
        key: String,
        /// The unknown device spelling.
        device: String,
    },
    /// An assignment that is not `<module>=<device>`.
    Malformed(String),
    /// The diffusion device the request pinned is not the one this process
    /// can admit the whole job on.
    DeviceUnavailable {
        /// The requested diffusion device.
        device: PlacementDevice,
    },
}

impl PlacementError {
    /// Stable wire code of the refusal (`placement_*`).
    pub fn code(&self) -> &'static str {
        match self {
            Self::UnknownModule(_) => "placement_unknown_module",
            Self::DuplicateModule(_) => "placement_duplicate_module",
            Self::UnknownDevice { .. } => "placement_unknown_device",
            Self::Malformed(_) => "placement_malformed",
            Self::DeviceUnavailable { .. } => "placement_device_unavailable",
        }
    }
}

impl fmt::Display for PlacementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownModule(key) => write!(
                f,
                "unknown placement module {key:?}: want te, vae, diffusion or all"
            ),
            Self::DuplicateModule(module) => write!(
                f,
                "placement module {} assigned more than once",
                module.name()
            ),
            Self::UnknownDevice { key, device } => write!(
                f,
                "unknown placement device {device:?} for {key}=: want cpu, vulkan0 or cuda0"
            ),
            Self::Malformed(assignment) => write!(
                f,
                "malformed placement assignment {assignment:?}: want <module>=<device>"
            ),
            Self::DeviceUnavailable { device } => write!(
                f,
                "placement device {} is unavailable: the job is admitted on the one device this process runs its sd pipeline on",
                device.name()
            ),
        }
    }
}

impl std::error::Error for PlacementError {}
