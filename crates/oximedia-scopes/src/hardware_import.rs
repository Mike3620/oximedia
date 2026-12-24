//! Hardware-scope measurement import.
//!
//! Leader LV5600 / LV7600 public manuals document CSV export for loudness logs
//! and IP measurement charts, plus FrameCapture Viewer pixel dumps. They do
//! **not** publish a stable schema for waveform, vectorscope, or colorist QC
//! measurement exports. Tektronix / Telestream WFM manuals document error-log
//! USB saves and proprietary `.wfm` waveform files, not a measurement CSV
//! schema.
//!
//! This module is the extension point for a documented format. It refuses to
//! guess undocumented layouts.

use crate::measurement::ScopeMeasurementReport;
use oximedia_core::{OxiError, OxiResult};

/// Hardware sources considered by [`import_hardware_measurements`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardwareScopeFormat {
    /// Leader LV5600 / LV7600 family.
    LeaderLv5600,
    /// Tektronix / Telestream waveform-monitor family.
    TektronixWfm,
    /// Caller-supplied documented format implemented through
    /// [`HardwareMeasurementImporter`].
    Custom,
}

impl HardwareScopeFormat {
    /// Human-readable source name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LeaderLv5600 => "Leader LV5600",
            Self::TektronixWfm => "Tektronix/Telestream WFM",
            Self::Custom => "custom",
        }
    }
}

/// Extension point for a documented hardware measurement export.
///
/// Implement this trait only when the vendor publishes the field layout.
pub trait HardwareMeasurementImporter {
    /// Format name reported in errors and logs.
    fn format_name(&self) -> &'static str;

    /// Parse `bytes` into a measurement report.
    ///
    /// # Errors
    ///
    /// Returns an error if the payload is not valid for this importer.
    fn import(&self, bytes: &[u8]) -> OxiResult<ScopeMeasurementReport>;
}

/// Import a hardware measurement export.
///
/// Built-in Leader and Tektronix/Telestream formats return an error because
/// their video-scope measurement schemas are not publicly documented. Use
/// [`HardwareMeasurementImporter`] when a documented layout is available.
///
/// # Errors
///
/// Always returns an error for the built-in formats. `Custom` also returns an
/// error; callers should invoke their own [`HardwareMeasurementImporter`].
pub fn import_hardware_measurements(
    format: HardwareScopeFormat,
    bytes: &[u8],
) -> OxiResult<ScopeMeasurementReport> {
    let _ = bytes;
    Err(OxiError::InvalidData(format!(
        "{} video-scope measurement export is not imported: no public schema is documented for waveform/vectorscope/QC CSV or log fields. Implement HardwareMeasurementImporter when a documented layout is available.",
        format.as_str()
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leader_import_refuses_undocumented_schema() {
        let err = import_hardware_measurements(HardwareScopeFormat::LeaderLv5600, b"a,b,c")
            .expect_err("undocumented");
        let msg = err.to_string();
        assert!(msg.contains("Leader LV5600"), "{msg}");
        assert!(msg.contains("no public schema"), "{msg}");
    }

    #[test]
    fn tektronix_import_refuses_undocumented_schema() {
        let err = import_hardware_measurements(HardwareScopeFormat::TektronixWfm, b"log")
            .expect_err("undocumented");
        assert!(err.to_string().contains("Tektronix/Telestream WFM"));
    }

    struct RejectAll;

    impl HardwareMeasurementImporter for RejectAll {
        fn format_name(&self) -> &'static str {
            "test"
        }

        fn import(&self, _bytes: &[u8]) -> OxiResult<ScopeMeasurementReport> {
            Err(OxiError::InvalidData("custom importer stub".into()))
        }
    }

    #[test]
    fn custom_importer_trait_is_usable() {
        let importer = RejectAll;
        assert_eq!(importer.format_name(), "test");
        assert!(importer.import(b"").is_err());
    }
}
