//! Shot-matching helpers that compare two measurement reports.
//!
//! Deltas are `candidate - reference`. A delta is [`Measured::Unknown`] when
//! either side lacks a reliable value, so a rule engine cannot treat a missing
//! skin sample as a perfect match.

use crate::measurement::{Measured, ScopeMeasurementReport};

/// Numeric differences between a candidate shot and a reference shot.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ShotMatchReport {
    /// `true` when both reports used the same conversion matrix.
    pub matrix_match: bool,
    /// `true` when both reports used the same signal-range policy.
    pub range_match: bool,
    /// Candidate mean luma minus reference mean luma.
    pub luma_mean_delta: f64,
    /// Candidate median luma minus reference median luma.
    pub luma_median_delta: f64,
    /// Candidate luma stddev minus reference luma stddev.
    pub luma_stddev_delta: f64,
    /// Candidate full-range crushed percent minus reference.
    pub full_crushed_pct_delta: f64,
    /// Candidate full-range clipped percent minus reference.
    pub full_clipped_pct_delta: f64,
    /// Candidate legal crushed percent minus reference.
    pub legal_crushed_pct_delta: f64,
    /// Candidate legal clipped percent minus reference.
    pub legal_clipped_pct_delta: f64,
    /// Candidate mean chroma minus reference mean chroma.
    pub chroma_mean_delta: f64,
    /// Shadow RGB delta `[dR, dG, dB]`.
    pub shadow_rgb_delta: Measured<[f64; 3]>,
    /// Midtone RGB delta `[dR, dG, dB]`.
    pub midtone_rgb_delta: Measured<[f64; 3]>,
    /// Highlight RGB delta `[dR, dG, dB]`.
    pub highlight_rgb_delta: Measured<[f64; 3]>,
    /// Skin-hue deviation delta in degrees.
    pub skin_hue_deviation_delta: Measured<f64>,
    /// White-balance `Cb` offset delta.
    pub wb_cb_delta: Measured<f64>,
    /// White-balance `Cr` offset delta.
    pub wb_cr_delta: Measured<f64>,
    /// Mean hue delta in degrees, wrapped to `[-180, 180]`.
    pub mean_hue_delta: Measured<f64>,
    /// Mean nits delta. Unknown for SDR reports.
    pub mean_nits_delta: Measured<f64>,
}

/// Compare two measurement reports for shot matching.
///
/// Deltas are `candidate - reference`.
#[must_use]
pub fn compare_scope_measurements(
    reference: &ScopeMeasurementReport,
    candidate: &ScopeMeasurementReport,
) -> ShotMatchReport {
    ShotMatchReport {
        matrix_match: reference.qc.matrix == candidate.qc.matrix,
        range_match: reference.qc.range == candidate.qc.range,
        luma_mean_delta: candidate.qc.luma.mean - reference.qc.luma.mean,
        luma_median_delta: candidate.qc.luma.median - reference.qc.luma.median,
        luma_stddev_delta: candidate.luma_stddev - reference.luma_stddev,
        full_crushed_pct_delta: candidate.clip.full_crushed_pct - reference.clip.full_crushed_pct,
        full_clipped_pct_delta: candidate.clip.full_clipped_pct - reference.clip.full_clipped_pct,
        legal_crushed_pct_delta: candidate.clip.legal_crushed_pct
            - reference.clip.legal_crushed_pct,
        legal_clipped_pct_delta: candidate.clip.legal_clipped_pct
            - reference.clip.legal_clipped_pct,
        chroma_mean_delta: candidate.qc.chroma.mean - reference.qc.chroma.mean,
        shadow_rgb_delta: rgb_delta(&reference.shadow_rgb, &candidate.shadow_rgb),
        midtone_rgb_delta: rgb_delta(&reference.midtone_rgb, &candidate.midtone_rgb),
        highlight_rgb_delta: rgb_delta(&reference.highlight_rgb, &candidate.highlight_rgb),
        skin_hue_deviation_delta: scalar_delta(
            &reference.skin_hue_deviation_deg,
            &candidate.skin_hue_deviation_deg,
            "skin-tone measurement unknown on reference or candidate",
        ),
        wb_cb_delta: scalar_delta(
            &reference.white_balance.cb_offset,
            &candidate.white_balance.cb_offset,
            "white-balance measurement unknown on reference or candidate",
        ),
        wb_cr_delta: scalar_delta(
            &reference.white_balance.cr_offset,
            &candidate.white_balance.cr_offset,
            "white-balance measurement unknown on reference or candidate",
        ),
        mean_hue_delta: hue_delta(&reference.hue.mean_hue_deg, &candidate.hue.mean_hue_deg),
        mean_nits_delta: scalar_delta(
            &reference.hdr.mean_nits,
            &candidate.hdr.mean_nits,
            "nits measurement unknown on reference or candidate",
        ),
    }
}

fn rgb_delta(reference: &Measured<[f64; 3]>, candidate: &Measured<[f64; 3]>) -> Measured<[f64; 3]> {
    match (reference.value(), candidate.value()) {
        (Some(r), Some(c)) => Measured::known([c[0] - r[0], c[1] - r[1], c[2] - r[2]]),
        _ => Measured::unknown("RGB zone unknown on reference or candidate"),
    }
}

fn scalar_delta(
    reference: &Measured<f64>,
    candidate: &Measured<f64>,
    reason: &str,
) -> Measured<f64> {
    match (reference.value(), candidate.value()) {
        (Some(r), Some(c)) => Measured::known(*c - *r),
        _ => Measured::unknown(reason),
    }
}

fn hue_delta(reference: &Measured<f64>, candidate: &Measured<f64>) -> Measured<f64> {
    match (reference.value(), candidate.value()) {
        (Some(r), Some(c)) => {
            let mut delta = *c - *r;
            if delta > 180.0 {
                delta -= 360.0;
            } else if delta < -180.0 {
                delta += 360.0;
            }
            Measured::known(delta)
        }
        _ => Measured::unknown("hue measurement unknown on reference or candidate"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::measurement::{analyze_scope_measurements, MeasurementConfig};

    fn solid(r: u8, g: u8, b: u8) -> Vec<u8> {
        let mut v = Vec::with_capacity(8 * 8 * 3);
        for _ in 0..64 {
            v.extend_from_slice(&[r, g, b]);
        }
        v
    }

    #[test]
    fn darker_candidate_has_negative_luma_delta() {
        let cfg = MeasurementConfig::default();
        let reference = analyze_scope_measurements(&solid(160, 160, 160), 8, 8, &cfg).expect("ref");
        let candidate = analyze_scope_measurements(&solid(80, 80, 80), 8, 8, &cfg).expect("cand");
        let delta = compare_scope_measurements(&reference, &candidate);
        assert!(delta.matrix_match);
        assert!(
            delta.luma_mean_delta < -70.0,
            "delta {}",
            delta.luma_mean_delta
        );
        assert!(delta.shadow_rgb_delta.is_known() || delta.midtone_rgb_delta.is_known());
    }

    #[test]
    fn missing_skin_makes_skin_delta_unknown() {
        let cfg = MeasurementConfig::default();
        let skin = analyze_scope_measurements(&solid(224, 172, 138), 8, 8, &cfg).expect("skin");
        let slate = analyze_scope_measurements(&solid(80, 92, 128), 8, 8, &cfg).expect("slate");
        let delta = compare_scope_measurements(&skin, &slate);
        assert!(!delta.skin_hue_deviation_delta.is_known());
    }

    #[test]
    fn identical_frames_have_zero_known_deltas() {
        let cfg = MeasurementConfig::default();
        let frame = solid(128, 128, 128);
        let a = analyze_scope_measurements(&frame, 8, 8, &cfg).expect("a");
        let b = analyze_scope_measurements(&frame, 8, 8, &cfg).expect("b");
        let delta = compare_scope_measurements(&a, &b);
        assert_eq!(delta.luma_mean_delta, 0.0);
        assert_eq!(delta.chroma_mean_delta, 0.0);
        assert_eq!(*delta.wb_cb_delta.value().expect("wb"), 0.0);
        assert!(!delta.mean_nits_delta.is_known());
    }
}
