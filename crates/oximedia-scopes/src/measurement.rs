//! Reliability-aware scope measurements for rule-based grading.
//!
//! [`analyze_scope_measurements`] is the expert-system facing report. It keeps
//! the existing [`crate::ColoristQcSummary`] fields and adds measurements that
//! a colorist rule base needs: dual-range clip occupancy, white-balance offset,
//! hue distribution, optional HDR nits, and explicit [`Measured::Unknown`]
//! wherever a value would otherwise be a guess.
//!
//! [`crate::analyze_colorist_qc`] remains the compact QC summary. Prefer this
//! module when a missing sample must not be reported as `0.0`.

use crate::hdr::{hlg_to_linear, pq_to_linear};
use crate::qc_summary::{analyze_colorist_qc, cbcr_hue_deg, ColoristQcSummary, QcConfig};
use crate::simd_convert::rgb_to_ycbcr_matrix;
use crate::vectorscope::calculate_saturation;
use crate::{ColorMatrix, SignalRange};
use oximedia_core::OxiResult;

/// Minimum classified samples required before a derived statistic is trusted.
pub const MIN_RELIABLE_SAMPLES: u64 = 16;

/// Near-neutral saturation ceiling used for white-balance sampling.
const WB_SATURATION_MAX: f32 = 0.08;

/// Chromatic saturation floor used for hue-distribution sampling.
const HUE_SATURATION_MIN: f32 = 0.10;

/// Hue histogram bin count (30° each).
pub const HUE_BIN_COUNT: usize = 12;

/// A measurement that is either trusted or explicitly unknown.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(tag = "status", rename_all = "snake_case"))]
pub enum Measured<T> {
    /// The value is supported by enough samples.
    Known {
        /// Measured value.
        value: T,
    },
    /// The value is not reliable; callers must not substitute a guess.
    Unknown {
        /// Stable reason string for rule engines and logs.
        reason: String,
    },
}

impl<T> Measured<T> {
    /// Returns the value when the measurement is known.
    #[must_use]
    pub fn known(value: T) -> Self {
        Self::Known { value }
    }

    /// Builds an unknown measurement with a stable reason.
    #[must_use]
    pub fn unknown(reason: impl Into<String>) -> Self {
        Self::Unknown {
            reason: reason.into(),
        }
    }

    /// `true` when a trusted value is present.
    #[must_use]
    pub const fn is_known(&self) -> bool {
        matches!(self, Self::Known { .. })
    }

    /// Borrow the trusted value, if any.
    #[must_use]
    pub const fn value(&self) -> Option<&T> {
        match self {
            Self::Known { value } => Some(value),
            Self::Unknown { .. } => None,
        }
    }
}

/// Transfer function used when interpreting code values as light.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum MeasurementTransfer {
    /// SDR / unspecified. Absolute nits are unknown.
    #[default]
    Sdr,
    /// SMPTE ST 2084 PQ. Code 1.0 maps to 10,000 nits.
    Pq,
    /// ITU-R BT.2100 HLG.
    Hlg,
}

/// Configuration for [`analyze_scope_measurements`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MeasurementConfig {
    /// RGB→YCbCr matrix.
    pub matrix: ColorMatrix,
    /// Primary range used by the embedded [`ColoristQcSummary`].
    pub range: SignalRange,
    /// Transfer function for nits measurements.
    pub transfer: MeasurementTransfer,
    /// HLG nominal peak luminance in nits. Ignored for SDR and PQ.
    pub hlg_peak_nits: f32,
}

impl Default for MeasurementConfig {
    fn default() -> Self {
        Self {
            matrix: ColorMatrix::Bt601,
            range: SignalRange::Legal,
            transfer: MeasurementTransfer::Sdr,
            hlg_peak_nits: 1000.0,
        }
    }
}

impl MeasurementConfig {
    /// Build from a QC config, defaulting to SDR.
    #[must_use]
    pub fn from_qc_config(config: &QcConfig) -> Self {
        Self {
            matrix: config.matrix,
            range: config.range,
            transfer: MeasurementTransfer::Sdr,
            hlg_peak_nits: 1000.0,
        }
    }
}

/// Crushed / clipped occupancy against both full-range and legal encodings.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DualRangeClipStats {
    /// Full-range `Y == 0` occupancy, percent.
    pub full_crushed_pct: f64,
    /// Full-range `Y == 255` occupancy, percent.
    pub full_clipped_pct: f64,
    /// Legal studio-mapped `Y < 16` occupancy, percent.
    pub legal_crushed_pct: f64,
    /// Legal studio-mapped `Y > 235` occupancy, percent.
    pub legal_clipped_pct: f64,
}

/// White-balance offset estimated from near-neutral pixels.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WhiteBalanceSummary {
    /// Number of near-neutral samples used.
    pub sample_count: u64,
    /// Mean `Cb - 128`. Positive values lean blue.
    pub cb_offset: Measured<f64>,
    /// Mean `Cr - 128`. Positive values lean red.
    pub cr_offset: Measured<f64>,
    /// Mean `R - G` on the same samples.
    pub r_minus_g: Measured<f64>,
    /// Mean `B - G` on the same samples.
    pub b_minus_g: Measured<f64>,
}

/// Hue occupancy of chromatic pixels.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HueDistribution {
    /// Chromatic sample count (`saturation >= 0.10`).
    pub sample_count: u64,
    /// Percent of chromatic pixels in each 30° bin, starting at 0°.
    pub bin_pct: [f64; HUE_BIN_COUNT],
    /// Circular mean hue in degrees, `[0, 360)`.
    pub mean_hue_deg: Measured<f64>,
    /// Index of the fullest hue bin.
    pub dominant_bin: Measured<u8>,
}

/// Absolute luminance statistics when a transfer function is known.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HdrNitsSummary {
    /// Transfer used for the nits conversion.
    pub transfer: MeasurementTransfer,
    /// Minimum pixel luminance in nits.
    pub min_nits: Measured<f64>,
    /// Mean pixel luminance in nits (MaxFALL of this frame).
    pub mean_nits: Measured<f64>,
    /// Maximum pixel luminance in nits (MaxCLL of this frame).
    pub max_nits: Measured<f64>,
    /// Percent of pixels above 100 nits (SDR reference white).
    pub over_100_nits_pct: Measured<f64>,
}

/// Gamut / range excursion report.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GamutMeasurement {
    /// Code-range excursion percent from the embedded QC summary.
    pub code_range_excursion_pct: f64,
    /// CIE / target-gamut excursion. Unknown for RGB24 without a gamut pair.
    pub cie_excursion_pct: Measured<f64>,
}

/// Full measurement report for one RGB24 frame.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ScopeMeasurementReport {
    /// Compact QC summary (same numbers as [`analyze_colorist_qc`]).
    pub qc: ColoristQcSummary,
    /// Transfer function used for HDR fields.
    pub transfer: MeasurementTransfer,
    /// Luma standard deviation in full-range codes.
    pub luma_stddev: f64,
    /// Clip occupancy against both encodings.
    pub clip: DualRangeClipStats,
    /// Shadow mean RGB, unknown when the zone is empty.
    pub shadow_rgb: Measured<[f64; 3]>,
    /// Midtone mean RGB, unknown when the zone is empty.
    pub midtone_rgb: Measured<[f64; 3]>,
    /// Highlight mean RGB, unknown when the zone is empty.
    pub highlight_rgb: Measured<[f64; 3]>,
    /// Skin-tone hue distance from the matrix I-line.
    pub skin_hue_deviation_deg: Measured<f64>,
    /// White-balance offset from near-neutral pixels.
    pub white_balance: WhiteBalanceSummary,
    /// Chromatic hue distribution.
    pub hue: HueDistribution,
    /// HDR nits, unknown for SDR.
    pub hdr: HdrNitsSummary,
    /// Gamut / code-range excursions.
    pub gamut: GamutMeasurement,
}

/// Analyse an RGB24 frame and return a reliability-aware measurement report.
///
/// # Errors
///
/// Returns an error if either dimension is zero, the RGB24 size overflows, or
/// the frame buffer is smaller than `width * height * 3`.
#[allow(clippy::cast_precision_loss)]
pub fn analyze_scope_measurements(
    frame: &[u8],
    width: u32,
    height: u32,
    config: &MeasurementConfig,
) -> OxiResult<ScopeMeasurementReport> {
    let qc_config = QcConfig {
        matrix: config.matrix,
        range: config.range,
    };
    let qc = analyze_colorist_qc(frame, width, height, &qc_config)?;
    let expected = crate::checked_rgb24_len(width, height)?;
    let pixel_count = expected / 3;
    let n = pixel_count as f64;

    let mut luma_sum_sq = 0.0f64;
    let mut full_crushed = 0u64;
    let mut full_clipped = 0u64;
    let mut legal_crushed = 0u64;
    let mut legal_clipped = 0u64;

    let mut wb_count = 0u64;
    let mut wb_cb = 0.0f64;
    let mut wb_cr = 0.0f64;
    let mut wb_rg = 0.0f64;
    let mut wb_bg = 0.0f64;

    let mut hue_bins = [0u64; HUE_BIN_COUNT];
    let mut hue_count = 0u64;
    let mut hue_sin = 0.0f64;
    let mut hue_cos = 0.0f64;

    let mut nits_min = f64::MAX;
    let mut nits_max = f64::MIN;
    let mut nits_sum = 0.0f64;
    let mut over_100 = 0u64;
    let measure_nits = !matches!(config.transfer, MeasurementTransfer::Sdr);

    for px in frame[..expected].chunks_exact(3) {
        let r = px[0];
        let g = px[1];
        let b = px[2];
        let [y, cb, cr] = rgb_to_ycbcr_matrix(r, g, b, config.matrix);
        let yf = f64::from(y);
        luma_sum_sq += yf * yf;

        if y == 0 {
            full_crushed += 1;
        }
        if y == 255 {
            full_clipped += 1;
        }
        let y_legal = SignalRange::Legal.map_luma(y);
        if y_legal < 16 {
            legal_crushed += 1;
        }
        if y_legal > 235 {
            legal_clipped += 1;
        }

        let sat = calculate_saturation(cb, cr);
        if sat <= WB_SATURATION_MAX {
            wb_count += 1;
            wb_cb += f64::from(cb) - 128.0;
            wb_cr += f64::from(cr) - 128.0;
            wb_rg += f64::from(r) - f64::from(g);
            wb_bg += f64::from(b) - f64::from(g);
        }
        if sat >= HUE_SATURATION_MIN {
            let hue = cbcr_hue_deg(cb, cr);
            let bin = ((hue / 30.0).floor() as usize).min(HUE_BIN_COUNT - 1);
            hue_bins[bin] += 1;
            hue_count += 1;
            let rad = f64::from(hue).to_radians();
            hue_sin += rad.sin();
            hue_cos += rad.cos();
        }

        if measure_nits {
            let nits = pixel_luminance_nits(r, g, b, config);
            nits_min = nits_min.min(nits);
            nits_max = nits_max.max(nits);
            nits_sum += nits;
            if nits > 100.0 {
                over_100 += 1;
            }
        }
    }

    let mean = qc.luma.mean;
    let variance = (luma_sum_sq / n) - mean * mean;
    let luma_stddev = variance.max(0.0).sqrt();

    let skin_hue_deviation_deg = if qc.skin_tone.sample_count >= MIN_RELIABLE_SAMPLES {
        Measured::known(qc.skin_tone.mean_hue_deviation_deg)
    } else {
        Measured::unknown(format!(
            "skin-tone samples {} < {MIN_RELIABLE_SAMPLES}",
            qc.skin_tone.sample_count
        ))
    };

    Ok(ScopeMeasurementReport {
        shadow_rgb: zone_rgb(&qc.rgb_balance.shadows),
        midtone_rgb: zone_rgb(&qc.rgb_balance.midtones),
        highlight_rgb: zone_rgb(&qc.rgb_balance.highlights),
        skin_hue_deviation_deg,
        white_balance: white_balance_summary(wb_count, wb_cb, wb_cr, wb_rg, wb_bg),
        hue: hue_distribution(hue_bins, hue_count, hue_sin, hue_cos),
        hdr: hdr_summary(
            config,
            measure_nits,
            n,
            nits_min,
            nits_max,
            nits_sum,
            over_100,
        ),
        gamut: GamutMeasurement {
            code_range_excursion_pct: qc.chroma.code_range_excursion_pct,
            cie_excursion_pct: Measured::unknown(
                "RGB24 samples are already encoded in the source gamut; CIE excursions need a source/target gamut pair",
            ),
        },
        clip: DualRangeClipStats {
            full_crushed_pct: full_crushed as f64 / n * 100.0,
            full_clipped_pct: full_clipped as f64 / n * 100.0,
            legal_crushed_pct: legal_crushed as f64 / n * 100.0,
            legal_clipped_pct: legal_clipped as f64 / n * 100.0,
        },
        luma_stddev,
        transfer: config.transfer,
        qc,
    })
}

fn zone_rgb(zone: &crate::qc_summary::RgbMeans) -> Measured<[f64; 3]> {
    if zone.count == 0 {
        Measured::unknown("luma zone has no samples")
    } else {
        Measured::known([zone.r, zone.g, zone.b])
    }
}

#[allow(clippy::cast_precision_loss)]
fn white_balance_summary(count: u64, cb: f64, cr: f64, rg: f64, bg: f64) -> WhiteBalanceSummary {
    if count < MIN_RELIABLE_SAMPLES {
        let reason = format!("near-neutral samples {count} < {MIN_RELIABLE_SAMPLES}");
        WhiteBalanceSummary {
            sample_count: count,
            cb_offset: Measured::unknown(reason.clone()),
            cr_offset: Measured::unknown(reason.clone()),
            r_minus_g: Measured::unknown(reason.clone()),
            b_minus_g: Measured::unknown(reason),
        }
    } else {
        let n = count as f64;
        WhiteBalanceSummary {
            sample_count: count,
            cb_offset: Measured::known(cb / n),
            cr_offset: Measured::known(cr / n),
            r_minus_g: Measured::known(rg / n),
            b_minus_g: Measured::known(bg / n),
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn hue_distribution(
    bins: [u64; HUE_BIN_COUNT],
    count: u64,
    sin_sum: f64,
    cos_sum: f64,
) -> HueDistribution {
    let mut bin_pct = [0.0; HUE_BIN_COUNT];
    if count > 0 {
        for (dst, src) in bin_pct.iter_mut().zip(bins) {
            *dst = src as f64 / count as f64 * 100.0;
        }
    }
    if count < MIN_RELIABLE_SAMPLES {
        let reason = format!("chromatic samples {count} < {MIN_RELIABLE_SAMPLES}");
        HueDistribution {
            sample_count: count,
            bin_pct,
            mean_hue_deg: Measured::unknown(reason.clone()),
            dominant_bin: Measured::unknown(reason),
        }
    } else {
        let mut hue = sin_sum.atan2(cos_sum).to_degrees();
        if hue < 0.0 {
            hue += 360.0;
        }
        let dominant = bins
            .iter()
            .enumerate()
            .max_by_key(|(_, c)| *c)
            .map_or(0, |(i, _)| i as u8);
        HueDistribution {
            sample_count: count,
            bin_pct,
            mean_hue_deg: Measured::known(hue),
            dominant_bin: Measured::known(dominant),
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn hdr_summary(
    config: &MeasurementConfig,
    measure_nits: bool,
    n: f64,
    min_nits: f64,
    max_nits: f64,
    sum_nits: f64,
    over_100: u64,
) -> HdrNitsSummary {
    if !measure_nits {
        let reason = "SDR transfer has no absolute nits scale";
        return HdrNitsSummary {
            transfer: config.transfer,
            min_nits: Measured::unknown(reason),
            mean_nits: Measured::unknown(reason),
            max_nits: Measured::unknown(reason),
            over_100_nits_pct: Measured::unknown(reason),
        };
    }
    HdrNitsSummary {
        transfer: config.transfer,
        min_nits: Measured::known(min_nits),
        mean_nits: Measured::known(sum_nits / n),
        max_nits: Measured::known(max_nits),
        over_100_nits_pct: Measured::known(over_100 as f64 / n * 100.0),
    }
}

/// Convert one encoded channel to linear light for the selected transfer.
#[must_use]
pub fn encoded_to_linear(code: u8, transfer: MeasurementTransfer) -> f32 {
    let n = f32::from(code) / 255.0;
    match transfer {
        MeasurementTransfer::Sdr => n,
        MeasurementTransfer::Pq => pq_to_linear(n),
        MeasurementTransfer::Hlg => hlg_to_linear(n),
    }
}

/// Pixel luminance in nits.
///
/// PQ uses SMPTE ST 2084 with a 10,000 nit peak. HLG uses the BT.2100 OOTF
/// and [`MeasurementConfig::hlg_peak_nits`]. SDR maps full-scale luma to
/// 100 nits for relative comparison only; [`ScopeMeasurementReport`] still
/// marks SDR nits as unknown.
#[must_use]
pub fn pixel_luminance_nits(r: u8, g: u8, b: u8, config: &MeasurementConfig) -> f64 {
    let (kr, kb) = luma_coeffs(config.matrix);
    let kg = 1.0 - kr - kb;
    match config.transfer {
        MeasurementTransfer::Sdr => {
            let y = kr * f64::from(r) + kg * f64::from(g) + kb * f64::from(b);
            y / 255.0 * 100.0
        }
        MeasurementTransfer::Pq => {
            let rl = f64::from(pq_to_linear(f32::from(r) / 255.0)) * 10_000.0;
            let gl = f64::from(pq_to_linear(f32::from(g) / 255.0)) * 10_000.0;
            let bl = f64::from(pq_to_linear(f32::from(b) / 255.0)) * 10_000.0;
            kr * rl + kg * gl + kb * bl
        }
        MeasurementTransfer::Hlg => {
            let rl = f64::from(hlg_to_linear(f32::from(r) / 255.0));
            let gl = f64::from(hlg_to_linear(f32::from(g) / 255.0));
            let bl = f64::from(hlg_to_linear(f32::from(b) / 255.0));
            let ys = (kr * rl + kg * gl + kb * bl).clamp(0.0, 1.0);
            let peak = f64::from(config.hlg_peak_nits.max(1.0));
            let gamma = 1.2 + 0.42 * (peak / 1000.0).log10();
            peak * ys.powf(gamma)
        }
    }
}

fn luma_coeffs(matrix: ColorMatrix) -> (f64, f64) {
    match matrix {
        ColorMatrix::Bt601 => (0.299, 0.114),
        ColorMatrix::Bt709 => (0.2126, 0.0722),
        ColorMatrix::Bt2020 => (0.2627, 0.0593),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(r: u8, g: u8, b: u8, w: u32, h: u32) -> Vec<u8> {
        let mut v = Vec::with_capacity((w * h * 3) as usize);
        for _ in 0..(w * h) {
            v.extend_from_slice(&[r, g, b]);
        }
        v
    }

    fn color_bars_75(bar_w: u32, height: u32) -> Vec<u8> {
        let bars = ColorMatrix::smpte_75_rgb();
        let width = bar_w * bars.len() as u32;
        let mut frame = vec![0u8; (width * height * 3) as usize];
        for y in 0..height {
            for (i, &(r, g, b)) in bars.iter().enumerate() {
                for x in 0..bar_w {
                    let px = ((y * width + i as u32 * bar_w + x) * 3) as usize;
                    frame[px] = r;
                    frame[px + 1] = g;
                    frame[px + 2] = b;
                }
            }
        }
        frame
    }

    #[test]
    fn sdr_nits_are_unknown() {
        let report = analyze_scope_measurements(
            &solid(128, 128, 128, 8, 8),
            8,
            8,
            &MeasurementConfig::default(),
        )
        .expect("measure");
        assert!(!report.hdr.mean_nits.is_known());
        assert!(!report.gamut.cie_excursion_pct.is_known());
    }

    #[test]
    fn missing_skin_is_unknown_not_zero() {
        let report = analyze_scope_measurements(
            &solid(80, 92, 128, 8, 8),
            8,
            8,
            &MeasurementConfig::default(),
        )
        .expect("measure");
        assert_eq!(report.qc.skin_tone.sample_count, 0);
        assert_eq!(report.qc.skin_tone.mean_hue_deviation_deg, 0.0);
        assert!(!report.skin_hue_deviation_deg.is_known());
    }

    #[test]
    fn warm_skin_deviation_is_known() {
        let report = analyze_scope_measurements(
            &solid(224, 172, 138, 8, 8),
            8,
            8,
            &MeasurementConfig::default(),
        )
        .expect("measure");
        let deviation = *report.skin_hue_deviation_deg.value().expect("known");
        assert!(deviation < 5.0, "deviation {deviation}");
    }

    #[test]
    fn empty_highlight_zone_is_unknown() {
        let report = analyze_scope_measurements(
            &solid(20, 20, 20, 8, 8),
            8,
            8,
            &MeasurementConfig::default(),
        )
        .expect("measure");
        assert!(!report.highlight_rgb.is_known());
        assert!(report.shadow_rgb.is_known());
    }

    #[test]
    fn gray_white_balance_is_near_zero() {
        let report = analyze_scope_measurements(
            &solid(128, 128, 128, 8, 8),
            8,
            8,
            &MeasurementConfig::default(),
        )
        .expect("measure");
        let cb = *report.white_balance.cb_offset.value().expect("wb");
        let cr = *report.white_balance.cr_offset.value().expect("wb");
        assert!(cb.abs() < 0.6, "cb {cb}");
        assert!(cr.abs() < 0.6, "cr {cr}");
    }

    #[test]
    fn saturated_red_white_balance_is_unknown() {
        let report = analyze_scope_measurements(
            &solid(255, 0, 0, 8, 8),
            8,
            8,
            &MeasurementConfig::default(),
        )
        .expect("measure");
        assert!(!report.white_balance.cb_offset.is_known());
        assert!(report.hue.mean_hue_deg.is_known());
    }

    #[test]
    fn dual_range_clip_reports_full_and_legal() {
        let black = analyze_scope_measurements(
            &solid(0, 0, 0, 8, 8),
            8,
            8,
            &MeasurementConfig {
                range: SignalRange::Full,
                ..MeasurementConfig::default()
            },
        )
        .expect("measure");
        assert!((black.clip.full_crushed_pct - 100.0).abs() < 1e-9);
        assert_eq!(black.clip.legal_crushed_pct, 0.0);

        let white = analyze_scope_measurements(
            &solid(255, 255, 255, 8, 8),
            8,
            8,
            &MeasurementConfig::default(),
        )
        .expect("measure");
        assert!((white.clip.full_clipped_pct - 100.0).abs() < 1e-9);
        assert_eq!(white.clip.legal_clipped_pct, 0.0);
    }

    #[test]
    fn smpte_75_bars_match_matrix_luma() {
        let bar_w = 8u32;
        let height = 8u32;
        let frame = color_bars_75(bar_w, height);
        let width = bar_w * 7;
        for matrix in [ColorMatrix::Bt601, ColorMatrix::Bt709, ColorMatrix::Bt2020] {
            let report = analyze_scope_measurements(
                &frame,
                width,
                height,
                &MeasurementConfig {
                    matrix,
                    range: SignalRange::Full,
                    ..MeasurementConfig::default()
                },
            )
            .expect("measure");
            let mut expected_min = 255.0f64;
            let mut expected_max = 0.0f64;
            for &(r, g, b) in &ColorMatrix::smpte_75_rgb() {
                let [y, _, _] = rgb_to_ycbcr_matrix(r, g, b, matrix);
                expected_min = expected_min.min(f64::from(y));
                expected_max = expected_max.max(f64::from(y));
                let (kr, kb) = luma_coeffs(matrix);
                let kg = 1.0 - kr - kb;
                let yf = kr * f64::from(r) + kg * f64::from(g) + kb * f64::from(b);
                assert!(
                    (f64::from(y) - yf).abs() <= 1.0,
                    "{matrix:?} bar Y {y} vs {yf}"
                );
            }
            assert_eq!(report.qc.luma.min, expected_min);
            assert_eq!(report.qc.luma.max, expected_max);
            assert_eq!(report.clip.full_crushed_pct, 0.0);
            assert_eq!(report.clip.full_clipped_pct, 0.0);
        }
    }

    #[test]
    fn pq_white_is_10000_nits() {
        let nits = pixel_luminance_nits(
            255,
            255,
            255,
            &MeasurementConfig {
                transfer: MeasurementTransfer::Pq,
                matrix: ColorMatrix::Bt2020,
                ..MeasurementConfig::default()
            },
        );
        assert!((nits - 10_000.0).abs() < 1.0, "nits {nits}");
    }

    #[test]
    fn pq_code_130_is_near_100_nits() {
        // ST 2084 maps 100 nits to PQ ≈ 0.50808; 8-bit code 130 is the nearest
        // full-range sample (130/255 ≈ 0.50980).
        let nits = pixel_luminance_nits(
            130,
            130,
            130,
            &MeasurementConfig {
                transfer: MeasurementTransfer::Pq,
                matrix: ColorMatrix::Bt2020,
                ..MeasurementConfig::default()
            },
        );
        assert!((nits - 100.0).abs() < 3.0, "nits {nits}");
    }

    #[test]
    fn pq_black_is_zero_nits() {
        let nits = pixel_luminance_nits(
            0,
            0,
            0,
            &MeasurementConfig {
                transfer: MeasurementTransfer::Pq,
                ..MeasurementConfig::default()
            },
        );
        assert!(nits.abs() < 1e-3, "nits {nits}");
    }

    #[test]
    fn hlg_white_matches_peak() {
        let nits = pixel_luminance_nits(
            255,
            255,
            255,
            &MeasurementConfig {
                transfer: MeasurementTransfer::Hlg,
                hlg_peak_nits: 1000.0,
                matrix: ColorMatrix::Bt2020,
                ..MeasurementConfig::default()
            },
        );
        assert!((nits - 1000.0).abs() < 1.0, "nits {nits}");
    }

    #[test]
    fn pq_report_exposes_nits() {
        let report = analyze_scope_measurements(
            &solid(255, 255, 255, 8, 8),
            8,
            8,
            &MeasurementConfig {
                transfer: MeasurementTransfer::Pq,
                matrix: ColorMatrix::Bt2020,
                ..MeasurementConfig::default()
            },
        )
        .expect("measure");
        let max = *report.hdr.max_nits.value().expect("nits");
        assert!((max - 10_000.0).abs() < 1.0, "max {max}");
    }

    #[test]
    fn measurement_qc_matches_compact_summary() {
        let frame = solid(180, 40, 40, 6, 6);
        let cfg = MeasurementConfig {
            matrix: ColorMatrix::Bt709,
            range: SignalRange::Full,
            ..MeasurementConfig::default()
        };
        let report = analyze_scope_measurements(&frame, 6, 6, &cfg).expect("measure");
        let qc = analyze_colorist_qc(
            &frame,
            6,
            6,
            &QcConfig {
                matrix: ColorMatrix::Bt709,
                range: SignalRange::Full,
            },
        )
        .expect("qc");
        assert_eq!(report.qc, qc);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn unknown_serializes_with_status() {
        let report =
            analyze_scope_measurements(&solid(0, 0, 0, 4, 4), 4, 4, &MeasurementConfig::default())
                .expect("measure");
        let json = serde_json::to_string_pretty(&report).expect("json");
        assert!(json.contains("\"status\": \"unknown\""));
        let back: ScopeMeasurementReport = serde_json::from_str(&json).expect("decode");
        assert!(!back.hdr.mean_nits.is_known());
    }
}
