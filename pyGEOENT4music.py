"""

Self-contained tools to compare GEOENT-style entrogram metrics and fractal metrics for songs.

This code is distributed under GNU Public License GPL-3.0. You are free to use it, but PLEASE provide author's credit by citing
[1] Pedretti, D. Revealing characteristic organizational scales in music through geological entropy. Submitted to Chaos, Solitons & Fractals.
[2] Bianchi M, Pedretti D. An Entrogram-Based Approach to Describe Spatial Heterogeneity With Applications to Solute Transport in Porous Media. Water Resources Research 2018;54:4432–48. https://doi.org/10.1029/2018WR022827.
[3] Bianchi M, Pedretti D. Geological entropy and solute transport in heterogeneous porous media. Water Resour Res 2017;53:4691–708. https://doi.org/10.1002/2016WR020195.



Dependencies:
    pip install numpy scipy matplotlib librosa soundfile pandas

Notes:
- MP3 loading is handled by librosa. WAV/FLAC also work.
- GEOENT here is adapted as a 1-D temporal entrogram on categorical audio
  features. It mirrors the GEOENT idea: global entropy H0, local entropy HL
  over increasing lags/windows, relative entropy HR = HL/H0, and entropic
  scale HS = integral(1-HR). HR0 is computed separately at L=1 and does not
  alter the lag grid used for HS/nHS.
- For music, using frame-level features is usually better than raw samples.

Example of use
python pyGEOENT4music.py . --binning fixed --csv results_fixed.csv --plot-dir plots_fixed

"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import math
import warnings

import numpy as np

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        def deco(func):
            return func
        return deco
import pandas as pd
import matplotlib.pyplot as plt


def trapezoid_integral(y: np.ndarray, x: np.ndarray) -> float:
    """Version-independent trapezoidal integration helper."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


try:
    import librosa
except ImportError as exc:
    raise ImportError("Please install librosa: pip install librosa soundfile") from exc


# -----------------------------
# Basic utilities
# -----------------------------

def load_audio(path: str | Path, sr: Optional[int] = 22050, mono: bool = True) -> Tuple[np.ndarray, int]:
    """Load audio as float array. Set sr=None to preserve original sample rate."""
    y, fs = librosa.load(str(path), sr=sr, mono=mono)
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if y.size == 0:
        raise ValueError(f"No valid audio samples in {path}")
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak
    return y, fs


def frame_signal(x: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    """Return frames as rows: shape = (n_frames, frame_length)."""
    x = np.asarray(x, dtype=float).ravel()
    if x.size < frame_length:
        pad = frame_length - x.size
        x = np.pad(x, (0, pad))
    n_frames = 1 + (len(x) - frame_length) // hop_length
    shape = (n_frames, frame_length)
    strides = (x.strides[0] * hop_length, x.strides[0])
    return np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides).copy()


def shannon_entropy_from_labels(labels: np.ndarray, n_classes: Optional[int] = None, base: float = math.e) -> float:
    """Shannon entropy of integer labels. Labels may include NaN; these are ignored."""
    labels = np.asarray(labels).ravel()
    labels = labels[np.isfinite(labels)]
    if labels.size == 0:
        return np.nan
    labels = labels.astype(int)
    if n_classes is None:
        values, counts = np.unique(labels, return_counts=True)
    else:
        counts = np.array([np.sum(labels == c) for c in range(n_classes)], dtype=float)
    p = counts[counts > 0] / np.sum(counts)
    return float(-np.sum(p * np.log(p)) / np.log(base))


def discretize_quantiles(values: np.ndarray, n_classes: int) -> np.ndarray:
    """Discretize continuous values into approximately equiprobable classes 0..n_classes-1."""
    v = np.asarray(values, dtype=float).ravel()
    finite = v[np.isfinite(v)]
    if finite.size == 0 or np.allclose(finite, finite[0]):
        return np.zeros_like(v, dtype=int)
    qs = np.linspace(0, 1, n_classes + 1)
    edges = np.quantile(finite, qs)
    edges = np.unique(edges)
    if len(edges) <= 2:
        return np.zeros_like(v, dtype=int)
    labels = np.digitize(v, edges[1:-1], right=False)
    labels = np.clip(labels, 0, n_classes - 1)
    return labels.astype(int)


def discretize_fixed(values: np.ndarray, n_classes: int, vmin: float, vmax: float) -> np.ndarray:
    """Discretize values using fixed edges shared across songs.

    Values below/above the range are clipped into the first/last class.
    This allows H0 to vary across songs, unlike quantile binning.
    """
    v = np.asarray(values, dtype=float).ravel()
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        raise ValueError("Invalid fixed-bin range")
    edges = np.linspace(vmin, vmax, n_classes + 1)
    labels = np.digitize(v, edges[1:-1], right=False)
    labels = np.clip(labels, 0, n_classes - 1)
    return labels.astype(int)


def discretize_feature(values: np.ndarray, n_classes: int, method: str, feature_name: str) -> np.ndarray:
    """Discretize a frame feature by quantiles or fixed, comparable bins."""
    method = method.lower()
    if method == "quantile":
        return discretize_quantiles(values, n_classes)
    if method != "fixed":
        raise ValueError(f"Unknown binning method: {method}")

    # These fixed ranges match the feature definitions in this script.
    # RMS is computed after peak-normalizing the waveform, so it lies in [0, 1].
    # Spectral entropy is normalized by log(number of FFT bins), so it lies in [0, 1].
    if feature_name == "rms":
        return discretize_fixed(values, n_classes, 0.0, 1.0)
    if feature_name == "spectral_entropy":
        return discretize_fixed(values, n_classes, 0.0, 1.0)
    raise ValueError(f"No fixed-bin range defined for feature: {feature_name}")


# -----------------------------
# Frame-level music features
# -----------------------------

def frame_features(
    x: np.ndarray,
    fs: int,
    frame_seconds: float = 0.05,
    hop_seconds: float = 0.025,
) -> Tuple[pd.DataFrame, float]:
    """Compute simple frame-level features without relying on specialized feature extractors."""
    frame_length = max(32, int(round(frame_seconds * fs)))
    hop_length = max(1, int(round(hop_seconds * fs)))
    frames = frame_signal(x, frame_length, hop_length)
    n = frames.shape[1]
    window = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n) / max(n - 1, 1))

    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1)

    X = np.fft.rfft(frames * window[None, :], axis=1)
    P = np.abs(X) ** 2
    freqs = np.fft.rfftfreq(n, d=1 / fs)
    power_sum = np.sum(P, axis=1) + np.finfo(float).eps

    spectral_centroid = np.sum(P * freqs[None, :], axis=1) / power_sum
    Pn = P / power_sum[:, None]
    spectral_entropy = -np.sum(Pn * np.log(Pn + np.finfo(float).eps), axis=1) / np.log(Pn.shape[1])

    t = np.arange(frames.shape[0]) * hop_length / fs
    out = pd.DataFrame(
        {
            "time_s": t,
            "rms": rms,
            "zcr": zcr,
            "spectral_centroid": spectral_centroid,
            "spectral_entropy": spectral_entropy,
        }
    )
    frame_rate = fs / hop_length
    return out, frame_rate


# -----------------------------
# GEOENT-style 1-D entrogram
# -----------------------------

@dataclass
class Geoent1DResult:
    H0: float
    HR0: float
    HS: float
    nHS: float
    lags: np.ndarray
    lag_seconds: np.ndarray
    HL: np.ndarray
    HR: np.ndarray


def geoent_hr_at_lag(
    labels: np.ndarray,
    lag: int = 1,
    n_classes: Optional[int] = None,
    n_mc: int = 500,
    random_state: int = 123,
) -> float:
    """Compute HR at one specified lag without modifying the entrogram lag grid."""
    rng = np.random.default_rng(random_state)
    labels = np.asarray(labels).ravel().astype(int)
    n = len(labels)
    if n_classes is None:
        n_classes = int(np.nanmax(labels)) + 1
    H0 = shannon_entropy_from_labels(labels, n_classes=n_classes)
    L = int(lag)
    if not np.isfinite(H0) or H0 <= 0 or L < 1 or 2 * L + 1 > n:
        return np.nan
    centers = rng.integers(L, n - L, size=n_mc)
    h_local = np.empty(n_mc)
    for k, c in enumerate(centers):
        h_local[k] = shannon_entropy_from_labels(labels[c - L : c + L + 1], n_classes=n_classes)
    HL0 = np.nanmean(h_local)
    return float(HL0 / H0)


def geoent_1d(
    labels: np.ndarray,
    frame_rate: float,
    n_classes: Optional[int] = None,
    lags: Optional[Sequence[int]] = None,
    n_mc: int = 500,
    random_state: int = 123,
) -> Geoent1DResult:
    """
    1-D adaptation of GEOENT.

    For each lag L, sample n_mc centers and compute the entropy of the local
    window [center-L, center+L]. HL(L) is the mean local entropy.
    """
    rng = np.random.default_rng(random_state)
    labels = np.asarray(labels).ravel().astype(int)
    n = len(labels)
    if n_classes is None:
        n_classes = int(np.nanmax(labels)) + 1

    H0 = shannon_entropy_from_labels(labels, n_classes=n_classes)

    if lags is None:
        max_lag = max(2, min(n // 4, 400))
        lags = np.unique(np.round(np.logspace(0, np.log10(max_lag), 30)).astype(int))
    lags = np.asarray(lags, dtype=int)
    lags = lags[(lags >= 1) & (2 * lags + 1 <= n)]

    HL = np.full(len(lags), np.nan)
    for i, L in enumerate(lags):
        centers = rng.integers(L, n - L, size=n_mc)
        h_local = np.empty(n_mc)
        for k, c in enumerate(centers):
            h_local[k] = shannon_entropy_from_labels(labels[c - L : c + L + 1], n_classes=n_classes)
        HL[i] = np.nanmean(h_local)

    HR = HL / H0 if H0 > 0 else np.full_like(HL, np.nan)
    HR0 = geoent_hr_at_lag(labels, lag=1, n_classes=n_classes, n_mc=n_mc, random_state=random_state)
    lag_seconds = lags / frame_rate
    if np.sum(np.isfinite(HR)) >= 2:
        HS = trapezoid_integral(1 - HR, lag_seconds)
        nHS = float(HS / lag_seconds[-1]) if lag_seconds[-1] > 0 else np.nan
    else:
        HS, nHS = np.nan, np.nan

    return Geoent1DResult(H0=H0, HR0=HR0, HS=HS, nHS=nHS, lags=lags, lag_seconds=lag_seconds, HL=HL, HR=HR)


# -----------------------------
# Fractal metrics
# -----------------------------

def spectral_beta(x: np.ndarray, fs: float, fmin: float = 20.0, fmax: Optional[float] = None) -> float:
    """Fit P(f) ~ 1/f^beta from the power spectrum."""
    x = np.asarray(x, dtype=float).ravel()
    x = x - np.mean(x)
    if fmax is None:
        fmax = fs / 4
    X = np.fft.rfft(x * np.hanning(len(x)))
    P = np.abs(X) ** 2
    f = np.fft.rfftfreq(len(x), d=1 / fs)
    mask = (f >= fmin) & (f <= fmax) & (P > 0)
    if np.sum(mask) < 10:
        return np.nan
    slope, intercept = np.polyfit(np.log10(f[mask]), np.log10(P[mask]), 1)
    return float(-slope)


def dfa_alpha(x: np.ndarray, scales: Optional[Sequence[int]] = None) -> Tuple[float, np.ndarray, np.ndarray]:
    """Detrended Fluctuation Analysis exponent alpha."""
    x = np.asarray(x, dtype=float).ravel()
    x = x[np.isfinite(x)]
    x = x - np.mean(x)
    y = np.cumsum(x)
    n = len(y)
    if scales is None:
        scales = np.unique(np.round(np.logspace(np.log10(8), np.log10(max(16, n // 4)), 25)).astype(int))
    scales = np.asarray(scales, dtype=int)
    F = []
    S = []
    for s in scales:
        if s < 4 or 2 * s > n:
            continue
        nseg = n // s
        rms = []
        for k in range(nseg):
            seg = y[k * s : (k + 1) * s]
            t = np.arange(s)
            coeff = np.polyfit(t, seg, 1)
            trend = np.polyval(coeff, t)
            rms.append(np.sqrt(np.mean((seg - trend) ** 2)))
        val = np.mean(rms)
        if val > 0 and np.isfinite(val):
            S.append(s)
            F.append(val)
    S = np.asarray(S, dtype=float)
    F = np.asarray(F, dtype=float)
    if len(S) < 5:
        return np.nan, S, F
    alpha, intercept = np.polyfit(np.log10(S), np.log10(F), 1)
    return float(alpha), S, F


# -----------------------------
# Complete song analysis
# -----------------------------

@dataclass
class SongMetrics:
    file: str
    duration_s: float
    geoent_H0_rms: float
    geoent_HR0_rms: float
    geoent_HS_rms: float
    geoent_nHS_rms: float
    geoent_H0_specentropy: float
    geoent_HR0_specentropy: float
    geoent_HS_specentropy: float
    geoent_nHS_specentropy: float
    spectral_beta_audio: float
    dfa_alpha_rms: float


def analyze_song(
    path: str | Path,
    sr: Optional[int] = 22050,
    n_classes: int = 8,
    frame_seconds: float = 0.05,
    hop_seconds: float = 0.025,
    geoent_lags_seconds: Optional[Sequence[float]] = None,
    geoent_n_mc: int = 500,
    binning: str = "quantile",
) -> Tuple[SongMetrics, Dict[str, object]]:
    """Analyze one song and return summary metrics plus full curves."""
    path = Path(path)
    x, fs = load_audio(path, sr=sr, mono=True)
    duration = len(x) / fs

    feats, frame_rate = frame_features(x, fs, frame_seconds=frame_seconds, hop_seconds=hop_seconds)

    rms_labels = discretize_feature(feats["rms"].values, n_classes, binning, "rms")
    se_labels = discretize_feature(feats["spectral_entropy"].values, n_classes, binning, "spectral_entropy")

    if geoent_lags_seconds is None:
        max_lag_s = min(60.0, max(1.0, duration / 4))
        geoent_lags_seconds = np.unique(np.round(np.logspace(np.log10(0.05), np.log10(max_lag_s), 30), 3))
    geoent_lags = np.unique(np.maximum(1, np.round(np.asarray(geoent_lags_seconds) * frame_rate).astype(int)))

    ge_rms = geoent_1d(rms_labels, frame_rate, n_classes=n_classes, lags=geoent_lags, n_mc=geoent_n_mc)
    ge_se = geoent_1d(se_labels, frame_rate, n_classes=n_classes, lags=geoent_lags, n_mc=geoent_n_mc)

    # Fractals: beta on audio, DFA on RMS curve. DFA on raw audio is possible but slower and less musically interpretable.
    beta = spectral_beta(x, fs)
    alpha, dfa_scales, dfa_F = dfa_alpha(feats["rms"].values)

    metrics = SongMetrics(
        file=str(path),
        duration_s=float(duration),
        geoent_H0_rms=ge_rms.H0,
        geoent_HR0_rms=ge_rms.HR0,
        geoent_HS_rms=ge_rms.HS,
        geoent_nHS_rms=ge_rms.nHS,
        geoent_H0_specentropy=ge_se.H0,
        geoent_HR0_specentropy=ge_se.HR0,
        geoent_HS_specentropy=ge_se.HS,
        geoent_nHS_specentropy=ge_se.nHS,
        spectral_beta_audio=beta,
        dfa_alpha_rms=alpha,
    )

    curves = {
        "features": feats,
        "geoent_rms": ge_rms,
        "geoent_spectral_entropy": ge_se,
        "dfa_scales": dfa_scales,
        "dfa_F": dfa_F,
    }
    return metrics, curves


def _safe_label(path: str | Path) -> str:
    return Path(path).stem


def _save_current_figure(out_base: Path, formats: Sequence[str]) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fmt = fmt.lower().lstrip('.')
        plt.savefig(out_base.with_suffix('.' + fmt), bbox_inches='tight')


def save_overlay_plots(
    curves_by_file: Dict[str, Dict[str, object]],
    output_dir: str | Path = 'plots',
    formats: Sequence[str] = ('svg', 'pdf'),
) -> None:
    """Save editable vector overlay plots for a batch of songs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1) Normalized RMS entrogram HR = HL/H0
    plt.figure(figsize=(8, 5))
    for file, curves in curves_by_file.items():
        ge = curves.get('geoent_rms')
        if ge is not None:
            plt.semilogx(ge.lag_seconds, ge.HR, marker='o', linewidth=1.5, label=_safe_label(file))
    plt.xlabel('Lag / window half-width (s)')
    plt.ylabel('HR = HL / H0')
    plt.title('GEOENT RMS entrogram')
    plt.grid(True, which='both', alpha=0.3)
    plt.legend(fontsize=8)
    _save_current_figure(output_dir / 'overlay_geoent_rms_HR', formats)
    plt.close()

    # 2) RMS entrogram integrand 1-HR, whose area is HS
    plt.figure(figsize=(8, 5))
    for file, curves in curves_by_file.items():
        ge = curves.get('geoent_rms')
        if ge is not None:
            plt.semilogx(ge.lag_seconds, 1.0 - ge.HR, marker='o', linewidth=1.5, label=_safe_label(file))
    plt.xlabel('Lag / window half-width (s)')
    plt.ylabel('1 - HR')
    plt.title('GEOENT RMS integrand; area = HS')
    plt.grid(True, which='both', alpha=0.3)
    plt.legend(fontsize=8)
    _save_current_figure(output_dir / 'overlay_geoent_rms_integrand', formats)
    plt.close()

    # 3) Normalized spectral-entropy entrogram
    plt.figure(figsize=(8, 5))
    for file, curves in curves_by_file.items():
        ge = curves.get('geoent_spectral_entropy')
        if ge is not None:
            plt.semilogx(ge.lag_seconds, ge.HR, marker='s', linewidth=1.5, label=_safe_label(file))
    plt.xlabel('Lag / window half-width (s)')
    plt.ylabel('HR = HL / H0')
    plt.title('GEOENT spectral-entropy entrogram')
    plt.grid(True, which='both', alpha=0.3)
    plt.legend(fontsize=8)
    _save_current_figure(output_dir / 'overlay_geoent_spectral_entropy_HR', formats)
    plt.close()

    # 4) Spectral-entropy integrand
    plt.figure(figsize=(8, 5))
    for file, curves in curves_by_file.items():
        ge = curves.get('geoent_spectral_entropy')
        if ge is not None:
            plt.semilogx(ge.lag_seconds, 1.0 - ge.HR, marker='s', linewidth=1.5, label=_safe_label(file))
    plt.xlabel('Lag / window half-width (s)')
    plt.ylabel('1 - HR')
    plt.title('GEOENT spectral-entropy integrand; area = HS')
    plt.grid(True, which='both', alpha=0.3)
    plt.legend(fontsize=8)
    _save_current_figure(output_dir / 'overlay_geoent_spectral_entropy_integrand', formats)
    plt.close()

    # 5) DFA curves, useful for checking the fitted fractal scaling range
    has_dfa = False
    plt.figure(figsize=(8, 5))
    for file, curves in curves_by_file.items():
        dfa_scales = np.asarray(curves.get('dfa_scales', []), dtype=float)
        dfa_F = np.asarray(curves.get('dfa_F', []), dtype=float)
        if len(dfa_scales) and np.any(np.isfinite(dfa_F)):
            has_dfa = True
            plt.loglog(dfa_scales, dfa_F, marker='o', linewidth=1.5, label=_safe_label(file))
    if has_dfa:
        plt.xlabel('DFA scale')
        plt.ylabel('Fluctuation F(s)')
        plt.title('DFA fluctuation curves on RMS')
        plt.grid(True, which='both', alpha=0.3)
        plt.legend(fontsize=8)
        _save_current_figure(output_dir / 'overlay_dfa_rms', formats)
    plt.close()


def save_individual_geoent_curves(
    curves_by_file: Dict[str, Dict[str, object]],
    output_dir: str | Path = 'plots',
    formats: Sequence[str] = ('svg', 'pdf'),
) -> None:
    """Save per-song entrograms as CSV files for postprocessing if needed."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for file, curves in curves_by_file.items():
        stem = _safe_label(file)
        for key, prefix in [('geoent_rms', 'geoent_rms'), ('geoent_spectral_entropy', 'geoent_spectral_entropy')]:
            ge = curves.get(key)
            if ge is None:
                continue
            df = pd.DataFrame({
                'lag_frames': ge.lags,
                'lag_seconds': ge.lag_seconds,
                'HL': ge.HL,
                'HR': ge.HR,
                'one_minus_HR': 1.0 - ge.HR,
            })
            df.to_csv(output_dir / f'{stem}_{prefix}_curve.csv', index=False)


def analyze_folder(
    folder: str | Path,
    patterns: Sequence[str] = ('*.mp3', '*.wav', '*.flac', '*.m4a', '*.ogg'),
    output_csv: str | Path = 'song_metrics.csv',
    plot_dir: str | Path = 'plots',
    plot_formats: Sequence[str] = ('svg', 'pdf'),
    make_plots: bool = True,
    save_curve_csv: bool = True,
    **kwargs,
) -> pd.DataFrame:
    """Analyze all songs in a folder, save a CSV table, and optionally save overlay plots."""
    folder = Path(folder)
    files: List[Path] = []
    for pat in patterns:
        files.extend(sorted(folder.glob(pat)))
    if not files:
        raise FileNotFoundError(f'No audio files found in {folder}')

    rows = []
    curves_by_file: Dict[str, Dict[str, object]] = {}
    for i, f in enumerate(files, 1):
        print(f'[{i}/{len(files)}] {f.name}')
        try:
            metrics, curves = analyze_song(f, **kwargs)
            rows.append(asdict(metrics))
            curves_by_file[str(f)] = curves
        except Exception as exc:
            warnings.warn(f'Failed on {f}: {exc}')
            rows.append({'file': str(f), 'error': str(exc)})

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f'Saved summary table: {output_csv}')

    if make_plots and curves_by_file:
        save_overlay_plots(curves_by_file, output_dir=plot_dir, formats=plot_formats)
        print(f'Saved overlay vector plots in: {plot_dir}')
        if save_curve_csv:
            save_individual_geoent_curves(curves_by_file, output_dir=plot_dir, formats=plot_formats)
            print(f'Saved individual entrogram curve CSV files in: {plot_dir}')

    return df


# -----------------------------
# Example usage
# -----------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Analyze songs with GEOENT and fractal metrics.")
    parser.add_argument("input", help="Audio file or folder")
    parser.add_argument("--csv", default="song_metrics.csv", help="Output CSV for folder mode")
    parser.add_argument("--sr", type=int, default=22050, help="Analysis sample rate; use 0 to preserve original")
    parser.add_argument("--n-classes", type=int, default=8)
    parser.add_argument("--geoent-n-mc", type=int, default=500)
    parser.add_argument("--binning", choices=["quantile", "fixed"], default="quantile", help="Discretization for GEOENT classes. quantile emphasizes organization; fixed allows H0 to differ among songs.")
    parser.add_argument("--plot-dir", default="plots", help="Folder where SVG/PDF plots and curve CSV files are saved in folder mode")
    parser.add_argument("--plot-formats", default="svg,pdf", help="Comma-separated vector formats, e.g. svg,pdf")
    parser.add_argument("--no-plots", action="store_true", help="Do not create overlay plots in folder mode")
    args = parser.parse_args()

    sr = None if args.sr == 0 else args.sr
    p = Path(args.input)
    if p.is_dir():
        plot_formats = tuple(x.strip() for x in args.plot_formats.split(',') if x.strip())
        df = analyze_folder(p, output_csv=args.csv, plot_dir=args.plot_dir, plot_formats=plot_formats, make_plots=not args.no_plots, sr=sr, n_classes=args.n_classes, geoent_n_mc=args.geoent_n_mc, binning=args.binning)
        print(df)
    else:
        metrics, curves = analyze_song(p, sr=sr, n_classes=args.n_classes, geoent_n_mc=args.geoent_n_mc, binning=args.binning)
        print(pd.Series(asdict(metrics)))
