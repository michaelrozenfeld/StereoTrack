"""Noise spectrum of one track (analyzeTrackingNoise.m).

The real motion (often hundreds of pixels) would swamp the FFT, so it is
removed first with a moving median; only the residual is analysed. Also
reports the second-difference noise estimator of the lecture notes:
RMS(x[t+1] - 2x[t] + x[t-1]) / sqrt(6), which constant-velocity motion
cancels exactly.
"""
from __future__ import annotations

import numpy as np


def movmedian(x: np.ndarray, w: int) -> np.ndarray:
    """MATLAB movmedian(x, w) with shrinking windows at the ends."""
    x = np.asarray(x, float)
    if x.size == 0:
        return x
    kb = w // 2              # for even w, one more element before than after
    ka = w - 1 - kb
    padded = np.concatenate([np.full(kb, np.nan), x, np.full(ka, np.nan)])
    return np.nanmedian(np.lib.stride_tricks.sliding_window_view(padded, w), axis=1)


def fft_amplitude(signal: np.ndarray, rate: float):
    """Single-sided, Hann-windowed amplitude spectrum (sinusoid-calibrated)."""
    s = np.asarray(signal, float)
    s = s - s.mean()
    N = s.size
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)   # periodic Hann
    S = np.fft.fft(s * w)
    f = np.arange(N // 2 + 1) * rate / N
    A = np.abs(S[:f.size]) / w.sum()
    if N % 2 == 0:
        A[1:-1] *= 2
    else:
        A[1:] *= 2
    return f, A


def top_peaks(f, A, k=3):
    from scipy.signal import argrelextrema
    idx = argrelextrema(A, np.greater)[0]
    idx = idx[idx > 0]
    idx = idx[np.argsort(A[idx])[::-1][:k]]
    return [(float(f[i]), float(A[i])) for i in idx]


def second_difference_noise(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    d2 = x[2:] - 2 * x[1:-1] + x[:-2]
    d2 = d2[np.isfinite(d2)]
    return float(np.sqrt(np.mean(d2 ** 2)) / np.sqrt(6)) if d2.size else float("nan")


def analyse(frames, x, y, fps: float | None = None, trend_window: int = 31, px_per_mm: float | None = None) -> dict:
    frames = np.asarray(frames)
    ok = np.isfinite(x) & np.isfinite(y)
    frames, x, y = frames[ok], np.asarray(x, float)[ok], np.asarray(y, float)[ok]
    unit = "px"
    if px_per_mm:
        x, y, unit = x / px_per_mm, y / px_per_mm, "mm"
    rate = fps if fps else 1.0
    t = frames / rate
    xt, yt = movmedian(x, trend_window), movmedian(y, trend_window)
    xn, yn = x - xt, y - yt
    f, Ax = fft_amplitude(xn, rate)
    _, Ay = fft_amplitude(yn, rate)
    warn = []
    if np.any(np.diff(frames) != 1):
        warn.append("Frames are not consecutive (gaps were removed). Missing frames distort the spectrum.")
    return {"t": t, "x": x, "y": y, "xTrend": xt, "yTrend": yt, "xNoise": xn, "yNoise": yn, "frequency": f,
            "xAmplitude": Ax, "yAmplitude": Ay, "freqUnit": "Hz" if fps else "cycles/frame", "timeUnit": "s" if fps else "frames",
            "unit": unit, "xRMS": float(np.sqrt(np.mean(xn ** 2))) if xn.size else np.nan,
            "yRMS": float(np.sqrt(np.mean(yn ** 2))) if yn.size else np.nan,
            "xPeak": float(np.max(np.abs(xn))) if xn.size else np.nan, "yPeak": float(np.max(np.abs(yn))) if yn.size else np.nan,
            "xPeaks": top_peaks(f, Ax) if Ax.size > 2 else [], "yPeaks": top_peaks(f, Ay) if Ay.size > 2 else [],
            "x2ndDiff": second_difference_noise(x), "y2ndDiff": second_difference_noise(y), "warnings": warn,
            "trendWindow": trend_window, "n": int(x.size)}


def save_figure(path: str, r: dict, title: str = ""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 2, figsize=(12, 9))
    u, tu, fu = r["unit"], r["timeUnit"], r["freqUnit"]
    for j, a in enumerate("xy"):
        axs[0, j].plot(r["t"], r[a], ".", ms=2, label="raw")
        axs[0, j].plot(r["t"], r[a + "Trend"], lw=1, label="trend")
        axs[0, j].set_ylabel(f"{a} ({u})"); axs[0, j].set_title(f"{a}: raw and trend"); axs[0, j].legend()
        axs[1, j].plot(r["t"], r[a + "Noise"], lw=0.7); axs[1, j].set_ylabel(f"{a} noise ({u})"); axs[1, j].set_xlabel(f"Time ({tu})")
        if r["frequency"].size > 1:
            axs[2, j].semilogy(r["frequency"][1:], r[a + "Amplitude"][1:], lw=0.8)
        axs[2, j].set_xlabel(f"Frequency ({fu})"); axs[2, j].set_ylabel(f"Amplitude ({u})"); axs[2, j].set_title(f"{a} noise spectrum")
        for i in range(3):
            axs[i, j].grid(True, alpha=0.3)
    fig.suptitle(f"{title}  (trend window = {r['trendWindow']} frames)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summary_lines(r: dict, name: str) -> list[str]:
    u, fu = r["unit"], r["freqUnit"]
    L = [name, f"  Frames: {r['n']}   Frequency resolution: {r['frequency'][1] if r['frequency'].size > 1 else float('nan'):.4g} {fu}",
         f"  x noise: RMS {r['xRMS']:.3f} {u}, peak {r['xPeak']:.3f} {u};  2nd-difference noise {r['x2ndDiff']:.4f} {u}",
         f"  y noise: RMS {r['yRMS']:.3f} {u}, peak {r['yPeak']:.3f} {u};  2nd-difference noise {r['y2ndDiff']:.4f} {u}"]
    for a in "xy":
        L.append(f"  Top {a} peaks: " + "   ".join(f"{fr:.4g} {fu} ({amp:.3f} {u})" for fr, amp in r[a + "Peaks"]))
    L += ["  - " + w for w in r["warnings"]]
    return L
