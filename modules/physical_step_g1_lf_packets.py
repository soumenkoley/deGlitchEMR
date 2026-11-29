"""G1-localized sub-1-Hz residual wave-packet correction.

Production extraction of diagnostic_g1_lf_wavepacket_trial_v2.py.
No dependency on the notebook or ObsPy. Input and output are RAW COUNTS.
The input array is never modified.

This is an OPTIONAL third correction after physical-step LF reconstruction and
final high-frequency G2 SWT cleaning. It is not a replacement for either stage.

Requires numpy, scipy and PyWavelets (pywt).
"""

from fractions import Fraction

import numpy as np
import pywt
from scipy import ndimage, signal

__all__ = ["cleanG1LFWavepackets"]


def _cosine_event_gate(time_axis, windows, pad_sec, taper_sec):
    """Union of unit-core event windows with half-cosine tapers."""
    gate = np.zeros(time_axis.size, dtype=np.float64)
    for ev in windows:
        left = ev["start"] - pad_sec
        right = ev["end"] + pad_sec
        w = np.zeros_like(gate)
        core = (time_axis >= left) & (time_axis <= right)
        w[core] = 1.0
        if taper_sec > 0:
            lm = (time_axis > left - taper_sec) & (time_axis < left)
            rm = (time_axis > right) & (time_axis < right + taper_sec)
            w[lm] = 0.5 - 0.5 * np.cos(
                np.pi * (time_axis[lm] - (left - taper_sec)) / taper_sec
            )
            w[rm] = 0.5 + 0.5 * np.cos(
                np.pi * (time_axis[rm] - right) / taper_sec
            )
        gate = np.maximum(gate, w)
    return gate


def cleanG1LFWavepackets(
    counts,
    fsRaw,
    traceStartHourSec,
    g1WindowsSec,
    extractLen,
    *,
    g1PadSec=6.0,
    analysisFs=8.0,
    swtWavelet="sym4",
    swtLevel=6,
    useDetailLevels=(3, 4, 5, 6),
    activitySmoothSec=0.20,
    localBackgroundSec=20.0,
    minActivitySigma=3.5,
    minLocalContrast=1.5,
    mergeGapSec=0.25,
    minTransientSec=1.0,
    maxTransientSec=25.0,
    minQuietReferenceSec=30.0,
    clipSigma=1.5,
    correctionGain=1.0,
    edgePadSec=1.5,
    edgeTaperSec=8.0,
    analysisExtraPadSec=20.0,
    analysisExtraTaperSec=2.0,
    correctionBandHz=(0.055, 1.0),
):
    """Remove detected short sub-1-Hz packets near G1 windows from counts.

    Parameters
    ----------
    counts : 1-D array
        Full-buffer raw counts AFTER the existing G2 SWT correction.
    fsRaw : float
        Sampling frequency of this component (Hz).
    traceStartHourSec : float
        Actual start time of ``counts`` relative to hourStartThis (seconds).
    g1WindowsSec : iterable of (start, end)
        G1 intervals as seconds relative to hourStartThis, NOT sample indices.
    extractLen : float
        Duration of central processing hour (normally 3600 s). Background
        statistics use [0, extractLen) outside padded G1 windows.

    Returns
    -------
    dict
        ``status`` in {ok, no_g1, insufficient_quiet_reference, no_packets};
        ``cleaned_counts`` and ``correction`` match input length in raw counts;
        ``events`` lists accepted packet intervals in seconds relative to hour.
        Only ``correction`` is subtracted; no quiet baseline is subtracted.

    Notes
    -----
    Matches the accepted standalone V2 diagnostic, with minTransientSec=1.0.
    Output is deliberately time-localized around accepted wave packets.
    """
    xRaw = np.asarray(counts, dtype=np.float64)
    if xRaw.ndim != 1 or xRaw.size < 200:
        raise ValueError("counts must be a one-dimensional array with >= 200 samples")
    if not np.all(np.isfinite(xRaw)):
        raise ValueError("Input contains non-finite raw counts")
    if not np.isfinite(fsRaw) or fsRaw <= 0:
        raise ValueError("fsRaw must be positive and finite")
    if not np.isfinite(traceStartHourSec) or extractLen <= 0:
        raise ValueError("Invalid traceStartHourSec or extractLen")
    if not (0 < minTransientSec <= maxTransientSec):
        raise ValueError("Require 0 < minTransientSec <= maxTransientSec")
    if not (0 <= correctionGain <= 1):
        raise ValueError("Require 0 <= correctionGain <= 1")
    if clipSigma < 0 or minActivitySigma <= 0 or minLocalContrast <= 0:
        raise ValueError("Invalid positive coefficient threshold(s)")
    if (not np.isfinite(analysisFs) or analysisFs <= 0
            or analysisFs >= fsRaw):
        raise ValueError("analysisFs must be positive and less than fsRaw")
    if not (0 < correctionBandHz[0] < correctionBandHz[1] < analysisFs / 2):
        raise ValueError("Correction band must lie below analysis Nyquist")
    if swtLevel < 1 or not useDetailLevels or any(
        not (1 <= int(lev) <= swtLevel) for lev in useDetailLevels
    ):
        raise ValueError("Invalid SWT levels")

    g1Windows = [(float(a), float(b)) for a, b in g1WindowsSec]
    if any(not np.isfinite(a + b) or b < a for a, b in g1Windows):
        raise ValueError("Invalid G1 window")

    def _empty(status, quiet_seconds=None):
        return dict(
            status=status,
            cleaned_counts=xRaw.copy(),
            correction=np.zeros_like(xRaw),
            events=[],
            rejected_long=[],
            n_events=0,
            g1_windows=g1Windows,
            quiet_seconds=quiet_seconds,
            max_abs_correction=0.0,
            packet_band_rms_before=np.nan,
            packet_band_rms_after=np.nan,
            background_sigma_by_level={},
            swt_identity_rms=np.nan,
        )

    if not g1Windows:
        return _empty("no_g1")

    # Downsample with anti-aliasing, exactly as in the accepted V2 diagnostic.
    frac = Fraction(float(analysisFs / fsRaw)).limit_denominator(1000)
    up, down = frac.numerator, frac.denominator
    fsA = fsRaw * up / down
    if not np.isclose(fsA, analysisFs, rtol=1e-10, atol=1e-8):
        raise ValueError("analysisFs is not rationally compatible with fsRaw")
    xA = signal.resample_poly(xRaw, up, down)
    tA = np.arange(xA.size, dtype=np.float64) / fsA + traceStartHourSec

    roiA = np.zeros(xA.size, dtype=bool)
    for a, b in g1Windows:
        roiA |= ((tA >= a - g1PadSec) & (tA <= b + g1PadSec))
    quietA = (tA >= 0.0) & (tA < float(extractLen)) & ~roiA
    quietSec = float(np.count_nonzero(quietA)) / fsA
    if quietSec < minQuietReferenceSec:
        return _empty("insufficient_quiet_reference", quiet_seconds=quietSec)

    block = 2 ** swtLevel
    padRight = (-xA.size) % block
    xPad = np.pad(xA, (0, padRight), mode="reflect") if padRight else xA.copy()
    coeffOriginal = pywt.swt(xPad, swtWavelet, level=swtLevel)
    coeffs = [[a.copy(), d.copy()] for (a, d) in coeffOriginal]

    sigmaQuietByLevel = {}
    anomalyMasks = []
    for lev in useDetailLevels:
        j = swtLevel - lev  # SWT orders levels L, ..., 1
        d = np.asarray(coeffs[j][1][:xA.size], dtype=np.float64)
        dq = d[quietA]
        med = np.median(dq)
        sigma = 1.4826 * np.median(np.abs(dq - med))
        sigma = max(float(sigma), 1e-12 * max(1.0, float(np.max(np.abs(d)))))
        sigmaQuietByLevel[int(lev)] = sigma

        env = ndimage.gaussian_filter1d(
            np.abs(d), sigma=max(0.5, activitySmoothSec * fsA), mode="nearest"
        )
        nLocal = max(3, int(round(localBackgroundSec * fsA)))
        if nLocal % 2 == 0:
            nLocal += 1
        localTypical = ndimage.median_filter(env, size=nLocal, mode="nearest")
        anomalyMasks.append(
            (env >= minActivitySigma * sigma)
            & (env >= minLocalContrast * np.maximum(localTypical, 0.5 * sigma))
        )

    combined = roiA & np.logical_or.reduce(anomalyMasks)
    nBridge = max(1, int(round(mergeGapSec * fsA)))
    if nBridge > 1:
        combined = ndimage.binary_closing(
            combined, structure=np.ones(nBridge), border_value=0
        )
    regions, nRegions = ndimage.label(combined)

    eventWindows = []
    rejectedLong = []
    for k in range(1, nRegions + 1):
        ii = np.flatnonzero(regions == k)
        if not ii.size:
            continue
        a, b = int(ii[0]), int(ii[-1])
        dur = (b - a + 1) / fsA
        if dur < minTransientSec:
            continue
        event = dict(start=float(tA[a]), end=float(tA[b]), duration=float(dur))
        if dur > maxTransientSec:
            rejectedLong.append(event)
        else:
            eventWindows.append(event)

    if not eventWindows:
        out = _empty("no_packets", quiet_seconds=quietSec)
        out["rejected_long"] = rejectedLong
        out["background_sigma_by_level"] = sigmaQuietByLevel
        return out

    # Use a BROAD analysis gate and ONE final output taper (accepted V2 design).
    gateA = _cosine_event_gate(tA, eventWindows, edgePadSec, edgeTaperSec)
    gateAnalysisA = _cosine_event_gate(
        tA, eventWindows,
        edgePadSec + analysisExtraPadSec,
        edgeTaperSec + analysisExtraTaperSec,
    )
    for lev in useDetailLevels:
        j = swtLevel - lev
        dOld = coeffs[j][1][:xA.size]
        cutoff = clipSigma * sigmaQuietByLevel[int(lev)]
        excess = np.sign(dOld) * np.maximum(np.abs(dOld) - cutoff, 0.0)
        coeffs[j][1][:xA.size] = dOld - correctionGain * gateAnalysisA * excess

    xA_recon = pywt.iswt(coeffOriginal, swtWavelet)[:xA.size]
    swtIdentityRMS = float(np.sqrt(np.mean((xA_recon - xA)**2)))
    xA_trial = pywt.iswt([(a, d) for a, d in coeffs], swtWavelet)[:xA.size]
    corrA = xA_recon - xA_trial
    sosBand = signal.butter(
        4, correctionBandHz, btype="bandpass", fs=fsA, output="sos"
    )
    corrA = signal.sosfiltfilt(sosBand, corrA)
    corrRaw = signal.resample_poly(corrA, down, up)
    if corrRaw.size < xRaw.size:
        corrRaw = np.pad(corrRaw, (0, xRaw.size - corrRaw.size))
    corrRaw = corrRaw[:xRaw.size]

    tRaw = np.arange(xRaw.size, dtype=np.float64) / fsRaw + traceStartHourSec
    gateRaw = np.interp(tRaw, tA, gateA, left=0.0, right=0.0)
    corrRaw *= gateRaw
    corrected = xRaw - corrRaw
    if not np.all(np.isfinite(corrected)):
        raise FloatingPointError("Corrected waveform has non-finite counts")

    # Event-core RMS is a diagnostic only; not an acceptance threshold.
    eventCore = np.zeros(tRaw.size, dtype=bool)
    for ev in eventWindows:
        eventCore |= ((tRaw >= ev["start"]) & (tRaw <= ev["end"]))
    rmsBefore = rmsAfter = np.nan
    if np.any(eventCore):
        sosAssess = signal.butter(
            4, correctionBandHz, btype="bandpass", fs=fsRaw, output="sos"
        )
        bandIn = signal.sosfiltfilt(sosAssess, xRaw)
        bandOut = signal.sosfiltfilt(sosAssess, corrected)
        rmsBefore = float(np.sqrt(np.mean(bandIn[eventCore] ** 2)))
        rmsAfter = float(np.sqrt(np.mean(bandOut[eventCore] ** 2)))

    return dict(
        status="ok",
        cleaned_counts=corrected,
        correction=corrRaw,
        events=eventWindows,
        rejected_long=rejectedLong,
        n_events=len(eventWindows),
        g1_windows=g1Windows,
        quiet_seconds=quietSec,
        max_abs_correction=float(np.max(np.abs(corrRaw))),
        packet_band_rms_before=rmsBefore,
        packet_band_rms_after=rmsAfter,
        background_sigma_by_level=sigmaQuietByLevel,
        swt_identity_rms=swtIdentityRMS,
    )
