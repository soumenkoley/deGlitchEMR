# Seismic glitch detection and cleaning pipeline — v2.2

**Technical documentation, configuration reference, and parameter-study guide**  
**Status:** Research software; v2.2 is the current tested candidate, not a universally validated seismic/instrumental signal separator.  
**Document date:** 29 November 2026  
**Scope:** Hourly processing of broadband seismic counts using a response-derived acceleration-step model, G1/G2 detections, stationary-wavelet-transform (SWT) cleaning, boundary-aware fitting, and PSD statistics.

> **Core principle:** Remove instrumental disturbances when there is sufficient evidence, without forcing the cleaned waveform to return to an arbitrary baseline. A visible residual step or an explicitly unresolved event is preferable to creating an artificial long-period excursion by overfitting the assumed background.

This is a **software/user and developer guide**, not a journal methods section. It documents the actual processing architecture and tunable settings, distinguishes model assumptions from demonstrated instrument physics, and proposes reproducible sensitivity experiments. It does **not** claim that every subtraction is physically identified, that a lower PSD proves better cleaning, or that the suggested sweep values have already been validated.

---

## Contents

1. [Purpose and design principles](#1-purpose-and-design-principles)
2. [Code organization and dependencies](#2-code-organization-and-dependencies)
3. [Inputs, units, time conventions, and outputs](#3-inputs-units-time-conventions-and-outputs)
4. [End-to-end processing pipeline](#4-end-to-end-processing-pipeline)
5. [Stage 1: mathematical model and inversion](#5-stage-1-mathematical-model-and-inversion)
6. [Boundary-aware processing (v2.2)](#6-boundary-aware-processing-v22)
7. [Configuration in the notebook](#7-configuration-in-the-notebook)
8. [Complete parameter reference](#8-complete-parameter-reference)
9. [Which parameters should be tested?](#9-which-parameters-should-be-tested)
10. [Month-scale experiment design](#10-month-scale-experiment-design)
11. [Diagnostics, quality checks, and interpretation](#11-diagnostics-quality-checks-and-interpretation)
12. [Failure modes and troubleshooting](#12-failure-modes-and-troubleshooting)
13. [Known limitations and software-maintenance notes](#13-known-limitations-and-software-maintenance-notes)
14. [References and further reading](#14-references-and-further-reading)

---

## 1. Purpose and design principles

The pipeline addresses instrumental glitches in seismic recordings, including large low-frequency excursions and short transients. These can contaminate spectra and increase data loss when otherwise useful windows must be discarded. The objective is to reconstruct and subtract **supported instrumental contributions in raw counts**, preserve the underlying seismic waveform as far as possible, and produce reproducible PSD/histogram products.

The architecture grew out of several observed limitations of earlier approaches:

- A dense global acceleration-step inversion could fit a complicated disturbance, but many weak late coefficients could combine to create artificial low-frequency excursions or compensating recoveries.
- Fixing a single distant quiet reference could bias a long episode; a local pre-G1 reference often behaved better.
- Increasing the onset-selection threshold could suppress false late responses but also remove weak physical contributions needed elsewhere in the same episode.
- Enforcing a sloping baseline or a prescribed return to an initial level created unwanted compensation. A genuinely observed level difference need not be explained by a calibrated transient.
- Compressing each event into a single fixed waveform shape (v1) was often too restrictive; **v2 restores independently adjustable physical onset amplitudes**.
- A glitch beginning before the current hour may leave a recovery tail in the target hour; fitting only current-hour onsets misses its excitation history.

**Design commitments**

1. Keep the response-derived acceleration-step model central to Stage 1.
2. Use G1 to localize where new physical excitations may occur; use independent G2 observations as evidence rather than treating every dense-inverse feature as instrumental.
3. Fit relevant physical amplitudes **jointly**; do not permanently freeze earlier event amplitudes in the production inversion.
4. Permit fitting-only nuisance constants and event-associated level changes, but **never subtract these nuisance terms** from raw data.
5. Optionally allow a small number of G2-timed *empirical* slow decaying pulses. These **are subtracted if selected**, so their admission needs particular scrutiny.
6. Do not splice separately corrected episode baselines, impose endpoint slopes, or require recovery to the pre-event level.
7. If essential evidence or numerical consistency is missing, preserve the affected Stage-1 data rather than invent a correction. Continue with unrelated events and the downstream stages where possible.
8. Compare against raw and intermediate signals, not just the final PSD.

## 2. Code organization and dependencies

### 2.1 Modules and their responsibilities

The working notebook imports local modules from `modules/`. Names below correspond to the supplied implementation; adapt paths to the repository layout without changing the APIs.

| Module / object | Responsibility |
|---|---|
| `deGlitch.pyw` / `deGlitch` | Response-derived G1 detection, initial G2 SWT peak catalog, component-peak merging, and other historical utilities. |
| `oldDeGlitch.pyw` / `oldDeGlitch` | Acceleration-domain refinement of broad G1 windows into G2 search intervals. |
| `stage1_event_joint_v1.py` | Shared `Stage1Settings` base class and helper functions used by v2 (not the production v1 fit). |
| `stage1_event_joint_v2.py` | `fit_event_joint_v2`: dense onset proposal, G2 admission, joint physical/nuisance fit, optional slow pulses, native-count synthesis, quality gates. |
| `stage1_boundary_extension_v22.py` | Previous-hour context, verification of a pre-event reference, extended G1/G2 catalog, and exact mapping of an accepted extended correction to current-hour samples. |
| `procStream` | Waveform loading, raw-data completeness checks, and conversion to calibrated acceleration for G2/PSD processing. |
| `physical_step_g1_lf_packets` / `g1LFpackets` | G1-localized SWT residual-packet cleaning in Stages 3 and 4. |
| `psdEst` | Hourly PSDs, exclusion/masking products, and PSD histograms. |

The Stage-1 solver imports **NumPy**, **SciPy** (`signal`, `ndimage`, `LinearOperator`, `lsmr`), and the shared v1 helper module. The wider notebook uses **ObsPy** for seismic streams and response handling, **PyWavelets** for SWT operations, and **Matplotlib** for diagnostic plots. Package versions and instrument-response files should be recorded for each published production run; this document does not assert a tested version matrix.

The v2 solver uses the instrument response to build a template in native counts, for example through `deGlitch.makeAccelerationStepTemplate(...)` with the relevant network, station, location, channel, sample rate, and response epoch. The template is **component- and response-dependent**; it is not an interchangeable generic waveform. In the investigated notebook, template creation used `templateSec=200`, `preSec=30`, `simulationSec=600`, and `normalize=False`. These are *template-generation* settings defined separately from `lfJointParameters`.

### 2.2 Minimal import and setting construction

```python
from modules import stage1_event_joint_v2 as stage1Joint
from modules import stage1_boundary_extension_v22 as stage1Boundary

# The dictionaries are defined in the notebook settings cell.
lfJointSettings = stage1Joint.Stage1Settings(**lfJointParameters)

# Same G2 SWT algorithm, but different high-pass corner for the FINAL pass.
g2FinalSWTParameters = {
    **lfBoundaryG2SWTPeakParameters,
    "highpassFreq": 0.5,
}
```

Do not confuse the **initial** high-pass SWT pass (`1.0 Hz`, *catalog only*) with the **final** G2 SWT pass (`0.5 Hz`, *actually applied to Stage-1-cleaned counts*).

## 3. Inputs, units, time conventions, and outputs

### 3.1 Required inputs

- Complete native-sampling **raw counts** for each requested hour, including the required read buffers.
- Instrument response metadata consistent with the seismic trace and the epoch used to generate the acceleration-step template.
- G1 broad intervals, represented by sample indices.
- Refined G2 search intervals and a component-merged G2 onset-time catalog.
- The `Stage1Settings` parameters and, when needed, previous-hour context.
- Data-processing settings such as `hourStartThis`, `extractLen`, `dataBuffB`, `dataBuffTotStart`, `dataBuffTotEnd`, channel indices, and acceleration-conversion `preFilt`.

### 3.2 Time and index conventions — essential for correctness

| Item | Convention |
|---|---|
| G1 interval `(a, b)` | Sample indices on the G1 detector's analysis grid, starting at `hourStartThis - dataBuffB`. |
| G1 interval in seconds | Approximately `(a / fsG1 - dataBuffB, b / fsG1 - dataBuffB)`, relative to the target hour start. |
| G2 onset catalog | Seconds relative to the applicable hour start, not native sample indices. |
| Stage-1 inverse grid | Usually `grid_fs = 5 Hz` (one potential onset every `0.2 s`). |
| Native Stage-1 output | Full raw-count array with **the same start time, sample rate, and length** as the corresponding input trace. |
| Previous-hour extended fit | Fitted relative to the preceding hour; mapped by checked integer sample offsets back onto the original current-hour raw trace. |
| Target output | Only the current processing hour contributes to the hourly PSD products, even when the physical fit used more context. |

In the investigated notebook, `extractLen=3600 s`, `dataBuffB=60 s`, and `dataBuffTotStart=dataBuffA+dataBuffB` with `dataBuffA=180 s`. The data read has additional padding on both sides to support filtering and response correction. These are **not** automatically interchangeable with the Stage-1 history window or `lookahead_sec`.

**Units:** Stage-1 subtraction and its plotted correction are in raw instrument **counts**; G2 interval refinement is performed on response-corrected acceleration; PSDs are computed after the relevant waveform processing. Do not compare threshold values directly across units.

### 3.3 Main intermediate streams

| Object | Meaning |
|---|---|
| `streamAll` | Original raw counts. |
| `streamAllLF` | Counts after accepted Stage-1 physical reconstruction. |
| `streamAllStage2` | Counts after final G2 SWT transient cleaning. |
| `streamAllStage3` | Counts after G1-localized sub-1-Hz residual packet cleaning. |
| `streamAllStage4` | Counts after the very-low-frequency residual packet pass. |
| `processedStream`, `processedStreamClean` | Acceleration-domain data used for detection and/or PSD analysis. |
| `stage1JointFitsAll` | Per-station/per-component Stage-1 fitting results for the current hour. |
| `productionFitLog`, `boundaryHistoryLog` | Structured fitting/fallback and boundary-history diagnostics. |
| `lfPacketFitLog`, `lfVeryLowFitLog` | Downstream packet-stage diagnostics. |

The v2 result uses `model_native`, `cleaned_counts`, `onset_times_hour`, `amplitudes`, `baseline_reference`, and `diagnostics`. `nuisance_model_lp` is a **diagnostic low-pass fitting model**, *not* a signal to subtract.

---

## 4. End-to-end processing pipeline

The stages are numbered according to **the cleaned waveform outputs**; some detector calls precede Stage 1 in execution so their G2 catalog can inform Stage-1 inference.

```text
Buffered raw counts + instrument responses
                |
          Raw completeness check
                |
       G1 broad-window detector
          (physics/variance pursuit)
                |
     Acceleration-domain G2 interval refinement
                |
    Initial high-pass SWT pass on RAW counts
       (extract G2 onset catalog ONLY)
                |
    [if opening G1] previous-hour history check
                |
    STAGE 1 — v2 joint physical reconstruction
    - candidate onset selection on dense 5-Hz grid
    - G2 template-evidence admission
    - pre-G1 reference or free constant
    - joint physical + nuisance-level amplitude fit
    - optional G2-timed slow-pulse selection
    - physical-only subtraction on native grid
                |
    STAGE 2 — final G2 SWT spike removal
                |
    STAGE 3 — G1-localized LF wave packets
                |
    STAGE 4 — very-low-frequency wave packets
                |
       Acceleration conversion + hourly PSDs
                |
        Histograms / diagnostic logs
```

### 4.1 G1: broad instrumental-activity windows

`deGlitch.detectPhysicsG1HorizontalWindows` evaluates a response-derived variance-pursuit model independently on the available horizontal components, applies a high-confidence variance-reduction criterion and backward pruning, builds padded windows around retained events, and merges overlaps. These **broad windows are a search support**, not proof that every sample inside them is instrumental. For BSDL the working horizontal channel is handled specially; other stations use the two horizontal channels.

### 4.2 Refined G2 activity and the initial peak catalog

`oldDeGlitch.refineGlitchesDeconvolvedNew` (or the BSDL variant) works on response-corrected acceleration and narrows the broad G1 windows. The initial `deGlitch.cleanGlitchesG2SWT` call runs on raw counts with a `1.0 Hz` high-pass corner to **extract packet peak times**; its cleaned waveform is deliberately **not** applied at this step. Peaks from different components can be merged using `coincidenceSec` (currently `0.5 s`). The resulting catalog informs Stage-1 candidate acceptance and regularization.

### 4.3 Stage 1: joint low-frequency physical reconstruction

Detailed in [Section 5](#5-stage-1-mathematical-model-and-inversion). Crucially, only the reconstructed calibrated step responses and any admitted empirical slow pulses are subtracted. Fitted reference constants and nuisance level transitions are not.

### 4.4 Stage 2: final G2 SWT spike removal

The same SWT cleaner runs on `streamAllLF`, now with `highpassFreq=0.5 Hz`. Its accepted `cleaned_by_stream` arrays are assigned to `streamAllStage2`. The earlier peak-catalog pass and this final applied pass must not be conflated.

### 4.5 Stage 3: residual LF packet removal

The first `g1LFpackets.cleanG1LFWavepackets` pass works on Stage-2 counts. Its configured correction band is `0.055–1.0 Hz`, and it searches around G1 intervals with local padding and transient-duration/contrast criteria. Horizontal components are enabled by default; vertical cleaning is optional. Accepted corrections are in raw counts and are applied to create `streamAllStage3`.

### 4.6 Stage 4: very-low-frequency residual packet removal

The second packet pass processes Stage-3 counts, targeting `0.025–0.12 Hz` with longer analysis context, lower-frequency SWT levels, and longer accepted transient durations. Stage 4 may be disabled independently for ablation studies. Its result is `streamAllStage4`.

### 4.7 PSD and histogram products

The notebook compares at least three classes of PSDs: uncleaned data, data excluding detected glitches, and data cleaned through the full waveform pipeline. It also computes a second PSD/histogram family with nominal `900 s` resolution. In the examined hourly cell the histogram bounds were `psdMin=1e-30`, `psdMax=1e-8`, `nPsdBins=220`, `freqMin=0.05 Hz`, `freqMax=20 Hz` (provided elsewhere in the notebook). Preserve frequency grids and valid-hour selection when comparing settings.

---

## 5. Stage 1: mathematical model and inversion

### 5.1 Physical and fitting-only components

For the low-pass waveform $x_{\mathrm{LP}}(t)$, the v2 model is

```math
 x_{\mathrm{LP}}(t)
 = B_{\mathrm{ref}}
 + \sum_j A_j\,g_{\mathrm{LP}}(t-\tau_j)
 + \sum_k C_k H_k(t)
 + \sum_l D_l h_l(t)
 + \varepsilon(t).
```
- $g_{\mathrm{LP}}$: low-pass form of the calibrated, response-derived acceleration-step waveform.
- $\tau_j$: candidate excitation times *inside G1 support*; $A_j$ are individually adjustable signed amplitudes.
- $B_{\mathrm{ref}}$: median of a stable observed pre-G1 window, or an unpenalized **free constant** if none is available.
- $H_k$: rapid event-timed **nuisance** level transitions (fitting only).
- $h_l$: optional G2-timed, causal **empirical slow decaying pulses** (eligible for subtraction).

Only

```math
 m_{\mathrm{physical}}(t)
 = \sum_j A_j g(t-\tau_j) + \sum_l D_l h_l(t)
```
is reconstructed on the native grid and subtracted:

```math
 x_{\mathrm{clean}}(t)=x_{\mathrm{raw}}(t)-m_{\mathrm{physical}}(t).
```
**No fitted nuisance baseline is subtracted.** A residual level difference is permitted. A smooth, plausible-looking cleaned trace is not itself proof of correct separation.

### 5.2 Initial dense deconvolution: onset proposals only

Raw counts and the step template are low-pass filtered using a fourth-order Butterworth low-pass (`lowpass_hz`, normally `1.0 Hz`) and sampled on the inverse grid (`grid_fs`, normally `5 Hz`). An implicit convolution operator is used in a damped LSMR solve. **Only in this proposal stage**, constant and linear vectors are projected out to avoid an ill-conditioned near-DC inverse:

```math
\min_{\mathbf q}\;
\lVert P(K\mathbf q-\mathbf x)\rVert_2^2
+\lambda_{\mathrm{dense}}^2\lVert\mathbf q\rVert_2^2,
\quad
\lambda_{\mathrm{dense}}=
\alpha_{\mathrm{dense}}\,\lVert k\rVert_2.
```
Here $\alpha_{\mathrm{dense}}$ denotes the notebook parameter `dense_damp_fraction`, and $k$ is the inverse-grid response kernel. The dense solution $\mathbf q$ is **not subtracted**. Its locally smoothed RMS is

```math
R_j = \sqrt{\frac{1}{N_j}\sum_{p \in W_j} q_p^2}.
```

Here `W_j` is the set of samples in the moving window centered on index `j`, `N_j` is their number, and the window width is controlled by `group_width_sec`. A robust noise scale $\sigma_q$ is estimated using dense coefficients outside G1 when there are enough; otherwise the estimator falls back to the full dense coefficient array.

### 5.3 Independent G2 evidence and selected onsets

Each G2 onset can be tested by removing a **quadratic local background** from both the observed low-pass waveform and a shifted step-response template. The maximum squared normalized template correlation over shifts `−1, 0, +1 s` must meet `min_g2_local_template_gain`. This quadratic removal is **only a screening calculation**: it is **not** a fitted or subtracted quadratic background in the final physical reconstruction.

For a G1 episode with at least one admitted G2 onset, the selection rule depends on proximity to G2:

**Within the G2 support radius**, the onset proposal must satisfy:

```math
R_j \ge s_{\mathrm{linked}}\,\sigma_q
```

**Outside the G2 support radius**, it must satisfy the stricter condition:

```math
R_j \ge s_{\mathrm{unsupported}}\,\sigma_q
```

An onset at time `tau_j` is inside the G2 support radius when its absolute distance from an admitted G2 detection is no more than `r_G2` (`g2_support_radius_sec`). Here $s_{\mathrm{linked}}$ is `island_sigma`, $s_{\mathrm{unsupported}}$ is `unsupported_onset_sigma`, and $r_{\mathrm{G2}}$ is `g2_support_radius_sec`. Admitted G2 onset positions are additionally inserted into the candidate set. The v2 solver **does not compress the selected coefficients into one event-island amplitude**; every selected onset has its own fitted coefficient. Strong candidates away from G2 may enter **only inside an episode containing admitted G2 evidence**. A G1-only episode with no admitted G2 support is not automatically cleaned by Stage 1.

### 5.4 Baseline-reference selection

The ordinary solver searches backward from the **first G1 episode in its fitting problem**, preferring the nearest stable candidate window. It estimates the median level and a robust MAD-based drift check. Parameters govern preferred duration, guard, search distance, minimum duration, and maximum permitted relative drift.

- **Observed reference available:** use the median of the chosen pre-G1 window as $B_{\mathrm{ref}}$.
- **No acceptable reference:** fit one unpenalized unknown constant; the fit can still proceed for ordinary hours.
- **Subsequent G1 episodes:** do **not** require separate fixed pre-event baselines. Event-timed nuisance levels can account for changes across the fitted record.
- **Never** require the signal to return to its entry level after G1, and never fit a prescribed baseline slope through G1.

An observed reference is a local statistic, **not proof of absence of seismic motion**; the present stability test is relative to the window's MAD, not an absolute seismic-noise classifier.

### 5.5 Nuisance level transitions

When enabled, G2 cluster endpoints propose a limited number of transition times. For a transition beginning at time `t_k`, the basis is a short ramp:

```math
H_k(t) = \min\left(1,\max\left(0,\frac{t-t_k}{T_{\mathrm{level}}}\right)\right).
```

This expression is zero before `t_k`, rises linearly from zero to one over the transition duration, and remains at one afterward. Here $T_{\mathrm{level}}$ is `nuisance_transition_sec`. Its amplitude is estimated **jointly** with physical amplitudes. Each nuisance term remains at its new level after the transition, but is never part of the applied correction. This can prevent a collection of physical steps from being used merely to satisfy an uncertain offset.

### 5.6 Optional slow causal responses

The empirical slow component is **zero before its onset**, at time `t_k`. At and after that onset, it is defined by:

```math
h(t;t_k,T,T_r) = (1-e^{-(t-t_k)/T_r})e^{-(t-t_k)/T}, \qquad t\ge t_k.
```

Thus `h(t) = 0` when `t < t_k`. The rise factor and decaying factor make the response causal and transient, not a permanent offset. The parameter `slow_rise_sec` specifies the rise timescale `T_r`, while `slow_tau_sec` specifies **candidate decay timescales** $T$ (not the event onset). The candidate onset is the end of a G2 cluster. The solver fits a no-slow model first, scores candidate slow pulses against the remaining local residual, keeps at most `max_slow_per_episode`, and then **jointly refits all accepted terms**. The partial-gain score is a proposal test, not a definitive source classifier; pulses are not individually revalidated after the final joint refit.

Unlike nuisance levels, selected slow pulses **are actually subtracted**. They are an empirical extension, **not an independently calibrated component of the nominal acceleration-step response**.

### 5.7 Joint fitting and regularization

For accepted onsets, nuisance levels, and slow pulses, a single implicit, weighted, column-normalized ridge problem is solved with LSMR. Schematically,

```math
\min_{\mathbf A,\mathbf C,\mathbf D}
\lVert W^{1/2}(\mathbf x-K\mathbf A-H\mathbf C-S\mathbf D-B_{\mathrm{ref}})\rVert_2^2
+\lambda_{\mathrm{G2}}\lVert \mathbf u_{\mathrm{G2}}\rVert_2^2
+\lambda_{\mathrm{weak}}\lVert \mathbf u_{\mathrm{weak}}\rVert_2^2
+\lambda_{\mathrm{nuis}}\lVert \mathbf v\rVert_2^2
+\lambda_{\mathrm{slow}}\lVert \mathbf s\rVert_2^2.
```
The ridge penalties apply to **column-normalized coefficients**, not to raw amplitudes in different physical units. The optional unknown constant has zero penalty. The implementation also downweights the interior of unusually long G1 episodes, so their many samples do not overwhelm shorter episodes. There is **no derivative penalty** and no fitted global slope in this final objective.

### 5.8 Native-grid synthesis and acceptance

The signed onset amplitudes are mapped onto native sample positions, including fractional-sample interpolation; the complete calibrated step template is convolved on the native grid. Selected slow pulses are added on that grid. The synthesized correction is compared with the low-pass inverse-grid prediction.

The fit is rejected if any of these fail:

- model values are nonfinite;
- native-versus-inverse-grid relative consistency exceeds `max_native_grid_error_ratio`;
- weighted fitting gain falls below `min_shape_gain`;
- the 95th-percentile physical correction/data magnitude ratio exceeds `max_physical_ratio`.

On rejection, the Stage-1 physical model is **zeroed**, so the raw counts pass through Stage 1 unchanged for that component. These are numerical/fit safeguards, **not** certificates of instrumental origin. The local fitting gain is defined in code using RMS ratios; it is **not** a pure causal-identification score.

---

## 6. Boundary-aware processing (v2.2)

### 6.1 Why the preceding hour matters

An excitation can occur before the target hour and contribute a long calibrated response tail inside it. A current-hour-only G1/G2 catalog may contain the recovery without the original onset, leaving a legitimate physical contribution unmodellable. Merely increasing the raw read buffer does not automatically extend the **detected G1/G2 excitation support**.

### 6.2 Trigger and valid history paths

The notebook checks whether the **first current G1** reaches `t=0` (with tolerance), or is clipped at the left detector prebuffer boundary. Only then is the previous hour read. There are three meaningful cases:

| Previous-hour evidence | Action |
|---|---|
| **Connected G1:** previous G1 links to current opening G1, and its earlier onset and stable pre-event reference are observed | Build a two-hour joint G1/G2 catalog and refit using ordinary v2. |
| **No matching previous G1:** earlier observations contain a stable pre-event reference | **Valid v2.2 path.** Fit the current opening G1 using the longer context; absence of previous G1 is not a rejection reason. |
| **Separated earlier G1:** previous G1 is unrelated and a stable reference exists only after its designated recovery guard | Use the quiet interval as history while excluding the unrelated old event from the fitted support. |

A stable reference is *measured* by the same general MAD/drift logic; absence of G1 detections alone is not proof of quiet.

### 6.3 Unresolved boundary event

If the previous hour is missing/incomplete, a connected episode started before the previous analysis window, no qualifying pre-event reference can be found, or the extended fit cannot be accepted, the default is to **skip only the opening G1 in Stage 1**. Later independent G1 episodes in the current hour still run through v2. The original current-hour streams retain their shape, and the downstream Stage-2/3/4 operations remain available.

This conservative policy is controlled by `lfBoundarySkipUnresolvedOpeningG1=True`; changing it is a **risk-policy experiment**, not a simple numerical optimization.

### 6.4 Mapping the extended correction back

An accepted extended model is mapped onto the current-hour trace by verifying:

1. matching native sampling rates;
2. an integral native-sample offset for the reloaded current-hour trace;
3. matching overlapping raw samples (within a small numeric tolerance);
4. finite model samples and a valid, observed pre-G1 reference.

Only the physical correction is cropped and subtracted. **No baseline splicing or arbitrary jump is introduced at the hour boundary.** Because fitting uses more context, different independently processed hours need not yield identical coefficients; consistency across overlapping time intervals remains a valuable validation test.

### 6.5 History parameters are not Stage-1 physics parameters

The boundary trigger, linking gap, reference-search stride, and recovery guard affect **data eligibility and available context**, not the calibration of $g(t)$. They should be tested specifically on start-of-hour cases rather than mixed indiscriminately with the physical-onset thresholds.

---

## 7. Configuration in the notebook

The recommended current workflow is **one manually maintained settings cell**, followed by the processing cell. Moving settings to JSON or YAML can come later; no separate configuration system is required to understand the method.

### 7.1 One source of truth for repeated detector calls

Keep the existing dictionary names if they are already used in the notebook. Reuse them for both current-hour and previous-hour detection.

```python
# Same G1 settings for current hour and boundary history.
g1Now = deGlitch.detectPhysicsG1HorizontalWindows(
    streamAll, horizontalIndices, template, tTemplate,
    hourStart=hourStartThis, extractLen=extractLen,
    overlapBuffer=dataBuffB,
    **lfBoundaryG1DetectorParameters,
)

# Same G2 refinement settings for both contexts.
if stationNow == 'BSDL':
    intervals = oldDeGlitch.refineGlitchesDeconvolvedBSDLNew(
        processedStream, eventsPassHorAll[dNo],
        indH1=ci[1], indV=ci[2], **lfBoundaryG2RefineParameters)
else:
    intervals = oldDeGlitch.refineGlitchesDeconvolvedNew(
        processedStream, eventsPassHorAll[dNo],
        indH1=ci[0], indH2=ci[1], indV=ci[2],
        **lfBoundaryG2RefineParameters)
intervals = [] if intervals is None else intervals

# Initial SWT pass: catalog only.
stage2Now = deGlitch.cleanGlitchesG2SWT(
    streamAllStage1=streamAll, componentIndices=componentIndices,
    searchIntervals=refinedEventsHorAll[dNo],
    hourStart=hourStartThis, extractLen=extractLen,
    overlapBuffer=dataBuffB,
    **lfBoundaryG2SWTPeakParameters)

# Final SWT pass: applied after Stage 1; ONLY highpassFreq differs.
stage2Final = deGlitch.cleanGlitchesG2SWT(
    streamAllStage1=streamAllLF, componentIndices=componentIndices,
    searchIntervals=refinedEventsHorAll[dNo],
    hourStart=hourStartThis, extractLen=extractLen,
    overlapBuffer=dataBuffB,
    **g2FinalSWTParameters)
```

**Do not** use `highpassFreq=1.0` for the final pass by accident. The currently tested distinction is `1.0 Hz` for peak extraction and `0.5 Hz` for actual Stage-2 cleaning. Build `g2FinalSWTParameters` *after* changing the shared peak dictionary so its derived values are current.

### 7.2 Keep the original tested run as a frozen reference

Before changing settings for research sweeps, save a copy of the exact notebook settings and source files. For each later experiment, change **one named knob or one intentionally coupled pair** and record that difference. Do not silently substitute a module default for an explicitly chosen notebook value.

### 7.3 Illustrative manual parameter override

```python
lfJointParameters = dict(
    # ... all current reference values ...
    island_sigma=1.4,
    unsupported_onset_sigma=5.0,
    ridge_weak=0.06,
    # ... remaining parameters ...
)

# For a single controlled experiment:
lfJointParameters["unsupported_onset_sigma"] = 7.0

# Reconstruct the settings object AFTER edits:
lfJointSettings = stage1Joint.Stage1Settings(**lfJointParameters)
```

The ellipses are illustrative; the full dictionary should be retained from the working notebook. If parameters are changed in-place after `lfJointSettings` has been constructed, recreate the settings object before starting the hourly loop.

---

## 8. Complete parameter reference

**How to read the tables:** *Reference* is the discussed current value (not a scientific optimum). *Sweep* gives **candidate experiments**, not proven improvements; `—` means keep fixed unless investigating a specific issue. Some settings affect **admission**, others **amplitude fitting**, and others **fail-safe acceptance**. A large improvement in a global fit score is not automatically successful deglitching.

> **Version note:** The preserved `stage1_joint_v22_full_hourly_cell.py` snapshot uses `dense_maxiter=450`, while the later manually reviewed `lfJointParameters` uses `dense_maxiter=4000`. This document follows the **later explicitly discussed value of `4000`** in the table below. Record the actual committed notebook value as the reference when publishing results. All other listed values reflect the parameter blocks discussed for the working v2.2 configuration.

### 8.1 Run controls and component switches

| Setting | Reference | Role | Suggested study |
|---|---:|---|---|
| `nHours` | 1 in tests | Consecutive hours per processing invocation. | Set for batch size; not a physics sweep. |
| `startHourOffset` | Hour-dependent | Offset from `dateStart` for chunk start. | Record exact timestamps. |
| `coincidenceSec` | 0.5 s | Merge component G2 peaks close in time. | 0.25 / **0.5** / 1.0 s (secondary). |
| `lfJointEnabled` | True | Enable/disable physical Stage 1. | Disabled ablation control only. |
| `lfJointCleanVertical` | False | Apply physical Stage 1 to vertical channel too. | Separate channel-level validation. |
| `lfJointExtendEndG1` | True | Extend G1 excitation support near **end** of target hour. | Retain; study with boundary tests. |

### 8.2 Stage 1: grid, fitting windows, dense proposal (11 parameters)

| `lfJointParameters` key | Reference | Operational meaning | Candidate values / priority |
|---|---:|---|---|
| `lowpass_hz` | 1.0 Hz | Low-pass observation and template for physical inverse; raw output stays native broadband counts. | — initially; later 0.7 / **1.0** / 1.3 Hz if justified by response and seismic content. |
| `grid_fs` | 5.0 Hz | Candidate-onset grid (0.2 s spacing at reference setting). | — initially; numerical test 4 / **5** / 8 Hz. |
| `fit_margin_sec` | 35 s | Include observations before each G1 interval in joint fit. | 20 / **35** / 60 s (low priority). |
| `post_margin_sec` | 90 s | Include observations after each G1 interval to constrain the physical tail; does **not** truncate synthesis. | 60 / **90** / 150 s (medium). |
| `lookahead_sec` | 90 s | Maximum allowed extra fit extent toward/after target-hour end; used with notebook end-G1 extension. | 60 / **90** / 150 s on boundary cases. |
| `dense_damp_fraction` | 0.05 | Damping of dense inverse; only proposals, not correction. | 0.03 / **0.05** / 0.10 (secondary). |
| `dense_maxiter` | 4000* | LSMR iteration cap for dense proposal inverse. | Numerical convergence only; see version note. |
| `dense_tol` | 2e−5 | Dense inverse LSMR `atol` and `btol`. | — initially. |
| `island_sigma` | 1.4 | Local coefficient-RMS threshold **near admitted G2**; legacy name (no island compression in v2). | 1.1 / **1.4** / 1.8 (**high**). |
| `group_width_sec` | 1.6 s | Moving RMS window for dense coefficient selection; not a final event grouping width. | 0.8 / **1.6** / 2.4 s (medium). |
| `max_selected_onsets` | 40000 | Hard cap; too many onsets cause Stage-1 skip (not top-40k truncation). | — safety cap. |

### 8.3 Stage 1: G2 evidence and onset support (6 parameters)

| Key | Reference | Operational meaning | Candidate values / priority |
|---|---:|---|---|
| `g2_cluster_gap_sec` | 8 s | Merge successive admitted G2 detections into event clusters; used for level/slow proposals. | 4 / **8** / 15 s (medium). |
| `g2_support_radius_sec` | 30 s | Lower onset threshold and weaker ridge for proposals within ±radius of admitted G2. | 15 / **30** / 45 s (**high**). |
| `unsupported_onset_sigma` | 5.0 | Stronger RMS threshold away from G2 within a G2-supported G1 episode. | 4 / **5** / 7 (**high**). |
| `min_g2_local_template_gain` | 0.05 | Minimum detrended local squared template-correlation score for admitting G2 evidence; 0 disables gate. | 0.03 / **0.05** / 0.10 (**high**). |
| `local_evidence_before_sec` | 20 s | Data before G2 used in local quadratic-detrended template check. | 10 / **20** / 30 s (low). |
| `local_evidence_after_sec` | 60 s | Data after G2 in the same check; not a correction cutoff. | 40 / **60** / 90 s (medium). |

### 8.4 Stage 1: pre-G1 reference (5 parameters)

| Key | Reference | Operational meaning | Candidate values / priority |
|---|---:|---|---|
| `pre_reference_window_sec` | 30 s | Preferred length of nearby observed pre-G1 reference. | 20 / **30** / 60 s (medium). |
| `pre_reference_guard_sec` | 5 s | Separation between reference-window end and first G1 onset. | 3 / **5** / 10 s (low). |
| `pre_reference_search_sec` | 150 s | Maximum backward search horizon from first G1. | 90 / **150** / 240 s (boundary-aware). |
| `min_reference_sec` | 8 s | Minimum accepted window; ordinary v2 falls back to free constant if none. | 5 / **8** / 15 s (low). |
| `quiet_mad_ratio` | 3.0 | Maximum first/last-third median drift relative to robust MAD of candidate window. | 2 / **3** / 4 (medium). |

### 8.5 Stage 1: fitting-only nuisance levels (4 parameters)

| Key | Reference | Operational meaning | Candidate values / priority |
|---|---:|---|---|
| `allow_nuisance_levels` | True | Include event-timed level changes in fit; **never subtract** them. | True / False (high-value ablation). |
| `level_event_gap_sec` | 30 s | Group G2 cluster endpoints into nuisance-level candidate times. | 15 / **30** / 60 s (medium). |
| `max_level_knots_per_episode` | 12 | Complexity cap on nuisance transitions per G1. | — unless cap is frequently reached. |
| `nuisance_transition_sec` | 0.4 s | Duration of each clipped linear transition. | — initially; changing may alter degeneracy with rapid steps. |

### 8.6 Stage 1: joint ridge regularization (3 parameters)

| Key | Reference | Operational meaning | Candidate values / priority |
|---|---:|---|---|
| `ridge_g2` | 0.01 | Normalized penalty on onsets near admitted G2. | 0.005 / **0.01** / 0.025 (**high**). |
| `ridge_weak` | 0.06 | Stronger penalty on onsets farther from G2. | 0.03 / **0.06** / 0.12 (**high**). |
| `ridge_nuisance` | 0.05 | Penalty on fitting-only level terms; a free initial constant stays unpenalized. | 0.02 / **0.05** / 0.12 (**high**). |

Changing these parameters affects amplitudes of **already admitted** model columns; it cannot recover an excluded onset. Do not interpret ridge ratios as direct ratios of physical amplitudes.

### 8.7 Stage 1: optional slow pulses (7 parameters)

| Key | Reference | Operational meaning | Candidate values / priority |
|---|---:|---|---|
| `enable_slow_pulses` | True | Activate empirical causal slow-pulse proposals and possible subtraction. | True / False (**high**). |
| `slow_tau_sec` | (40, 80, 160) s | Candidate *decay* timescales, not onset times. | Current tuple vs (20, 40, 80, 160) s (secondary). |
| `slow_rise_sec` | 8 s | Exponential rise timescale of each candidate pulse. | 5 / **8** / 15 s (medium). |
| `slow_support_window_sec` | 240 s | Local window used to score residual pulse evidence. | 160 / **240** / 320 s (medium). |
| `slow_min_partial_gain` | 0.08 | Minimum local residual energy fraction explained by a candidate pulse. | 0.05 / **0.08** / 0.12 (**high**). |
| `slow_ridge` | 0.10 | Normalized penalty on selected pulse amplitudes. | 0.05 / **0.10** / 0.20 (medium). |
| `max_slow_per_episode` | 2 | Hard cap on slow pulses proposed for a G1 episode. | — unless cap often reached. |

### 8.8 Stage 1: solver and quality gates (6 parameters)

| Key | Reference | Operational meaning | Candidate values / priority |
|---|---:|---|---|
| `solver_tol` | 1e−6 | Final LSMR `atol`/`btol`. | — numerical verification only. |
| `solver_maxiter` | 4000 | Final joint LSMR iteration limit; failure to reach acceptable stop code raises an error. | — numerical verification only. |
| `min_shape_gain` | 0.005 | Required RMS-gain ratio of final fitted model versus nuisance-adjusted data scale. | 0.005 / 0.01 / 0.02 (quality-policy study). |
| `max_physical_ratio` | 5.0 | Upper bound on P95 correction magnitude divided by P95 centered observed LF magnitude. | 3 / **5** / 8 (quality-policy study). |
| `max_native_grid_error_ratio` | 0.15 | Max relative RMS discrepancy between native-synthesized and inverse-grid physical model. | — numerical verification; tighter only after reviewing distributions. |
| `verbose` | True | Print per-fit diagnostics; no effect on numerical results. | False for month-long logs. |

### 8.9 Boundary-aware v2.2 settings (8 controls)

| Notebook variable | Reference | Operational meaning | Candidate values / priority |
|---|---:|---|---|
| `lfBoundaryEnabled` | True | Turn preceding-hour context on for opening G1. | True in production; False as controlled ablation. |
| `lfBoundaryTriggerTolSec` | 2 s | Tolerance for current G1 touching `t=0` or prebuffer left edge. | — normally. |
| `lfBoundaryLinkGapSec` | 30 s | Link previous/current G1 intervals if their gap is sufficiently small. | 15 / **30** / 60 s (boundary cases). |
| `lfBoundaryQuietGuardSec` | 10 s | Exclude area near opening G1 from reference search. | — normally. |
| `lfBoundaryReferenceStrideSec` | 5 s | Step between tested pre-event reference windows. | — numerical/search efficiency. |
| `lfBoundaryIntermediateReferenceSec` | 15 s | Fallback reference length between preferred and minimum durations. | — normally. |
| `lfBoundaryPriorRecoveryGuardSec` | 170 s | Exclude recovery after a **separate earlier** G1 before accepting a reference. | 120 / **170** / 240 s (boundary cases). |
| `lfBoundarySkipUnresolvedOpeningG1` | True | If history is unreliable, do not fit the opening G1 at Stage 1; process later G1s. | Keep True; False only as a clearly labeled risk study. |

**Wiring check:** In the preserved v2.2 hourly-cell snapshot, `lfBoundaryPriorRecoveryGuardSec` is declared but **not forwarded** to `prepare_history_context`; the helper's built-in default is 170 s. If you want this knob to work in the notebook, pass `prior_recovery_guard_sec=lfBoundaryPriorRecoveryGuardSec` explicitly. With both values at 170 s, this wiring correction does not change the original result.

### 8.10 G1 detector (shared for current and previous hour)

`lfBoundaryG1DetectorParameters` — reuse the **same dictionary** in current-hour `detectPhysicsG1HorizontalWindows` and previous-hour history detection.

| Key | Reference | Meaning |
|---|---:|---|
| `lowpass` | 1.0 Hz | Low-pass used in G1 variance-pursuit detection. |
| `maxEvents` | 40 | Maximum candidate events in G1 pursuit. |
| `shortlistSize` | 20 | Candidate shortlist size before further evaluation. |
| `highConfidenceVR` | 0.8 | Minimum component-wise full-model variance reduction for high-confidence G1. |
| `deltaVRThreshold` | 1e−3 | Incremental variance-reduction criterion in backward pruning. |
| `preSec` | 60 s | Pad G1 windows before retained physical-event onset times. |
| `postSec` | 180 s | Pad G1 windows after retained physical-event onset times. |

High-confidence G1 windows are **not necessarily a pure instrumental interval**. Padding can include quiet data, so pre-event reference logic must not assume that every sample inside G1 is contaminated.

### 8.11 G2 acceleration-domain refinement (shared)

`lfBoundaryG2RefineParameters`

| Key | Reference | Meaning |
|---|---:|---|
| `thresholdHigh`, `thresholdLow` | None, None | Use noise-adaptive thresholds rather than fixed acceleration thresholds. |
| `thresholdHighFactor`, `thresholdLowFactor` | 8.0, 2.0 | High/low factors in hysteretic acceleration activity detection. |
| `quietSec` | 1 s | Sustained quiet duration needed to end refined interval. |
| `padSec` | 1 s | Padding around refined G2 intervals. |
| `shortSec` | 0.1 s | Short-RMS analysis timescale. |
| `backgroundSec` | 20 s | Local background-estimation timescale. |
| `sigmaFloorFactor` | 0.1 | Floor on the estimated local sigma. |
| `returnDiagnostics` | False | Return extended detector diagnostics. |

### 8.12 G2 SWT catalog and final application

`lfBoundaryG2SWTPeakParameters` controls **initial peak extraction**; `g2FinalSWTParameters` inherits all the settings except high-pass corner.

| Key | Initial catalog reference | Final applied reference | Meaning |
|---|---:|---:|---|
| `highpassFreq` | 1.0 Hz | **0.5 Hz** | Analysis high-pass cutoff; the intentional difference between passes. |
| `filterOrder` | 4 | 4 | High-pass Butterworth order. |
| `fitPadSec` | 2 s | 2 s | Local SWT fitting context around refined intervals. |
| `highSigma` | 5.0 | 5.0 | High activity/detection threshold. |
| `lowSigma` | 2.5 | 2.5 | Low continuation threshold. |
| `scoreSmoothSec` | 0.075 s | 0.075 s | Transient score smoothing. |
| `bridgeSec` | 0.075 s | 0.075 s | Fill short inactive gaps between detections. |
| `maskPadSec` | 0.10 s | 0.10 s | Pad selected masks. |
| `wavelet` | `sym4` | `sym4` | SWT wavelet family. |
| `swtLevel` | 5 | 5 | SWT decomposition depth. |
| `waveletSigma` | 3.0 | 3.0 | Wavelet-coefficient activity threshold scale. |
| `coefficientPadSec` | 0.10 s | 0.10 s | Selected-coefficient padding. |
| `maxWaveletPadSec` | 0.50 s | 0.50 s | Upper bound on wavelet-related padding. |

The underlying function also has `backgroundDegree=3` and `pinvRcond=1e-10` as **function defaults**; they are not explicitly overridden by the displayed notebook dictionaries. Before changing them, verify the SWT fitter's behavior separately.

### 8.13 Stage 3: residual LF wave packets

`lfPacketEnabled=True`, `lfPacketAlsoCleanVertical=False`, `lfPacketParameters`:

| Key | Reference | Meaning | Sensitivity suggestions |
|---|---:|---|---|
| `g1PadSec` | 6 s | Extend G1 packet-search intervals. | — initially. |
| `minActivitySigma` | 3.5 | Activity significance threshold. | 3 / **3.5** / 4.5. |
| `minLocalContrast` | 1.5 | Candidate contrast against local background. | 1.25 / **1.5** / 2.0 (secondary). |
| `minTransientSec` | 2 s | Exclude very short candidate packets. | 1 / **2** / 4 s (secondary). |
| `maxTransientSec` | 25 s | Exclude overly long candidate packets. | 20 / **25** / 35 s (secondary). |
| `clipSigma` | 1.5 | Limiting/threshold scale for coefficient correction; refer to packet implementation before varying. | — initially. |
| `correctionGain` | 1.0 | Fraction of estimated packet correction applied. | 0.7 / **1.0**. |
| `analysisFs` | 8 Hz | SWT analysis-grid sample rate. | —. |
| `swtWavelet` | `sym4` | SWT wavelet family. | —. |
| `swtLevel` | 6 | SWT decomposition depth. | —. |
| `useDetailLevels` | (3,4,5,6) | Wavelet-detail levels used for candidates. | —. |
| `correctionBandHz` | (0.055,1.0) Hz | Analysis/correction frequency band. | Keep fixed during Stage-1 sweeps. |
| `analysisExtraPadSec` | 20 s | Additional local analysis context. | —. |
| `edgeTaperSec` | 8 s | Smooth correction boundaries. | —. |

**Important:** This stage is **not** equivalent to another physical acceleration-step inversion. It is a localized empirical residual correction based on SWT and activity gates. Source-code behavior for clipping/tapering should be reviewed separately before interpreting them as formal physical parameters.

### 8.14 Stage 4: very-low-frequency wave packets

`lfVeryLowEnabled=True`, `lfVeryLowAlsoCleanVertical=False`, `lfVeryLowParameters`:

| Key | Reference | Meaning | Sensitivity suggestions |
|---|---:|---|---|
| `g1PadSec` | 6 s | Extend G1 localization. | —. |
| `analysisFs` | 8 Hz | SWT analysis rate. | —. |
| `swtWavelet` | `sym4` | SWT wavelet family. | —. |
| `swtLevel` | 7 | Decomposition depth. | —. |
| `useDetailLevels` | (6,7) | Lower-frequency SWT detail levels. | —. |
| `correctionBandHz` | (0.025,0.12) Hz | Very-low-frequency correction band. | Keep fixed during Stage-1 sweeps. |
| `activitySmoothSec` | 2 s | Smoothing of local packet activity. | —. |
| `localBackgroundSec` | 90 s | Local background activity reference. | —. |
| `minActivitySigma` | 3.5 | Minimum activity significance. | 3 / **3.5** / 4.5. |
| `minLocalContrast` | 1.5 | Local packet/background contrast. | 1.25 / **1.5** / 2.0 (secondary). |
| `mergeGapSec` | 3 s | Merge nearby candidate packets. | —. |
| `minTransientSec` | 10 s | Minimum packet duration. | 5 / **10** / 15 s (secondary). |
| `maxTransientSec` | 100 s | Maximum packet duration. | 60 / **100** / 140 s (secondary). |
| `minQuietReferenceSec` | 30 s | Minimum background/reference interval for packet decisions. | —; watch no-quiet cases. |
| `clipSigma` | 1.5 | Coefficient threshold/limiting scale; inspect packet implementation before sweeps. | —. |
| `correctionGain` | 1.0 | Applied fraction of inferred correction. | 0.7 / **1.0**. |
| `edgePadSec` | 8 s | Local boundary padding. | —. |
| `edgeTaperSec` | 18 s | Correction-edge taper. | —. |
| `analysisExtraPadSec` | 55 s | Extended analysis context for low frequencies. | —. |
| `analysisExtraTaperSec` | 12 s | Additional context taper. | —. |

---

## 9. Which parameters should be tested?

The aim is to understand sensitivity, not to maximize total removed energy. The most informative knobs fall into four categories.

| Mechanism | High-value settings | What a change tests |
|---|---|---|
| **Onset admission** | `island_sigma`, `unsupported_onset_sigma`, `g2_support_radius_sec`, `min_g2_local_template_gain` | Weak physical event recovery versus addition of unsupported/instrumentally ambiguous terms. |
| **Amplitude attribution** | `ridge_g2`, `ridge_weak`, `ridge_nuisance`, `allow_nuisance_levels` | Whether modeled LF structure is assigned to calibrated transient response or to fitting-only unknown level changes. |
| **Slow empirical response** | `enable_slow_pulses`, `slow_min_partial_gain`, `slow_tau_sec` | Whether additional causal pulses remove real recovery structure or absorb seismic variation. |
| **Boundary robustness** | `lfBoundaryLinkGapSec`, `lfBoundaryPriorRecoveryGuardSec`, `quiet_mad_ratio` | Whether earlier excitation history and trustworthy entry references are found without false linkage. |

### 9.1 A compact *first* sweep (recommended)

Choose a **fixed pilot dataset** with a mixture of large isolated events, overlapping events, start-/end-of-hour cases, G2-weak events, and nominally quiet/no-G1 data. Hold the same stations, hours, PSD windowing, detection code, and downstream cleaning stages fixed.

| Run | Only change from reference | Values |
|---|---|---|
| R0 | None | Reference settings. |
| R1–R2 | `island_sigma` | 1.1, 1.8. |
| R3–R4 | `unsupported_onset_sigma` | 4.0, 7.0. |
| R5–R6 | `g2_support_radius_sec` | 15, 45 s. |
| R7–R8 | `min_g2_local_template_gain` | 0.03, 0.10. |
| R9–R10 | `ridge_weak` | 0.03, 0.12. |
| R11–R12 | `ridge_nuisance` | 0.02, 0.12. |
| R13 | `enable_slow_pulses` | False. |
| R14–R15 | `slow_min_partial_gain` | 0.05, 0.12 (with slow pulses enabled). |

This is **16 total candidates including reference**, each evaluated on the *same pilot data*; do **not** automatically run 16 complete months. Select a handful of promising settings and verify them on previously unused days before expending full-month compute time.

### 9.2 After one-at-a-time screening, examine only plausible interactions

Examples:

- `unsupported_onset_sigma × ridge_weak`: a stricter onset threshold and stronger ridge are **not interchangeable**.
- `g2_support_radius_sec × island_sigma`: wider G2 support changes how many lower-threshold proposals become eligible.
- `allow_nuisance_levels × ridge_nuisance`: disabling the nuisance model renders its ridge irrelevant.
- `enable_slow_pulses × slow_min_partial_gain`: with pulses disabled the gain threshold has no effect.
- `lfBoundaryLinkGapSec × lfBoundaryPriorRecoveryGuardSec`: a linkage decision changes whether prior data are treated as part of the disturbance or as reference candidates.

Use a small explicit grid for one interaction at a time; **do not** launch the Cartesian product of all parameters.

### 9.3 Keep numerical controls separate from science sweeps

`dense_tol`, `dense_maxiter`, `solver_tol`, `solver_maxiter`, and `max_native_grid_error_ratio` primarily concern solver convergence, computational budget, or synthesis correctness. Validate them separately: numerical tolerances should not become ad hoc knobs for suppressing an inconvenient physical signal. Diagnostic gates such as `min_shape_gain` and `max_physical_ratio` govern **acceptance/rejection**, and should be reported as policy changes rather than improvements in the physical model itself.

---

## 10. Month-scale experiment design

### 10.1 Freeze the reference first

1. Commit or archive the **actual working notebook settings** plus the v2 and boundary module versions.
2. Process a fixed pilot set of independent hours from several days, including problematic boundary cases and quieter controls.
3. Preserve all raw-data availability checks; do not silently replace missing hours with another period.
4. Fix the PSD window length/hop, frequency bins, acceleration conversion, station selection, instrument metadata, and stages not under test.
5. Save results for each chunk before reassigning in-memory histograms or logs.

### 10.2 Suggested dataset split

Use **development** days for parameter screening, **validation** days for confirming selected combinations, and a **held-out** multi-day/month window for final comparison. Include different signal regimes and stations where possible. The date split should be determined before inspecting the outcomes of the held-out data, rather than selected after finding a visually favorable result.

### 10.3 Evaluation criteria (several, not a single PSD score)

| Evaluation axis | Suggested observable | Failure it catches |
|---|---|---|
| Instrumental residual | LF residual shape near G2/G1 events, onset-local response fit, residual event counts | Under-cleaning of real glitches. |
| New artificial structure | Max/RMS/P95 of correction and residual in adjacent gaps; extended low-frequency overshoot | Baseline-compensating artificial excursions. |
| Seismic preservation | Changes outside supported glitch regions; negative-control quiet hours; injection recovery | Mistaken subtraction of real seismic motion. |
| Boundary consistency | Compare the same physical time interval reconstructed as end-of-hour and start-of-next-hour | Dependence on arbitrary processing boundary. |
| Numerical reliability | LSMR stopping codes, iteration counts, grid/native consistency, rejection rates | Incomplete inversions, mapping mistakes. |
| Data availability | Raw-complete hours, G1/G2 counts, raw fallback categories | Selection bias from different valid-hour sets. |
| Spectral outcome | Paired raw/Stage-1/final PSDs; histogram percentiles (10th/50th/90th) | Net scientific impact by frequency. |
| Computational cost | Elapsed time per hour, selected onset counts, memory use | Month-scale feasibility. |

**Do not treat a lower PSD as proof of better performance.** An algorithm that removes genuine seismic motion can also reduce the PSD. Likewise, minimizing a global fitting RMS may conceal local artifacts near a G1 boundary.

### 10.4 Matched-hour PSD comparisons

Use the **same calendar hours and channels** for different parameter sets. If one configuration rejects or skips more hours, compare (i) all raw-complete hours with recorded fallback status and (ii) the *matched subset* of successfully processed hours. Always report the denominator. For histogram-derived percentiles, store and merge **histogram counts** on identical frequency and PSD-bin axes; do not average already-computed percentiles across days.

### 10.5 Minimal reproducibility manifest

For each run/chunk, archive at least:

```json
{
  "algorithm": "stage1_event_joint_v2 + boundary_extension_v22",
  "parameter_set_name": "reference_or_named_variant",
  "start_utc": "YYYY-MM-DDTHH:MM:SSZ",
  "n_hours_requested": 24,
  "stations_channels": ["HOOF.01.BH1", "HOOF.01.BH2"],
  "settings": "FULL_EFFECTIVE_NOTEBOOK_PARAMETERS",
  "source_hashes": "HASHES_OF_MODULES_AND_NOTEBOOK_CELL",
  "response_inventory_identifier": "INVENTORY_VERSION_OR_HASH",
  "raw_hours_valid": "RECORDED_COUNT",
  "processing_status_counts": "RECORDED_PER_STAGE",
  "psd_axes_and_histogram_bin_edges": "SAVED_WITH_DATA"
}
```

Values in capitals are placeholders, **not actual saved values**. A successful metadata record should also contain operating environment/package versions and warnings about missing or nonconvergent hours. A scientific parameter-set ID should be computed from *effective numerical settings* independently of the date/chunk ID.

---

## 11. Diagnostics, quality checks, and interpretation

### 11.1 Core invariants that should be tested automatically

- **Correct subtraction:** `raw_counts - stage1_cleaned_counts == model_native` to floating-point precision when accepted.
- **No native-grid misalignment:** original and cleaned traces have matching start time, sample rate, and number of samples.
- **Physical-only subtraction:** nuisance reference and level model are **not** included in `model_native`.
- **G1 support:** new physical onset candidates originate only from permitted G1 support; physical tails may extend outside G1.
- **Successful boundary mapping:** extended and current raw records overlap on the same verified native sample grid.
- **Zero correction on Stage-1 fallback:** rejected or unsupported fits must not silently leave partial Stage-1 corrections.
- **No change in a disabled stage:** switches should result in a true pass-through for that stage.
- **No unexplained high-amplitude new correction in quiet gaps:** review global and local residuals, not just a fitted RMS.

### 11.2 Important Stage-1 log/diagnostic fields

| Field | Interpretation |
|---|---|
| `status` | `ok`, `rejected_quality_gate`, `skipped_no_candidates`, `skipped_no_confirmed_g2`, or other explicit skip/failure status. |
| `baseline_reference.mode` | `observed_pre_g1` or `free_constant` in typical successful/ordinary paths. |
| `diagnostics.candidate_count` | Number of individual physical onset coefficients in the joint problem. |
| `diagnostics.g2_supported_candidates`, `no_g2_candidates` | Counts of candidates inside/outside G2 support. |
| `diagnostics.g2_local_evidence` | G2 onsets with local squared template-correlation scores and admission decisions. |
| `diagnostics.nuisance_names`, `nuisance_coefficients` | Fitted but **non-subtracted** reference/level terms. |
| `diagnostics.slow_proposals`, `slow_selected`, `slow_amplitudes` | Empirical slow-response candidates and accepted amplitudes. |
| `diagnostics.global_fit_RMS_before`, `global_fit_RMS_after` | RMS scales used in fit diagnostics; not source-identification probabilities. |
| `diagnostics.physical_to_data_95p_ratio` | Size of the physical correction relative to observed LF variation. |
| `diagnostics.native_grid_synthesis_relative_rms` | Check between native-grid synthesis and inverse-grid prediction. |
| `diagnostics.joint_solver.stop_code`, `iterations` | Numerical convergence information. |
| `boundaryHistoryLog` | History type, availability, reason, reference window, and previous G2 count for boundary-triggered hours. |

Diagnostics from the extended previous-hour fit may be expressed relative to a shifted hour after mapping; use the returned fit's `onset_times_hour` and `lowpass_grid` rather than assuming timestamps are relative to the previous hour.

### 11.3 Plotting recommendations

For each problematic hour, examine:

1. Raw counts and Stage-1 physical LF prediction (with a **display-only** reference level if desired).
2. Stage-1 cleaned counts and the exact applied physical correction.
3. Stage-2, Stage-3, and Stage-4 cleaned outputs separately.
4. G1 intervals, refined G2 activity, accepted G2 onset markers, and reported reference-window location.
5. Close-ups near the **beginning and end** of every long G1, including G1-free gaps.
6. PSD ratios or percentile curves computed over matched valid times.

A large fitted nuisance level that is not subtracted is **not itself a program bug**; it is a statement that the solver has declined to assign that level uniquely to the calibrated physical transient. Conversely, visually smooth residuals can still be wrong if an empirical slow pulse has removed genuine seismic motion.

---

## 12. Failure modes and troubleshooting

| Symptom | Likely explanation | First check / recommended action |
|---|---|---|
| Large LF glitch remains after Stage 1 | No admitted G2 evidence, restrictive onset threshold, or quality-gate rejection. | Inspect G2 template scores, `status`, selected onsets, and `physical_shape_gain` before reducing thresholds. |
| G1 interval has no accepted G2 | G1 support is broad, or the local template-evidence gate rejects events. | Inspect acceleration activity and G2 catalog; do not automatically treat all G1 motion as instrumental. |
| Excessive LF correction/oscillatory recovery | Compensating weak onsets, overly wide G2 support, nuisance/physical degeneracy, or slow-pulse overfit. | Compare `unsupported_onset_sigma`, `ridge_weak`, nuisance coefficients, and slow-on/off; inspect the **actual correction**, not just RMS. |
| First G1 near hour start is skipped | Previous event onset not found, previous-hour data unavailable, or no qualifying reference. | Inspect `boundaryHistoryLog`; verify previous hour and reference window. |
| Previous hour has no G1 but looks quiet | This is a **valid v2.2 history path** if a stable reference can be measured. | Ensure the *v2.2* helper is imported, not the older v2.1 helper. |
| Two adjoining hours reconstruct the same disturbance differently | Different history context, G1/G2 eligibility, fitted reference, or boundary mapping. | Reconstruct overlap on identical timestamps; inspect `boundary_mode`, reference, support, and source hashes. |
| Reference selected far from event | Nearby pre-G1 windows failed MAD/drift or duration constraints. | Examine reported reference window and `quiet_mad_ratio`; distinguish fitting-only level from actual subtraction. |
| Many candidate onsets, slow runtime | Long G1, permissive threshold, or dense/joint nonconvergence. | Log candidate count, `dense_iteration_count`, joint iterations, elapsed time. |
| Entire Stage-1 component skipped | Failed quality gate, too many onsets, nonfinite input, or solver error. | Inspect exact `status`/`reason` and numerical checks; do not swallow errors silently. |
| Later packet cleaner removes too much | Aggressive activity threshold/gain or contamination of local packet reference. | Compare stage-by-stage corrections, disable only that stage for a controlled ablation. |
| PSD percentiles change between runs with same settings | Different valid-hour population, inventory/data revision, output bins, or execution environment. | Compare manifests, raw-data availability logs, and histogram axes; use matched-hour subsets. |

---

## 13. Known limitations and software-maintenance notes

### 13.1 Physical and statistical limitations

- **Identifiability:** A level change, a long response tail, and very-low-frequency seismic motion can be difficult to distinguish from counts alone. Neither G2 timing nor a good least-squares fit makes the separation unique.
- **G1 padding:** G1 often includes nominally quiet data before/after a glitch; a G1 boundary is not necessarily the physical onset.
- **Incomplete G2:** G2 evidence can miss weak genuine instrumental events; the current conservative admission policy may leave them uncorrected.
- **Quadratic-detrended G2 gate:** A smooth real instrumental response can score poorly when its distinguishing structure is absorbed by the local quadratic projection; overlapping events can also lower scores.
- **Empirical slow pulses:** These are *not* independently calibrated seismometer transfer-function modes. Their fitted amplitudes/timescales require extra protection against seismic signal removal.
- **Baseline uncertainty:** An observed pre-G1 median is a useful reference, not a requirement that later levels match it. For a fully contaminated hour with no pre-event history, the ordinary fit can use a free constant, but a boundary event without verified earlier onset/reference is conservatively skipped.
- **Quality gates:** P95 ratios and RMS improvements detect certain pathological fits, but cannot prove source identity or rule out local signal distortion.
- **Previous-hour policy:** The boundary helper only explores a limited history horizon (previous hour); if the disturbance predates that search window, the opening G1 may remain unresolved.
- **Downstream packet stages:** Their effectiveness and selectivity should be evaluated independently of Stage 1; setting them to more aggressive values is not a substitute for diagnosing a physically incorrect Stage-1 model.

### 13.2 Explicitly unused inherited v1 fields

The v2 settings dataclass inherits these fields from the v1 class, but the active `fit_event_joint_v2` path and shared `_reference`/`_cluster_times` helpers do **not** read them:

```python
max_gap_between_onsets_sec
max_island_duration_sec
min_island_duration_sec
candidate_pad_sec
max_event_shapes
include_g2_free_islands
min_total_gain
```

**Do not sweep these settings in v2.2:** changing them does not change the active v2 fit. `island_sigma` is *not* in this list: its name is historical, but it still controls onset proposals. Removing the obsolete inherited fields requires a deliberate settings-class/API cleanup and compatibility check; simply omitting them from the notebook is already safe.

### 13.3 Source/version checks before publishing a GitHub release

- Commit the actual notebook settings used for reported results. In particular, resolve the `dense_maxiter=450` (archived v2.2 cell) versus `4000` (later notebook discussion) discrepancy, and state which was run.
- Verify `lfBoundaryPriorRecoveryGuardSec` is passed to `prepare_history_context` if you intend to tune it; otherwise its helper default (`170 s`) silently governs the calculation.
- Use shared `lfBoundaryG1DetectorParameters` for current and previous-hour G1 detection, and shared `lfBoundaryG2RefineParameters` for refinement. This was part of the subsequent **manual notebook cleanup**; the archived v2.2 loop still contains some expanded literals.
- Use `lfBoundaryG2SWTPeakParameters` for initial onset extraction and a derived `g2FinalSWTParameters` with `highpassFreq=0.5` for final cleaning.
- Check that the response template is generated for the actual station/channel and epoch. Save response metadata identification with each run.
- Keep the Stage-1 solver and boundary helper versioned together; v2 imports helper definitions from v1 even when the v1 solver is no longer executed.
- Add regression tests for quiet previous hour, genuine continuing previous G1, unresolved earlier onset, missing previous raw data, sample alignment, and a new artificial LF excursion near G1 end.
- Preserve old tested outputs for comparison. Do not describe preliminary cross-hour improvements as comprehensive multi-station validation unless backed by recorded benchmark results.

### 13.4 What belongs in a later methods paper

A future paper can formalize the instrument transfer-function construction, G1 variance pursuit, G2 onset detection, the projected dense inverse, the joint weighted/ridge objective, G2 evidence tests, optional slow pulse model, boundary-history policy, and validation/injection experiments. It should make **calibrated** versus **empirical** response components explicit, discuss source identifiability, and place the method in the relevant seismic/planetary-instrument deglitching literature. This GitHub guide intentionally does **not** present a literature review or claim novelty relative to prior published algorithms.

---

## 14. References and further reading

These links document software/numerical building blocks. They are **not** intended as a substitute for a dedicated scientific literature review or full citation list in a methods manuscript.

- [SciPy `scipy.sparse.linalg.lsmr` documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsmr.html) — damped iterative least-squares solver and stopping codes.
- [SciPy `scipy.sparse.linalg.LinearOperator` documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.LinearOperator.html) — implicit forward/adjoint operators.
- [PyWavelets stationary wavelet transform documentation](https://pywavelets.readthedocs.io/en/stable/ref/swt-stationary-wavelet-transform.html) — undecimated wavelet decomposition underlying SWT-based methods.
- [ObsPy documentation](https://docs.obspy.org/) — seismic waveform streams, metadata, and response processing.
- [SciPy signal-processing documentation](https://docs.scipy.org/doc/scipy/reference/signal.html) — Butterworth filters, convolution, and signal-processing utilities.

---

**Maintenance convention:** When changing a default, update (i) the effective notebook settings, (ii) this parameter table, (iii) the saved configuration manifest, and (iv) at least one focused regression test. The tested **effective configuration and committed source code**, not a parameter-guide example, are the reproducible definition of a processing run.
