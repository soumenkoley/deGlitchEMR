"""Boundary-aware context v2.2 for the unchanged Stage-1 joint-v2 solver.

This module never modifies a trace. It (1) determines whether an opening G1
continues from the preceding hour OR the preceding hour is usable as a quiet
reference, (2) checks the observed pre-event baseline, (3) builds the two-hour
G1/G2 catalogs, and (4) maps the physical correction back onto the ORIGINAL
current-hour samples.

All user settings are passed by the notebook; no hidden parameter tuning.
"""
from __future__ import annotations
import numpy as np
from scipy import signal


def _decline(reason, **details):
    return dict(status='unavailable', reason=str(reason), **details)


def _secs_from_indices(intervals, fs, overlap, shift=0.0):
    return [(float(a)/fs-float(overlap)+shift,
             float(b)/fs-float(overlap)+shift) for a,b in intervals]


def _prequiet(history_trace, hour_start, onset_sec, previous_other_end_sec,
              settings, guard_sec, reference_stride_sec, intermediate_reference_sec):
    """Check a G1-free, stable pre-event window on the raw trace's LF grid.

    `onset_sec` and previous_other_end_sec are relative to CURRENT hour start.
    This is an entry-reference check only, never a baseline subtraction.
    """
    fs=float(history_trace.stats.sampling_rate)
    data=np.asarray(history_trace.data,dtype=np.float64)
    if data.ndim!=1 or data.size<30 or not np.all(np.isfinite(data)):
        return None
    sos=signal.butter(4,settings.lowpass_hz,btype='lowpass',fs=fs,output='sos')
    y=signal.sosfiltfilt(sos,data)
    trace_start=float(history_trace.stats.starttime-hour_start)
    t_last=trace_start+(len(y)-1)/fs
    hi=float(onset_sec)-max(float(guard_sec),float(settings.pre_reference_guard_sec))
    lo_limit=max(trace_start,float(onset_sec)-float(settings.pre_reference_search_sec),
                 float(previous_other_end_sec)+float(guard_sec))
    if hi-lo_limit<float(settings.min_reference_sec):
        return None
    stride=float(reference_stride_sec)
    # Search nearest first and favor the full preferred reference duration.
    durations=sorted(set([float(settings.pre_reference_window_sec),
                          max(float(settings.min_reference_sec),
                              min(float(intermediate_reference_sec),float(settings.pre_reference_window_sec))),
                          float(settings.min_reference_sec)]), reverse=True)
    for duration in durations:
        if duration>hi-lo_limit:
            continue
        ends=np.arange(hi,lo_limit+duration-1e-8,-stride)
        if not len(ends): ends=np.array([hi])
        for end in ends:
            start=end-duration
            if start<lo_limit-1e-7 or end>t_last:continue
            j0=max(0,int(np.ceil((start-trace_start)*fs)))
            j1=min(len(y),int(np.floor((end-trace_start)*fs))+1)
            if j1-j0<max(10,int(np.floor(duration*fs*.9))):continue
            z=y[j0:j1]
            med=float(np.median(z))
            mad=max(float(1.4826*np.median(np.abs(z-med))),1.)
            blocks=np.array_split(z,3)
            drift=float(abs(np.median(blocks[-1])-np.median(blocks[0])))
            if drift<=float(settings.quiet_mad_ratio)*mad:
                return dict(window=(float(start),float(end)),level=med,
                            mad=mad,drift=drift,duration=float(duration))
    return None


def prepare_history_context(*, streams_extended, streamAll_current,
                            procStream, deGlitch, oldDeGlitch,
                            station, station_indices, component_indices,
                            hour_start, extract_len, overlap_buffer,
                            raw_template, template_times,
                            g1_intervals_current, g2_times_current,
                            settings, inv_all, pre_filt,
                            g1_detector_kwargs, g2_refine_kwargs,
                            coincidence_sec=0.5, link_gap_sec=30.0,
                            quiet_guard_sec=10.0, trigger_tol_sec=2.0,
                            reference_stride_sec=5.0,
                            intermediate_reference_sec=15.0,
                            prior_recovery_guard_sec=170.0,
                            g2_swt_kwargs=None):
    """Build two-hour context for an opening current G1, or safely decline.

    Valid paths: (1) a connected G1 in the previous hour with a verified onset,
    or (2) no connected previous G1 AND a measured stable pre-current-G1 window.
    Unrelated earlier G1s are NOT transferred into the fit; their recovery
    period is excluded from the quiet-reference search.
    """
    if streams_extended is None:
        return _decline('previous-hour raw read unavailable')
    ci=list(station_indices)
    horizontal=[ci[1]] if station=='BSDL' else list(ci[:2])
    required=[ci[1],ci[2]] if station=='BSDL' else list(ci[:3])
    previous_hour=hour_start-extract_len
    try:
        good,issues=procStream.checkRawStreamComplete(
            streamAll=streams_extended,requiredIndices=required,
            startTime=previous_hour-overlap_buffer,endTime=hour_start)
        if not good:
            return _decline('missing/incomplete previous-hour data', issues=issues)
        for i in required:
            st=streams_extended[i]
            if st is None or len(st)!=1:
                return _decline(f'previous-hour trace missing at index {i}')
        fs=float(streamAll_current[horizontal[0]][0].stats.sampling_rate)
        if any(not np.isclose(fs,float(streams_extended[i][0].stats.sampling_rate))
               for i in required):
            return _decline('sampling-rate mismatch across previous-hour streams')
        current_ranges=_secs_from_indices(g1_intervals_current,fs,overlap_buffer)
        if not current_ranges or not(
            current_ranges[0][0]<=-float(overlap_buffer)+float(trigger_tol_sec) or
            (current_ranges[0][0]<=float(trigger_tol_sec) and
             current_ranges[0][1]>=-float(trigger_tol_sec))):
            return _decline('no G1 episode reaching the analysis start')

        prev=deGlitch.detectPhysicsG1HorizontalWindows(
            streams_extended,horizontal,raw_template,template_times,
            hourStart=previous_hour,extractLen=extract_len,
            overlapBuffer=overlap_buffer,**g1_detector_kwargs)
        previous_intervals=prev.get('intervals',[]) if prev else []
        old_ranges=_secs_from_indices(previous_intervals,fs,overlap_buffer,
                                      shift=-float(extract_len))
        # A quiet previous hour is POSITIVE evidence for an entry baseline,
        # not a reason to skip.  Likewise, a well-separated previous event
        # need not make the opening current G1 uncleanable.
        connected=bool(old_ranges and
            old_ranges[-1][1]>=current_ranges[0][0]-float(link_gap_sec))

        if connected:
            # This is the original v2.1 continuation branch.
            first=len(old_ranges)-1
            while first>0 and old_ranges[first-1][1]>=old_ranges[first][0]-link_gap_sec:
                first-=1
            if previous_intervals[first][0]<=int(round(1.0*fs)):
                return _decline('G1 already active at start of previous-hour window')
            prior_selected=list(previous_intervals[first:])
            event_start=float(old_ranges[first][0])
            previous_other_end=(old_ranges[first-1][1] if first>0 else -np.inf)
            history_kind='continued_previous_g1'
        else:
            # All of the current opening G1 is in the target-hour catalog.
            # Do not fabricate a previous G1 or pretend that absence of a G1
            # detection is proof of quiet; require a direct stable observation.
            prior_selected=[]
            event_start=float(current_ranges[0][0])
            history_kind='quiet_previous_hour' if not old_ranges else 'separated_previous_g1'
            # Previous independent G1s may have physical tails.  A proposed
            # quiet window must begin AFTER that recovery guard, not merely
            # after the previous detector interval.
            previous_other_end=(float(old_ranges[-1][1])+
                                float(prior_recovery_guard_sec)
                                if old_ranges else -np.inf)

        entry=_prequiet(streams_extended[horizontal[0]][0],hour_start,
                        event_start,previous_other_end,
                        settings,quiet_guard_sec,reference_stride_sec,
                        intermediate_reference_sec)
        if entry is None:
            return _decline('no stable G1-free reference before boundary G1',
                            history_kind=history_kind,
                            event_start_sec=event_start,
                            previous_last_end=old_ranges[-1][1] if old_ranges else None)

        # The previous G2 catalog is independently extracted using the SAME
        # ACC refinement and SWT peak-catalog stage as in the hourly loop.
        g2_previous=np.array([],dtype=float)
        previous_g2_note=None
        if prior_selected:
            acc_prev=procStream.prepareStream(streams_extended,inv_all,
                        previous_hour,extract_len,dataBuffB=overlap_buffer,
                        output='ACC',preFilt=pre_filt)
            if station=='BSDL':
                refined=oldDeGlitch.refineGlitchesDeconvolvedBSDLNew(
                    acc_prev,prior_selected,indH1=ci[1],indV=ci[2],
                    **g2_refine_kwargs)
            else:
                refined=oldDeGlitch.refineGlitchesDeconvolvedNew(
                    acc_prev,prior_selected,indH1=ci[0],indH2=ci[1],
                    indV=ci[2],**g2_refine_kwargs)
            refined=[] if refined is None else list(refined)
            if refined:
                peaks=deGlitch.cleanGlitchesG2SWT(
                    streamAllStage1=streams_extended,componentIndices=component_indices,
                    searchIntervals=refined,hourStart=previous_hour,
                    extractLen=extract_len,overlapBuffer=overlap_buffer,
                    **(g2_swt_kwargs or {}))
                if peaks.get('status')=='ok':
                    union=deGlitch.mergeG2ComponentPeakTimes(
                        stage2Result=peaks,coincidenceSec=coincidence_sec,
                        timeRange=(-float(overlap_buffer),float(extract_len)))
                    g2_previous=np.asarray(union['times_hour'],float)
                    selected_sec=_secs_from_indices(prior_selected,fs,overlap_buffer)
                    g2_previous=g2_previous[
                        np.array([any(a<=z<=b for a,b in selected_sec)
                                  for z in g2_previous],bool)]
                else:
                    previous_g2_note='previous-hour G2 SWT peak extraction unavailable'
            else:
                previous_g2_note='no independently refined previous-hour G2 peaks'
            if not g2_previous.size and previous_g2_note is None:
                previous_g2_note='no previous-hour G2 peaks in continuing G1'
        else:
            previous_g2_note='no connected previous-hour G1; current G2 catalog retained'

        shift=int(round(extract_len*fs))
        combined=[(int(a),int(b)) for a,b in prior_selected]
        combined.extend((int(a)+shift,int(b)+shift) for a,b in g1_intervals_current)
        combined.sort()
        # Merge only overlapping or adjacent G1s. No artificial gaps spliced.
        merged=[]
        for a,b in combined:
            if merged and a<=merged[-1][1]+int(round(link_gap_sec*fs)):
                merged[-1]=(merged[-1][0],max(merged[-1][1],b))
            else:merged.append((a,b))
        g2_extended=np.sort(np.r_[g2_previous,
                     np.asarray(g2_times_current,float)+float(extract_len)])
        reason=('previous-hour continuation and observed pre-event reference available'
                if prior_selected else
                'previous-hour quiet reference available; no matching earlier G1 needed')
        return dict(status='ready',reason=reason,history_kind=history_kind,
            extended_streams=streams_extended,extended_hour_start=previous_hour,
            extended_extract_len=2.*float(extract_len),
            extended_g1_intervals=merged,extended_g2_times=g2_extended,
            previous_g1_intervals=prior_selected,previous_g2_count=int(g2_previous.size),
            previous_g1_event_start_sec=(float(event_start) if prior_selected else None),
            entry_event_start_sec=float(event_start),
            current_opening_g1_start_sec=float(current_ranges[0][0]),
            pre_event_reference=entry,previous_g2_note=previous_g2_note,
            boundary_reference_mode='observed_pre_g1')
    except (ValueError,TypeError,RuntimeError,IndexError,KeyError,
            np.linalg.LinAlgError,FloatingPointError,AttributeError) as exc:
        return _decline('history preparation failed: '+type(exc).__name__+': '+str(exc))


def map_extended_fit_to_current(*, fit_extended, streams_extended,
                                streamAll_current, component_index,
                                hour_start, extract_len,
                                reference_required=True):
    """Crop an accepted extended native physical model to current raw samples.

    No interpolation of raw counts or subtraction of baseline/nuisance states.
    All exact timestamps, sampling, and overlap checks must pass.
    """
    if fit_extended.get('status')!='ok':
        raise ValueError('extended solver did not accept physical correction')
    ref=fit_extended.get('baseline_reference',{}) or {}
    if reference_required and ref.get('mode')!='observed_pre_g1':
        raise ValueError('extended solver did not select an observed pre-G1 reference')
    old=streams_extended[component_index][0]
    cur=streamAll_current[component_index][0]
    fs=float(cur.stats.sampling_rate)
    if not np.isclose(fs,float(old.stats.sampling_rate),rtol=1e-7):
        raise ValueError('extended/current sampling rates differ')
    offset_samples=float(cur.stats.starttime-old.stats.starttime)*fs
    start=int(round(offset_samples))
    if abs(offset_samples-start)>0.01:
        raise ValueError('extended/current traces are not on the same sample grid')
    raw=np.asarray(cur.data,dtype=np.float64)
    native=np.asarray(fit_extended['model_native'],dtype=np.float64)
    if start<0 or start+raw.size>native.size:
        raise ValueError('extended physical model does not span current raw record')
    # Verify we really are mapping the same archive samples (not a shifted fill).
    overlap=np.asarray(old.data[start:start+raw.size],dtype=np.float64)
    if overlap.shape!=raw.shape or not np.isfinite(overlap).all():
        raise ValueError('invalid extended/raw data overlap')
    disagreement=float(np.max(np.abs(overlap-raw)))
    tolerance=1e-8*max(1.,float(np.max(np.abs(raw))))
    if disagreement>tolerance:
        raise ValueError('reloaded extended raw data disagree with original raw')
    model=native[start:start+raw.size].copy()
    if not np.isfinite(model).all():raise ValueError('nonfinite extended physical correction')
    relative_shift=float(extract_len)
    fit=dict(fit_extended)
    fit['model_native']=model
    fit['cleaned_counts']=raw-model
    fit['boundary_mode']='previous_hour_joint'
    fit['boundary_extension_sec']=relative_shift
    # For existing plotting scripts, all time coordinates are relative to
    # CURRENT hour start. LF grid can be long; keep only current raw coverage.
    tf=np.asarray(fit_extended['lowpass_grid'],float)-relative_shift
    t_start=float(cur.stats.starttime-hour_start)
    t_end=t_start+(raw.size-1)/fs
    mask=(tf>=t_start-1./fs)&(tf<=t_end+1./fs)
    for key in ('lowpass_grid','model_grid','raw_lowpass_grid','nuisance_model_lp'):
        if key not in fit_extended:continue
        src=np.asarray(fit_extended[key],float)
        if src.shape==tf.shape:
            fit[key]=(tf if key=='lowpass_grid' else src)[mask].copy()
    if 'onset_times_hour' in fit_extended:
        fit['onset_times_hour']=np.asarray(fit_extended['onset_times_hour'],float)-relative_shift
    if ref:
        new_ref=dict(ref)
        if ref.get('window') is not None:
            new_ref['window']=tuple(float(v)-relative_shift for v in ref['window'])
        fit['baseline_reference']=new_ref
    diag=dict(fit_extended.get('diagnostics',{}))
    diag['boundary_extension']=dict(extended_fit_start_hour=str(hour_start-extract_len),
        model_native_crop_start_sample=int(start),
        overlap_max_abs_difference_counts=disagreement)
    for key in ('g1_intervals','g2_local_evidence'):
        if key=='g1_intervals' and key in diag:
            diag[key]=[(a-relative_shift,b-relative_shift) for a,b in diag[key]]
    for key in ('g2_catalog_onsets','g2_admitted_onsets'):
        if key in diag:diag[key]=np.asarray(diag[key],float)-relative_shift
    if 'slow_selected' in diag:
        diag['slow_selected']=[dict(z,tau=z['tau']-relative_shift)
                               for z in diag['slow_selected']]
    if 'slow_items' in fit:
        fit['slow_items']=[dict(z,tau=z['tau']-relative_shift)
                           for z in fit['slow_items']]
    fit['diagnostics']=diag
    return fit
