"""Experimental Stage 1 v2: flexible physical-onset inversion, with OPTIONAL
G2-associated causal slow-response proposals. Never modifies production inputs.

Differences from v1:
  * every selected physical onset has its OWN jointly fitted coefficient;
  * all coefficients around G2 remain freely adjustable; isolated very-strong
    G2-free proposals may also be admitted in G2-supported episodes;
  * no baseline slopes or forced return to the entry level;
  * nuisance constant and event-timed level steps are NOT subtracted;
  * optional slow pulses require an independently detected G2 onset and
    must pass a residual matched-shape test before joint fitting;
  * all G1 episodes are solved together; no coefficient freezing;
  * complete calibrated physical synthesis on the native grid.

This is a *research candidate*, not an established glitch/seismic separator.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import signal, ndimage
from scipy.sparse.linalg import LinearOperator, lsmr
try:
    from .stage1_event_joint_v1 import (_mad, _reference, _ranges_from_g1,
                                        _cluster_times, Stage1Settings as _OldSettings)
except ImportError:
    from stage1_event_joint_v1 import (_mad, _reference, _ranges_from_g1,
                                      _cluster_times, Stage1Settings as _OldSettings)


@dataclass
class Stage1Settings(_OldSettings):
    # All v1 settings remain accepted; event-island compression settings are
    # ignored by v2.  Full onset support is controlled here.
    post_margin_sec: float = 90.0  # include the physical recovery after G1 without forcing a baseline
    max_selected_onsets: int = 40000
    # G2 is evidence, not a veto. A small penalty difference is intentional:
    # sparse G2 misses must not make otherwise real LF structures unfit-able.
    ridge_g2: float = 0.01
    ridge_weak: float = 0.06
    ridge_nuisance: float = 0.05
    g2_support_radius_sec: float = 30.0
    # Admit unlinked onsets only with much stronger inverse-domain evidence,
    # and only in an episode that has independent G2 evidence.
    unsupported_onset_sigma: float = 5.0
    # Additional local evidence test: a calibrated physical response must
    # explain waveform structure beyond a smooth quadratic background.
    # Set to zero to disable this gate (less conservative).
    min_g2_local_template_gain: float = 0.05
    local_evidence_before_sec: float = 20.0
    local_evidence_after_sec: float = 60.0
    # Restrict slow-pulse complexity. Disabled by setting enable_slow_pulses=False.
    enable_slow_pulses: bool = True
    slow_tau_sec: tuple = (40.0, 80.0, 160.0)
    slow_rise_sec: float = 8.0
    slow_support_window_sec: float = 240.0
    slow_min_partial_gain: float = 0.08
    slow_ridge: float = 0.10
    max_slow_per_episode: int = 2
    # Fit nuisance event levels but never subtract them; 0.4-second smooth rise.
    allow_nuisance_levels: bool = True
    nuisance_transition_sec: float = 0.4
    # Enforce numerical reproducibility only; these gates are not certificates
    # of physical source identification.
    max_native_grid_error_ratio: float = 0.15
    min_shape_gain: float = 0.005
    min_total_gain: float = 0.005
    solver_maxiter: int = 4000
    solver_tol: float = 1e-6
    verbose: bool = True


def _fwd(q, kernel, pre, n):
    return signal.fftconvolve(q, kernel, mode='full')[pre:pre+n]


def _adj(v, kernel, pre):
    return signal.fftconvolve(np.pad(v, (pre, len(kernel)-pre-1)),
                             kernel[::-1], mode='valid')


def _pulse(t, tau, T, rise):
    a = np.maximum(np.asarray(t)-tau, 0.0)
    return np.where(np.asarray(t)>=tau,
                    -np.expm1(-a/rise)*np.exp(-a/T), 0.)


def fit_event_joint_v2(*, streamAll, componentIndex, template, tTemplate,
                       hourStart, g1Intervals, overlapBuffer, extractLen,
                       g2OnsetTimes=None, settings=None):
    cfg = Stage1Settings() if settings is None else settings
    if isinstance(cfg, dict): cfg = Stage1Settings(**cfg)
    if not isinstance(cfg, Stage1Settings):
        raise TypeError('settings must be a v2 Stage1Settings instance or dict')
    if not (0 < cfg.lowpass_hz < cfg.grid_fs/2 and cfg.grid_fs > 0):
        raise ValueError('Invalid inverse sampling/lowpass')
    st=streamAll[componentIndex]
    if st is None or len(st)!=1: raise ValueError('Missing/ambiguous trace')
    tr=st[0]
    raw=np.asarray(tr.data, float)
    if raw.ndim!=1 or raw.size<100 or not np.isfinite(raw).all():
        raise ValueError('Nonfinite/invalid raw record')
    fs=float(tr.stats.sampling_rate)
    if not (0 < cfg.lowpass_hz < fs/2):raise ValueError('Lowpass exceeds native Nyquist')
    t0=float(tr.stats.starttime-hourStart)
    native_t=t0+np.arange(raw.size)/fs
    tg=np.asarray(tTemplate,float)
    g=np.asarray(template,float).copy()
    if tg.size!=g.size or tg.size<10 or np.any(np.diff(tg)<=0):
        raise ValueError('Bad physical template')
    if not np.all(np.isfinite(g)) or not np.all(np.isfinite(tg)):
        raise ValueError('Nonfinite physical template')
    if not np.isclose(fs,1./np.median(np.diff(tg)),rtol=1e-3):
        raise ValueError('Template/raw sample rates differ')
    g-=float(np.median(g[tg<0]) if np.any(tg<0) else g[0])
    sos=signal.butter(4,cfg.lowpass_hz,btype='lowpass',output='sos',fs=fs)
    xn=signal.sosfiltfilt(sos,raw)
    dt=1./cfg.grid_fs
    t=t0+np.arange(int(np.floor((native_t[-1]-t0)/dt))+1)*dt
    n=t.size
    x=np.interp(t,native_t,xn)
    glp=signal.sosfiltfilt(sos,g)
    p=int(np.ceil(max(0.,-tg[0])*cfg.grid_fs))
    k=np.interp(np.arange(-p,int(np.floor(tg[-1]*cfg.grid_fs))+1)*dt,
                tg,glp,left=0.,right=0.)
    if k.size<3 or np.linalg.norm(k)==0:raise ValueError('Empty template')
    spans=_ranges_from_g1(g1Intervals,fs,float(overlapBuffer),t[0],t[-1])
    def empty(status,reason):
        return dict(status=status,model_native=np.zeros_like(raw),
                    cleaned_counts=raw.copy(),onset_times_hour=np.array([]),
                    amplitudes=np.array([]),diagnostics={'reason':reason})
    if not spans:return empty('skipped_no_g1','No G1 regions')
    g2=np.asarray([] if g2OnsetTimes is None else g2OnsetTimes,float).ravel()
    g2=np.sort(g2[np.isfinite(g2)])
    g2=np.asarray([z for z in g2 if any(a<=z<=b for a,b in spans)])
    g2_input=g2.copy()
    local_evidence=[]
    if cfg.min_g2_local_template_gain>0:
        accepted=[]
        for tau in g2_input:
            sel=(t>=tau-cfg.local_evidence_before_sec)&(
                t<=tau+cfg.local_evidence_after_sec)
            if sel.sum()<max(20,int(20*cfg.grid_fs)):
                local_evidence.append((float(tau),float('nan'),False))
                continue
            u=(t[sel]-tau)/max(cfg.local_evidence_after_sec,1.)
            B=np.column_stack([np.ones(sel.sum()),u,u*u])
            Q,_=np.linalg.qr(B)
            yloc=x[sel]-Q@(Q.T@x[sel])
            denom=float(np.dot(yloc,yloc))
            score=0.
            if denom>1e-24:
                for shift in (-1.,0.,1.):
                    shape=np.interp(t[sel]-(tau+shift),tg,glp,left=0.,right=0.)
                    shape=shape-Q@(Q.T@shape)
                    energy=float(np.dot(shape,shape))
                    if energy>1e-24:
                        score=max(score,float(np.dot(yloc,shape)**2/(denom*energy)))
            passed=bool(score>=cfg.min_g2_local_template_gain)
            local_evidence.append((float(tau),score,passed))
            if passed: accepted.append(tau)
        g2=np.asarray(accepted,dtype=float)
    clusters=_cluster_times(g2,cfg.g2_cluster_gap_sec)
    if g2_input.size>0 and g2.size==0:
        result=empty('skipped_no_confirmed_g2',
                     'No G2 peak passes the local calibrated-template evidence gate')
        result['diagnostics'].update(g2_catalog_onsets=g2_input.copy(),
            g2_admitted_onsets=g2.copy(),g2_local_evidence=local_evidence)
        return result
    support=np.zeros(n,bool)
    row_mask=np.zeros(n,bool)
    for a,b in spans:
        support|=(t>=a)&(t<=b)
        row_mask|=(t>=max(t[0],a-cfg.fit_margin_sec))&(
            t<=min(t[-1],b+cfg.post_margin_sec))
    row_mask &= (t>=max(t[0],-float(overlapBuffer)-cfg.fit_margin_sec))
    row_mask &= (t<=min(t[-1],float(extractLen)+cfg.lookahead_sec+cfg.post_margin_sec))
    rows=np.flatnonzero(row_mask)
    if rows.size<30:raise ValueError('No fit rows')
    ref=_reference(t,x,spans,cfg)

    # Dense deconvolution: proposal only, and independent of quiet-data access.
    f=lambda u:_fwd(u,k,p,n)
    adj=lambda v:_adj(v,k,p)
    B=np.column_stack([np.ones(n),np.linspace(-1,1,n)])
    invBt=np.linalg.inv(B.T@B)
    proj=lambda u:u-B@(invBt@(B.T@u))
    dense_op=LinearOperator((n,n),matvec=lambda q:proj(f(q)),
             rmatvec=lambda v:adj(proj(v)),dtype=float)
    dense=lsmr(dense_op,proj(x),damp=cfg.dense_damp_fraction*np.linalg.norm(k),
               atol=cfg.dense_tol,btol=cfg.dense_tol,maxiter=cfg.dense_maxiter)
    q=np.asarray(dense[0],float)
    if not np.isfinite(q).all():raise RuntimeError('Dense inverse nonfinite')
    outside=~support
    quiet=q[outside] if outside.sum()>=int(30*cfg.grid_fs) else q
    sigma=_mad(quiet)
    if not np.isfinite(sigma) or sigma<=0:
        sigma=max(float(np.std(q))*0.1,1e-25)
    rms=np.sqrt(np.maximum(0,ndimage.uniform_filter1d(q*q,
        size=max(3,int(round(cfg.group_width_sec*cfg.grid_fs))),mode='nearest')))
    # Only G1 episodes with at least one independent G2 detection are
    # actionable by default. This prevents pure seismic motion in an erroneously
    # flagged G1 interval from being subtracted; no-G2 episodes are flagged.
    confirmed=np.zeros(n,bool)
    for a,b in spans:
        if np.any((g2>=a)&(g2<=b)):
            confirmed|=(t>=a)&(t<=b)
    linked=np.zeros(n,bool)
    for z in g2:
        linked|=np.abs(t-z)<=cfg.g2_support_radius_sec
    permitted=confirmed & ((linked & (rms>=cfg.island_sigma*sigma)) |
                 ((~linked) & (rms>=cfg.unsupported_onset_sigma*sigma)))
    indices=np.flatnonzero(support & permitted)
    # Independent G2 peaks are additional onsets, not hard limits.
    g2pos=np.rint((g2-t0)/dt).astype(int)
    g2pos=g2pos[(g2pos>=0)&(g2pos<n)]
    g2pos=g2pos[support[g2pos]]
    indices=np.unique(np.r_[indices,g2pos]).astype(int)
    if indices.size==0:return empty('skipped_no_candidates','No independently supported physical onsets')
    if indices.size>cfg.max_selected_onsets:
        return empty('skipped_too_many_onsets',f'{indices.size} exceeds cap {cfg.max_selected_onsets}')
    onset_times=t[indices]
    near=np.zeros(indices.size,bool)
    for arr in clusters:
        near |= np.min(np.abs(onset_times[:,None]-arr[None,:]),axis=1) <= cfg.g2_support_radius_sec

    # Local event-timed level states. They are FIT NUISANCE ONLY, never a
    # physical correction; preserving them does not imply a true offset.
    knots=[]
    if cfg.allow_nuisance_levels:
        for a,b in spans:
            ep=[float(gr[-1]) for gr in clusters if a<=gr[-1]<=b]
            groups=_cluster_times(ep,cfg.level_event_gap_sec)
            times=[float(xx[-1]) for xx in groups]
            if not times:
                local=np.flatnonzero((onset_times>=a)&(onset_times<=b))
                if local.size:
                    best=local[np.argmax(rms[indices[local]])]
                    times=[float(onset_times[best])]
            if len(times)>cfg.max_level_knots_per_episode:
                take=np.linspace(0,len(times)-1,cfg.max_level_knots_per_episode)
                times=[times[int(round(z))] for z in take]
            knots.extend(times)
    knots=sorted(set(knots))
    constant_unknown=ref.get('level') is None
    level_ref=0. if constant_unknown else float(ref['level'])
    tref=t[rows]
    yp=x[rows]-level_ref
    nuis=[]; names=[]
    if constant_unknown:
        nuis.append(np.ones(rows.size)); names.append('unknown_constant')
    for knot in knots:
        v=np.clip((tref-knot)/cfg.nuisance_transition_sec,0.,1.)
        nuis.append(v);names.append(f'level_{knot:.3f}')
    N=np.column_stack(nuis) if nuis else np.empty((rows.size,0))

    # Weights: fit physical excitations in all G1 episodes without allowing a
    # single long episode to overwhelm a short one. No derivative term.
    w=np.ones(rows.size)
    for a,b in spans:
        local=(tref>=a)&(tref<=b)
        w[local]*=1/max(1.,float(local.sum())/cfg.grid_fs/150.)
    sw=np.sqrt(w)
    ww=np.zeros(n)
    ww[rows]=w
    # Normalize individual full-grid physical atoms by their ACTUAL weighted
    # observation norm, computed by a convolution (no massive design matrix).
    phys_norm=np.sqrt(np.maximum(0.,_adj(ww,k*k,p)[indices]))
    if np.any(phys_norm<=1e-15) or not np.isfinite(phys_norm).all():
        raise RuntimeError('Degenerate selected physical onset')
    nn=N.shape[1]
    nuis_norm=np.sqrt(np.sum((sw[:,None]*N)**2,axis=0)) if nn else np.array([])
    if np.any(nuis_norm<=1e-14):raise RuntimeError('Degenerate nuisance column')

    def solve(slow_items=(), maxiter=None):
        if slow_items:
            S=np.column_stack([_pulse(tref,z['tau'],z['T'],cfg.slow_rise_sec) for z in slow_items])
            slow_norm=np.sqrt(np.sum(w[:,None]*S*S,axis=0))
            if np.any(slow_norm<=1e-14):raise RuntimeError('Degenerate slow basis')
        else:
            S=np.empty((rows.size,0));slow_norm=np.array([])
        nstep=indices.size;nslow=len(slow_items)
        penalties=np.r_[np.where(near,cfg.ridge_g2,cfg.ridge_weak),
                        np.full(nn,cfg.ridge_nuisance),np.full(nslow,cfg.slow_ridge)]
        if constant_unknown:penalties[nstep]=0.
        sqrt_pen=np.sqrt(penalties)
        nvar=nstep+nn+nslow
        def matvec(u):
            impulses=np.zeros(n)
            impulses[indices]=u[:nstep]/phys_norm
            ymod=f(impulses)[rows]
            if nn:ymod+=N@(u[nstep:nstep+nn]/nuis_norm)
            if nslow:ymod+=S@(u[nstep+nn:]/slow_norm)
            return np.r_[sw*ymod,sqrt_pen*u]
        def rmatvec(z):
            zi=z[:rows.size]*sw
            full=np.zeros(n);full[rows]=zi
            qgrad=adj(full)[indices]/phys_norm
            out=np.r_[qgrad,
                      (N.T@zi)/nuis_norm if nn else np.array([]),
                      (S.T@zi)/slow_norm if nslow else np.array([])]
            return out+sqrt_pen*z[rows.size:]
        op=LinearOperator((rows.size+nvar,nvar),matvec=matvec,rmatvec=rmatvec,dtype=float)
        res=lsmr(op,np.r_[sw*yp,np.zeros(nvar)],atol=cfg.solver_tol,
                 btol=cfg.solver_tol,maxiter=cfg.solver_maxiter if maxiter is None else maxiter)
        if res[1] not in (1,2,4,5):
            raise RuntimeError(f'Joint solve not converged: stop={res[1]}, iter={res[2]}')
        z=np.asarray(res[0],float)
        qamps=z[:nstep]/phys_norm
        qfit=np.zeros(n);qfit[indices]=qamps
        step=f(qfit)
        ncoef=z[nstep:nstep+nn]/nuis_norm if nn else np.array([])
        nuisance=N@ncoef if nn else np.zeros(rows.size)
        scoef=z[nstep+nn:]/slow_norm if nslow else np.array([])
        slow=S@scoef if nslow else np.zeros(rows.size)
        resid=yp-step[rows]-nuisance-slow
        return dict(qfit=qfit,amplitudes=qamps,coeff_nuisance=ncoef,
            coeff_slow=scoef,step_grid=step,
            residual=resid,weighted_RMS=float(np.sqrt(np.sum(w*resid*resid)/np.sum(w))),
            iterations=int(res[2]),stop_code=int(res[1]),
            slow_items=list(slow_items),nuisance_rows=nuisance)

    base=solve()
    selected_slow=[]
    proposals=[]
    if cfg.enable_slow_pulses and g2.size:
        # First-stage residual candidate selection. T is selected *before*
        # adding any slow term, and max two pulse terms are fitted per G1.
        # This is not post-hoc per-hour tuning of T.
        for epi,(a,b) in enumerate(spans):
            ranked=[]
            for group in clusters:
                tau=float(group[-1])
                if not (a<=tau<=b):continue
                local=(tref>=tau)&(tref<=min(t[-1],tau+cfg.slow_support_window_sec))
                if local.sum()<15:continue
                r=base['residual'][local]
                rms0=float(np.sqrt(np.mean(r*r)))
                if rms0<1e-12:continue
                best=None
                for T in cfg.slow_tau_sec:
                    h=_pulse(tref[local],tau,float(T),cfg.slow_rise_sec)
                    denom=float(np.dot(h,h))
                    if denom<=1e-15:continue
                    # Explained residual energy relative to raw baseline-subtracted
                    # residual, computed on an event-local window.
                    improv=float(np.dot(h,r)**2/(denom*float(np.dot(r,r))))
                    amp=float(np.dot(h,r)/denom)
                    trial=dict(episode=epi,tau=tau,T=float(T),partial_gain=improv,
                               projected_amp=amp)
                    if best is None or trial['partial_gain']>best['partial_gain']:
                        best=trial
                if best:
                    proposals.append(best)
                    if best['partial_gain']>=cfg.slow_min_partial_gain:
                        ranked.append(best)
            ranked.sort(key=lambda z:z['partial_gain'],reverse=True)
            selected_slow.extend(ranked[:cfg.max_slow_per_episode])
    selected_slow.sort(key=lambda z:z['tau'])
    fit=solve(selected_slow) if selected_slow else base

    # Physical correction: flexible calibrated steps + selected G2-timed slow
    # pulses. No nuisance term or baseline is ever subtracted.
    physical_grid=fit['step_grid'].copy()
    if selected_slow:
        for z,amp in zip(selected_slow,fit['coeff_slow']):
            physical_grid+=amp*_pulse(t,z['tau'],z['T'],cfg.slow_rise_sec)
    pN=int(np.ceil(max(0.,-tg[0])*fs))
    kN=np.interp(np.arange(-pN,int(np.floor(tg[-1]*fs))+1)/fs,
                 tg,g,left=0.,right=0.)
    impulsesN=np.zeros(raw.size)
    position=(onset_times-t0)*fs
    j=np.floor(position+1e-9).astype(int)
    frac=np.clip(position-j,0.,1.)
    valid=(j>=0)&(j<raw.size)
    np.add.at(impulsesN,j[valid],fit['amplitudes'][valid]*(1.-frac[valid]))
    valid2=(j+1<raw.size)&(frac>0.)
    np.add.at(impulsesN,j[valid2]+1,fit['amplitudes'][valid2]*frac[valid2])
    native_model=_fwd(impulsesN,kN,pN,raw.size)
    for z,amp in zip(selected_slow,fit['coeff_slow']):
        native_model+=amp*_pulse(native_t,z['tau'],z['T'],cfg.slow_rise_sec)
    native_lp=signal.sosfiltfilt(sos,native_model)
    native_on_grid=np.interp(t,native_t,native_lp)
    consistency=np.sqrt(np.mean((native_on_grid-physical_grid)**2))
    relative_consistency=float(consistency/max(np.sqrt(np.mean(physical_grid**2)),1.))
    # Baseline is an explicit reference, no demand to end at that reference.
    nfit_nuis=len(fit['coeff_nuisance'])
    nuisance_grid=np.full(n,level_ref)
    for val,name in zip(fit['coeff_nuisance'],names):
        if name=='unknown_constant':nuisance_grid+=val
        else:
            knot=float(name.rsplit('_',1)[-1])
            nuisance_grid+=val*np.clip((t-knot)/cfg.nuisance_transition_sec,0,1)
    baseline_res=yp-(N@fit['coeff_nuisance'] if nn else 0)
    data_magnitude=float(np.sqrt(np.sum(w*baseline_res**2)/np.sum(w)))
    pre_rms=base['weighted_RMS']
    gain=1-fit['weighted_RMS']/max(data_magnitude,1.)
    combined_abs=max(float(np.percentile(np.abs(yp-np.median(yp)),95)),1.)
    correction_abs=float(np.percentile(np.abs(physical_grid[rows]),95))
    ratio=correction_abs/combined_abs
    reject=(not np.all(np.isfinite(native_model)) or
            relative_consistency>cfg.max_native_grid_error_ratio or
            gain<cfg.min_shape_gain or ratio>cfg.max_physical_ratio)
    if reject: native_model[:]=0.
    cleaned=raw-native_model
    diagnostics=dict(reference=ref,g1_intervals=spans,
        g2_catalog_onsets=g2_input.copy(),g2_admitted_onsets=g2.copy(),
        g2_local_evidence=local_evidence,
        g2_clusters=[tuple(z) for z in clusters],candidate_count=int(indices.size),
        g2_supported_candidates=int(near.sum()),
        no_g2_candidates=int((~near).sum()),
        dense_noise_sigma=float(sigma),dense_iteration_count=int(dense[2]),
        ridge_settings=dict(g2=cfg.ridge_g2,other=cfg.ridge_weak,
                            nuisance=cfg.ridge_nuisance),
        nuisance_names=names,nuisance_coefficients=fit['coeff_nuisance'].copy(),
        slow_proposals=proposals,slow_selected=selected_slow,
        slow_amplitudes=fit['coeff_slow'].copy(),
        global_fit_RMS_before=data_magnitude,
        global_fit_RMS_after=fit['weighted_RMS'],
        global_fit_RMS_without_slow=pre_rms,
        relative_fit_gain=gain,physical_shape_gain=gain,
        physical_to_data_95p_ratio=ratio,
        native_grid_synthesis_relative_rms=relative_consistency,
        candidate_rejected=bool(reject),
        joint_solver=dict(iterations=fit['iterations'],stop_code=fit['stop_code']))
    if cfg.verbose:
        print(f'joint-v2: {len(spans)} G1, {len(indices)} physical onsets '
              f'({near.sum()} G2-linked), {len(selected_slow)} slow, '
              f'{len(knots)} nuisance levels; baseline {ref["mode"]}')
        print(f'  RMS {data_magnitude/1e6:.3f} -> {fit["weighted_RMS"]/1e6:.3f} Mcounts; '
              f'correction/data={ratio:.3f}; native/grid={relative_consistency:.2e}; '
              f'status={"rejected" if reject else "ok"}')
    return dict(status='rejected_quality_gate' if reject else 'ok',
        model_native=native_model,cleaned_counts=cleaned,
        model_grid=np.zeros_like(physical_grid) if reject else physical_grid,
        lowpass_grid=t,raw_lowpass_grid=x,
        nuisance_model_lp=nuisance_grid,
        baseline_reference=ref,
        onset_times_hour=onset_times,amplitudes=fit['amplitudes'],
        diagnostics=diagnostics,
        slow_items=selected_slow,
        selected_count=int(indices.size))

# Name aliases ease controlled switching from the original notebook adapter.
# Prefer calling fit_event_joint_v2 explicitly in new notebook cells.
fit_event_joint_v1=fit_event_joint_v2
