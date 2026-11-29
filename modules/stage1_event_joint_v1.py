"""Experimental independent Stage-1 physical event solver, 2026-11-28.

Designed to run alongside—not replace—the user's validated production code.

Inputs: the original RAW counts, G1 sample-index windows, G2 onset times and
calibrated physical acceleration-step response. It does NOT consume preFit,
an existing inverse-fit amplitude vector, or a hand-chosen G2 cluster.

Core rules:
  * conservative default: G2-free physical candidates remain undeducted;
    experimental opt-in available, but it can subtract normal seismic motion;
  * dense deconvolution proposes candidate onset *islands*, never a correction;
  * each island is one adjustable event-shape coefficient (not thousands of
    independent grid amplitudes). G2 can independently seed an event;
  * all episodes and all accepted event shapes are fitted JOINTLY;
  * physical correction is only the calibrated response to inferred excitation;
  * one nuisance constant plus optional G2-timed nuisance level changes are
    fitted but are NEVER subtracted from the raw waveform;
  * no nuisance background slopes, no forced post-G1 baseline, no splicing;
  * quiet pre-G1 data, when available, anchor an initial reference; if there is
    none, the constant is fitted as an unpenalized nuisance parameter;
  * applies a conservative quality gate; a failed fit yields zero correction.

LIMITATIONS: Event-island shapes inherit information from an L2 dense inverse.
This is a *first general candidate*, not a validated source-separation method.
No optional slow impulse-response family has been admitted into subtraction yet;
that needs evidence across hours because it can be degenerate with a level shift.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import signal, ndimage
from scipy.sparse.linalg import LinearOperator, lsmr


@dataclass
class Stage1Settings:
    lowpass_hz: float = 1.0
    grid_fs: float = 5.0
    fit_margin_sec: float = 35.0
    post_margin_sec: float = 35.0
    lookahead_sec: float = 90.0
    dense_damp_fraction: float = 0.05
    dense_maxiter: int = 450
    dense_tol: float = 2e-5
    island_sigma: float = 1.4
    group_width_sec: float = 1.6
    max_gap_between_onsets_sec: float = 2.5
    max_island_duration_sec: float = 14.0
    min_island_duration_sec: float = 0.4
    candidate_pad_sec: float = 0.6
    g2_cluster_gap_sec: float = 8.0
    g2_support_radius_sec: float = 12.0
    max_event_shapes: int = 450
    include_g2_free_islands: bool = False   # OPT IN only; can fit ordinary seismic motion
    pre_reference_window_sec: float = 30.0
    pre_reference_guard_sec: float = 5.0
    pre_reference_search_sec: float = 150.0
    min_reference_sec: float = 8.0
    quiet_mad_ratio: float = 3.0
    level_event_gap_sec: float = 30.0
    max_level_knots_per_episode: int = 12
    ridge_g2: float = 0.01
    ridge_weak: float = 0.12
    ridge_nuisance: float = 0.005
    solver_tol: float = 2e-6
    solver_maxiter: int = 800
    min_shape_gain: float = 0.02
    min_total_gain: float = 0.02
    max_physical_ratio: float = 5.0
    verbose: bool = True


def _mad(z):
    z = np.asarray(z, float)
    return float(1.4826*np.median(np.abs(z-np.median(z)))) if z.size else np.nan


def _fwd(q, k, pre, length):
    return signal.fftconvolve(q, k, mode='full')[pre:pre+length]


def _adj(v, k, pre, n):
    return signal.fftconvolve(np.pad(v,(pre,len(k)-pre-1)),k[::-1],mode='valid')


def _cluster_times(times, gap):
    if len(times)==0:
        return []
    groups=[]
    arr=np.sort(np.unique(np.asarray(times, float)))
    i=0
    for j in range(1,len(arr)):
        if arr[j]-arr[j-1]>gap:
            groups.append(arr[i:j]);i=j
    groups.append(arr[i:])
    return groups


def _ranges_from_g1(g1, fs, buffer, tmin, tmax):
    spans=[]
    for a,b in g1:
        x=float(a)/fs-buffer
        y=float(b)/fs-buffer
        if y<x:
            raise ValueError('G1 bounds must be in increasing sample order')
        x=max(x,tmin);y=min(y,tmax)
        if y>x:spans.append((x,y))
    spans.sort()
    merged=[]
    for a,b in spans:
        if merged and a<=merged[-1][1]:
            merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
        else:merged.append((a,b))
    return merged


def _reference(t, x, spans, cfg):
    """Prefer the last reliable pre-G1 data; report unknown instead of inventing it."""
    if not spans:return dict(mode='unavailable',level=None,window=None)
    first=spans[0][0]
    pre_hi=first-cfg.pre_reference_guard_sec
    left=max(t[0],first-cfg.pre_reference_search_sec)
    if pre_hi-left<cfg.min_reference_sec:
        return dict(mode='free_constant',level=None,window=None)
    duration=cfg.pre_reference_window_sec
    # Favor proximity, not global minimum RMS in a distant part of the hour.
    candidates=[]
    for hi in np.arange(pre_hi,left+cfg.min_reference_sec-1e-7,-5.0):
        lo=max(left,hi-duration)
        idx=(t>=lo)&(t<=hi)
        if idx.sum()<max(10,int(cfg.min_reference_sec*cfg.grid_fs)):
            continue
        vv=x[idx]
        mad=max(_mad(vv), 1.0)
        n3=np.array_split(vv,3)
        drift=abs(np.median(n3[-1])-np.median(n3[0]))
        okay=drift <= cfg.quiet_mad_ratio*mad
        candidates.append((okay,hi,lo,float(np.median(vv)),mad,float(drift)))
    passing=[c for c in candidates if c[0]]
    if not passing:
        return dict(mode='free_constant',level=None,window=None,
                    reason='No stable pre-G1 window')
    _,hi,lo,med,mad,drift=max(passing,key=lambda q:q[1])
    return dict(mode='observed_pre_g1',level=med,window=(lo,hi),
                mad=mad,drift=drift)


def _islands(q, t, mask, sigma, cfg):
    width=max(3,int(round(cfg.group_width_sec*cfg.grid_fs)))
    rms=np.sqrt(np.maximum(0,ndimage.uniform_filter1d(q*q,size=width,mode='nearest')))
    keep=(rms>=cfg.island_sigma*sigma)&mask
    ids=np.flatnonzero(keep)
    if ids.size==0:return [],rms
    # Merge only nearby selected indices, splitting long spans into
    # smaller interpretable candidate events.
    maxgap=max(1,int(round(cfg.max_gap_between_onsets_sec*cfg.grid_fs)))
    cuts=np.flatnonzero(np.diff(ids)>maxgap)+1
    groups=np.split(ids,cuts)
    islands=[]
    maxlen=max(2,int(round(cfg.max_island_duration_sec*cfg.grid_fs)))
    minlen=max(1,int(round(cfg.min_island_duration_sec*cfg.grid_fs)))
    pad=max(0,int(round(cfg.candidate_pad_sec*cfg.grid_fs)))
    occupied=np.zeros(len(t),bool)
    for g in groups:
        a=int(g[0]);b=int(g[-1])+1
        if b-a<minlen:continue
        for s in range(a,b,maxlen):
            e=min(s+maxlen,b)
            lo=max(s-pad,0);hi=min(e+pad,len(t))
            ix=np.flatnonzero(mask[lo:hi])+lo
            ix=ix[~occupied[ix]]
            if ix.size==0:continue
            occupied[ix]=True
            power=float(np.linalg.norm(q[ix]))
            if power>0:islands.append((ix,power))
    return islands,rms


def _normalize_design(M, weights):
    sw=np.sqrt(weights)
    A=sw[:,None]*M
    norms=np.sqrt(np.sum(A*A,axis=0))
    good=np.isfinite(norms)&(norms>1e-12)
    return A, norms,good


def _solve_matrix(M, y, w, ridge, cfg):
    """Scaled weighted ridge LS, regularization per column."""
    A,norms,good=_normalize_design(M,w)
    if not np.all(good):
        raise RuntimeError(f'{(~good).sum()} zero/numerically invalid columns')
    A=A/norms[None,:]
    rhs=np.sqrt(w)*y
    ridge=np.asarray(ridge,float)
    if ridge.shape!=(A.shape[1],) or (ridge<0).any():
        raise ValueError('Invalid column penalty')
    damp=np.sqrt(ridge)
    # np.linalg.lstsq on a dense augmented matrix is slow for long hours.
    # An implicit ridge block permits LSMR with only a small event-state matrix.
    nrow,ncol=A.shape
    op=LinearOperator((nrow+ncol,ncol),
         matvec=lambda u:np.r_[A@u,damp*u],
         rmatvec=lambda v:A.T@v[:nrow]+damp*v[nrow:],
         dtype=np.float64)
    sol=lsmr(op,np.r_[rhs,np.zeros(ncol)],atol=cfg.solver_tol,
             btol=cfg.solver_tol,maxiter=cfg.solver_maxiter)
    if sol[1] not in (1,2,4,5):
        raise RuntimeError(f'Event joint solver did not converge: code={sol[1]}, iter={sol[2]}')
    coeff=sol[0]/norms
    return coeff,dict(stop_code=int(sol[1]),iterations=int(sol[2]),
                      normal_residual=float(sol[4]),cond_est=float(sol[6]))


def fit_event_joint_v1(
    *, streamAll, componentIndex, template, tTemplate, hourStart,
    g1Intervals, overlapBuffer, extractLen, g2OnsetTimes=None,
    settings=None,
):
    """Independent first multi-episode event-level candidate for Stage 1.

    No access to previous reconstruction or quiet reference is required.
    Returns same basic keys as production: status, model_native,
    cleaned_counts, onset_times_hour, amplitudes and diagnostics.
    `nuisance_model_lp` is for diagnostics ONLY; it is never subtracted.
    """
    cfg=Stage1Settings() if settings is None else settings
    if isinstance(cfg,dict):cfg=Stage1Settings(**cfg)
    if not isinstance(cfg,Stage1Settings):raise TypeError('settings must be Stage1Settings or dict')
    if not (0<cfg.lowpass_hz<cfg.grid_fs/2 and cfg.max_event_shapes>0):
        raise ValueError('Invalid lowpass, inverse grid, or shape cap')
    st=streamAll[componentIndex]
    if st is None or len(st)!=1:raise ValueError('One continuous raw trace required')
    tr=st[0]
    raw=np.asarray(tr.data,dtype=float)
    if raw.ndim!=1 or len(raw)<100 or not np.isfinite(raw).all():
        raise ValueError('Raw waveform nonfinite, missing or too short')
    if np.ma.isMaskedArray(tr.data) and np.any(np.ma.getmaskarray(tr.data)):
        raise ValueError('Masked waveform not accepted')
    fs=float(tr.stats.sampling_rate)
    if not (0<cfg.lowpass_hz<fs/2):raise ValueError('Lowpass above native Nyquist')
    native_t=float(tr.stats.starttime-hourStart)+np.arange(len(raw))/fs
    tg=np.asarray(tTemplate,float)
    g=np.asarray(template,float).copy()
    if (len(g)!=len(tg) or len(g)<10 or not np.isfinite(g).all() or
       not np.isfinite(tg).all() or np.any(np.diff(tg)<=0)):
        raise ValueError('Invalid physical step template')
    if not np.isclose(1/np.median(np.diff(tg)),fs,rtol=1e-3):
        raise ValueError('Template and raw sampling rate mismatch')
    g -= float(np.median(g[tg<0]) if np.any(tg<0) else g[0])
    sos=signal.butter(4,cfg.lowpass_hz,btype='lowpass',output='sos',fs=fs)
    xnative=signal.sosfiltfilt(sos,raw)
    dt=1/cfg.grid_fs
    t=np.arange(native_t[0],native_t[-1]+0.2*dt,dt)
    t=t[t<=native_t[-1]+1e-7]
    n=len(t)
    x=np.interp(t,native_t,xnative)
    glp=signal.sosfiltfilt(sos,g)
    p=int(np.ceil(max(0.,-tg[0])*cfg.grid_fs))
    ker=np.interp(np.arange(-p,int(np.floor(tg[-1]*cfg.grid_fs))+1)*dt,
                  tg,glp,left=0.,right=0.)
    if np.linalg.norm(ker)==0:raise ValueError('Zero physical template')
    spans=_ranges_from_g1(g1Intervals,fs,float(overlapBuffer),t[0],t[-1])
    if not spans:
        return dict(status='skipped_no_g1',model_native=np.zeros(len(raw)),
                    cleaned_counts=raw.copy(),diagnostics={'reason':'no_g1'})
    g2=np.asarray([] if g2OnsetTimes is None else g2OnsetTimes,float).ravel()
    g2=np.sort(g2[np.isfinite(g2)])
    g2=np.asarray([v for v in g2 if any(a<=v<=b for a,b in spans)])
    if g2.size==0 and not cfg.include_g2_free_islands:
        # Conservative pass-through: G1 without independent G2 evidence is
        # flagged, not force-fitted by an overcomplete dictionary.
        return dict(status='skipped_no_g2_evidence',
                    model_native=np.zeros(len(raw)),cleaned_counts=raw.copy(),
                    onset_times_hour=np.array([],float),amplitudes=np.array([],float),
                    diagnostics=dict(reference=_reference(t,x,spans,cfg),
                      g1_intervals=spans,reason='No independently supported G2'))
    support=np.zeros(n,bool)
    for a,b in spans:support|=(t>=a)&(t<=b)
    # Only use local data around G1. Exclude distant gaps (their drift should
    # not dictate how an instrumental event is reconstructed).
    rowmask=np.zeros(n,bool)
    for a,b in spans:
        rowmask |= (t>=max(t[0],a-cfg.fit_margin_sec)) & (t<=min(t[-1],b+cfg.post_margin_sec))
    rowmask &= (t>=max(t[0],-float(overlapBuffer)-cfg.fit_margin_sec))
    rowmask &= (t<=min(t[-1],float(extractLen)+cfg.lookahead_sec+cfg.post_margin_sec))
    rows=np.flatnonzero(rowmask)
    if rows.size<100:
        raise ValueError('Insufficient G1 rows for model fit')
    tref=t[rows]
    yraw=x[rows]
    anchor=_reference(t,x,spans,cfg)

    # DENSE INVERSE -- PROPOSAL ONLY. Two low-order nuisance vectors are
    # projected here to prevent enormous near-DC coefficients. They do NOT
    # enter the final subtraction or the joint fitting's baseline model.
    b0=np.column_stack((np.ones(n),np.linspace(-1,1,n)))
    gram=np.linalg.inv(b0.T@b0)
    def proj(v):return v-b0@(gram@(b0.T@v))
    f=lambda q:_fwd(q,ker,p,n)
    adj=lambda v:_adj(v,ker,p,n)
    op=LinearOperator((n,n),matvec=lambda q:proj(f(q)),
        rmatvec=lambda v:adj(proj(v)),dtype=float)
    sol=lsmr(op,proj(x),damp=cfg.dense_damp_fraction*np.linalg.norm(ker),
             atol=cfg.dense_tol,btol=cfg.dense_tol,maxiter=cfg.dense_maxiter)
    q=np.asarray(sol[0],float)
    if not np.isfinite(q).all():raise RuntimeError('Dense inverse produced NaN')
    # No dependency on G1-free data; if ~support is too short, use robust
    # central quantile of ALL dense coefficients (prevents no-quiet skip).
    free=~support
    noise_source=q[free] if free.sum()>=int(30*cfg.grid_fs) else q
    coeff_sigma=_mad(noise_source)
    if not np.isfinite(coeff_sigma) or coeff_sigma<=0:
        coeff_sigma=max(float(np.sqrt(np.mean(q*q)))*0.1,1e-25)
    islands,rms=_islands(q,t,support,coeff_sigma,cfg)
    # G2 clusters are *support evidence*. When no dense island is near an
    # independent G2 cluster, add one direct physical step atom at the G2 time.
    clusters=_cluster_times(g2,cfg.g2_cluster_gap_sec)
    items=[]
    for ii,(ix,power) in enumerate(islands):
        a=float(t[ix[0]]);b=float(t[ix[-1]])
        g2link=any((np.min(np.abs(group[:,None]-t[ix][None,:]))
                     <=cfg.g2_support_radius_sec) for group in clusters)
        if not g2link and not cfg.include_g2_free_islands:
            continue
        items.append(dict(indices=ix,qvalues=q[ix].copy(),kind='island',
                          start=a,end=b,g2=bool(g2link),power=power,
                          label=f'island_{ii}'))
    for ic,grp in enumerate(clusters):
        rep=float(grp[-1])
        near=any(np.min(np.abs(t[item['indices']]-rep))<=2.
                 for item in items)
        if not near:
            pos=int(np.argmin(np.abs(t-rep)))
            if support[pos]:
                items.append(dict(indices=np.array([pos]),qvalues=np.array([1.0]),
                                  kind='g2_atom',start=t[pos],end=t[pos],
                                  g2=True,power=float('inf'),label=f'g2_{ic}'))
    # Keep all G2-supported groups, then strongest remaining proposals.
    if len(items)>cfg.max_event_shapes:
        items=sorted(items,key=lambda item:(item['g2'],item['power']),reverse=True)[:cfg.max_event_shapes]
        items.sort(key=lambda item:item['start'])
    if len(items)==0:
        return dict(status='skipped_no_candidates',model_native=np.zeros(len(raw)),
                    cleaned_counts=raw.copy(),onset_times_hour=np.array([],float),
                    amplitudes=np.array([],float),
                    diagnostics={'dense_iterations':int(sol[2]),'reference':anchor,
                                 'g1_intervals':spans})

    # Model matrix contains *calibrated physical responses* to independent
    # candidate excitation islands, plus nuisance constant and G2-timed
    # level changes. The nuisance columns will never enter physical synthesis.
    cols=[]
    for item in items:
        qq=np.zeros(n)
        qq[item['indices']]=item['qvalues']
        physical=f(qq)
        # Rescale each basis to avoid huge ranges in G2 atom vs qFull island.
        scale=float(np.linalg.norm(physical[rows]))
        if scale<=1e-15 or not np.isfinite(scale):
            raise RuntimeError('Degenerate event basis')
        item['scale']=scale
        # Internally use the real q-shape; column normalization happens in solve.
        cols.append(physical[rows])
    physical_matrix=np.column_stack(cols)
    nphys=len(items)

    # Nuisance times: group nearby G2 peaks and choose an event time. If an
    # entire G1 episode lacks G2, allow one *single* level knot at its strongest
    # dense event. Never use a level knot at an arbitrary G1 end.
    knots=[]
    for a,b in spans:
        candidates=[float(gr[-1]) for gr in clusters if a<=gr[-1]<=b]
        candidates=_cluster_times(candidates,cfg.level_event_gap_sec)
        knots_ep=[float(group[-1]) for group in candidates]
        if not knots_ep:
            near=[item for item in items if a<=item['start']<=b]
            if near:
                best=max(near,key=lambda it:it['power'])
                knots_ep=[float(0.5*(best['start']+best['end']))]
        if len(knots_ep)>cfg.max_level_knots_per_episode:
            # Prioritize event times nearest boundaries and distribute within G1.
            sub=np.linspace(0,len(knots_ep)-1,cfg.max_level_knots_per_episode)
            knots_ep=[knots_ep[int(round(k))] for k in sub]
        knots+=knots_ep
    knots=sorted(set(knots))
    # Smooth 0.4-s rise is a nuisance STEP in the data model, not a physical
    # correction. Avoid exact discontinuities in the design matrix.
    rising=lambda tt,tau:np.clip((tt-tau)/0.4,0,1)
    nuisance=[rising(tref,tau) for tau in knots]
    if anchor['level'] is None:
        # Identifiable relative waveform even without one quiet sample.
        nuisance.insert(0,np.ones(len(rows)))
        names=['unknown_absolute_constant']+[f'nuisance_step_{v:.2f}' for v in knots]
        y=yraw.copy()
    else:
        names=[f'nuisance_step_{v:.2f}' for v in knots]
        y=yraw-float(anchor['level'])
    nnuis=len(nuisance)
    M=(np.column_stack(cols+nuisance) if nuisance else physical_matrix)
    penalties=[cfg.ridge_g2 if it['g2'] else cfg.ridge_weak for it in items]
    penalties += [0.0 if name=='unknown_absolute_constant' else cfg.ridge_nuisance for name in names]
    # Equal weight for each G1 episode so a long episode cannot erase the
    # fit of a short one. Preserve individual sample weights within each.
    w=np.ones(len(rows),float)
    for a,b in spans:
        here=(tref>=a)&(tref<=b)
        w[here] *= 1/max(1.0,float(here.sum())/cfg.grid_fs/150.)
    coeff,solver=_solve_matrix(M,y,w,penalties,cfg)
    predict=M@coeff
    phys=M[:,:nphys]@coeff[:nphys]
    nuisance_fit=np.zeros(len(rows))
    if nnuis:nuisance_fit=M[:,nphys:]@coeff[nphys:]
    raw_res=y-predict
    # An explicit fail-safe: do not correct data if physical event model is
    # numerically unstable, or if the fitted physical component is vastly
    # larger than the observed variation in the G1 rows.
    pre_norm=float(np.sqrt(np.mean(w*y*y)))
    res_norm=float(np.sqrt(np.mean(w*raw_res*raw_res)))
    nuisance_only_norm=float(np.sqrt(np.mean(w*(y-nuisance_fit)**2)))
    physical_shape_gain=1.-res_norm/max(nuisance_only_norm,1e-30)
    model_rms=float(np.sqrt(np.mean(w*phys*phys)))
    gain=1-res_norm/max(pre_norm,1e-30)
    maxdata=float(np.percentile(np.abs(y-np.median(y)),95))
    maxphysical=float(np.percentile(np.abs(phys),95))
    ratio=maxphysical/max(maxdata,1.)
    reject=(not np.all(np.isfinite(coeff)) or
            gain<cfg.min_total_gain or
            physical_shape_gain<cfg.min_shape_gain or
            ratio>cfg.max_physical_ratio)
    # Global time-series response from ALL event shapes, using one convolution.
    qfit=np.zeros(n)
    for ci,item in enumerate(items):
        np.add.at(qfit,item['indices'],coeff[ci]*item['qvalues'])
    model_grid=f(qfit)
    pN=int(np.ceil(max(0.,-tg[0])*fs))
    kerN=np.interp(np.arange(-pN,int(np.floor(tg[-1]*fs))+1)/fs,
                  tg,g,left=0.,right=0.)
    impulse=np.zeros(len(raw))
    active=np.flatnonzero(qfit!=0)
    onset=t[active]
    amps=qfit[active]
    spos=(onset-native_t[0])*fs
    lower=np.floor(np.maximum(spos,0)+1e-9).astype(int)
    frac=np.clip(spos-lower,0,1)
    good=(lower>=0)&(lower<len(raw))
    np.add.at(impulse,lower[good],amps[good]*(1-frac[good]))
    good2=(lower+1<len(raw))&(frac>0)
    np.add.at(impulse,lower[good2]+1,amps[good2]*frac[good2])
    native_model=_fwd(impulse,kerN,pN,len(raw))
    if reject:
        native_model[:]=0.
        model_grid[:]=0.
    clean=raw-native_model
    nuisance_grid=np.zeros(n)
    offset=(float(anchor['level']) if anchor['level'] is not None else 0.)
    for ci,name in enumerate(names):
        val=coeff[nphys+ci]
        if name=='unknown_absolute_constant':offset+=val
        else:
            tau=float(name.split('_')[-1])
            nuisance_grid+=val*rising(t,tau)
    nuisance_grid+=offset
    native_lp_interp=np.interp(t,native_t,signal.sosfiltfilt(sos,native_model))
    # Both grid/native syntheses arise from the same physical template, but
    # small differences arise from fractional sample deposition and filtering.
    synth_rms=float(np.sqrt(np.mean((model_grid-native_lp_interp)**2)))
    synth_rel_rms=synth_rms/max(float(np.sqrt(np.mean(model_grid**2))),1.)
    diag=dict(reference=anchor, g1_intervals=spans, g2_clusters=[tuple(gr) for gr in clusters],
              candidate_count=nphys, g2_supported_candidates=sum(z['g2'] for z in items),
              no_g2_candidates=sum(not z['g2'] for z in items),
              dense_iteration_count=int(sol[2]), dense_stop_code=int(sol[1]),
              dense_noise_sigma=coeff_sigma, ridge_settings=dict(g2=cfg.ridge_g2,
              other=cfg.ridge_weak,nuisance=cfg.ridge_nuisance),
              nuisance_names=names,nuisance_coefficients=coeff[nphys:].copy(),
              global_fit_RMS_before=pre_norm,global_fit_RMS_after=res_norm,
              relative_fit_gain=gain,physical_shape_gain=physical_shape_gain,
              nuisance_only_RMS=nuisance_only_norm,physical_to_data_95p_ratio=ratio,
              candidate_rejected=bool(reject),joint_solver=solver,
              native_grid_synthesis_rms=synth_rms,
              native_grid_synthesis_relative_rms=synth_rel_rms)
    if cfg.verbose:
        print(f'Stage1 joint-v1: {len(spans)} G1 episodes, {nphys} event shapes, '
              f'{len(knots)} nuisance level knots; baseline={anchor["mode"]}')
        print(f'  residual RMS {pre_norm/1e6:.3f} -> {res_norm/1e6:.3f} Mcounts; '
              f'physical shape gain={physical_shape_gain:.3f}; physical/data ratio={ratio:.2f}; '
              f'status={"rejected" if reject else "ok"}')
    return dict(status='rejected_quality_gate' if reject else 'ok',
                model_native=native_model,cleaned_counts=clean,model_grid=model_grid,
                lowpass_grid=t,raw_lowpass_grid=x,
                nuisance_model_lp=nuisance_grid,baseline_reference=anchor,
                onset_times_hour=onset,amplitudes=amps,
                candidate_items=[dict(kind=z['kind'],start=z['start'],end=z['end'],
                                g2_supported=z['g2'],coefficient=float(coeff[ii]),
                                label=z['label']) for ii,z in enumerate(items)],
                diagnostics=diag)
