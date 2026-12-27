#!/usr/bin/env python3
"""Numeric 'roboticity' diagnostics for synthesized vs reference speech.

Usage: robotic_detect.py file.wav|file.pcm [more files...] [--json out.json]
stdlib-only, no images.  Measures:
  * F0 contour: median, p5..p95 range, residual roughness after per-phrase
    linear trend, phrase declination slope/drop, F0 step rate;
  * spectral-envelope continuity: frame-to-frame MFCC / log-band-envelope
    jumps (mean, p95, jump events per 10 s), spectral flux;
  * prosodic timing: pause count/duration CV, RMS CV, pause fraction;
  * optional `--joins file` trace (LUMEN_TRACE_JOINS) records envelope
    jumps specifically at non-contiguous vs contiguous joins.
"""
import sys, struct, math, json, re

NFFT = 1024
HOP = 256
N_BANDS = 20
N_MFCC = 12
F0_SR = 22050.0

def read_audio(path):
    b = open(path, 'rb').read()
    sr = 22050
    if b[:4] == b'RIFF' and b[8:12] == b'WAVE':
        p = 12; data = None
        while p + 8 <= len(b):
            tag = b[p:p+4]; ln = struct.unpack_from('<I', b, p+4)[0]
            body = b[p+8:p+8+ln]
            if tag == b'fmt ' and len(body) >= 8:
                sr = struct.unpack_from('<I', body, 4)[0]
            elif tag == b'data':
                data = body; break
            p += 8 + ln + (ln & 1)
        if data is None: raise SystemExit('no WAV data')
        b = data
    n = len(b)//2
    return [v/32768.0 for v in struct.unpack('<%dh' % n, b[:n*2])], sr

def fft(a, inverse=False):
    n = len(a); j = 0; a = list(a)
    for i in range(1, n):
        bit = n >> 1
        while j & bit: j ^= bit; bit >>= 1
        j ^= bit
        if i < j: a[i], a[j] = a[j], a[i]
    ln = 2
    while ln <= n:
        ang = (2.0 if inverse else -2.0) * math.pi / ln
        wl = complex(math.cos(ang), math.sin(ang)); h = ln // 2
        for i in range(0, n, ln):
            w = 1+0j
            for k in range(i, i+h):
                u = a[k]; v = a[k+h]*w
                a[k] = u+v; a[k+h] = u-v; w *= wl
        ln <<= 1
    if inverse:
        a = [x/n for x in a]
    return a

def zero_crossings_freq(x):
    # fallback unused
    return 0.0

def band_map(sr):
    edges = []
    lo = 90.0
    for i in range(N_BANDS+1):
        hi = lo * ((min(10000.0, sr*0.45)/lo) ** (1.0/N_BANDS))
        edges.append((lo, hi)); lo = hi
    return edges

def dct_matrix(n_in, n_out):
    return [[math.cos(math.pi*k*(j+0.5)/n_in) for j in range(n_in)] for k in range(n_out)]

def median(v):
    if not v: return 0.0
    s = sorted(v); n = len(s)
    return s[n//2] if n % 2 else 0.5*(s[n//2-1]+s[n//2])

def quantile(v, q):
    if not v: return 0.0
    s = sorted(v); i = min(len(s)-1, max(0, int(round(q*(len(s)-1)))))
    return s[i]

def estimate_f0_frame(frame, sr, old_fft=None):
    # autocorrelation via FFT (size 2048)
    n = 1
    while n < len(frame)*2: n <<= 1
    mean = sum(frame)/len(frame)
    f = [0j]*n
    for i, v in enumerate(frame):
        f[i] = (v - mean) * (0.5 - 0.5*math.cos(2*math.pi*i/(len(frame)-1)))
    sp = fft(f)
    pow_ = [abs(z)**2 for z in sp]
    ac = fft(pow_, inverse=True)
    if ac[0].real < 1e-12: return 0.0, 0.0
    r0 = ac[0].real
    lmin = max(2, int(sr/450.0)); lmax = min(len(frame)-2, int(sr/55.0))
    best_r = 0.0; best_lag = 0
    # collect local peaks and take the shortest lag within 92% of best r
    peaks = []
    for l in range(lmin, lmax+1):
        r = ac[l].real/r0
        if r > 0.25 and r >= ac[l-1].real/r0 and r >= ac[l+1].real/r0:
            peaks.append((r, l))
    if not peaks:
        # global max
        l = max(range(lmin, lmax+1), key=lambda l: ac[l].real)
        best_lag = l; best_r = ac[l].real/r0
    else:
        best_r = max(r for r, _ in peaks)
        for r, l in peaks:
            if r >= 0.92*best_r:
                best_lag = l; best_r = r; break
    if best_r < 0.30 or best_lag <= 0:
        return 0.0, max(0.0, best_r)
    # parabolic refine
    a, b, c = ac[best_lag-1].real, ac[best_lag].real, ac[best_lag+1].real
    den = a - 2*b + c
    lagf = best_lag + (0.5*(a-c)/den if abs(den) > 1e-9 else 0.0)
    return sr/lagf, best_r

def analyze(path, sr=22050):
    x, sr = read_audio(path)
    if sr != 22050:
        F0_SR = sr
    n = len(x)
    win = [0.5 - 0.5*math.cos(2*math.pi*i/(NFFT-1)) for i in range(NFFT)]
    edges = band_map(sr)
    dct = dct_matrix(N_BANDS, N_MFCC)
    # precompute FFT bin ranges per band
    bin_hz = sr / NFFT
    band_bins = []
    for lo, hi in edges:
        a = max(1, int(lo/bin_hz)); b = min(NFFT//2, int(hi/bin_hz))
        if b <= a: b = min(NFFT//2, a+1)
        band_bins.append((a, b))
    frames = []
    pos = 0
    while pos + NFFT <= n:
        fr = [x[pos+i]*win[i] for i in range(NFFT)]
        e = sum(v*v for v in fr)/(NFFT*0.375) + 1e-12
        sp = fft(fr)
        mags = [abs(sp[k])**2 for k in range(NFFT//2)]
        bands = []
        for a, b in band_bins:
            v = sum(mags[a:b]) / max(1, b-a)
            bands.append(10.0*math.log10(v + 1e-12))
        # MFCC: mean-subtract log bands
        mb = sum(bands)/len(bands)
        nb = [v-mb for v in bands]
        mfcc = [sum(dct[k][j]*nb[j] for j in range(N_BANDS)) / N_BANDS for k in range(N_MFCC)]
        # F0 on 40ms (or frame) window; use 880 samples =40ms from frame center
        center = pos + NFFT//2
        f0, strength = estimate_f0_frame(x[max(0,center-441):min(n,center+441)], sr)
        # normalized flux of log bands
        if frames:
            prev = frames[-1]
            mfcc_d = math.sqrt(sum((mfcc[k]-prev['mfcc'][k])**2 for k in range(N_MFCC)))
            env_d = math.sqrt(sum((nb[j]-prev['nb'][j])**2 for j in range(N_BANDS))/N_BANDS)
        else:
            mfcc_d = 0.0; env_d = 0.0
        frames.append({'t': pos/sr, 'e_db': 10*math.log10(e), 'rms': math.sqrt(e),
                       'bands': bands, 'nb': nb, 'mfcc': mfcc, 'mfcc_d': mfcc_d,
                       'env_d': env_d, 'f0': f0, 'f0_r': strength})
        pos += HOP
    if not frames:
        return {'dur': 0.0}
    energies = [f['rms'] for f in frames]
    speech_thr = max(1e-4, quantile(energies, 0.25) * 1.8)
    # voiced frames: f0 valid and energy above floor
    vf = [f for f in frames if f['f0'] > 55 and f['f0'] < 460 and f['rms'] > speech_thr*0.6 and f['f0_r'] > 0.32]
    f0s = [f['f0'] for f in vf]
    f0_med = median(f0s)
    # Autocorrelation octave errors land +-12 st from the modal voice pitch
    # (seen as isolated 450 Hz frames); exclude >9 st outliers before range.
    vf = [f for f in vf if f['f0'] > 55 and abs(12*math.log2(f['f0']/max(1e-6, f0_med))) <= 9.0]
    f0s = [f['f0'] for f in vf]
    f0_med = median(f0s) if f0s else f0_med
    f0_p5 = quantile(f0s, 0.05) if f0s else 0.0
    f0_p95 = quantile(f0s, 0.95) if f0s else 0.0
    f0_range_st = 12*math.log2(max(1.0, f0_p95/f0_p5)) if f0s else 0.0
    # group voiced frames into phrases (gap > 90ms)
    phrases = []
    cur = []
    for f in vf:
        if cur and f['t'] - cur[-1]['t'] > 0.09:
            if len(cur) >= 5: phrases.append(cur)
            cur = []
        cur.append(f)
    if len(cur) >= 5: phrases.append(cur)
    slopes = []; drops = []; resid = []
    for ph in phrases:
        if len(ph) < 6: continue
        ts = [f['t'] for f in ph]; st = [12*math.log2(f['f0']/f0_med) for f in ph]
        mt = sum(ts)/len(ts); ms = sum(st)/len(st)
        den = sum((t-mt)**2 for t in ts) + 1e-9
        slope = sum((t-mt)*(s-ms) for t, s in zip(ts, st))/den
        slopes.append(slope); drops.append(-slope*(ts[-1]-ts[0]))
        resid.extend(s - (ms + slope*(t-mt)) for t, s in zip(ts, st))
    resid_std = (sum(v*v for v in resid)/len(resid))**0.5 if resid else 0.0
    # F0 frame steps within phrase
    steps = []
    for i in range(1, len(vf)):
        a, b = vf[i-1], vf[i]
        if b['t'] - a['t'] > 0.09: continue
        if a['f0'] > 0 and b['f0'] > 0:
            d = 12*math.log2(b['f0']/a['f0'])
            if abs(d) < 6: steps.append(abs(d))
    f0_step_mean = sum(steps)/len(steps) if steps else 0.0
    f0_step_rate = sum(1 for s in steps if s > 0.9) / (len(x)/sr) * 10.0 if steps else 0.0
    # pauses: low energy runs
    silent = [f['rms'] < speech_thr*0.7 for f in frames]
    pauses = []; run = 0
    for s in silent:
        if s: run += 1
        elif run:
            if run*HOP/sr >= 0.04: pauses.append(run*HOP/sr)
            run = 0
    if run and run*HOP/sr >= 0.04: pauses.append(run*HOP/sr)
    pause_cv = (sum((p-sum(pauses)/len(pauses))**2 for p in pauses)/len(pauses))**0.5 / (sum(pauses)/len(pauses)) if pauses else 0.0
    # envelope jumps
    mf = [f['mfcc_d'] for f in frames[1:]]
    ev = [f['env_d'] for f in frames[1:]]
    speech_env = [f for f in frames[1:] if f['rms'] > speech_thr]
    mf_s = [f['mfcc_d'] for f in speech_env]; ev_s = [f['env_d'] for f in speech_env]
    jump_thr = 2.0
    jumps = sum(1 for v in ev_s if v > jump_thr) / (len(x)/sr) * 10.0
    # RMS CV (speech frames)
    rms_s = [f['rms'] for f in frames if f['rms'] > speech_thr]
    rms_mean = sum(rms_s)/len(rms_s) if rms_s else 0.0
    rms_cv = (sum((v-rms_mean)**2 for v in rms_s)/len(rms_s))**0.5 / (rms_mean+1e-9) if rms_s else 0.0
    out = {
        'dur': round(len(x)/sr, 3),
        'f0_med': round(f0_med, 1),
        'f0_range_st': round(f0_range_st, 2),
        'f0_resid_st': round(resid_std, 2),
        'f0_slope_st_s': round(sum(slopes)/len(slopes), 2) if slopes else 0.0,
        'f0_phrase_drop_st': round(sum(drops)/len(drops), 2) if drops else 0.0,
        'f0_step_st': round(f0_step_mean, 3),
        'f0_step_rate10s': round(f0_step_rate, 1),
        'mfcc_jump_mean': round(sum(mf_s)/len(mf_s), 3) if mf_s else 0.0,
        'mfcc_jump_p95': round(quantile(mf_s, 0.95), 3),
        'env_jump_mean': round(sum(ev_s)/len(ev_s), 3) if ev_s else 0.0,
        'env_jump_p95': round(quantile(ev_s, 0.95), 3),
        'env_jump_rate10s': round(jumps, 1),
        'pause_n': len(pauses),
        'pause_mean_ms': round(1000*sum(pauses)/len(pauses), 1) if pauses else 0.0,
        'pause_cv': round(pause_cv, 2),
        'rms_cv': round(rms_cv, 3),
        'voiced_frac': round(len(vf)/max(1, len(frames)), 2),
    }
    return out

def trace_join_analysis(wav, trace_path):
    x, sr = read_audio(wav)
    joins = []
    for ln in open(trace_path):
        m = re.search(r'JOIN i=(\d+) sym=(\S+) rec=(\d+) n=(\d+) unitc=(\d+) contig=(\w+) fadein=(\w+) pos=(\d+)', ln)
        if m:
            joins.append({'i': int(m.group(1)), 'sym': m.group(2), 'contig': m.group(6) == 'true',
                          'pos': int(m.group(8))})
    # band envelope around joins (256-sample spans before/after)
    nfft = 512
    win = [0.5 - 0.5*math.cos(2*math.pi*i/(nfft-1)) for i in range(nfft)]
    edges = band_map(sr); bin_hz = sr/nfft; bbs = []
    for lo, hi in edges:
        a = max(1, int(lo/bin_hz)); b = min(nfft//2, int(hi/bin_hz))
        if b <= a: b = min(nfft//2, a+1)
        bbs.append((a, b))
    def env_at(pos, back=False):
        p = pos - nfft if back else pos
        p = max(0, min(len(x)-nfft, p))
        fr = [x[p+i]*win[i] for i in range(nfft)]
        sp = fft(fr); mags = [abs(sp[k])**2 for k in range(nfft//2)]
        b = [10*math.log10(sum(mags[a:c])/max(1, c-a)+1e-12) for a, c in bbs]
        m = sum(b)/len(b); return [v-m for v in b]
    res = {'contig': [], 'noncontig': [], 'all': []}
    for j in joins:
        e1 = env_at(j['pos'], True); e2 = env_at(j['pos'], False)
        d = math.sqrt(sum((a-b)**2 for a, b in zip(e1, e2))/len(e1))
        j['env_jump'] = d
        res['all'].append(d)
        res['contig' if j['contig'] else 'noncontig'].append(d)
    def stat(v):
        return {'n': len(v), 'mean': round(sum(v)/len(v), 2) if v else 0.0,
                'p95': round(quantile(v, 0.95), 2)}
    return {k: stat(v) for k, v in res.items()}, sorted([(j['env_jump'], j['sym'], j['contig'], j['pos']) for j in joins], reverse=True)[:5]

def main():
    args = sys.argv[1:]
    out_json = None; files = []; trace = None
    i = 0
    while i < len(args):
        if args[i] == '--json':
            i += 1; out_json = args[i]
        elif args[i] == '--trace':
            i += 1; trace = args[i]
        else:
            files.append(args[i])
        i += 1
    results = {}
    for p in files:
        r = analyze(p)
        results[p] = r
        print(f"{p}: dur={r['dur']}s f0med={r['f0_med']} range={r['f0_range_st']}st resid={r['f0_resid_st']}st slope={r['f0_slope_st_s']}st/s drop={r['f0_phrase_drop_st']}st step={r['f0_step_st']}/{r['f0_step_rate10s']} mfcc={r['mfcc_jump_mean']}/{r['mfcc_jump_p95']} env={r['env_jump_mean']}/{r['env_jump_p95']} envrate={r['env_jump_rate10s']} pauses={r['pause_n']}@{r['pause_mean_ms']}ms cv={r['pause_cv']} rmscv={r['rms_cv']}")
    if trace and files:
        js, hot = trace_join_analysis(files[0], trace)
        results['_joins'] = js; results['_hot_joins'] = hot
        print('joins:', json.dumps(js))
    if out_json:
        open(out_json, 'w').write(json.dumps(results, indent=1))

if __name__ == '__main__':
    main()
