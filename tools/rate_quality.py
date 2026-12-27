#!/usr/bin/env python3
"""Speech-rate quality probe (stdlib only).

Evaluates rendered WAVs for rates against the rate=1 reference of the same
phrase: click/step/low-band-transient/energy-dip detectors (reusing
glitch_detect.py), clipping, aliasing/high-band energy, and intelligibility
proxies (time-normalised band-envelope correlation and spectral transition
fidelity).  Prints a JSON table.

Usage:
  rate_quality.py --dir DIR --voice NAME [--ref-rate 1] [--rates 0.5,1,2,3,4,6,8]
The directory is expected to contain NAME_r<R>.wav (and optional matching .log).
"""
import sys, os, json, math, struct

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import glitch_detect as gd

def read_wav(path):
    data = open(path, 'rb').read()
    assert data[:4] == b'RIFF' and data[8:12] == b'WAVE'
    p = 12; sr = 22050; pcm = None
    while p + 8 <= len(data):
        tag = data[p:p+4]; ln = struct.unpack_from('<I', data, p+4)[0]
        body = data[p+8:p+8+ln]
        if tag == b'fmt ':
            sr = struct.unpack_from('<I', body, 4)[0]
        elif tag == b'data':
            pcm = body; break
        p += 8 + ln + (ln & 1)
    n = len(pcm) // 2
    return list(struct.unpack('<%dh' % n, pcm[:n*2])), sr

def fft(a):
    return gd.fft(a)

def band_env(x, sr, nbands=16, win=None, hop=None):
    """Log energy in nbands log-spaced bands 100..9000 Hz per frame."""
    win = win or int(sr * 0.025)
    hop = hop or int(sr * 0.010)
    nfft = 512
    if win > nfft:
        win = nfft
    window = [0.5 - 0.5 * math.cos(2 * math.pi * i / (win - 1)) for i in range(win)]
    # log-spaced band edges (bin indices)
    fmin, fmax = 100.0, 9000.0
    hi_bin = min(nfft // 2, int(fmax * nfft / sr))
    edges = [int(round(fmin * (fmax / fmin) ** (b / nbands) * nfft / sr)) for b in range(nbands + 1)]
    edges = [min(max(e, 1), hi_bin) for e in edges]
    frames = []
    for p in range(0, len(x) - win + 1, hop):
        fr = [x[p + i] * window[i] for i in range(win)]
        sp = fft(fr)
        mag2 = [abs(c) ** 2 for c in sp[:nfft // 2]]
        bands = []
        for b in range(nbands):
            lo, hi = edges[b], max(edges[b] + 1, edges[b + 1])
            e = sum(mag2[lo:hi]) / max(1, hi - lo)
            bands.append(math.log(e + 1e-6))
        frames.append(bands)
    return frames

def normalize_frames(frames, nout=240):
    if not frames:
        return [[0.0] * 16 for _ in range(nout)]
    nbands = len(frames[0])
    out = []
    for i in range(nout):
        pos = i * (len(frames) - 1) / max(1, nout - 1)
        a = int(pos); b = min(len(frames) - 1, a + 1); f = pos - a
        out.append([frames[a][k] * (1 - f) + frames[b][k] * f for k in range(nbands)])
    return out

def pearson(a, b):
    n = min(len(a), len(b))
    if n < 2:
        return 0.0
    ma = sum(a[:n]) / n; mb = sum(b[:n]) / n
    da = [v - ma for v in a[:n]]; db = [v - mb for v in b[:n]]
    va = sum(v * v for v in da); vb = sum(v * v for v in db)
    if va < 1e-12 or vb < 1e-12:
        return 0.0
    return sum(u * v for u, v in zip(da, db)) / math.sqrt(va * vb)

def intelligibility_proxies(ref_x, test_x, sr):
    r = band_env(ref_x, sr)
    t = band_env(test_x, sr)
    rn = normalize_frames(r); tn = normalize_frames(t)
    nb = len(rn[0])
    # Band-wise envelope correlation after time-normalisation.
    cors = []
    for k in range(nb):
        rc = [row[k] for row in rn]; tc = [row[k] for row in tn]
        # Ignore near-silent/near-constant bands.
        if max(rc) - min(rc) > 0.5 and max(tc) - min(tc) > 0.5:
            cors.append(pearson(rc, tc))
    env_corr = sum(cors) / len(cors) if cors else 0.0
    # Frame spectral transition fidelity: cosine similarity of log-band
    # vectors after time normalisation, plus frame-to-frame delta correlation.
    def vec(row):
        m = sum(row) / len(row)
        v = [x - m for x in row]
        norm = math.sqrt(sum(x * x for x in v)) + 1e-9
        return [x / norm for x in v]
    rv = [vec(row) for row in rn]; tv = [vec(row) for row in tn]
    sp = [sum(a * b for a, b in zip(u, v)) for u, v in zip(rv, tv)]
    spec_corr = sum(sp) / len(sp)
    rd = []; td = []
    for i in range(1, len(rv)):
        rd.append([rv[i][k] - rv[i-1][k] for k in range(nb)])
        td.append([tv[i][k] - tv[i-1][k] for k in range(nb)])
    dcor = [sum(a * b for a, b in zip(u, v)) / ((math.sqrt(sum(x*x for x in u)) * math.sqrt(sum(x*x for x in v))) + 1e-9)
            for u, v in zip(rd, td)]
    trans_corr = sum(dcor) / len(dcor) if dcor else 0.0
    # DTW-aligned comparison: robust to non-uniform per-phone compression
    # (duration floors), measuring spectral/envelope fidelity of the speech
    # content rather than how pauses line up under a linear time warp.
    n_dtw = 160
    rD = normalize_frames(r, n_dtw); tD = normalize_frames(t, n_dtw)
    def nvec(row):
        m = sum(row) / len(row)
        v = [x - m for x in row]
        nm = math.sqrt(sum(x * x for x in v)) + 1e-9
        return [x / nm for x in v]
    rV = [nvec(row) for row in rD]; tV = [nvec(row) for row in tD]
    nr = len(rV); nt = len(tV)
    INF = 1e18
    # cosine distance between frames (0 = identical spectral shape)
    cost = [[0.0] * nt for _ in range(nr)]
    for i in range(nr):
        ri = rV[i]
        for j in range(nt):
            cost[i][j] = 1.0 - sum(a * b for a, b in zip(ri, tV[j]))
    dp = [[INF] * nt for _ in range(nr)]
    bt = [[0] * nt for _ in range(nr)]
    for i in range(nr):
        for j in range(nt):
            if i == 0 and j == 0:
                dp[i][j] = cost[i][j]
                continue
            best = INF; bd = 0
            if i > 0 and dp[i-1][j] < best:
                best = dp[i-1][j]; bd = 1
            if j > 0 and dp[i][j-1] < best:
                best = dp[i][j-1]; bd = 2
            if i > 0 and j > 0 and dp[i-1][j-1] < best:
                best = dp[i-1][j-1]; bd = 3
            dp[i][j] = cost[i][j] + best
            bt[i][j] = bd
    # backtrack
    path = []
    i = nr - 1; j = nt - 1
    while True:
        path.append((i, j))
        if i == 0 and j == 0:
            break
        b = bt[i][j]
        if b == 1: i -= 1
        elif b == 2: j -= 1
        elif b == 3: i -= 1; j -= 1
        else: break
    path.reverse()
    dtw_cost = dp[-1][-1] / max(1, nr + nt)
    # Average matched-frame spectral similarity and band-envelope correlation
    # along the DTW path (sample every path entry; band trajectories weighted
    # by path occupancy).
    rmap = {i: [] for i in range(nr)}; tmap = {j: [] for j in range(nt)}
    for (i, j) in path:
        rmap[i].append(j); tmap[j].append(i)
    # Per-band trajectory correlation after DTW warping reference to test path.
    dtw_cors = []
    for k in range(nb):
        rc = []; tc = []
        # aggregate test frames mapped to each reference frame
        for i in range(nr):
            js = rmap[i]
            if not js:
                continue
            # duplicate reference to match test occupancy so both trajectories
            # have the same length along the warped path
            for j in js:
                rc.append(rn[i][k]); tc.append(tn[j][k])
        if max(rc) - min(rc) > 0.4 and max(tc) - min(tc) > 0.4:
            dtw_cors.append(pearson(rc, tc))
    dtw_env = sum(dtw_cors) / len(dtw_cors) if dtw_cors else 0.0
    matching = [sum(a * b for a, b in zip(rV[i], tV[j])) for (i, j) in path]
    dtw_spec = sum(matching) / max(1, len(matching))
    return {'env_corr': round(env_corr, 4), 'spec_corr': round(spec_corr, 4),
            'trans_corr': round(trans_corr, 4),
            'dtw_cost': round(dtw_cost, 4),
            'dtw_env_corr': round(dtw_env, 4),
            'dtw_spec_corr': round(dtw_spec, 4)}

def band_energy_ratios(x, sr):
    nfft = 512
    win = [0.5 - 0.5 * math.cos(2 * math.pi * i / (nfft - 1)) for i in range(nfft)]
    tot = 0.0; hi = 0.0; ultra = 0.0; active = 0
    for p in range(0, len(x) - nfft + 1, nfft // 2):
        fr = [x[p + i] * win[i] for i in range(nfft)]
        e_frame = sum(v * v for v in fr) / nfft
        if e_frame < 1e-4 * 32768.0 ** 2:
            continue
        active += 1
        sp = fft(fr)
        mag2 = [abs(c) ** 2 for c in sp[:nfft // 2]]
        for k, v in enumerate(mag2):
            f = k * sr / nfft
            if f >= 60:
                tot += v
                if f >= 4000:
                    hi += v
                if f >= 8000:
                    ultra += v
    return {'high_ratio': round(hi / max(tot, 1e-9), 4),
            'ultra_ratio': round(ultra / max(tot, 1e-9), 5),
            'active_frames': active}

def low_band_steps(x, sr):
    # One-pole low-pass (~1 kHz) then normalised first-difference spike count.
    a = 1.0 - math.exp(-2.0 * math.pi * 1000.0 / sr)
    y = 0.0; lp = []
    for v in x:
        y += a * (v - y)
        lp.append(y)
    diffs = [lp[i] - lp[i - 1] for i in range(1, len(lp))]
    half = max(8, int(sr * 0.003))
    steps = 0; events = []; last = -10**9
    # prefix sums for local rms
    ps = [0.0]
    for d in diffs:
        ps.append(ps[-1] + d * d)
    for i in range(2, len(diffs) - 2):
        d = abs(diffs[i])
        if d < 800:
            continue
        if d < abs(diffs[i - 1]) or d < abs(diffs[i + 1]):
            continue
        lo = max(0, i - half); hi = min(len(diffs), i + half + 1)
        loc = math.sqrt((ps[hi] - ps[lo]) / max(1, hi - lo)) + 32.0
        if d / loc > 6.0:
            if i - last > int(sr * 0.01):
                steps += 1; events.append(round(i / sr, 3))
                last = i
    return steps, events

def parse_log(path):
    if not os.path.exists(path):
        return {}
    txt = open(path).read()
    out = {}
    for k, pat in [('rate_effective', r'rate_eff=([\d.]+)'), ('floors', r'floors=(\d+)'),
                   ('min_phone_ms', r'min_phone_ms=([\d.]+)'), ('rms', r'rms=([\d.]+)'),
                   ('peak', r'peak=([\d.]+)')]:
        import re
        m = re.search(pat, txt)
        if m:
            out[k] = float(m.group(1)) if '.' in m.group(1) or k in ('rms', 'peak') else int(m.group(1))
    return out

def analyze(path, rate, ref_x=None, ref_sr=None):
    x, sr = read_wav(path)
    g = gd.detect(path)
    dur = len(x) / sr
    peak = max((abs(v) for v in x), default=0)
    sat = sum(1 for v in x if abs(v) >= 32767)
    jumps = sum(1 for i in range(1, len(x)) if abs(x[i] - x[i-1]) > 20000)
    steps, events = low_band_steps(x, sr)
    res = {
        'rate': rate, 'dur': round(dur, 3), 'peak': peak, 'saturated_samples': sat,
        'jumps_gt_20k': jumps,
        'clicks_per_10s': round(len(g['clicks']) / dur * 10, 1),
        'dips': len(g['dips']), 'flux_per_10s': round(len(g['flux_spikes']) / dur * 10, 1),
        'low_band_steps': steps,
        'low_band_step_times': events[:8],
    }
    res.update(band_energy_ratios(x, sr))
    if ref_x is not None:
        res.update(intelligibility_proxies(ref_x, x, sr))
    return res

def main():
    args = sys.argv[1:]
    d = None; voice = None; rates = [0.5, 1, 2, 3, 4, 6, 8]; ref_rate = 1.0
    i = 0
    while i < len(args):
        if args[i] == '--dir': i += 1; d = args[i]
        elif args[i] == '--voice': i += 1; voice = args[i]
        elif args[i] == '--rates': i += 1; rates = [float(v) for v in args[i].split(',')]
        elif args[i] == '--ref-rate': i += 1; ref_rate = float(args[i])
        i += 1
    if not d or not voice:
        raise SystemExit(__doc__)
    def rname(r):
        return str(int(r)) if abs(r - round(r)) < 1e-9 else str(r)
    ref_path = os.path.join(d, f'{voice}_r{rname(ref_rate)}.wav')
    ref_x, _ = read_wav(ref_path)
    table = []
    for r in rates:
        p = os.path.join(d, f'{voice}_r{rname(r)}.wav')
        if not os.path.exists(p):
            continue
        row = analyze(p, r, ref_x if abs(r - ref_rate) > 1e-9 else None)
        row.update(parse_log(os.path.join(d, f'{voice}_r{rname(r)}.log')))
        table.append(row)
    print(json.dumps({'voice': voice, 'dir': d, 'rates': table}, indent=1))

if __name__ == '__main__':
    main()
