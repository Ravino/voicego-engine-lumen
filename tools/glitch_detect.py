#!/usr/bin/env python3
"""Automatic click / dip / spectral-flux detector for 16-bit mono WAV or raw PCM.

Usage: glitch_detect.py file.wav|file.pcm [--rate 22050] [--json out]
``.pcm`` files are raw signed 16-bit little-endian mono at the given rate;
a leading 44-byte RIFF header is auto-detected for WAV.
"""
import sys, struct, math, cmath, json

def read_pcm(path, default_rate=22050):
    data = open(path, 'rb').read()
    rate = default_rate
    if data[:4] == b'RIFF' and data[8:12] == b'WAVE':
        # find fmt and data chunks
        p = 12
        rate = 22050
        fmt = None
        pcm = None
        while p + 8 <= len(data):
            tag = data[p:p+4]
            ln = struct.unpack_from('<I', data, p+4)[0]
            body = data[p+8:p+8+ln]
            if tag == b'fmt ':
                fmt = body
                if len(body) >= 8:
                    rate = struct.unpack_from('<I', body, 4)[0]
            elif tag == b'data':
                pcm = body
                break
            p += 8 + ln + (ln & 1)
        if pcm is None:
            raise SystemExit('WAV has no data chunk')
        data = pcm
    n = len(data) // 2
    return list(struct.unpack('<%dh' % n, data[:n*2])), rate

def rms_at(x, pos, half):
    lo = max(0, pos - half); hi = min(len(x), pos + half)
    if hi <= lo:
        return 0.0
    return math.sqrt(sum(v*v for v in x[lo:hi]) / (hi - lo))

def median(v):
    if not v:
        return 0.0
    s = sorted(v)
    return s[len(s)//2]

def fft(a):
    n = len(a)
    if n == 1:
        return a
    # iterative radix-2
    j = 0
    a = list(a)
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit; bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        ang = -2 * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        for i in range(0, n, length):
            w = 1 + 0j
            for k in range(i, i + length // 2):
                u = a[k]; v = a[k + length // 2] * w
                a[k] = u + v; a[k + length // 2] = u - v
                w *= wlen
        length <<= 1
    return a

def detect(path, rate=22050):
    x, rate = read_pcm(path, rate)
    # Amplitude-normalize every input to an engine-level 0.92 peak so inputs
    # with a lower peak and engine output use identical thresholds.
    pk = max((abs(v) for v in x), default=0)
    if pk > 0:
        norm = 0.92 * 32768.0 / pk
        x = [v * norm for v in x]
    n = len(x)
    dur = n / rate
    # 1) click / jump detector: second difference normalized by local RMS
    half = max(16, int(rate * 0.0025))  # 2.5ms
    clicks = []
    W = int(rate * 0.002)  # 2ms peak window
    # Amplitude-invariant thresholds: compare against the same waveform scaled
    # to a 0.92 peak (engine outputs are normalized, reference inputs are not).
    peak = max((abs(v) for v in x), default=0)
    scale = max(peak / 32768.0, 0.02) * 32768.0 / (0.92 * 32768.0)
    d2_floor = 3000.0 * scale
    rms_floor = 32.0 * scale
    for i in range(2, n - 2):
        # only evaluate local maxima of |d2|
        d2 = abs(x[i] - 2*x[i-1] + x[i-2])
        if d2 < d2_floor:
            continue
        if d2 < abs(x[i-1] - 2*x[i-2] + x[i-3]) or d2 < abs(x[i+1] - 2*x[i] + x[i-1]):
            continue
        loc = max(rms_at(x, i, half), 1.0)
        # local RMS just before/after (avoid window containing click itself)
        pre = rms_at(x, max(0, i - half - 20), half)
        post = rms_at(x, min(n-1, i + half + 20), half)
        ref = max(pre, post, loc)
        score = d2 / max(ref, rms_floor)
        if score > 5.0:
            clicks.append({'t': round(i / rate, 4), 'i': i, 'score': round(score, 2),
                           'd2': d2, 'rms': round(ref, 1)})
    # coalesce clicks within 10ms
    merged = []
    for c in clicks:
        if merged and c['i'] - merged[-1]['i'] <= int(rate * 0.01):
            if c['score'] > merged[-1]['score']:
                merged[-1] = c
        else:
            merged.append(c)
    clicks = merged
    # 2) energy dip detector on 5ms hop / 10ms window
    hop = max(1, int(rate * 0.005)); win = max(2, int(rate * 0.010))
    env = []
    for p in range(0, n - win + 1, hop):
        env.append(rms_at(x, p + win // 2, win // 2))
    dips = []
    # find runs of low env bounded by significantly higher env on both sides
    def context_env(k, span):
        lo = max(0, k - span); hi = min(len(env), k + span + 1)
        vals = [env[j] for j in range(lo, hi) if abs(j - k) >= 4]
        return median(vals) if vals else 0.0
    k = 0
    while k < len(env):
        ctx = context_env(k, 10)
        thresh = max(0.12 * ctx, 20.0)
        if env[k] < 0.08 * ctx and ctx > 60.0:
            start = k
            while k < len(env) and env[k] < 0.12 * ctx:
                k += 1
            end = k
            length_ms = (end - start) * hop / rate * 1000.0
            if 6.0 <= length_ms <= 110.0:
                # verify strong energy both before and after dip
                before = context_env(max(0, start - 2), 6)
                after = context_env(min(len(env)-1, end + 2), 6)
                if before > 2.5 * thresh and after > 2.5 * thresh:
                    dips.append({'t': round(start * hop / rate, 4),
                                 'dur_ms': round(length_ms, 1),
                                 'ctx_rms': round(ctx, 1),
                                 'min_rms': round(min(env[start:end]), 1)})
        else:
            k += 1
    # 3) spectral flux spikes (512 FFT, hop 256)
    N = 512; H = 256
    window = [0.5 - 0.5 * math.cos(2 * math.pi * i / (N - 1)) for i in range(N)]
    flux = []
    prev = None
    norms = []
    for p in range(0, n - N + 1, H):
        frame = [x[p + i] * window[i] for i in range(N)]
        sp = fft(frame)
        mags = [math.log1p(abs(c)) for c in sp[:N//2]]
        if prev is not None:
            f = sum(max(0.0, a - b) for a, b in zip(mags, prev)) / len(mags)
            flux.append(f)
        prev = mags
    flux_spikes = []
    for j in range(5, len(flux) - 5):
        neigh = flux[max(0, j-10):j] + flux[j+1:min(len(flux), j+11)]
        med = median(neigh) + 1e-6
        ratio = flux[j] / med
        if flux[j] > 0.9 and ratio > 3.5:
            t = j * H / rate
            wave_rms = rms_at(x, int(t * rate), int(rate * 0.01))
            if wave_rms > 80.0:  # ignore silence boundaries
                flux_spikes.append({'t': round(t, 4), 'flux': round(flux[j], 2), 'ratio': round(ratio, 2),
                                    'rms': round(wave_rms, 1)})
    # coalesce flux spikes within 30ms
    merged = []
    for s in flux_spikes:
        if merged and s['t'] - merged[-1]['t'] < 0.03:
            if s['ratio'] > merged[-1]['ratio']:
                merged[-1] = s
        else:
            merged.append(s)
    flux_spikes = merged
    return {
        'path': path, 'rate': rate, 'samples': n, 'dur': round(dur, 4),
        'clicks': clicks, 'dips': dips, 'flux_spikes': flux_spikes,
    }

def main():
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    path = args[0]
    rate = 22050
    out = None
    i = 1
    while i < len(args):
        if args[i] == '--rate':
            i += 1; rate = int(args[i])
        elif args[i] == '--json':
            i += 1; out = args[i]
        i += 1
    r = detect(path, rate)
    print(f"{path}: dur={r['dur']:.3f}s clicks={len(r['clicks'])} dips={len(r['dips'])} flux_spikes={len(r['flux_spikes'])}")
    for c in r['clicks'][:12]:
        print('  CLICK t=%.3f score=%.1f d2=%d rms=%.0f' % (c['t'], c['score'], c['d2'], c['rms']))
    for d in r['dips'][:12]:
        print('  DIP   t=%.3f dur=%.1fms ctx=%.0f min=%.0f' % (d['t'], d['dur_ms'], d['ctx_rms'], d['min_rms']))
    for s in r['flux_spikes'][:12]:
        print('  FLUX  t=%.3f ratio=%.1f flux=%.2f rms=%.0f' % (s['t'], s['ratio'], s['flux'], s['rms']))
    if out:
        open(out, 'w').write(json.dumps(r, indent=1))

if __name__ == '__main__':
    main()
