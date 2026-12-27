#!/usr/bin/env python3
"""Numeric detector for metallic / high-frequency modulation artifacts.

Frame-level analysis (512-sample FFT, 128-sample hop by default) of 16-bit mono
WAV or raw 22.05 kHz PCM.  Outputs:

  hf_ratio_35_10 / hf_ratio_5_10 : high-band energy fraction
  hf_flat_35_10 / hf_flat_5_10  : spectral flatness inside the high band
  hf_am_cv                      : std/mean of log HF envelope
  hf_shimmer_rms / hf_d2max     : frame-to-frame HF envelope flutter
  hf_mod_20_150, hf_mod_150_1000: modulation-spectrum energy fractions
  grain_mod_ratio / grain_peak_hz: 35-120 Hz "grain-rate" modulation
  hf_flux                       : mean positive HF spectral flux
  discontinuity_rate            : HF-envelope jump outliers per second

Usage: metallic_detect.py FILE.wav|FILE.pcm [--rate 22050] [--json out.json]
Prints a one-line summary followed by the strongest hotspots (time, score).
"""
import sys, struct, math, json

def read_pcm(path, default_rate=22050):
    data = open(path, 'rb').read()
    rate = default_rate
    if data[:4] == b'RIFF' and data[8:12] == b'WAVE':
        p = 12
        pcm = None
        while p + 8 <= len(data):
            tag = data[p:p+4]
            ln = struct.unpack_from('<I', data, p+4)[0]
            body = data[p+8:p+8+ln]
            if tag == b'fmt ' and len(body) >= 8:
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

def fft(a):
    n = len(a)
    j = 0
    a = list(a)
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        ang = -2 * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        half = length // 2
        for i in range(0, n, length):
            w = 1 + 0j
            for k in range(i, i + half):
                u = a[k]
                v = a[k + half] * w
                a[k] = u + v
                a[k + half] = u - v
                w *= wlen
        length <<= 1
    return a

def analyze(path, rate=22050, nfft=512, hop=128):
    x, rate = read_pcm(path, rate)
    # Normalize to full scale: all metrics/gating are defined on [-1, 1]
    # audio (legacy read_pcm returns raw int16 samples).
    pk = max((abs(v) for v in x), default=0)
    if pk > 0:
        x = [v / pk for v in x]
    win = [0.5 - 0.5 * math.cos(2 * math.pi * i / (nfft - 1)) for i in range(nfft)]
    freqs = [k * rate / nfft for k in range(nfft // 2)]
    hf_env_35 = []
    hf_env_5 = []
    flat35 = []
    flat5 = []
    flux = []
    times = []
    prev = None
    total_lo = total_hf = 0.0
    for pos in range(0, len(x) - nfft + 1, hop):
        fr = [x[pos + i] * win[i] for i in range(nfft)]
        sp = fft(fr)
        mags = [abs(c) for c in sp[:nfft // 2]]
        pw = [m * m for m in mags]
        lo = sum(pw[k] for k, f in enumerate(freqs) if f < 3500)
        h35 = [pw[k] for k, f in enumerate(freqs) if 3500 <= f < 10000]
        h5 = [pw[k] for k, f in enumerate(freqs) if 5000 <= f < 10000]
        e35 = sum(h35)
        e5 = sum(h5)
        total_lo += lo
        total_hf += e35
        rms = math.sqrt(sum(v * v for v in fr) / nfft)
        if rms > 0.003:
            hf_env_35.append(math.log(e35 + 1e-12))
            hf_env_5.append(math.log(e5 + 1e-12))
            times.append(pos / rate)
            def flatness(arr):
                if not arr:
                    return 0.0
                ar = sum(arr) / len(arr) + 1e-20
                gm = math.exp(sum(math.log(v + 1e-20) for v in arr) / len(arr))
                return gm / ar
            flat35.append(flatness(h35))
            flat5.append(flatness(h5))
            cur = [math.log1p(m) for k, m in enumerate(mags) if freqs[k] >= 3500]
            if prev is not None and len(prev) == len(cur):
                flux.append(sum(max(0.0, a - b) for a, b in zip(cur, prev)) / max(1, len(cur)))
            prev = cur
        else:
            prev = None
    dur = len(x) / rate
    if len(hf_env_35) < 8:
        return {'path': path, 'dur': round(dur, 3), 'frames': len(hf_env_35)}
    def env_stats(env, times_seq):
        m = sum(env) / len(env)
        var = sum((v - m) ** 2 for v in env) / len(env)
        max_gap = hop / rate * 1.6
        # Compute frame differences only within contiguous speech segments so
        # pause boundaries (silence gaps) do not masquerade as HF shimmer.
        d2 = [abs(env[i] - 2 * env[i - 1] + env[i - 2]) for i in range(2, len(env))
              if times_seq[i] - times_seq[i - 1] <= max_gap and times_seq[i - 1] - times_seq[i - 2] <= max_gap]
        y = [v - m for v in env]
        n = 1
        while n < len(y):
            n *= 2
        spec = fft(y + [0.0] * (n - len(y)))
        fs = rate / hop
        pows = [abs(spec[k]) ** 2 for k in range(n // 2)]
        def band(f1, f2):
            return sum(pows[k] for k in range(len(pows)) if f1 <= k * fs / n < f2)
        tot = band(1.0, fs / 2) + 1e-12
        peaks = [k * fs / n for k in range(1, len(pows)) if 35 <= k * fs / n <= 120]
        grain = band(35, 120) / tot
        grain_peak = max(peaks, key=lambda f: pows[int(round(f * n / fs))]) if peaks else 0.0
        # outlier jumps in HF log envelope (>0.8 nat frame-to-frame)
        jumps = sum(1 for i in range(1, len(env))
                    if times_seq[i] - times_seq[i - 1] <= max_gap and abs(env[i] - env[i - 1]) > 0.8)
        return {
            'am_cv': round(math.sqrt(var), 3),
            'shimmer_rms': round(math.sqrt(sum(v * v for v in d2) / max(1, len(d2))), 3),
            'd2max': round(max(d2, default=0.0), 2),
            'mod_20_150': round(band(20, 150) / tot, 4),
            'mod_150_1000': round(band(150, 1000) / tot, 4),
            'grain_mod_ratio': round(grain, 4),
            'grain_peak_hz': round(grain_peak, 1),
            'hf_jump_rate': round(jumps / max(1e-9, dur), 2),
        }
    s35 = env_stats(hf_env_35, times)
    s5 = env_stats(hf_env_5, times)
    # hotspots: frames with high HF flatness * HF envelope prominence
    mean35 = sum(hf_env_35) / len(hf_env_35)
    scored = []
    for i, t in enumerate(times):
        prom = hf_env_35[i] - mean35
        sc = flat35[i] * max(0.0, prom)
        scored.append((sc, t, hf_env_35[i], flat35[i]))
    scored.sort(reverse=True)
    top = [{'t': round(t, 2), 'hf_db': round(e * 4.343, 1), 'flat': round(fl, 3), 'score': round(sc, 3)}
           for sc, t, e, fl in scored[:6]]
    return {
        'path': path,
        'dur': round(dur, 3),
        'frames': len(hf_env_35),
        'hf_ratio_35_10': round(total_hf / (total_lo + total_hf + 1e-20), 4),
        'hf_ratio_5_10': round(sum(math.exp(v) for v in hf_env_5) / (sum(math.exp(v) for v in hf_env_35) + 1e-20), 4),
        'hf_flat_35_10': round(sum(flat35) / len(flat35), 4),
        'hf_flat_5_10': round(sum(flat5) / len(flat5), 4),
        'hf_flux': round(sum(flux) / max(1, len(flux)), 4),
        'hf35': s35,
        'hf5': s5,
        'top': top,
    }

def main():
    args = sys.argv[1:]
    rate = 22050
    out_json = None
    paths = []
    i = 0
    while i < len(args):
        if args[i] == '--rate' and i + 1 < len(args):
            rate = int(args[i + 1]); i += 2
        elif args[i] == '--json' and i + 1 < len(args):
            out_json = args[i + 1]; i += 2
        else:
            paths.append(args[i]); i += 1
    results = []
    for p in paths:
        r = analyze(p, rate)
        results.append(r)
        if 'hf35' in r:
            a = r['hf35']; b = r['hf5']
            print(f"{p}: dur={r['dur']:.2f}s hf35={r['hf_ratio_35_10']:.4f} flat35={r['hf_flat_35_10']:.3f} "
                  f"hf5ratio={r['hf_ratio_5_10']:.3f} flat5={r['hf_flat_5_10']:.3f} am_cv={a['am_cv']:.2f} "
                  f"shimmer={a['shimmer_rms']:.2f} d2max={a['d2max']} mod20-150={a['mod_20_150']:.3f} "
                  f"mod150+={a['mod_150_1000']:.3f} grain={a['grain_mod_ratio']:.3f}@{a['grain_peak_hz']:.0f}Hz "
                  f"jumps/s={a['hf_jump_rate']:.1f} flux={r['hf_flux']:.3f}")
            print('  hotspots:', ', '.join(f"t={h['t']:.2f}(flat={h['flat']:.2f},db={h['hf_db']:.1f})" for h in r['top'][:4]))
        else:
            print(f"{p}: too few voiced frames ({r.get('frames')})")
    if out_json:
        json.dump(results, open(out_json, 'w'), indent=1)

if __name__ == '__main__':
    main()
