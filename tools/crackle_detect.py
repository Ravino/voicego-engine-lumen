#!/usr/bin/env python3
"""Boundary / processed-tail crackle detector for WAV + PHONE trace.

Usage:
  crackle_detect.py --wav FILE --trace LOG [--json OUT] [--check]

Detects single-sample click steps at phone boundaries and inside the tail of
PSOLA/WSOLA-processed phones (the classic zero-fade/edge-fallback artifact),
using the LUMEN_TRACE_PHONES log emitted by lumen-tts.  Exit status is
1 with --check when any event is found; stdlib-only.
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import glitch_detect as gd


def p95(values):
    if not values:
        return 0.0
    s = sorted(values)
    return s[int(0.95 * (len(s) - 1))]


def detect(wav_path, trace_path, threshold=0.10, ratio_limit=4.0):
    x, rate = gd.read_pcm(wav_path)
    peak = max((abs(v) for v in x), default=0.0) or 1.0
    x = [v * 0.92 / peak for v in x]
    phones = []
    with open(trace_path, errors='replace') as f:
        for line in f:
            if line.startswith('PHONE'):
                d = dict(re.findall(r'(\w+)=(\S+)', line))
                if 'start' in d and 'end' in d and 'raw_n' in d:
                    phones.append(d)

    events = []

    def scan(label, phone, center, radius):
        if center < 3 or center >= len(x) - 3:
            return
        lo = max(1, center - 240)
        hi = min(len(x) - 1, center + 240)
        neigh = [abs(x[k] - x[k - 1]) for k in range(lo, hi) if abs(k - center) > 6]
        jump = max(abs(x[k] - x[k - 1]) for k in range(center - 2, center + 3))
        ref = p95(neigh)
        ratio = jump / (ref + 1e-6)
        if jump > threshold and ratio > ratio_limit:
            events.append({
                'kind': label,
                'phone': int(phone['i']),
                'sym': phone['sym'],
                'sample': center,
                'time': round(center / rate, 4),
                'jump': round(jump, 4),
                'ratio': round(ratio, 2),
                'local_p95': round(ref, 4),
                'processed': phone.get('processed') == 'true',
            })

    for d in phones:
        st = int(d['start'])
        en = int(d['end'])
        # Join boundaries (trace coordinates include overlap/crossfade offsets,
        # so allow +-2 samples around each reported boundary).
        if 0 < st < len(x):
            scan('join-start', d, st, 2)
        if 0 < en < len(x):
            scan('join-end', d, en, 2)
        # Processed-phone tail: catch edge fade-to-zero or OLA fallback steps
        # that occur slightly before the trace end.  Edge artifacts live
        # within about one pitch period (~7 ms at 22.05 kHz) of the phone
        # end; a wider window is dominated by natural glottal closures in the
        # source recording itself.
        if d.get('processed') == 'true' and en >= 4:
            tail_start = max(2, en - 160)
            tail_end = min(en, len(x) - 2)
            best = None
            for k in range(tail_start, tail_end):
                lo = max(1, k - 240)
                hi = min(len(x) - 1, k + 240)
                neigh = [abs(x[j] - x[j - 1]) for j in range(lo, hi) if abs(j - k) > 6]
                jump = max(abs(x[j] - x[j - 1]) for j in range(k - 1, min(len(x), k + 2)))
                ref = p95(neigh)
                ratio = jump / (ref + 1e-6)
                if jump > threshold and ratio > ratio_limit:
                    if best is None or jump > best[1]:
                        best = (k, jump, ratio, ref)
            if best is not None:
                k, jump, ratio, ref = best
                events.append({
                    'kind': 'processed-tail',
                    'phone': int(d['i']),
                    'sym': d['sym'],
                    'sample': k,
                    'time': round(k / rate, 4),
                    'jump': round(jump, 4),
                    'ratio': round(ratio, 2),
                    'local_p95': round(ref, 4),
                    'processed': True,
                })
    # De-duplicate boundary reports: join-end/start of adjacent phones report
    # the same sample.
    out = []
    for e in sorted(events, key=lambda v: (-v['jump'], v['sample'])):
        if any(a['sample'] == e['sample'] for a in out):
            continue
        out.append(e)
    return {'wav': wav_path, 'trace': trace_path, 'phones': len(phones),
            'events': sorted(out, key=lambda v: v['time'])}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--wav', required=True)
    ap.add_argument('--trace', required=True)
    ap.add_argument('--json', default='')
    ap.add_argument('--threshold', type=float, default=0.10)
    ap.add_argument('--ratio', type=float, default=4.0)
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    r = detect(a.wav, a.trace, a.threshold, a.ratio)
    if a.json:
        open(a.json, 'w').write(json.dumps(r, indent=1))
    print(f"{a.wav}: phones={r['phones']} crackle_events={len(r['events'])}")
    for e in r['events'][:12]:
        print("  %-14s phone=%d %s t=%.4f jump=%.3f ratio=%.1f p95=%.4f" % (
            e['kind'], e['phone'], e['sym'], e['time'], e['jump'], e['ratio'], e['local_p95']))
    if a.check and r['events']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
