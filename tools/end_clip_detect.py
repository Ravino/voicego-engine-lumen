#!/usr/bin/env python3
"""Detect swallowed/clipped word-final phones from a PHONE trace and WAV.

Usage:
  LUMEN_TRACE_PHONES=1 lumen-tts ... 2> trace.log
  end_clip_detect.py trace.log render.wav [--corpus corpus.pcm] [--json out]

The engine trace contains the expected corpus slice length and the rendered
stream interval for every phone.  This tool compares expected vs rendered
duration, checks raw-vs-rendered tail energy (last 25% of the phone, at most
12 ms) from corpus.pcm, and flags word-final phones that are truncated by a
crossfade, too short, or whose release tail is swallowed.
"""
import sys, os, re, math, json, struct

PHONE_RE = re.compile(
    r'^PHONE i=(\d+) sym=(\S) rec=(\d+) pcm_start=(\d+) raw_n=(\d+) added=(\d+) '
    r'overlap=(\d+) pause_ms=(\d+) word_end=(\w+) contig=(\w+) processed=(\w+) '
    r'start=(\d+) end=(\d+)'
)

def read_wav_f32(path):
    b = open(path, 'rb').read()
    assert b[:4] == b'RIFF' and b[8:12] == b'WAVE'
    pos = 12; sr = 22050; data = None
    while pos + 8 <= len(b):
        tag = b[pos:pos+4]; ln = struct.unpack_from('<I', b, pos+4)[0]
        body = b[pos+8:pos+8+ln]
        if tag == b'fmt ' and len(body) >= 8:
            sr = struct.unpack_from('<I', body, 4)[0]
        elif tag == b'data':
            data = body
        pos += 8 + ln + (ln & 1)
    if data is None:
        raise SystemExit('no data chunk')
    n = len(data) // 2
    xs = struct.unpack('<%dh' % n, data[:n*2])
    return sr, [v / 32768.0 for v in xs]

def rms(xs, a, b):
    a = max(0, min(len(xs), a)); b = max(a, min(len(xs), b))
    if b <= a:
        return 0.0
    s = 0.0
    for i in range(a, b):
        v = xs[i]; s += v * v
    return math.sqrt(s / (b - a))

def tail_ratio(xs, start, end, sr):
    n = end - start
    if n < 8:
        return -99.0
    tail_n = min(max(8, int(sr * 0.012)), max(8, n // 4))
    body_end = max(start + 1, end - tail_n)
    full = rms(xs, start, body_end)
    tail = rms(xs, end - tail_n, end)
    return 20.0 * math.log10((tail + 1e-6) / (full + 1e-6))

def main():
    args = sys.argv[1:]
    if len(args) < 2:
        raise SystemExit(__doc__)
    trace_path, wav_path = args[0], args[1]
    corpus_path = None; json_out = None
    i = 2
    while i < len(args):
        if args[i] == '--corpus' and i + 1 < len(args):
            corpus_path = args[i+1]; i += 2
        elif args[i] == '--json' and i + 1 < len(args):
            json_out = args[i+1]; i += 2
        else:
            i += 1
    phones = []
    for line in open(trace_path, encoding='utf-8', errors='replace'):
        m = PHONE_RE.match(line.strip())
        if not m:
            continue
        phones.append({
            'i': int(m.group(1)), 'sym': m.group(2), 'rec': int(m.group(3)),
            'pcm_start': int(m.group(4)), 'raw_n': int(m.group(5)),
            'added': int(m.group(6)), 'overlap': int(m.group(7)),
            'pause_ms': int(m.group(8)), 'word_end': m.group(9) == 'true',
            'contig': m.group(10) == 'true', 'processed': m.group(11) == 'true',
            'start': int(m.group(12)), 'end': int(m.group(13)),
        })
    sr, audio = read_wav_f32(wav_path)
    corpus = None; cf = None
    if corpus_path and os.path.exists(corpus_path):
        cf = open(corpus_path, 'rb')
    flags = []
    for k, p in enumerate(phones):
        exp = p['raw_n']; rend = max(0, p['end'] - p['start'])
        ratio = rend / exp if exp else 1.0
        next_overlap = phones[k+1]['overlap'] if k + 1 < len(phones) else 0
        # Effective final release: crossfade overlap from the next phone eats
        # the tail of this phone.  For word-final phones this is the main
        # "swallowed ending" signature.
        tail_clip = next_overlap / exp if exp else 0.0
        tail_db = tail_ratio(audio, p['start'], p['end'], sr)
        raw_tail_db = None
        if cf is not None:
            cf.seek(p['pcm_start'] * 2)
            rawb = cf.read(p['raw_n'] * 2)
            if len(rawb) >= 16:
                rn = len(rawb) // 2
                raw_i = struct.unpack('<%dh' % rn, rawb[:rn*2])
                raw = [v / 32768.0 for v in raw_i]
                raw_tail_db = tail_ratio(raw, 0, rn, sr)
        p['rend_ms'] = round(rend * 1000.0 / sr, 2)
        p['exp_ms'] = round(exp * 1000.0 / sr, 2)
        p['ratio'] = round(ratio, 3)
        p['tail_clip'] = round(tail_clip, 3)
        p['tail_db'] = round(tail_db, 2)
        p['raw_tail_db'] = None if raw_tail_db is None else round(raw_tail_db, 2)
        p['tail_drop_db'] = None if raw_tail_db is None else round(raw_tail_db - tail_db, 2)
        reasons = []
        if p['word_end']:
            if ratio < 0.85:
                reasons.append('short_rendered')
            # Phone clarity floor: 24 ms for final consonants and 22 ms for
            # final vowels (natural word-final vowels are 20-27 ms; 22 ms is
            # also the global phone floor, so this keeps real clipping flagged
            # without demanding an unphysical vowel length).
            if p['rend_ms'] < (24.0 if p['sym'] not in 'aoeuiyAEIOUY@^$IJ49' else 22.0) - 1e-6:
                reasons.append('very_short_final')
            if tail_clip > 0.18:
                reasons.append('crossfade_eats_tail')
            if p['tail_drop_db'] is not None and p['tail_drop_db'] > 6.0 and tail_db < -8.0:
                reasons.append('tail_energy_drop')
        if reasons:
            p['reasons'] = reasons
            flags.append(p)
    words = [p for p in phones if p['word_end']]
    summary = {
        'file': wav_path, 'phones': len(phones), 'word_final': len(words),
        'flagged': len(flags),
        'short_rendered': sum(1 for p in flags if 'short_rendered' in p['reasons']),
        'very_short_final': sum(1 for p in flags if 'very_short_final' in p['reasons']),
        'crossfade_eats_tail': sum(1 for p in flags if 'crossfade_eats_tail' in p['reasons']),
        'tail_energy_drop': sum(1 for p in flags if 'tail_energy_drop' in p['reasons']),
        'word_final_ms_median': sorted(p['rend_ms'] for p in words)[len(words)//2] if words else 0.0,
        'word_final_ms_min': min((p['rend_ms'] for p in words), default=0.0),
        'crossfade_loss_ms': round(sum(p['overlap'] for p in phones) * 1000.0 / sr, 1),
        'worst': sorted(flags, key=lambda p: (len(p['reasons']), -p.get('tail_clip', 0)), reverse=True)[:15],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if json_out:
        json.dump({'summary': summary, 'phones': phones}, open(json_out, 'w'), ensure_ascii=False, indent=1)

if __name__ == '__main__':
    main()
