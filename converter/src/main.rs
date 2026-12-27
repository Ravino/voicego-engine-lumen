//! Optional local importer: a user-supplied legacy single-file voice archive
//! -> open voice pack files (`index.bin` + `corpus.pcm`, 22050 Hz mono i16
//! PCM timeline) plus an optional `features.bin` acoustic cache.
//!
//! Steps:
//!  1. Validate/unpage 16 KiB pages with Adler-32 checksums.
//!  2. Locate the unit/segment lists (VFNTLIST/USELLIST chunks).
//!  3. Recover per-unit phone symbols from SYMB context tuples and the
//!     USELLIST next/prev chains; group 1-2 contiguous units per phone.
//!  4. Decode the speech section into the open PCM corpus: one archive
//!     variant uses 24 kHz mono 20 ms frames decoded through the system Opus
//!     library (libopus) in parallel, dropping the 156-sample decoder
//!     pre-roll per segment; another variant uses the clean-room fixed-frame
//!     adaptive DPCM decoder below (83-byte frames -> 128 samples, no
//!     external library).
//!  5. Emit a symbol-sorted index with context, f0/prosody bytes, duration,
//!     PCM offset and temporal successor link.
//!
//! End users are responsible for having the rights to the archives they
//! convert.  The importer ships no voice data and is never called by the
//! engine at runtime.

use std::env;
use std::ffi::c_int;
use std::fs::{self, File};
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

const MAGIC: &[u8; 8] = b"VGTTSIX1";
const XOR: u8 = 0xA9;
const PRESKIP: usize = 156;
const SAMPLE_RATE: u32 = 22050;

/// Legacy fixed-frame adaptive DPCM decoder (used by one archive variant).
///
/// Each 83-byte frame encodes 128 mono samples: a 3-byte header (state index,
/// little-endian 12-bit predictor) followed by 16 blocks of 8 samples; each
/// block has one sign byte (LSB first) and four bytes carrying eight 4-bit
/// magnitude nibbles (high nibble first). Magnitude levels use the standard
/// IMA step table; the index step table and per-nibble weights are specific
/// to this 5-bit/sample format. Decoding is a clean-room reimplementation
/// from observed container/frame structure and numeric analysis.
const LEGACY_FRAME_BYTES: usize = 83;
const LEGACY_FRAME_SAMPLES: usize = 128;
const LEGACY_STATE_MAX: i32 = 0x58;
/// Standard IMA ADPCM step-size table (ITU G.726/IMA public specification),
/// shared by the legacy fixed-frame format.
const LEGACY_STEP_TABLE: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449,
    494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272,
    2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493,
    10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
];
/// State-index adjustment for magnitude nibbles 0..15.
const LEGACY_INDEX_TABLE: [i32; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 2, 4, 6, 8, 10, 12, 13, 18];

fn legacy_frame_delta(step: i32, mag: u8) -> i32 {
    let s = step;
    if mag & 8 != 0 {
        if mag & 4 != 0 {
            let mut d = (s >> 2) + s * 2;
            if mag & 2 != 0 {
                d += s;
            }
            if mag & 1 != 0 {
                d += s >> 1;
            }
            d
        } else {
            let mut d = (s >> 3) + s;
            if mag & 2 != 0 {
                d += s >> 1;
            }
            if mag & 1 != 0 {
                d += s >> 2;
            }
            d
        }
    } else {
        let mut d = s >> 4;
        if mag & 4 != 0 {
            d += s >> 1;
        }
        if mag & 2 != 0 {
            d += s >> 2;
        }
        if mag & 1 != 0 {
            d += s >> 3;
        }
        d
    }
}

/// Decode one 83-byte legacy frame into 128 samples.
fn legacy_decode_frame(frame: &[u8], out: &mut [i16; LEGACY_FRAME_SAMPLES]) -> Result<(), String> {
    if frame.len() != LEGACY_FRAME_BYTES {
        return Err(format!(
            "legacy frame length {} != {}",
            frame.len(),
            LEGACY_FRAME_BYTES
        ));
    }
    let mut state = i32::from(frame[0] as i8);
    if !(0..=LEGACY_STATE_MAX).contains(&state) {
        state = state.clamp(0, LEGACY_STATE_MAX);
    }
    let mut pred = i32::from(i16::from_le_bytes([frame[1], frame[2]]));
    let mut step = LEGACY_STEP_TABLE[state as usize];
    let mut sign_byte = frame[3];
    let mut pos = 4usize;
    let mut mag_byte = 0u8;
    let mut nibble_in_byte = false;
    for (i, sample) in out.iter_mut().enumerate() {
        if i > 0 && i % 8 == 0 {
            sign_byte = frame[pos];
            pos += 1;
        }
        let mag = if nibble_in_byte {
            nibble_in_byte = false;
            mag_byte & 0x0f
        } else {
            mag_byte = frame[pos];
            pos += 1;
            nibble_in_byte = true;
            (mag_byte >> 4) & 0x0f
        };
        state += LEGACY_INDEX_TABLE[mag as usize];
        if state < 0 {
            state = 0;
        } else if state > LEGACY_STATE_MAX {
            state = LEGACY_STATE_MAX;
        }
        let delta = legacy_frame_delta(step, mag);
        if sign_byte & 1 != 0 {
            pred -= delta;
        } else {
            pred += delta;
        }
        sign_byte >>= 1;
        pred = pred.clamp(-8192, 8191);
        step = LEGACY_STEP_TABLE[state as usize];
        *sample = (pred << 2) as i16;
    }
    debug_assert_eq!(pos, LEGACY_FRAME_BYTES);
    Ok(())
}

/// Decode a contiguous run of legacy frames starting at `first_frame`.
fn legacy_decode_range(spch: &[u8], first_frame: usize, n_frames: usize, out: &mut [i16]) {
    for f in 0..n_frames {
        let off = (first_frame + f) * LEGACY_FRAME_BYTES;
        let mut frame_out = [0i16; LEGACY_FRAME_SAMPLES];
        let _ = legacy_decode_frame(&spch[off..off + LEGACY_FRAME_BYTES], &mut frame_out);
        out[f * LEGACY_FRAME_SAMPLES..(f + 1) * LEGACY_FRAME_SAMPLES].copy_from_slice(&frame_out);
    }
}

#[repr(C)]
struct OpusDecoder {
    _private: [u8; 0],
}
extern "C" {
    fn opus_decoder_create(fs: c_int, channels: c_int, error: *mut c_int) -> *mut OpusDecoder;
    fn opus_decoder_destroy(st: *mut OpusDecoder);
    fn opus_decode(
        st: *mut OpusDecoder,
        data: *const u8,
        len: i32,
        pcm: *mut i16,
        frame_size: i32,
        decode_fec: c_int,
    ) -> c_int;
}

fn adler32(data: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

fn unpage(raw: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
    if raw.len() < 72 {
        return Err("file shorter than package header".into());
    }
    let mut out = Vec::with_capacity(raw.len());
    out.extend_from_slice(&raw[..72]);
    let mut pos = 72usize;
    let mut ok = 0usize;
    let mut bad = 0usize;
    while pos < raw.len() {
        let end = pos + 16384;
        if end + 4 > raw.len() {
            out.extend_from_slice(&raw[pos..]);
            break;
        }
        let page = &raw[pos..end];
        let want = u32::from_le_bytes(raw[end..end + 4].try_into().unwrap());
        if adler32(page) == want {
            ok += 1;
        } else {
            bad += 1;
        }
        out.extend_from_slice(page);
        pos = end + 4;
    }
    Ok((out, ok, bad))
}

#[derive(Clone)]
struct Chunk {
    tag: [u8; 4],
    off: usize,
    len: usize,
}

struct Dct {
    list_id: String,
    chunks: Vec<Chunk>,
}

impl Dct {
    fn tag_name(t: &[u8; 4]) -> String {
        let mut s = String::new();
        for &c in t {
            s.push(c as char);
        }
        s
    }
    fn chunk(&self, tag: &str) -> Option<&Chunk> {
        self.chunks.iter().find(|c| Self::tag_name(&c.tag) == tag)
    }
    fn slice<'a>(&self, data: &'a [u8], tag: &str) -> Option<&'a [u8]> {
        self.chunk(tag).map(|c| &data[c.off..c.off + c.len])
    }
}

fn xor4(b: &[u8]) -> [u8; 4] {
    [b[0] ^ XOR, b[1] ^ XOR, b[2] ^ XOR, b[3] ^ XOR]
}

fn parse_dct(data: &[u8], off: usize) -> Option<Dct> {
    if off + 24 > data.len() {
        return None;
    }
    if &data[off..off + 4] != b"\xfb\xe0\xef\x9d" {
        return None;
    }
    let size = u32::from_le_bytes(data[off + 4..off + 8].try_into().ok()?) as usize;
    if size < 24 || off.checked_add(8)?.checked_add(size)? > data.len() {
        return None;
    }
    let mut id = [0u8; 8];
    for i in 0..8 {
        id[i] = data[off + 8 + i] ^ XOR;
    }
    if !id.iter().all(|&c| c.is_ascii_graphic() || c == b' ') {
        return None;
    }
    let ver = u32::from_le_bytes(data[off + 16..off + 20].try_into().ok()?);
    if !(0x60..=0x80).contains(&ver) {
        return None;
    }
    let q0 = off + 24;
    let end = off + 8 + size;
    let mut p = q0;
    let mut chunks = Vec::new();
    let mut guard = 0usize;
    while p + 8 <= end {
        guard += 1;
        if guard > 100_000 {
            return None;
        }
        let tag = xor4(&data[p..p + 4]);
        if !tag.iter().all(|&c| c.is_ascii_graphic() || c == b' ') {
            return None;
        }
        let len = u32::from_le_bytes(data[p + 4..p + 8].try_into().ok()?) as usize;
        let pe = p.checked_add(8)?.checked_add(len)?;
        if pe > end {
            return None;
        }
        chunks.push(Chunk {
            tag,
            off: p + 8,
            len,
        });
        let rel = pe - q0;
        let np = q0 + ((rel + 3) & !3usize);
        if np <= p {
            break;
        }
        p = np;
    }
    if chunks.is_empty() {
        return None;
    }
    Some(Dct {
        list_id: String::from_utf8_lossy(&id).to_string(),
        chunks,
    })
}

fn find_dcts(data: &[u8]) -> Vec<Dct> {
    let magic = [0xfb, 0xe0, 0xef, 0x9d];
    let mut out = Vec::new();
    let mut i = 0usize;
    let n = data.len();
    while i + 4 <= n {
        if data[i] == magic[0]
            && data[i + 1] == magic[1]
            && data[i + 2] == magic[2]
            && data[i + 3] == magic[3]
        {
            if let Some(d) = parse_dct(data, i) {
                out.push(d);
                i += 24;
                continue;
            }
        }
        i += 1;
    }
    out
}

struct TempGroup {
    sym: u8,
    b0: u8,
    b1: u8,
    inferred: bool,
    l1: u8,
    r1: u8,
    l2: u8,
    r2: u8,
    pcm_start: u32,
    n_samples: u32,
    dur_ticks: u32,
    next_temp: Option<usize>,
    unit_id0: u32,
    unit_count: u32,
}

fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn u32s(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn build_units(data: &[u8], vf: &Dct, us: &Dct) -> Result<(Vec<TempGroup>, usize), String> {
    let vf_unit = vf.slice(data, "UNIT").ok_or("VFNTLIST missing UNIT")?;
    let us_unit = us.slice(data, "UNIT").ok_or("USELLIST missing UNIT")?;
    let preu_b = us.slice(data, "PREU").ok_or("USELLIST missing PREU")?;
    let sym = us.slice(data, "SYMB").ok_or("USELLIST missing SYMB")?;
    let vcat_raw = us.slice(data, "VCAT").ok_or("USELLIST missing VCAT")?;

    let n = vf_unit.len() / 8;
    if us_unit.len() / 8 != n || preu_b.len() / 4 != n || n == 0 {
        return Err(format!(
            "unit table mismatch n_vf={} n_us={} n_preu={}",
            n,
            us_unit.len() / 8,
            preu_b.len() / 4
        ));
    }
    if sym.len() % n != 0 {
        return Err(format!(
            "SYMB len {} not divisible by units {}",
            sym.len(),
            n
        ));
    }
    let rec = sym.len() / n;
    if rec < 7 {
        return Err(format!("SYMB record too small: {}", rec));
    }

    let mut offs = Vec::with_capacity(n);
    let mut durs = Vec::with_capacity(n);
    for i in 0..n {
        let o = read_u32(vf_unit, i * 8) & 0x7fff_ffff;
        let d = read_u32(vf_unit, i * 8 + 4);
        offs.push(o);
        durs.push(d);
    }
    let mut next = Vec::with_capacity(n);
    for i in 0..n {
        next.push(read_u32(us_unit, i * 8));
    }
    let prev = u32s(preu_b);

    // Alphabet from XOR-ed VCAT chunk, ALPH field.
    let vc: Vec<u8> = vcat_raw.iter().map(|&b| b ^ XOR).collect();
    let mut alph = Vec::new();
    let pos = (0..vc.len().saturating_sub(3)).find(|&i| &vc[i..i + 4] == b"ALPH");
    if let Some(pos) = pos {
        let start = pos + 8;
        if start < vc.len() {
            for &b in &vc[start..vc.len().min(start + 128)] {
                if b == 0 {
                    break;
                }
                alph.push(b);
            }
        }
    }
    if alph.is_empty() {
        return Err("could not locate ALPH in VCAT".into());
    }
    let mut in_alph = [false; 256];
    for &b in &alph {
        in_alph[b as usize] = true;
    }

    // Context offset maximizing membership of 4 consecutive SYMB bytes in ALPH.
    let probes = n.min(4000);
    let mut ctx_off = 0usize;
    let mut best = -1i64;
    for off in 0..=rec - 4 {
        let mut cnt = 0i64;
        for k in 0..probes {
            let base = k * rec + off;
            if in_alph[sym[base] as usize]
                && in_alph[sym[base + 1] as usize]
                && in_alph[sym[base + 2] as usize]
                && in_alph[sym[base + 3] as usize]
            {
                cnt += 1;
            }
        }
        if cnt > best {
            best = cnt;
            ctx_off = off;
        }
    }

    let mut visited = vec![false; n];
    let mut groups: Vec<TempGroup> = Vec::with_capacity(n / 2 + 16);
    let mut starts: Vec<usize> = (0..n).filter(|&i| prev[i] == u32::MAX).collect();

    let mut stats_labeled = 0usize;
    let mut stats_unlabeled = 0usize;
    let mut stats_conflict = 0usize;
    let mut stats_skipped = 0usize;
    let mut pending_unlabeled: Vec<usize> = Vec::new();

    let mut process_chain = |chain: Vec<u32>, groups: &mut Vec<TempGroup>| {
        if chain.is_empty() {
            return;
        }
        // Partition chain into runs with equal SYMB bytes[2..rec].
        let key_eq = |a: u32, b: u32| -> bool {
            let sa = &sym[(a as usize) * rec + 2..(a as usize + 1) * rec];
            let sb = &sym[(b as usize) * rec + 2..(b as usize + 1) * rec];
            sa == sb
        };
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut a = 0usize;
        for k in 1..chain.len() {
            if !key_eq(chain[a], chain[k]) {
                runs.push((a, k));
                a = k;
            }
        }
        runs.push((a, chain.len()));
        let m = runs.len();
        let mut raw_temp: Vec<Option<usize>> = vec![None; m];
        let mut labels: Vec<Option<u8>> = vec![None; m];
        let first_uid = |ri: usize| chain[runs[ri].0] as usize;
        for gi in 0..m {
            let u = first_uid(gi);
            let s = &sym[u * rec..(u + 1) * rec];
            let mut seen = [false; 256];
            let mut distinct = 0usize;
            let add = |c: u8, seen: &mut [bool; 256], distinct: &mut usize| {
                if !seen[c as usize] {
                    seen[c as usize] = true;
                    *distinct += 1;
                }
            };
            if gi + 1 < m {
                let s2 = {
                    let u2 = first_uid(gi + 1);
                    &sym[u2 * rec..(u2 + 1) * rec]
                };
                if s2[ctx_off + 2] == s[ctx_off] {
                    add(s2[ctx_off], &mut seen, &mut distinct);
                }
            }
            if gi >= 1 {
                let s0 = {
                    let u0 = first_uid(gi - 1);
                    &sym[u0 * rec..(u0 + 1) * rec]
                };
                if s0[ctx_off + 3] == s[ctx_off + 1] {
                    add(s0[ctx_off + 1], &mut seen, &mut distinct);
                }
            }
            if gi + 2 < m {
                let u2 = first_uid(gi + 2);
                let s2 = &sym[u2 * rec..(u2 + 1) * rec];
                add(s2[ctx_off + 2], &mut seen, &mut distinct);
            }
            if gi >= 2 {
                let u0 = first_uid(gi - 2);
                let s0 = &sym[u0 * rec..(u0 + 1) * rec];
                add(s0[ctx_off + 3], &mut seen, &mut distinct);
            }
            if distinct == 1 {
                let lab = seen.iter().position(|&x| x).unwrap() as u8;
                labels[gi] = Some(lab);
                stats_labeled += 1;
            } else {
                if distinct > 1 {
                    stats_conflict += 1;
                } else {
                    stats_unlabeled += 1;
                }
            }
        }
        for gi in 0..m {
            let (ra, rb) = runs[gi];
            // A one-unit run is a dangling half-phone (chain boundary fragment,
            // common at some chain boundaries): it is not a complete phone and must never be
            // selected as a standalone unit (it produces clipped/stuttering
            // consonants).  Complete phones have two half-units (or more).
            if rb - ra < 2 {
                if labels[gi].is_some() {
                    stats_skipped += 1;
                }
                continue;
            }
            // Keep complete unlabeled groups as placeholders (sym 0); their
            // symbol is inferred below from the fact that unit ids are sorted
            // by symbol and labeled groups bracket every symbol's id range.
            let lab = labels[gi].unwrap_or(0);
            let first = chain[ra] as usize;
            let last = chain[rb - 1] as usize;
            let s = &sym[first * rec..(first + 1) * rec];
            let mut total_dur: u64 = 0;
            let mut b0_sum: u64 = 0;
            let mut b1_sum: u64 = 0;
            let mut b0_cnt: u64 = 0;
            for k in ra..rb {
                let u = chain[k] as usize;
                total_dur += durs[u] as u64;
                let b0 = sym[u * rec];
                let b1 = sym[u * rec + 1];
                if b0 > 0 {
                    b0_sum += b0 as u64;
                    b0_cnt += 1;
                }
                b1_sum += b1 as u64;
            }
            let start_off = offs[first] as u64;
            let start_samp = start_off * 441 / 200;
            let end_samp = (start_off + total_dur) * 441 / 200;
            let n_samples = end_samp.saturating_sub(start_samp);
            let b0 = if b0_cnt > 0 {
                (b0_sum / b0_cnt) as u8
            } else {
                0
            };
            let b1 = (b1_sum / (rb - ra) as u64) as u8;
            let idx = groups.len();
            groups.push(TempGroup {
                sym: lab,
                b0,
                b1,
                inferred: lab == 0,
                l1: s[ctx_off],
                r1: s[ctx_off + 1],
                l2: s[ctx_off + 2],
                r2: s[ctx_off + 3],
                pcm_start: start_samp.min(u32::MAX as u64) as u32,
                n_samples: n_samples.min(u32::MAX as u64) as u32,
                dur_ticks: total_dur.min(u32::MAX as u64) as u32,
                next_temp: None,
                unit_id0: first as u32,
                unit_count: (rb - ra) as u32,
            });
            if lab == 0 {
                pending_unlabeled.push(idx);
            }
            let _ = last;
            raw_temp[gi] = Some(idx);
        }
        for gi in 0..m {
            if let Some(idx) = raw_temp[gi] {
                if gi + 1 < m {
                    if let Some(nx) = raw_temp[gi + 1] {
                        // Preserve the historical labeled-to-labeled successor
                        // links so adding inferred (previously skipped) units
                        // does not perturb existing chain paths; inferred units
                        // still link forward for contiguous synthesis when used.
                        let cur_inferred = labels[gi].is_none();
                        let next_inferred = labels[gi + 1].is_none();
                        if cur_inferred || !next_inferred {
                            groups[idx].next_temp = Some(nx);
                        }
                    }
                }
            }
        }
    };

    for st in starts.drain(..) {
        if visited[st] {
            continue;
        }
        let mut chain = Vec::new();
        let mut u = st as u32;
        while u != u32::MAX && (u as usize) < n && !visited[u as usize] {
            visited[u as usize] = true;
            chain.push(u);
            u = next[u as usize];
        }
        process_chain(chain, &mut groups);
    }
    // Safety: any unvisited units (cycles / odd links) are treated as their own chains.
    for st in 0..n {
        if visited[st] {
            continue;
        }
        let mut chain = Vec::new();
        let mut u = st as u32;
        while u != u32::MAX && (u as usize) < n && !visited[u as usize] {
            visited[u as usize] = true;
            chain.push(u);
            u = next[u as usize];
        }
        process_chain(chain, &mut groups);
    }

    // Unit ids in each half are ordered by phone symbol (verified: labeled
    // symbol id ranges are disjoint and sorted).  Infer skipped complete
    // unlabeled groups from the nearest labeled symbol range by unit id.
    let mut min_id = [u32::MAX; 256];
    let mut max_id = [0u32; 256];
    for g in &groups {
        if g.sym != 0 {
            let s = g.sym as usize;
            min_id[s] = min_id[s].min(g.unit_id0);
            max_id[s] = max_id[s].max(g.unit_id0);
        }
    }
    let mut stats_inferred = 0usize;
    let mut unresolved = 0usize;
    for idx in pending_unlabeled {
        let uid = groups[idx].unit_id0;
        let mut best_sym = 0u8;
        let mut best_dist = u64::MAX;
        for s in 1..=255usize {
            if min_id[s] > max_id[s] {
                continue;
            }
            let d = if uid < min_id[s] {
                (min_id[s] - uid) as u64
            } else if uid > max_id[s] {
                (uid - max_id[s]) as u64
            } else {
                0
            };
            if d < best_dist || (d == best_dist && best_sym == 0) {
                best_dist = d;
                best_sym = s as u8;
            }
        }
        if best_sym != 0 {
            groups[idx].sym = best_sym;
            stats_inferred += 1;
        } else {
            unresolved += 1;
        }
    }
    if unresolved > 0 {
        // Defensive cleanup: drop unresolved placeholders and break links to them.
        let old = std::mem::take(&mut groups);
        let mut map = vec![usize::MAX; old.len()];
        let mut new_groups = Vec::with_capacity(old.len());
        for (i, g) in old.into_iter().enumerate() {
            if g.sym != 0 {
                map[i] = new_groups.len();
                new_groups.push(g);
            }
        }
        for g in &mut new_groups {
            if let Some(nx) = g.next_temp {
                g.next_temp = if map[nx] != usize::MAX {
                    Some(map[nx])
                } else {
                    None
                };
            }
        }
        groups = new_groups;
    }
    eprintln!(
        "units={} rec={} ctx_off={} alph={} groups_labeled={} conflicts={} unlabeled={} inferred={} unresolved={} skipped_single={}",
        n,
        rec,
        ctx_off,
        String::from_utf8_lossy(&alph),
        stats_labeled,
        stats_conflict,
        stats_unlabeled,
        stats_inferred,
        unresolved,
        stats_skipped
    );
    let _ = (&offs, &durs, &next, &prev);
    Ok((groups, n))
}

fn write_index(
    path: &PathBuf,
    voice_kind: u32,
    nsamples: u64,
    groups: &mut Vec<TempGroup>,
) -> Result<(usize, Vec<usize>), String> {
    // Sort by symbol, then by PCM start for locality.
    let mut order: Vec<usize> = (0..groups.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        (groups[a].sym, groups[a].pcm_start).cmp(&(groups[b].sym, groups[b].pcm_start))
    });
    let mut remap = vec![u32::MAX; groups.len()];
    for (new_i, &old_i) in order.iter().enumerate() {
        remap[old_i] = new_i as u32;
    }
    let n_groups = groups.len();
    let mut counts = [0u32; 256];
    let mut buf = Vec::with_capacity(40 + 1024 + n_groups * 32);
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    buf.extend_from_slice(&voice_kind.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&nsamples.to_le_bytes());
    buf.extend_from_slice(&(n_groups as u64).to_le_bytes());
    let counts_pos = buf.len();
    buf.resize(counts_pos + 256 * 4, 0);
    for &old_i in &order {
        let g = &groups[old_i];
        counts[g.sym as usize] += 1;
        let next_group = g.next_temp.map(|t| remap[t]).unwrap_or(u32::MAX);
        let mut flags = 0u8;
        if g.b0 > 0 {
            flags |= 1;
        }
        if next_group != u32::MAX {
            flags |= 2;
        }
        if g.unit_count >= 2 {
            flags |= 4;
        }
        if g.inferred {
            flags |= 8;
        }
        buf.push(g.sym);
        buf.push(g.b0);
        buf.push(g.b1);
        buf.push(flags);
        buf.push(g.l1);
        buf.push(g.r1);
        buf.push(g.l2);
        buf.push(g.r2);
        buf.extend_from_slice(&g.pcm_start.to_le_bytes());
        buf.extend_from_slice(&g.n_samples.to_le_bytes());
        buf.extend_from_slice(&g.dur_ticks.to_le_bytes());
        buf.extend_from_slice(&next_group.to_le_bytes());
        buf.extend_from_slice(&g.unit_id0.to_le_bytes());
        buf.extend_from_slice(&g.unit_count.to_le_bytes());
    }
    for s in 0..256 {
        buf[counts_pos + s * 4..counts_pos + s * 4 + 4].copy_from_slice(&counts[s].to_le_bytes());
    }
    let mut f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    f.write_all(&buf).map_err(|e| format!("write index: {e}"))?;
    Ok((n_groups, order))
}

/// Per-record acoustic feature cache (`features.bin`, `VGTTSF01`).
/// 8 f32 features per index record (same symbol-sorted order as `index.bin`):
/// log RMS, zero-crossing rate, first-difference energy ratio, <400 Hz energy
/// share, 400-2500 Hz energy share, crest factor, onset slope, second-
/// difference energy ratio.  Used by the selector for acoustic continuity.
const FEAT_DIM: usize = 8;
const FEAT_MAGIC: &[u8; 8] = b"VGTTSF01";

fn slice_features(samples: &[i16]) -> [f32; FEAT_DIM] {
    let n = samples.len();
    if n == 0 {
        return [0.0; FEAT_DIM];
    }
    let mut sum2 = 0.0f64;
    let mut diff2 = 0.0f64;
    let mut diff22 = 0.0f64;
    let mut zc = 0u64;
    let mut peak = 0.0f64;
    let mut low = 0.0f64;
    let mut mid = 0.0f64;
    let mut y_slow = 0.0f64;
    let mut y_mid = 0.0f64;
    let a_slow = 1.0 - (-2.0 * std::f64::consts::PI * 400.0 / SAMPLE_RATE as f64).exp();
    let a_mid = 1.0 - (-2.0 * std::f64::consts::PI * 2500.0 / SAMPLE_RATE as f64).exp();
    let mut prev = 0.0f64;
    let mut prev2 = 0.0f64;
    let q = (n / 4).max(1);
    let mut e_head = 0.0f64;
    let mut e_tail = 0.0f64;
    for (i, &s) in samples.iter().enumerate() {
        let x = s as f64 / 32768.0;
        sum2 += x * x;
        peak = peak.max(x.abs());
        if i > 0 && ((x >= 0.0) != (prev >= 0.0)) {
            zc += 1;
        }
        let d = x - prev;
        diff2 += d * d;
        let d2 = x - 2.0 * prev + prev2;
        diff22 += d2 * d2;
        y_slow += a_slow * (x - y_slow);
        y_mid += a_mid * (x - y_mid);
        low += y_slow * y_slow;
        mid += (y_mid - y_slow) * (y_mid - y_slow);
        if i < q {
            e_head += x * x;
        }
        if i >= n - q {
            e_tail += x * x;
        }
        prev2 = prev;
        prev = x;
    }
    let e = sum2 / n as f64 + 1e-12;
    let rms = e.sqrt();
    let onset_ratio = ((e_head / q as f64 + 1e-9) / (e_tail / q as f64 + 1e-9))
        .ln()
        .clamp(-4.0, 4.0);
    [
        (rms as f32).ln().clamp(-10.0, 2.0),
        (zc as f64 / n as f64) as f32,
        (diff2 / n as f64 / e).min(20.0) as f32,
        (low / n as f64 / e).min(1.5) as f32,
        (mid / n as f64 / e).min(1.5) as f32,
        (peak / (rms + 1e-9)).min(12.0) as f32,
        onset_ratio as f32,
        (diff22 / n as f64 / e).min(80.0) as f32,
    ]
}

fn write_features(
    path: &PathBuf,
    corpus_path: &PathBuf,
    groups: &[TempGroup],
    order: &[usize],
    threads: usize,
) -> Result<(), String> {
    let n = order.len();
    let mut out = Vec::with_capacity(24 + n * FEAT_DIM * 4);
    out.extend_from_slice(FEAT_MAGIC);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(n as u64).to_le_bytes());
    out.extend_from_slice(&(FEAT_DIM as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    let mut feats = vec![0f32; n * FEAT_DIM];
    let nthreads = threads.max(1).min(n.max(1));
    let per = (n + nthreads - 1) / nthreads;
    let errs = std::sync::Mutex::new(Vec::<String>::new());
    std::thread::scope(|scope| {
        for (wi, feat_slice) in feats.chunks_mut(per * FEAT_DIM).enumerate() {
            let start = wi * per;
            let count = feat_slice.len() / FEAT_DIM;
            let cpath = corpus_path.clone();
            let errs = &errs;
            scope.spawn(move || {
                let f = match File::open(&cpath) {
                    Ok(f) => f,
                    Err(e) => {
                        errs.lock().unwrap().push(e.to_string());
                        return;
                    }
                };
                let mut buf: Vec<i16> = Vec::new();
                let mut bytes: Vec<u8> = Vec::new();
                for k in 0..count {
                    let g = &groups[order[start + k]];
                    let ns = g.n_samples as usize;
                    bytes.resize(ns * 2, 0);
                    if let Err(e) = f.read_exact_at(&mut bytes, g.pcm_start as u64 * 2) {
                        errs.lock().unwrap().push(e.to_string());
                        return;
                    }
                    buf.resize(ns, 0);
                    for (i, ch) in bytes.chunks_exact(2).enumerate() {
                        buf[i] = i16::from_le_bytes([ch[0], ch[1]]);
                    }
                    let ft = slice_features(&buf);
                    feat_slice[k * FEAT_DIM..(k + 1) * FEAT_DIM].copy_from_slice(&ft);
                }
            });
        }
    });
    if let Some(e) = errs.lock().unwrap().first() {
        return Err(format!("features: {e}"));
    }
    // Preserve the legacy effective feature layout for labeled records: the
    // reader takes record i's first component from the stored f7 of the
    // previous sorted record.  Inferred records (flag bit 3) inherit the
    // previous labeled record's f7 so inserting them does not perturb any
    // existing record's effective feature vector.
    let mut last_labeled_f7 = 0.0f32;
    for k in 0..n {
        let inferred = groups[order[k]].inferred;
        if inferred {
            feats[k * FEAT_DIM + 7] = last_labeled_f7;
        } else {
            last_labeled_f7 = feats[k * FEAT_DIM + 7];
        }
    }
    for v in &feats {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let mut f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    f.write_all(&out)
        .map_err(|e| format!("write features: {e}"))?;
    Ok(())
}

struct SegTable {
    t0: Vec<u32>,
    t1: Vec<u32>,
    frames: Vec<u32>,
}

fn parse_segments(codr: &[u8], spch_len: usize) -> Result<SegTable, String> {
    if codr.len() < 0x24 {
        return Err("CODR too short".into());
    }
    let n = read_u32(codr, 0x20) as usize;
    if n == 0 || codr.len() < 0x24 + n * 8 {
        return Err(format!("bad CODR segment count {} / len {}", n, codr.len()));
    }
    let mut t0 = Vec::with_capacity(n + 1);
    let mut t1 = Vec::with_capacity(n + 1);
    for i in 0..n {
        t0.push(read_u32(codr, 0x24 + i * 8));
        t1.push(read_u32(codr, 0x24 + i * 8 + 4));
    }
    t0.push(spch_len as u32);
    t1.push(spch_len as u32);
    // Validate monotonic T0 and T1.
    for i in 1..n {
        if t0[i] < t0[i - 1] {
            return Err(format!("CODR T0 not sorted at {}", i));
        }
        if t1[i] < t1[i - 1] {
            return Err(format!("CODR T1 not sorted at {}", i));
        }
    }
    t1[n] = spch_len as u32;
    Ok(SegTable {
        t0,
        t1,
        frames: vec![0; n],
    })
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: lumen-convert <archive> <outdir> [--voice yar|kira|mila] [--threads N] [--index-only]");
        std::process::exit(2);
    }
    let dat_path = PathBuf::from(&args[1]);
    let outdir = PathBuf::from(&args[2]);
    let mut voice_kind = 0u32;
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8);
    let mut index_only = false;
    let mut i = 3usize;
    while i < args.len() {
        match args[i].as_str() {
            "--voice" => {
                i += 1;
                voice_kind = match args.get(i).map(|s| s.as_str()) {
                    Some("yar") => 0,
                    Some("kira") => 1,
                    Some("mila") => 2,
                    _ => {
                        eprintln!("unknown voice (use yar|kira|mila)");
                        std::process::exit(2);
                    }
                };
            }
            "--threads" => {
                i += 1;
                threads = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(4).max(1);
            }
            "--index-only" => index_only = true,
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    fs::create_dir_all(&outdir).expect("create outdir");

    let t_start = std::time::Instant::now();
    let raw = fs::read(&dat_path).unwrap_or_else(|e| {
        eprintln!("read {}: {e}", dat_path.display());
        std::process::exit(1);
    });
    let (data, ok_pages, bad_pages) = unpage(&raw).expect("unpage");
    drop(raw);
    eprintln!(
        "unpage: logical={} pages ok={} bad={} ({:.2}s)",
        data.len(),
        ok_pages,
        bad_pages,
        t_start.elapsed().as_secs_f64()
    );
    if bad_pages > 0 {
        eprintln!("warning: {} bad checksum pages", bad_pages);
    }

    let t_dct = std::time::Instant::now();
    let dcts = find_dcts(&data);
    let mut vf_i: Option<usize> = None;
    let mut us_i: Option<usize> = None;
    let mut vf_best = 0usize;
    let mut us_best = 0usize;
    for (idx, d) in dcts.iter().enumerate() {
        if d.list_id == "VFNTLIST" {
            if let (Some(sp), Some(_), Some(_)) =
                (d.chunk("SPCH"), d.chunk("CODR"), d.chunk("UNIT"))
            {
                let sz = sp.len;
                if sz > vf_best {
                    vf_best = sz;
                    vf_i = Some(idx);
                }
            }
        } else if d.list_id == "USELLIST" {
            if let (Some(sy), Some(_), Some(_), Some(_)) = (
                d.chunk("SYMB"),
                d.chunk("UNIT"),
                d.chunk("PREU"),
                d.chunk("VCAT"),
            ) {
                if sy.len > us_best {
                    us_best = sy.len;
                    us_i = Some(idx);
                }
            }
        }
    }
    let (vf_idx, us_idx) = match (vf_i, us_i) {
        (Some(a), Some(b)) => (a, b),
        _ => {
            eprintln!("could not locate VFNTLIST/USELLIST");
            std::process::exit(1);
        }
    };
    let vf = &dcts[vf_idx];
    let us = &dcts[us_idx];
    eprintln!(
        "dcts found={} VFNTLIST chunks={} USELLIST chunks={} ({:.2}s)",
        dcts.len(),
        vf.chunks.len(),
        us.chunks.len(),
        t_dct.elapsed().as_secs_f64()
    );
    let (mut groups, _n_units) = match build_units(&data, vf, us) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("build_units: {e}");
            std::process::exit(1);
        }
    };
    let spch = vf
        .slice(&data, "SPCH")
        .ok_or_else(|| "missing SPCH")
        .unwrap();
    let codr = vf
        .slice(&data, "CODR")
        .ok_or_else(|| "missing CODR")
        .unwrap();
    let is_legacy = codr.len() == 4 && !spch.is_empty() && spch.len() % LEGACY_FRAME_BYTES == 0;
    let n_legacy_frames = if is_legacy {
        spch.len() / LEGACY_FRAME_BYTES
    } else {
        0
    };
    if is_legacy {
        eprintln!(
            "codec: legacy fixed-frame frames={} samples={} ({:.2}s)",
            n_legacy_frames,
            n_legacy_frames * LEGACY_FRAME_SAMPLES,
            (n_legacy_frames * LEGACY_FRAME_SAMPLES) as f64 / SAMPLE_RATE as f64
        );
    }
    let mut seg = if is_legacy {
        SegTable {
            t0: Vec::new(),
            t1: Vec::new(),
            frames: Vec::new(),
        }
    } else {
        match parse_segments(codr, spch.len()) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("CODR: {e}");
                std::process::exit(1);
            }
        }
    };
    let nseg = seg.t0.len().saturating_sub(1);
    let mut nsamples: u64 = (n_legacy_frames * LEGACY_FRAME_SAMPLES) as u64;
    for si in 0..nseg {
        let mut p = seg.t1[si] as usize;
        let end = seg.t1[si + 1] as usize;
        let mut cnt = 0u32;
        while p < end {
            if p + 2 > end {
                eprintln!("SPCH truncated header seg {si} at {p}");
                std::process::exit(1);
            }
            let l = u16::from_le_bytes([spch[p], spch[p + 1]]) as usize;
            if l == 0 || l > 0x2d00 || p + 2 + l > end {
                eprintln!("SPCH bad packet seg {si} p={p} len={l} end={end}");
                std::process::exit(1);
            }
            p += 2 + l;
            cnt += 1;
        }
        seg.frames[si] = cnt;
        let seg_samples = (cnt as u64) * 480;
        let end_samp = seg.t0[si] as u64 + seg_samples.saturating_sub(PRESKIP as u64);
        if end_samp > nsamples {
            nsamples = end_samp;
        }
    }
    // Extend the corpus so every unit slice is fully addressable.
    let mut max_unit_end = 0u64;
    for g in &groups {
        let e = g.pcm_start as u64 + g.n_samples as u64;
        if e > max_unit_end {
            max_unit_end = e;
        }
    }
    if max_unit_end + 256 > nsamples {
        nsamples = max_unit_end + 256;
    }
    let index_path = outdir.join("index.bin");
    let (n_groups, index_order) = match write_index(&index_path, voice_kind, nsamples, &mut groups)
    {
        Ok(n) => n,
        Err(e) => {
            eprintln!("write_index: {e}");
            std::process::exit(1);
        }
    };
    eprintln!(
        "index: groups={} nsamples={} ({} s @ {} Hz) file={} ({:.2}s)",
        n_groups,
        nsamples,
        nsamples as f64 / SAMPLE_RATE as f64,
        SAMPLE_RATE,
        index_path.display(),
        t_start.elapsed().as_secs_f64()
    );

    if !index_only {
        let corpus_path = outdir.join("corpus.pcm");
        let corpus = File::create(&corpus_path).unwrap_or_else(|e| {
            eprintln!("create {}: {e}", corpus_path.display());
            std::process::exit(1);
        });
        corpus.set_len(nsamples * 2).expect("set_len corpus");
        if is_legacy {
            let t_dec = std::time::Instant::now();
            let counter = AtomicUsize::new(0);
            let chunk_frames = 4096usize;
            let n_chunks = (n_legacy_frames + chunk_frames - 1) / chunk_frames;
            let spch_ref: &[u8] = spch;
            let corpus_ref = &corpus;
            let mut worker_results: Vec<Result<(), String>> = Vec::new();
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for _w in 0..threads {
                    let counter = &counter;
                    let spch = spch_ref;
                    let corpus = corpus_ref;
                    handles.push(scope.spawn(move || -> Result<(), String> {
                        loop {
                            let ci = counter.fetch_add(1, Ordering::Relaxed);
                            if ci >= n_chunks {
                                break;
                            }
                            let first = ci * chunk_frames;
                            let nf = chunk_frames.min(n_legacy_frames - first);
                            let mut pcm = vec![0i16; nf * LEGACY_FRAME_SAMPLES];
                            legacy_decode_range(spch, first, nf, &mut pcm);
                            let mut byte_off = (first as u64) * (LEGACY_FRAME_SAMPLES as u64) * 2;
                            let mut data_bytes: &[u8] = unsafe {
                                std::slice::from_raw_parts(pcm.as_ptr() as *const u8, pcm.len() * 2)
                            };
                            while !data_bytes.is_empty() {
                                let w = corpus
                                    .write_at(data_bytes, byte_off)
                                    .map_err(|e| format!("write legacy chunk {ci}: {e}"))?;
                                if w == 0 {
                                    return Err("short corpus write".into());
                                }
                                data_bytes = &data_bytes[w..];
                                byte_off += w as u64;
                            }
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(r) => worker_results.push(r),
                        Err(_) => worker_results.push(Err("worker panic".into())),
                    }
                }
            });
            if let Some(Err(e)) = worker_results.into_iter().find(|r| r.is_err()) {
                eprintln!("decode error: {e}");
                std::process::exit(1);
            }
            corpus.sync_all().ok();
            eprintln!(
                "corpus: {} bytes ({:.2} s) in {:.2}s threads={} ({:.1}x realtime) codec=legacy",
                nsamples * 2,
                nsamples as f64 / SAMPLE_RATE as f64,
                t_dec.elapsed().as_secs_f64(),
                threads,
                (nsamples as f64 / SAMPLE_RATE as f64) / t_dec.elapsed().as_secs_f64().max(1e-9)
            );
        } else {
            let counter = AtomicUsize::new(0);
            let t_dec = std::time::Instant::now();
            let t0 = &seg.t0;
            let t1 = &seg.t1;
            let frames = &seg.frames;
            let spch_ref: &[u8] = spch;
            let corpus_ref = &corpus;
            let mut worker_results: Vec<Result<(), String>> = Vec::new();
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for _w in 0..threads {
                    let counter = &counter;
                    let t0 = t0;
                    let t1 = t1;
                    let frames = frames;
                    let spch = spch_ref;
                    let corpus = corpus_ref;
                    handles.push(scope.spawn(move || -> Result<(), String> {
                        loop {
                            let si = counter.fetch_add(1, Ordering::Relaxed);
                            if si >= nseg {
                                break;
                            }
                            let nf = frames[si] as usize;
                            let mut err = 0i32;
                            let dec = unsafe { opus_decoder_create(24000, 1, &mut err) };
                            if dec.is_null() || err != 0 {
                                return Err(format!("opus_decoder_create failed err={err}"));
                            }
                            let mut pcm = vec![0i16; nf * 480];
                            let mut p = t1[si] as usize;
                            let end = t1[si + 1] as usize;
                            let mut ok = true;
                            for f in 0..nf {
                                if p + 2 > end {
                                    ok = false;
                                    break;
                                }
                                let l = u16::from_le_bytes([spch[p], spch[p + 1]]) as usize;
                                p += 2;
                                if l == 0 || p + l > end {
                                    ok = false;
                                    break;
                                }
                                let n = unsafe {
                                    opus_decode(
                                        dec,
                                        spch[p..].as_ptr(),
                                        l as i32,
                                        pcm.as_mut_ptr().add(f * 480),
                                        480,
                                        0,
                                    )
                                };
                                if n != 480 {
                                    ok = false;
                                    break;
                                }
                                p += l;
                            }
                            unsafe { opus_decoder_destroy(dec) };
                            if !ok || p != end {
                                return Err(format!(
                                    "decode seg {si} failed p={} end={} nf={}",
                                    p, end, nf
                                ));
                            }
                            let total = nf * 480;
                            let start = PRESKIP.min(total);
                            let slice = &pcm[start..];
                            let mut byte_off = (t0[si] as u64) * 2;
                            let mut data_bytes: &[u8] = unsafe {
                                std::slice::from_raw_parts(
                                    slice.as_ptr() as *const u8,
                                    slice.len() * 2,
                                )
                            };
                            while !data_bytes.is_empty() {
                                let w = corpus
                                    .write_at(data_bytes, byte_off)
                                    .map_err(|e| format!("write corpus seg {si}: {e}"))?;
                                if w == 0 {
                                    return Err("short corpus write".into());
                                }
                                data_bytes = &data_bytes[w..];
                                byte_off += w as u64;
                            }
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(r) => worker_results.push(r),
                        Err(_) => worker_results.push(Err("worker panic".into())),
                    }
                }
            });
            if let Some(Err(e)) = worker_results.into_iter().find(|r| r.is_err()) {
                eprintln!("decode error: {e}");
                std::process::exit(1);
            }
            corpus.sync_all().ok();
            eprintln!(
                "corpus: {} bytes ({:.2} s) in {:.2}s threads={} ({:.1}x realtime)",
                nsamples * 2,
                nsamples as f64 / SAMPLE_RATE as f64,
                t_dec.elapsed().as_secs_f64(),
                threads,
                (nsamples as f64 / SAMPLE_RATE as f64) / t_dec.elapsed().as_secs_f64().max(1e-9)
            );
        }
    }
    if !index_only {
        let features_path = outdir.join("features.bin");
        let corpus_path = outdir.join("corpus.pcm");
        let tf = std::time::Instant::now();
        if let Err(e) = write_features(&features_path, &corpus_path, &groups, &index_order, threads)
        {
            eprintln!("features error: {e}");
            std::process::exit(1);
        }
        eprintln!(
            "features: {} records x {} f32 ({:.2}s) file={}",
            n_groups,
            FEAT_DIM,
            tf.elapsed().as_secs_f64(),
            features_path.display()
        );
    }
    eprintln!("total {:.2}s", t_start.elapsed().as_secs_f64());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adler32_known_vector() {
        // Adler-32("Wikipedia") = 0x11E60398
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
        assert_eq!(adler32(b""), 1);
    }

    #[test]
    fn unpage_roundtrip_with_pages_and_tail() {
        let mut raw = vec![0x5au8; 72];
        // one full page + checksum, then a partial tail page
        let page: Vec<u8> = (0..16384).map(|i| (i * 7 + 3) as u8).collect();
        let cks = adler32(&page);
        raw.extend_from_slice(&page);
        raw.extend_from_slice(&cks.to_le_bytes());
        let tail = [1u8, 2, 3, 4, 5];
        raw.extend_from_slice(&tail);
        let (logical, ok, bad) = unpage(&raw).unwrap();
        assert_eq!(ok, 1);
        assert_eq!(bad, 0);
        assert_eq!(logical.len(), 72 + 16384 + 5);
        assert_eq!(&logical[..72], &[0x5a; 72]);
        assert_eq!(&logical[72..72 + 16384], &page[..]);
        assert_eq!(&logical[72 + 16384..], &tail);
    }

    #[test]
    fn parse_synthetic_dct_chunks() {
        // Build a tiny synthetic DCT: magic, size, XOR list id, ver 0x70,
        // INFO, two chunks (A padded, B).
        let mut d = Vec::new();
        d.extend_from_slice(b"\xfb\xe0\xef\x9d");
        d.extend_from_slice(&0u32.to_le_bytes()); // size placeholder
        let mut id = [0u8; 8];
        for (i, b) in b"TESTLIST".iter().enumerate() {
            id[i] = b ^ XOR;
        }
        d.extend_from_slice(&id);
        d.extend_from_slice(&0x70u32.to_le_bytes());
        d.extend_from_slice(&[b'I' ^ XOR, b'N' ^ XOR, b'F' ^ XOR, b'O' ^ XOR]);
        let mut tail = Vec::new();
        // chunk "AAAA" len 1 payload [9], padded to 4
        tail.extend_from_slice(&[b'A' ^ XOR; 4]);
        tail.extend_from_slice(&1u32.to_le_bytes());
        tail.push(9);
        tail.extend_from_slice(&[0, 0, 0]);
        // chunk "BBBB" len 3 payload [1,2,3], padded 1
        tail.extend_from_slice(&[b'B' ^ XOR; 4]);
        tail.extend_from_slice(&3u32.to_le_bytes());
        tail.extend_from_slice(&[1, 2, 3, 0]);
        let size = 16 + tail.len();
        d.extend_from_slice(&tail);
        d[4..8].copy_from_slice(&(size as u32).to_le_bytes());
        let dct = parse_dct(&d, 0).expect("parse synthetic dct");
        assert_eq!(dct.list_id, "TESTLIST");
        assert_eq!(dct.chunks.len(), 2);
        assert_eq!(Dct::tag_name(&dct.chunks[0].tag), "AAAA");
        assert_eq!(dct.slice(&d, "AAAA"), Some(&[9u8][..]));
        assert_eq!(dct.slice(&d, "BBBB"), Some(&[1u8, 2, 3][..]));
        let found = find_dcts(&d);
        assert_eq!(found.len(), 1);
    }

    #[test]
    fn legacy_synthetic_frame_decode() {
        // State 0, predictor -4 (little-endian 0xfc 0xff), all signs negative
        // (0xff), all magnitudes nibble 4 (0x44): each sample subtracts
        // step/2 = 3 from the predictor; predictor -> -7, -10, ... and the
        // output is predictor << 2.
        let mut frame = vec![0u8; LEGACY_FRAME_BYTES];
        frame[0] = 0;
        frame[1] = 0xfc;
        frame[2] = 0xff;
        for block in 0..16 {
            frame[3 + block * 5] = 0xff;
            for k in 1..5 {
                frame[3 + block * 5 + k] = 0x44;
            }
        }
        let mut out = [0i16; LEGACY_FRAME_SAMPLES];
        legacy_decode_frame(&frame, &mut out).unwrap();
        assert_eq!(&out[..4], &[-28, -40, -52, -64]);
        assert_eq!(out[127], ((-4 - 3 * 128i32) << 2) as i16);
        assert!(legacy_decode_frame(&frame[..82], &mut out).is_err());
        // Positive sign bits add the delta instead.
        for block in 0..16 {
            frame[3 + block * 5] = 0x00;
        }
        legacy_decode_frame(&frame, &mut out).unwrap();
        assert_eq!(&out[..4], &[-4, 8, 20, 32]);
    }

    #[test]
    fn legacy_decode_range_two_frames() {
        let mut spch = vec![0u8; LEGACY_FRAME_BYTES * 2];
        for f in 0..2 {
            let fr = &mut spch[f * LEGACY_FRAME_BYTES..(f + 1) * LEGACY_FRAME_BYTES];
            fr[0] = 32;
            fr[1] = 0x10;
            fr[2] = 0x00;
            for block in 0..16 {
                fr[3 + block * 5] = 0x00;
                for k in 1..5 {
                    fr[3 + block * 5 + k] = 0x80;
                }
            }
        }
        let mut pcm = vec![0i16; LEGACY_FRAME_SAMPLES * 2];
        legacy_decode_range(&spch, 0, 2, &mut pcm);
        assert_eq!(
            pcm[..2],
            pcm[LEGACY_FRAME_SAMPLES..LEGACY_FRAME_SAMPLES + 2]
        );
        assert!(pcm[0] != 0);
    }

    #[test]
    fn slice_features_basic_sanity() {
        let silence = vec![0i16; 1000];
        let f = slice_features(&silence);
        assert!(f[0] < -5.0);
        let mut tone = Vec::new();
        for i in 0..1000 {
            let v = (2.0 * std::f32::consts::PI * 200.0 * i as f32 / 22050.0).sin();
            tone.push((v * 8000.0) as i16);
        }
        let ft = slice_features(&tone);
        assert!(ft[0] > -3.0 && ft[0] < 0.0);
        assert!(
            ft[3] > 0.5,
            "low band should dominate a 200 Hz tone: {:?}",
            ft
        );
        assert!(ft[2] < 1.0);
    }
}
