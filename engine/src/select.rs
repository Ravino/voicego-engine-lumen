//! Unit selection: context/duration/pitch unary costs + Viterbi beam with
//! source-chain continuation bonus (next_group links recovered from the
//! USELLIST chain).  Unary candidate scoring runs in parallel across phones.

use crate::frontend::Utterance;
use crate::voice::{SymStat, Voice, VoiceKind};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

#[derive(Clone, Debug)]
pub struct SelectOptions {
    pub beam_width: usize,
    pub top_k: usize,
    pub threads: usize,
    pub chain_lookahead: usize,
    pub duration_scale: f32,
    pub chain_bonus: f32,
    pub lookahead_bonus: f32,
    /// Cost per b0 byte of F0-target mismatch.  b0 is a coarse log-F0 code
    /// (~1.5 b0 units per semitone in the shipped voices).
    pub b0_weight: f32,
    /// b0 units per semitone for converting prosody target offsets.
    pub b0_per_semitone: f32,
    /// Constant b0 offset added to the modal voice baseline (neutral pitch
    /// sits about one b0 step above the corpus mode).
    pub b0_offset: f32,
    /// Viterbi transition penalty per b0 unit of adjacent-unit pitch jump.
    pub pitch_join_weight: f32,
    /// Acoustic-feature continuity penalty between adjacent selected units
    /// (uses the optional `features.bin` cache; 0 disables).
    pub feature_join_weight: f32,
    /// Multiplier on the frontend F0 contour when computing selection targets.
    pub prosody_amount: f32,
    /// Deterministic per-phone micro-pitch variation (semitones scale).
    pub micro_jitter: f32,
}

impl Default for SelectOptions {
    fn default() -> Self {
        Self {
            beam_width: 32,
            top_k: 160,
            threads: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(8),
            chain_lookahead: 8,
            duration_scale: 1.15,
            chain_bonus: 10.0,
            lookahead_bonus: 0.5,
            b0_weight: 0.5,
            b0_per_semitone: 3.0,
            b0_offset: 1.0,
            pitch_join_weight: 0.2,
            feature_join_weight: 1.5,
            prosody_amount: 1.0,
            micro_jitter: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct BeamState {
    rec: usize,
    prev: usize,
    cost: f32,
}

fn target_context(utt: &Utterance, i: usize) -> (u8, u8, u8, u8) {
    let n = utt.syms.len();
    if n == 0 || i >= n {
        return (b'#', b'#', b'#', b'#');
    }
    let syms = &utt.syms;
    // The pack's context labels are a phone stream with a single `#` silence
    // marker inserted at pauses/phrase edges; word boundaries are NOT marked
    // with `#` (adjacent phones across words keep their true coarticulation
    // context).  Treating every space as `#` forced citation-form boundary
    // units and made multi-word phrases sound choppy/chunky.
    let pause_after = |k: usize| -> bool { utt.pause_after.get(k).copied().unwrap_or(0) >= 60 };
    let before = i == 0 || pause_after(i - 1);
    let after = i + 1 >= n || pause_after(i);
    let l1 = if before { b'#' } else { syms[i - 1] };
    let r1 = if after { b'#' } else { syms[i + 1] };
    let l2 = if i == 0 {
        b'#'
    } else if i == 1 {
        if pause_after(0) {
            syms[0]
        } else {
            b'#'
        }
    } else if pause_after(i - 1) {
        syms[i - 1]
    } else if pause_after(i - 2) {
        b'#'
    } else {
        syms[i - 2]
    };
    let r2 = if i + 1 >= n {
        b'#'
    } else if i + 2 >= n {
        if pause_after(i) {
            syms[i + 1]
        } else {
            b'#'
        }
    } else if pause_after(i) {
        syms[i + 1]
    } else if pause_after(i + 1) {
        b'#'
    } else {
        syms[i + 2]
    };
    (l1, r1, l2, r2)
}

fn fallback_duration_ticks(sym: u8) -> f32 {
    match sym as char {
        'a' | 'o' | 'u' | 'y' | 'i' | 'e' | 'A' | 'O' | 'U' | 'E' => 1050.0,
        '@' | '^' | '$' | 'I' | 'J' | 'Y' | '4' | '9' | 'q' => 650.0,
        'j' => 750.0,
        's' | 'C' | 'z' | 'w' | 'Z' | 'S' => 950.0,
        't' | 'T' | 'd' | 'D' | 'k' | 'K' | 'g' | 'G' => 850.0,
        'p' | 'P' | 'b' | 'B' | 'f' | 'F' | 'v' | 'V' | 'x' | 'X' | 'c' | 'Q' | 'W' | 'h' | '?' => {
            650.0
        }
        'm' | 'M' | 'n' | 'N' | 'l' | 'L' | 'r' | 'R' => 700.0,
        _ => 750.0,
    }
}

fn target_duration_ticks(sym: u8, stress: bool, st: &SymStat, lengthen: f32) -> f32 {
    let base = if st.median_dur_ticks > 1.0 {
        st.median_dur_ticks
    } else if st.mean_dur_ticks > 1.0 {
        st.mean_dur_ticks
    } else {
        fallback_duration_ticks(sym)
    };
    let mut target = base;
    if stress
        && matches!(
            sym as char,
            'a' | 'o' | 'u' | 'y' | 'i' | 'e' | 'A' | 'O' | 'U' | 'E'
        )
    {
        target *= 1.18;
    }
    target * lengthen.max(0.85)
}

#[inline]
fn selection_f0_st(i: usize, f0_st: f32, prosody_amount: f32, micro_jitter: f32) -> f32 {
    // Cap the selection-time b0 chase for terminal question rises: the full
    // rise is applied by the PSOLA contour stage, and letting selection chase
    // 8-13 semitones picks isolated high-b0 corpus units that cause abrupt
    // jumps/warble instead of a smooth terminal glide.
    let mut st = (f0_st * prosody_amount).min(2.5);
    if micro_jitter > 0.0 {
        let h =
            ((i.wrapping_mul(2246822519usize).wrapping_add(0x9e3779b9) >> 16) & 255) as f32 / 255.0;
        st += (h - 0.5) * 0.36 * micro_jitter;
    }
    st
}

#[inline]
fn rhotic_boost(kind: VoiceKind, sym: u8) -> bool {
    matches!(kind, VoiceKind::Yar | VoiceKind::Kira) && matches!(sym, b'r' | b'R')
}

#[inline]
fn is_word_final_phone(utt: &Utterance, i: usize) -> bool {
    i + 1 >= utt.syms.len()
        || utt.word_start.get(i + 1).copied().unwrap_or(false)
        || utt.pause_after.get(i).copied().unwrap_or(0) >= 60
}

#[inline]
fn is_vowel_sym(sym: u8) -> bool {
    matches!(
        sym as char,
        'a' | 'A'
            | 'o'
            | 'O'
            | 'u'
            | 'U'
            | 'y'
            | 'i'
            | 'e'
            | 'E'
            | '@'
            | '^'
            | '$'
            | 'I'
            | 'J'
            | 'Y'
            | 'q'
            | '4'
            | '9'
    )
}

#[inline]
fn is_sonorant_sym(sym: u8) -> bool {
    matches!(
        sym as char,
        'l' | 'L' | 'm' | 'M' | 'n' | 'N' | 'j' | 'r' | 'R'
    )
}

#[inline]
fn is_fricative_sym(sym: u8) -> bool {
    matches!(
        sym as char,
        's' | 'S'
            | 'z'
            | 'Z'
            | 'C'
            | 'x'
            | 'X'
            | 'f'
            | 'F'
            | 'v'
            | 'V'
            | 'w'
            | 'W'
            | 'h'
            | '?'
            | 'c'
            | 'Q'
    )
}

/// Minimum desired duration (ticks) and soft penalty spec for articulation
/// clarity.  Tick = 0.1 ms at the native 22.05 kHz rate.  Word-final
/// consonants and reduced vowels in the corpus can be 20-40 ms blips; interior
/// sonorants/reduced vowels can likewise be crushed in fast contexts.  These
/// floors keep words articulated while preserving the corpus pitch/coarticulation.
/// Returns (want_floor, penalty_threshold, weight_per_tick_short).
#[inline]
fn phone_duration_floor(
    utt: &Utterance,
    i: usize,
    sym: u8,
    kind: VoiceKind,
) -> Option<(f32, u32, f32)> {
    if sym == b'#' {
        return None;
    }
    if kind == VoiceKind::Mila {
        // Mila's corpus timing already matches natural phrase durations;
        // leave its selection untouched.
        return None;
    }
    let final_phone = is_word_final_phone(utt, i);
    let single_phone_word = final_phone && utt.word_start.get(i).copied().unwrap_or(i == 0);
    let vowel = is_vowel_sym(sym);
    let stressed = utt.stress.get(i).copied().unwrap_or(false);
    let spec = if final_phone && single_phone_word && vowel {
        // Single-letter words ("и", "а") are short but not blips.
        (720.0, 640, 0.20)
    } else if final_phone {
        if vowel {
            if stressed {
                (580.0, 510, 0.14)
            } else {
                (540.0, 470, 0.16)
            }
        } else if single_phone_word {
            // Short prepositions/conjunctions ("в", "с", "к") must stay audible.
            (600.0, 520, 0.18)
        } else {
            (570.0, 490, 0.17)
        }
    } else if vowel {
        if stressed {
            (500.0, 420, 0.07)
        } else {
            (400.0, 340, 0.10)
        }
    } else if is_sonorant_sym(sym) {
        (460.0, 400, 0.12)
    } else if is_fricative_sym(sym) {
        (390.0, 330, 0.08)
    } else {
        // Stops / affricates / other consonants.
        (360.0, 300, 0.08)
    };
    Some(spec)
}

#[derive(Clone, Copy)]
struct PosCtx {
    l1: u8,
    r1: u8,
    l2: u8,
    r2: u8,
    is_stressed_vowel: bool,
    want_dur: f32,
    mean_b0: f32,
    target_b0: f32,
    b0_weight: f32,
    rhotic: bool,
    final_floor: Option<(f32, u32, f32)>,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn pos_ctx(
    v: &Voice,
    utt: &Utterance,
    i: usize,
    sym: u8,
    duration_scale: f32,
    b0_weight: f32,
    b0_per_semitone: f32,
    b0_offset: f32,
    prosody_amount: f32,
    micro_jitter: f32,
) -> PosCtx {
    let (l1, r1, l2, r2) = target_context(utt, i);
    let st = &v.stats[sym as usize];
    let is_stressed_vowel = utt.stress.get(i).copied().unwrap_or(false);
    let lengthen = utt.lengthen.get(i).copied().unwrap_or(1.0);
    let f0_st = selection_f0_st(
        i,
        utt.f0_st.get(i).copied().unwrap_or(0.0),
        prosody_amount,
        micro_jitter,
    );
    let rhotic = rhotic_boost(v.kind, sym);
    let mut want_dur = target_duration_ticks(sym, is_stressed_vowel, st, lengthen) * duration_scale;
    if rhotic {
        // Yar/Kira short r/R recordings are often single-tap/flap allophones;
        // bias selection toward longer multi-tap trills while keeping Mila
        // untouched (its corpus timing is already natural).
        want_dur = want_dur.max(600.0) * 1.3;
    }
    let mut final_floor: Option<(f32, u32, f32)> = None;
    if let Some(spec) = phone_duration_floor(utt, i, sym, v.kind) {
        want_dur = want_dur.max(spec.0);
        final_floor = Some(spec);
    }
    let mean_b0 = v.base_b0;
    let target_b0 = (mean_b0 + b0_offset + f0_st * b0_per_semitone).max(1.0);
    PosCtx {
        l1,
        r1,
        l2,
        r2,
        is_stressed_vowel,
        want_dur,
        mean_b0,
        target_b0,
        b0_weight,
        rhotic,
        final_floor,
    }
}

#[inline]
fn score_with_ctx(
    v: &Voice,
    syms: &[u8],
    i: usize,
    ri: usize,
    c: &PosCtx,
    lookahead: usize,
    lookahead_bonus: f32,
) -> f32 {
    let rec = &v.records[ri];
    let mut cost = 0.0f32;
    // Word-boundary / allophone context must dominate chain bonuses so that
    // word-final and word-initial phones use genuine boundary recordings.
    if rec.l1 != c.l1 {
        cost += 16.0;
    }
    if rec.r1 != c.r1 {
        cost += 22.0;
    }
    if rec.l2 != c.l2 {
        cost += 3.0;
    }
    if rec.r2 != c.r2 {
        cost += 3.0;
    }
    let dd = (rec.dur_ticks as f32 - c.want_dur) / c.want_dur;
    if dd >= 0.0 {
        let x = dd.min(4.0);
        cost += 4.0 * x * x + 4.0 * x;
    } else {
        cost += 4.0 * (-dd).min(3.0);
    }
    if c.rhotic && rec.dur_ticks < 600 {
        cost += 0.06 * (600 - rec.dur_ticks) as f32;
    }
    if let Some((_, thr, w)) = c.final_floor {
        if rec.dur_ticks < thr {
            cost += w * (thr - rec.dur_ticks) as f32;
        }
    }
    // Sub-22 ms blips (e.g. a 18 ms /v/ in "шестого") are not intelligible
    // transitions; strongly prefer longer candidates when available.
    if rec.dur_ticks < 220 {
        cost += 0.5 * (220 - rec.dur_ticks) as f32;
    }
    if c.mean_b0 > 0.0 {
        if rec.b0 == 0 {
            cost += 25.0;
        } else {
            let diff = (rec.b0 as f32 - c.target_b0).abs();
            cost += diff * c.b0_weight;
            if c.is_stressed_vowel && rec.b0 as f32 + 4.0 < c.mean_b0 {
                cost += 1.0 * c.b0_weight.max(0.25);
            }
        }
    } else if rec.b0 > 0 {
        cost += 8.0;
    }
    let mut cur = ri;
    for k in 1..=lookahead {
        if i + k >= syms.len() {
            break;
        }
        let Some(nx) = v.records[cur].next() else {
            break;
        };
        if v.records[nx].sym == syms[i + k] {
            cur = nx;
            cost -= lookahead_bonus;
        } else {
            break;
        }
    }
    if rec.unit_count >= 2 {
        cost -= 0.2;
    }
    // Units recovered by unit-id range inference (flag bit 3) are usable
    // fallbacks but slightly disfavoured versus explicitly context-labelled
    // units so adding them does not perturb existing selection paths.
    if rec.flags & 8 != 0 {
        cost += 5.0;
    }
    cost
}

#[derive(Clone, Copy, Debug)]
struct WorstFirst {
    score: f32,
    ri: usize,
}
impl PartialEq for WorstFirst {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score && self.ri == other.ri
    }
}
impl Eq for WorstFirst {}
impl PartialOrd for WorstFirst {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for WorstFirst {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| self.ri.cmp(&other.ri))
    }
}

#[allow(clippy::too_many_arguments)]
fn score_candidate(
    v: &Voice,
    utt: &Utterance,
    i: usize,
    ri: usize,
    lookahead: usize,
    duration_scale: f32,
    lookahead_bonus: f32,
    b0_weight: f32,
    b0_per_semitone: f32,
    b0_offset: f32,
    prosody_amount: f32,
    micro_jitter: f32,
) -> f32 {
    let syms = &utt.syms;
    let rec = &v.records[ri];
    let (l1, r1, l2, r2) = target_context(utt, i);
    let mut cost = 0.0f32;
    if rec.l1 != l1 {
        cost += 16.0;
    }
    if rec.r1 != r1 {
        cost += 22.0;
    }
    if rec.l2 != l2 {
        cost += 3.0;
    }
    if rec.r2 != r2 {
        cost += 3.0;
    }
    let sym = rec.sym as usize;
    let st = v.stats[sym];
    let is_stressed_vowel = utt.stress.get(i).copied().unwrap_or(false);
    let lengthen = utt.lengthen.get(i).copied().unwrap_or(1.0);
    let f0_st = selection_f0_st(
        i,
        utt.f0_st.get(i).copied().unwrap_or(0.0),
        prosody_amount,
        micro_jitter,
    );
    let rhotic = rhotic_boost(v.kind, rec.sym);
    let mut want_dur =
        target_duration_ticks(rec.sym, is_stressed_vowel, &st, lengthen) * duration_scale;
    if rhotic {
        want_dur = want_dur.max(600.0) * 1.3;
    }
    let mut final_floor: Option<(f32, u32, f32)> = None;
    if let Some(spec) = phone_duration_floor(utt, i, rec.sym, v.kind) {
        want_dur = want_dur.max(spec.0);
        final_floor = Some(spec);
    }
    // Asymmetric duration cost: overshooting (long units with leading/trailing
    // silence or stretched coarticulation) is penalised faster than short
    // units, and the quadratic term keeps the source-chain bonus from
    // overriding clearly wrong durations.
    let dd = (rec.dur_ticks as f32 - want_dur) / want_dur;
    if dd >= 0.0 {
        let x = dd.min(4.0);
        cost += 4.0 * x * x + 4.0 * x;
    } else {
        cost += 4.0 * (-dd).min(3.0);
    }
    if rhotic && rec.dur_ticks < 600 {
        cost += 0.06 * (600 - rec.dur_ticks) as f32;
    }
    if let Some((_, thr, w)) = final_floor {
        if rec.dur_ticks < thr {
            cost += w * (thr - rec.dur_ticks) as f32;
        }
    }
    if rec.dur_ticks < 220 {
        cost += 0.5 * (220 - rec.dur_ticks) as f32;
    }
    if st.mean_b0 > 0.0 {
        if rec.b0 == 0 {
            cost += 25.0;
        } else {
            // b0 is a coarse log-F0 code (~1.5 b0 units per semitone in the
            // engine voices); anchor on the modal neutral pitch class.
            let base_b0 = v.base_b0;
            let target_b0 = (base_b0 + b0_offset + f0_st * b0_per_semitone).max(1.0);
            let diff = (rec.b0 as f32 - target_b0).abs();
            cost += diff * b0_weight;
            if is_stressed_vowel && rec.b0 as f32 + 4.0 < base_b0 {
                cost += 1.0 * b0_weight.max(0.25);
            }
        }
    } else if rec.b0 > 0 {
        cost += 8.0;
    }
    // Reward candidates that begin a long source-chain match to the target.
    let mut cur = ri;
    let mut matched = 0usize;
    for k in 1..=lookahead {
        if i + k >= syms.len() {
            break;
        }
        let Some(nx) = v.records[cur].next() else {
            break;
        };
        if v.records[nx].sym == syms[i + k] {
            matched += 1;
            cur = nx;
            cost -= lookahead_bonus;
        } else {
            break;
        }
    }
    // Slight preference for 2-unit groups (the typical complete phone unit).
    if rec.unit_count >= 2 {
        cost -= 0.2;
    }
    if rec.flags & 8 != 0 {
        cost += 5.0;
    }
    let _ = matched;
    cost
}

#[allow(clippy::too_many_arguments)]
fn fill_top_candidates_for_pos(
    v: &Voice,
    utt: &Utterance,
    i: usize,
    top_k: usize,
    lookahead: usize,
    duration_scale: f32,
    lookahead_bonus: f32,
    b0_weight: f32,
    b0_per_semitone: f32,
    b0_offset: f32,
    prosody_amount: f32,
    micro_jitter: f32,
    out: &mut [(f32, usize)],
    heap: &mut BinaryHeap<WorstFirst>,
) -> usize {
    heap.clear();
    let syms = &utt.syms;
    let sym = syms[i];
    let (a, b) = v.range_indices(sym);
    let k = top_k.max(1).min(out.len());
    if a < b {
        let ctx = pos_ctx(
            v,
            utt,
            i,
            sym,
            duration_scale,
            b0_weight,
            b0_per_semitone,
            b0_offset,
            prosody_amount,
            micro_jitter,
        );
        for ri in a..b {
            let score = score_with_ctx(v, syms, i, ri, &ctx, lookahead, lookahead_bonus);
            if heap.len() < k {
                heap.push(WorstFirst { score, ri });
            } else if let Some(w) = heap.peek() {
                if score < w.score {
                    heap.pop();
                    heap.push(WorstFirst { score, ri });
                }
            }
        }
    } else {
        // Fallback for an unexpected symbol: use any voiced/unvoiced record of a
        // symbol that exists in this voice.
        let alt_syms: &[u8] = if matches!(
            sym,
            b'a' | b'e' | b'i' | b'o' | b'u' | b'y' | b'$' | b'@' | b'^'
        ) {
            b"aoei@$"
        } else {
            b"tnslr"
        };
        for &asym in alt_syms {
            let (aa, bb) = v.range_indices(asym);
            if aa < bb {
                for ri in aa..bb.min(aa + k) {
                    let score = score_candidate(
                        v,
                        utt,
                        i,
                        ri,
                        lookahead,
                        duration_scale,
                        lookahead_bonus,
                        b0_weight,
                        b0_per_semitone,
                        b0_offset,
                        prosody_amount,
                        micro_jitter,
                    ) + 30.0;
                    if heap.len() < k {
                        heap.push(WorstFirst { score, ri });
                    } else if let Some(w) = heap.peek() {
                        if score < w.score {
                            heap.pop();
                            heap.push(WorstFirst { score, ri });
                        }
                    }
                }
                if !heap.is_empty() {
                    break;
                }
            }
        }
    }
    let count = heap.len();
    for slot in out[..count].iter_mut().rev() {
        let w = heap.pop().unwrap();
        *slot = (w.score, w.ri);
    }
    count
}

#[inline]
fn feature_distance(a: &[f32; 8], b: &[f32; 8]) -> f32 {
    // Per-dimension weights for: log RMS, ZCR, diff ratio, low share, mid
    // share, crest, onset slope, second-diff ratio.  Energy/spectral bands
    // dominate; shape dimensions give a small extra tie-breaker.
    const W: [f32; 8] = [0.45, 0.25, 0.30, 0.30, 0.30, 0.06, 0.12, 0.15];
    let mut d = 0.0f32;
    for k in 0..8 {
        d += W[k] * (a[k] - b[k]).abs().min(4.0);
    }
    d
}

pub fn select(v: &Voice, utt: &Utterance, opts: &SelectOptions) -> Vec<usize> {
    let syms = &utt.syms;
    let n = syms.len();
    if n == 0 {
        return Vec::new();
    }
    let threads = opts.threads.max(1).min(n);
    let top_k = opts.top_k.max(1);
    // Single flat candidate arena (n * top_k) plus per-position counts; the
    // worker scratch heap is reused across all positions of a thread.
    let mut cand_flat: Vec<(f32, usize)> = vec![(0.0f32, 0usize); n * top_k];
    let mut cand_counts: Vec<usize> = vec![0usize; n];
    {
        let chunk = (n + threads - 1) / threads;
        let lookahead = opts.chain_lookahead;
        let b0_weight = opts.b0_weight;
        let b0_per_semitone = opts.b0_per_semitone;
        let b0_offset = opts.b0_offset;
        let prosody_amount = opts.prosody_amount;
        let micro_jitter = opts.micro_jitter;
        let duration_scale = opts.duration_scale;
        let lookahead_bonus = opts.lookahead_bonus;
        std::thread::scope(|scope| {
            for (t, (out_chunk, cnt_chunk)) in cand_flat
                .chunks_mut(chunk * top_k)
                .zip(cand_counts.chunks_mut(chunk))
                .enumerate()
            {
                let base = t * chunk;
                scope.spawn(move || {
                    let mut heap: BinaryHeap<WorstFirst> = BinaryHeap::with_capacity(top_k + 1);
                    for (j, cnt) in cnt_chunk.iter_mut().enumerate() {
                        let i = base + j;
                        let out = &mut out_chunk[j * top_k..(j + 1) * top_k];
                        *cnt = fill_top_candidates_for_pos(
                            v,
                            utt,
                            i,
                            top_k,
                            lookahead,
                            duration_scale,
                            lookahead_bonus,
                            b0_weight,
                            b0_per_semitone,
                            b0_offset,
                            prosody_amount,
                            micro_jitter,
                            out,
                            &mut heap,
                        );
                    }
                });
            }
        });
    }
    let cand_at = |i: usize| -> &[(f32, usize)] {
        let start = i * top_k;
        &cand_flat[start..start + cand_counts[i]]
    };

    let bw = opts.beam_width.max(1);
    let mut states_flat: Vec<BeamState> = vec![
        BeamState {
            rec: 0,
            prev: 0,
            cost: 0.0
        };
        n * bw
    ];
    let mut state_counts: Vec<usize> = vec![0usize; n];
    let mut states_scratch: Vec<BeamState> = Vec::with_capacity(bw * 2);
    // Position 0.
    {
        let c0 = cand_at(0);
        states_scratch.clear();
        for &(score, rec) in c0.iter().take(bw) {
            states_scratch.push(BeamState {
                rec,
                prev: 0,
                cost: score,
            });
        }
        if states_scratch.is_empty() {
            return Vec::new();
        }
        states_scratch.sort_unstable_by(|a, b| a.cost.total_cmp(&b.cost));
        state_counts[0] = states_scratch.len();
        states_flat[..state_counts[0]].copy_from_slice(&states_scratch);
    }
    let mut seen: HashSet<usize> = HashSet::with_capacity(top_k + bw + 16);
    let mut cands: Vec<(f32, usize)> = Vec::with_capacity(top_k + bw + 16);
    for i in 1..n {
        seen.clear();
        cands.clear();
        for &(sc, rec) in cand_at(i).iter() {
            if seen.insert(rec) {
                cands.push((sc, rec));
            }
        }
        let prev_count = state_counts[i - 1];
        let prev_off = (i - 1) * bw;
        // Add chain successors of every state surviving at i-1, regardless of
        // whether they made the unary top-k cut.
        for ps in &states_flat[prev_off..prev_off + prev_count] {
            if let Some(nx) = v.records[ps.rec].next() {
                if nx < v.records.len() && v.records[nx].sym == syms[i] && seen.insert(nx) {
                    let sc = score_candidate(
                        v,
                        utt,
                        i,
                        nx,
                        opts.chain_lookahead,
                        opts.duration_scale,
                        opts.lookahead_bonus,
                        opts.b0_weight,
                        opts.b0_per_semitone,
                        opts.b0_offset,
                        opts.prosody_amount,
                        opts.micro_jitter,
                    );
                    cands.push((sc, nx));
                }
            }
        }
        if cands.is_empty() {
            return Vec::new();
        }
        let prev_states = &states_flat[prev_off..prev_off + prev_count];
        states_scratch.clear();
        for &(u_score, rec) in &cands {
            let mut best_cost = f32::INFINITY;
            let mut best_prev = 0usize;
            for (pi, ps) in prev_states.iter().enumerate() {
                let p_rec = &v.records[ps.rec];
                let contiguous = p_rec.next_group == rec as u32;
                let mut trans = if contiguous { -opts.chain_bonus } else { 4.0 };
                if !contiguous
                    && matches!(v.kind, VoiceKind::Yar | VoiceKind::Kira)
                    && (matches!(p_rec.sym, b'r' | b'R')
                        || matches!(v.records[rec].sym, b'r' | b'R'))
                {
                    trans += 4.0;
                }
                if opts.pitch_join_weight > 0.0 && p_rec.b0 > 0 && v.records[rec].b0 > 0 {
                    trans +=
                        opts.pitch_join_weight * (p_rec.b0 as f32 - v.records[rec].b0 as f32).abs();
                }
                if opts.feature_join_weight > 0.0 && !v.features.is_empty() {
                    trans += opts.feature_join_weight
                        * feature_distance(&v.features[ps.rec], &v.features[rec]);
                }
                let c = ps.cost + u_score + trans;
                if c < best_cost {
                    best_cost = c;
                    best_prev = pi;
                }
            }
            states_scratch.push(BeamState {
                rec,
                prev: best_prev,
                cost: best_cost,
            });
        }
        states_scratch.sort_unstable_by(|a, b| a.cost.total_cmp(&b.cost));
        let count = states_scratch.len().min(bw);
        state_counts[i] = count;
        let off = i * bw;
        states_flat[off..off + count].copy_from_slice(&states_scratch[..count]);
    }
    // Backtrack from the best final state.
    let mut out = vec![0usize; n];
    let mut state_idx = 0usize;
    for i in (0..n).rev() {
        let st = &states_flat[i * bw + state_idx];
        out[i] = st.rec;
        state_idx = st.prev;
    }
    out
}
