//! Open voice index + PCM corpus reader.

use crate::dict::Dictionary;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::Path;

pub const HEADER_MAGIC: &[u8; 8] = b"VGTTSIX1";
pub const HEADER_FIXED: usize = 40;
pub const RECORD_SIZE: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoiceKind {
    Yar = 0,
    Kira = 1,
    Mila = 2,
}

impl VoiceKind {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Yar),
            1 => Some(Self::Kira),
            2 => Some(Self::Mila),
            _ => None,
        }
    }
    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "yar" | "яр" => Some(Self::Yar),
            "kira" | "кира" => Some(Self::Kira),
            "mila" | "мила" => Some(Self::Mila),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Record {
    pub sym: u8,
    pub b0: u8,
    pub b1: u8,
    pub flags: u8,
    pub l1: u8,
    pub r1: u8,
    pub l2: u8,
    pub r2: u8,
    pub pcm_start: u32,
    pub n_samples: u32,
    pub dur_ticks: u32,
    pub next_group: u32,
    pub unit_id0: u32,
    pub unit_count: u32,
}

impl Record {
    pub fn voiced(&self) -> bool {
        self.flags & 1 != 0
    }
    pub fn has_next(&self) -> bool {
        self.flags & 2 != 0
    }
    pub fn next(&self) -> Option<usize> {
        if self.next_group == u32::MAX {
            None
        } else {
            Some(self.next_group as usize)
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SymStat {
    pub count: u32,
    pub mean_dur_ticks: f32,
    pub median_dur_ticks: f32,
    pub mean_b0: f32,
    /// Modal b0 byte: the dominant neutral pitch class of the corpus for this
    /// symbol (corpus means are skewed high by emphatic takes).
    pub mode_b0: f32,
}

pub struct Voice {
    pub kind: VoiceKind,
    pub sample_rate: u32,
    pub nsamples: u64,
    pub records: Vec<Record>,
    pub ranges: [(usize, usize); 256],
    pub stats: [SymStat; 256],
    /// Global modal b0 byte across all voiced records: neutral pitch baseline
    /// of the voice (per-symbol means/modes are biased by stress context).
    pub base_b0: f32,
    /// Optional per-record acoustic feature cache (`features.bin`); 8 f32
    /// values per record in index order.  Empty when the pack has no cache.
    pub features: Vec<[f32; 8]>,
    pub dictionary: Dictionary,
    corpus: File,
}

fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}
fn rd_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

fn load_features(dir: &Path, n_groups: usize) -> Option<Vec<[f32; 8]>> {
    let b = std::fs::read(dir.join("features.bin")).ok()?;
    // Legacy feature layout: the writer emits a 28-byte header
    // (magic/version/count/dim/reserved) followed by 8 f32 per record, while
    // the reader reads records from offset 24: record i is therefore
    // [previous record f7, current record f0..f6].  Existing packs and the
    // calibrated selection path depend on this layout; keep the reader offset
    // and have the converter preserve it when inserting inferred records.
    const FEAT_HEADER: usize = 24;
    if b.len() < FEAT_HEADER || &b[0..8] != b"VGTTSF01" {
        return None;
    }
    let version = rd_u32(&b, 8);
    let n = rd_u64(&b, 12) as usize;
    let dim = rd_u32(&b, 20) as usize;
    if version != 1 || n != n_groups || dim != 8 || b.len() < FEAT_HEADER + n * dim * 4 {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let base = FEAT_HEADER + i * dim * 4;
        let mut f = [0f32; 8];
        for (k, slot) in f.iter_mut().enumerate() {
            let o = base + k * 4;
            *slot = f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        }
        out.push(f);
    }
    Some(out)
}

impl Voice {
    pub fn open(dir: &Path) -> io::Result<Self> {
        Self::open_named(dir, "index.bin", "corpus.pcm", None)
    }

    /// Open a pack with explicit index/corpus file names and optional frontend
    /// profile override from a manifest.
    #[allow(clippy::too_many_lines)]
    pub fn open_named(
        dir: &Path,
        index_name: &str,
        corpus_name: &str,
        kind_override: Option<VoiceKind>,
    ) -> io::Result<Self> {
        let idx = std::fs::read(dir.join(index_name))?;
        if idx.len() < HEADER_FIXED + 1024 || &idx[0..8] != HEADER_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "bad index magic/header",
            ));
        }
        let _version = rd_u32(&idx, 8);
        let sample_rate = rd_u32(&idx, 12);
        let voice_kind_raw = rd_u32(&idx, 16);
        let kind = kind_override
            .unwrap_or_else(|| VoiceKind::from_u32(voice_kind_raw).unwrap_or(VoiceKind::Yar));
        let nsamples = rd_u64(&idx, 24);
        let n_groups = rd_u64(&idx, 32) as usize;
        let expected = HEADER_FIXED + 1024 + n_groups * RECORD_SIZE;
        if idx.len() < expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "index truncated",
            ));
        }
        let mut counts = [0u32; 256];
        for s in 0..256 {
            counts[s] = rd_u32(&idx, HEADER_FIXED + s * 4);
        }
        let mut ranges = [(0usize, 0usize); 256];
        let mut acc = 0usize;
        for s in 0..256 {
            ranges[s] = (acc, acc + counts[s] as usize);
            acc += counts[s] as usize;
        }
        if acc != n_groups {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "index symbol counts mismatch",
            ));
        }
        let mut records = Vec::with_capacity(n_groups);
        let mut off = HEADER_FIXED + 1024;
        for _ in 0..n_groups {
            let r = Record {
                sym: idx[off],
                b0: idx[off + 1],
                b1: idx[off + 2],
                flags: idx[off + 3],
                l1: idx[off + 4],
                r1: idx[off + 5],
                l2: idx[off + 6],
                r2: idx[off + 7],
                pcm_start: rd_u32(&idx, off + 8),
                n_samples: rd_u32(&idx, off + 12),
                dur_ticks: rd_u32(&idx, off + 16),
                next_group: rd_u32(&idx, off + 20),
                unit_id0: rd_u32(&idx, off + 24),
                unit_count: rd_u32(&idx, off + 28),
            };
            records.push(r);
            off += RECORD_SIZE;
        }
        let mut stats = [SymStat::default(); 256];
        let mut bp_sum = [0u64; 256];
        let mut b0_hist: Vec<[u32; 256]> = vec![[0u32; 256]; 256];
        let mut base_hist = [0u32; 256];
        let mut durs_by_sym: Vec<Vec<u32>> = vec![Vec::new(); 256];
        for r in &records {
            // Inferred units (flag bit 3) inherit the calibrated statistics
            // of their explicitly labelled peers; they do not shift target
            // duration/b0 statistics or the voice modal baseline.
            if r.flags & 8 != 0 {
                continue;
            }
            let si = r.sym as usize;
            let s = &mut stats[si];
            s.count += 1;
            s.mean_dur_ticks += r.dur_ticks as f32;
            durs_by_sym[si].push(r.dur_ticks);
            if r.b0 > 0 {
                bp_sum[si] += r.b0 as u64;
                b0_hist[si][r.b0 as usize] += 1;
                base_hist[r.b0 as usize] += 1;
            }
        }
        for s in 0..256 {
            if stats[s].count > 0 {
                stats[s].mean_dur_ticks /= stats[s].count as f32;
                let ds = &mut durs_by_sym[s];
                let mid = ds.len() / 2;
                ds.select_nth_unstable(mid);
                stats[s].median_dur_ticks = if ds.len() % 2 == 1 {
                    ds[mid] as f32
                } else {
                    let hi = ds[mid] as f32;
                    let lo = *ds[..mid].iter().max().unwrap_or(&ds[mid]) as f32;
                    (lo + hi) * 0.5
                };
                let voiced_cnt = records
                    .iter()
                    .filter(|r| r.sym as usize == s && r.b0 > 0 && r.flags & 8 == 0)
                    .count();
                stats[s].mean_b0 = if voiced_cnt > 0 {
                    bp_sum[s] as f32 / voiced_cnt as f32
                } else {
                    0.0
                };
                stats[s].mode_b0 = if voiced_cnt > 0 {
                    let h = &b0_hist[s];
                    let mut best_b = 0usize;
                    let mut best_c = 0u32;
                    for (b, &c) in h.iter().enumerate() {
                        if c > best_c {
                            best_c = c;
                            best_b = b;
                        }
                    }
                    best_b as f32
                } else {
                    0.0
                };
            }
        }
        let mut base_b0 = 0.0f32;
        {
            let mut best_b = 0usize;
            let mut best_c = 0u32;
            for (b, &c) in base_hist.iter().enumerate() {
                if c > best_c {
                    best_c = c;
                    best_b = b;
                }
            }
            if best_c > 0 {
                base_b0 = best_b as f32;
            }
        }
        let corpus = File::open(dir.join(corpus_name))?;
        let actual = corpus.metadata()?.len();
        if actual + 2 < nsamples.saturating_mul(2) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "corpus file too short: {} bytes, expected {}",
                    actual,
                    nsamples * 2
                ),
            ));
        }
        let dictionary = Dictionary::load_for_pack(dir);
        let features = load_features(dir, n_groups).unwrap_or_default();
        Ok(Voice {
            kind,
            sample_rate,
            nsamples,
            records,
            ranges,
            stats,
            base_b0,
            features,
            dictionary,
            corpus,
        })
    }

    pub fn range_for_symbol(&self, sym: u8) -> &[Record] {
        let (a, b) = self.ranges[sym as usize];
        &self.records[a..b]
    }

    pub fn range_indices(&self, sym: u8) -> (usize, usize) {
        self.ranges[sym as usize]
    }

    pub fn read_samples(&self, start: u32, len: u32) -> io::Result<Vec<i16>> {
        let mut out = vec![0i16; len as usize];
        if len == 0 {
            return Ok(out);
        }
        let mut scratch = Vec::new();
        self.read_i16_into(start, len, &mut out, &mut scratch)?;
        Ok(out)
    }

    fn read_i16_into(
        &self,
        start: u32,
        len: u32,
        out: &mut [i16],
        scratch: &mut Vec<u8>,
    ) -> io::Result<()> {
        let n_out = len as usize;
        debug_assert!(out.len() >= n_out);
        let byte_len = n_out * 2;
        scratch.resize(byte_len, 0);
        let buf = &mut scratch[..byte_len];
        let mut byte_off = start as u64 * 2;
        let mut filled = 0usize;
        while filled < byte_len {
            let n = self.corpus.read_at(&mut buf[filled..], byte_off)?;
            if n == 0 {
                break;
            }
            filled += n;
            byte_off += n as u64;
        }
        if filled < byte_len {
            buf[filled..].fill(0);
        }
        for i in 0..n_out {
            let lo = buf[i * 2] as u16;
            let hi = buf[i * 2 + 1] as u16;
            out[i] = (lo | (hi << 8)) as i16;
        }
        Ok(())
    }

    /// Read one unit directly into a reusable f32 buffer, avoiding the two
    /// temporary allocations of the legacy `read_samples` path.
    pub fn read_samples_into_f32(
        &self,
        start: u32,
        len: u32,
        out: &mut Vec<f32>,
        scratch: &mut Vec<u8>,
    ) -> io::Result<()> {
        let n_out = len as usize;
        out.resize(n_out, 0.0);
        if n_out == 0 {
            return Ok(());
        }
        let byte_len = n_out * 2;
        scratch.resize(byte_len, 0);
        let buf = &mut scratch[..byte_len];
        let mut byte_off = start as u64 * 2;
        let mut filled = 0usize;
        while filled < byte_len {
            let n = self.corpus.read_at(&mut buf[filled..], byte_off)?;
            if n == 0 {
                break;
            }
            filled += n;
            byte_off += n as u64;
        }
        if filled < byte_len {
            buf[filled..].fill(0);
        }
        const SCALE: f32 = 1.0 / 32768.0;
        for i in 0..n_out {
            let lo = buf[i * 2] as u16;
            let hi = buf[i * 2 + 1] as u16;
            let v = ((lo | (hi << 8)) as i16) as f32;
            out[i] = v * SCALE;
        }
        Ok(())
    }
}
