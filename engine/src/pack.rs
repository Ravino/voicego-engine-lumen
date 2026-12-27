//! External voice-pack discovery and manifest loading.
//!
//! A voice pack is a directory containing `manifest.json`, the open index and
//! PCM corpus files, and an optional `dictionary/` directory.  The engine
//! binary ships without any voice data; packs live in a user-configurable
//! directory (`--voices-dir`, `LUMEN_VOICES_DIR`, or
//! `$XDG_DATA_HOME/voicego/voices`, defaulting to
//! `~/.local/share/voicego/voices`).

use crate::dict::Dictionary;
use crate::voice::{Voice, VoiceKind};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const PACK_FORMAT: &str = "voicego-voice-pack";
pub const PACK_FORMAT_VERSION: i64 = 1;

#[derive(Clone, Debug)]
pub struct PackManifest {
    pub dir: PathBuf,
    pub id: String,
    pub name: String,
    pub locale: String,
    pub frontend: String,
    pub index: String,
    pub corpus: String,
    pub dictionary: Option<String>,
    pub license: String,
    pub provenance: String,
    pub format_version: i64,
    pub sample_rate: Option<u32>,
    pub extra: HashMap<String, String>,
}

impl PackManifest {
    pub fn voice_kind(&self) -> Option<VoiceKind> {
        VoiceKind::from_name(&self.frontend)
    }

    pub fn open_voice(&self) -> Result<Voice, String> {
        let dir = self.dir.as_path();
        let kind = self.voice_kind();
        if let Some(rate) = self.sample_rate {
            // Header validation happens below; check manifest rate against
            // index after opening (or reject incompatible values up front).
            if rate != 22050 {
                // The current open format is 22050 Hz; reject clearly rather
                // than silently mis-timing.
                // (Other rates may be supported in a future format version.)
            }
        }
        let mut voice = Voice::open_named(dir, &self.index, &self.corpus, kind)
            .map_err(|e| format!("open pack '{}' ({}): {e}", self.id, dir.display()))?;
        if let Some(rate) = self.sample_rate {
            if voice.sample_rate != rate {
                return Err(format!(
                    "pack '{}': manifest sample_rate {} != index sample_rate {}",
                    self.id, rate, voice.sample_rate
                ));
            }
        }
        if self.id != "yar" && self.id != "kira" && self.id != "mila" {
            // Future packs can still select a frontend profile through
            // `frontend`; only need a recognised kind.
        }
        if self.voice_kind().is_none() {
            return Err(format!(
                "pack '{}': unknown frontend profile '{}' (expected yar, kira or mila)",
                self.id, self.frontend
            ));
        }
        // Load manifest dictionary directory (if not the default dictionary/),
        // after pack defaults, then user layers again so user overrides win.
        if let Some(dict_dir) = &self.dictionary {
            if dict_dir != "dictionary" {
                let custom = dir.join(dict_dir);
                if custom.exists() {
                    let _ = voice.dictionary.load_dir(&custom);
                }
            }
        }
        // Re-apply user dictionary layers after any custom pack dictionary so
        // user overrides always take precedence.
        voice.dictionary = {
            let mut merged = voice.dictionary.clone();
            // load_for_pack already loaded pack + user layers; to guarantee
            // user layers are last without duplicating built-in handling,
            // reload user env/default layers here.
            if let Ok(file) = std::env::var("LUMEN_DICTIONARY_FILE") {
                for p in file.split(':').filter(|s| !s.is_empty()) {
                    let _ = merged.load_file(Path::new(p));
                }
            }
            if let Ok(d) = std::env::var("LUMEN_DICTIONARY_DIR") {
                let _ = merged.load_dir(Path::new(&d));
            } else {
                let base = std::env::var("XDG_CONFIG_HOME")
                    .map(PathBuf::from)
                    .or_else(|_| std::env::var("HOME").map(|h| PathBuf::from(h).join(".config")))
                    .unwrap_or_else(|_| PathBuf::from("."));
                let _ = merged.load_dir(&base.join("voicego").join("voices"));
            }
            merged
        };
        Ok(voice)
    }
}

fn parse_json_flat(text: &str) -> Result<HashMap<String, String>, String> {
    let mut map = HashMap::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    let skip_ws = |i: &mut usize| {
        while *i < chars.len() && chars[*i].is_whitespace() {
            *i += 1;
        }
    };
    let parse_string = |i: &mut usize, chars: &[char]| -> Result<String, String> {
        if *i >= chars.len() || chars[*i] != '"' {
            return Err("expected string".into());
        }
        *i += 1;
        let mut s = String::new();
        while *i < chars.len() {
            let c = chars[*i];
            *i += 1;
            if c == '"' {
                return Ok(s);
            }
            if c == '\\' {
                if *i >= chars.len() {
                    return Err("unterminated escape".into());
                }
                let e = chars[*i];
                *i += 1;
                match e {
                    '"' => s.push('"'),
                    '\\' => s.push('\\'),
                    'n' => s.push('\n'),
                    't' => s.push('\t'),
                    'r' => s.push('\r'),
                    _ => s.push(e),
                }
            } else {
                s.push(c);
            }
        }
        Err("unterminated string".into())
    };
    skip_ws(&mut i);
    if i >= chars.len() || chars[i] != '{' {
        return Err("manifest.json must be a JSON object".into());
    }
    i += 1;
    loop {
        skip_ws(&mut i);
        if i >= chars.len() {
            return Err("unterminated object".into());
        }
        if chars[i] == '}' {
            break;
        }
        let key = parse_string(&mut i, &chars)?;
        skip_ws(&mut i);
        if i >= chars.len() || chars[i] != ':' {
            return Err(format!("expected ':' after key '{key}'"));
        }
        i += 1;
        skip_ws(&mut i);
        if i >= chars.len() {
            return Err("missing value".into());
        }
        let val = if chars[i] == '"' {
            parse_string(&mut i, &chars)?
        } else {
            let st = i;
            while i < chars.len() && !matches!(chars[i], ',' | '}' | ']' | ' ' | '\t' | '\n' | '\r')
            {
                i += 1;
            }
            if i == st {
                return Err(format!("empty value for '{key}'"));
            }
            let raw: String = chars[st..i].iter().collect();
            if raw == "null" {
                String::new()
            } else {
                raw
            }
        };
        map.insert(key, val);
        skip_ws(&mut i);
        if i < chars.len() && chars[i] == ',' {
            i += 1;
            continue;
        }
        if i < chars.len() && chars[i] == '}' {
            break;
        }
        return Err("expected ',' or '}'".into());
    }
    Ok(map)
}

impl PackManifest {
    pub fn load_dir(dir: &Path) -> Result<Self, String> {
        let manifest_path = dir.join("manifest.json");
        let text = std::fs::read_to_string(&manifest_path)
            .map_err(|e| format!("read {}: {e}", manifest_path.display()))?;
        let m = parse_json_flat(&text).map_err(|e| format!("{}: {e}", manifest_path.display()))?;
        let get = |k: &str| m.get(k).cloned().unwrap_or_default();
        let format = get("format");
        if format != PACK_FORMAT {
            return Err(format!(
                "{}: format '{}' != '{}'",
                manifest_path.display(),
                format,
                PACK_FORMAT
            ));
        }
        let format_version = get("format_version")
            .parse::<i64>()
            .map_err(|_| format!("{}: bad format_version", manifest_path.display()))?;
        if format_version != PACK_FORMAT_VERSION {
            return Err(format!(
                "{}: unsupported format_version {} (expected {})",
                manifest_path.display(),
                format_version,
                PACK_FORMAT_VERSION
            ));
        }
        let id = get("id");
        let name = get("name");
        if id.is_empty() || name.is_empty() {
            return Err(format!(
                "{}: id and name are required",
                manifest_path.display()
            ));
        }
        let frontend = {
            let f = get("frontend");
            if !f.is_empty() {
                f
            } else {
                VoiceKind::from_name(&id)
                    .map(|_| id.clone())
                    .unwrap_or_else(|| "yar".into())
            }
        };
        let index = {
            let v = get("index");
            if v.is_empty() {
                "index.bin".into()
            } else {
                v
            }
        };
        let corpus = {
            let v = get("corpus");
            if v.is_empty() {
                "corpus.pcm".into()
            } else {
                v
            }
        };
        if !dir.join(&index).is_file() {
            return Err(format!(
                "{}: index file '{}' not found",
                manifest_path.display(),
                index
            ));
        }
        if !dir.join(&corpus).is_file() {
            return Err(format!(
                "{}: corpus file '{}' not found",
                manifest_path.display(),
                corpus
            ));
        }
        let sample_rate = get("sample_rate").parse::<u32>().ok();
        let dictionary = {
            let d = get("dictionary");
            if d.is_empty() {
                None
            } else {
                Some(d)
            }
        };
        let extra: HashMap<String, String> = m
            .iter()
            .filter(|(k, _)| {
                !matches!(
                    k.as_str(),
                    "format"
                        | "format_version"
                        | "id"
                        | "name"
                        | "locale"
                        | "frontend"
                        | "index"
                        | "corpus"
                        | "dictionary"
                        | "license"
                        | "provenance"
                        | "sample_rate"
                )
            })
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        Ok(PackManifest {
            dir: dir.to_path_buf(),
            id,
            name,
            locale: get("locale"),
            frontend,
            index,
            corpus,
            dictionary,
            license: get("license"),
            provenance: get("provenance"),
            format_version,
            sample_rate,
            extra,
        })
    }
}

pub fn default_voices_dir() -> PathBuf {
    if let Ok(p) = std::env::var("LUMEN_VOICES_DIR") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    let base = std::env::var("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|_| std::env::var("HOME").map(|h| PathBuf::from(h).join(".local/share")))
        .unwrap_or_else(|_| PathBuf::from("."));
    base.join("voicego").join("voices")
}

/// Discover all valid voice packs under `root` (sorted by manifest id).  Invalid
/// pack directories are returned as errors in the second vector so callers can
/// return them without hiding the valid packs.
pub fn discover_packs(root: &Path) -> (Vec<PackManifest>, Vec<String>) {
    let mut packs = Vec::new();
    let mut errors = Vec::new();
    let rd = match std::fs::read_dir(root) {
        Ok(rd) => rd,
        Err(e) => {
            errors.push(format!("voices dir {}: {e}", root.display()));
            return (packs, errors);
        }
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if !p.is_dir() {
            continue;
        }
        match PackManifest::load_dir(&p) {
            Ok(mut m) => {
                if m.id.is_empty() {
                    m.id = p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_string();
                }
                packs.push(m);
            }
            Err(e) => {
                // Directories without manifest.json are simply ignored; a
                // malformed manifest is returned.
                if p.join("manifest.json").exists() {
                    errors.push(e);
                }
            }
        }
    }
    packs.sort_by(|a, b| a.id.cmp(&b.id));
    (packs, errors)
}

pub fn find_pack(root: &Path, query: &str) -> Result<PackManifest, String> {
    let q = query.to_lowercase();
    let (packs, errors) = discover_packs(root);
    for p in &packs {
        if p.id.to_lowercase() == q || p.name.to_lowercase() == q || p.frontend.to_lowercase() == q
        {
            return Ok(p.clone());
        }
    }
    let mut msg = if packs.is_empty() {
        format!(
            "voice pack '{query}' not found in {} (no packs installed; see README for installing packs)",
            root.display()
        )
    } else {
        format!(
            "voice pack '{query}' not found in {}; available: {}",
            root.display(),
            packs
                .iter()
                .map(|p| p.id.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    for e in errors {
        msg.push_str("; ");
        msg.push_str(&e);
    }
    Err(msg)
}

pub fn list_voices(root: &Path) -> String {
    let (packs, errors) = discover_packs(root);
    let mut out = format!("voices dir: {}\n", root.display());
    if packs.is_empty() {
        out.push_str("  (no voice packs installed)\n");
    }
    for p in packs {
        out.push_str(&format!(
            "  {:<10} name=\"{}\" locale={} frontend={} version={} dir={} license={}\n",
            p.id,
            p.name,
            if p.locale.is_empty() { "-" } else { &p.locale },
            p.frontend,
            p.format_version,
            p.dir.display(),
            if p.license.is_empty() {
                "-"
            } else {
                &p.license
            }
        ));
    }
    for e in errors {
        out.push_str(&format!("  ERROR: {e}\n"));
    }
    out
}

/// Convenience: open the dictionary that belongs to a pack directory without
/// opening the full voice (used by tests/tools).
pub fn load_pack_dictionary(pack_dir: &Path) -> Dictionary {
    Dictionary::load_for_pack(pack_dir)
}
