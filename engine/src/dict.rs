//! Pluggable Russian dictionary support: stress, pronunciation exceptions,
//! homographs, abbreviations and number overrides.
//!
//! Dictionary files are UTF-8 text, one directive per line, `#` starts a
//! comment.  Commands:
//!
//!   stress WORD VOWEL_INDEX [prev=WORD] [next=WORD]
//!   phones WORD CANONICAL_PHONES
//!   abbrev KEY EXPANSION
//!   number DIGITS EXPANSION
//!
//! `VOWEL_INDEX` is zero-based among the vowel letters of WORD.  The optional
//! `prev=` / `next=` conditions make a rule a homograph rule; a later matching
//! rule wins, so user files loaded after pack files override pack rules.
//! `CANONICAL_PHONES` is a contiguous string of canonical phoneme symbols
//! (see the engine README); lowercase stressed vowels `a o u y i e` and
//! uppercase stressed variants mark stress.  `KEY` and `WORD` are matched
//! case-insensitively; abbreviation keys may contain punctuation (for example
//! `т.д.`).  Expansions are re-fed to the normal front end.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StressRule {
    pub vowel: usize,
    pub prev: Option<String>,
    pub next: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct Dictionary {
    stress: HashMap<String, Vec<StressRule>>,
    phones: HashMap<String, String>,
    abbrev: HashMap<String, String>,
    numbers: HashMap<String, String>,
    pub loaded_files: Vec<PathBuf>,
}

fn normalize_word(s: &str) -> String {
    s.trim_matches(|c: char| !c.is_alphabetic() && c != '-' && c != 'ё' && c != 'Ё')
        .to_lowercase()
}

fn parse_cond_list(tokens: &[&str]) -> Result<(Option<String>, Option<String>), String> {
    let mut prev = None;
    let mut next = None;
    for &t in tokens {
        if let Some(v) = t.strip_prefix("prev=") {
            prev = Some(normalize_word(v));
        } else if let Some(v) = t.strip_prefix("next=") {
            next = Some(normalize_word(v));
        } else {
            return Err(format!("unexpected condition '{t}'"));
        }
    }
    Ok((prev, next))
}

/// Split "KEY VALUE WITH SPACES" or "KEY=VALUE..." into key and value.
fn split_key_value(rest: &str) -> Option<(&str, &str)> {
    let rest = rest.trim_start();
    if rest.is_empty() {
        return None;
    }
    let tok_end = rest.find(char::is_whitespace).unwrap_or(rest.len());
    let first = &rest[..tok_end];
    if let Some(eq) = first.find('=') {
        if eq > 0 && eq + 1 < rest.len() {
            let val = rest[eq + 1..].trim_start();
            if val.is_empty() {
                return None;
            }
            return Some((&rest[..eq], val));
        }
    }
    if tok_end == rest.len() {
        return None;
    }
    let val = rest[tok_end..].trim_start();
    if val.is_empty() {
        None
    } else {
        Some((first, val))
    }
}

impl Dictionary {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn parse_into(&mut self, text: &str) -> Result<usize, String> {
        let mut applied = 0usize;
        for (lineno, raw) in text.lines().enumerate() {
            let line = match raw.find('#') {
                Some(p) => &raw[..p],
                None => raw,
            }
            .trim();
            if line.is_empty() {
                continue;
            }
            let err = |msg: &str| format!("dictionary line {}: {}: {}", lineno + 1, msg, raw);
            let cmd_end = line.find(char::is_whitespace).unwrap_or(line.len());
            let cmd_raw = &line[..cmd_end];
            let rest = line[cmd_end..].trim_start();
            let cmd = cmd_raw.to_lowercase();
            match cmd.as_str() {
                "stress" => {
                    let toks: Vec<&str> = rest.split_whitespace().collect();
                    if toks.len() < 2 {
                        return Err(err("need: stress WORD VOWEL_INDEX [prev=WORD] [next=WORD]"));
                    }
                    let word = normalize_word(toks[0]);
                    let vowel: usize = toks[1].parse().map_err(|_| err("bad vowel index"))?;
                    let (prev, next) = parse_cond_list(&toks[2..]).map_err(|e| err(&e))?;
                    self.stress
                        .entry(word)
                        .or_default()
                        .push(StressRule { vowel, prev, next });
                    applied += 1;
                }
                "phones" => {
                    let (key, val) = split_key_value(rest)
                        .ok_or_else(|| err("need: phones WORD CANONICAL_PHONES"))?;
                    let word = normalize_word(key);
                    let val: String = val.split_whitespace().collect();
                    if val.is_empty() {
                        return Err(err("empty phoneme string"));
                    }
                    self.phones.insert(word, val);
                    applied += 1;
                }
                "abbrev" => {
                    // A tab separates keys that contain spaces (e.g. `до н.э.`).
                    let (key, val) = if let Some(tab) = rest.find('\t') {
                        (&rest[..tab], &rest[tab + 1..])
                    } else {
                        split_key_value(rest).ok_or_else(|| err("need: abbrev KEY EXPANSION"))?
                    };
                    let val = val.trim_start();
                    if val.trim().is_empty() {
                        return Err(err("empty abbreviation expansion"));
                    }
                    self.abbrev
                        .insert(key.to_lowercase(), val.trim().to_string());
                    applied += 1;
                }
                "number" => {
                    let (key, val) = split_key_value(rest)
                        .ok_or_else(|| err("need: number DIGITS EXPANSION"))?;
                    let key = key.trim().to_lowercase();
                    if key.parse::<f64>().is_err() {
                        return Err(err("number key must be numeric"));
                    }
                    if val.trim().is_empty() {
                        return Err(err("empty number expansion"));
                    }
                    self.numbers.insert(key, val.trim().to_string());
                    applied += 1;
                }
                other => return Err(err(&format!("unknown command '{other}'"))),
            }
        }
        Ok(applied)
    }

    pub fn load_file(&mut self, path: &Path) -> Result<usize, String> {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let n = self
            .parse_into(&text)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        self.loaded_files.push(path.to_path_buf());
        Ok(n)
    }

    pub fn load_dir(&mut self, dir: &Path) -> Result<usize, String> {
        if !dir.is_dir() {
            return Ok(0);
        }
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .map_err(|e| format!("read dir {}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|x| x.to_str())
                        .map(|x| x.eq_ignore_ascii_case("dict") || x.eq_ignore_ascii_case("txt"))
                        .unwrap_or(false)
            })
            .collect();
        paths.sort();
        let mut total = 0;
        for p in paths {
            total += self.load_file(&p)?;
        }
        Ok(total)
    }

    /// Load dictionaries for a voice pack: pack-local `dictionary/*.dict`
    /// followed by user layers from `LUMEN_DICTIONARY_FILE`,
    /// `LUMEN_DICTIONARY_DIR`, and the default XDG config directory.
    pub fn load_for_pack(pack_dir: &Path) -> Self {
        let mut d = Dictionary::new();
        // Built-in Russian core lexicon (stress, homographs, pronunciation
        // exceptions, abbreviations).  Pack and user dictionaries load
        // afterwards and override these rules.
        let _ = d.parse_into(include_str!("../../dicts/ru_core.dict"));
        let _ = d.load_dir(&pack_dir.join("dictionary"));
        if let Ok(file) = std::env::var("LUMEN_DICTIONARY_FILE") {
            for p in file.split(':').filter(|s| !s.is_empty()) {
                let _ = d.load_file(Path::new(p));
            }
        }
        if let Ok(dir) = std::env::var("LUMEN_DICTIONARY_DIR") {
            let _ = d.load_dir(Path::new(&dir));
        } else {
            let base = std::env::var("XDG_CONFIG_HOME")
                .map(PathBuf::from)
                .or_else(|_| std::env::var("HOME").map(|h| PathBuf::from(h).join(".config")))
                .unwrap_or_else(|_| PathBuf::from("."));
            let _ = d.load_dir(&base.join("voicego").join("voices"));
        }
        d
    }

    pub fn stress_for(&self, word: &str, prev: Option<&str>, next: Option<&str>) -> Option<usize> {
        let w = normalize_word(word);
        self.stress_for_normalized(&w, prev, next)
    }

    /// Stress lookup for a word already lowercased by the frontend.  Prev/next
    /// words are normalized lazily, so words without contextual rules avoid
    /// two temporary allocations on the hot path.
    pub fn stress_for_normalized(
        &self,
        lower: &str,
        prev: Option<&str>,
        next: Option<&str>,
    ) -> Option<usize> {
        let rules = self.stress.get(lower)?;
        let p = prev.map(normalize_word);
        let n = next.map(normalize_word);
        for r in rules.iter().rev() {
            let prev_ok = match &r.prev {
                None => true,
                Some(x) => p.as_deref() == Some(x.as_str()),
            };
            let next_ok = match &r.next {
                None => true,
                Some(x) => n.as_deref() == Some(x.as_str()),
            };
            if prev_ok && next_ok {
                return Some(r.vowel);
            }
        }
        None
    }

    pub fn phones_for(&self, word: &str) -> Option<&str> {
        self.phones.get(&normalize_word(word)).map(|s| s.as_str())
    }

    pub fn phones_for_normalized(&self, lower: &str) -> Option<&str> {
        self.phones.get(lower).map(|s| s.as_str())
    }

    pub fn expand_abbreviations(&self, text: &str) -> String {
        if self.abbrev.is_empty() {
            return text.to_string();
        }
        let mut out = text.to_string();
        let mut entries: Vec<(&String, &String)> = self.abbrev.iter().collect();
        // Longer keys first so "т.д." wins over ".".
        entries.sort_by(|a, b| b.0.chars().count().cmp(&a.0.chars().count()));
        let mut lower_hay = out.to_lowercase();
        for (key, val) in entries {
            if key.is_empty() || !lower_hay.contains(key.as_str()) {
                continue;
            }
            let next = replace_bounded_ci(&out, key, val);
            if next != out {
                out = next;
                lower_hay = out.to_lowercase();
            }
        }
        out
    }

    pub fn number_raw(&self, raw: &str) -> Option<&str> {
        self.numbers.get(&raw.to_lowercase()).map(|s| s.as_str())
    }

    pub fn number_override(&self, raw: &str, value: u64) -> Option<&str> {
        self.number_raw(raw)
            .or_else(|| self.numbers.get(&value.to_string()).map(|s| s.as_str()))
    }
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric()
}

/// Case-insensitive bounded replacement of `key` by `val`.  Boundaries are
/// non-alphanumeric characters; keys with punctuation (e.g. `т.д.`) work too.
#[inline]
fn lower_char(c: char) -> char {
    let mut it = c.to_lowercase();
    let first = it.next().unwrap_or(c);
    if it.next().is_some() {
        c
    } else {
        first
    }
}

fn replace_bounded_ci(haystack: &str, key: &str, val: &str) -> String {
    let h: Vec<char> = haystack.chars().collect();
    let k: Vec<char> = key.chars().collect();
    let kl: Vec<char> = key.to_lowercase().chars().collect();
    if k.is_empty() || kl.len() != k.len() || h.len() < k.len() {
        return haystack.to_string();
    }
    let mut out = String::with_capacity(haystack.len());
    let mut i = 0usize;
    while i < h.len() {
        let mut matched = false;
        if i + k.len() <= h.len() {
            let before_ok = i == 0 || {
                let prev = h[i - 1];
                if k[0].is_alphanumeric() {
                    !is_word_char(prev)
                } else {
                    prev.is_whitespace() || prev == ',' || prev == ';' || prev == '(' || prev == '«'
                }
            };
            let after_ok = i + k.len() == h.len() || {
                let nxt = h[i + k.len()];
                if k[k.len() - 1].is_alphanumeric() {
                    !is_word_char(nxt)
                } else {
                    nxt.is_whitespace() || nxt == ',' || nxt == ';' || nxt == ')' || nxt == '»'
                }
            };
            if before_ok && after_ok {
                let mut eq = true;
                for j in 0..kl.len() {
                    if lower_char(h[i + j]) != kl[j] {
                        eq = false;
                        break;
                    }
                }
                matched = eq;
            }
        }
        if matched {
            out.push_str(val);
            i += k.len();
        } else {
            out.push(h[i]);
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_override() {
        let mut d = Dictionary::new();
        d.parse_into("stress замок 0\nphones что S t o\nabbrev т.д. так далее\nnumber 42 ответ\n")
            .unwrap();
        assert_eq!(d.stress_for("замок", None, None), Some(0));
        assert_eq!(d.phones_for("Что"), Some("Sto"));
        assert_eq!(d.expand_abbreviations("и т.д. конец"), "и так далее конец");
        assert_eq!(d.number_override("42", 42), Some("ответ"));
    }

    #[test]
    fn homograph_context_and_last_wins() {
        let mut d = Dictionary::new();
        d.parse_into("stress замок 0\nstress замок 1 next=стоит\n")
            .unwrap();
        assert_eq!(d.stress_for("замок", None, Some("стоит")), Some(1));
        assert_eq!(d.stress_for("замок", None, Some("большой")), Some(0));
        d.parse_into("stress замок 2\n").unwrap();
        assert_eq!(d.stress_for("замок", None, Some("стоит")), Some(2));
    }
    #[test]
    fn builtin_core_dictionary_loaded() {
        let d = Dictionary::load_for_pack(Path::new("/nonexistent-voice-pack"));
        assert_eq!(d.stress_for("гулять", None, None), Some(1));
        assert_eq!(d.stress_for("уже", None, None), Some(1));
        assert_eq!(d.stress_for("интересную", None, None), Some(2));
        assert_eq!(d.stress_for("сегодня", None, None), Some(1));
        assert_eq!(d.stress_for("прекрасная", None, None), Some(1));
        assert_eq!(d.stress_for("прочитал", None, None), Some(2));
        assert_eq!(d.stress_for("парк", None, None), Some(0));
        assert_eq!(d.stress_for("замок", Some("дверной"), None), Some(1));
        assert_eq!(d.stress_for("замок", Some("каменный"), None), Some(0));
        assert!(d
            .expand_abbreviations("и до н.э. конец")
            .contains("до нашей эры"));
        assert_eq!(d.phones_for("шоссе"), Some("S^se"));
    }
}
