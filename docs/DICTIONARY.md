# Pluggable Russian dictionary files

Dictionary files are UTF-8 text, one directive per line.  `#` starts a
comment to end of line; blank lines are ignored.  All words/keys are matched
case-insensitively (Cyrillic included).  A malformed line fails the load with
the file name and line number.

## Built-in Russian core dictionary

The engine embeds `dicts/ru_core.dict` and parses it before any pack or user
layer.  The file is plain text and can be reviewed in the repository; no
external lexicon tables are needed at runtime.

Counts in this revision:

- 4,277 unique stressed words (4,734 `stress` directives, including
  inflection forms and proper names; `ё` remains automatically stressed as a
  fallback);
- 27 homograph words with 202 context-conditioned rules (`prev=`/`next=`)
  plus unconditional fallback rules (a later matching rule wins);
- 33 `phones` pronunciation exceptions (including `что-то`, `чего-нибудь`,
  `шоссе`, `яичница`, `скучный`, `ничего`, `кого`, `того`, `него`);
- 61 abbreviation expansions (keys containing spaces such as `до н.э.` use a
  tab separator);
- no built-in `number` overrides: the frontend number, date, time and
  percentage grammar produces the words and feeds them to the stress layer;
  `number` directives are available for user overrides.

Pack dictionaries and user layers load after the built-in dictionary and win.
A 7-sentence stress regression corpus is in `tools/stress_suite.txt`;
`lumen-tts --debug-phones` prints the per-phone stress flags.

## Commands

```text
stress WORD VOWEL_INDEX [prev=WORD] [next=WORD]
phones WORD CANONICAL_PHONES
abbrev KEY EXPANSION
number DIGITS EXPANSION
```

### `stress` - stress position and homographs

`VOWEL_INDEX` is zero-based among the vowel letters (`а е ё и о у ы э ю я`) of
`WORD`.  Optional `prev=` and `next=` conditions restrict the rule to a
neighbouring word (used for homographs).  A later matching rule wins.

```text
# Always stress the second syllable of "звонит".
stress звонит 1

# Homographs: "за́мок" (castle) vs "замо́к" (lock).
stress замок 0 next=стоит
stress замок 1 prev=на
```

### `phones` - pronunciation exception

Replaces the word's canonical phone string before per-voice symbol mapping.
Spaces in the value are ignored; uppercase stressed vowels mark stress (or a
leading `'` on a symbol forces stress).

```text
phones что S t o
phones шоссе S ^ s e
```

### `abbrev` - abbreviation expansion

Expands a key to a phrase that is re-fed to the frontend.  Keys with spaces
or punctuation may be written with a tab between key and expansion; otherwise
the first whitespace separates key and value.

```text
abbrev т.д. так далее
abbrev РФ Российская Федерация
```

### `number` - number spelling override

`DIGITS` must parse as a number; it can be a raw token (`2026`, `12,5`) or a
value.  The expansion replaces the default Russian number spelling.  This is
also used for date/time raw strings when present.

```text
number 2026 две тысячи двадцать шесть
number 42 сорок два
```

## Where files are loaded from

Resolution order (later layers override earlier ones):

1. Built-in `dicts/ru_core.dict` (compiled into the library).
2. Pack-local `dictionary/*.dict` and `dictionary/*.txt` (sorted by name).
3. `LUMEN_DICTIONARY_FILE` - colon-separated list of files, left to right.
4. `LUMEN_DICTIONARY_DIR` - directory of `*.dict`/`*.txt` (sorted by name).
5. If (4) is unset: `$XDG_CONFIG_HOME/voicego/voices` or
   `~/.config/voicego/voices` (the default user dictionary directory).
6. Explicit overlay, applied last:
   - CLI: `--dict FILE` and `--dict-dir DIR` in command-line order (later
     entries win); every explicit path must exist and be a file/dir, otherwise
     the CLI exits with an error.
   - Stable C ABI v1: `lumen_tts_engine_new(..., dict_dir, ...)` is the
     engine default overlay; a non-empty `params.dict_dir` on a stream
     **replaces** that engine default.  Each `dict_dir` value is one
     `.dict`/`.txt` file, one directory (sorted `*.dict`/`*.txt`), or a
     colon-separated list applied left to right (later wins).  Relative paths
     resolve against the process working directory at `engine_new` /
     `stream_new`.  Missing, non-file/dir, unreadable or malformed explicit
     paths fail immediately with an error naming the path (malformed content
     also includes file:line); a stream with a malformed dictionary fails in
     `lumen_tts_stream_new`.
   - Pull-based `lumen_session_*` API has no per-session dictionary option;
     it uses the built-in, pack and environment layers above (same as the CLI
     defaults before explicit `--dict`/`--dict-dir` overrides).

Built-in, pack and environment layers (`LUMEN_DICTIONARY_FILE` /
`LUMEN_DICTIONARY_DIR` / XDG) are loaded best-effort so a missing optional
user file never prevents voice loading; malformed explicit CLI/C ABI paths
are strict errors.  Relative paths in environment variables resolve against
the process working directory.

Example overlays live in `dicts/russian-extra.dict` and
`dicts/user-overrides.dict`.  CLI users can pass them directly:

```sh
lumen-tts --voice yar --text "Привет!" --dict dicts/user-overrides.dict --out out.wav
```

For overriding built-in abbreviation expansions through the default user
directory, name the file `*.dict` or `*.txt` inside
`~/.config/voicego/voices/`.  `lumen-tts --list-voices` does not require
dictionaries; synthesis opens the selected pack and applies its dictionary
layers.  The C ABI matrix (`tests/c/ffi_params.c`) verifies stress, homographs,
`phones`, `abbrev`, `number`, built-in overrides, file/dir/relative/colon-list
paths, load order, engine-default vs params override and missing/malformed
errors.

## Frontend behaviour beyond dictionaries

- Russian stress rules (suffix patterns and lexicon) with dictionary override.
- Numbers up to billions with gender/plural agreement, dates
  (`DD.MM.YYYY` -> ordinal day + genitive month + year + «года»), times
  (`HH:MM`), decimals (`запятая` + digits) and percentages.
- Punctuation produces pause durations; pauses >= 90 ms split phrases for
  declination and final question rise; selection treats pause boundaries
  (>= 60 ms) as `#` contexts.
- Question (`?`) final phrase gets a rising contour rendered on the last
  phones; statements keep natural phrase-final falling contours.
- Punctuation/characters not covered by the lexicon are ignored with a pause
  where appropriate; the engine is not a full morphological analyser.  Add
  `stress`/`phones` rules for domain names, surnames and proper nouns.
