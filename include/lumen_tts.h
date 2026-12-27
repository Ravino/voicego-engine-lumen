/*
 * lumen_tts.h — C ABI for the lumen-tts speech synthesis engine.
 *
 * This header carries TWO interfaces:
 *   1. Stable streaming C ABI v1 (`lumen_tts_*`, recommended for C,
 *      C++ and cgo consumers).  Hand-written and versioned independently of
 *      the Rust crate.
 *   2. Pull-based f32 API (`lumen_session_*`, kept for existing consumers).
 *
 * No voice data is embedded.  Voice packs are loaded from `voices_dir`
 * (NULL/"" = `LUMEN_VOICES_DIR`, else XDG user data default); packs are
 * directories containing `manifest.json`, `index.bin`, `corpus.pcm` and an
 * optional `dictionary/` (for example `dist/voice-packs/<pack>` or a user voices
 * directory).  No third-party TTS libraries are linked.
 *
 * Output format (stable ABI)
 * --------------------------
 * PCM callbacks receive mono signed 16-bit little-endian samples at
 * `lumen_tts_stream_sample_rate()` (22050 Hz native, or 48000 Hz when
 * requested via `params.output_rate`).  Each callback gives `sample_count`
 * samples (2 bytes each); the pointer is only valid during the call.  Samples
 * are not peak-normalised by default and include the engine's gentle default
 * polish stage.  Set `LUMEN_TTS_PARAM_NORMALIZE` to normalize the utterance
 * to 0.92 peak, or use `volume` as a linear gain (default 1.0, recommended
 * 0..2; gains above 1 pass through a soft ceiling approaching 0.995 full scale
 * so S16 output never hard clips).  `params_init` is mandatory before changing
 * fields; see the parameter reference table in `docs/API.md`.
 *
 * Threading model
 * ---------------
 * - An engine handle is shared read-only across streams; its internal
 *   voice/dictionary caches are mutex-protected.
 * - A stream is owned by ONE synthesis consumer: call
 *   `lumen_tts_stream_run()` from one thread.  `lumen_tts_stream_cancel()`
 *   may be called concurrently from any other thread while run is running;
 *   callback return non-zero also requests cancellation immediately.
 * - Separate streams render independently and may run in parallel.
 * - Free a stream only after run() has returned (or if run was never called)
 *   and no cancel() call is in flight.  Streams retain the engine internally,
 *   so freeing the engine early is memory-safe, though freeing after streams
 *   is recommended.
 * - No function panics across the ABI boundary; errors are written to the
 *   caller-provided `err` buffer and are also available thread-locally via
 *   `lumen_tts_last_error()`.
 */
#ifndef LUMEN_TTS_H
#define LUMEN_TTS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LUMEN_TTS_ABI_VERSION 1u

typedef enum lumen_tts_status {
    LUMEN_TTS_OK = 0,        /* finished normally */
    LUMEN_TTS_ERR = 1,       /* invalid argument, missing pack, synth error */
    LUMEN_TTS_CANCELLED = 2  /* callback returned non-zero or stream_cancel() */
} lumen_tts_status;

/* lumen_tts_params.flags bits */
#define LUMEN_TTS_PARAM_VOLUME_SET     0x1u  /* honour volume==0.0 as mute */
#define LUMEN_TTS_PARAM_NORMALIZE      0x2u  /* normalize utterance peak to 0.92 */
#define LUMEN_TTS_PARAM_FORMANT_SET    0x10u /* force formant_shift override */
#define LUMEN_TTS_PARAM_BRIGHTNESS_SET 0x20u /* force brightness_db override */
#define LUMEN_TTS_PARAM_WARMTH_SET     0x40u /* force warmth_db override */
#define LUMEN_TTS_PARAM_RESONANCE_SET  0x80u /* force resonance_db override */
#define LUMEN_TTS_PARAM_BREATH_SET     0x100u /* force breathiness override */
#define LUMEN_TTS_PARAM_EARLY_STREAM   0x200u /* phrase-wise lazy selection/emission;
                                                     lower first-chunk latency on long text;
                                                     duration may differ ~0.3-2.5% from offline
                                                     depending on pause/phrase split */

/*
 * Request parameters for lumen_tts_stream_new().
 * Callers MUST zero-initialise the struct and call
 * lumen_tts_params_init(&params); future ABI versions may append fields.
 * Strings are UTF-8 and may be NULL ("not set").  Non-default style values
 * override the named preset even without their flag bits; flag bits force an
 * override (including setting a style value back to neutral).
 */
typedef struct lumen_tts_params {
    uint32_t struct_size;       /* sizeof(lumen_tts_params) */
    uint32_t flags;             /* LUMEN_TTS_PARAM_* */
    const char *voice;          /* pack id/name/frontend; NULL/"" = first pack */
    const char *text;           /* UTF-8 text; must be non-NULL (may be empty) */
    const char *dict_dir;       /* explicit dictionary overlay: a .dict/.txt file,
                                   a directory (sorted *.dict, *.txt), or a
                                   ':'-separated list applied in order (later
                                   wins); relative paths resolve at stream_new;
                                   non-empty replaces the engine_new default;
                                   missing/malformed path fails stream_new */
    const char *preset;         /* timbre preset: neutral, warm, bright, soft,
                                   young, deep, radio, resonant, whisper, velvet,
                                   warmbreath, softlow (aliases: smooth=velvet,
                                   warm+breath/warm-breath/warm_breath=warmbreath,
                                   soft+low/soft-low/soft_low=softlow,
                                   none/default/neutral; youthful=young);
                                   NULL/"" = neutral */
    const char *persona;        /* alias for preset, used when preset is NULL/"" */
    float rate;                 /* speech rate; <=0/non-finite = 1.0, clamp [0.25,8];
                                   1.0 = natural pace; recommended [0.25,4]
                                   (floor-limited speed saturates ~3.2-3.4x) */
    float pitch_semitones;      /* pitch offset in semitones; clamp [-12,12]
                                   (effective PSOLA range); recommended [-6,6] */
    float tone;                 /* voice tone; <=0/non-finite = 1.0, clamp [0.5,2];
                                   maps to (tone-1)*2 semitones around pitch */
    float volume;               /* linear gain; default 1.0; 0.0 only mutes when
                                   LUMEN_TTS_PARAM_VOLUME_SET is set; clamp
                                   [0,4]; recommended [0,2]; >1 soft-ceil ~0.995 */
    float formant_shift;        /* formant factor; default 1.0, clamp [0.75,1.35];
                                   recommended [0.85,1.15] */
    float brightness_db;        /* high shelf ~4.5 kHz; default 0, clamp [-12,12];
                                   recommended [-6,6] */
    float warmth_db;            /* low shelf ~250 Hz; default 0, clamp [-12,12];
                                   recommended [-6,6] */
    float resonance_db;         /* peaking ~2.8 kHz Q1.2; default 0, clamp [-12,12];
                                   recommended [-6,6] */
    float breathiness;          /* 0..1 band-limited aspiration (300-2500 Hz);
                                   default 0; recommended [0,0.5] */
    float dsp_smooth;           /* 0..1 classical spectral smoother; >0 buffers
                                   the utterance; recommended [0,0.5] */
    float duration_scale;       /* unit duration scaling; <=0/non-finite = 1.15
                                   (calibrated default; subtle above ~1.5);
                                   use rate for tempo, not this; clamp [0.25,4] */
    uint32_t output_rate;       /* 0/native (22050 for shipped packs), 22050, or
                                   48000 Hz; other values fail stream_new */
    uint32_t chunk_samples;     /* max samples per callback; 0 = 1024, clamp
                                   [64,8192]; full chunks except final partial */
    uint32_t threads;           /* selection threads; 0 = engine default
                                   (available CPUs capped at 8); output is
                                   deterministic/identical for any value */
    uint32_t beam_width;        /* 0 = default 32, clamp [1,256] */
    uint32_t top_k;             /* 0 = default 160, clamp [1,1024] */
    uint32_t crossfade_samples; /* 0 = default 64, clamp [2,4096] */
} lumen_tts_params;

/*
 * PCM callback: `samples` holds `sample_count` mono S16LE samples at
 * `sample_rate` (one channel; sample_count counts samples, not bytes).
 * Return 0 to continue; return non-zero to stop synthesis (stream returns
 * LUMEN_TTS_CANCELLED).  The pointer is valid only for this call.
 */
typedef int (*lumen_tts_pcm_cb)(void *userdata,
                                    const int16_t *samples,
                                    size_t sample_count,
                                    uint32_t sample_rate);

typedef struct lumen_tts_engine lumen_tts_engine;
typedef struct lumen_tts_stream lumen_tts_stream;

/* Returns LUMEN_TTS_ABI_VERSION compiled into the library. */
uint32_t lumen_tts_abi_version(void);

/* Returns the library version as a static NUL-terminated string. */
const char *lumen_tts_version(void);

/* Returns comma-separated canonical timbre preset names as a static string:
 * neutral,warm,bright,soft,young,deep,radio,resonant,whisper,velvet,
 * warmbreath,softlow (aliases are accepted by preset/persona). */
const char *lumen_tts_preset_names(void);

/* Last error message on this thread (do not free; NULL if none). */
const char *lumen_tts_last_error(void);

/* Initialises *params with v1 defaults (rate=1, neutral style, duration_scale
 * 1.15, 1024 chunks).  MANDATORY: call it before setting fields; stream_new
 * rejects structs whose struct_size is smaller than the v1 layout. */
void lumen_tts_params_init(lumen_tts_params *params);

/*
 * Creates an engine bound to voices_dir (NULL/"" = default voices root) and
 * an optional default dictionary overlay (NULL/"" = none): a .dict/.txt file,
 * a directory, or a ':'-separated list (relative paths resolve in the current
 * working directory).  Layers load after built-in/pack/env dictionaries in
 * order; later wins.  A stream params.dict_dir, when non-empty, replaces this
 * engine default.  Returns NULL on failure (including missing path) and writes
 * a message to err (if err != NULL).
 */
lumen_tts_engine *lumen_tts_engine_new(const char *voices_dir,
                                               const char *dict_dir,
                                               char *err, size_t errlen);
void lumen_tts_engine_free(lumen_tts_engine *engine);

/*
 * Lists voice packs in voices_dir (NULL/"" = default voices root) as a JSON
 * array of objects:
 *   [{"id":"yar_premium","name":"...","display_name":"...",
 *     "language":"ru","locale":"ru-RU","sample_rate":22050,
 *     "output_rates":[22050,48000],"frontend":"yar",
 *     "license":"...","provenance":"...","dir":"..."}, ...]
 * Includes base (`yar`, `kira`, `mila`) and premium (`*_premium`) packs
 * when present.  Returns LUMEN_TTS_OK and stores a
 * NUL-terminated string in *json_out (release with lumen_tts_string_free())
 * or an error status with a message in err.  Malformed pack directories are
 * ignored when other valid packs exist; an unreadable/empty-with-errors root
 * returns an error.
 */
lumen_tts_status lumen_tts_list_voices(const char *voices_dir,
                                              char **json_out,
                                              char *err, size_t errlen);

/* Frees a string returned by lumen_tts_list_voices(). NULL is a no-op. */
void lumen_tts_string_free(char *s);

/*
 * Creates a synthesis stream for params (struct_size/params_init, voice,
 * preset/persona, dictionary paths, output_rate and style values are validated
 * here).  Returns NULL on failure and writes a message to err, also mirrored
 * by lumen_tts_last_error().  Empty text is valid and produces zero
 * callbacks on run.  LUMEN_TTS_PARAM_EARLY_STREAM selects/renders phrase by
 * phrase at pause boundaries (>=90 ms): the first PCM callback can arrive
 * before later phrases are selected.  The default whole-utterance path remains
 * sample-identical to offline synthesis; early mode is opt-in because
 * phrase-wise selection can change total duration slightly (~0.3-2.5%
 * depending on pause/phrase split; typically <1% on long text).
 */
lumen_tts_stream *lumen_tts_stream_new(lumen_tts_engine *engine,
                                               const lumen_tts_params *params,
                                               char *err, size_t errlen);

/* Negotiated output sample rate (22050 or 48000) of the stream; 0 for NULL. */
uint32_t lumen_tts_stream_sample_rate(const lumen_tts_stream *stream);

/*
 * Renders the stream synchronously, invoking cb for each mono S16LE chunk
 * (up to params.chunk_samples samples, final chunk may be shorter).  May be
 * called at most once per stream.  Returns LUMEN_TTS_OK at natural end,
 * LUMEN_TTS_CANCELLED if cancelled (via callback return or
 * lumen_tts_stream_cancel), LUMEN_TTS_ERR on failure.
 */
lumen_tts_status lumen_tts_stream_run(lumen_tts_stream *stream,
                                              lumen_tts_pcm_cb cb,
                                              void *userdata,
                                              char *err, size_t errlen);

/*
 * Requests cancellation of an in-flight stream from any thread.  Safe to call
 * concurrently with lumen_tts_stream_run(); idempotent.
 */
void lumen_tts_stream_cancel(lumen_tts_stream *stream);

/* Frees a stream after run() has returned (or if run was never called). */
void lumen_tts_stream_free(lumen_tts_stream *stream);

/* -------------------------------------------------------------------------
 * Pull-based f32 API (kept for existing consumers).
 *
 * Streaming output is mono float PCM at the sample rate returned by the
 * session; it is not peak-normalised.  All strings returned by the library
 * must be freed with lumen_string_free(); lumen_last_error() is
 * thread-local and valid until the next error on that thread.
 * ------------------------------------------------------------------------- */

typedef struct LumenOptions {
    float rate;              /* 1.0 = normal; clamped to [0.25, 8.0] */
    float pitch_semitones;   /* accepted [-24, 24]; effective PSOLA clamp [-12, 12] */
    float tone;              /* [0.5, 2.0] */
    const char *preset;      /* optional preset name */
    float formant_shift;     /* style_mask bit 0: 0.75..1.35 */
    float brightness_db;     /* style_mask bit 1: +-12 dB high shelf */
    float warmth_db;         /* style_mask bit 2: +-12 dB low shelf */
    float resonance_db;      /* style_mask bit 3: +-12 dB @2.8 kHz */
    float breathiness;       /* style_mask bit 4: 0..1 */
    uint32_t style_mask;     /* 1 formant, 2 brightness, 4 warmth, 8 resonance, 16 breath */
    int32_t normalize;       /* reserved for offline compat */
    uint32_t threads;        /* 0 = default */
    uint32_t beam_width;     /* 0 = default 32 */
    uint32_t top_k;          /* 0 = default 160 */
    uint32_t crossfade_samples; /* 0 = default 64 */
    float duration_scale;    /* 0 = default 1.0 */
} LumenOptions;

typedef struct LumenSession LumenSession;

void lumen_options_default(LumenOptions *opts);
const char *lumen_last_error(void);
void lumen_string_free(char *s);

/* JSON: {"packs":[{"id","name","locale","frontend","license","provenance","dir"}],"errors":[...]} */
char *lumen_list_packs(const char *voices_dir);

/* Stream mono f32 PCM. Returns NULL on error (see lumen_last_error). */
LumenSession *lumen_session_new(const char *voices_dir,
                                        const char *voice_id,
                                        const char *text,
                                        const LumenOptions *opts);
uint32_t lumen_session_sample_rate(const LumenSession *s);
/* Returns samples written (>0), 0 = done/cancelled, -1 = error. */
int32_t lumen_session_next(LumenSession *s, float *out, uint32_t max_samples);
void lumen_session_cancel(LumenSession *s);
void lumen_session_free(LumenSession *s);

#ifdef __cplusplus
}
#endif
#endif /* LUMEN_TTS_H */
