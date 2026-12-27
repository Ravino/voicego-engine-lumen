/*
 * Minimal C consumer for the stable lumen_tts C ABI (v1): lists voice
 * packs, renders a short phrase via S16LE callbacks at 22050 and 48000 Hz,
 * verifies callback-driven and pre-run cancellation, and checks error strings.
 *
 * Build/run via scripts/ffi_c_test.sh (links dist/lib/liblumen_tts.a).
 * Usage: ffi_smoke [voices_dir] [voice_id]
 */
#include "lumen_tts.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct acc {
    size_t samples;
    size_t bytes;
    size_t callbacks;
    uint32_t rate;
    int16_t peak;
    int calls;
    int stop_after;
    int bad_chunk;
};

static int on_pcm(void *userdata, const int16_t *samples, size_t count, uint32_t rate) {
    struct acc *a = (struct acc *)userdata;
    if (samples == NULL || count == 0 || count > 8192) {
        a->bad_chunk = 1;
        return 1;
    }
    if (a->callbacks == 0) {
        a->rate = rate;
    }
    for (size_t i = 0; i < count; i++) {
        int16_t v = samples[i];
        if (v < 0 ? -v > a->peak : v > a->peak) {
            a->peak = v < 0 ? (int16_t)-v : v;
        }
    }
    a->samples += count;
    a->bytes += count * sizeof(int16_t);
    a->callbacks++;
    a->calls++;
    if (a->stop_after > 0 && a->calls >= a->stop_after) {
        return 1;
    }
    return 0;
}

static int fail(const char *what, const char *err) {
    fprintf(stderr, "FAIL: %s%s%s\n", what, err && err[0] ? ": " : "", err ? err : "");
    return 1;
}

int main(int argc, char **argv) {
    const char *voices_dir = argc > 1 ? argv[1] : "dist/voice-packs";
    const char *voice = argc > 2 ? argv[2] : "yar_premium";
    char err[512];
    err[0] = '\0';

    if (lumen_tts_abi_version() != LUMEN_TTS_ABI_VERSION) {
        return fail("abi version mismatch", NULL);
    }
    printf("lumen_tts abi=%u version=%s presets=%s\n",
           lumen_tts_abi_version(), lumen_tts_version(), lumen_tts_preset_names());

    char *json = NULL;
    if (lumen_tts_list_voices(voices_dir, &json, err, sizeof(err)) != LUMEN_TTS_OK) {
        return fail("list_voices", err);
    }
    if (json == NULL) {
        return fail("list_voices returned NULL json", NULL);
    }
    if (strstr(json, "\"language\":\"ru\"") == NULL ||
        strstr(json, "\"yar_premium\"") == NULL ||
        strstr(json, "\"kira_premium\"") == NULL ||
        strstr(json, "\"mila_premium\"") == NULL ||
        strstr(json, "\"yar\"") == NULL ||
        strstr(json, "\"output_rates\":[22050,48000]") == NULL) {
        fprintf(stderr, "list json: %s\n", json);
        lumen_tts_string_free(json);
        return fail("list_voices: missing expected voice metadata", NULL);
    }
    printf("listed voices json bytes=%zu\n", strlen(json));
    lumen_tts_string_free(json);

    lumen_tts_engine *engine = lumen_tts_engine_new(voices_dir, NULL, err, sizeof(err));
    if (engine == NULL) {
        return fail("engine_new", err);
    }

    lumen_tts_params params;
    lumen_tts_params_init(&params);
    if (params.rate != 1.0f || params.tone != 1.0f || params.chunk_samples != 1024 ||
        params.output_rate != 0) {
        lumen_tts_engine_free(engine);
        return fail("params_init defaults", NULL);
    }
    params.voice = voice;
    params.text = "Привет! Это проверка C ABI.";
    params.preset = "warm";
    params.rate = 1.0f;
    params.pitch_semitones = 0.0f;
    params.chunk_samples = 512;

    lumen_tts_stream *stream = lumen_tts_stream_new(engine, &params, err, sizeof(err));
    if (stream == NULL) {
        lumen_tts_engine_free(engine);
        return fail("stream_new", err);
    }
    if (lumen_tts_stream_sample_rate(stream) != 22050) {
        lumen_tts_stream_free(stream);
        lumen_tts_engine_free(engine);
        return fail("stream sample_rate != 22050", NULL);
    }
    struct acc acc;
    memset(&acc, 0, sizeof(acc));
    err[0] = '\0';
    int rc = lumen_tts_stream_run(stream, on_pcm, &acc, err, sizeof(err));
    if (rc != LUMEN_TTS_OK) {
        lumen_tts_stream_free(stream);
        lumen_tts_engine_free(engine);
        return fail("stream_run 22050", err);
    }
    if (acc.bad_chunk || acc.rate != 22050 || acc.samples < 8000 || acc.callbacks < 2 ||
        acc.bytes != acc.samples * 2 || acc.peak == 0 ||
        acc.callbacks != (acc.samples + 511) / 512) {
        fprintf(stderr, "FAIL: 22050 output samples=%zu bytes=%zu callbacks=%zu rate=%u peak=%d bad=%d\n",
                acc.samples, acc.bytes, acc.callbacks, acc.rate, acc.peak, acc.bad_chunk);
        lumen_tts_stream_free(stream);
        lumen_tts_engine_free(engine);
        return 1;
    }
    printf("rendered 22050Hz: samples=%zu bytes=%zu callbacks=%zu chunk=512 rate=%u peak=%d\n",
           acc.samples, acc.bytes, acc.callbacks, acc.rate, acc.peak);
    size_t samples22 = acc.samples;
    lumen_tts_stream_free(stream);

    /* Callback-driven cancellation: one chunk then LUMEN_TTS_CANCELLED. */
    memset(&acc, 0, sizeof(acc));
    acc.stop_after = 1;
    stream = lumen_tts_stream_new(engine, &params, err, sizeof(err));
    if (stream == NULL) {
        lumen_tts_engine_free(engine);
        return fail("stream_new(cancel)", err);
    }
    rc = lumen_tts_stream_run(stream, on_pcm, &acc, err, sizeof(err));
    if (rc != LUMEN_TTS_CANCELLED || acc.callbacks != 1 || acc.samples != 512) {
        fprintf(stderr, "FAIL: callback cancel rc=%d callbacks=%zu samples=%zu\n",
                rc, acc.callbacks, acc.samples);
        lumen_tts_stream_free(stream);
        lumen_tts_engine_free(engine);
        return 1;
    }
    printf("callback cancel: rc=CANCELLED callbacks=%zu samples=%zu\n", acc.callbacks, acc.samples);
    lumen_tts_stream_free(stream);

    /* Explicit cancel before run. */
    memset(&acc, 0, sizeof(acc));
    stream = lumen_tts_stream_new(engine, &params, err, sizeof(err));
    if (stream == NULL) {
        lumen_tts_engine_free(engine);
        return fail("stream_new(pre-cancel)", err);
    }
    lumen_tts_stream_cancel(stream);
    rc = lumen_tts_stream_run(stream, on_pcm, &acc, err, sizeof(err));
    if (rc != LUMEN_TTS_CANCELLED || acc.callbacks != 0) {
        fprintf(stderr, "FAIL: pre-run cancel rc=%d callbacks=%zu\n", rc, acc.callbacks);
        lumen_tts_stream_free(stream);
        lumen_tts_engine_free(engine);
        return 1;
    }
    printf("pre-run cancel: rc=CANCELLED callbacks=0\n");
    lumen_tts_stream_free(stream);

    /* 48 kHz resampled streaming. */
    params.output_rate = 48000;
    stream = lumen_tts_stream_new(engine, &params, err, sizeof(err));
    if (stream == NULL) {
        lumen_tts_engine_free(engine);
        return fail("stream_new(48000)", err);
    }
    if (lumen_tts_stream_sample_rate(stream) != 48000) {
        lumen_tts_stream_free(stream);
        lumen_tts_engine_free(engine);
        return fail("stream sample_rate != 48000", NULL);
    }
    struct acc acc48;
    memset(&acc48, 0, sizeof(acc48));
    rc = lumen_tts_stream_run(stream, on_pcm, &acc48, err, sizeof(err));
    if (rc != LUMEN_TTS_OK || acc48.rate != 48000 || acc48.bad_chunk ||
        acc48.bytes != acc48.samples * 2) {
        fprintf(stderr, "FAIL: 48000 run rc=%d samples=%zu callbacks=%zu rate=%u\n",
                rc, acc48.samples, acc48.callbacks, acc48.rate);
        lumen_tts_stream_free(stream);
        lumen_tts_engine_free(engine);
        return 1;
    }
    double ratio = (double)acc48.samples / (double)samples22;
    double expect = 48000.0 / 22050.0;
    if (ratio < expect - 0.02 || ratio > expect + 0.02) {
        fprintf(stderr, "FAIL: 48k/22.05k length ratio %.4f vs %.4f\n", ratio, expect);
        lumen_tts_stream_free(stream);
        lumen_tts_engine_free(engine);
        return 1;
    }
    printf("rendered 48000Hz: samples=%zu bytes=%zu callbacks=%zu chunk=512 rate=%u ratio=%.3f\n",
           acc48.samples, acc48.bytes, acc48.callbacks, acc48.rate, ratio);
    lumen_tts_stream_free(stream);

    /* Unknown voice returns an error string and NULL handle. */
    params.output_rate = 0;
    params.voice = "does-not-exist";
    err[0] = '\0';
    stream = lumen_tts_stream_new(engine, &params, err, sizeof(err));
    if (stream != NULL || err[0] == '\0') {
        lumen_tts_stream_free(stream);
        lumen_tts_engine_free(engine);
        return fail("unknown voice should fail", err);
    }
    printf("unknown voice error: %s\n", err);

    lumen_tts_engine_free(engine);
    printf("ffi_smoke: OK\n");
    return 0;
}
