/*
 * Streaming latency benchmark for the lumen_tts C ABI v1.
 * Measures first-chunk / total latency p50/p95, normal vs early_stream,
 * 22050/48000 Hz streaming output, callback cancellation and concurrent
 * lumen_tts_stream_cancel latency on short and long Russian texts.
 *
 * Build/run via scripts/stream_bench.sh [voices_dir] [voice_id] [reps].
 */
#include "lumen_tts.h"

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double pick(double *v, size_t n, double q) {
    qsort(v, n, sizeof(double), cmp_double);
    size_t idx = (size_t)llround((double)(n ? n - 1 : 0) * q);
    return v[idx];
}

typedef struct {
    size_t samples, callbacks;
    uint32_t rate, first_rate;
    double run0, first_ms;
    int first_set;
    int cancel_after;       /* callback index (1-based) to trigger cancel */
    int cancel_flag_mode;   /* 1: call stream_cancel + return 0; 0: return 1 */
    int cancel_triggered;
    double cancel_call_ms;
    lumen_tts_stream *stream;
} Run;

static int on_pcm(void *ud, const int16_t *pcm, size_t count, uint32_t rate) {
    Run *r = (Run *)ud;
    if (!pcm || count == 0) return 1;
    if (!r->first_set) {
        r->first_set = 1;
        r->first_ms = now_ms() - r->run0;
        r->first_rate = rate;
    }
    r->rate = rate;
    r->samples += count;
    r->callbacks++;
    if (r->cancel_after > 0 && (int)r->callbacks == r->cancel_after) {
        r->cancel_triggered = 1;
        r->cancel_call_ms = now_ms();
        if (r->cancel_flag_mode) {
            lumen_tts_stream_cancel(r->stream);
            return 0;
        }
        return 1;
    }
    return 0;
}

typedef struct {
    double create_ms, first_ms, total_ms, cancel_ms, dur_s;
    size_t samples, callbacks;
    uint32_t rate;
    int rc;
} Sample;

static Sample run_one(lumen_tts_engine *eng, lumen_tts_params *p,
                      int cancel_after, int cancel_flag_mode,
                      char *err, size_t errlen) {
    Sample s;
    memset(&s, 0, sizeof(s));
    double t0 = now_ms();
    lumen_tts_stream *st = lumen_tts_stream_new(eng, p, err, errlen);
    s.create_ms = now_ms() - t0;
    if (!st) { s.rc = -1; return s; }
    Run r;
    memset(&r, 0, sizeof(r));
    r.stream = st;
    r.cancel_after = cancel_after;
    r.cancel_flag_mode = cancel_flag_mode;
    r.run0 = now_ms();
    int rc = lumen_tts_stream_run(st, on_pcm, &r, err, errlen);
    double t_end = now_ms();
    s.rc = rc;
    s.samples = r.samples;
    s.callbacks = r.callbacks;
    s.rate = r.rate ? r.rate : r.first_rate;
    s.first_ms = r.first_set ? r.first_ms : t_end - r.run0;
    s.total_ms = t_end - r.run0;
    s.dur_s = s.rate ? (double)s.samples / (double)s.rate : 0.0;
    if (r.cancel_triggered) {
        /* Cancellation latency from the callback (or stream_cancel) to run return. */
        double lat = t_end - r.cancel_call_ms;
        s.cancel_ms = lat < 0.0 ? 0.0 : lat;
    }
    lumen_tts_stream_free(st);
    return s;
}

typedef struct {
    lumen_tts_stream *stream;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int go;
    double delay_ms;
    double cancel_call_ms;
    int called;
} CancelJob;

static void *cancel_thread(void *arg) {
    CancelJob *j = (CancelJob *)arg;
    pthread_mutex_lock(&j->mu);
    while (!j->go) pthread_cond_wait(&j->cv, &j->mu);
    pthread_mutex_unlock(&j->mu);
    struct timespec ts;
    ts.tv_sec = (time_t)(j->delay_ms / 1000.0);
    ts.tv_nsec = (long)((j->delay_ms - (double)ts.tv_sec * 1000.0) * 1e6);
    nanosleep(&ts, NULL);
    j->cancel_call_ms = now_ms();
    j->called = 1;
    lumen_tts_stream_cancel(j->stream);
    return NULL;
}

static Sample run_concurrent_cancel(lumen_tts_engine *eng, lumen_tts_params *p,
                                    double delay_ms, char *err, size_t errlen) {
    Sample s;
    memset(&s, 0, sizeof(s));
    lumen_tts_stream *st = lumen_tts_stream_new(eng, p, err, errlen);
    if (!st) { s.rc = -1; return s; }
    CancelJob job;
    memset(&job, 0, sizeof(job));
    job.stream = st;
    job.delay_ms = delay_ms;
    pthread_mutex_init(&job.mu, NULL);
    pthread_cond_init(&job.cv, NULL);
    pthread_t th;
    pthread_create(&th, NULL, cancel_thread, &job);
    Run r;
    memset(&r, 0, sizeof(r));
    r.stream = st;
    r.run0 = now_ms();
    pthread_mutex_lock(&job.mu);
    job.go = 1;
    pthread_cond_signal(&job.cv);
    pthread_mutex_unlock(&job.mu);
    int rc = lumen_tts_stream_run(st, on_pcm, &r, err, errlen);
    double t_end = now_ms();
    pthread_join(th, NULL);
    s.rc = rc;
    s.total_ms = t_end - r.run0;
    s.first_ms = r.first_set ? r.first_ms : s.total_ms;
    s.cancel_ms = job.called ? (t_end - job.cancel_call_ms) : 0.0;
    if (s.cancel_ms < 0.0) s.cancel_ms = 0.0;
    pthread_cond_destroy(&job.cv);
    pthread_mutex_destroy(&job.mu);
    lumen_tts_stream_free(st);
    return s;
}

static void bench_combo(lumen_tts_engine *eng, const char *voice, const char *label,
                        const char *text, uint32_t out_rate, uint32_t flags,
                        int reps, char *err, size_t errlen) {
    lumen_tts_params p;
    lumen_tts_params_init(&p);
    p.voice = voice;
    p.text = text;
    p.flags = flags;
    p.output_rate = out_rate;
    p.chunk_samples = 1024;
    double *first = malloc((size_t)reps * sizeof(double));
    double *total = malloc((size_t)reps * sizeof(double));
    double *create = malloc((size_t)reps * sizeof(double));
    size_t n = 0;
    for (int i = 0; i < reps + 2; i++) {
        Sample s = run_one(eng, &p, 0, 0, err, errlen);
        if (s.rc != LUMEN_TTS_OK) {
            fprintf(stderr, "FAIL: bench %s %s rc=%d err=%s\n", label, voice, s.rc, err);
            exit(1);
        }
        if (i < 2) continue; /* warmup */
        first[n] = s.first_ms;
        total[n] = s.total_ms;
        create[n] = s.create_ms;
        n++;
    }
    double f50 = pick(first, n, 0.50), f95 = pick(first, n, 0.95);
    double t50 = pick(total, n, 0.50), t95 = pick(total, n, 0.95);
    double c50 = pick(create, n, 0.50);
    /* run one full rep for duration/rate metadata */
    Sample meta = run_one(eng, &p, 0, 0, err, errlen);
    double rtf = meta.total_ms > 0 ? meta.dur_s / (meta.total_ms / 1000.0) : 0.0;
    printf("%-6s %-12s rate=%u early=%d reps=%d dur=%.3fs create_p50=%.2f first_ms p50=%.2f p95=%.2f total_ms p50=%.2f p95=%.2f rtf=%.0fx\n",
           label, voice, out_rate, flags ? 1 : 0, reps, meta.dur_s, c50, f50, f95, t50, t95, rtf);
    free(first); free(total); free(create);
}

static void bench_cancel(lumen_tts_engine *eng, const char *voice, const char *label,
                         const char *text, uint32_t flags, int reps,
                         char *err, size_t errlen) {
    lumen_tts_params p;
    lumen_tts_params_init(&p);
    p.voice = voice;
    p.text = text;
    p.flags = flags;
    p.chunk_samples = 1024;
    double *ret = malloc((size_t)reps * sizeof(double));
    double *flag = malloc((size_t)reps * sizeof(double));
    for (int i = 0; i < reps; i++) {
        Sample a = run_one(eng, &p, 1, 0, err, errlen);
        Sample b = run_one(eng, &p, 1, 1, err, errlen);
        if (a.rc != LUMEN_TTS_CANCELLED || b.rc != LUMEN_TTS_CANCELLED) {
            fprintf(stderr, "FAIL: cancel %s %s rc=%d/%d err=%s\n", label, voice, a.rc, b.rc, err);
            exit(1);
        }
        ret[i] = a.cancel_ms;
        flag[i] = b.cancel_ms;
    }
    double r50 = pick(ret, (size_t)reps, 0.50), r95 = pick(ret, (size_t)reps, 0.95);
    double f50 = pick(flag, (size_t)reps, 0.50), f95 = pick(flag, (size_t)reps, 0.95);
    printf("cancel %-6s %-12s early=%d callback_return_ms p50=%.3f p95=%.3f stream_cancel_ms p50=%.3f p95=%.3f\n",
           label, voice, flags ? 1 : 0, r50, r95, f50, f95);
    free(ret); free(flag);
}

int main(int argc, char **argv) {
    const char *voices_dir = argc > 1 ? argv[1] : "dist/voice-packs";
    const char *voice = argc > 2 ? argv[2] : "yar_premium";
    int short_reps = argc > 3 ? atoi(argv[3]) : 25;
    int long_reps = argc > 4 ? atoi(argv[4]) : 15;
    char err[512];
    err[0] = '\0';

    const char *short_text =
        "Сегодня прекрасная погода, и мы пойдём гулять в парк после обеда.";
    const char *long_text =
        "Здравствуйте! Сегодня двадцать седьмое декабря две тысячи двадцать шестого года. "
        "На улице минус пять градусов, а вечером ожидается небольшой снег и сильный ветер. "
        "Мне нужно узнать точное время, пожалуйста, подскажите, который сейчас час. "
        "После обеда мы пойдём гулять в парк, если погода останется хорошей. "
        "Потом мы вернёмся домой и будем пить горячий чай с лимоном и мёдом. "
        "Завтра утром нужно рано встать и успеть на первый поезд в центр города. "
        "Вечером мы посмотрим интересный фильм и обсудим все новости этого дня. "
        "В выходные друзья пригласили нас на дачу, где уже расцвели яблони и сирень. "
        "Мы возьмём с собой книги, тёплую одежду и небольшой термос с кофе. "
        "Пожалуйста, не забудьте закрыть окно перед выходом из дома!";

    lumen_tts_engine *eng = lumen_tts_engine_new(voices_dir, NULL, err, sizeof(err));
    if (!eng) { fprintf(stderr, "engine_new failed: %s\n", err); return 1; }
    printf("ffi_stream_bench voice=%s short_reps=%d long_reps=%d\n", voice, short_reps, long_reps);
    const uint32_t rates[2] = {22050, 48000};
    for (int r = 0; r < 2; r++) {
        bench_combo(eng, voice, "short", short_text, rates[r], 0, short_reps, err, sizeof(err));
        bench_combo(eng, voice, "short", short_text, rates[r], LUMEN_TTS_PARAM_EARLY_STREAM, short_reps, err, sizeof(err));
    }
    for (int r = 0; r < 2; r++) {
        bench_combo(eng, voice, "long", long_text, rates[r], 0, long_reps, err, sizeof(err));
        bench_combo(eng, voice, "long", long_text, rates[r], LUMEN_TTS_PARAM_EARLY_STREAM, long_reps, err, sizeof(err));
    }
    for (int r = 0; r < 2; r++) {
        lumen_tts_params p;
        lumen_tts_params_init(&p);
        p.voice = voice; p.text = long_text; p.output_rate = rates[r];
        p.chunk_samples = 1024;
        double *first = malloc((size_t)long_reps * sizeof(double));
        double *total = malloc((size_t)long_reps * sizeof(double));
        size_t n = 0;
        for (int i = 0; i < long_reps + 1; i++) {
            Sample s = run_concurrent_cancel(eng, &p, 1.0, err, sizeof(err));
            if (s.rc != LUMEN_TTS_CANCELLED) {
                fprintf(stderr, "FAIL: concurrent cancel rc=%d err=%s\n", s.rc, err);
                exit(1);
            }
            if (i == 0) continue;
            first[n] = s.cancel_ms; total[n] = s.total_ms; n++;
        }
        printf("cancel_concurrent long %-12s rate=%u early=0 delay=1.0ms cancel_ms p50=%.2f p95=%.2f run_total_ms p50=%.2f p95=%.2f\n",
               voice, rates[r], pick(first, n, 0.50), pick(first, n, 0.95),
               pick(total, n, 0.50), pick(total, n, 0.95));
        free(first); free(total);
        lumen_tts_params_init(&p);
        p.voice = voice; p.text = long_text; p.output_rate = rates[r];
        p.flags = LUMEN_TTS_PARAM_EARLY_STREAM;
        p.chunk_samples = 1024;
        first = malloc((size_t)long_reps * sizeof(double));
        total = malloc((size_t)long_reps * sizeof(double));
        n = 0;
        for (int i = 0; i < long_reps + 1; i++) {
            Sample s = run_concurrent_cancel(eng, &p, 1.0, err, sizeof(err));
            if (s.rc != LUMEN_TTS_CANCELLED) {
                fprintf(stderr, "FAIL: concurrent early cancel rc=%d err=%s\n", s.rc, err);
                exit(1);
            }
            if (i == 0) continue;
            first[n] = s.cancel_ms; total[n] = s.total_ms; n++;
        }
        printf("cancel_concurrent long %-12s rate=%u early=1 delay=1.0ms cancel_ms p50=%.2f p95=%.2f run_total_ms p50=%.2f p95=%.2f\n",
               voice, rates[r], pick(first, n, 0.50), pick(first, n, 0.95),
               pick(total, n, 0.50), pick(total, n, 0.95));
        free(first); free(total);
    }
    bench_cancel(eng, voice, "short", short_text, 0, short_reps > 15 ? 15 : short_reps, err, sizeof(err));
    bench_cancel(eng, voice, "short", short_text, LUMEN_TTS_PARAM_EARLY_STREAM, short_reps > 15 ? 15 : short_reps, err, sizeof(err));
    bench_cancel(eng, voice, "long", long_text, 0, long_reps, err, sizeof(err));
    bench_cancel(eng, voice, "long", long_text, LUMEN_TTS_PARAM_EARLY_STREAM, long_reps, err, sizeof(err));
    lumen_tts_engine_free(eng);
    return 0;
}
