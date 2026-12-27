/*
 * End-to-end parameter/dictionary verification for the lumen_tts C ABI v1.
 * Tests every public parameter through the stable C ABI and checks:
 *  - measurable expected audio changes (duration, F0, gain, spectrum, rate)
 *  - deterministic/contract properties (chunk sizes, threads, aliases)
 *  - artifacts stay bounded (finite, peak < full scale, no hard clipping)
 *  - dictionaries (stress/homographs/phones/abbrev/number, file/dir/relative,
 *    override order, malformed/missing errors)
 *  - all six pack voices and voice metadata.
 *
 * Build/run via scripts/ffi_c_test.sh.  Usage: ffi_params [voices_dir]
 */
#include "lumen_tts.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define PI 3.14159265358979323846

static int failures = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { fprintf(stderr, "FAIL: "); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); failures++; } \
} while (0)

typedef struct {
    int16_t *s;
    size_t n, cap, callbacks, bytes;
    uint32_t rate, first_rate;
    int calls;
    int bad;
    int stop_after;
    int max_chunk;
    double t0_ms, first_ms, total_ms;
} Buf;

static void buf_free(Buf *b) { free(b->s); memset(b, 0, sizeof(*b)); }
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int on_pcm(void *ud, const int16_t *samples, size_t count, uint32_t rate) {
    Buf *b = (Buf *)ud;
    if (samples == NULL || count == 0) { b->bad = 1; return 1; }
    if (b->callbacks == 0) { b->first_rate = rate; b->first_ms = now_ms() - b->t0_ms; }
    b->rate = rate;
    if (b->callbacks == 0 || (int)count > b->max_chunk) b->max_chunk = (int)count;
    if (b->n + count > b->cap) {
        size_t nc = b->cap ? b->cap : 65536;
        while (nc < b->n + count) nc *= 2;
        int16_t *ns = (int16_t *)realloc(b->s, nc * sizeof(int16_t));
        if (!ns) { b->bad = 1; return 1; }
        b->s = ns; b->cap = nc;
    }
    memcpy(b->s + b->n, samples, count * sizeof(int16_t));
    b->n += count; b->bytes += count * 2; b->callbacks++; b->calls++;
    if (b->stop_after > 0 && b->calls >= b->stop_after) return 1;
    return 0;
}

static int render(lumen_tts_engine *eng, lumen_tts_params *p, Buf *b, char *err, size_t errlen) {
    memset(b, 0, sizeof(*b));
    err[0] = '\0';
    lumen_tts_stream *s = lumen_tts_stream_new(eng, p, err, errlen);
    if (!s) return -1;
    uint32_t sr = lumen_tts_stream_sample_rate(s);
    b->t0_ms = now_ms();
    int rc = lumen_tts_stream_run(s, on_pcm, b, err, errlen);
    b->total_ms = now_ms() - b->t0_ms;
    b->rate = rc == LUMEN_TTS_OK ? b->rate : b->rate;
    if (b->first_rate == 0) b->first_rate = sr;
    lumen_tts_stream_free(s);
    if (rc != LUMEN_TTS_OK) return rc == LUMEN_TTS_CANCELLED ? -2 : -3;
    return 0;
}

static double buf_rms(const Buf *b) {
    if (!b->n) return 0.0;
    double e = 0.0;
    for (size_t i = 0; i < b->n; i++) { double v = b->s[i] / 32768.0; e += v * v; }
    return sqrt(e / (double)b->n);
}
static double buf_peak(const Buf *b) {
    int m = 0;
    for (size_t i = 0; i < b->n; i++) { int a = b->s[i] < 0 ? -(int)b->s[i] : b->s[i]; if (a > m) m = a; }
    return m / 32768.0;
}
static size_t hard_clip_count(const Buf *b) {
    size_t n = 0;
    for (size_t i = 0; i < b->n; i++) if (b->s[i] == 32767 || b->s[i] == -32768) n++;
    return n;
}
static double diff_rms(const Buf *a, const Buf *b) {
    if (a->n != b->n) return 99.0;
    double e = 0.0;
    for (size_t i = 0; i < a->n; i++) {
        double d = (a->s[i] - b->s[i]) / 32768.0;
        e += d * d;
    }
    return sqrt(e / (double)(a->n ? a->n : 1));
}
static int same_pcm(const Buf *a, const Buf *b) {
    return a->n == b->n && (a->n == 0 || memcmp(a->s, b->s, a->n * 2) == 0);
}
static double f0_est(const Buf *b) {
    size_t fl = 2048, hop = 2048;
    double vals[256]; int nv = 0;
    for (size_t st = 0; st + fl <= b->n && nv < 256; st += hop) {
        double e = 0.0;
        for (size_t i = 0; i < fl; i++) { double v = b->s[st + i] / 32768.0; e += v * v; }
        if (sqrt(e / fl) < 0.02) continue;
        double cs[501]; double best = 0.0; int best_lag = 0;
        for (int lag = 40; lag <= 500; lag++) {
            double num = 0.0, ea = 0.0, eb = 0.0;
            for (size_t i = 0; i + lag < fl; i += 2) {
                double x = b->s[st + i], y = b->s[st + i + lag];
                num += x * y; ea += x * x; eb += y * y;
            }
            double c = num / (sqrt(ea * eb) + 1e-12);
            cs[lag] = c;
            if (c > best) { best = c; best_lag = lag; }
        }
        if (best > 0.5 && best_lag > 0) {
            double l = best_lag;
            if (best_lag > 40 && best_lag < 500) {
                double den = cs[best_lag - 1] - 2.0 * cs[best_lag] + cs[best_lag + 1];
                if (fabs(den) > 1e-12) {
                    double dl = 0.5 * (cs[best_lag - 1] - cs[best_lag + 1]) / den;
                    if (fabs(dl) < 0.5) l += dl;
                }
            }
            vals[nv++] = (double)b->rate / l;
        }
    }
    if (!nv) return 0.0;
    /* insertion sort */
    for (int i = 1; i < nv; i++) {
        double v = vals[i]; int j = i - 1;
        while (j >= 0 && vals[j] > v) { vals[j + 1] = vals[j]; j--; }
        vals[j + 1] = v;
    }
    return vals[nv / 2];
}

static void fft512(double *re, double *im) {
    const int n = 512;
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { double t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (int len = 2; len <= n; len <<= 1) {
        double ang = -2.0 * PI / len, c = cos(ang), s = sin(ang);
        for (int i = 0; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (int k = 0; k < len / 2; k++) {
                int a = i + k, b = a + len / 2;
                double ur = re[a], ui = im[a];
                double vr = re[b] * wr - im[b] * wi;
                double vi = re[b] * wi + im[b] * wr;
                re[a] = ur + vr; im[a] = ui + vi;
                re[b] = ur - vr; im[b] = ui - vi;
                double nwr = wr * c - wi * s;
                wi = wr * s + wi * c;
                wr = nwr;
            }
        }
    }
}

typedef struct {
    double low, mid, res, high, total, flat, centroid;
} Spec;

static Spec spectrum(const Buf *b) {
    const int n = 512;
    double win[512];
    for (int i = 0; i < n; i++) win[i] = 0.5 - 0.5 * cos(2.0 * PI * i / (n - 1));
    double low = 0, mid = 0, res = 0, high = 0, total = 0, centsum = 0;
    double flat_sum = 0; int frames = 0;
    for (size_t st = 0; st + n <= b->n; st += n) {
        double e = 0.0;
        for (int i = 0; i < n; i++) { double v = b->s[st + i] / 32768.0; e += v * v; }
        if (sqrt(e / n) < 0.012) continue;
        double re[512], im[512];
        for (int i = 0; i < n; i++) { re[i] = (b->s[st + i] / 32768.0) * win[i]; im[i] = 0.0; }
        fft512(re, im);
        double frame_total = 0;
        double logsum = 0, arith = 0; int nb = 0;
        for (int k = 1; k < n / 2; k++) {
            double f = (double)k * b->rate / n;
            double p = re[k] * re[k] + im[k] * im[k];
            if (f >= 80 && f < 9000) {
                total += p; frame_total += p; centsum += f * p;
                if (f < 500) low += p;
                else if (f < 2200) mid += p;
                else if (f < 3400) res += p;
                else if (f >= 4500) high += p;
            }
            if (f >= 300 && f <= 3000) {
                logsum += log(p + 1e-16); arith += p; nb++;
            }
        }
        if (frame_total > 1e-12 && nb > 0) {
            flat_sum += exp(logsum / nb) / (arith / nb + 1e-20);
            frames++;
        }
    }
    Spec s;
    s.low = low / (total + 1e-20);
    s.mid = mid / (total + 1e-20);
    s.res = res / (total + 1e-20);
    s.high = high / (total + 1e-20);
    s.total = total;
    s.flat = frames ? flat_sum / frames : 0.0;
    s.centroid = total > 1e-20 ? centsum / total : 0.0;
    return s;
}

static void print_metrics(const char *name, const Buf *b) {
    printf("%-22s samples=%6zu dur=%.3f callbacks=%4zu rate=%u peak=%.3f rms=%.4f\n",
           name, b->n, (double)b->n / (double)(b->rate ? b->rate : 1), b->callbacks, b->rate,
           buf_peak(b), buf_rms(b));
}

static void write_text(const char *path, const char *text) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(2); }
    fwrite(text, 1, strlen(text), f);
    fclose(f);
}

static int render_ok(lumen_tts_engine *eng, lumen_tts_params *p, Buf *b, char *err, size_t el, const char *what) {
    int rc = render(eng, p, b, err, el);
    if (rc != 0) {
        fprintf(stderr, "FAIL: render %s rc=%d err=%s\n", what, rc, err);
        failures++;
        return 0;
    }
    return 1;
}

int main(int argc, char **argv) {
    const char *voices_dir = argc > 1 ? argv[1] : "dist/voice-packs";
    const char *voice_id = argc > 2 ? argv[2] : "yar_premium";
    char err[512];
    err[0] = '\0';

    if (lumen_tts_abi_version() != LUMEN_TTS_ABI_VERSION) {
        fprintf(stderr, "FAIL: abi version\n"); return 1;
    }
    printf("version=%s presets=%s\n", lumen_tts_version(), lumen_tts_preset_names());
    const char *names = lumen_tts_preset_names();
    const char *want_names[] = {"neutral","warm","bright","soft","young","deep","radio",
                                "resonant","whisper","velvet","warmbreath","softlow"};
    for (size_t i = 0; i < sizeof(want_names)/sizeof(want_names[0]); i++) {
        char pat[64]; snprintf(pat, sizeof(pat), "%s", want_names[i]);
        CHECK(strstr(names, pat) != NULL, "preset_names missing %s", pat);
    }

    char *json = NULL;
    int lrc = lumen_tts_list_voices(voices_dir, &json, err, sizeof(err));
    CHECK(lrc == LUMEN_TTS_OK && json != NULL, "list_voices failed: %s", err);
    if (json) {
        const char *all_ids[] = {"yar","kira","mila","yar_premium","kira_premium","mila_premium"};
        for (size_t i = 0; i < sizeof(all_ids)/sizeof(all_ids[0]); i++) {
            char pat[96]; snprintf(pat, sizeof(pat), "\"id\":\"%s\"", all_ids[i]);
            CHECK(strstr(json, pat) != NULL, "list_voices missing %s", all_ids[i]);
        }
        CHECK(strstr(json, "\"language\":\"ru\"") != NULL, "language ru missing");
        CHECK(strstr(json, "\"display_name\":") != NULL, "display_name missing");
        CHECK(strstr(json, "\"sample_rate\":22050") != NULL, "sample_rate 22050 missing");
        CHECK(strstr(json, "\"output_rates\":[22050,48000]") != NULL, "output_rates missing");
        lumen_tts_string_free(json);
    }

    /* Params init / mandatory struct_size. */
    lumen_tts_params p;
    memset(&p, 0, sizeof(p));
    lumen_tts_params_init(&p);
    CHECK(p.struct_size == sizeof(p), "params_init struct_size %u vs %zu", p.struct_size, sizeof(p));
    CHECK(p.rate == 1.0f && p.pitch_semitones == 0.0f && p.tone == 1.0f && p.volume == 1.0f &&
          p.formant_shift == 1.0f && p.brightness_db == 0.0f && p.warmth_db == 0.0f &&
          p.resonance_db == 0.0f && p.breathiness == 0.0f && p.dsp_smooth == 0.0f &&
          p.output_rate == 0 && p.chunk_samples == 1024, "params_init defaults");
    lumen_tts_engine *eng = lumen_tts_engine_new(voices_dir, NULL, err, sizeof(err));
    CHECK(eng != NULL, "engine_new failed: %s", err);
    if (!eng) return 1;
    lumen_tts_params badp;
    memset(&badp, 0, sizeof(badp));
    badp.text = "тест";
    CHECK(lumen_tts_stream_new(eng, &badp, err, sizeof(err)) == NULL,
          "zero-initialized params without params_init must fail");
    CHECK(strstr(err, "struct_size") != NULL, "struct_size error missing: %s", err);
    if (failures) return 1;

    /* All six voices render. */
    const char *all_ids[] = {"yar","kira","mila","yar_premium","kira_premium","mila_premium"};
    for (size_t i = 0; i < sizeof(all_ids)/sizeof(all_ids[0]); i++) {
        lumen_tts_params q; lumen_tts_params_init(&q);
        q.voice = all_ids[i]; q.text = "Привет! Это проверка.";
        q.chunk_samples = 512;
        Buf b; int rc = render(eng, &q, &b, err, sizeof(err));
        CHECK(rc == 0 && b.n > 5000 && b.rate == 22050 && buf_peak(&b) > 0.05 && buf_peak(&b) < 1.0,
              "voice %s render rc=%d n=%zu rate=%u peak=%.3f err=%s",
              all_ids[i], rc, b.n, b.rate, buf_peak(&b), err);
        if (i == 0) printf("voice %s samples=%zu bytes=%zu callbacks=%zu rate=%u\n",
                           all_ids[i], b.n, b.bytes, b.callbacks, b.rate);
        buf_free(&b);
    }

    /* Baseline story. */
    lumen_tts_params basep; lumen_tts_params_init(&basep);
    basep.voice = voice_id;
    basep.text = "Сегодня прекрасная погода, и мы пойдём гулять в парк после обеда.";
    basep.chunk_samples = 512;
    Buf base; char errbuf[512];
    CHECK(render_ok(eng, &basep, &base, errbuf, sizeof(errbuf), "base"), "base");
    if (!base.n) { lumen_tts_engine_free(eng); return 1; }
    print_metrics("base", &base);
    Spec bspec = spectrum(&base);
    double base_f0 = f0_est(&base);
    printf("base spectral low=%.3f mid=%.3f res=%.3f high=%.3f flat=%.4f centroid=%.1f f0=%.1f\n",
           bspec.low, bspec.mid, bspec.res, bspec.high, bspec.flat, bspec.centroid, base_f0);
    double base_dur = (double)base.n / 22050.0;
    CHECK(base_f0 > 60 && base_f0 < 200, "base f0 %.1f", base_f0);
    CHECK(hard_clip_count(&base) == 0, "base hard clips");

    Buf b; double f0;
#define RESET() do { lumen_tts_params_init(&basep); basep.voice = voice_id; \
    basep.text = "Сегодня прекрасная погода, и мы пойдём гулять в парк после обеда."; \
    basep.chunk_samples = 512; } while (0)

    /* rate: slow/fast/full range/neutral/saturation. */
    double d_rate[12]; double rates[12] = {0.25,0.5,0.75,1.0,1.5,2.0,2.5,3.0,3.5,4.0,6.0,8.0};
    for (int i = 0; i < 12; i++) {
        RESET(); basep.rate = (float)rates[i];
        if (!render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "rate")) break;
        d_rate[i] = (double)b.n / 22050.0;
        CHECK(buf_peak(&b) < 1.0 && buf_rms(&b) > 0.05, "rate %.2f peak/rms", rates[i]);
        CHECK(hard_clip_count(&b) == 0, "rate %.2f clips", rates[i]);
        buf_free(&b);
    }
    CHECK(d_rate[0] > base_dur * 3.5, "rate 0.25 dur %.3f vs %.3f", d_rate[0], base_dur);
    CHECK(fabs(d_rate[1] / base_dur - 2.0) < 0.15, "rate 0.5 ratio %.3f", d_rate[1] / base_dur);
    CHECK(fabs(d_rate[3] - base_dur) < 1e-6, "rate 1.0 default mismatch");
    CHECK(d_rate[5] < base_dur * 0.60 && d_rate[5] > base_dur * 0.40, "rate 2.0 dur %.3f", d_rate[5]);
    CHECK(d_rate[8] < base_dur * 0.40, "rate 3.5 dur %.3f", d_rate[8]);
    CHECK(d_rate[9] < base_dur * 0.36, "rate 4.0 dur %.3f", d_rate[9]);
    CHECK(fabs(d_rate[9] / base_dur - 1.0 / 3.2) < 0.06, "rate 4 effective %.2fx", base_dur / d_rate[9]);
    CHECK(d_rate[11] <= d_rate[10] + 1e-6, "rate 8 should be <= rate 6: %.3f vs %.3f", d_rate[11], d_rate[10]);
    CHECK(fabs(d_rate[10] - d_rate[11]) < 0.03 * base_dur, "rate 6/8 saturation delta %.3f", fabs(d_rate[10] - d_rate[11]));
    CHECK(base_dur / d_rate[11] < 3.6, "rate 8 effective %.2fx", base_dur / d_rate[11]);
    printf("rate durations: .25=%.3f .5=%.3f 1=%.3f 2=%.3f 3=%.3f 4=%.3f 6=%.3f 8=%.3f (eff4=%.2fx eff8=%.2fx)\n",
           d_rate[0], d_rate[1], d_rate[3], d_rate[5], d_rate[7], d_rate[9], d_rate[10], d_rate[11],
           base_dur / d_rate[9], base_dur / d_rate[11]);

    /* pitch_semitones: ±3/6/12 and ±24 clamp; duration preserved. */
    double pf_minus12 = 0, pf_minus6, pf_zero, pf_plus6, pf_plus12 = 0;
    for (int i = 0; i < 5; i++) {
        float st = (float[]){-6.0f, 0.0f, 6.0f, -12.0f, 12.0f}[i];
        RESET(); basep.pitch_semitones = st;
        CHECK(render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "pitch"), "pitch %.0f", st);
        f0 = f0_est(&b);
        CHECK(fabs((double)b.n / 22050.0 - base_dur) < 0.12, "pitch %.0f duration changed %.3f", st, (double)b.n / 22050.0);
        CHECK(buf_peak(&b) < 1.0 && hard_clip_count(&b) == 0, "pitch %.0f clips", st);
        if (i == 0) pf_minus6 = f0;
        if (i == 1) pf_zero = f0;
        if (i == 2) pf_plus6 = f0;
        if (i == 3) pf_minus12 = f0;
        if (i == 4) {
            pf_plus12 = f0;
            Buf p12 = b; b.s = NULL; b.n = 0; b.cap = 0;
            RESET(); basep.pitch_semitones = 24.0f;
            render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "pitch24");
            CHECK(same_pcm(&p12, &b), "pitch 24 should clamp to +12 effective");
            buf_free(&p12);
        }
        printf("pitch %+5.0f f0=%.1f dur=%.3f\n", st, f0, (double)b.n / 22050.0);
        buf_free(&b);
    }
    CHECK(pf_minus6 < pf_zero * 0.80, "pitch -6 f0 %.1f vs %.1f", pf_minus6, pf_zero);
    CHECK(pf_plus6 > pf_zero * 1.28, "pitch +6 f0 %.1f vs %.1f", pf_plus6, pf_zero);
    CHECK(fabs(pf_zero - base_f0) < 3.0, "pitch 0 f0 %.1f vs base %.1f", pf_zero, base_f0);
    CHECK(pf_minus12 > 0 && pf_minus12 < pf_zero * 0.65, "pitch -12 f0 %.1f vs %.1f", pf_minus12, pf_zero);
    CHECK(pf_plus12 > pf_plus6 * 1.15, "pitch +12 f0 %.1f vs +6 %.1f", pf_plus12, pf_plus6);

    /* tone: 0.5/1.0/2.0 maps to ±1 st around pitch. */
    double tone_f0[3]; float tones[3] = {0.5f, 1.0f, 2.0f};
    for (int i = 0; i < 3; i++) {
        RESET(); basep.tone = tones[i];
        CHECK(render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "tone"), "tone %.2f", tones[i]);
        tone_f0[i] = f0_est(&b);
        CHECK(fabs((double)b.n / 22050.0 - base_dur) < 0.12, "tone duration");
        buf_free(&b);
        printf("tone %.2f f0=%.1f\n", tones[i], tone_f0[i]);
    }
    CHECK(tone_f0[0] < tone_f0[1] * 0.97 && tone_f0[2] > tone_f0[1] * 1.06,
          "tone f0 order %.1f %.1f %.1f", tone_f0[0], tone_f0[1], tone_f0[2]);

    /* volume: linear gain, mute flag, normalize, soft ceiling above full scale. */
    double peak1 = buf_peak(&base), rms1 = buf_rms(&base);
    for (int i = 0; i < 4; i++) {
        float vol = (float[]){0.25f, 0.5f, 0.75f, 1.0f}[i];
        RESET(); basep.volume = vol;
        render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "vol");
        CHECK(b.n == base.n, "volume %.2f length", vol);
        CHECK(fabs(buf_peak(&b) / peak1 - vol) < 0.02, "volume %.2f peak ratio %.3f", vol, buf_peak(&b) / peak1);
        CHECK(fabs(buf_rms(&b) / rms1 - vol) < 0.02, "volume %.2f rms ratio %.3f", vol, buf_rms(&b) / rms1);
        buf_free(&b);
    }
    RESET(); basep.volume = 0.0f; basep.flags = LUMEN_TTS_PARAM_VOLUME_SET;
    render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "vol mute");
    CHECK(b.n == base.n && buf_peak(&b) == 0.0, "volume flag 0 mute peak %.3f", buf_peak(&b));
    buf_free(&b);
    RESET(); basep.volume = 0.0f; /* no flag: 0 means default 1.0 */
    render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "vol zero no flag");
    CHECK(same_pcm(&base, &b), "volume 0 without flag should use default");
    buf_free(&b);
    RESET(); basep.flags = LUMEN_TTS_PARAM_NORMALIZE;
    render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "normalize");
    printf("normalize peak=%.5f samples=%zu\n", buf_peak(&b), b.n);
    CHECK(b.n == base.n, "normalize length");
    CHECK(fabs(buf_peak(&b) - 0.92) < 0.006, "normalize peak %.4f", buf_peak(&b));
    CHECK(hard_clip_count(&b) == 0, "normalize clips");
    buf_free(&b);
    double loud_rms[2];
    RESET(); basep.flags = LUMEN_TTS_PARAM_VOLUME_SET; basep.volume = 1.5f;
    render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "vol1.5");
    loud_rms[0] = buf_rms(&b); double peak15 = buf_peak(&b);
    CHECK(peak15 < 1.0 && hard_clip_count(&b) == 0, "volume 1.5 hard clip peak %.4f clips %zu", peak15, hard_clip_count(&b));
    buf_free(&b);
    RESET(); basep.flags = LUMEN_TTS_PARAM_VOLUME_SET; basep.volume = 2.0f;
    render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "vol2.0");
    loud_rms[1] = buf_rms(&b); double peak20 = buf_peak(&b);
    CHECK(buf_rms(&b) > rms1 * 1.6 && loud_rms[1] > loud_rms[0] * 0.95, "volume 2 rms %.3f", buf_rms(&b));
    CHECK(peak20 < 1.0 && peak20 >= peak15 && hard_clip_count(&b) == 0, "volume 2 soft ceiling peak %.4f", peak20);
    printf("volume 1.5 peak=%.3f rms=%.4f ; 2.0 peak=%.3f rms=%.4f (soft ceiling)\n",
           peak15, loud_rms[0], peak20, loud_rms[1]);
    buf_free(&b);

    /* Style controls: formant, brightness, warmth, resonance, breathiness. */
    RESET(); basep.formant_shift = 0.85f;
    render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "formant low");
    Spec f_low = spectrum(&b); Buf bs = b;
    RESET(); basep.formant_shift = 1.15f;
    render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "formant high");
    Spec f_high = spectrum(&b);
    CHECK(!same_pcm(&bs, &b) && diff_rms(&bs, &b) > 0.005, "formant shift should change PCM");
    CHECK(f_low.centroid < f_high.centroid, "formant centroid low %.1f high %.1f", f_low.centroid, f_high.centroid);
    CHECK(b.n == base.n && hard_clip_count(&b) == 0, "formant length/clips");
    printf("formant 0.85 centroid=%.1f ; 1.15 centroid=%.1f\n", f_low.centroid, f_high.centroid);
    buf_free(&bs); buf_free(&b);

    RESET(); basep.brightness_db = -6.0f;
    render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "bright -6");
    Spec br_low = spectrum(&b); buf_free(&b);
    RESET(); basep.brightness_db = 6.0f;
    render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "bright +6");
    Spec br_high = spectrum(&b);
    CHECK(br_high.high > br_low.high * 1.15, "brightness high ratio %.3f vs %.3f", br_low.high, br_high.high);
    CHECK(b.n == base.n && hard_clip_count(&b) == 0, "brightness length/clips");
    printf("brightness -6/+6 high=%.3f/%.3f\n", br_low.high, br_high.high);
    buf_free(&b);

    RESET(); basep.warmth_db = -6.0f;
    render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "warmth -6");
    Spec wa_low = spectrum(&b); buf_free(&b);
    RESET(); basep.warmth_db = 6.0f;
    render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "warmth +6");
    Spec wa_high = spectrum(&b);
    CHECK(wa_high.low > wa_low.low * 1.08, "warmth low ratio %.3f vs %.3f", wa_low.low, wa_high.low);
    CHECK(b.n == base.n && hard_clip_count(&b) == 0, "warmth length/clips");
    printf("warmth -6/+6 low=%.3f/%.3f\n", wa_low.low, wa_high.low);
    buf_free(&b);

    RESET(); basep.resonance_db = -6.0f;
    render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "resonance -6");
    Spec re_low = spectrum(&b); buf_free(&b);
    RESET(); basep.resonance_db = 6.0f;
    render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "resonance +6");
    Spec re_high = spectrum(&b);
    CHECK(re_high.res > re_low.res * 1.05, "resonance res ratio %.3f vs %.3f", re_low.res, re_high.res);
    CHECK(b.n == base.n && hard_clip_count(&b) == 0, "resonance length/clips");
    printf("resonance -6/+6 res=%.3f/%.3f (base %.3f)\n", re_low.res, re_high.res, bspec.res);
    buf_free(&b);

    RESET();
    render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "breath 0");
    Spec breath0 = spectrum(&b); buf_free(&b);
    RESET(); basep.breathiness = 0.5f;
    render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "breath 0.5");
    Spec breath5 = spectrum(&b);
    CHECK(breath5.flat > breath0.flat * 1.10, "breath flatness %.4f vs %.4f", breath0.flat, breath5.flat);
    CHECK(b.n == base.n && hard_clip_count(&b) == 0, "breath length/clips");
    printf("breathiness 0/0.5 flat=%.4f/%.4f high=%.3f/%.3f\n", breath0.flat, breath5.flat, breath0.high, breath5.high);
    buf_free(&b);

    /* dsp_smooth buffered path: same length, waveform changes, no artifacts. */
    double dsp_diff[3]; float dsps[3] = {0.25f, 0.5f, 1.0f};
    for (int i = 0; i < 3; i++) {
        RESET(); basep.dsp_smooth = dsps[i];
        render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "dsp");
        dsp_diff[i] = diff_rms(&base, &b);
        CHECK(b.n == base.n && dsp_diff[i] > 1e-5 && hard_clip_count(&b) == 0, "dsp %.2f diff %.6f", dsps[i], dsp_diff[i]);
        buf_free(&b);
    }
    CHECK(dsp_diff[2] > dsp_diff[0], "dsp strength monotonic %.6f %.6f", dsp_diff[0], dsp_diff[2]);
    printf("dsp_smooth diff rms 0.25=%.6f 0.5=%.6f 1.0=%.6f\n", dsp_diff[0], dsp_diff[1], dsp_diff[2]);

    /* duration_scale. */
    double dd[4]; float durs[4] = {0.75f, 1.15f, 1.3f, 1.5f};
    for (int i = 0; i < 4; i++) {
        RESET(); basep.duration_scale = durs[i];
        render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "duration_scale");
        dd[i] = (double)b.n / 22050.0;
        CHECK(hard_clip_count(&b) == 0 && buf_peak(&b) < 1.0, "duration_scale artifacts");
        buf_free(&b);
    }
    CHECK(dd[0] < dd[1] && dd[1] < dd[3], "duration_scale order %.3f %.3f %.3f %.3f", dd[0], dd[1], dd[2], dd[3]);
    printf("duration_scale .75=%.3f 1.15=%.3f 1.3=%.3f 1.5=%.3f\n", dd[0], dd[1], dd[2], dd[3]);

    /* presets and aliases/persona. */
    const char *presets[] = {"neutral","warm","bright","soft","young","deep","radio",
                             "resonant","whisper","velvet","warmbreath","softlow"};
    Buf pv; for (size_t i = 0; i < sizeof(presets)/sizeof(presets[0]); i++) {
        RESET(); basep.preset = presets[i];
        CHECK(render_ok(eng, &basep, &pv, errbuf, sizeof(errbuf), "preset"), "preset %s", presets[i]);
        CHECK(pv.n > base.n / 2 && pv.n < base.n * 1.3 && buf_peak(&pv) < 1.0 &&
              hard_clip_count(&pv) == 0, "preset %s sanity", presets[i]);
        if (strcmp(presets[i], "neutral") == 0) CHECK(same_pcm(&pv, &base), "preset neutral != base");
        else CHECK(!same_pcm(&pv, &base), "preset %s equals neutral", presets[i]);
        if (strcmp(presets[i], "velvet") == 0 || strcmp(presets[i], "warmbreath") == 0 ||
            strcmp(presets[i], "softlow") == 0) {
            const char *alias = strcmp(presets[i], "velvet") == 0 ? "smooth" :
                                strcmp(presets[i], "warmbreath") == 0 ? "warm+breath" : "soft+low";
            RESET(); basep.preset = alias;
            render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "alias");
            CHECK(same_pcm(&pv, &b), "alias %s != %s", alias, presets[i]);
            buf_free(&b);
        }
        buf_free(&pv);
    }
    RESET(); basep.persona = "velvet";
    render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "persona");
    RESET(); basep.preset = "velvet";
    Buf pvel; render_ok(eng, &basep, &pvel, errbuf, sizeof(errbuf), "preset velvet");
    CHECK(same_pcm(&b, &pvel), "persona velvet != preset velvet");
    buf_free(&b); buf_free(&pvel);
    RESET(); basep.preset = "nope";
    CHECK(lumen_tts_stream_new(eng, &basep, err, sizeof(err)) == NULL && strstr(err, "available") != NULL,
          "unknown preset error missing: %s", err);
    printf("presets: %zu canonical + aliases smooth/warm+breath/soft+low; persona alias ok\n",
           sizeof(presets)/sizeof(presets[0]));

    /* output_rate 22050/48000 + unsupported error. */
    RESET();
    Buf b22; CHECK(render_ok(eng, &basep, &b22, errbuf, sizeof(errbuf), "rate22050"), "rate 22050");
    CHECK(b22.rate == 22050 && same_pcm(&b22, &base), "output_rate 22050 mismatch");
    buf_free(&b22);
    RESET(); basep.output_rate = 48000;
    Buf b48; CHECK(render_ok(eng, &basep, &b48, errbuf, sizeof(errbuf), "rate48000"), "rate 48000");
    CHECK(b48.rate == 48000 && b48.n > 0 && b48.bytes == b48.n * 2, "rate 48000 format");
    double ratio48 = (double)b48.n / (double)base.n;
    CHECK(fabs(ratio48 - 48000.0 / 22050.0) < 0.002, "48000 ratio %.5f", ratio48);
    CHECK(buf_peak(&b48) < 1.0 && hard_clip_count(&b48) == 0, "48000 clips");
    printf("output_rate 22050 samples=%zu ; 48000 samples=%zu bytes=%zu ratio=%.4f\n",
           base.n, b48.n, b48.bytes, ratio48);
    buf_free(&b48);
    RESET(); basep.output_rate = 44100;
    CHECK(lumen_tts_stream_new(eng, &basep, err, sizeof(err)) == NULL && strstr(err, "output_rate") != NULL,
          "unsupported output_rate should error: %s", err);

    /* early_stream flag: phrase-wise lazy selection lowers first-chunk time on
       long text; 22050/48000 rates and output format remain valid. */
    {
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
        RESET(); basep.text = long_text;
        Buf lnorm; CHECK(render_ok(eng, &basep, &lnorm, errbuf, sizeof(errbuf), "long normal"), "long normal");
        RESET(); basep.text = long_text; basep.flags = LUMEN_TTS_PARAM_EARLY_STREAM;
        Buf learly; CHECK(render_ok(eng, &basep, &learly, errbuf, sizeof(errbuf), "long early"), "long early");
        CHECK(learly.n > 100000 && learly.rate == 22050 && learly.callbacks > 0, "early format");
        double ediff = fabs((double)learly.n - (double)lnorm.n) / (double)lnorm.n;
        CHECK(ediff < 0.03, "early duration differs %.2f%%", ediff * 100.0);
        CHECK(buf_peak(&learly) < 1.0 && hard_clip_count(&learly) == 0 && buf_rms(&learly) > 0.05,
              "early artifacts");
        CHECK(learly.first_ms < lnorm.first_ms + 5.0,
              "early first chunk %.2fms vs normal %.2fms", learly.first_ms, lnorm.first_ms);
        printf("early_stream long: n=%zu dur=%.2fs first_ms=%.2f (normal %.2f) total_ms=%.2f dur_diff=%.2f%%\n",
               learly.n, (double)learly.n / 22050.0, learly.first_ms, lnorm.first_ms,
               learly.total_ms, ediff * 100.0);
        buf_free(&lnorm); buf_free(&learly);
        RESET(); basep.text = long_text; basep.flags = LUMEN_TTS_PARAM_EARLY_STREAM;
        basep.output_rate = 48000;
        Buf le48; CHECK(render_ok(eng, &basep, &le48, errbuf, sizeof(errbuf), "long early 48k"), "long early 48k");
        CHECK(le48.rate == 48000 && le48.n > 300000 && le48.first_rate == 48000, "early 48k format");
        CHECK(buf_peak(&le48) < 1.0 && hard_clip_count(&le48) == 0, "early 48k artifacts");
        printf("early_stream 48k: samples=%zu bytes=%zu callbacks=%zu first_ms=%.2f\n",
               le48.n, le48.bytes, le48.callbacks, le48.first_ms);
        buf_free(&le48);
        RESET();
    }

    /* chunk_samples: identical PCM, chunk contract, clamping. */
    uint32_t chunks[] = {64, 128, 256, 1024, 4096, 8192};
    for (size_t i = 0; i < sizeof(chunks)/sizeof(chunks[0]); i++) {
        RESET(); basep.chunk_samples = chunks[i];
        render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "chunk");
        CHECK(same_pcm(&base, &b), "chunk %u changed PCM", chunks[i]);
        CHECK((uint32_t)b.max_chunk <= chunks[i], "chunk %u max %d", chunks[i], b.max_chunk);
        size_t want_cb = (base.n + chunks[i] - 1) / chunks[i];
        CHECK(b.callbacks == want_cb, "chunk %u callbacks %zu want %zu", chunks[i], b.callbacks, want_cb);
        buf_free(&b);
    }
    RESET(); basep.chunk_samples = 0;
    render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "chunk0");
    CHECK(b.max_chunk == 1024 && same_pcm(&base, &b), "chunk 0 default");
    buf_free(&b);
    RESET(); basep.chunk_samples = 1;
    render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "chunk1");
    CHECK(b.max_chunk == 64 && same_pcm(&base, &b), "chunk min clamp 64 got %d", b.max_chunk);
    buf_free(&b);
    RESET(); basep.chunk_samples = 100000;
    render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "chunkmax");
    CHECK(b.max_chunk == 8192 && same_pcm(&base, &b), "chunk max clamp 8192 got %d", b.max_chunk);
    buf_free(&b);
    printf("chunk_samples: 64/128/256/1024/4096/8192 identical PCM; 0->1024, 1->64, 100000->8192\n");

    /* threads/beam/top_k/crossfade. */
    int ths[] = {1, 2, 4, 8};
    for (int i = 0; i < 4; i++) {
        RESET(); basep.threads = (uint32_t)ths[i];
        render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "threads");
        CHECK(same_pcm(&base, &b), "threads %d changed PCM", ths[i]);
        buf_free(&b);
    }
    struct { const char *name; int kind; uint32_t val; } sel[] = {
        {"beam_width", 0, 8}, {"beam_width", 0, 64}, {"top_k", 1, 16}, {"top_k", 1, 320},
        {"crossfade_samples", 2, 8}, {"crossfade_samples", 2, 256},
    };
    for (size_t i = 0; i < sizeof(sel)/sizeof(sel[0]); i++) {
        RESET();
        if (sel[i].kind == 0) basep.beam_width = sel[i].val;
        else if (sel[i].kind == 1) basep.top_k = sel[i].val;
        else basep.crossfade_samples = sel[i].val;
        render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), sel[i].name);
        CHECK(!same_pcm(&base, &b), "%s=%u should alter selection/joins", sel[i].name, sel[i].val);
        CHECK(buf_peak(&b) < 1.0 && hard_clip_count(&b) == 0 && buf_rms(&b) > 0.05,
              "%s=%u artifacts", sel[i].name, sel[i].val);
        printf("%s=%u samples=%zu diff_rms=%.5f\n", sel[i].name, sel[i].val, b.n, diff_rms(&base, &b));
        buf_free(&b);
    }

    /* Dictionaries through C ABI: directives, dir/file/relative, order, errors. */
    mkdir("build", 0755); mkdir("build/ffi", 0755);
    const char *ddir = "build/ffi/ffi_dicts";
    mkdir(ddir, 0755);
    char path_stress[256], path_homo[256], path_phones[256], path_abbr[256],
         path_num[256], path_rf[256], path_a[256], path_b[256], path_bad[256], subdir[256], path_dir[256];
    snprintf(path_stress, sizeof(path_stress), "%s/stress.dict", ddir);
    snprintf(path_homo, sizeof(path_homo), "%s/homo.dict", ddir);
    snprintf(path_phones, sizeof(path_phones), "%s/phones.dict", ddir);
    snprintf(path_abbr, sizeof(path_abbr), "%s/abbr.dict", ddir);
    snprintf(path_num, sizeof(path_num), "%s/num.dict", ddir);
    snprintf(path_rf, sizeof(path_rf), "%s/rf.dict", ddir);
    snprintf(path_a, sizeof(path_a), "%s/a.dict", ddir);
    snprintf(path_b, sizeof(path_b), "%s/b.dict", ddir);
    snprintf(path_bad, sizeof(path_bad), "%s/bad.dict", ddir);
    snprintf(subdir, sizeof(subdir), "%s/sub", ddir);
    snprintf(path_dir, sizeof(path_dir), "%s/sub/eng.dict", ddir);
    mkdir(subdir, 0755);
    write_text(path_stress, "stress погода 0\n");
    write_text(path_homo, "stress замок 0 next=стоит\nstress замок 1 prev=на\n");
    write_text(path_phones, "phones тест s t E s t\n");
    write_text(path_abbr, "abbrev АБВ длинная фраза для проверки\n");
    write_text(path_num, "number 42 один два три\n");
    write_text(path_rf, "abbrev РФ тест\n");
    write_text(path_a, "abbrev АБВ тест один\n");
    write_text(path_b, "abbrev АБВ тест два\n");
    write_text(path_bad, "bogus line\n");
    write_text(path_dir, "stress погода 0\n");

    struct { const char *name; const char *text; const char *path; } dcases[] = {
        {"stress", "погода", path_stress},
        {"homograph", "замок стоит", path_homo},
        {"phones", "тест", path_phones},
        {"abbrev", "АБВ", path_abbr},
        {"number", "42", path_num},
        {"builtin_override", "РФ", path_rf},
    };
    for (size_t i = 0; i < sizeof(dcases)/sizeof(dcases[0]); i++) {
        RESET(); basep.text = dcases[i].text;
        Buf dbase; CHECK(render_ok(eng, &basep, &dbase, errbuf, sizeof(errbuf), "dict base"), "dict base");
        basep.dict_dir = dcases[i].path; /* relative path */
        CHECK(render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "dict"), "dict %s", dcases[i].name);
        CHECK(!same_pcm(&dbase, &b), "dictionary %s produced no change", dcases[i].name);
        CHECK(buf_peak(&b) < 1.0 && hard_clip_count(&b) == 0, "dictionary %s artifacts", dcases[i].name);
        printf("dict %-16s base=%zu dict=%zu changed=%d\n", dcases[i].name, dbase.n, b.n, !same_pcm(&dbase, &b));
        buf_free(&dbase); buf_free(&b);
    }
    /* Engine-level dict_dir with a directory; params override replaces it. */
    lumen_tts_engine *deng = lumen_tts_engine_new(voices_dir, subdir, err, sizeof(err));
    CHECK(deng != NULL, "engine_new dict dir failed: %s", err);
    if (deng) {
        RESET(); basep.text = "погода";
        Buf ebase; render_ok(eng, &basep, &ebase, errbuf, sizeof(errbuf), "engine dict base");
        Buf edict; CHECK(render_ok(deng, &basep, &edict, errbuf, sizeof(errbuf), "engine dict"), "engine dict");
        CHECK(!same_pcm(&ebase, &edict), "engine dict_dir had no effect");
        /* params.dict_dir overrides the engine default (abbrev rule only, no stress change) */
        basep.dict_dir = path_abbr;
        Buf eover; CHECK(render_ok(deng, &basep, &eover, errbuf, sizeof(errbuf), "engine dict override"), "eover");
        CHECK(same_pcm(&ebase, &eover), "params dict_dir should override engine default");
        buf_free(&ebase); buf_free(&edict); buf_free(&eover);
        lumen_tts_engine_free(deng);
    }
    /* Colon-separated list: later file wins; equal to b-only. */
    RESET(); basep.text = "АБВ";
    char ab_pair[600]; snprintf(ab_pair, sizeof(ab_pair), "%s:%s", path_a, path_b);
    basep.dict_dir = ab_pair;
    CHECK(render_ok(eng, &basep, &b, errbuf, sizeof(errbuf), "dict pair"), "dict pair");
    RESET(); basep.text = "АБВ"; basep.dict_dir = path_b;
    Buf bonly; render_ok(eng, &basep, &bonly, errbuf, sizeof(errbuf), "dict b only");
    CHECK(same_pcm(&b, &bonly), "dictionary colon-list order: later file must win");
    buf_free(&b); buf_free(&bonly);
    /* Missing / malformed dictionary errors. */
    CHECK(lumen_tts_engine_new(voices_dir, "build/ffi/ffi_dicts/missing.dict", err, sizeof(err)) == NULL &&
          strstr(err, "does not exist") != NULL, "missing engine dict error: %s", err);
    RESET(); basep.text = "погода"; basep.dict_dir = "build/ffi/ffi_dicts/missing.dict";
    CHECK(lumen_tts_stream_new(eng, &basep, err, sizeof(err)) == NULL &&
          strstr(err, "dict_dir") != NULL, "missing param dict error: %s", err);
    RESET(); basep.text = "погода"; basep.dict_dir = path_bad;
    CHECK(lumen_tts_stream_new(eng, &basep, err, sizeof(err)) == NULL &&
          strstr(err, "bad.dict") != NULL, "malformed dict error: %s", err);
    printf("dict engine-dir/override/colon-order/relative/missing/malformed: OK\n");
    remove(path_stress); remove(path_homo); remove(path_phones); remove(path_abbr);
    remove(path_num); remove(path_rf); remove(path_a); remove(path_b); remove(path_bad);
    remove(path_dir); rmdir(subdir); rmdir(ddir);

    buf_free(&base);
    lumen_tts_engine_free(eng);
    if (failures) {
        fprintf(stderr, "ffi_params: %d FAILURE(S)\n", failures);
        return 1;
    }
    printf("ffi_params: OK\n");
    return 0;
}
