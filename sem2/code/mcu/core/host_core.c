/* host_core.c -- PC(gcc)·Jetson 대조 실행기. check_core.py 가 컴파일·실행한다.
 *   host_core ticks   <mode> <in.bin> <out.bin>          in: 레코드 [int64 t_end_ms, float64 x(#/s)]       (집계한 15분 tick 입력)
 *   host_core samples <mode> <in.bin> <out.bin>          in: 레코드 [int64 t_ms, int32 ifc, float64 v(#/s)] (2초 원래 표본 입력, 순서대로 읽음)
 *   host_core bench   <mode> <in.bin> <reps> [limit]     앞 limit 개 표본(기본 400만 ≈ 93일)을 메모리에 올려 reps 번 처음부터(호스트 참고 시간)
 *   host_core save    <mode> <in.bin> <x> [limit]        같은 표본을 한 번에 / 절반에서 저장·복구해 이어서 돌려 마지막 상태가 같은지, 깨진 저장을 거부하는지
 * mode: 0 always_on_rule, 1 always_on_classifier, 2 gated, 3 always_on_rule_window, 4 always_on_classifier_window (sep_tables.h)
 * out: tick 마다 [int64 t, float64 x, m, s, thr, p, int8 state, gate_open, classifier_ran, zero_frame] (52 바이트, 채널 0)
 */
#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "sep_core.h"
#include "sep_tables.h"

static sep_det_t g_det, g_det2;
static uint8_t g_state[sizeof(sep_det_t) + 4];

typedef struct { int64_t t; int32_t ifc; double v; } sample_t;

static const sep_config_t *cfg_of(int mode)
{
    return mode == 0 ? &SEP_CFG_RULE : mode == 1 ? &SEP_CFG_CLASSIFIER : mode == 2 ? &SEP_CFG_GATED :
           mode == 3 ? &SEP_CFG_RULE_WINDOW : &SEP_CFG_CLASSIFIER_WINDOW;   /* 3, 4: fraction-of-window(2026-11-07) */
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void write_tick(const sep_tick_t *k, void *user)
{
    FILE *f = (FILE *)user;
    if (!f) return;
    double v[5] = {k->x[0], k->m[0], k->s[0], k->thr[0], k->p};
    int8_t b[4] = {k->state, (int8_t)k->gate_open, (int8_t)k->classifier_ran, (int8_t)k->zero_frame};
    fwrite(&k->t_end_ms, 8, 1, f);
    fwrite(v, 8, 5, f);
    fwrite(b, 1, 4, f);
}

/* 표본 파일(20 바이트 레코드)을 순서대로 읽는다. 큰 파일(> 2 GB)도 되게 통째로 올리지 않는다 */
static long next_samples(FILE *f, sample_t *s, long cap)
{
    static uint8_t raw[20 * 65536];
    if (cap > 65536) cap = 65536;
    long n = (long)fread(raw, 20, (size_t)cap, f);
    for (long i = 0; i < n; i++) {
        memcpy(&s[i].t, raw + 20 * i, 8);
        memcpy(&s[i].ifc, raw + 20 * i + 8, 4);
        memcpy(&s[i].v, raw + 20 * i + 12, 8);
    }
    return n;
}

static sample_t *load_samples(const char *path, long limit, long *n)
{
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    sample_t *s = (sample_t *)malloc(sizeof(sample_t) * (size_t)limit);
    long k = 0, r;
    while (k < limit && (r = next_samples(f, s + k, limit - k)) > 0) k += r;
    fclose(f);
    *n = k;
    return s;
}

static int run_mem(const sep_config_t *c, const sample_t *s, long n, long *n_ticks)
{
    if (sep_init(&g_det, c)) return 1;
    long nt = 0;
    for (long i = 0; i < n; i++) {
        int r = sep_push_sample(&g_det, s[i].t, &s[i].v, s[i].ifc, 0, 0);
        if (r < 0) return 1;
        nt += r;
    }
    int r = sep_flush(&g_det, 0, 0);
    if (r < 0) return 1;
    *n_ticks = nt + r;
    return 0;
}

static int run_file(const sep_config_t *c, const char *path, FILE *out, long *n_samples, long *n_ticks)
{
    static sample_t buf[65536];
    FILE *f = fopen(path, "rb");
    if (!f || sep_init(&g_det, c)) return 1;
    long ns = 0, nt = 0, r;
    while ((r = next_samples(f, buf, 65536)) > 0) {
        for (long i = 0; i < r; i++) {
            int k = sep_push_sample(&g_det, buf[i].t, &buf[i].v, buf[i].ifc, write_tick, out);
            if (k < 0) { fprintf(stderr, "push failed %d at %ld\n", k, ns + i); fclose(f); return 1; }
            nt += k;
        }
        ns += r;
    }
    fclose(f);
    int k = sep_flush(&g_det, write_tick, out);
    if (k < 0) return 1;
    *n_samples = ns;
    *n_ticks = nt + k;
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 4) { fprintf(stderr, "usage: host_core ticks|samples|bench|save <mode> <in> [out|reps] [limit]\n"); return 2; }
    const sep_config_t *c = cfg_of(atoi(argv[2]));
    if (!strcmp(argv[1], "ticks") && argc >= 5) {
        FILE *fi = fopen(argv[3], "rb"), *fo = fopen(argv[4], "wb");
        if (!fi || !fo || sep_init(&g_det, c)) return 2;
        int64_t t;
        double x;
        sep_tick_t k;
        while (fread(&t, 8, 1, fi) == 1 && fread(&x, 8, 1, fi) == 1) {
            if (sep_step_tick(&g_det, t, &x, &k)) { fprintf(stderr, "step failed\n"); return 3; }
            write_tick(&k, fo);
        }
        fclose(fi);
        fclose(fo);
        return 0;
    }
    if (!strcmp(argv[1], "samples") && argc >= 5) {
        FILE *fo = fopen(argv[4], "wb");
        long ns, nt;
        if (!fo || run_file(c, argv[3], fo, &ns, &nt)) return 3;
        fclose(fo);
        fprintf(stderr, "samples %ld ticks %ld timeouts %lld\n", ns, nt, (long long)g_det.rs[0].n_timeouts);
        return 0;
    }
    long n, limit = argc >= 6 ? atol(argv[5]) : 4000000;
    sample_t *s = load_samples(argv[3], limit, &n);
    if (!s) return 2;
    if (!strcmp(argv[1], "bench")) {
        int reps = argc >= 5 ? atoi(argv[4]) : 1;
        long nt = 0;
        double t0 = now_s();
        for (int r = 0; r < reps; r++) if (run_mem(c, s, n, &nt)) return 3;
        double dt = (now_s() - t0) / reps;
        printf("{\"mode\": %d, \"samples\": %ld, \"ticks\": %ld, \"seconds_per_run\": %.6f, \"us_per_sample\": %.4f, "
               "\"us_per_tick_incl_samples\": %.3f, \"infer\": %lld, \"state_bytes\": %u}\n",
               atoi(argv[2]), n, nt, dt, dt / n * 1e6, dt / nt * 1e6, (long long)g_det.clf.n_infer, sep_state_size());
        return 0;
    }
    if (!strcmp(argv[1], "save")) {
        long nt;
        if (run_mem(c, s, n, &nt)) return 3;
        memcpy(&g_det2, &g_det, sizeof g_det);
        if (sep_init(&g_det, c)) return 3;
        long half = n / 2;
        for (long i = 0; i < half; i++) if (sep_push_sample(&g_det, s[i].t, &s[i].v, s[i].ifc, 0, 0) < 0) return 3;
        int w = sep_save(&g_det, g_state, sizeof g_state);
        memset(&g_det, 0xA5, sizeof g_det);
        int r = sep_restore(&g_det, g_state, (uint32_t)w);
        for (long i = half; i < n; i++) if (sep_push_sample(&g_det, s[i].t, &s[i].v, s[i].ifc, 0, 0) < 0) return 3;
        sep_flush(&g_det, 0, 0);
        g_state[100] ^= 1;
        int accepted = sep_restore(&g_det2, g_state, (uint32_t)w) == SEP_OK;   /* 한 바이트를 바꾸면 거부해야 함 */
        int same = memcmp(&g_det, &g_det2, sizeof g_det) == 0;
        printf("{\"samples\": %ld, \"ticks\": %ld, \"saved_bytes\": %d, \"restore\": %d, \"final_state_identical\": %d, \"corrupt_rejected\": %d}\n",
               n, nt, w, r, same, !accepted);
        return 0;
    }
    return 2;
}
