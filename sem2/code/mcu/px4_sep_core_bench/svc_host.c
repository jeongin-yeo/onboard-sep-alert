/* Host-side preparation tool for the board service-detector experiments: struct sizes, start states, config tables and reference tick outputs.
 * svc_host.c -- 보드 서비스 검출기 실험의 호스트 쪽 준비(board_session.py 가 컴파일·실행). code/mcu/core 코어를 그대로 쓰고
 * 보드와 같게 -DSEP_MAX_BG_DAYS=1 로 컴파일한다(저장 상태의 배치가 보드와 같아야 sep_restore 가 받아들임).
 *   svc_host sizes                                          sizeof(sep_config_t) sizeof(sep_det_t) — 보드가 알리는 값과 같아야 함
 *   svc_host state <mode> <samples.bin> <t_start_ms> <out>  2초 표본(20 바이트 레코드)을 t_start 전까지 넣고 그 상태를 sep_save 로
 *   svc_host cfgmode <mode> <out>                           배포 표 하나(sep_tables.h)를 바이트 그대로
 *   svc_host cfg <floor> <k> <out>                          배포 Rule(창 비율) 표(SEP_CFG_RULE_WINDOW)에서 floor·k 만 바꾼 표 바이트
 *   svc_host cfgx <mode> <out> key=v ...                  배포 표에서 칸을 바꾼 표(floor k offset_min bg_min_frac bg_carry_days entry_n entry_q release_n release_q obs freeze
 *                                                          freeze_max expire, Rule-gated: gate_n alert_m release_m tau tau_start tau_end)
 *   svc_host ticks <cfg.bin> <ticks.bin> <out.bin> [w.bin]  그 표로 tick 입력([int64 t, f64 x]) → tick 마다 52 바이트(host_core 와 같은 형식),
 *                                                          w.bin = 가중치 표(sep_tcn_load, 보드 'sep_core_bench weights load' 와 같음)
 *   svc_host range <mode> <samples.bin> <i0> <i1> <out.bin> 배포 표로 새로 시작해 표본 [i0, i1) 만 넣음(보드 사례 재생의 기준 출력)
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sep_core.h"
#include "sep_tables.h"
#include "sep_tcn.h"

static sep_det_t g_det;
static uint8_t g_buf[sizeof(sep_det_t) + 16];

static const sep_config_t *cfg_of(int mode)
{
    return mode == 0 ? &SEP_CFG_RULE : mode == 1 ? &SEP_CFG_CLASSIFIER : mode == 2 ? &SEP_CFG_GATED :
           mode == 3 ? &SEP_CFG_RULE_WINDOW : &SEP_CFG_CLASSIFIER_WINDOW;
}

static void write_tick(FILE *f, const sep_tick_t *k)
{
    double v[5] = {k->x[0], k->m[0], k->s[0], k->thr[0], k->p};
    int8_t b[4] = {k->state, (int8_t)k->gate_open, (int8_t)k->classifier_ran, (int8_t)k->zero_frame};
    fwrite(&k->t_end_ms, 8, 1, f);
    fwrite(v, 8, 5, f);
    fwrite(b, 1, 4, f);
}

static void tick_cb(const sep_tick_t *k, void *user) { write_tick((FILE *)user, k); }

int main(int argc, char **argv)
{
    if (argc >= 2 && !strcmp(argv[1], "sizes")) {
        printf("%u %u\n", (unsigned)sizeof(sep_config_t), (unsigned)sizeof(sep_det_t));
        return 0;
    }
    if (argc >= 6 && !strcmp(argv[1], "state")) {
        const long long t1 = atoll(argv[4]);
        FILE *f = fopen(argv[3], "rb"), *o = fopen(argv[5], "wb");
        if (!f || !o || sep_init(&g_det, cfg_of(atoi(argv[2])))) { fprintf(stderr, "open/init\n"); return 2; }
        static uint8_t raw[20 * 65536];
        long ns = 0, nt = 0;
        size_t r;
        int done = 0;
        while (!done && (r = fread(raw, 20, 65536, f)) > 0) {
            for (size_t i = 0; i < r; i++) {
                int64_t t; int32_t ifc; double v;
                memcpy(&t, raw + 20 * i, 8); memcpy(&ifc, raw + 20 * i + 8, 4); memcpy(&v, raw + 20 * i + 12, 8);
                if (t >= t1) { done = 1; break; }
                int k = sep_push_sample(&g_det, t, &v, ifc, 0, 0);
                if (k < 0) { fprintf(stderr, "push %d at %ld\n", k, ns); return 3; }
                nt += k; ns++;
            }
        }
        int n = sep_save(&g_det, g_buf, sizeof g_buf);
        if (n <= 0) { fprintf(stderr, "save %d\n", n); return 4; }
        fwrite(g_buf, 1, (size_t)n, o);
        fclose(o); fclose(f);
        printf("samples %ld ticks %ld state %d B\n", ns, nt, n);
        return 0;
    }
    if (argc >= 4 && !strcmp(argv[1], "cfgmode")) {          /* 배포 표 하나를 바이트 그대로(명령으로 올려 운용점을 바꾸는 시험) */
        const sep_config_t *c = cfg_of(atoi(argv[2]));
        FILE *o = fopen(argv[3], "wb");
        if (!o) return 3;
        fwrite(c, sizeof *c, 1, o);
        fclose(o);
        printf("table %u B (mode %d)\n", (unsigned)sizeof *c, atoi(argv[2]));
        return 0;
    }
    if (argc >= 5 && !strcmp(argv[1], "cfg")) {
        sep_config_t c = SEP_CFG_RULE_WINDOW;
        c.ch[0].floor = atof(argv[2]);
        c.ch[0].k = atof(argv[3]);
        if (sep_init(&g_det, &c)) { fprintf(stderr, "invalid table\n"); return 2; }
        FILE *o = fopen(argv[4], "wb");
        if (!o) return 3;
        fwrite(&c, sizeof c, 1, o);
        fclose(o);
        printf("table %u B floor %.17g k %.17g\n", (unsigned)sizeof c, c.ch[0].floor, c.ch[0].k);
        return 0;
    }
    if (argc >= 4 && !strcmp(argv[1], "cfgx")) {             /* 배포 표 하나에서 칸을 바꾼 표(다른 궤도 레시피·다른 검출기) */
        sep_config_t c = *cfg_of(atoi(argv[2]));
        for (int i = 4; i < argc; i++) {
            char key[32]; double v;
            if (sscanf(argv[i], "%31[^=]=%lf", key, &v) != 2) { fprintf(stderr, "bad %s\n", argv[i]); return 2; }
            if (!strcmp(key, "floor")) c.ch[0].floor = v;
            else if (!strcmp(key, "k")) c.ch[0].k = v;
            else if (!strcmp(key, "offset_min")) c.ch[0].offset_min = v;
            else if (!strcmp(key, "bg_min_frac")) c.ch[0].bg_min_frac = v;
            else if (!strcmp(key, "bg_carry_days")) c.ch[0].bg_carry_days = (int32_t)v;
            else if (!strcmp(key, "entry_n")) c.ap.win_entry_n = (int32_t)v;
            else if (!strcmp(key, "entry_q")) c.ap.win_entry_q = v;
            else if (!strcmp(key, "release_n")) c.ap.win_release_n = (int32_t)v;
            else if (!strcmp(key, "release_q")) c.ap.win_release_q = v;
            else if (!strcmp(key, "obs")) c.ap.win_obs = v;
            else if (!strcmp(key, "freeze")) c.freeze_gate_open = (int32_t)v;   /* gated 게이트 시점 배경 고정 */
            else if (!strcmp(key, "freeze_max")) c.freeze_max = (int32_t)v;     /* 고정 상한 [tick](통일 결측 규칙) */
            else if (!strcmp(key, "expire")) c.ap.expire_missing = (int32_t)v;  /* 결측 만료 [tick] */
            /* Rule-gated 운용점 칸(opselect.apply_op 의 gated 와 같은 칸): 게이트 N·진입 M·해제 M [tick], 확률 임계 */
            else if (!strcmp(key, "gate_n")) c.ap.gate_n = (int32_t)v;
            else if (!strcmp(key, "alert_m")) c.ap.alert_m = (int32_t)v;
            else if (!strcmp(key, "release_m")) c.ap.release_m = (int32_t)v;
            else if (!strcmp(key, "tau")) c.ap.tau = v;
            else if (!strcmp(key, "tau_start")) { c.ap.tau_start = v; c.ap.has_tau = 1; }
            else if (!strcmp(key, "tau_end")) { c.ap.tau_end = v; c.ap.has_tau = 1; }
            else { fprintf(stderr, "unknown key %s\n", key); return 2; }
        }
        if (sep_init(&g_det, &c)) { fprintf(stderr, "invalid table\n"); return 2; }
        FILE *o = fopen(argv[3], "wb");
        if (!o) return 3;
        fwrite(&c, sizeof c, 1, o);
        fclose(o);
        printf("table %u B\n", (unsigned)sizeof c);
        return 0;
    }
    if (argc >= 5 && !strcmp(argv[1], "ticks")) {
        sep_config_t c;
        FILE *fc = fopen(argv[2], "rb"), *fi = fopen(argv[3], "rb"), *fo = fopen(argv[4], "wb");
        if (!fc || !fi || !fo || fread(&c, sizeof c, 1, fc) != 1 || sep_init(&g_det, &c)) { fprintf(stderr, "open/init\n"); return 2; }
        if (argc >= 6) {                                    /* 가중치 표(보드 'sep_core_bench weights load' 와 같은 sep_tcn_load) */
            static uint8_t wb[65536];
            FILE *fw = fopen(argv[5], "rb");
            size_t nw = fw ? fread(wb, 1, sizeof wb, fw) : 0;
            if (fw) fclose(fw);
            int32_t rc = sep_tcn_load(wb, (uint32_t)nw);
            uint32_t crc = 0;
            sep_tcn_loaded(&crc);
            printf("weights %s rc %d crc %08lx\n", argv[5], (int)rc, (unsigned long)crc);
            if (rc != 0) return 4;
        }
        int64_t t; double x;
        long n = 0;
        while (fread(&t, 8, 1, fi) == 1 && fread(&x, 8, 1, fi) == 1) {
            sep_tick_t k;
            double xx = x;
            if (sep_step_tick(&g_det, t, &xx, &k)) { fprintf(stderr, "step at %ld\n", n); return 3; }
            write_tick(fo, &k);
            n++;
        }
        fclose(fo); fclose(fi); fclose(fc);
        printf("ticks %ld\n", n);
        return 0;
    }
    if (argc >= 7 && !strcmp(argv[1], "range")) {           /* 사례 재생 기준: 보드 svc 파일 구간(sNN.bin 을 이어 붙인 것과 같은 표본 순서)과 같게 */
        const long long i0 = atoll(argv[4]), i1 = atoll(argv[5]);
        FILE *f = fopen(argv[3], "rb"), *o = fopen(argv[6], "wb");
        if (!f || !o || sep_init(&g_det, cfg_of(atoi(argv[2])))) { fprintf(stderr, "open/init\n"); return 2; }
        if (fseeko64(f, (long long)i0 * 20, SEEK_SET) != 0) { fprintf(stderr, "seek\n"); return 2; }
        static uint8_t raw[20 * 65536];
        long long left = i1 - i0, ns = 0, nt = 0;
        while (left > 0) {
            size_t want = left > 65536 ? 65536 : (size_t)left;
            size_t r = fread(raw, 20, want, f);
            if (r == 0) break;
            for (size_t i = 0; i < r; i++) {
                int64_t t; int32_t ifc; double v;
                memcpy(&t, raw + 20 * i, 8); memcpy(&ifc, raw + 20 * i + 8, 4); memcpy(&v, raw + 20 * i + 12, 8);
                int k = sep_push_sample(&g_det, t, &v, ifc, tick_cb, o);
                if (k < 0) { fprintf(stderr, "push %d at %lld\n", k, ns); return 3; }
                nt += k; ns++;
            }
            left -= (long long)r;
        }
        int kf = sep_flush(&g_det, tick_cb, o);                /* 입력 끝: 마지막 미완성 tick(보드·Jetson·QEMU 와 같게) */
        if (kf > 0) nt += kf;
        fclose(o); fclose(f);
        printf("samples %lld ticks %lld\n", ns, nt);
        return 0;
    }
    fprintf(stderr, "usage: svc_host sizes | state <mode> <samples> <t_ms> <out> | cfg <floor> <k> <out> | ticks <cfg> <ticks> <out>\n");
    return 1;
}
