/* Host tool that runs the detector core up to a test segment and writes the saved state, per-tick expectations and one TCN input window.
 * gen_host.c -- 보드 시험 벡터 생성기(호스트, gen_vectors.py 가 컴파일·실행). code/mcu/core 코어를 그대로 쓴다.
 *   gen_host <mode> <ticks_in.bin> <t_start_ms> <t_stop_ms> <state.bin> <seg.bin> <zwin.bin>
 *   1) 평가 기간 처음부터 t_start 직전 tick 까지 sep_step_tick → 그 상태를 sep_save 로 state.bin
 *   2) t_start ≤ t ≤ t_stop 구간을 이어서 돌리며 tick 마다 [int64 t, f64 x, f64 thr, f64 p, i8 state, u8 ran, u8 bg_updated, i8 pad] 을 seg.bin
 *   3) 구간에서 TCN 을 처음 돈 tick 에 TCN 이 본 입력 창 z[40](float) 과 그 확률 p(f64) 를 zwin.bin
 * mode: 0 always_on_rule, 1 always_on_classifier, 2 gated. 배경 창 상한은 보드와 같게 -DSEP_MAX_BG_DAYS=1 로 컴파일한다. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sep_core.h"
#include "sep_tables.h"
#include "sep_tcn.h"

static sep_det_t g_det;
static uint8_t g_buf[sizeof(sep_det_t) + 4];

int main(int argc, char **argv)
{
    if (argc < 8) { fprintf(stderr, "usage\n"); return 1; }
    int mode = atoi(argv[1]);
    const sep_config_t *c = mode == 0 ? &SEP_CFG_RULE : mode == 1 ? &SEP_CFG_CLASSIFIER : &SEP_CFG_GATED;
    long long t0 = atoll(argv[3]), t1 = atoll(argv[4]);
    FILE *fi = fopen(argv[2], "rb"), *fs = fopen(argv[5], "wb"), *fo = fopen(argv[6], "wb"), *fz = fopen(argv[7], "wb");
    if (!fi || !fs || !fo || !fz || sep_init(&g_det, c)) { fprintf(stderr, "open/init\n"); return 2; }
    int saved = 0, zdone = 0;
    long n_seg = 0;
    int64_t t; double xd;
    while (fread(&t, 8, 1, fi) == 1 && fread(&xd, 8, 1, fi) == 1) {
        if (t > t1) break;
        if (t >= t0 && !saved) {
            int n = sep_save(&g_det, g_buf, sizeof g_buf);
            if (n <= 0) { fprintf(stderr, "save %d\n", n); return 3; }
            fwrite(g_buf, 1, (size_t)n, fs);
            saved = 1;
        }
        if (saved && !zdone) {                                   /* 이 tick 에 TCN 을 돌면 그 tick 에 TCN 이 본 창(이 tick 까지 갱신된 원형 버퍼)을 남긴다 */
            sep_det_t tmp = g_det;
            sep_tick_t k0;
            double x = xd;
            sep_step_tick(&tmp, t, &x, &k0);
            if (k0.classifier_ran) {
                float z[SEP_MAX_WINDOW];
                const sep_clf_state_t *q = &tmp.clf;
                for (int i = 0; i < q->count; i++) z[i] = q->z[(q->head + i) % c->window_len][0];
                double p = k0.p;
                fwrite(z, sizeof(float), (size_t)c->window_len, fz);
                fwrite(&p, 8, 1, fz);
                zdone = 1;
            }
        }
        sep_tick_t k;
        double x = xd;
        if (sep_step_tick(&g_det, t, &x, &k)) { fprintf(stderr, "step\n"); return 4; }
        if (saved) {
            int8_t b[4] = {k.state, (int8_t)k.classifier_ran, (int8_t)k.bg_updated[0], 0};
            fwrite(&t, 8, 1, fo); fwrite(&xd, 8, 1, fo); fwrite(&k.thr[0], 8, 1, fo); fwrite(&k.p, 8, 1, fo); fwrite(b, 1, 4, fo);
            n_seg++;
        }
    }
    fclose(fi); fclose(fs); fclose(fo); fclose(fz);
    printf("state %u bytes, segment %ld ticks, zwin %d\n", (unsigned)(sizeof(sep_det_t) + 4), n_seg, zdone);
    return saved ? 0 : 5;
}
