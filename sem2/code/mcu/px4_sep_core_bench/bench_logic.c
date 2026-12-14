/* On-board decision check and timing logic shared by the PX4 module, the host test and the QEMU test.
 * bench_logic.c -- 보드 판정 확인과 처리 시간 측정. code/mcu/core 의 코어를 그대로 쓴다(이 폴더에는 사본을 두지 않음).
 * 시험 벡터(gen_vectors.py 가 만듦):
 *   px4_vectors_demo.h  작은 사건 #11 구간 192 tick(그 직전까지 호스트에서 돌린 검출기 상태 + tick 마다 기대 상태·TCN 점수).
 *                       보드에 저장된 확인·시간 측정·비행 절차가 이 구간을 쓴다.
 *   px4_vectors.h       TCN 입력 창 하나와 그 확률(SV_ZWIN, SV_ZWIN_P), 배포 모드(SV_MODE). 사건 #58 구간 배열은 쓰지 않는다
 *                       (보드 flash 가 모자라 참조하지 않고, 평가 기간 전체를 바깥에서 보내는 서비스 검출기가 그 확인을 대신한다).
 * 서비스 검출기(sepb_svc_*): 바깥(PC)에서 받은 tick·2초 표본을 평가 기간 처음부터 끝까지 판정한다. 확인·재생과 따로 둔 상태.
 * 시간: 사이클 카운터 함수를 받아 잰다(보드 DWT CYCCNT). */
#include <math.h>
#include <string.h>
#include "bench_logic.h"
#include "sep_core.h"
#include "sep_tables.h"
#include "sep_tcn.h"
#include "px4_vectors.h"
#include "px4_vectors_demo.h"

static sep_det_t g_det;
static sep_det_t g_sh;                 /* 섀도 재생용(확인·시간 측정과 따로) */
static sep_det_t g_svc;                /* 서비스 검출기 */
static uint32_t g_si, g_pass;

/* 재생 구간: 저장 상태 + tick 입력·기대값. tick i 의 끝 시각 = t0 + i * dt */
typedef struct {
    const uint8_t *state; uint32_t state_n, n;
    int64_t t0, dt;
    const double *x; const int8_t *st; const uint8_t *ran; const float *p;
} seg_t;
static const seg_t SEG = {SD_STATE, SD_STATE_N, SD_N, SD_T0, SD_DT, SD_X, SD_STATE_EXP, SD_RAN, SD_P_EXP};

static const sep_config_t *cfg_of(int mode)
{
    switch (mode) {
    case 0: return &SEP_CFG_RULE;
    case 1: return &SEP_CFG_CLASSIFIER;
    case 2: return &SEP_CFG_GATED;
    case 3: return &SEP_CFG_RULE_WINDOW;
    case 4: return &SEP_CFG_CLASSIFIER_WINDOW;
    default: return 0;
    }
}

static void add(sepb_stat_t *s, uint32_t v)
{
    if (!s->n || v < s->mn) s->mn = v;
    if (v > s->mx) s->mx = v;
    s->sum += v;
    s->n++;
}

uint32_t sepb_state_bytes(void) { return (uint32_t)sizeof(sep_det_t); }
uint32_t sepb_segment_ticks(void) { return SEG.n; }

int sepb_verify(sepb_log_fn log, double *worst_dp)
{
    int bad = 0;
    double worst = 0.0;
    if (sep_restore(&g_det, SEG.state, SEG.state_n) != SEP_OK) {
        if (log) log("restore failed (state layout differs?)");
        return -1;
    }
    for (uint32_t i = 0; i < SEG.n; i++) {
        sep_tick_t k;
        double x = SEG.x[i];
        if (sep_step_tick(&g_det, SEG.t0 + (int64_t)i * SEG.dt, &x, &k) != SEP_OK) { bad++; continue; }
        int same = k.state == SEG.st[i] && (int)k.classifier_ran == (int)SEG.ran[i];
        if (SEG.ran[i] && k.classifier_ran) {
            double dp = fabs(k.p - (double)SEG.p[i]);
            if (dp > worst) worst = dp;
            if (!(dp < 1e-5)) same = 0;
        }
        if (!same) bad++;
    }
    if (worst_dp) *worst_dp = worst;
    return bad;
}

int sepb_shadow_select(int seg) { return (seg == SEPB_SEG_BENCH || seg == SEPB_SEG_DEMO) ? 0 : -1; }
uint32_t sepb_shadow_ticks(void) { return SEG.n; }
uint32_t sepb_demo_ticks(void) { return SD_N; }

int sepb_shadow_reset(void)
{
    g_si = 0;
    g_pass = 0;
    return sep_restore(&g_sh, SEG.state, SEG.state_n) == SEP_OK ? 0 : -1;
}

/* 한 tick. x_in 이 있으면 저장된 입력 대신 그 값을 쓴다(바깥에서 받은 입력). 기대값과의 비교는 같다 */
static int step(int extra_tcn, const double *x_in, sepb_shadow_out_t *o)
{
    if (g_si >= SEG.n) {                                  /* 구간 끝 → 같은 상태에서 다시 */
        if (sep_restore(&g_sh, SEG.state, SEG.state_n) != SEP_OK) return -1;
        g_si = 0;
        g_pass++;
    }
    const uint32_t i = g_si++;
    sep_tick_t k;
    double x = x_in ? *x_in : SEG.x[i];
    const double x_used = x;
    if (sep_step_tick(&g_sh, SEG.t0 + (int64_t)i * SEG.dt, &x, &k) != SEP_OK) return -2;
    int same = k.state == SEG.st[i] && (int)k.classifier_ran == (int)SEG.ran[i];
    if (SEG.ran[i] && k.classifier_ran && !(fabs(k.p - (double)SEG.p[i]) < 1e-5)) same = 0;
    o->idx = i;
    o->pass = g_pass;
    o->state = (int8_t)k.state;
    o->ran = (uint8_t)(k.classifier_ran != 0);
    o->p = k.classifier_ran ? (float)k.p : NAN;
    o->x = (float)x_used;
    o->extra_ran = 0;
    if (extra_tcn && !k.classifier_ran) {                 /* 상시 TCN 부하: 매 tick TCN 한 번 */
        o->extra_ran = 1;
        if (!(fabs((double)sep_tcn_prob(SV_ZWIN) - SV_ZWIN_P) < 1e-5)) same = 0;
    }
    return same ? 0 : 1;
}

int sepb_shadow_step(int extra_tcn, sepb_shadow_out_t *o) { return step(extra_tcn, 0, o); }

uint32_t sepb_shadow_next(void) { return g_si; }

int sepb_feed_step(uint32_t idx, double x, sepb_shadow_out_t *o, int *x_same)
{
    if (g_si >= SEG.n || idx != g_si) return -3;          /* 차례가 아닌 번호: 처리하지 않음 */
    if (x_same) *x_same = memcmp(&x, &SEG.x[idx], sizeof x) == 0;
    return step(0, &x, o);
}

double sepb_verify_tcn(void)
{
    return fabs((double)sep_tcn_prob(SV_ZWIN) - SV_ZWIN_P);
}

void sepb_time(sepb_cycles_fn cyc, int reps, sepb_timing_t *o)
{
    memset(o, 0, sizeof *o);
    volatile float sink = 0.0f;
    for (int r = 0; r < reps; r++) {
        /* 1) 실제 구간 tick 재생(상태 복구부터) */
        sep_restore(&g_det, SEG.state, SEG.state_n);
        for (uint32_t i = 0; i < SEG.n; i++) {
            sep_tick_t k;
            double x = SEG.x[i];
            uint32_t a = cyc();
            sep_step_tick(&g_det, SEG.t0 + (int64_t)i * SEG.dt, &x, &k);
            uint32_t e = cyc() - a;
            add(&o->tick_all, e);
            add(k.classifier_ran ? &o->tick_tcn : &o->tick_no_tcn, e);
            if (k.bg_updated[0]) add(&o->tick_bg_update, e);
        }
        /* 2) TCN 한 번 */
        uint32_t a = cyc();
        sink += sep_tcn_prob(SV_ZWIN);
        add(&o->tcn_call, cyc() - a);
    }
    /* 3) 표본 집계: 새 검출기에 합성 2초 표본 하루치(43,200개). 값은 조용한 수준(0.5 #/s), IFC 없음 */
    sep_init(&g_det, cfg_of(SV_MODE));
    int64_t t0 = 1735689600000LL;                          /* 2025-01-01 00:00 UTC */
    for (int32_t j = 0; j < 43200; j++) {
        double v = 0.5 + 0.01 * (double)(j % 7);
        uint32_t a = cyc();
        int k = sep_push_sample(&g_det, t0 + 2000LL * j, &v, 0, 0, 0);
        uint32_t e = cyc() - a;
        add(k > 0 ? &o->sample_tick : &o->sample_push, e);
    }
    (void)sink;
}

/* ---------------- 서비스 검출기 ---------------- */
static void to_rec(const sep_tick_t *k, uint32_t cyc, sepb_rec_t *r)
{
    r->t = k->t_end_ms;
    r->x = k->x[0]; r->m = k->m[0]; r->s = k->s[0]; r->thr = k->thr[0]; r->p = k->p;
    r->state = k->state; r->gate = (int8_t)k->gate_open; r->ran = (int8_t)k->classifier_ran; r->zf = (int8_t)k->zero_frame;
    r->cyc = cyc;
}

int sepb_svc_init(int mode)
{
    const sep_config_t *c = cfg_of(mode);
    return c && sep_init(&g_svc, c) == SEP_OK ? 0 : -1;
}

uint32_t sepb_svc_cfg_size(void) { return (uint32_t)sizeof(sep_config_t); }

int sepb_svc_init_cfg(const uint8_t *buf, uint32_t n)
{
    sep_config_t c;
    if (n != sizeof c) return -1;
    memcpy(&c, buf, sizeof c);
    return sep_init(&g_svc, &c) == SEP_OK ? 0 : -2;
}

int sepb_svc_restore(const uint8_t *buf, uint32_t n) { return sep_restore(&g_svc, buf, n) == SEP_OK ? 0 : -1; }
int sepb_svc_save(uint8_t *buf, uint32_t cap) { return sep_save(&g_svc, buf, cap); }
int64_t sepb_svc_bin_ms(void) { return g_svc.cfg.bin_ms; }
int sepb_svc_mode(void) { return g_svc.cfg.ap.mode; }

int sepb_svc_tick(int64_t t, double x, sepb_cycles_fn cyc, sepb_rec_t *r)
{
    sep_tick_t k;
    uint32_t a = cyc();
    int e = sep_step_tick(&g_svc, t, &x, &k);
    uint32_t d = cyc() - a;
    if (e != SEP_OK) return e;
    to_rec(&k, d, r);
    return 0;
}

typedef struct { sepb_rec_fn fn; void *user; sepb_cycles_fn cyc; uint32_t cb; } svc_cb_t;

/* tick 기록(SD 쓰기·CRC)은 실험 장치 쪽 일이라 표본 처리 사이클에서 뺀다 */
static void svc_cb(const sep_tick_t *k, void *user)
{
    svc_cb_t *c = (svc_cb_t *)user;
    uint32_t a = c->cyc();
    sepb_rec_t r;
    to_rec(k, 0, &r);                                      /* 표본 입력의 tick 은 cyc 를 바깥(표본 누적)에서 채운다 */
    c->fn(&r, c->user);
    c->cb += c->cyc() - a;
}

int sepb_svc_sample(int64_t t, double v, int32_t ifc, sepb_cycles_fn cyc, sepb_rec_fn fn, void *user, uint32_t *cycles)
{
    svc_cb_t c = {fn, user, cyc, 0};
    uint32_t a = cyc();
    int k = sep_push_sample(&g_svc, t, &v, ifc, svc_cb, &c);
    *cycles = cyc() - a - c.cb;
    return k;
}

int sepb_svc_flush(sepb_cycles_fn cyc, sepb_rec_fn fn, void *user, uint32_t *cycles)
{
    svc_cb_t c = {fn, user, cyc, 0};
    uint32_t a = cyc();
    int k = sep_flush(&g_svc, svc_cb, &c);
    *cycles = cyc() - a - c.cb;
    return k;
}
