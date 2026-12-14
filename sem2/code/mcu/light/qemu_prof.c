/* qemu_prof.c -- QEMU mps2-an500 (Cortex-M7) runner that counts instructions per processing stage of the C core.
 * 단계별 명령어 수. qemu_light.c 와 같은 실행기에 sep_core.c 사본의 계수 지점(SEP_PROF, prof_stages.py 가 넣음)을 더했다.
 * 단계 g_prof[i] (SysTick 칸, 1 칸 = 시작 때 잰 ratio 명령어):
 *   0 집계(rs_push: 2초 표본 넣기, rs_make: 15분 평균 만들기)   1 배경 갱신(bg_update_if_due: 하루 1번 정렬·중앙값·MAD)
 *   2 Rule 조건(rule_threshold·rule_watch·rule_combine)          3 배경 버퍼에 넣기(bg_push)
 *   4 TCN 입력 버퍼(clf_update: z 계산)                         5 상태기계(ap_step, TCN 추론 포함)
 *   6 TCN 추론(sep_tcn_prob)                                    7 게이트 시점 배경 고정(clf_observe)
 * tick 입력: tick 마다 g_prof[0..7] 을 QC_CNT 파일에 쓴다. 표본 입력: 64비트 합만 마지막에 출력한다(파일 쓰기가 섞이지 않게 tick 별로 쓰지 않음).
 * 계수 지점 한 쌍의 비용(빈 쌍 1,000 번)도 재서 출력한다. 명령어 수는 사이클·시간이 아니다.
 * 컴파일 때 정함: QC_MODE(0 rule, 1 classifier, 2 gated, 3 rule window, 4 classifier window), QC_KIND(0 ticks, 1 samples), QC_IN, QC_OUT, QC_CNT. */
#include <stdio.h>
#include <string.h>
#include "sep_core.h"
#include "sep_tables.h"

extern void initialise_monitor_handles(void);
extern uint32_t _ebss;
volatile uint32_t g_prof[8];
static unsigned long long g_tot[8];
static sep_det_t g_det;
static uint8_t g_raw[20 * 4096];
static uint32_t g_cnt[8 * 4096];

#define ST_CTRL (*(volatile uint32_t *)0xE000E010)
#define ST_LOAD (*(volatile uint32_t *)0xE000E014)
#define ST_VAL (*(volatile uint32_t *)0xE000E018)
static inline uint32_t st_now(void) { return ST_VAL; }
static inline uint32_t st_elapsed(uint32_t a, uint32_t b) { return (a - b) & 0xFFFFFFu; }

static FILE *fo;
static void write_tick(const sep_tick_t *k, void *user)
{
    (void)user;
    double v[5] = {k->x[0], k->m[0], k->s[0], k->thr[0], k->p};
    int8_t b[4] = {k->state, (int8_t)k->gate_open, (int8_t)k->classifier_ran, (int8_t)k->zero_frame};
    fwrite(&k->t_end_ms, 8, 1, fo);
    fwrite(v, 8, 5, fo);
    fwrite(b, 1, 4, fo);
}

static void sh_exit(int code)
{
    uint32_t blk[2] = {0x20026u, (uint32_t)code};
    register uint32_t r0 __asm__("r0") = 0x20;
    register uint32_t *r1 __asm__("r1") = blk;
    __asm__ volatile ("bkpt 0xAB" : : "r"(r0), "r"(r1) : "memory");
}

static uint32_t calib(void)
{
    uint32_t a = st_now();
    register uint32_t n __asm__("r4") = 1000000u;
    __asm__ volatile ("1: subs %0, %0, #1\n bne 1b" : "+r"(n) : : "cc");
    return st_elapsed(a, st_now());
}

static uint32_t pair_cost(void)
{
    /* 계수 지점 한 쌍(PB/PE 와 같은 코드)을 1,000 번: 칸 수 합 */
    volatile uint32_t dummy = 0;
    uint32_t a = st_now();
    for (int i = 0; i < 1000; i++) { uint32_t v = ST_VAL; dummy += (v - ST_VAL) & 0xFFFFFFu; }
    return st_elapsed(a, st_now());
}

int main(void)
{
    initialise_monitor_handles();
    ST_LOAD = 0xFFFFFFu; ST_VAL = 0; ST_CTRL = 0x5u;
    uint32_t cal = calib();
    uint32_t pc = pair_cost();
    const sep_config_t *c = QC_MODE == 0 ? &SEP_CFG_RULE : QC_MODE == 1 ? &SEP_CFG_CLASSIFIER : QC_MODE == 2 ? &SEP_CFG_GATED : QC_MODE == 3 ? &SEP_CFG_RULE_WINDOW : &SEP_CFG_CLASSIFIER_WINDOW;
    FILE *fi = fopen(QC_IN, "rb");
    fo = fopen(QC_OUT, "wb");
    FILE *fc = QC_KIND == 0 ? fopen(QC_CNT, "wb") : 0;
    if (!fi || !fo || sep_init(&g_det, c)) { printf("open/init failed\n"); fflush(stdout); sh_exit(2); }
    setvbuf(fo, 0, _IOFBF, 1 << 16);
    long n = 0, nt = 0;
    memset((void *)g_prof, 0, sizeof g_prof);
    if (QC_KIND == 0) {
        size_t r;
        while ((r = fread(g_raw, 16, 4096, fi)) > 0) {
            for (size_t i = 0; i < r; i++) {
                int64_t t; double xd; sep_real x; sep_tick_t k;
                memcpy(&t, g_raw + 16 * i, 8); memcpy(&xd, g_raw + 16 * i + 8, 8);
                x = (sep_real)xd;
                if (sep_step_tick(&g_det, t, &x, &k)) { printf("step failed\n"); fflush(stdout); sh_exit(3); }
                for (int j = 0; j < 8; j++) { g_cnt[8 * i + j] = g_prof[j]; g_tot[j] += g_prof[j]; g_prof[j] = 0; }
                write_tick(&k, fo);
                nt++;
            }
            fwrite(g_cnt, 4, 8 * r, fc);
            n += (long)r;
        }
    } else {
        size_t r;
        while ((r = fread(g_raw, 20, 4096, fi)) > 0) {
            for (size_t i = 0; i < r; i++) {
                int64_t t; int32_t ifc; double vd; sep_real v;
                memcpy(&t, g_raw + 20 * i, 8); memcpy(&ifc, g_raw + 20 * i + 8, 4); memcpy(&vd, g_raw + 20 * i + 12, 8);
                v = (sep_real)vd;
                int k = sep_push_sample(&g_det, t, &v, ifc, write_tick, 0);
                if (k < 0) { printf("push failed %d\n", k); fflush(stdout); sh_exit(3); }
                nt += k;
                for (int j = 0; j < 8; j++) { g_tot[j] += g_prof[j]; g_prof[j] = 0; }
            }
            n += (long)r;
        }
        int k = sep_flush(&g_det, write_tick, 0);
        if (k > 0) nt += k;
        for (int j = 0; j < 8; j++) { g_tot[j] += g_prof[j]; g_prof[j] = 0; }
    }
    fclose(fi); fclose(fo); if (fc) fclose(fc);
    printf("records %ld ticks %ld infer %ld calib_counts %lu pair_counts_x1000 %lu", n, nt, (long)g_det.clf.n_infer, (unsigned long)cal, (unsigned long)pc);
    for (int j = 0; j < 8; j++) printf(" s%d_hi %lu s%d_lo %lu", j, (unsigned long)(g_tot[j] >> 32), j, (unsigned long)(g_tot[j] & 0xFFFFFFFFu));
    printf("\n");
    fflush(stdout);
    sh_exit(0);
    return 0;
}
