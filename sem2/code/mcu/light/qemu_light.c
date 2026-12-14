/* qemu_light.c -- QEMU mps2-an500 (Cortex-M7) runner for the lightweight variants: per-tick results plus instruction counts and peak stack depth.
 * 경량화 변형 비교용 실행기. core/target/qemu_core.c 에 두 가지를 더했다.
 *  1) 명령어 수: QEMU 를 -icount shift=0(명령어 하나 = 가상 1 ns)으로 돌리고 SysTick(프로세서 클록, 24비트 하향)을 읽는다.
 *     시작할 때 알려진 수의 명령어 고리로 SysTick 한 칸이 명령어 몇 개인지 잰다(ratio). tick 입력이면 tick 마다 명령어 수를 파일로 쓴다.
 *     명령어 수는 사이클이 아니다(파이프라인·캐시·메모리 대기는 없음). 하드웨어와 무관한 연산량 지표로만 쓴다.
 *  2) 스택: main 진입 때 .bss 끝 ~ 현재 SP 아래를 무늬로 채우고, 끝나면 무늬가 지워진 깊이를 잰다.
 * 값의 형(sep_real: double 또는 float)은 변형 코어의 sep_core.h 가 정한다.
 * 컴파일 때 정함: QC_MODE(0 rule, 1 always-on TCN, 2 gated, 3 rule window, 4 TCN window), QC_KIND(0 ticks, 1 samples), QC_IN, QC_OUT, QC_CNT(tick 별 명령어 수 파일, ticks 만). */
#include <stdio.h>
#include <string.h>
#include "sep_core.h"
#include "sep_tables.h"

extern void initialise_monitor_handles(void);
extern uint32_t _ebss;
static sep_det_t g_det;
static uint8_t g_raw[20 * 4096];
static uint32_t g_cnt[4096];

#define ST_CTRL (*(volatile uint32_t *)0xE000E010)
#define ST_LOAD (*(volatile uint32_t *)0xE000E014)
#define ST_VAL (*(volatile uint32_t *)0xE000E018)
static inline uint32_t st_now(void) { return ST_VAL; }
static inline uint32_t st_elapsed(uint32_t a, uint32_t b) { return (a - b) & 0xFFFFFFu; }   /* 하향 계수 */

static int g_fo;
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
    /* subs·bne 2 개 × 1,000,000 번 = 2,000,000 명령어 */
    uint32_t a = st_now();
    register uint32_t n __asm__("r4") = 1000000u;
    __asm__ volatile ("1: subs %0, %0, #1\n bne 1b" : "+r"(n) : : "cc");
    uint32_t c = st_elapsed(a, st_now());
    return c;
}

int main(void)
{
    /* 스택 무늬: .bss 끝 + 64 ~ 현재 SP - 64 */
    uint32_t sp; __asm__ volatile ("mov %0, sp" : "=r"(sp));
    uint32_t *lo = (uint32_t *)(((uint32_t)&_ebss + 64) & ~3u), *hi = (uint32_t *)((sp - 64) & ~3u);
    for (uint32_t *p = lo; p < hi; p++) *p = 0xA5A5A5A5u;

    initialise_monitor_handles();
    ST_LOAD = 0xFFFFFFu; ST_VAL = 0; ST_CTRL = 0x5u;     /* 켬, 프로세서 클록, 인터럽트 없음 */
    uint32_t cal = calib();
    const sep_config_t *c = QC_MODE == 0 ? &SEP_CFG_RULE : QC_MODE == 1 ? &SEP_CFG_CLASSIFIER : QC_MODE == 2 ? &SEP_CFG_GATED
                          : QC_MODE == 3 ? &SEP_CFG_RULE_WINDOW : &SEP_CFG_CLASSIFIER_WINDOW;
    FILE *fi = fopen(QC_IN, "rb");
    fo = fopen(QC_OUT, "wb");
    FILE *fc = QC_KIND == 0 ? fopen(QC_CNT, "wb") : 0;
    if (!fi || !fo || sep_init(&g_det, c)) { printf("open/init failed\n"); fflush(stdout); sh_exit(2); }
    setvbuf(fo, 0, _IOFBF, 1 << 16);
    long n = 0, nt = 0;
    unsigned long long tot = 0;
    uint32_t mx = 0;
    if (QC_KIND == 0) {
        size_t r;
        while ((r = fread(g_raw, 16, 4096, fi)) > 0) {
            for (size_t i = 0; i < r; i++) {
                int64_t t; double xd; sep_real x; sep_tick_t k;
                memcpy(&t, g_raw + 16 * i, 8); memcpy(&xd, g_raw + 16 * i + 8, 8);
                x = (sep_real)xd;
                uint32_t a = st_now();
                if (sep_step_tick(&g_det, t, &x, &k)) { printf("step failed\n"); fflush(stdout); sh_exit(3); }
                uint32_t e = st_elapsed(a, st_now());
                g_cnt[i] = e; tot += e; if (e > mx) mx = e;
                write_tick(&k, fo);
                nt++;
            }
            fwrite(g_cnt, 4, r, fc);
            n += (long)r;
        }
    } else {
        size_t r;
        while ((r = fread(g_raw, 20, 4096, fi)) > 0) {
            for (size_t i = 0; i < r; i++) {
                int64_t t; int32_t ifc; double vd; sep_real v;
                memcpy(&t, g_raw + 20 * i, 8); memcpy(&ifc, g_raw + 20 * i + 8, 4); memcpy(&vd, g_raw + 20 * i + 12, 8);
                v = (sep_real)vd;
                uint32_t a = st_now();
                int k = sep_push_sample(&g_det, t, &v, ifc, write_tick, 0);
                uint32_t e = st_elapsed(a, st_now());      /* tick 을 낸 표본은 파일 쓰기(세미호스팅)도 들어감 → 합·최댓값에서 뺀다(k == 0 인 표본만 셈) */
                if (k < 0) { printf("push failed %d\n", k); fflush(stdout); sh_exit(3); }
                if (k == 0) { tot += e; if (e > mx) mx = e; }
                nt += k;
            }
            n += (long)r;
        }
        int k = sep_flush(&g_det, write_tick, 0);
        if (k > 0) nt += k;
    }
    fclose(fi); fclose(fo); if (fc) fclose(fc);
    /* 위(SP)에서 아래로 훑어 무늬가 256 단어 이어지는 곳까지를 스택으로 본다(아래쪽은 세미호스팅 stdio 버퍼가 힙으로 씀) */
    uint32_t *deep = hi;
    int run_ok = 0;
    for (uint32_t *q = hi - 1; q >= lo; q--) {
        if (*q == 0xA5A5A5A5u) { if (++run_ok >= 256) break; }
        else { run_ok = 0; deep = q; }
    }
    unsigned long stack_used = (unsigned long)((uint32_t)hi - (uint32_t)deep) + 64;
    /* newlib-nano printf 는 %llu 가 없어 32비트 두 개로 */
    printf("records %ld ticks %ld infer %ld calib_counts %lu stack_bytes %lu tot_hi %lu tot_lo %lu max %lu sizeof_det %lu sizeof_real %lu\n",
           n, nt, (long)g_det.clf.n_infer, (unsigned long)cal, stack_used, (unsigned long)(tot >> 32), (unsigned long)(tot & 0xFFFFFFFFu),
           (unsigned long)mx, (unsigned long)sizeof(sep_det_t), (unsigned long)sizeof(sep_real));
    fflush(stdout);
    (void)g_fo;
    sh_exit(0);
    return 0;
}
