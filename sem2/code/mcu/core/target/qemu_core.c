/* qemu_core.c -- Cortex-M7 (QEMU mps2-an500) runner of the C core: replays a tick or sample file via semihosting and writes per-tick results.
 * Cortex-M7 바이너리(QEMU mps2-an500)로 host_core 와 같은 대조를 한다. 파일은 세미호스팅(newlib rdimon)으로 PC 에서 읽고 쓴다.
 * 컴파일 때 정함: QC_MODE(0 rule, 1 classifier, 2 gated, 3 rule_window, 4 classifier_window), QC_KIND(0 ticks 입력, 1 samples 입력), QC_IN, QC_OUT(경로 문자열).
 * 출력 레코드는 host_core.c 와 같다(52 바이트). 끝나면 세미호스팅 종료로 QEMU 를 닫는다.
 * 선택(다른 하드웨어와 같은 실험 묶음 S·X): QC_CFG = 표 파일(sep_config_t 그대로, 예: CRaTER 레시피)로 시작,
 *   QC_STATE = 상태 파일. QC_STOP_AT = 이 입력 번호에서 멈춤(전원 차단과 같게: 끝 tick 을 닫지 않고 그냥 끝냄). 그 전까지 하루가 끝나는 tick 마다
 *   [다음 입력 번호 int64][바이트 수 int32][sep_save] 를 QC_STATE 에 덮어씀(보드 e4 의 하루마다 저장과 같음).
 *   QC_RESTORE = QC_STATE 에서 복구하고 그 입력 번호부터 끝까지, 출력은 QC_OUT 에 이어 씀(저장 뒤 멈춤 전까지의 tick 은 겹쳐 나옴 → 분석에서 같은지).
 * 선택: QC_WEIGHTS = 가중치 표 파일(core/sep_tcn.c sep_tcn_load, 보드 'sep_core_bench weights load'·svc_host ticks 의 w.bin 과 같음).
 *   X(보드 e5)는 CRaTER 파인튜닝 가중치의 Rule-gated 라서, 없으면 컴파일된 Metop 가중치로 돌아 호스트 기준과 어긋난다. */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "../sep_core.h"
#include "../sep_tables.h"
#ifdef QC_WEIGHTS
#include "../sep_tcn.h"
static uint8_t g_wb[65536];
#endif

extern void initialise_monitor_handles(void);
static sep_det_t g_det;
static uint8_t g_raw[20 * 4096];
static uint8_t g_sbuf[sizeof(sep_det_t) + 64];
static int g_day_end = 0;                                  /* 이번 입력에서 하루가 끝나는 tick 이 나왔나(상태 저장 시점) */
#ifdef QC_CFG
static sep_config_t g_cfg;
#endif

static void write_tick(const sep_tick_t *k, void *user)
{
    FILE *f = (FILE *)user;
    double v[5] = {k->x[0], k->m[0], k->s[0], k->thr[0], k->p};
    int8_t b[4] = {k->state, (int8_t)k->gate_open, (int8_t)k->classifier_ran, (int8_t)k->zero_frame};
    fwrite(&k->t_end_ms, 8, 1, f);
    fwrite(v, 8, 5, f);
    fwrite(b, 1, 4, f);
    if (k->t_end_ms % 86400000LL == 0) g_day_end = 1;
}

#if defined(QC_STATE) && !defined(QC_RESTORE)
static void save_state(long long next)
{
    int n = sep_save(&g_det, g_sbuf, sizeof g_sbuf);
    FILE *f = fopen(QC_STATE, "wb");
    if (n <= 0 || !f) { printf("save failed\n"); return; }
    int32_t nn = n;
    fwrite(&next, 8, 1, f); fwrite(&nn, 4, 1, f); fwrite(g_sbuf, 1, (size_t)n, f);
    fclose(f);
}
#endif

static void sh_exit(int code)
{
    /* SYS_EXIT_EXTENDED(0x20): ADP_Stopped_ApplicationExit, 종료 코드 */
    uint32_t blk[2] = {0x20026u, (uint32_t)code};
    register uint32_t r0 __asm__("r0") = 0x20;
    register uint32_t *r1 __asm__("r1") = blk;
    __asm__ volatile ("bkpt 0xAB" : : "r"(r0), "r"(r1) : "memory");
}

int main(void)
{
    initialise_monitor_handles();
    const sep_config_t *c = QC_MODE == 0 ? &SEP_CFG_RULE : QC_MODE == 1 ? &SEP_CFG_CLASSIFIER : QC_MODE == 2 ? &SEP_CFG_GATED :
                            QC_MODE == 3 ? &SEP_CFG_RULE_WINDOW : &SEP_CFG_CLASSIFIER_WINDOW;
#ifdef QC_CFG
    FILE *fc = fopen(QC_CFG, "rb");
    size_t got = fc ? fread(&g_cfg, 1, sizeof g_cfg, fc) : 0;
    if (!fc || got != sizeof g_cfg) { printf("cfg failed %d %u %u\n", fc != 0, (unsigned)got, (unsigned)sizeof g_cfg); sh_exit(2); }
    fclose(fc);
    c = &g_cfg;
#endif
    long long start = 0;
#ifdef QC_RESTORE
    FILE *fs = fopen(QC_STATE, "rb");
    int32_t sn = 0;
    if (!fs || fread(&start, 8, 1, fs) != 1 || fread(&sn, 4, 1, fs) != 1 || fread(g_sbuf, 1, (size_t)sn, fs) != (size_t)sn) { printf("state read failed\n"); sh_exit(2); }
    fclose(fs);
    FILE *fi = fopen(QC_IN, "rb"), *fo = fopen(QC_OUT, "ab");
    if (!fi || !fo || sep_restore(&g_det, g_sbuf, (uint32_t)sn) != SEP_OK) { printf("open/restore failed\n"); sh_exit(2); }
    fseek(fi, (long)(start * (QC_KIND == 0 ? 16 : 20)), SEEK_SET);
#else
    FILE *fi = fopen(QC_IN, "rb"), *fo = fopen(QC_OUT, "wb");
    if (!fi || !fo || sep_init(&g_det, c)) { printf("open/init failed\n"); sh_exit(2); }
#endif
    (void)c;
#ifdef QC_WEIGHTS
    {
        FILE *fw = fopen(QC_WEIGHTS, "rb");
        size_t nw = fw ? fread(g_wb, 1, sizeof g_wb, fw) : 0;
        if (fw) fclose(fw);
        int rc = sep_tcn_load(g_wb, (uint32_t)nw);
        uint32_t crc = 0;
        sep_tcn_loaded(&crc);
        printf("weights rc %d crc %08lx\n", rc, (unsigned long)crc);
        if (rc != 0) sh_exit(4);
    }
#endif
    setvbuf(fo, 0, _IOFBF, 1 << 16);
    long n = (long)start, nt = 0;
    if (QC_KIND == 0) {
        size_t r;
        while ((r = fread(g_raw, 16, 4096, fi)) > 0) {
            for (size_t i = 0; i < r; i++) {
                int64_t t; double x; sep_tick_t k;
                memcpy(&t, g_raw + 16 * i, 8); memcpy(&x, g_raw + 16 * i + 8, 8);
#ifdef QC_STOP_AT
                if (n + (long)i >= QC_STOP_AT) { fclose(fo); printf("stopped at %ld ticks %ld\n", n + (long)i, nt); sh_exit(0); }
#endif
                if (sep_step_tick(&g_det, t, &x, &k)) { printf("step failed\n"); sh_exit(3); }
                g_day_end = 0;
                write_tick(&k, fo);
                nt++;
#if defined(QC_STATE) && !defined(QC_RESTORE)
                if (g_day_end) save_state((long long)(n + (long)i + 1));
#endif
            }
            n += (long)r;
        }
    } else {
        size_t r;
        while ((r = fread(g_raw, 20, 4096, fi)) > 0) {
            for (size_t i = 0; i < r; i++) {
                int64_t t; int32_t ifc; double v;
                memcpy(&t, g_raw + 20 * i, 8); memcpy(&ifc, g_raw + 20 * i + 8, 4); memcpy(&v, g_raw + 20 * i + 12, 8);
#ifdef QC_STOP_AT
                if (n + (long)i >= QC_STOP_AT) { fclose(fo); printf("stopped at %ld ticks %ld\n", n + (long)i, nt); sh_exit(0); }
#endif
                g_day_end = 0;
                int k = sep_push_sample(&g_det, t, &v, ifc, write_tick, fo);
                if (k < 0) { printf("push failed %d\n", k); sh_exit(3); }
                nt += k;
#if defined(QC_STATE) && !defined(QC_RESTORE)
                if (g_day_end) save_state((long long)(n + (long)i + 1));
#endif
            }
            n += (long)r;
        }
        int k = sep_flush(&g_det, write_tick, fo);
        if (k > 0) nt += k;
    }
    fclose(fi); fclose(fo);
    printf("records %ld ticks %ld infer %ld\n", n, nt, (long)g_det.clf.n_infer);   /* newlib-nano printf 는 %lld 없음 */
    sh_exit(0);
    return 0;
}
