/* main_target.c -- Bare-metal entry point of the C core for the MCU size builds (build_targets.py): reads samples, steps the detector, saves state daily.
 * MCU 빌드용 진입점. 검출기 상태는 정적 전역(동적 할당 없음).
 * 표본은 검출기 버스에서 온다고 보고 board_read_sample(약한 기호)로 받는다. 매일 00:00 배경 갱신 tick 에 상태를 저장한다.
 * DWT 사이클 카운터로 표본 하나(그 표본이 낸 tick 포함)의 최대 사이클을 기록한다(실제 보드에서 읽을 값, 이 빌드는 크기 확인용). */
#include <stdint.h>
#include "../sep_core.h"
#include "../sep_tables.h"

#ifndef SEP_TARGET_MODE
#define SEP_TARGET_MODE SEP_CFG_GATED
#endif
#define DWT_CTRL (*(volatile uint32_t *)0xE0001000)
#define DWT_CYCCNT (*(volatile uint32_t *)0xE0001004)
#define DEMCR (*(volatile uint32_t *)0xE000EDFC)

static sep_det_t g_det;
static uint8_t g_save[sizeof(sep_det_t) + 4];
volatile uint32_t g_max_cycles_sample, g_alert_state, g_saved_bytes;

__attribute__((weak)) int board_read_sample(int64_t *t_ms, double *v, int32_t *ifc)
{
    static volatile int64_t reg_t; static volatile double reg_v; static volatile int32_t reg_ifc;
    *t_ms = reg_t; *v = reg_v; *ifc = reg_ifc;
    return 1;
}
__attribute__((weak)) void board_store_state(const uint8_t *buf, uint32_t n) { (void)buf; g_saved_bytes = n; }

static void on_tick(const sep_tick_t *k, void *user)
{
    (void)user;
    g_alert_state = (uint32_t)k->state;
    if (k->bg_updated[0]) {                             /* 매일 00:00 배경 갱신 tick: 상태 저장 */
        int n = sep_save(&g_det, g_save, sizeof g_save);
        if (n > 0) board_store_state(g_save, (uint32_t)n);
    }
}

int main(void)
{
    DEMCR |= 1u << 24; DWT_CYCCNT = 0; DWT_CTRL |= 1u;
    if (sep_init(&g_det, &SEP_TARGET_MODE) != SEP_OK) for (;;) {}
    for (;;) {
        int64_t t; double v; int32_t ifc;
        if (!board_read_sample(&t, &v, &ifc)) break;
        uint32_t c0 = DWT_CYCCNT;
        sep_push_sample(&g_det, t, &v, ifc, on_tick, 0);
        uint32_t dc = DWT_CYCCNT - c0;
        if (dc > g_max_cycles_sample) g_max_cycles_sample = dc;
    }
    sep_flush(&g_det, on_tick, 0);
    for (;;) {}
}
