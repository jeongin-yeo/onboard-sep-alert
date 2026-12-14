/* Host (x86-64) run of bench_logic.c that checks the test vectors pass before they go to the board.
 * host_test.c -- bench_logic.c 를 호스트(x86-64)에서 돌려 시험 벡터가 통과하는지 확인(gen_vectors.py 가 실행). 시간은 참고(rdtsc). */
#include <stdio.h>
#include "bench_logic.h"

static uint32_t cyc(void) { return (uint32_t)__builtin_ia32_rdtsc(); }
static void log_line(const char *s) { puts(s); }

static void pr(const char *name, const sepb_stat_t *s)
{
    printf("%-14s n=%-6u mean %10.0f  min %8u  max %8u  (host TSC ticks)\n", name, s->n, s->n ? (double)s->sum / s->n : 0.0, s->mn, s->mx);
}

int main(void)
{
    double worst = 0.0;
    int bad = sepb_verify(log_line, &worst);
    double dtcn = sepb_verify_tcn();
    printf("verify: %d of %u ticks differ, worst |dp| %.3g, tcn window |dp| %.3g, state %u B\n", bad, sepb_segment_ticks(), worst, dtcn,
           sepb_state_bytes());
    if (bad != 0 || !(dtcn < 1e-5)) return 1;
    sepb_timing_t t;
    sepb_time(cyc, 3, &t);
    pr("tick_all", &t.tick_all); pr("tick_tcn", &t.tick_tcn); pr("tick_no_tcn", &t.tick_no_tcn); pr("tick_bg_update", &t.tick_bg_update);
    pr("tcn_call", &t.tcn_call); pr("sample_push", &t.sample_push); pr("sample_tick", &t.sample_tick);

    /* 섀도 재생: 게이트만 2회 + 상시 TCN 부하 1회, 모든 tick 이 기대값과 같아야 한다 */
    if (sepb_shadow_reset() != 0) return 2;
    unsigned sbad = 0, alerts = 0, ran = 0, extra = 0, last_pass = 0;
    for (unsigned j = 0; j < 3u * sepb_segment_ticks(); j++) {
        sepb_shadow_out_t o;
        int r = sepb_shadow_step(j >= 2u * sepb_segment_ticks(), &o);
        if (r != 0) sbad++;
        alerts += o.state == 2;
        ran += o.ran;
        extra += o.extra_ran;
        last_pass = o.pass;
    }
    printf("shadow: 3 passes (%u), %u ticks differ, alert ticks %u, gated TCN runs %u, extra TCN calls %u\n", last_pass + 1, sbad, alerts, ran,
           extra);
    if (sbad != 0 || last_pass != 2 || extra != sepb_segment_ticks() - ran / 3) return 3;

    /* 비행 시연 구간(작은 사건 #11) 2회 재생: 모든 tick 이 기대값과 같고, 회마다 경보가 한 번 걸렸다가 풀려야 한다 */
    if (sepb_shadow_select(SEPB_SEG_DEMO) != 0 || sepb_shadow_reset() != 0) return 4;
    unsigned dbad = 0, enter = 0, release = 0, first_enter = 0, first_release = 0;
    int prev = 0;
    for (unsigned j = 0; j < 2u * sepb_shadow_ticks(); j++) {
        sepb_shadow_out_t o;
        if (sepb_shadow_step(0, &o) != 0) dbad++;
        if (o.state == 2 && prev != 2) { if (!enter) first_enter = o.idx; enter++; }
        if (o.state != 2 && prev == 2) { if (!release) first_release = o.idx; release++; }
        prev = o.state;
    }
    printf("demo: 2 passes of %u ticks, %u ticks differ, alert entered %u times (first at tick %u), released %u times (first at tick %u)\n",
           sepb_shadow_ticks(), dbad, enter, first_enter, release, first_release);
    if (dbad != 0 || enter != 2 || release != 2 || prev != 0) return 5;
    if (sepb_shadow_select(SEPB_SEG_BENCH) != 0 || sepb_shadow_ticks() != sepb_segment_ticks() || sepb_shadow_select(7) == 0) return 6;
    return 0;
}
