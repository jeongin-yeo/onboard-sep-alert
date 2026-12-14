/* Cortex-M7 (QEMU mps2-an500) run of bench_logic.c that checks the test vectors and the host-saved detector state on an ARM build.
 * qemu_main.c -- bench_logic.c 를 QEMU mps2-an500(Cortex-M7)에서 돌려 ARM 빌드에서도 시험 벡터가 통과하는지 확인(run_qemu.py).
 * 호스트(x86-64)에서 저장한 검출기 상태를 ARM 에서 복구할 수 있는지(구조체 배치가 같은지)도 이것으로 확인된다. QEMU 는 시간을 재지 않는다.
 * newlib-nano printf 는 실수를 찍지 못해 점수 차는 1e-9 단위 정수로 찍는다. 끝나면 세미호스팅으로 QEMU 를 끝낸다(code/mcu/light/qemu_light.c 와 같음). */
#include <stdint.h>
#include <stdio.h>
#include "bench_logic.h"

extern void initialise_monitor_handles(void);
static void log_line(const char *s) { puts(s); }

static void sh_exit(int code)
{
    uint32_t blk[2] = {0x20026u, (uint32_t)code};
    register uint32_t r0 __asm__("r0") = 0x20;
    register uint32_t *r1 __asm__("r1") = blk;
    __asm__ volatile ("bkpt 0xAB" : : "r"(r0), "r"(r1) : "memory");
}

int main(void)
{
    initialise_monitor_handles();
    double worst = 0.0;
    int bad = sepb_verify(log_line, &worst);
    double dtcn = sepb_verify_tcn();
    printf("qemu verify: %d of %u ticks differ, worst |dp| %lu e-9, tcn window |dp| %lu e-9, state %u B\n", bad,
           (unsigned)sepb_segment_ticks(), (unsigned long)(worst * 1e9 + 0.5), (unsigned long)(dtcn * 1e9 + 0.5), (unsigned)sepb_state_bytes());
    /* 비행 시연 구간(작은 사건 #11) 한 번 재생: ARM 에서도 모든 tick 이 기대값과 같고 경보가 한 번 걸렸다 풀리는지 */
    unsigned dbad = 0, enter = 0, release = 0, at_in = 0, at_out = 0;
    int prev = 0, sel = sepb_shadow_select(SEPB_SEG_DEMO), rst = sepb_shadow_reset();
    for (unsigned j = 0; sel == 0 && rst == 0 && j < sepb_shadow_ticks(); j++) {
        sepb_shadow_out_t o;
        if (sepb_shadow_step(0, &o) != 0) dbad++;
        if (o.state == 2 && prev != 2) { enter++; at_in = o.idx; }
        if (o.state != 2 && prev == 2) { release++; at_out = o.idx; }
        prev = o.state;
    }
    printf("qemu demo: select %d restore %d, %u of %u ticks differ, alert entered %u (tick %u), released %u (tick %u)\n", sel, rst, dbad,
           (unsigned)sepb_shadow_ticks(), enter, at_in, release, at_out);
    fflush(stdout);
    sh_exit((bad == 0 && dtcn < 1e-5 && sel == 0 && rst == 0 && dbad == 0 && enter == 1 && release == 1) ? 0 : 1);
    return 0;
}
