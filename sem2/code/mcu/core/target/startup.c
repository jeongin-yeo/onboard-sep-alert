/* startup.c -- Minimal Cortex-M4F/M7 startup code (vector table, .data/.bss init, FPU enable) for the size builds and QEMU runs.
 * 크기 확인용 최소 시동 코드(Cortex-M4F/M7): .data 복사, .bss 0, FPU 켬, main 호출. 실제 보드에서는 제조사 시동 코드를 쓴다. */
#include <stdint.h>
extern uint32_t _sidata, _sdata, _edata, _sbss, _ebss, _estack;
int main(void);
void Reset_Handler(void);
void Default_Handler(void) { for (;;) {} }
__attribute__((section(".isr_vector"), used)) static void (*const vectors[16])(void) = {
    (void (*)(void))(&_estack), Reset_Handler, Default_Handler, Default_Handler, Default_Handler, Default_Handler, Default_Handler,
    0, 0, 0, 0, Default_Handler, Default_Handler, 0, Default_Handler, Default_Handler};
void Reset_Handler(void)
{
    uint32_t *s = &_sidata, *d = &_sdata;
    while (d < &_edata) *d++ = *s++;
    for (d = &_sbss; d < &_ebss;) *d++ = 0;
    *(volatile uint32_t *)0xE000ED88 |= (0xFu << 20);       /* CPACR: CP10·CP11 전체 접근(FPU) */
    __asm volatile ("dsb; isb");
    main();
    for (;;) {}
}
