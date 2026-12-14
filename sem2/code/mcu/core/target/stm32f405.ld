/* Linker memory map for STM32F405 (Cortex-M4F), used only for the size builds.
   STM32F405(Cortex-M4F, 큐브위성 OBC 에 흔한 계열) 메모리 배치: Flash 1 MB, SRAM 128 KB(+ CCM 64 KB 는 쓰지 않음) */
MEMORY
{
  FLASH (rx)  : ORIGIN = 0x08000000, LENGTH = 1024K
  SRAM  (rwx) : ORIGIN = 0x20000000, LENGTH = 128K
}
REGION_ALIAS("RAM", SRAM);
INCLUDE common.ld
