/* Linker memory map for STM32H753 (Pixhawk 6X FMU), used only for the size builds.
   STM32H753(Pixhawk 6X FMU) 메모리 배치: 크기 확인용 최소 링커 스크립트. Flash 2 MB, DTCM 128 KB(스택·자료), AXI SRAM 512 KB */
MEMORY
{
  FLASH (rx)  : ORIGIN = 0x08000000, LENGTH = 2048K
  DTCM  (rwx) : ORIGIN = 0x20000000, LENGTH = 128K
  AXI   (rwx) : ORIGIN = 0x24000000, LENGTH = 512K
}
REGION_ALIAS("RAM", DTCM);
INCLUDE common.ld
