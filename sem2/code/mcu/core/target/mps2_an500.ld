/* Linker memory map for the QEMU mps2-an500 (Cortex-M7) machine.
   QEMU mps2-an500(Cortex-M7) 메모리 배치: ZBT SSRAM1 4 MB(코드, 0x0), ZBT SSRAM2/3 4 MB(자료, 0x20000000). 판정 일치 확인용 */
MEMORY
{
  FLASH (rx)  : ORIGIN = 0x00000000, LENGTH = 4096K
  SSRAM (rwx) : ORIGIN = 0x20000000, LENGTH = 4096K
}
REGION_ALIAS("RAM", SSRAM);
INCLUDE common.ld
