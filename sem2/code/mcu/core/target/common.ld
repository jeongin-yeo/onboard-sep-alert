/* Common section layout shared by the target linker scripts (each defines FLASH and RAM, then includes this file).
   공통 섹션 배치. 스택은 RAM 끝에서 아래로(크기는 _min_stack 으로 확보만 확인) */
_min_stack = 0x2000;
ENTRY(Reset_Handler)
SECTIONS
{
  .isr_vector : { KEEP(*(.isr_vector)) } > FLASH
  .text : { *(.text*) *(.rodata*) KEEP(*(.init)) KEEP(*(.fini)) . = ALIGN(4); } > FLASH
  .ARM.exidx : { *(.ARM.exidx*) } > FLASH
  _sidata = LOADADDR(.data);
  .data : { _sdata = .; *(.data*) . = ALIGN(4); _edata = .; } > RAM AT > FLASH
  .bss (NOLOAD) : { _sbss = .; *(.bss*) *(COMMON) . = ALIGN(4); _ebss = .; } > RAM
  ._stack (NOLOAD) : { . = ALIGN(8); . = . + _min_stack; } > RAM
  _estack = ORIGIN(RAM) + LENGTH(RAM);
  end = _ebss; _end = _ebss;
}
