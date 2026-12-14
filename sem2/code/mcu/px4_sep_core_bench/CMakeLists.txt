############################################################################
# PX4 module definition for sep_core_bench (on-board decision check and timing of the SEP alert core).
# sep_core_bench -- SEP 판정 코어(code/mcu/core)의 보드 판정 확인·처리 시간. README_px4.md 참고.
# sep_core.c / sep_tcn.c / *.h 는 install_px4.sh 가 code/mcu/core 에서 PX4 소스 트리의 모듈 폴더로 복사한다.
############################################################################
px4_add_module(
	MODULE modules__sep_core_bench
	MAIN sep_core_bench
	STACK_MAIN 8192
	COMPILE_FLAGS
		-DSEP_MAX_BG_DAYS=1
		-ffp-contract=off
		-Wno-error
		-Wno-double-promotion
		-Wno-float-equal
		-Wno-missing-prototypes
		-Wno-missing-declarations
		-Wno-cast-align
		-Wno-shadow
		-Wno-sign-compare
		-Wno-unused-parameter
		-Wno-unused-function
	SRCS
		sep_core_bench.cpp
		bench_logic.c
		sep_core.c
		sep_tcn.c
	DEPENDS
	)
