/* Interface of the on-board decision check, timing, shadow replay and service detector (same code in the PX4 module, host and QEMU).
 * bench_logic.h -- 보드 판정 확인과 처리 시간 측정(PX4 모듈·호스트·QEMU 에서 같은 코드). */
#ifndef SEP_BENCH_LOGIC_H
#define SEP_BENCH_LOGIC_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef uint32_t (*sepb_cycles_fn)(void);       /* 증가하는 32비트 카운터(보드: DWT CYCCNT) */
typedef void (*sepb_log_fn)(const char *line);  /* 한 줄 출력 */

typedef struct { uint64_t sum; uint32_t n, mn, mx; } sepb_stat_t;

typedef struct {
    sepb_stat_t tick_all, tick_tcn, tick_no_tcn, tick_bg_update;   /* sep_step_tick 한 번(15분 tick 하나) */
    sepb_stat_t tcn_call;                                          /* sep_tcn_prob 한 번 */
    sepb_stat_t sample_push;                                       /* sep_push_sample 한 번(2초 표본 하나, tick 이 안 끝나는 표본) */
    sepb_stat_t sample_tick;                                       /* tick 을 끝내는 표본(집계 + 판정 한 tick) */
} sepb_timing_t;

/* 저장 상태를 복구해 시험 구간을 재생하고 tick 마다 상태·TCN 점수를 기대값과 비교. 반환: 다른 tick 수(0 = 통과), 음수 = 복구 실패 */
int sepb_verify(sepb_log_fn log, double *worst_dp);
/* TCN 창 하나의 확률이 기대값과 같은지. 반환 |dp| */
double sepb_verify_tcn(void);
/* 처리 시간(사이클). reps 번 반복 */
void sepb_time(sepb_cycles_fn cyc, int reps, sepb_timing_t *out);
uint32_t sepb_state_bytes(void);
uint32_t sepb_segment_ticks(void);

/* 섀도 재생: 확인용과 따로 둔 검출기로 시험 구간을 한 tick 씩 끝없이 재생(끝나면 상태를 다시 복구, pass += 1).
 * tick 마다 기대값과 비교. extra_tcn = 1 이면 게이트가 닫힌 tick 에도 TCN 을 한 번 불러 상시 TCN 과 같은 부하(매 tick TCN 1회)를 만든다.
 * 주의: TCN 버퍼(sep_tcn.c)는 정적이라 sepb_verify/sepb_time 과 동시에 돌리면 안 된다(모듈이 막음).
 * 구간: 0 과 1 모두 비행 시연 구간(작은 사건 #11, 192 tick, 경보 진입과 해제가 한 구간에 있음)을 쓴다
 * (px4_vectors.h 의 사건 #58 구간 배열은 참조하지 않는다). sepb_shadow_select 로 고른 뒤 sepb_shadow_reset. 고르지 않으면 0. */
#define SEPB_SEG_BENCH 0     /* 둘 다 시연 구간 */
#define SEPB_SEG_DEMO  1
typedef struct {
    uint32_t idx, pass;      /* 방금 처리한 구간 tick 번호, 몇 번째 재생인지(0부터) */
    int8_t state;            /* 0 NOMINAL, 1 PRE_ALERT, 2 ALERT */
    uint8_t ran, extra_ran;  /* 게이트 TCN 이 돌았는지, 부하용 TCN 을 불렀는지 */
    float p;                 /* 게이트 TCN 점수(돌지 않았으면 NAN) */
    float x;                 /* 재생한 입력(15분 평균 계수율, #/s) */
} sepb_shadow_out_t;
int sepb_shadow_select(int seg);                               /* 0 = 성공, 음수 = 없는 구간 */
uint32_t sepb_shadow_ticks(void);                              /* 고른 구간의 tick 수 */
uint32_t sepb_demo_ticks(void);                                /* 비행 시연 구간의 tick 수 */
int sepb_shadow_reset(void);                                   /* 0 = 성공, 음수 = 복구 실패 */
int sepb_shadow_step(int extra_tcn, sepb_shadow_out_t *out);   /* 0 = 기대값과 같음, 1 = 다름, 음수 = 오류 */

/* 바깥에서 받은 입력으로 한 tick: 섀도와 같은 검출기·같은 구간이되 입력을 저장값 대신 받은 값으로 쓴다.
 * idx = 보낸 쪽이 붙인 구간 tick 번호. 다음 차례(sepb_shadow_next)와 다르거나 구간이 끝났으면 -3(처리하지 않음).
 * x_same = 받은 값이 저장된 값과 비트까지 같은지(전송 확인). 반환은 sepb_shadow_step 과 같다(기대값과 비교). 구간 끝에서 되감지 않는다. */
uint32_t sepb_shadow_next(void);
int sepb_feed_step(uint32_t idx, double x, sepb_shadow_out_t *out, int *x_same);

/* 서비스 검출기: 바깥(PC)에서 받은 tick·2초 표본을 평가 기간 처음부터 판정한다. 확인·재생과 따로 둔 상태 하나.
 * 기록 한 줄(56 바이트) = code/mcu/core/check_core.py 의 TICK(52 바이트) + 판정에 든 사이클(tick 입력일 때, 표본 입력은 0). */
typedef struct {
    int64_t t;
    double x, m, s, thr, p;
    int8_t state, gate, ran, zf;
    uint32_t cyc;
} sepb_rec_t;
typedef void (*sepb_rec_fn)(const sepb_rec_t *r, void *user);
int sepb_svc_init(int mode);                                   /* 0..4 = sep_tables.h 의 표. 0 = 성공 */
uint32_t sepb_svc_cfg_size(void);                              /* sizeof(sep_config_t): 올리는 표의 바이트 수 */
int sepb_svc_init_cfg(const uint8_t *buf, uint32_t n);        /* 올린 표(sep_config_t 그대로)로 시작 */
int sepb_svc_restore(const uint8_t *buf, uint32_t n);         /* sep_save 로 만든 상태에서 이어감(표도 상태 안에 있음) */
int sepb_svc_save(uint8_t *buf, uint32_t cap);                /* 반환 바이트 수, 음수 = 오류 */
int64_t sepb_svc_bin_ms(void);
int sepb_svc_mode(void);
int sepb_svc_tick(int64_t t, double x, sepb_cycles_fn cyc, sepb_rec_t *r);   /* 0 = 성공 */
int sepb_svc_sample(int64_t t, double v, int32_t ifc, sepb_cycles_fn cyc, sepb_rec_fn fn, void *user, uint32_t *cycles); /* 낸 tick 수 */
/* 입력 끝: 마지막 미완성 tick 을 닫는다(Jetson 의 끝 메시지·QEMU 시험과 같게). 낸 tick 수 */
int sepb_svc_flush(sepb_cycles_fn cyc, sepb_rec_fn fn, void *user, uint32_t *cycles);

#ifdef __cplusplus
}
#endif
#endif
