/* sep_core.h -- 탑재 판정 코어(onboard_detector) 전체의 C99 판(2026-10-20).
 *
 * 파이썬 onboard_detector(step.Detector 와 그 구성요소)를 그대로 옮겼다. 정의·결정은 파이썬 모듈 설명이 원본이다.
 *   resample.py   2초 표본 → bin 평균(IFC frame 제외, valid_range, 3/4 규칙, IFC 플래그 대기 25 s)
 *   step.py       계수 0 frame, tick 안 순서(결측 규칙 → 00:00 배경 갱신 → 임계 → 판정 → 배경 버퍼에 넣기)
 *   gap.py        결측 3번째 tick 의 카운터 초기화
 *   background.py 매일 00:00 UTC 배경(linear / log10), 3/4 규칙, TC 로 W 를 늘릴 때의 전환
 *   rule.py       임계·판정·결합(OR/AND)
 *   actionpoint.py 세 모드 상태기계(진입·해제 분리, 래치 게이트, 저장 임계 해제, STALE 동결)
 *   classifier.py 입력 버퍼(매 tick 갱신), log z, 게이트 시점 배경 고정
 *   table_load.py TC 에 의한 표 교체(카운터 0, 켜진 ALERT 유지, W 늘림 전환)
 * 수치: 배경·임계·평균은 double(파이썬 float64 와 같게), TCN 은 float32(sep_tcn.c).
 * 메모리: 동적 할당 없음. 크기는 아래 SEP_MAX_* 로 컴파일 때 정한다(배포 설정: 채널 1, W 1일, 입력 40 tick).
 * 재진입 불가(TCN 작업 버퍼가 정적). 시각은 1970 이후 UTC ms(int64).
 */
#ifndef SEP_CORE_H
#define SEP_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef SEP_MAX_CH
#define SEP_MAX_CH 1                 /* 채널 수 상한(배포: omni_p6 하나) */
#endif
#ifndef SEP_MAX_BG_DAYS
#define SEP_MAX_BG_DAYS 7            /* 배경 창 W 상한 [day] */
#endif
#ifndef SEP_BINS_PER_DAY
#define SEP_BINS_PER_DAY 96          /* 15분 bin */
#endif
#ifndef SEP_MAX_WINDOW
#define SEP_MAX_WINDOW 40            /* TCN 입력 길이 상한 [tick] */
#endif
#define SEP_BG_CAP ((SEP_MAX_BG_DAYS + 2) * SEP_BINS_PER_DAY)   /* 갱신 사이에 버퍼가 하루치 더 쌓임 */
#define SEP_PENDING_CAP 32           /* IFC 플래그를 기다리는 표본(25 s ÷ 2 s ≈ 13) */
#define SEP_WIN_CAP 32               /* fraction-of-window 지속의 이력 길이 상한 [tick](actionpoint.WIN_CAP) */
#define SEP_OPEN_BINS 4              /* 동시에 열린 bin(현재 bin + 대기 표본의 bin) */

enum { SEP_STALE = 0, SEP_FALSE = 1, SEP_TRUE = 2 };                      /* rule.watch */
enum { SEP_NOMINAL = 0, SEP_PRE_ALERT = 1, SEP_ALERT = 2 };               /* actionpoint 상태 */
enum { SEP_MODE_RULE = 0, SEP_MODE_CLASSIFIER = 1, SEP_MODE_GATED = 2 };  /* always_on_rule, always_on_classifier, gated */
enum { SEP_OR = 0, SEP_AND = 1 };
enum { SEP_SPACE_LINEAR = 0, SEP_SPACE_LOG10 = 1 };
enum { SEP_OK = 0, SEP_ERR_ARG = -1, SEP_ERR_ORDER = -2, SEP_ERR_CAP = -3, SEP_ERR_IMMUTABLE = -4, SEP_ERR_STATE = -5 };

/* 채널 watchpoint 값(watchpoint table) */
typedef struct {
    double bg_window_days;           /* W [day] */
    double k;                        /* 무차원 */
    double floor;                    /* 1계수 해상도 [#/s] */
    int32_t sample_ratio;            /* 채널 누적 간격 ÷ 표본 간격 */
    int32_t space;                   /* SEP_SPACE_* */
    /* 다른 궤도 레시피용(2026-11-18). 0 이면 이전과 같은 동작이라 기존 표(위치 초기화)는 그대로 쓴다.
       임계 = max(10^(m + max(k·s, offset_min)), floor)(log) / max(m + max(k·s, offset_min), floor)(linear) */
    double offset_min;               /* 최소 여유 D [dex 또는 #/s], 0 = 없음 */
    double bg_min_frac;              /* 배경 창 안 관측 bin 최소 비율, 0 = 3/4(이전 규칙). 레시피 0.25 */
    int32_t bg_carry_days;           /* 배경을 못 낸 날 마지막 유효 배경을 이어 쓰는 최대 날 수, 0 = 안 씀. 레시피 3 */
    int32_t reserved;
} sep_channel_cfg_t;

/* actionpoint table + 분류기 설정. 생략 값은 -1(release_n, release_m) 또는 has_tau = 0 */
typedef struct {
    int32_t mode;                    /* SEP_MODE_* (실험 조건, 표 밖) */
    int32_t gate_n, alert_m;         /* N, M [tick] */
    int32_t release_n, release_m;    /* -1 = 진입 횟수와 같음 */
    int32_t combine;                 /* SEP_OR / SEP_AND */
    int32_t alert_by_rule;           /* 0 = classifier(결정), 1 = rule(IAA 비교용) */
    int32_t gate_close_latch;        /* 0 = rule, 1 = classifier(래치) */
    int32_t has_tau;                 /* tau_start/tau_end 를 쓰는지 */
    double tau_start, tau_end;       /* 진입 p ≥ tau_start, 해제 p ≤ tau_end */
    double tau;                      /* has_tau = 0 일 때 확률 임계 */
    /* fraction-of-window 지속(2026-11-07, actionpoint.APConfig.persistence == "window"): 0 = 연속(위 N·M), 1 = 창 비율.
       진입: 최근 win_entry_n tick 중 관측 ≥ ceil(win_obs·n) 이고 조건 참 ≥ win_entry_q·관측(>0). 해제: 최근 win_release_n tick 중
       (저장 임계 / tau_end) 위 ≤ win_release_q·관측. 규칙·상시 분류기 모드, 채널 1개. 결측 3번째 tick 초기화는 쓰지 않음 */
    int32_t persist_window;
    int32_t win_entry_n, win_release_n;
    double win_entry_q, win_release_q, win_obs;
    /* 결측 만료(2026-11-29, actionpoint.APConfig.expire_missing): 규칙 채널이 모두 결측인 tick 이 이만큼 이어지면 판정 뒤 NOMINAL. 0 = 안 씀 */
    int32_t expire_missing;
} sep_ap_cfg_t;

typedef struct {
    int32_t n_ch;                    /* 채널 수(≤ SEP_MAX_CH) */
    sep_channel_cfg_t ch[SEP_MAX_CH];
    uint8_t is_watchpoint[SEP_MAX_CH];   /* 규칙 판정 결합 채널 */
    uint8_t is_classifier_input[SEP_MAX_CH];
    int32_t zero_frame_ch;           /* 계수 0 frame 기준 채널, -1 = 적용 안 함 */
    int64_t bin_ms;                  /* 집계 길이 */
    int32_t nominal;                 /* bin 당 명목 표본 수 */
    sep_ap_cfg_t ap;
    int32_t use_classifier;          /* TCN 사용 */
    int32_t window_len;              /* TCN 입력 길이(≤ SEP_MAX_WINDOW, 모델 TCN_WINDOW 와 같아야 함) */
    int32_t freeze_gate_open;        /* gated 게이트 시점 배경 고정 */
    double z_eps_log, z_eps, z_clip; /* 0.05 dex, 1.0 #/s, 10 */
    int32_t freeze_max;              /* 고정 상한 [tick](2026-11-29, classifier.freeze_max): ALERT 진입 tick 뒤 이만큼 지나면 매일 배경. 0 = 해제까지 */
} sep_config_t;

/* ---- 내부 상태(그대로 저장·복구할 수 있게 포인터 없는 고정 크기 구조체) ---- */
typedef struct { int64_t t; double v; uint8_t valid; } sep_pend_t;
typedef struct { int64_t end; double sum; int32_t n_used, n_total, n_ifc, n_invalid, n_unflagged, used; } sep_acc_t;
typedef struct {
    sep_pend_t pend[SEP_PENDING_CAP];
    int32_t n_pend;
    sep_acc_t acc[SEP_OPEN_BINS];
    int64_t last_flag_t; int32_t last_flag, has_last_flag;
    int64_t next_end; int32_t has_next_end;
    int64_t last_t; int32_t has_last_t;
    int64_t n_timeouts;
} sep_resampler_t;

typedef struct {
    int64_t t[SEP_BG_CAP]; double v[SEP_BG_CAP];
    int32_t head, count;             /* 원형 버퍼 */
    double m, s;
    double floor;                    /* 처음 표의 floor(파이썬 Background 와 같이 표 교체 뒤에도 그대로) */
    int64_t w_ms; int32_t min_bins;
    int64_t next_update; int32_t has_next_update;
    int64_t updated_at; int32_t has_updated_at;
    int32_t pending;                 /* TC 로 W 를 늘리는 중 */
    int64_t pend_w_ms; int32_t pend_min_bins; sep_channel_cfg_t pend_cfg;
    double min_frac;                 /* 표의 bg_min_frac(0 이면 0.75) */
    int32_t carry_days, has_last;    /* 배경 이월(표의 bg_carry_days), 마지막 유효 배경 */
    int64_t last_day; double last_m, last_s;
} sep_background_t;

typedef struct {
    int32_t state, n_rule, n_cls, n_rel;
    uint8_t has_stored[SEP_MAX_CH];
    double stored_thr[SEP_MAX_CH];
    /* fraction-of-window 이력(원형): tick 별 x(채널 0)·결합 판정·확률 */
    double h_x[SEP_WIN_CAP], h_p[SEP_WIN_CAP];
    int8_t h_watch[SEP_WIN_CAP];
    int32_t h_head, h_count;
} sep_ap_state_t;

typedef struct {
    float z[SEP_MAX_WINDOW][SEP_MAX_CH];   /* 원형 버퍼, 채널별 z */
    int32_t head, count;
    int32_t has_gate_bg, has_frozen, gate_was_open;
    int32_t frz_age, frz_done;       /* 고정 뒤 지난 tick, 이 경보에서 상한으로 푼 뒤(freeze_max) */
    double gate_m[SEP_MAX_CH], gate_s[SEP_MAX_CH], frz_m[SEP_MAX_CH], frz_s[SEP_MAX_CH];
    int64_t n_updates, n_infer;
} sep_clf_state_t;

typedef struct {
    uint32_t magic, version;
    sep_config_t cfg;
    sep_resampler_t rs[SEP_MAX_CH];
    sep_background_t bg[SEP_MAX_CH];
    int32_t gap_missing[SEP_MAX_CH];
    sep_ap_state_t ap;
    sep_clf_state_t clf;
} sep_det_t;

/* tick 하나의 결과 */
typedef struct {
    int64_t t_end_ms;
    double x[SEP_MAX_CH], m[SEP_MAX_CH], s[SEP_MAX_CH], thr[SEP_MAX_CH];
    int8_t watch_ch[SEP_MAX_CH];
    uint8_t observed[SEP_MAX_CH], bg_updated[SEP_MAX_CH];
    int8_t watch;                    /* 결합 판정, 분류기 모드는 -1 */
    uint8_t gap_reset, gap_reset_classifier, inferable, zero_frame;
    int8_t state, prev_state;
    uint8_t gate_open, classifier_ran;
    int8_t classifier_positive;      /* -1 = 없음 */
    double p;                        /* TCN 점수, 추론 안 했으면 NaN */
    int32_t n_rule, n_cls, n_rel;
    uint8_t cleared;                 /* ALERT_CLEARED 이벤트 */
    int32_t missing_run;             /* 규칙 채널이 모두 결측인 연속 tick 수(step.Tick.missing_run, 결측 만료) */
} sep_tick_t;

typedef void (*sep_tick_cb)(const sep_tick_t *tick, void *user);

int sep_init(sep_det_t *d, const sep_config_t *cfg);
/* 2초 표본 하나(채널별 #/s, ifc_flag: 1 교정, 0 아님, -1 플래그 없음). 확정된 tick 마다 cb 를 부른다. 반환: 낸 tick 수 또는 오류 */
int sep_push_sample(sep_det_t *d, int64_t t_ms, const double *values, int32_t ifc_flag, sep_tick_cb cb, void *user);
int sep_flush(sep_det_t *d, sep_tick_cb cb, void *user);
/* 이미 집계한 bin 평균으로 tick 하나(리플레이·대조용, step.Detector.step_tick) */
int sep_step_tick(sep_det_t *d, int64_t t_end_ms, const double *bin_means, sep_tick_t *out);
/* 노드별 단계(FreeRTOS 앱, 11-29 C_PD_rtos 사본을 합침). sep_step_tick = sep_tick_wp + sep_tick_ap.
 * _wp 판은 전처리(bin 평균·결측·배경·임계·watch·분류기 입력 버퍼)까지만 하고 cb 를 부른다. 판정 단계는 cb 를 받은 쪽이
 * 다음 tick 전에 sep_tick_ap 로 마쳐야 한다(같은 상태를 순서대로 쓰므로 tick 단위로 엇갈리면 안 됨). */
int sep_tick_wp(sep_det_t *d, int64_t t_end_ms, const double *bin_means, sep_tick_t *out);
void sep_tick_ap(sep_det_t *d, sep_tick_t *tick);
int sep_push_sample_wp(sep_det_t *d, int64_t t_ms, const double *values, int32_t ifc_flag, sep_tick_cb cb, void *user);
int sep_flush_wp(sep_det_t *d, sep_tick_cb cb, void *user);
/* TC 에 의한 표 교체(table_load.load_detector). 바꿀 수 없는 값이 다르면 SEP_ERR_IMMUTABLE */
int sep_load_tables(sep_det_t *d, const sep_config_t *new_cfg);
/* 상태 저장·복구: sep_det_t 를 그대로 쓰고 CRC32 를 붙인다 */
uint32_t sep_crc32(const void *buf, uint32_t n);
uint32_t sep_state_size(void);
int sep_save(const sep_det_t *d, uint8_t *buf, uint32_t cap);
int sep_restore(sep_det_t *d, const uint8_t *buf, uint32_t n);

#ifdef __cplusplus
}
#endif
#endif
