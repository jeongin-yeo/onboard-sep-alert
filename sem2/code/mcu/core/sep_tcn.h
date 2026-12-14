/* sep_tcn.h -- 배포 TCN 추론(float32). 가중치는 tcn_weights.h(mcu/export_tcn_c.py 가 weight_norm 을 접어 씀). */
#ifndef SEP_TCN_H
#define SEP_TCN_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* z[TCN_WINDOW](시간 순, 마지막이 현재 tick, 입력 1채널) → 이벤트 점수(softmax 1번). z 에 NaN 이 있으면 NaN */
float sep_tcn_prob(const float *z);
int sep_tcn_window(void);
/* 가중치 표 올리기(2026-12-05, 형식은 sep_tcn.c). 0 = 받아들임, 음수 = 거부(지금 가중치 그대로):
 * -1 짧음, -2 머리글, -3 판, -4 구조(창·층·채널·커널·입력)가 다름, -5 개수·길이, -6 CRC, -7 내부 */
#define SEP_TCN_BLOB_HEADER 20u
int sep_tcn_load(const void *blob, uint32_t len);
void sep_tcn_use_builtin(void);            /* 컴파일된 기본 가중치로 */
int sep_tcn_loaded(uint32_t *crc);        /* 1 = 올린 표를 씀(crc 에 그 CRC), 0 = 기본값 */
uint32_t sep_tcn_params(void);
#ifdef __cplusplus
}
#endif
#endif
