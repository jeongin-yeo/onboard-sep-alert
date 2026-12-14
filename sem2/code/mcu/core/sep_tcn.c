/* sep_tcn.c -- 배포 TCN 추론. mcu/sep_detector.c(2026-10-18, 호스트 대조 |Δp| ≤ 6e-7)의 TCN 부분을 그대로 옮겼다. */
#include <math.h>
#include <stdint.h>
#include "sep_tcn.h"
#include "../tcn_weights.h"

int sep_tcn_window(void) { return TCN_WINDOW; }

#define T TCN_WINDOW
#define C TCN_CH
static float g_h[C * T], g_a[C * T], g_b[C * T];      /* [채널][시간] */

/* causal dilated conv: y[co][t] = b[co] + Σ_ci Σ_j w[co][ci][j] · x[ci][t − (K−1−j)·d] (음수 시각은 0) */
static void conv_causal(const float *x, int cin, const float *w, const float *b, int k, int d, float *y, int relu)
{
    for (int co = 0; co < C; co++) {
        for (int t = 0; t < T; t++) {
            float acc = b[co];
            for (int ci = 0; ci < cin; ci++) {
                const float *wr = w + (co * cin + ci) * k;
                const float *xr = x + ci * T;
                for (int j = 0; j < k; j++) {
                    int ti = t - (k - 1 - j) * d;
                    if (ti >= 0) acc += wr[j] * xr[ti];
                }
            }
            y[co * T + t] = (relu && acc < 0.0f) ? 0.0f : acc;
        }
    }
}

typedef struct { const float *w1, *b1, *w2, *b2, *wd, *bd; int cin; } level_t;

static const level_t LEVELS[TCN_LEVELS] = {
    {TCN_L0_W1, TCN_L0_B1, TCN_L0_W2, TCN_L0_B2, TCN_L0_WD, TCN_L0_BD, TCN_IN},
#if TCN_LEVELS > 1
    {TCN_L1_W1, TCN_L1_B1, TCN_L1_W2, TCN_L1_B2, 0, 0, TCN_CH},
#endif
#if TCN_LEVELS > 2
    {TCN_L2_W1, TCN_L2_B1, TCN_L2_W2, TCN_L2_B2, 0, 0, TCN_CH},
#endif
#if TCN_LEVELS > 3
    {TCN_L3_W1, TCN_L3_B1, TCN_L3_W2, TCN_L3_B2, 0, 0, TCN_CH},
#endif
#if TCN_LEVELS > 4
#error "TCN_LEVELS > 4: LEVELS 표에 층을 더할 것"
#endif
};

#ifdef TCN_WT        /* light/variants.py 의 f16 판: 가중치 표 올리기 없음(정밀도 비교용 빌드) */
#define LV LEVELS
#define FCW TCN_FC_W
#define FCB TCN_FC_B
#else
/* 가중치 표(2026-12-05): 운용점 표처럼 궤도에서 바꿀 수 있게 가중치를 RAM 의 표로 올린다. 올리기 전에는 컴파일된 기본값(LEVELS)을 쓰고,
 * 올린 뒤에는 g_wt(RAM, float32 TCN_PARAMS 개)를 쓴다. 같은 값을 올리면 계산이 비트까지 같다(같은 float, 같은 순서).
 * 표 형식(작은 끝): "SEPW" | u16 판(1) | u16 창 | u8 층 | u8 채널 | u8 커널 | u8 입력 | u32 개수 | u32 CRC32(자료 바이트) | float32 × 개수.
 * 자료 순서: 층마다 W1 · B1 · W2 · B2(첫 층은 이어서 WD · BD), 끝에 FC_W · FC_B — tcn_weights.h 의 배열 순서와 같다. */
static float g_wt[TCN_PARAMS];
static level_t g_lv_ram[TCN_LEVELS];
static const level_t *g_lv = LEVELS;
static const float *g_fcw = TCN_FC_W, *g_fcb = TCN_FC_B;
static int g_loaded = 0;
static uint32_t g_wcrc = 0;
#define LV g_lv
#define FCW g_fcw
#define FCB g_fcb

static uint32_t rd32(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); }
static uint32_t rd16(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8); }

static uint32_t crc32_bytes(const uint8_t *p, uint32_t n)   /* sep_core.c sep_crc32 와 같은 식(이 파일만 따로 빌드하는 곳이 있어 여기 둠) */
{
    uint32_t crc = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < n; i++) {
        crc ^= p[i];
        for (int k = 0; k < 8; k++) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

int sep_tcn_load(const void *blob, uint32_t len)
{
    const uint8_t *p = (const uint8_t *)blob;
    if (len < SEP_TCN_BLOB_HEADER) return -1;
    if (p[0] != 'S' || p[1] != 'E' || p[2] != 'P' || p[3] != 'W') return -2;
    if (rd16(p + 4) != 1) return -3;
    if (rd16(p + 6) != TCN_WINDOW || p[8] != TCN_LEVELS || p[9] != TCN_CH || p[10] != TCN_K || p[11] != TCN_IN) return -4;   /* 구조가 다르면 거부 */
    uint32_t n = rd32(p + 12), crc = rd32(p + 16);
    if (n != TCN_PARAMS || len != SEP_TCN_BLOB_HEADER + 4u * n) return -5;
    if (crc32_bytes(p + SEP_TCN_BLOB_HEADER, 4u * n) != crc) return -6;
    for (uint32_t i = 0; i < n; i++) {                 /* 작은 끝 float32 를 그대로(정렬 안 된 주소일 수 있어 바이트로) */
        uint32_t u = rd32(p + SEP_TCN_BLOB_HEADER + 4u * i);
        float f;
        const uint8_t *b = (const uint8_t *)&u;
        uint8_t *q = (uint8_t *)&f;
        for (int j = 0; j < 4; j++) q[j] = b[j];
        g_wt[i] = f;
    }
    const float *w = g_wt;
    for (int l = 0; l < TCN_LEVELS; l++) {
        int cin = LEVELS[l].cin;
        level_t *L = &g_lv_ram[l];
        L->cin = cin;
        L->w1 = w; w += C * cin * TCN_K;
        L->b1 = w; w += C;
        L->w2 = w; w += C * C * TCN_K;
        L->b2 = w; w += C;
        if (LEVELS[l].wd) { L->wd = w; w += C * cin; L->bd = w; w += C; }
        else { L->wd = 0; L->bd = 0; }
    }
    g_fcw = w; w += 2 * C;
    g_fcb = w; w += 2;
    if ((uint32_t)(w - g_wt) != n) { sep_tcn_use_builtin(); return -7; }
    g_lv = g_lv_ram;
    g_loaded = 1;
    g_wcrc = crc;
    return 0;
}

void sep_tcn_use_builtin(void)
{
    g_lv = LEVELS; g_fcw = TCN_FC_W; g_fcb = TCN_FC_B; g_loaded = 0; g_wcrc = 0;
}

int sep_tcn_loaded(uint32_t *crc)
{
    if (crc) *crc = g_wcrc;
    return g_loaded;
}

uint32_t sep_tcn_params(void) { return TCN_PARAMS; }
#endif

float sep_tcn_prob(const float *z)
{
    for (int t = 0; t < T; t++) {
        if (!isfinite(z[t])) return NAN;
        g_h[t] = z[t];                                   /* 입력 1 채널 */
    }
    for (int l = 0; l < TCN_LEVELS; l++) {
        const level_t *L = &LV[l];
        int d = TCN_DIL[l];
        conv_causal(g_h, L->cin, L->w1, L->b1, TCN_K, d, g_a, 1);
        conv_causal(g_a, C, L->w2, L->b2, TCN_K, d, g_b, 1);
        if (L->wd) {                                     /* 1×1 conv 잔차(입력 채널 수가 다를 때) */
            for (int co = 0; co < C; co++)
                for (int t = 0; t < T; t++) {
                    float r = L->bd[co];
                    for (int ci = 0; ci < L->cin; ci++) r += L->wd[co * L->cin + ci] * g_h[ci * T + t];
                    float v = g_b[co * T + t] + r;
                    g_a[co * T + t] = v > 0.0f ? v : 0.0f;
                }
        } else {
            for (int i = 0; i < C * T; i++) {
                float v = g_b[i] + g_h[i];
                g_a[i] = v > 0.0f ? v : 0.0f;
            }
        }
        for (int i = 0; i < C * T; i++) g_h[i] = g_a[i];
    }
    float l0 = FCB[0], l1 = FCB[1];
    for (int c = 0; c < C; c++) {
        float h = g_h[c * T + (T - 1)];
        l0 += FCW[c] * h;
        l1 += FCW[C + c] * h;
    }
    return 1.0f / (1.0f + expf(l0 - l1));
}
