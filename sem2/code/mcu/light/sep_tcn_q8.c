/* sep_tcn_q8.c -- TCN inference with int8 weights (per-output-channel symmetric scale), the q8 lightweight variant of core/sep_tcn.c.
 * 경량화 변형: TCN 가중치를 int8(출력 채널별 대칭 척도)로 저장한 판.
 * 구조·계산 순서는 core/sep_tcn.c 와 같고, 합성곱 합을 가중치 정수로 구한 뒤 출력 채널 척도를 곱한다(활성값·편향은 float32).
 * 가중치는 variants.py 가 tcn_weights.h 에서 만든 tcn_weights_q8.h(w_q = round(w / s), s = max|w| / 127). */
#include <math.h>
#include <stdint.h>
#include "sep_tcn.h"
#include "../tcn_weights_q8.h"

int sep_tcn_window(void) { return TCN_WINDOW; }

#define T TCN_WINDOW
#define C TCN_CH
static float g_h[C * T], g_a[C * T], g_b[C * T];

static void conv_causal(const float *x, int cin, const int8_t *w, const float *s, const float *b, int k, int d, float *y, int relu)
{
    for (int co = 0; co < C; co++) {
        for (int t = 0; t < T; t++) {
            float acc = 0.0f;
            for (int ci = 0; ci < cin; ci++) {
                const int8_t *wr = w + (co * cin + ci) * k;
                const float *xr = x + ci * T;
                for (int j = 0; j < k; j++) {
                    int ti = t - (k - 1 - j) * d;
                    if (ti >= 0) acc += (float)wr[j] * xr[ti];
                }
            }
            acc = b[co] + s[co] * acc;
            y[co * T + t] = (relu && acc < 0.0f) ? 0.0f : acc;
        }
    }
}

typedef struct { const int8_t *w1, *w2, *wd; const float *s1, *s2, *sd, *b1, *b2, *bd; int cin; } level_t;

static const level_t LEVELS[TCN_LEVELS] = {
    {TCN_L0_W1, TCN_L0_W2, TCN_L0_WD, TCN_L0_W1_S, TCN_L0_W2_S, TCN_L0_WD_S, TCN_L0_B1, TCN_L0_B2, TCN_L0_BD, TCN_IN},
    {TCN_L1_W1, TCN_L1_W2, 0, TCN_L1_W1_S, TCN_L1_W2_S, 0, TCN_L1_B1, TCN_L1_B2, 0, TCN_CH},
    {TCN_L2_W1, TCN_L2_W2, 0, TCN_L2_W1_S, TCN_L2_W2_S, 0, TCN_L2_B1, TCN_L2_B2, 0, TCN_CH},
    {TCN_L3_W1, TCN_L3_W2, 0, TCN_L3_W1_S, TCN_L3_W2_S, 0, TCN_L3_B1, TCN_L3_B2, 0, TCN_CH},
};

float sep_tcn_prob(const float *z)
{
    for (int t = 0; t < T; t++) {
        if (!isfinite(z[t])) return NAN;
        g_h[t] = z[t];
    }
    for (int l = 0; l < TCN_LEVELS; l++) {
        const level_t *L = &LEVELS[l];
        int d = TCN_DIL[l];
        conv_causal(g_h, L->cin, L->w1, L->s1, L->b1, TCN_K, d, g_a, 1);
        conv_causal(g_a, C, L->w2, L->s2, L->b2, TCN_K, d, g_b, 1);
        if (L->wd) {
            for (int co = 0; co < C; co++)
                for (int t = 0; t < T; t++) {
                    float r = 0.0f;
                    for (int ci = 0; ci < L->cin; ci++) r += (float)L->wd[co * L->cin + ci] * g_h[ci * T + t];
                    float v = g_b[co * T + t] + L->bd[co] + L->sd[co] * r;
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
    float l0 = 0.0f, l1 = 0.0f;
    for (int c = 0; c < C; c++) {
        float h = g_h[c * T + (T - 1)];
        l0 += (float)TCN_FC_W[c] * h;
        l1 += (float)TCN_FC_W[C + c] * h;
    }
    l0 = TCN_FC_B[0] + TCN_FC_W_S[0] * l0;
    l1 = TCN_FC_B[1] + TCN_FC_W_S[1] * l1;
    return 1.0f / (1.0f + expf(l0 - l1));
}
