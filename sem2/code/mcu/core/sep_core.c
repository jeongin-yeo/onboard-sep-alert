/* sep_core.c -- sep_core.h 구현. 함수마다 옮겨 온 파이썬 함수를 적었다(C_PD_acta/onboard_detector). */
#include <math.h>
#include <string.h>
#include "sep_core.h"
#include "sep_tcn.h"

#define DAY_MS 86400000LL
#define MAD_SCALE 1.4826
#define IFC_BEFORE_MS 25000LL
#define IFC_AFTER_MS 7000LL
#define IFC_WAIT_MAX_MS IFC_BEFORE_MS
#define VALID_LO 0.0
#define VALID_HI 1998848.0
#define GAP_RESET_AFTER 3
#define SEP_MAGIC 0x53455043u   /* "SEPC" */
#define SEP_VERSION 4u             /* 2: fraction-of-window 이력 추가(2026-11-07), 3: 최소 여유·배경 최소 비율·이월(2026-11-18),
                                      4: 결측 만료·고정 상한(2026-11-29) */

/* ---------------------------------------------------------------- 공통 */
static int64_t floordiv(int64_t a, int64_t b) { int64_t q = a / b; return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q; }
static int64_t pymod(int64_t a, int64_t b) { int64_t r = a % b; return (r != 0 && ((r < 0) != (b < 0))) ? r + b : r; }
static double dmax(double a, double b) { return a > b ? a : b; }

static double g_sort[SEP_BG_CAP];   /* 중앙값 작업 버퍼(정적) */

static void sort_d(double *a, int n)   /* 삽입 정렬(하루 한 번, n ≤ SEP_BG_CAP) */
{
    for (int i = 1; i < n; i++) {
        double v = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; }
        a[j + 1] = v;
    }
}

static double median_sorted(const double *a, int n) { return (n % 2) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]); }

/* ---------------------------------------------------------------- rule.py */
static double rule_threshold(double m, double s, double k, double floor_, int space, double offset_min)
{
    if (!isfinite(m) || !isfinite(s)) return NAN;
    if (space == SEP_SPACE_LOG10) {
        double off = k * dmax(s, 0.0);
        if (offset_min > off) off = offset_min;                  /* 최소 여유 D(0 이면 이전 식 그대로) */
        return dmax(pow(10.0, m + off), floor_);
    }
    double off = k * s;
    if (offset_min > off) off = offset_min;
    return dmax(m + off, floor_);
}

static int rule_watch(double x, double thr)
{
    if (!isfinite(x) || !isfinite(thr)) return SEP_STALE;
    return x >= thr ? SEP_TRUE : SEP_FALSE;
}

static int rule_combine(const int *w, int n, int how)
{
    int any_true = 0, any_false = 0, any_stale = 0;
    for (int i = 0; i < n; i++) { any_true |= w[i] == SEP_TRUE; any_false |= w[i] == SEP_FALSE; any_stale |= w[i] == SEP_STALE; }
    if (how == SEP_OR) { if (any_true) return SEP_TRUE; return any_stale ? SEP_STALE : SEP_FALSE; }
    if (any_false) return SEP_FALSE;
    return any_stale ? SEP_STALE : SEP_TRUE;
}

/* ---------------------------------------------------------------- resample.py (Resampler) */
static int64_t bin_end(int64_t t, int64_t bin_ms) { return (floordiv(t, bin_ms) + 1) * bin_ms; }

static int required_samples(int nominal, int n_ifc, int ratio)
{
    int base = nominal - n_ifc;
    if (base < 0) base = 0;
    return (3 * base + 4 * ratio - 1) / (4 * ratio);
}

static int value_valid(double v) { return isfinite(v) && v >= VALID_LO && v <= VALID_HI; }

static sep_acc_t *acc_get(sep_resampler_t *r, int64_t end)
{
    for (int i = 0; i < SEP_OPEN_BINS; i++) if (r->acc[i].used && r->acc[i].end == end) return &r->acc[i];
    for (int i = 0; i < SEP_OPEN_BINS; i++)
        if (!r->acc[i].used) { memset(&r->acc[i], 0, sizeof r->acc[i]); r->acc[i].used = 1; r->acc[i].end = end; return &r->acc[i]; }
    return 0;
}

static int rs_add(sep_resampler_t *r, int64_t bin_ms, int64_t t, double v, int valid, int ifc)
{
    sep_acc_t *b = acc_get(r, bin_end(t, bin_ms));
    if (!b) return SEP_ERR_CAP;
    b->n_total += 1;
    if (ifc == 1) b->n_ifc += 1;
    else if (!valid) b->n_invalid += 1;
    if (valid && (ifc == 0 || ifc == -1)) {           /* INCLUDE_IFC_UNKNOWN = True */
        b->sum += v;
        b->n_used += 1;
        b->n_unflagged += ifc == -1;
    }
    return SEP_OK;
}

static double rs_make(sep_resampler_t *r, int64_t e, int nominal, int ratio)
{
    double s = 0.0; int n = 0, ni = 0;
    for (int i = 0; i < SEP_OPEN_BINS; i++)
        if (r->acc[i].used && r->acc[i].end == e) { s = r->acc[i].sum; n = r->acc[i].n_used; ni = r->acc[i].n_ifc; r->acc[i].used = 0; break; }
    int req = required_samples(nominal, ni, ratio);
    return n >= (req > 1 ? req : 1) ? s / n : NAN;
}

static int rs_timeout(sep_resampler_t *r, int64_t bin_ms, int64_t now)
{
    sep_pend_t keep[SEP_PENDING_CAP];
    int nk = 0, rc = SEP_OK;
    for (int i = 0; i < r->n_pend; i++) {
        if (now - r->pend[i].t > IFC_WAIT_MAX_MS) { if (rs_add(r, bin_ms, r->pend[i].t, r->pend[i].v, r->pend[i].valid, -1)) rc = SEP_ERR_CAP; }
        else keep[nk++] = r->pend[i];
    }
    memcpy(r->pend, keep, sizeof(sep_pend_t) * nk);
    r->n_pend = nk;
    r->n_timeouts += 1;
    return rc;
}

/* push: 표본 하나를 넣고 이번에 확정할 bin 끝 시각의 범위 [*e0, *e1) (bin_ms 간격)를 돌려준다 */
static int rs_push(sep_resampler_t *r, int64_t bin_ms, int64_t t, double value, int ifc_flag, int64_t *e0, int64_t *e1)
{
    if (r->has_last_t && t <= r->last_t) return SEP_ERR_ORDER;
    r->last_t = t; r->has_last_t = 1;
    int rc = SEP_OK;
    if (r->n_pend && t - r->pend[0].t > IFC_WAIT_MAX_MS) rc |= rs_timeout(r, bin_ms, t);
    if (!r->has_next_end) { r->next_end = bin_end(t, bin_ms); r->has_next_end = 1; }
    int valid = value_valid(value);
    if (ifc_flag >= 0) {
        for (int i = 0; i < r->n_pend; i++)
            rc |= rs_add(r, bin_ms, r->pend[i].t, r->pend[i].v, r->pend[i].valid, r->pend[i].t >= t - IFC_BEFORE_MS ? ifc_flag : -1);
        r->n_pend = 0;
        r->last_flag_t = t; r->last_flag = ifc_flag; r->has_last_flag = 1;
        rc |= rs_add(r, bin_ms, t, value, valid, ifc_flag);
    } else if (r->has_last_flag && t < r->last_flag_t + IFC_AFTER_MS) {
        rc |= rs_add(r, bin_ms, t, value, valid, r->last_flag);
    } else {
        if (r->n_pend >= SEP_PENDING_CAP) return SEP_ERR_CAP;
        r->pend[r->n_pend].t = t; r->pend[r->n_pend].v = value; r->pend[r->n_pend].valid = (uint8_t)valid;
        r->n_pend++;
    }
    int64_t horizon = (r->n_pend && r->pend[0].t < t) ? r->pend[0].t : t;
    *e0 = r->next_end;
    while (r->next_end <= horizon) r->next_end += bin_ms;
    *e1 = r->next_end;
    return rc ? SEP_ERR_CAP : SEP_OK;
}

/* ---------------------------------------------------------------- background.py */
static double min_frac_of(double f) { return f > 0.0 ? f : 0.75; }

static int min_valid_bins(double w_days, int64_t bin_ms, double frac)
{
    int64_t nominal = llround(w_days * (double)DAY_MS) / bin_ms;
    if (frac == 0.75) return (int)((3 * nominal + 3) / 4);       /* 이전 규칙(정수 계산 그대로) */
    return (int)ceil(frac * (double)nominal - 1e-9);
}

/* 배경 이월: 이번 갱신의 m 이 유효하면 기억하고, 없으면 마지막 유효 배경이 carry_days 일 안이면 이어 쓴다 */
static void bg_carry(sep_background_t *b, int64_t d)
{
    if (isfinite(b->m)) { b->last_m = b->m; b->last_s = b->s; b->last_day = d; b->has_last = 1; return; }
    if (b->carry_days > 0 && b->has_last && d - b->last_day <= (int64_t)b->carry_days * DAY_MS) { b->m = b->last_m; b->s = b->last_s; }
}

static int bg_off(const sep_background_t *b, int space) { (void)b; return space == SEP_SPACE_LOG10 ? 1 : 0; }

static void bg_stats(const sep_background_t *b, int64_t lo, int64_t hi, int min_bins, double *m, double *s)
{
    int n = 0;
    for (int i = 0; i < b->count; i++) {
        int j = (b->head + i) % SEP_BG_CAP;
        if (b->t[j] >= lo && b->t[j] < hi && isfinite(b->v[j])) g_sort[n++] = b->v[j];
    }
    if (n < (min_bins > 1 ? min_bins : 1)) { *m = NAN; *s = NAN; return; }
    sort_d(g_sort, n);
    double med = median_sorted(g_sort, n);
    for (int i = 0; i < n; i++) g_sort[i] = fabs(g_sort[i] - med);
    sort_d(g_sort, n);
    *m = med;
    *s = MAD_SCALE * median_sorted(g_sort, n);
}

static void bg_init(sep_background_t *b, const sep_channel_cfg_t *c, int64_t bin_ms)
{
    memset(b, 0, sizeof *b);
    b->m = NAN; b->s = NAN;
    b->floor = c->floor;
    b->min_frac = min_frac_of(c->bg_min_frac);
    b->carry_days = c->bg_carry_days;
    b->w_ms = llround(c->bg_window_days * (double)DAY_MS);
    b->min_bins = min_valid_bins(c->bg_window_days, bin_ms, b->min_frac);
}

/* update_if_due: 갱신했으면 1. 전환을 마쳤으면 *switched = 1(새 표는 b->pend_cfg) */
static int bg_update_if_due(sep_background_t *b, int space, int64_t t_end, int *switched)
{
    int64_t t = t_end - bg_off(b, space);
    *switched = 0;
    if (!b->has_next_update) { b->next_update = pymod(t, DAY_MS) == 0 ? t : (floordiv(t, DAY_MS) + 1) * DAY_MS; b->has_next_update = 1; }
    if (t < b->next_update) return 0;
    int64_t d = floordiv(t, DAY_MS) * DAY_MS;
    int64_t keep = b->pending && b->pend_w_ms > b->w_ms ? b->pend_w_ms : b->w_ms;
    while (b->count && b->t[b->head] < d - keep) { b->head = (b->head + 1) % SEP_BG_CAP; b->count--; }
    b->updated_at = d; b->has_updated_at = 1;
    b->next_update = d + DAY_MS;
    if (b->pending) {
        double m, s;
        bg_stats(b, d - b->pend_w_ms, d, b->pend_min_bins, &m, &s);
        if (isfinite(m)) {
            b->w_ms = b->pend_w_ms; b->min_bins = b->pend_min_bins; b->pending = 0; *switched = 1;
            b->m = m; b->s = s;
            bg_carry(b, d);
            return 1;
        }
    }
    bg_stats(b, d - b->w_ms, d, b->min_bins, &b->m, &b->s);
    bg_carry(b, d);
    return 1;
}

static void bg_set_window(sep_background_t *b, double w_days, int64_t bin_ms)
{
    b->w_ms = llround(w_days * (double)DAY_MS);
    b->min_bins = min_valid_bins(w_days, bin_ms, b->min_frac);
    b->pending = 0;
    if (b->has_updated_at) bg_stats(b, b->updated_at - b->w_ms, b->updated_at, b->min_bins, &b->m, &b->s);
}

static void bg_start_transition(sep_background_t *b, const sep_channel_cfg_t *c, int64_t bin_ms)
{
    b->pending = 1;
    b->pend_w_ms = llround(c->bg_window_days * (double)DAY_MS);
    b->pend_min_bins = min_valid_bins(c->bg_window_days, bin_ms, b->min_frac);
    b->pend_cfg = *c;
}

static int bg_push(sep_background_t *b, const sep_channel_cfg_t *c, int64_t t_end, double value)
{
    if (!isfinite(value)) return SEP_OK;
    double v = c->space == SEP_SPACE_LOG10 ? log10(dmax(value, b->floor)) : value;
    if (b->count >= SEP_BG_CAP) return SEP_ERR_CAP;
    int j = (b->head + b->count) % SEP_BG_CAP;
    b->t[j] = t_end - bg_off(b, c->space);
    b->v[j] = v;
    b->count++;
    return SEP_OK;
}

/* ---------------------------------------------------------------- classifier.py */
static double z_of(const sep_config_t *c, int ch, double floor_, double x, double m, double s)
{
    if (!isfinite(x) || !isfinite(m) || !isfinite(s)) return NAN;
    double z;
    if (c->ch[ch].space == SEP_SPACE_LOG10) z = (log10(dmax(x, floor_)) - m) / dmax(s, c->z_eps_log);
    else z = (x - m) / dmax(s, c->z_eps);
    return z > c->z_clip ? c->z_clip : (z < -c->z_clip ? -c->z_clip : z);
}

static void clf_update(sep_det_t *d, const sep_tick_t *tk)
{
    sep_clf_state_t *k = &d->clf;
    const sep_config_t *c = &d->cfg;
    int slot = (k->head + k->count) % c->window_len;
    if (k->count == c->window_len) { slot = k->head; k->head = (k->head + 1) % c->window_len; } else k->count++;
    for (int ch = 0; ch < c->n_ch; ch++) {
        if (!c->is_classifier_input[ch]) continue;
        double m = k->has_frozen ? k->frz_m[ch] : tk->m[ch], s = k->has_frozen ? k->frz_s[ch] : tk->s[ch];
        k->z[slot][ch] = (float)z_of(c, ch, d->bg[ch].floor, tk->x[ch], m, s);
    }
    k->n_updates++;
}

/* probability: 창이 차고 모두 유한이면 TCN 점수, 아니면 NaN(= 분류기 출력 없음). 입력 1채널(배포 모델) */
static double clf_probability(sep_det_t *d)
{
    sep_clf_state_t *k = &d->clf;
    const sep_config_t *c = &d->cfg;
    if (k->count < c->window_len) return NAN;
    int in_ch = -1;
    for (int ch = 0; ch < c->n_ch; ch++) if (c->is_classifier_input[ch]) { in_ch = ch; break; }
    float z[SEP_MAX_WINDOW];
    for (int i = 0; i < c->window_len; i++) {
        z[i] = k->z[(k->head + i) % c->window_len][in_ch];
        if (!isfinite(z[i])) return NAN;
    }
#ifdef SEP_NO_TCN
    (void)z;
    return NAN;                      /* Rule 만 쓰는 빌드(SEP_NO_TCN): sep_init 이 분류기 설정을 거부하므로 오지 않음 */
#else
    float p = sep_tcn_prob(z);
    k->n_infer++;
    return (double)p;
#endif
}

static void clf_observe(sep_det_t *d, const sep_tick_t *tk)
{
    sep_clf_state_t *k = &d->clf;
    const sep_config_t *c = &d->cfg;
    if (!c->freeze_gate_open) return;
    int gate_open = tk->state == SEP_PRE_ALERT || tk->state == SEP_ALERT;
    if (gate_open && !k->gate_was_open) {
        for (int ch = 0; ch < c->n_ch; ch++) { k->gate_m[ch] = tk->m[ch]; k->gate_s[ch] = tk->s[ch]; }
        k->has_gate_bg = 1;
    }
    if (tk->state == SEP_ALERT) {
        if (!k->has_frozen && !k->frz_done) {
            for (int ch = 0; ch < c->n_ch; ch++) {
                k->frz_m[ch] = k->has_gate_bg ? k->gate_m[ch] : tk->m[ch];
                k->frz_s[ch] = k->has_gate_bg ? k->gate_s[ch] : tk->s[ch];
            }
            k->has_frozen = 1;
            k->frz_age = 0;
        } else if (k->has_frozen && c->freeze_max > 0 && ++k->frz_age >= c->freeze_max) {
            k->has_frozen = 0;                                   /* 고정 상한: 이 경보 끝까지 매일 배경 */
            k->frz_done = 1;
        }
    } else { k->has_frozen = 0; k->frz_done = 0; }
    if (!gate_open) k->has_gate_bg = 0;
    k->gate_was_open = gate_open;
}

/* ---------------------------------------------------------------- actionpoint.py */
static int ap_rule_decides(const sep_ap_cfg_t *a) { return a->mode == SEP_MODE_RULE || (a->alert_by_rule && a->mode != SEP_MODE_CLASSIFIER); }
static int ap_entry_count(const sep_ap_cfg_t *a) { return (a->mode == SEP_MODE_RULE && !a->alert_by_rule) ? a->gate_n : a->alert_m; }
static int ap_release_count(const sep_ap_cfg_t *a)
{
    int n = ap_rule_decides(a) ? a->release_n : a->release_m;
    return n < 0 ? ap_entry_count(a) : n;
}
static int ap_gate_release_count(const sep_ap_cfg_t *a) { return a->release_m < 0 ? a->alert_m : a->release_m; }

/* ---- fraction-of-window 지속(actionpoint.Actionpoint._step_window) ---- */
static void hist_push(sep_ap_state_t *s, double x, int8_t watch, double p)
{
    int i = (s->h_head + s->h_count) % SEP_WIN_CAP;
    if (s->h_count == SEP_WIN_CAP) { i = s->h_head; s->h_head = (s->h_head + 1) % SEP_WIN_CAP; } else s->h_count++;
    s->h_x[i] = x; s->h_watch[i] = watch; s->h_p[i] = p;
}

/* kind 0: 진입-규칙(관측 = 판정 != STALE, 참 = TRUE), 1: 진입-분류기(관측 = p 있음, 참 = p >= level),
   2: 해제-규칙(관측 = 그 tick 판정 != STALE(x·그 tick 임계 유효), 참 = x >= level(진입 tick 임계)), 3: 해제-분류기(관측 = p 있음, 참 = p > level)
   해제-규칙의 관측·저장 임계는 평가 엔진(kofn_1030.run_kofn, uni_1031.run_rule)과 같게 2026-11-18 에 고침: 이전에는 진입 tick 이 임계 아래면
   저장 임계가 없어 해제가 안 됐다(Metop-C 평가 기간에는 그런 진입이 없어 결과 같음, 다른 궤도 레시피에서 드러남) */
static void win_counts(const sep_ap_state_t *s, int n, int kind, double level, int *obs, int *abv)
{
    int m = s->h_count < n ? s->h_count : n;
    *obs = *abv = 0;
    for (int j = 0; j < m; j++) {
        int i = (s->h_head + s->h_count - 1 - j + SEP_WIN_CAP) % SEP_WIN_CAP;
        int ok, hit;
        if (kind == 0) { ok = s->h_watch[i] != SEP_STALE; hit = s->h_watch[i] == SEP_TRUE; }
        else if (kind == 1) { ok = isfinite(s->h_p[i]); hit = ok && s->h_p[i] >= level; }
        else if (kind == 2) { ok = s->h_watch[i] != SEP_STALE; hit = ok && s->h_x[i] >= level; }
        else { ok = isfinite(s->h_p[i]); hit = ok && s->h_p[i] > level; }
        *obs += ok; *abv += hit;
    }
}

static void ap_step_window(sep_det_t *d, sep_tick_t *tk)
{
    const sep_config_t *c = &d->cfg;
    const sep_ap_cfg_t *a = &c->ap;
    sep_ap_state_t *s = &d->ap;
    int prev = s->state, clf_mode = a->mode == SEP_MODE_CLASSIFIER;
    tk->prev_state = (int8_t)prev;
    int ran = 0, pos = -1;
    tk->p = NAN;
    if (clf_mode && c->use_classifier) {
        double p = tk->inferable ? clf_probability(d) : NAN;
        ran = isfinite(p);
        if (ran) { tk->p = p; pos = p >= a->tau_start; }
    }
    hist_push(s, tk->x[0], tk->watch, tk->p);
    tk->cleared = 0;
    int obs = 0, abv = 0, n_e = 0, n_r = 0;
    if (s->state != SEP_ALERT) {
        int n = a->win_entry_n;
        win_counts(s, n, clf_mode ? 1 : 0, a->tau_start, &obs, &abv);
        n_e = abv;
        if (obs >= (int)ceil(a->win_obs * n) && abv >= a->win_entry_q * obs - 1e-9 && abv > 0) {
            s->state = SEP_ALERT;
            for (int ch = 0; ch < c->n_ch; ch++) {                   /* 진입 tick 의 임계(그 tick 이 임계 아래여도) */
                s->has_stored[ch] = c->is_watchpoint[ch];
                s->stored_thr[ch] = s->has_stored[ch] ? tk->thr[ch] : NAN;
            }
        }
    } else if (prev == SEP_ALERT) {
        int n = a->win_release_n;
        if (clf_mode) win_counts(s, n, 3, a->tau_end, &obs, &abv);
        else win_counts(s, n, 2, s->stored_thr[0], &obs, &abv);
        n_r = abv;
        if (obs >= (int)ceil(a->win_obs * n) && abv <= a->win_release_q * obs + 1e-9) {
            s->state = SEP_NOMINAL;
            for (int ch = 0; ch < c->n_ch; ch++) { s->has_stored[ch] = 0; s->stored_thr[ch] = NAN; }
            tk->cleared = 1;
        }
    }
    s->n_rule = n_e; s->n_cls = 0; s->n_rel = n_r;
    tk->state = (int8_t)s->state;
    tk->gate_open = (uint8_t)clf_mode;
    tk->classifier_ran = (uint8_t)ran;
    tk->classifier_positive = (int8_t)pos;
    tk->n_rule = s->n_rule; tk->n_cls = s->n_cls; tk->n_rel = s->n_rel;
}

static void ap_step(sep_det_t *d, sep_tick_t *tk)
{
    const sep_config_t *c = &d->cfg;
    const sep_ap_cfg_t *a = &c->ap;
    sep_ap_state_t *s = &d->ap;
    if (a->persist_window) { ap_step_window(d, tk); return; }
    int prev = s->state;
    tk->prev_state = (int8_t)prev;
    if (tk->gap_reset) {
        s->n_rule = 0;
        if (ap_rule_decides(a)) s->n_rel = 0;
        if (s->state != SEP_ALERT) s->state = SEP_NOMINAL;
    }
    if (tk->gap_reset_classifier) {
        s->n_cls = 0;
        if (!ap_rule_decides(a)) s->n_rel = 0;
    }
    if (tk->watch == SEP_TRUE) s->n_rule += 1;
    else if (tk->watch == SEP_FALSE) s->n_rule = 0;

    int latch = a->mode == SEP_MODE_GATED && a->gate_close_latch;
    if (s->state != SEP_ALERT && !(latch && s->state == SEP_PRE_ALERT)) {
        int uses_pre = a->mode == SEP_MODE_GATED || (a->mode == SEP_MODE_RULE && a->alert_by_rule);
        s->state = (uses_pre && s->n_rule >= a->gate_n) ? SEP_PRE_ALERT : SEP_NOMINAL;
    }
    int gate_open = a->mode == SEP_MODE_CLASSIFIER || (a->mode == SEP_MODE_GATED && (s->state == SEP_PRE_ALERT || s->state == SEP_ALERT));

    int ran = 0, pos = -1, neg = -1;
    tk->p = NAN;
    if (gate_open && c->use_classifier) {
        double p = tk->inferable ? clf_probability(d) : NAN;
        ran = isfinite(p);
        if (ran) {
            tk->p = p;
            if (a->has_tau) { pos = p >= a->tau_start; neg = p <= a->tau_end; }
            else { pos = p >= a->tau; neg = !pos; }
        }
    }
    if (a->mode == SEP_MODE_GATED && !gate_open) { s->n_cls = 0; s->n_rel = 0; }
    if (pos == 1) s->n_cls += 1;
    else if (pos == 0) s->n_cls = 0;

    tk->cleared = 0;
    if (s->state != SEP_ALERT) {
        int count = ap_rule_decides(a) ? s->n_rule : s->n_cls;
        if (count >= ap_entry_count(a)) {
            s->state = SEP_ALERT;
            s->n_rel = 0;
            for (int ch = 0; ch < c->n_ch; ch++) {
                s->has_stored[ch] = c->is_watchpoint[ch] && rule_watch(tk->x[ch], tk->thr[ch]) == SEP_TRUE;
                s->stored_thr[ch] = s->has_stored[ch] ? tk->thr[ch] : NAN;
            }
        } else if (latch && s->state == SEP_PRE_ALERT) {
            if (neg == 1) s->n_rel += 1;
            else if (neg == 0) s->n_rel = 0;
            if (s->n_rel >= ap_gate_release_count(a)) { s->state = SEP_NOMINAL; s->n_rule = s->n_cls = s->n_rel = 0; }
        }
    } else if (prev == SEP_ALERT) {
        if (ap_rule_decides(a)) {
            int w[SEP_MAX_CH], n = 0;
            for (int ch = 0; ch < c->n_ch; ch++) if (s->has_stored[ch]) w[n++] = rule_watch(tk->x[ch], s->stored_thr[ch]);
            int above = n ? rule_combine(w, n, a->combine) : SEP_STALE;
            if (above == SEP_FALSE) s->n_rel += 1;
            else if (above == SEP_TRUE) s->n_rel = 0;
        } else if (neg == 1) s->n_rel += 1;
        else if (neg == 0) s->n_rel = 0;
        if (s->n_rel >= ap_release_count(a)) {
            s->state = SEP_NOMINAL;
            s->n_rule = s->n_cls = s->n_rel = 0;
            for (int ch = 0; ch < c->n_ch; ch++) { s->has_stored[ch] = 0; s->stored_thr[ch] = NAN; }
            tk->cleared = 1;
        }
    }
    tk->state = (int8_t)s->state;
    tk->gate_open = (uint8_t)gate_open;
    tk->classifier_ran = (uint8_t)ran;
    tk->classifier_positive = (int8_t)pos;
    tk->n_rule = s->n_rule; tk->n_cls = s->n_cls; tk->n_rel = s->n_rel;
}

/* 결측 만료(actionpoint.Actionpoint._expire): 판정 뒤 NOMINAL 이 아니고 규칙 채널 결측이 expire_missing tick 이어졌으면 끝낸다 */
static void ap_expire(sep_det_t *d, sep_tick_t *tk)
{
    const sep_config_t *c = &d->cfg;
    sep_ap_state_t *s = &d->ap;
    if (c->ap.expire_missing <= 0 || s->state == SEP_NOMINAL || tk->missing_run < c->ap.expire_missing) return;
    if (s->state == SEP_ALERT) tk->cleared = 1;
    s->state = SEP_NOMINAL;
    s->n_rule = s->n_cls = s->n_rel = 0;
    for (int ch = 0; ch < c->n_ch; ch++) { s->has_stored[ch] = 0; s->stored_thr[ch] = NAN; }
    tk->state = SEP_NOMINAL;
    tk->n_rule = tk->n_cls = tk->n_rel = 0;
}

/* ---------------------------------------------------------------- step.py */
int sep_init(sep_det_t *d, const sep_config_t *cfg)
{
    if (!d || !cfg || cfg->n_ch < 1 || cfg->n_ch > SEP_MAX_CH || cfg->bin_ms <= 0 || cfg->nominal < 1) return SEP_ERR_ARG;
#ifdef SEP_NO_TCN
    if (cfg->use_classifier) return SEP_ERR_ARG;
#else
    if (cfg->use_classifier && (cfg->window_len < 1 || cfg->window_len > SEP_MAX_WINDOW || cfg->window_len != sep_tcn_window())) return SEP_ERR_ARG;
#endif
    for (int ch = 0; ch < cfg->n_ch; ch++)
        if (cfg->ch[ch].bg_window_days > SEP_MAX_BG_DAYS || cfg->ch[ch].sample_ratio < 1 || !(cfg->ch[ch].offset_min >= 0.0) ||
            !(cfg->ch[ch].bg_min_frac >= 0.0 && cfg->ch[ch].bg_min_frac <= 1.0) || cfg->ch[ch].bg_carry_days < 0) return SEP_ERR_ARG;
    if (cfg->ap.expire_missing < 0 || cfg->freeze_max < 0 || (cfg->freeze_max > 0 && !cfg->freeze_gate_open)) return SEP_ERR_ARG;
    if (cfg->ap.persist_window) {                              /* fraction-of-window: 채널 1개, 규칙·상시 분류기, 창 ≤ SEP_WIN_CAP */
        const sep_ap_cfg_t *a = &cfg->ap;
        if (cfg->n_ch != 1 || a->mode == SEP_MODE_GATED || a->alert_by_rule) return SEP_ERR_ARG;
        if (a->win_entry_n < 1 || a->win_entry_n > SEP_WIN_CAP || a->win_release_n < 1 || a->win_release_n > SEP_WIN_CAP) return SEP_ERR_ARG;
        if (a->win_entry_q < 0 || a->win_entry_q > 1 || a->win_release_q < 0 || a->win_release_q > 1 || a->win_obs < 0 || a->win_obs > 1) return SEP_ERR_ARG;
        if (a->mode == SEP_MODE_CLASSIFIER && !a->has_tau) return SEP_ERR_ARG;
    }
    memset(d, 0, sizeof *d);
    d->magic = SEP_MAGIC; d->version = SEP_VERSION;
    d->cfg = *cfg;
    for (int ch = 0; ch < cfg->n_ch; ch++) bg_init(&d->bg[ch], &cfg->ch[ch], cfg->bin_ms);
    for (int ch = 0; ch < SEP_MAX_CH; ch++) d->ap.stored_thr[ch] = NAN;
    return SEP_OK;
}

/* 한 tick 을 두 단계로 나눈다(노드 구조: 전처리 wp → 판정 ap, FreeRTOS 앱이 단계별로 부름; 11-29 에 C_PD_rtos 사본을 합침).
   sep_step_tick = sep_tick_wp + sep_tick_ap, 계산 순서는 그대로. */
int sep_tick_wp(sep_det_t *d, int64_t t_end_ms, const double *bin_means, sep_tick_t *tk)
{
    sep_config_t *c = &d->cfg;
    int rc = SEP_OK;
    memset(tk, 0, sizeof *tk);
    tk->t_end_ms = t_end_ms;
    int any_reset_w = 0, any_reset_c = 0, inferable = 1, w[SEP_MAX_CH], nw = 0;
    int32_t run = INT32_MAX;                                  /* 규칙 채널 연속 결측의 최솟값(step.Tick.missing_run) */
    for (int ch = 0; ch < c->n_ch; ch++) {
        double x = bin_means[ch];
        int observed = isfinite(x), reset = 0;
        if (observed) d->gap_missing[ch] = 0;
        else { d->gap_missing[ch] += 1; reset = d->gap_missing[ch] == GAP_RESET_AFTER; }
        sep_background_t *b = &d->bg[ch];
        int switched;
        int upd = bg_update_if_due(b, c->ch[ch].space, t_end_ms, &switched);
        if (switched) c->ch[ch] = b->pend_cfg;                 /* TC 로 늘린 W 의 버퍼가 참: 이 tick 부터 새 W·k */
        double thr = rule_threshold(b->m, b->s, c->ch[ch].k, c->ch[ch].floor, c->ch[ch].space, c->ch[ch].offset_min);
        int wt = rule_watch(x, thr);
        rc |= bg_push(b, &c->ch[ch], t_end_ms, x);
        tk->x[ch] = x; tk->m[ch] = b->m; tk->s[ch] = b->s; tk->thr[ch] = thr;
        tk->watch_ch[ch] = (int8_t)wt; tk->observed[ch] = (uint8_t)observed; tk->bg_updated[ch] = (uint8_t)upd;
        if (c->is_watchpoint[ch]) { w[nw++] = wt; any_reset_w |= reset; if (d->gap_missing[ch] < run) run = d->gap_missing[ch]; }
        if (c->is_classifier_input[ch]) { inferable &= observed; any_reset_c |= reset; }
    }
    tk->watch = (int8_t)(c->ap.mode == SEP_MODE_CLASSIFIER ? -1 : rule_combine(w, nw, c->ap.combine));
    tk->gap_reset = (uint8_t)any_reset_w;
    tk->gap_reset_classifier = (uint8_t)any_reset_c;
    tk->inferable = (uint8_t)inferable;
    tk->missing_run = nw ? run : 0;
    if (c->use_classifier) clf_update(d, tk);                 /* 게이트와 무관하게 매 tick */
    return rc ? SEP_ERR_CAP : SEP_OK;
}

void sep_tick_ap(sep_det_t *d, sep_tick_t *tk)
{
    ap_step(d, tk);
    ap_expire(d, tk);                                         /* 결측 만료(판정 뒤, 고정 상태 갱신 전) */
    if (d->cfg.use_classifier) clf_observe(d, tk);            /* 게이트 시점 배경 고정 상태(다음 tick 의 z) */
}

int sep_step_tick(sep_det_t *d, int64_t t_end_ms, const double *bin_means, sep_tick_t *tk)
{
    int rc = sep_tick_wp(d, t_end_ms, bin_means, tk);
    sep_tick_ap(d, tk);
    return rc;
}

static int emit_ticks(sep_det_t *d, int64_t e0, int64_t e1, sep_tick_cb cb, void *user, int wp_only)
{
    const sep_config_t *c = &d->cfg;
    int n = 0;
    for (int64_t e = e0; e < e1; e += c->bin_ms) {
        double mean[SEP_MAX_CH];
        for (int ch = 0; ch < c->n_ch; ch++) mean[ch] = rs_make(&d->rs[ch], e, c->nominal, c->ch[ch].sample_ratio);
        int zf = c->zero_frame_ch >= 0 && isfinite(mean[c->zero_frame_ch]) && mean[c->zero_frame_ch] == 0.0;
        if (zf) for (int ch = 0; ch < c->n_ch; ch++) mean[ch] = NAN;
        sep_tick_t tk;
        int rc = wp_only ? sep_tick_wp(d, e, mean, &tk) : sep_step_tick(d, e, mean, &tk);
        tk.zero_frame = (uint8_t)zf;
        if (cb) cb(&tk, user);
        if (rc) return rc;
        n++;
    }
    return n;
}

static int push_sample(sep_det_t *d, int64_t t_ms, const double *values, int32_t ifc_flag, sep_tick_cb cb, void *user, int wp_only)
{
    const sep_config_t *c = &d->cfg;
    int64_t e0 = 0, e1 = 0;
    for (int ch = 0; ch < c->n_ch; ch++) {
        int64_t a, b;
        int rc = rs_push(&d->rs[ch], c->bin_ms, t_ms, values[ch], ifc_flag, &a, &b);
        if (rc) return rc;
        if (ch == 0) { e0 = a; e1 = b; }
        else if (a != e0 || b != e1) return SEP_ERR_STATE;     /* 채널마다 같은 표본 시각이라 같은 bin 이 확정돼야 함 */
    }
    return emit_ticks(d, e0, e1, cb, user, wp_only);
}

static int flush(sep_det_t *d, sep_tick_cb cb, void *user, int wp_only)
{
    const sep_config_t *c = &d->cfg;
    int64_t last = INT64_MIN, e0 = 0;
    for (int ch = 0; ch < c->n_ch; ch++) {
        sep_resampler_t *r = &d->rs[ch];
        for (int i = 0; i < r->n_pend; i++) if (rs_add(r, c->bin_ms, r->pend[i].t, r->pend[i].v, r->pend[i].valid, -1)) return SEP_ERR_CAP;
        r->n_pend = 0;
        for (int i = 0; i < SEP_OPEN_BINS; i++) if (r->acc[i].used && r->acc[i].end > last) last = r->acc[i].end;
        e0 = r->next_end;
    }
    if (last == INT64_MIN || !d->rs[0].has_next_end) return 0;
    int64_t e1 = e0;
    while (e1 <= last) e1 += c->bin_ms;
    for (int ch = 0; ch < c->n_ch; ch++) d->rs[ch].next_end = e1;
    return emit_ticks(d, e0, e1, cb, user, wp_only);
}

int sep_push_sample(sep_det_t *d, int64_t t_ms, const double *values, int32_t ifc_flag, sep_tick_cb cb, void *user)
{ return push_sample(d, t_ms, values, ifc_flag, cb, user, 0); }
int sep_flush(sep_det_t *d, sep_tick_cb cb, void *user) { return flush(d, cb, user, 0); }
int sep_push_sample_wp(sep_det_t *d, int64_t t_ms, const double *values, int32_t ifc_flag, sep_tick_cb cb, void *user)
{ return push_sample(d, t_ms, values, ifc_flag, cb, user, 1); }
int sep_flush_wp(sep_det_t *d, sep_tick_cb cb, void *user) { return flush(d, cb, user, 1); }

/* ---------------------------------------------------------------- table_load.py */
static int ch_cfg_equal(const sep_channel_cfg_t *a, const sep_channel_cfg_t *b)
{
    return a->bg_window_days == b->bg_window_days && a->k == b->k && a->floor == b->floor && a->sample_ratio == b->sample_ratio && a->space == b->space &&
           a->offset_min == b->offset_min && a->bg_min_frac == b->bg_min_frac && a->bg_carry_days == b->bg_carry_days;
}

int sep_load_tables(sep_det_t *d, const sep_config_t *n)
{
    sep_config_t *c = &d->cfg;
    if (n->bin_ms != c->bin_ms || n->nominal != c->nominal || n->n_ch != c->n_ch || n->zero_frame_ch != c->zero_frame_ch ||
        n->ap.mode != c->ap.mode || n->use_classifier != c->use_classifier || n->window_len != c->window_len ||
        n->freeze_gate_open != c->freeze_gate_open || n->freeze_max != c->freeze_max ||
        memcmp(n->is_classifier_input, c->is_classifier_input, sizeof c->is_classifier_input))
        return SEP_ERR_IMMUTABLE;
    if (n->ap.expire_missing < 0) return SEP_ERR_ARG;
    for (int ch = 0; ch < c->n_ch; ch++) {
        if (n->ch[ch].sample_ratio != c->ch[ch].sample_ratio || n->ch[ch].space != c->ch[ch].space ||
            n->ch[ch].bg_min_frac != c->ch[ch].bg_min_frac || n->ch[ch].bg_carry_days != c->ch[ch].bg_carry_days) return SEP_ERR_IMMUTABLE;
        if (n->ch[ch].bg_window_days > SEP_MAX_BG_DAYS || !(n->ch[ch].offset_min >= 0.0)) return SEP_ERR_ARG;
    }
    for (int ch = 0; ch < c->n_ch; ch++) {                    /* load_watchpoints */
        const sep_channel_cfg_t *p = &n->ch[ch], old = c->ch[ch];
        sep_background_t *b = &d->bg[ch];
        if (ch_cfg_equal(&old, p)) {
            if (b->pending) bg_set_window(b, p->bg_window_days, c->bin_ms);   /* 늘리던 W 를 되돌린 표: 전환 취소 */
            continue;
        }
        if (p->bg_window_days > old.bg_window_days) bg_start_transition(b, p, c->bin_ms);
        else {
            c->ch[ch] = *p;
            if (p->bg_window_days != old.bg_window_days || b->pending) bg_set_window(b, p->bg_window_days, c->bin_ms);
        }
    }
    memcpy(c->is_watchpoint, n->is_watchpoint, sizeof c->is_watchpoint);
    if (n->ap.persist_window != c->ap.persist_window) return SEP_ERR_IMMUTABLE;
    c->ap = n->ap;                                            /* load_actionpoint: 카운터 0, 켜진 ALERT 유지 */
    d->ap.n_rule = d->ap.n_cls = d->ap.n_rel = 0;
    d->ap.h_head = d->ap.h_count = 0;                         /* window 이력도 카운터와 같이 비움(table_load.load_actionpoint) */
    if (d->ap.state != SEP_ALERT) d->ap.state = SEP_NOMINAL;
    /* load_classifier: τ 만 바뀐다(c->ap 에 포함), 입력 버퍼 유지 */
    return SEP_OK;
}

/* ---------------------------------------------------------------- 상태 저장(매일 00:00 갱신 tick, ROS 노드와 같은 시점에 부르면 됨) */
uint32_t sep_crc32(const void *buf, uint32_t n)
{
    const uint8_t *p = (const uint8_t *)buf;
    uint32_t crc = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < n; i++) {
        crc ^= p[i];
        for (int k = 0; k < 8; k++) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

uint32_t sep_state_size(void) { return (uint32_t)sizeof(sep_det_t) + 4u; }

int sep_save(const sep_det_t *d, uint8_t *buf, uint32_t cap)
{
    if (cap < sep_state_size()) return SEP_ERR_CAP;
    memcpy(buf, d, sizeof *d);
    uint32_t crc = sep_crc32(buf, sizeof *d);
    memcpy(buf + sizeof *d, &crc, 4);
    return (int)sep_state_size();
}

int sep_restore(sep_det_t *d, const uint8_t *buf, uint32_t n)
{
    uint32_t crc;
    if (n != sep_state_size()) return SEP_ERR_ARG;
    memcpy(&crc, buf + sizeof *d, 4);
    if (crc != sep_crc32(buf, sizeof *d)) return SEP_ERR_STATE;
    const sep_det_t *s = (const sep_det_t *)buf;
    if (s->magic != SEP_MAGIC || s->version != SEP_VERSION) return SEP_ERR_STATE;
    memcpy(d, buf, sizeof *d);
    return SEP_OK;
}
