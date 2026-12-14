/* sep_tables.h -- gen_tables.py 가 만든 파일(손으로 고치지 말 것). 배포 묶음의 표를 파이썬 tables.from_tables 로 해석한 값. */
#ifndef SEP_TABLES_H
#define SEP_TABLES_H
#include "sep_core.h"

/* always_on_rule: consecutive/always_on_rule */
static const sep_config_t SEP_CFG_RULE = {
    1, { { 1.0, 0.5, 0.0011111111111111111, 1, SEP_SPACE_LOG10 } },
    { 1 }, { 1 }, 0,
    900000LL, 450,
    { SEP_MODE_RULE, 5, 4, 5, -1,
      SEP_OR, 0, 0,
      0, 0.0, 0.0, 0.5,
      0, 0, 0,
      0.0, 0.0, 0.75 },
    0, 40, 0,
    0.05, 1.0, 10.0
};

/* always_on_classifier: consecutive/always_on_classifier */
static const sep_config_t SEP_CFG_CLASSIFIER = {
    1, { { 1.0, 1.0, 0.0011111111111111111, 1, SEP_SPACE_LOG10 } },
    { 1 }, { 1 }, 0,
    900000LL, 450,
    { SEP_MODE_CLASSIFIER, 5, 4, -1, 6,
      SEP_OR, 0, 0,
      1, 0.99, 0.5, 0.99,
      0, 0, 0,
      0.0, 0.0, 0.75 },
    1, 40, 0,
    0.05, 1.0, 10.0
};

/* gated: final/gated */
static const sep_config_t SEP_CFG_GATED = {
    1, { { 1.0, 0.0, 0.0011111111111111111, 1, SEP_SPACE_LOG10, 0.0, 0.0, 1 } },
    { 1 }, { 1 }, 0,
    900000LL, 450,
    { SEP_MODE_GATED, 5, 6, -1, 1,
      SEP_OR, 0, 1,
      1, 0.97, 0.5, 0.97,
      0, 0, 0,
      0.0, 0.0, 0.75, 96 },
    1, 40, 1,
    0.05, 1.0, 10.0, 288
};

/* always_on_rule: final/always_on_rule */
static const sep_config_t SEP_CFG_RULE_WINDOW = {
    1, { { 1.0, 0.5, 0.0011111111111111111, 1, SEP_SPACE_LOG10, 0.0, 0.0, 1 } },
    { 1 }, { 1 }, 0,
    900000LL, 450,
    { SEP_MODE_RULE, 5, 4, 5, -1,
      SEP_OR, 0, 0,
      0, 0.0, 0.0, 0.5,
      1, 12, 12,
      0.7, 0.3, 0.75, 96 },
    0, 40, 0,
    0.05, 1.0, 10.0
};

/* always_on_classifier: final/always_on_classifier */
static const sep_config_t SEP_CFG_CLASSIFIER_WINDOW = {
    1, { { 1.0, 1.0, 0.0011111111111111111, 1, SEP_SPACE_LOG10, 0.0, 0.0, 1 } },
    { 1 }, { 1 }, 0,
    900000LL, 450,
    { SEP_MODE_CLASSIFIER, 5, 4, -1, 6,
      SEP_OR, 0, 0,
      1, 0.99, 0.4, 0.99,
      1, 8, 12,
      0.6, 0.4, 0.75, 96 },
    1, 40, 0,
    0.05, 1.0, 10.0
};

#endif
