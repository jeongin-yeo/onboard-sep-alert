/* check_weights_host.c -- Host test driver for TCN weight-table upload: scores z windows with built-in, loaded and restored weights.
 * 가중치 표 올리기(core/sep_tcn.c sep_tcn_load) 호스트 시험. check_weights.py 가 빌드·실행한다.
 * 입력: 가중치 표 파일, z 창들(float32, 창마다 TCN 창 길이). 출력(float32): 기본값 점수 · 올린 표 점수 · 기본값으로 되돌린 점수, 맨 앞에 int32 반환값.
 * 사용: check_weights_host <blob> <z.bin> <out.bin> */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "sep_tcn.h"

static void *slurp(const char *path, long *n)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    void *b = malloc((size_t)(*n > 0 ? *n : 1));
    if (b && fread(b, 1, (size_t)*n, f) != (size_t)*n) { free(b); b = NULL; }
    fclose(f);
    return b;
}

int main(int argc, char **argv)
{
    if (argc != 4) { fprintf(stderr, "usage: check_weights_host <blob> <z.bin> <out.bin>\n"); return 2; }
    long nb = 0, nz = 0;
    uint8_t *blob = (uint8_t *)slurp(argv[1], &nb);
    float *z = (float *)slurp(argv[2], &nz);
    if (!blob || !z) { fprintf(stderr, "read failed\n"); return 2; }
    int T = sep_tcn_window();
    long n = nz / (long)(sizeof(float) * T);
    float *out = (float *)malloc(sizeof(float) * 3 * (size_t)n);
    for (long i = 0; i < n; i++) out[i] = sep_tcn_prob(z + i * T);
    int32_t rc = sep_tcn_load(blob, (uint32_t)nb);
    uint32_t crc = 0;
    int loaded = sep_tcn_loaded(&crc);
    for (long i = 0; i < n; i++) out[n + i] = sep_tcn_prob(z + i * T);
    sep_tcn_use_builtin();
    for (long i = 0; i < n; i++) out[2 * n + i] = sep_tcn_prob(z + i * T);
    FILE *f = fopen(argv[3], "wb");
    fwrite(&rc, 4, 1, f);
    fwrite(out, sizeof(float), 3 * (size_t)n, f);
    fclose(f);
    printf("rc %d loaded %d crc %08lx windows %ld params %lu\n", (int)rc, loaded, (unsigned long)crc, n, (unsigned long)sep_tcn_params());
    return 0;
}
