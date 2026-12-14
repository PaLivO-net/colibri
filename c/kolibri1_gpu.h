#ifndef COLIBRI_KOLIBRI1_GPU_H
#define COLIBRI_KOLIBRI1_GPU_H

#include <stdint.h>
#include "backend_cuda.h"

int kolibri1_gpu_available(void);
int kolibri1_gpu_attention(float *out, const float *q, const float *k,
                           const float *v, const int32_t *counts,
                           int rows, int query_heads, int kv_heads, int head_dim,
                           int max_positions, float scale, ColiCudaKolibriProfile *profile);

#endif
