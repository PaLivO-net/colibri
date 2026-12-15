#ifndef COLIBRI_KOLIBRI1_GPU_H
#define COLIBRI_KOLIBRI1_GPU_H

#include <stdint.h>
#include "backend_cuda.h"

int kolibri1_gpu_available(void);
int kolibri1_gpu_attention(float *out, const float *q, const float *k,
                           const float *v, const int32_t *counts,
                           int rows, int query_heads, int kv_heads, int head_dim,
                           int max_positions, float scale, ColiCudaKolibriProfile *profile);
int kolibri1_gpu_attention_cached(const void *owner, int source, float *out, const float *q,
                                  const void *keys, const void *values, const int32_t *positions,
                                  int count, int pos, int cache_rows, int cache_dim,
                                  int heads, int kv_heads, int head_dim, int kv16, float scale,
                                  ColiCudaKolibriProfile *profile);
int kolibri1_gpu_attention_project_cached(const void *owner, int source,
                                  ColiCudaTensor *o_proj, int output_dim, float *out, const float *q,
                                  const void *keys, const void *values, const int32_t *positions,
                                  int count, int pos, int cache_rows, int cache_dim,
                                  int heads, int kv_heads, int head_dim, int kv16, float scale,
                                  ColiCudaKolibriProfile *profile);
int kolibri1_gpu_route_scores_cached(const void *owner, int source, const float *q,
                                     const void *keys, const void *values, float *scores,
                                     int pos, int cache_rows, int cache_dim, int kv_heads,
                                     int route_heads, int head_dim, int kv16);
void kolibri1_gpu_cache_release(const void *owner);

#endif
