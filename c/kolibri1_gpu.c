#include "kolibri1_gpu.h"

#include <stddef.h>

#include "qwen36_tier.h"

#ifdef COLI_CUDA
#include "backend_cuda.h"
#endif

int kolibri1_gpu_available(void) {
#ifdef COLI_CUDA
    return qt_primary_device() >= 0 && coli_cuda_kolibri_attention_available();
#else
    return 0;
#endif
}

int kolibri1_gpu_attention(float *out, const float *q, const float *k,
                           const float *v, const int32_t *counts,
                           int rows, int query_heads, int kv_heads, int head_dim,
                           int max_positions, float scale, ColiCudaKolibriProfile *profile) {
#ifdef COLI_CUDA
    const int device = qt_primary_device();
    if (device < 0) return 0;
    if (profile)
        return coli_cuda_kolibri_attention_profiled(device, out, q, k, v, counts, rows,
                                                    query_heads, kv_heads, head_dim,
                                                    max_positions, scale, profile);
    return coli_cuda_kolibri_attention(device, out, q, k, v, counts, rows,
                                       query_heads, kv_heads, head_dim,
                                       max_positions, scale);
#else
    (void)out;
    (void)q;
    (void)k;
    (void)v;
    (void)counts;
    (void)rows;
    (void)query_heads;
    (void)kv_heads;
    (void)head_dim;
    (void)max_positions;
    (void)scale;
    (void)profile;
    return 0;
#endif
}

int kolibri1_gpu_attention_cached(const void *owner, int source, float *out, const float *q,
                                  const void *keys, const void *values, const int32_t *positions,
                                  int count, int pos, int cache_rows, int cache_dim,
                                  int heads, int kv_heads, int head_dim, int kv16, float scale,
                                  ColiCudaKolibriProfile *profile) {
#ifdef COLI_CUDA
    int device = qt_primary_device();
    if (device < 0) return 0;
    return coli_cuda_kolibri_attention_cached(device, owner, source, out, q, keys, values,
                                               positions, count, pos, cache_rows, cache_dim,
                                               heads, kv_heads, head_dim, kv16, scale, profile);
#else
    (void)owner; (void)source; (void)out; (void)q; (void)keys; (void)values;
    (void)positions; (void)count; (void)pos; (void)cache_rows; (void)cache_dim;
    (void)heads; (void)kv_heads; (void)head_dim; (void)kv16; (void)scale; (void)profile;
    return 0;
#endif
}

int kolibri1_gpu_attention_project_cached(const void *owner, int source,
                                  ColiCudaTensor *o_proj, int output_dim, float *out, const float *q,
                                  const void *keys, const void *values, const int32_t *positions,
                                  int count, int pos, int cache_rows, int cache_dim,
                                  int heads, int kv_heads, int head_dim, int kv16, float scale,
                                  ColiCudaKolibriProfile *profile) {
#ifdef COLI_CUDA
    int device = qt_primary_device();
    if (device < 0 || !o_proj) return 0;
    return coli_cuda_kolibri_attention_project_cached(device, owner, source, o_proj,
            output_dim, out, q,
            keys, values, positions, count, pos, cache_rows, cache_dim, heads, kv_heads,
            head_dim, kv16, scale, profile);
#else
    (void)owner; (void)source; (void)o_proj; (void)output_dim; (void)out; (void)q; (void)keys; (void)values;
    (void)positions; (void)count; (void)pos; (void)cache_rows; (void)cache_dim;
    (void)heads; (void)kv_heads; (void)head_dim; (void)kv16; (void)scale; (void)profile;
    return 0;
#endif
}

int kolibri1_gpu_route_scores_cached(const void *owner, int source, const float *q,
                                     const void *keys, const void *values, float *scores,
                                     int pos, int cache_rows, int cache_dim, int kv_heads,
                                     int route_heads, int head_dim, int kv16) {
#ifdef COLI_CUDA
    int device = qt_primary_device();
    if (device < 0) return 0;
    return coli_cuda_kolibri_route_scores_cached(device, owner, source, q, keys, values,
                                                  scores, pos, cache_rows, cache_dim,
                                                  kv_heads, route_heads, head_dim, kv16);
#else
    (void)owner; (void)source; (void)q; (void)keys; (void)values; (void)scores;
    (void)pos; (void)cache_rows; (void)cache_dim; (void)kv_heads;
    (void)route_heads; (void)head_dim; (void)kv16;
    return 0;
#endif
}

void kolibri1_gpu_cache_release(const void *owner) {
#ifdef COLI_CUDA
    coli_cuda_kolibri_cache_release(owner);
#else
    (void)owner;
#endif
}
