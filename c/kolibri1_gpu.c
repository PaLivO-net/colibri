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
