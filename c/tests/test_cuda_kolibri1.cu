#include "../backend_cuda.h"

#include <cmath>
#include <cstdio>
#include <vector>

static void reference(float *out, const float *q, const float *k, const float *v,
                     const int32_t *counts, int S, int H, int KVH, int D,
                     int max_positions, float scale) {
    const int group = H / KVH;
    for (int s = 0; s < S; ++s) for (int h = 0; h < H; ++h) {
        const int kvh = h / group;
        const float *qr = q + ((size_t)s * H + h) * D;
        float *dst = out + ((size_t)s * H + h) * D;
        float maximum = -INFINITY, sum = 0.0f;
        for (int d = 0; d < D; ++d) dst[d] = 0.0f;
        for (int j = 0; j < counts[s] && j < max_positions; ++j) {
            const size_t base = (((size_t)s * max_positions + j) * KVH + kvh) * D;
            float score = 0.0f;
            for (int d = 0; d < D; ++d) score += qr[d] * k[base + d];
            score *= scale;
            const float next = fmaxf(maximum, score);
            const float old = isinf(maximum) ? 0.0f : expf(maximum - next);
            const float probability = expf(score - next);
            sum = sum * old + probability;
            for (int d = 0; d < D; ++d)
                dst[d] = dst[d] * old + probability * v[base + d];
            maximum = next;
        }
        for (int d = 0; d < D; ++d) dst[d] /= sum;
    }
}

int main() {
    if (!coli_cuda_kolibri_attention_available()) {
        std::fprintf(stderr, "Kolibri CUDA sparse attention operation unavailable\n");
        return 1;
    }
    if (coli_cuda_available_device_count() < 1) {
        std::puts("Kolibri CUDA sparse attention: skipped (no device)");
        return 0;
    }
    const int device = 0;
    if (!coli_cuda_init(&device, 1)) {
        std::fprintf(stderr, "Kolibri CUDA sparse attention: device exists but backend init failed\n");
        return 1;
    }
    const int S = 3, H = 4, KVH = 2, D = 16, P = 7;
    const int32_t counts[S] = {7, 3, 5};
    std::vector<float> q((size_t)S * H * D), k((size_t)S * P * KVH * D),
                       v(k.size()), got(q.size()), expected(q.size());
    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin((float)i * 0.17f) * 0.3f;
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = std::cos((float)i * 0.11f) * 0.2f;
        v[i] = std::sin((float)i * 0.07f);
    }
    for (int s = 0; s < S; ++s)
        for (int j = counts[s]; j < P; ++j)
            for (int h = 0; h < KVH; ++h)
                for (int d = 0; d < D; ++d)
                    v[(((size_t)s * P + j) * KVH + h) * D + d] = 1000.0f;

    reference(expected.data(), q.data(), k.data(), v.data(), counts, S, H, KVH, D, P,
              1.0f / std::sqrt((float)D));
    const int ok = coli_cuda_kolibri_attention(device, got.data(), q.data(), k.data(), v.data(),
                                                counts, S, H, KVH, D, P, 1.0f / std::sqrt((float)D));
    if (!ok) {
        std::fprintf(stderr, "Kolibri CUDA sparse attention failed to launch\n");
        return 1;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || std::fabs(got[i] - expected[i]) > 2e-5f) {
            std::fprintf(stderr, "Kolibri sparse attention mismatch at %zu: %.8g vs %.8g\n",
                         i, got[i], expected[i]);
            return 1;
        }
    }
    ColiCudaKolibriProfile profile = {};
    if (!coli_cuda_kolibri_attention_profiled(device, got.data(), q.data(), k.data(), v.data(),
                                               counts, S, H, KVH, D, P, 1.0f / std::sqrt((float)D),
                                               &profile) || !profile.available) {
        std::fprintf(stderr, "Kolibri CUDA sparse attention profiling failed\n");
        return 1;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || std::fabs(got[i] - expected[i]) > 2e-5f) {
            std::fprintf(stderr, "Profiled Kolibri sparse attention mismatch at %zu\n", i);
            return 1;
        }
    }
    coli_cuda_shutdown();
    std::puts("Kolibri CUDA sparse attention: OK");
    return 0;
}
