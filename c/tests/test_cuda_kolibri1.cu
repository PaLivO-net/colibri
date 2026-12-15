#include "../backend_cuda.h"
#include "../kolibri1.h"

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

static int test_cached(int device, int half) {
    const int H = 4, KVH = 2, D = 16, R = 12, P = 3;
    const float vals[] = {0.0f, 0.5f, -1.0f, 2.0f};
    const uint16_t bits[] = {0, 0x3800, 0xbc00, 0x4000};
    std::vector<float> q(H * D), fk(KVH * R * D), fv(fk.size()), packed_k(P * KVH * D),
                       packed_v(packed_k.size()), out(H * D), expected(H * D);
    std::vector<uint16_t> hk(fk.size()), hv(fk.size());
    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin((float)i * .1f);
    for (size_t i = 0; i < fk.size(); ++i) {
        fk[i] = vals[i % 4]; fv[i] = vals[(i + 1) % 4];
        hk[i] = bits[i % 4]; hv[i] = bits[(i + 1) % 4];
    }
    int owner = 0;
    const int positions[][P] = {{0, 2, 4}, {0, 2, 5}, {0, 2, 11}, {0, 2, 4}};
    const int pos[] = {4, 5, 11, 4};
    const int32_t count[] = {P};
    for (int step = 0; step < 4; ++step) {
        if (step == 1) { fk[2 * D] = 2.0f; hk[2 * D] = 0x4000; }
        if (step == 3) { fv[(R + 2) * D] = -1.0f; hv[(R + 2) * D] = 0xbc00; }
        for (int j = 0; j < P; ++j) for (int h = 0; h < KVH; ++h) for (int d = 0; d < D; ++d) {
            size_t src = ((size_t)h * R + positions[step][j]) * D + d;
            size_t dst = ((size_t)j * KVH + h) * D + d;
            packed_k[dst] = fk[src]; packed_v[dst] = fv[src];
        }
        reference(expected.data(), q.data(), packed_k.data(), packed_v.data(), count,
                  1, H, KVH, D, P, 1.0f / std::sqrt((float)D));
        ColiCudaKolibriProfile profile = {};
        if (!coli_cuda_kolibri_attention_cached(device, &owner, 0, out.data(), q.data(),
                half ? (const void *)hk.data() : (const void *)fk.data(),
                half ? (const void *)hv.data() : (const void *)fv.data(),
                positions[step], P, pos[step], R, D, H, KVH, D, half,
                1.0f / std::sqrt((float)D), &profile) || !profile.available) {
            std::fprintf(stderr, "Kolibri cached attention failed (half=%d step=%d)\n", half, step);
            coli_cuda_kolibri_cache_release(&owner);
            return 0;
        }
        for (size_t i = 0; i < out.size(); ++i)
            if (!std::isfinite(out[i]) || std::fabs(out[i] - expected[i]) > 2e-5f) {
                std::fprintf(stderr, "Kolibri cached attention mismatch (half=%d step=%d index=%zu)\n", half, step, i);
                coli_cuda_kolibri_cache_release(&owner);
                return 0;
            }
    }
    coli_cuda_kolibri_cache_release(&owner);
    return 1;
}

static int test_project_cached(int device) {
    const int H = 2, KVH = 1, D = 16, R = 5, O = 16;
    const int positions[] = {0, 2, 4};
    const int32_t count[] = {3};
    const float scale = 1.0f / std::sqrt((float)D);
    std::vector<float> q(H * D), keys(KVH * R * D), values(keys.size()),
                       packed_k(count[0] * KVH * D), packed_v(packed_k.size()),
                       context(H * D), output(O), expected(O), row_scales(O, 0.125f);
    std::vector<int8_t> weights((size_t)O * H * D);
    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin((float)i * 0.09f);
    for (size_t i = 0; i < keys.size(); ++i) {
        keys[i] = std::cos((float)i * 0.07f) * 0.2f;
        values[i] = std::sin((float)i * 0.05f);
    }
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = (int8_t)((int)(i % 7) - 3);
    for (int j = 0; j < count[0]; ++j)
        for (int d = 0; d < D; ++d) {
            packed_k[(size_t)j * D + d] = keys[(size_t)positions[j] * D + d];
            packed_v[(size_t)j * D + d] = values[(size_t)positions[j] * D + d];
        }
    reference(context.data(), q.data(), packed_k.data(), packed_v.data(), count,
              1, H, KVH, D, count[0], scale);
    for (int o = 0; o < O; ++o) {
        float sum = 0.0f;
        for (int i = 0; i < H * D; ++i)
            sum = std::fma(context[i], (float)weights[(size_t)o * H * D + i], sum);
        expected[o] = sum * row_scales[o];
    }
    ColiCudaTensor *o_proj = nullptr;
    if (!coli_cuda_tensor_upload(&o_proj, weights.data(), row_scales.data(), 1, H * D, O, device)) {
        std::fprintf(stderr, "Kolibri fused projection tensor upload failed\n");
        return 0;
    }
    int owner = 0;
    const int ok = coli_cuda_kolibri_attention_project_cached(device, &owner, 0, o_proj, O,
            output.data(), q.data(), keys.data(), values.data(), positions, count[0], 4,
            R, D, H, KVH, D, 0, scale, nullptr);
    coli_cuda_tensor_free(o_proj);
    coli_cuda_kolibri_cache_release(&owner);
    if (!ok) {
        std::fprintf(stderr, "Kolibri fused attention/projection failed\n");
        return 0;
    }
    for (int i = 0; i < O; ++i)
        if (!std::isfinite(output[i]) || std::fabs(output[i] - expected[i]) > 2e-4f) {
            std::fprintf(stderr, "Kolibri fused attention/projection mismatch at %d: %.8g vs %.8g\n",
                         i, output[i], expected[i]);
            return 0;
        }
    return 1;
}

static int test_route_scores(int device, int half) {
    const int H = 2, KVH = 2, D = 16, R = 12, POS = 5;
    const int AH = H * KVH, P = 2;
    const float vals[] = {0.0f, 0.5f, -1.0f, 2.0f};
    const uint16_t bits[] = {0, 0x3800, 0xbc00, 0x4000};
    std::vector<float> q(H * D), fk(KVH * R * D), fv(fk.size()), scores(POS + 1),
                       aq(AH * D), out(AH * D), expected_attn(AH * D),
                       packed_k(P * KVH * D), packed_v(packed_k.size());
    std::vector<uint16_t> hk(fk.size()), hv(fk.size());
    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin((float)i * .13f);
    for (size_t i = 0; i < aq.size(); ++i) aq[i] = std::cos((float)i * .11f);
    for (size_t i = 0; i < fk.size(); ++i) {
        fk[i] = vals[i % 4]; fv[i] = vals[(i + 1) % 4];
        hk[i] = bits[i % 4]; hv[i] = bits[(i + 1) % 4];
    }
    kolibri1_round_nvfp4(q.data(), q.size());
    int owner = 0;
    const int positions[P] = {3, POS};
    const int32_t count[] = {P};
    for (int step = 0; step < 3; ++step) {
        if (step == 1) {
            fk[3 * D] = 2.0f;
            hk[3 * D] = 0x4000;
            fv[(R + 3) * D] = -1.0f;
            hv[(R + 3) * D] = 0xbc00;
        } else if (step == 2) {
            fk[POS * D] = -1.0f;
            hk[POS * D] = 0xbc00;
        }
        if (!coli_cuda_kolibri_route_scores_cached(device, &owner, 7, q.data(),
                half ? (const void *)hk.data() : (const void *)fk.data(),
                half ? (const void *)hv.data() : (const void *)fv.data(),
                scores.data(), POS, R, D, KVH, H, D, half)) {
            std::fprintf(stderr, "Kolibri GPU route scoring failed (half=%d step=%d)\n", half, step);
            coli_cuda_kolibri_cache_release(&owner);
            return 0;
        }
        for (int t = 0; t <= POS; ++t) {
            float expected = 0.0f;
            for (int h = 0; h < H; ++h) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d)
                    dot = std::fma(q[(size_t)h * D + d], fk[(size_t)t * D + d], dot);
                expected += std::fmax(dot, 0.0f) / (H * std::sqrt((float)D));
            }
            if (!std::isfinite(scores[t]) || std::fabs(scores[t] - expected) > 2e-5f) {
                std::fprintf(stderr, "Kolibri GPU route score mismatch (half=%d step=%d row=%d)\n",
                             half, step, t);
                coli_cuda_kolibri_cache_release(&owner);
                return 0;
            }
        }
        for (int j = 0; j < P; ++j) for (int h = 0; h < KVH; ++h) for (int d = 0; d < D; ++d) {
            size_t src = ((size_t)h * R + positions[j]) * D + d;
            size_t dst = ((size_t)j * KVH + h) * D + d;
            packed_k[dst] = fk[src]; packed_v[dst] = fv[src];
        }
        const float scale = 1.0f / std::sqrt((float)D);
        reference(expected_attn.data(), aq.data(), packed_k.data(), packed_v.data(),
                  count, 1, AH, KVH, D, P, scale);
        if (!coli_cuda_kolibri_attention_cached(device, &owner, 7, out.data(), aq.data(),
                half ? (const void *)hk.data() : (const void *)fk.data(),
                half ? (const void *)hv.data() : (const void *)fv.data(),
                positions, P, POS, R, D, AH, KVH, D, half, scale, nullptr)) {
            std::fprintf(stderr, "Kolibri attention after route scoring failed (half=%d step=%d)\n",
                         half, step);
            coli_cuda_kolibri_cache_release(&owner);
            return 0;
        }
        for (size_t i = 0; i < out.size(); ++i)
            if (!std::isfinite(out[i]) || std::fabs(out[i] - expected_attn[i]) > 2e-5f) {
                std::fprintf(stderr, "Kolibri attention after route mismatch (half=%d step=%d index=%zu)\n",
                             half, step, i);
                coli_cuda_kolibri_cache_release(&owner);
                return 0;
            }
    }
    coli_cuda_kolibri_cache_release(&owner);
    return 1;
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
    if (!test_cached(device, 0) || !test_cached(device, 1) || !test_project_cached(device) ||
        !test_route_scores(device, 0) || !test_route_scores(device, 1)) return 1;
    coli_cuda_shutdown();
    std::puts("Kolibri CUDA sparse attention: OK");
    return 0;
}
