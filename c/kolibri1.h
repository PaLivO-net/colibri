#ifndef COLIBRI_KOLIBRI1_H
#define COLIBRI_KOLIBRI1_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

typedef int (*Kolibri1ReadKey)(void *context, int row, int position, float *key,
                               size_t head_dim);

typedef struct {
    size_t rows;
    size_t pool_stride;
    int query_heads;
    int kv_heads;
    int head_dim;
    int topk;
    int block_size;
    int candidate_blocks;
    int layer;
    int is_indexer;
    int32_t *pool_positions;
    size_t *pool_counts;
    uint8_t *pool_ready;
    Kolibri1ReadKey read_key;
    void *read_key_context;
} Kolibri1RouteConfig;

int kolibri1_sparse_route(const Kolibri1RouteConfig *config, const float *query,
                          int rows, const int *query_positions,
                          int32_t **selected_positions, size_t **selected_counts,
                          size_t *selected_stride, char *error, size_t error_cap);

typedef struct {
    float *keys, *values;
    size_t capacity;
} Kolibri1PackWorkspace;

int kolibri1_pack_reserve(Kolibri1PackWorkspace *workspace, size_t elements);
void kolibri1_pack_free(Kolibri1PackWorkspace *workspace);
int kolibri1_pack_row(float *keys, float *values, const void *source_keys,
                      const void *source_values, const int32_t *positions,
                      size_t count, size_t max_positions, int position,
                      int cache_rows, int kv_heads, int head_dim,
                      int cache_head_dim, int kv16);

static inline float kolibri1_e4m3_value(uint8_t code) {
    const unsigned e = (code >> 3) & 0x0f;
    const unsigned m = code & 0x07;
    if (e == 0) return (float)m * (1.0f / 512.0f);
    return ldexpf(1.0f + (float)m * 0.125f, (int)e - 7);
}

static inline float kolibri1_e4m3_rne(float value) {
    const float a = fabsf(value);
    if (isnan(a)) return NAN;
    if (isinf(a)) return 448.0f;
    float best_value = 0.0f;
    float best_distance = a;
    for (unsigned code = 1; code <= 0x7e; ++code) {
        const float candidate = kolibri1_e4m3_value((uint8_t)code);
        const float distance = fabsf(a - candidate);
        if (distance < best_distance || (distance == best_distance && (code & 1u) == 0u)) {
            best_value = candidate;
            best_distance = distance;
        }
    }
    return best_value;
}

static inline float kolibri1_e2m1_rne(float value) {
    const float a = fabsf(value);
    const float r = a <= 0.25f ? 0.0f : a < 0.75f ? 0.5f : a <= 1.25f ? 1.0f : a < 1.75f ? 1.5f :
                    a <= 2.5f ? 2.0f : a < 3.5f ? 3.0f : a <= 5.0f ? 4.0f : 6.0f;
    return copysignf(r, value);
}

static inline void kolibri1_round_nvfp4(float *values, size_t count) {
    for (size_t base = 0; base < count; base += 16) {
        const size_t n = count - base < 16 ? count - base : 16;
        float amax = 0.0f;
        for (size_t j = 0; j < n; ++j) amax = fmaxf(amax, fabsf(values[base + j]));
        const float scale = kolibri1_e4m3_rne(fmaxf(amax / 6.0f, 0.001953125f));
        for (size_t j = 0; j < n; ++j)
            values[base + j] = kolibri1_e2m1_rne(values[base + j] / scale) * scale;
    }
}

static inline size_t kolibri1_select_topk_fallback(const float *scores, const uint8_t *eligible,
                                                    size_t count, size_t k, int32_t *selected) {
    size_t written = 0;
    while (written < k) {
        size_t best = count;
        float best_score = -INFINITY;
        for (size_t i = 0; i < count; ++i) {
            if (eligible && !eligible[i]) continue;
            int seen = 0;
            for (size_t j = 0; j < written; ++j) seen |= selected[j] == (int32_t)i;
            if (!seen && (best == count || scores[i] > best_score)) {
                best = i;
                best_score = scores[i];
            }
        }
        if (best == count) break;
        selected[written++] = (int32_t)best;
    }
    return written;
}

static inline int kolibri1_topk_worse(const float *scores, int32_t a, int32_t b) {
    return scores[a] < scores[b] || (scores[a] == scores[b] && a > b);
}

static inline void kolibri1_topk_sift(const float *scores, int32_t *heap, size_t size, size_t at) {
    int32_t value = heap[at];
    while (at < size / 2) {
        size_t child = 2 * at + 1;
        if (child + 1 < size && kolibri1_topk_worse(scores, heap[child + 1], heap[child]))
            ++child;
        if (!kolibri1_topk_worse(scores, heap[child], value)) break;
        heap[at] = heap[child];
        at = child;
    }
    heap[at] = value;
}

static inline size_t kolibri1_select_topk(const float *scores, const uint8_t *eligible,
                                          size_t count, size_t k, int32_t *selected) {
    if (!k || !count) return 0;
    /* A NaN makes the original scan's comparison order significant. */
    if (count > INT32_MAX)
        return kolibri1_select_topk_fallback(scores, eligible, count, k, selected);
    for (size_t i = 0; i < count; ++i)
        if ((!eligible || eligible[i]) && isnan(scores[i]))
            return kolibri1_select_topk_fallback(scores, eligible, count, k, selected);

    /* Keep the worst selected item at the root; ties favor the lower index. */
    size_t written = 0;
    for (size_t i = 0; i < count; ++i) {
        if (eligible && !eligible[i]) continue;
        const int32_t item = (int32_t)i;
        if (written < k) {
            size_t at = written++;
            while (at) {
                size_t parent = (at - 1) / 2;
                if (!kolibri1_topk_worse(scores, item, selected[parent])) break;
                selected[at] = selected[parent];
                at = parent;
            }
            selected[at] = item;
        } else if (kolibri1_topk_worse(scores, selected[0], item)) {
            selected[0] = item;
            kolibri1_topk_sift(scores, selected, written, 0);
        }
    }
    for (size_t size = written; size > 1; --size) {
        int32_t worst = selected[0];
        selected[0] = selected[size - 1];
        selected[size - 1] = worst;
        kolibri1_topk_sift(scores, selected, size - 1, 0);
    }
    return written;
}

static inline size_t kolibri1_build_sparse_positions(const float *scores, uint8_t *eligible,
                                                      size_t position, size_t k,
                                                      int32_t *selected, int32_t *positions) {
    const size_t selected_count = kolibri1_select_topk(
        scores, eligible, position + 1, k, selected);
    for (size_t i = 0; i < selected_count; ++i) eligible[selected[i]] = 2;
    const size_t recent_start = position >= 127 ? position - 127 : 0;
    size_t written = 0;
    for (size_t p = 0; p <= position; ++p) {
        if (eligible[p] == 2 || p < 8 || p >= recent_start)
            positions[written++] = (int32_t)p;
    }
    return written;
}

static inline void kolibri1_candidate_mask(uint8_t *eligible, size_t position,
                                           size_t block_size, const int32_t *pool,
                                           size_t pool_count) {
    for (size_t p = 0; p <= position; ++p) eligible[p] = 0;
    if (position < 128) return;

    const size_t candidate_end = position - 128;
    if (pool_count == SIZE_MAX) {
        for (size_t p = 8; p <= candidate_end; ++p) eligible[p] = 1;
        return;
    }
    if (!block_size) return;

    for (size_t j = 0; j < pool_count; ++j) {
        if (pool[j] < 0 || (size_t)pool[j] > position / block_size) continue;
        const size_t start = (size_t)pool[j] * block_size;
        for (size_t p = start < 8 ? 8 : start;
             p <= candidate_end && p - start < block_size; ++p)
            eligible[p] = 1;
    }
}

static inline float kolibri1_route_score(const float *queries, const float *key,
                                         size_t heads, size_t head_dim) {
    const float scale = 1.0f / ((float)heads * sqrtf((float)head_dim));
    float score = 0.0f;
    for (size_t h = 0; h < heads; ++h) {
        float dot = 0.0f;
        const float *query = queries + h * head_dim;
        for (size_t d = 0; d < head_dim; ++d) dot += query[d] * key[d];
        score += fmaxf(dot, 0.0f) * scale;
    }
    return score;
}

static inline size_t kolibri1_build_candidate_pool(const float *block_scores,
                                                    size_t position_count,
                                                    size_t block_size,
                                                    size_t top_blocks,
                                                    uint8_t *eligible) {
    for (size_t p = 0; p < position_count; ++p) eligible[p] = 0;
    if (!block_size || !top_blocks) return 0;
    const size_t n_blocks = position_count / block_size;
    const size_t choose = n_blocks < top_blocks ? n_blocks : top_blocks;
    size_t written = 0;
    while (written < choose) {
        size_t best = n_blocks;
        float best_score = -INFINITY;
        for (size_t b = 0; b < n_blocks; ++b) {
            if (eligible[b * block_size] != 2 &&
                (best == n_blocks || block_scores[b] > best_score)) {
                best = b;
                best_score = block_scores[b];
            }
        }
        if (best == n_blocks) break;
        eligible[best * block_size] = 2;
        written++;
    }
    for (size_t b = 0; b < n_blocks; ++b)
        if (eligible[b * block_size] == 2)
            for (size_t p = b * block_size; p < (b + 1) * block_size; ++p) eligible[p] = 1;
    return written;
}

#endif
