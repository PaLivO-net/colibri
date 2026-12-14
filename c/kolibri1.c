#include "kolibri1.h"
#include "kv16.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int kolibri1_pack_reserve(Kolibri1PackWorkspace *w, size_t elements) {
    if (elements <= w->capacity) return 1;
    const size_t limit = SIZE_MAX / sizeof(float);
    if (elements > limit) return 0;
    size_t capacity = elements;
    if (w->capacity <= limit - w->capacity / 4) {
        size_t grown = w->capacity + w->capacity / 4;
        if (grown > capacity) capacity = grown;
    }
    float *keys = malloc(capacity * sizeof(*keys));
    float *values = malloc(capacity * sizeof(*values));
    if (!keys || !values) {
        free(keys);
        free(values);
        if (capacity == elements) return 0;
        capacity = elements;
        keys = malloc(capacity * sizeof(*keys));
        values = malloc(capacity * sizeof(*values));
        if (!keys || !values) {
            free(keys);
            free(values);
            return 0;
        }
    }
    free(w->keys);
    free(w->values);
    w->keys = keys;
    w->values = values;
    w->capacity = capacity;
    return 1;
}

void kolibri1_pack_free(Kolibri1PackWorkspace *w) {
    free(w->keys);
    free(w->values);
    w->keys = w->values = NULL;
    w->capacity = 0;
}

int kolibri1_pack_row(float *keys, float *values, const void *source_keys,
                      const void *source_values, const int32_t *positions,
                      size_t count, size_t max_positions, int position,
                      int cache_rows, int kv_heads, int head_dim,
                      int cache_head_dim, int kv16) {
    if (!keys || !values || !source_keys || !source_values || !positions ||
        count > max_positions || position < 0 || cache_rows < 1 ||
        kv_heads < 1 || head_dim < 1 || cache_head_dim < 1 ||
        (size_t)kv_heads > SIZE_MAX / (size_t)head_dim ||
        max_positions > SIZE_MAX / ((size_t)kv_heads * (size_t)head_dim) / sizeof(float))
        return 0;
    const size_t width = (size_t)kv_heads * (size_t)head_dim;
    for (size_t j = 0; j < count; ++j) {
        int t = positions[j];
        if (t < 0 || t > position) return 0;
        for (int h = 0; h < kv_heads; ++h) {
            size_t src = ((size_t)h * (size_t)cache_rows + (size_t)(t % cache_rows)) * (size_t)cache_head_dim;
            size_t dst = j * width + (size_t)h * (size_t)head_dim;
            if (kv16) {
                kv16_unpack(keys + dst, (const uint16_t *)source_keys + src, head_dim);
                kv16_unpack(values + dst, (const uint16_t *)source_values + src, head_dim);
            } else {
                memcpy(keys + dst, (const float *)source_keys + src, (size_t)head_dim * sizeof(float));
                memcpy(values + dst, (const float *)source_values + src, (size_t)head_dim * sizeof(float));
            }
        }
    }
    memset(keys + count * width, 0, (max_positions - count) * width * sizeof(float));
    memset(values + count * width, 0, (max_positions - count) * width * sizeof(float));
    return 1;
}

static int kolibri1_route_error(char *error, size_t cap, const char *message) {
    if (error && cap) snprintf(error, cap, "%s", message);
    return 0;
}

int kolibri1_sparse_route(const Kolibri1RouteConfig *c, const float *query,
                          int rows, const int *query_positions,
                          int32_t **selected_positions, size_t **selected_counts,
                          size_t *selected_stride, char *error, size_t error_cap) {
    if (selected_positions) *selected_positions = NULL;
    if (selected_counts) *selected_counts = NULL;
    if (selected_stride) *selected_stride = 0;
    if (!c || !query || rows < 1 || !query_positions || !selected_positions ||
        !selected_counts || !selected_stride || !c->read_key || !c->rows ||
        !c->pool_positions || !c->pool_counts || !c->pool_ready || !c->pool_stride ||
        c->query_heads < 1 || c->kv_heads < 1 || c->query_heads % c->kv_heads ||
        c->head_dim < 1 || c->topk < 1 || c->block_size < 1 ||
        c->candidate_blocks < 1)
        return kolibri1_route_error(error, error_cap, "invalid sparse-routing configuration");

    const size_t block_size = (size_t)c->block_size;
    const size_t candidate_blocks = (size_t)c->candidate_blocks;
    if (candidate_blocks > SIZE_MAX / block_size)
        return kolibri1_route_error(error, error_cap, "candidate-pool dimensions overflow");
    const size_t block_limit = block_size * candidate_blocks;
    const size_t block_slots = c->rows / block_size + (c->rows % block_size != 0);
    const size_t route_cap = (size_t)c->topk < block_limit ? (size_t)c->topk : block_limit;
    if (route_cap > SIZE_MAX - 136)
        return kolibri1_route_error(error, error_cap, "sparse position stride overflows");
    const size_t list_stride = route_cap + 136;
    const size_t route_heads = (size_t)(c->query_heads / c->kv_heads);
    const size_t head_dim = (size_t)c->head_dim;
    if (c->pool_stride < candidate_blocks ||
        (size_t)rows > SIZE_MAX / list_stride / sizeof(int32_t) ||
        c->rows > SIZE_MAX / sizeof(float) ||
        route_heads > SIZE_MAX / head_dim / sizeof(float) ||
        block_slots > SIZE_MAX / sizeof(float) ||
        head_dim > SIZE_MAX / 2 / sizeof(float))
        return kolibri1_route_error(error, error_cap, "sparse-routing workspace dimensions overflow");

    int32_t *positions = malloc((size_t)rows * list_stride * sizeof(*positions));
    size_t *counts = calloc((size_t)rows, sizeof(*counts));
    uint8_t *eligible = calloc(c->rows, 1);
    float *scores = malloc(c->rows * sizeof(*scores));
    float *route_query = malloc(route_heads * head_dim * sizeof(*route_query));
    float *key = malloc(2 * head_dim * sizeof(*key));
    float *block_key = key ? key + head_dim : NULL;
    float *block_scores = malloc(block_slots * sizeof(*block_scores));
    uint8_t *block_eligible = calloc(block_slots, 1);
    const size_t choose_cap = candidate_blocks > (size_t)c->topk
        ? candidate_blocks : (size_t)c->topk;
    if (choose_cap > SIZE_MAX / sizeof(int32_t)) {
        free(positions); free(counts); free(eligible); free(scores);
        free(route_query); free(key); free(block_scores); free(block_eligible);
        return kolibri1_route_error(error, error_cap, "sparse top-k workspace overflows");
    }
    int32_t *chosen = malloc(choose_cap * sizeof(*chosen));
    if (!positions || !counts || !eligible || !scores || !route_query || !key ||
        !block_scores || !block_eligible || !chosen) {
        free(positions); free(counts); free(eligible); free(scores);
        free(route_query); free(key); free(block_scores); free(block_eligible); free(chosen);
        return kolibri1_route_error(error, error_cap, "out of memory preparing sparse routing");
    }

    for (int row = 0; row < rows; ++row) {
        const int position = query_positions[row];
        if (position < 0 || (size_t)position >= c->rows) {
            free(positions); free(counts); free(eligible); free(scores);
            free(route_query); free(key); free(block_scores); free(block_eligible); free(chosen);
            if (error && error_cap)
                snprintf(error, error_cap, "query position %d exceeds KV cache capacity %zu",
                         position, c->rows);
            return 0;
        }

        memcpy(route_query, query + (size_t)row * c->query_heads * head_dim,
               route_heads * head_dim * sizeof(*route_query));
        kolibri1_round_nvfp4(route_query, route_heads * head_dim);

        int32_t *pool = c->pool_positions + (size_t)row * c->pool_stride;
        size_t *pool_count = &c->pool_counts[row];
        if (c->is_indexer) {
            *pool_count = 0;
            if ((size_t)position + 1 > block_limit) {
                const size_t n_blocks = ((size_t)position + 1) / block_size;
                memset(block_eligible, 0, block_slots);
                for (size_t block = 0; block < n_blocks; ++block) {
                    block_eligible[block] = 1;
                    const size_t start = block * block_size;
                    memset(block_key, 0, head_dim * sizeof(*block_key));
                    for (size_t token = start; token < start + block_size; ++token) {
                        if (!c->read_key(c->read_key_context, row, (int)token, key,
                                         head_dim)) {
                            free(positions); free(counts); free(eligible); free(scores);
                            free(route_query); free(key); free(block_scores);
                            free(block_eligible); free(chosen);
                            return kolibri1_route_error(error, error_cap,
                                                        "could not read key for candidate block");
                        }
                        for (size_t d = 0; d < head_dim; ++d)
                            block_key[d] += key[d];
                    }
                    for (size_t d = 0; d < head_dim; ++d) block_key[d] /= (float)block_size;
                    kolibri1_round_nvfp4(block_key, head_dim);
                    block_scores[block] = kolibri1_route_score(
                        route_query, block_key, route_heads, head_dim);
                }
                const size_t n_chosen = kolibri1_select_topk(
                    block_scores, block_eligible, n_blocks, candidate_blocks, chosen);
                *pool_count = n_chosen;
                for (size_t j = 0; j < n_chosen; ++j) pool[j] = chosen[j];
            } else {
                *pool_count = SIZE_MAX;
            }
            c->pool_ready[row] = 1;
        } else if (!c->pool_ready[row]) {
            free(positions); free(counts); free(eligible); free(scores);
            free(route_query); free(key); free(block_scores); free(block_eligible); free(chosen);
            if (error && error_cap)
                snprintf(error, error_cap,
                         "layer %d reuses an indexer pool not built in this forward", c->layer);
            return 0;
        }

        kolibri1_candidate_mask(eligible, (size_t)position, block_size, pool, *pool_count);
        for (int token = 0; token <= position; ++token) {
            if (!eligible[token]) continue;
            memset(key, 0, head_dim * sizeof(*key));
            if (!c->read_key(c->read_key_context, row, token, key, head_dim)) {
                free(positions); free(counts); free(eligible); free(scores);
                free(route_query); free(key); free(block_scores); free(block_eligible); free(chosen);
                return kolibri1_route_error(error, error_cap, "could not read routing key");
            }
            scores[token] = kolibri1_route_score(route_query, key, route_heads, head_dim);
        }
        counts[row] = kolibri1_build_sparse_positions(
            scores, eligible, (size_t)position, (size_t)c->topk, chosen,
            positions + (size_t)row * list_stride);
    }

    free(eligible); free(scores); free(route_query); free(key);
    free(block_scores); free(block_eligible); free(chosen);
    *selected_positions = positions;
    *selected_counts = counts;
    *selected_stride = list_stride;
    if (error && error_cap) error[0] = '\0';
    return 1;
}
