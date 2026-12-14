#include "../kolibri1.h"
#include "../kv16.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    size_t rows;
} TestKv;

static void test_pack_workspace_and_rows(void) {
    enum { HEADS = 2, ROWS = 3, DIM = 16, CACHE_DIM = 20, MAX = 4 };
    float k[HEADS * ROWS * CACHE_DIM], v[HEADS * ROWS * CACHE_DIM];
    uint16_t k16[HEADS * ROWS * CACHE_DIM], v16[HEADS * ROWS * CACHE_DIM];
    const int32_t positions[] = {4, 2, 3};
    for (size_t i = 0; i < sizeof(k) / sizeof(*k); ++i) {
        k[i] = (float)i / 8.0f;
        v[i] = -(float)i / 16.0f;
        k16[i] = kv16_from(k[i]);
        v16[i] = kv16_from(v[i]);
    }
    Kolibri1PackWorkspace w = {0};
    assert(kolibri1_pack_reserve(&w, MAX * HEADS * DIM));
    float *original = w.keys;
    assert(kolibri1_pack_reserve(&w, HEADS * DIM) && w.keys == original);
    assert(!kolibri1_pack_reserve(&w, SIZE_MAX) && w.keys == original);
    for (int half = 0; half <= 1; ++half) {
        memset(w.keys, 0x7f, w.capacity * sizeof(float));
        memset(w.values, 0x7f, w.capacity * sizeof(float));
        assert(kolibri1_pack_row(w.keys, w.values, half ? (const void *)k16 : (const void *)k,
                                 half ? (const void *)v16 : (const void *)v,
                                 positions, 3, MAX, 4, ROWS, HEADS, DIM, CACHE_DIM, half));
        for (size_t j = 0; j < 3; ++j) for (int h = 0; h < HEADS; ++h) for (int d = 0; d < DIM; ++d) {
            size_t src = ((size_t)h * ROWS + (size_t)(positions[j] % ROWS)) * CACHE_DIM + (size_t)d;
            size_t dst = (j * HEADS + (size_t)h) * DIM + (size_t)d;
            assert(w.keys[dst] == (half ? kv16_to(k16[src]) : k[src]));
            assert(w.values[dst] == (half ? kv16_to(v16[src]) : v[src]));
        }
        for (size_t i = 3 * HEADS * DIM; i < MAX * HEADS * DIM; ++i)
            assert(w.keys[i] == 0.0f && w.values[i] == 0.0f);
    }
    assert(!kolibri1_pack_row(w.keys, w.values, k, v, positions, 3, MAX, 3,
                              ROWS, HEADS, DIM, CACHE_DIM, 0));
    assert(kolibri1_pack_reserve(&w, 2 * MAX * HEADS * DIM));
    kolibri1_pack_free(&w);
    assert(!w.keys && !w.values && !w.capacity);
}

static int test_read_key(void *context, int row, int position, float *key,
                         size_t head_dim) {
    const TestKv *kv = context;
    if ((size_t)row >= kv->rows || position < 0 || head_dim != 16) return 0;
    memset(key, 0, head_dim * sizeof(*key));
    if (position >= 8 && position < 12)
        key[0] = (float)(position - 6);
    else if (position >= 16 && position < 20)
        key[0] = (float)(position - 10);
    return 1;
}

static void test_sparse_route_builds_and_reuses_per_row_pools(void) {
    enum { ROWS = 2, CACHE = 256, POOL_STRIDE = 2, QUERY_SIZE = 16 };
    TestKv kv = {.rows = ROWS};
    int32_t pool_positions[ROWS * POOL_STRIDE] = {0};
    size_t pool_counts[ROWS] = {0};
    uint8_t pool_ready[ROWS] = {0};
    const int query_positions[ROWS] = {200, 199};
    float query[ROWS * QUERY_SIZE] = {0};
    query[0] = query[QUERY_SIZE] = 1.0f;
    Kolibri1RouteConfig config = {
        .rows = CACHE,
        .pool_stride = POOL_STRIDE,
        .query_heads = 1,
        .kv_heads = 1,
        .head_dim = QUERY_SIZE,
        .topk = 2,
        .block_size = 4,
        .candidate_blocks = POOL_STRIDE,
        .layer = 3,
        .is_indexer = 1,
        .pool_positions = pool_positions,
        .pool_counts = pool_counts,
        .pool_ready = pool_ready,
        .read_key = test_read_key,
        .read_key_context = &kv,
    };
    int32_t *positions = NULL;
    size_t *counts = NULL;
    size_t stride = 0;
    char error[128];

    assert(kolibri1_sparse_route(&config, query, ROWS, query_positions,
                                 &positions, &counts, &stride,
                                 error, sizeof(error)));
    assert(error[0] == '\0');
    assert(pool_ready[0] && pool_ready[1]);
    assert(pool_counts[0] == POOL_STRIDE && pool_counts[1] == POOL_STRIDE);
    assert(pool_positions[0] == 4 && pool_positions[1] == 2);
    assert(pool_positions[2] == 4 && pool_positions[3] == 2);
    for (int row = 0; row < ROWS; ++row) {
        const int expected_recent_start = query_positions[row] - 127;
        assert(counts[row] == 138);
        assert(positions[(size_t)row * stride] == 0);
        assert(positions[(size_t)row * stride + 8] == 18);
        assert(positions[(size_t)row * stride + 9] == 19);
        assert(positions[(size_t)row * stride + 10] == expected_recent_start);
        assert(positions[(size_t)row * stride + counts[row] - 1] == query_positions[row]);
    }
    free(positions);
    free(counts);

    config.is_indexer = 0;
    positions = NULL;
    counts = NULL;
    assert(kolibri1_sparse_route(&config, query, ROWS, query_positions,
                                 &positions, &counts, &stride,
                                 error, sizeof(error)));
    assert(counts[0] == 138 && counts[1] == 138);
    free(positions);
    free(counts);

    const int invalid_position[ROWS] = {CACHE, 199};
    assert(!kolibri1_sparse_route(&config, query, ROWS, invalid_position,
                                  &positions, &counts, &stride,
                                  error, sizeof(error)));
    assert(positions == NULL && counts == NULL && stride == 0);
    assert(strstr(error, "exceeds KV cache capacity") != NULL);
}

static void test_nvfp4_rounding(void) {
    float x[16] = {0};
    x[0] = 6.0f;
    x[1] = -6.0f;
    x[2] = 0.75f;
    x[3] = 1.25f;
    x[4] = 1.75f;
    x[5] = 2.5f;
    x[6] = 3.5f;
    x[7] = 5.0f;
    kolibri1_round_nvfp4(x, 16);
    assert(x[0] == 6.0f && x[1] == -6.0f);
    assert(x[2] == 1.0f && x[3] == 1.0f);
    assert(x[4] == 2.0f && x[5] == 2.0f);
    assert(x[6] == 4.0f && x[7] == 4.0f);

    for (int i = 0; i < 16; ++i) x[i] = 0.0f;
    kolibri1_round_nvfp4(x, 16);
    for (int i = 0; i < 16; ++i) assert(x[i] == 0.0f);

    float edge[17];
    for (int i = 0; i < 16; ++i) edge[i] = 6000.0f;
    edge[16] = -0.75f;
    kolibri1_round_nvfp4(edge, 17);
    assert(edge[0] == 2688.0f && edge[16] == -0.75f);
}

static void test_topk_is_stable_and_respects_candidates(void) {
    const float scores[] = {0.1f, 0.8f, 0.8f, 0.6f};
    const uint8_t eligible[] = {1, 0, 1, 1};
    int32_t selected[3] = {-1, -1, -1};
    const size_t n = kolibri1_select_topk(scores, eligible, 4, 3, selected);
    assert(n == 3);
    assert(selected[0] == 2 && selected[1] == 3 && selected[2] == 0);
}

static size_t reference_topk(const float *scores, const uint8_t *eligible,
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

static void check_topk(const float *scores, const uint8_t *eligible, size_t count, size_t k) {
    int32_t *expected = malloc((count + 1) * sizeof(*expected));
    int32_t *actual = malloc((count + 1) * sizeof(*actual));
    assert(expected && actual);
    size_t want = reference_topk(scores, eligible, count, k, expected);
    size_t got = kolibri1_select_topk(scores, eligible, count, k, actual);
    assert(got == want);
    assert(!memcmp(expected, actual, got * sizeof(*actual)));
    free(expected);
    free(actual);
}

static void test_topk_matches_reference(void) {
    enum { N = 720 };
    float scores[N];
    uint8_t eligible[N];
    const float special[] = {NAN, 1.0f, INFINITY, -INFINITY, -0.0f, 0.0f, NAN, 1.0f};
    const uint8_t special_mask[] = {0, 1, 1, 1, 1, 1, 0, 1};
    check_topk(special, NULL, 8, 8);
    check_topk(special, special_mask, 8, 6);
    uint32_t random = 0x5ad37u;
    for (int pass = 0; pass < 160; ++pass) {
        size_t count = (size_t)(pass * 43 % 130);
        for (size_t i = 0; i < count; ++i) {
            random = random * 1664525u + 1013904223u;
            scores[i] = (float)((int)(random % 13) - 6);
            eligible[i] = (random >> 8) % 4 != 0;
        }
        if (count > 5 && pass % 3 == 0) scores[5] = NAN;
        if (count > 10 && pass % 5 == 0) scores[10] = -INFINITY;
        if (count > 20 && pass % 7 == 0) scores[20] = INFINITY;
        check_topk(scores, pass % 2 ? eligible : NULL, count, (size_t)(pass * 17 % 150));
    }
    for (size_t i = 0; i < N; ++i) {
        scores[i] = (float)((i * 97) % 37);
        eligible[i] = i >= 8 && i < N - 128;
    }
    check_topk(scores, eligible, N, 512);
    check_topk(scores, eligible, N, N + 1);
    memset(eligible, 0, sizeof eligible);
    check_topk(scores, eligible, N, 512);
}

static void test_sparse_route_long_prompt_matches_reference(void) {
    enum { CAP = 8192, POS = 661, TOPK = 512 };
    TestKv kv = {.rows = 1};
    int32_t pool[32] = {0}, chosen[TOPK], expected[POS + 1];
    size_t pool_count = 0;
    uint8_t ready = 0, eligible[POS + 1] = {0};
    float query[16] = {1}, route_query[16], scores[POS + 1], key[16];
    const int position = POS;
    Kolibri1RouteConfig c = {
        .rows = CAP, .pool_stride = 32, .query_heads = 1, .kv_heads = 1,
        .head_dim = 16, .topk = TOPK, .block_size = 64, .candidate_blocks = 32,
        .is_indexer = 1, .pool_positions = pool, .pool_counts = &pool_count,
        .pool_ready = &ready, .read_key = test_read_key, .read_key_context = &kv,
    };
    int32_t *positions = NULL;
    size_t *counts = NULL, stride = 0;
    char error[128];
    assert(kolibri1_sparse_route(&c, query, 1, &position, &positions,
                                 &counts, &stride, error, sizeof error));
    assert(ready && pool_count == SIZE_MAX);
    memcpy(route_query, query, sizeof query);
    kolibri1_round_nvfp4(route_query, 16);
    kolibri1_candidate_mask(eligible, POS, 64, pool, pool_count);
    for (int p = 0; p <= POS; ++p) {
        if (!eligible[p]) continue;
        assert(test_read_key(&kv, 0, p, key, 16));
        scores[p] = kolibri1_route_score(route_query, key, 1, 16);
    }
    size_t n = reference_topk(scores, eligible, POS + 1, TOPK, chosen);
    for (size_t j = 0; j < n; ++j) eligible[chosen[j]] = 2;
    size_t expected_count = 0;
    for (int p = 0; p <= POS; ++p)
        if (eligible[p] == 2 || p < 8 || p >= POS - 127)
            expected[expected_count++] = p;
    assert(counts[0] == expected_count);
    assert(!memcmp(expected, positions, expected_count * sizeof(*expected)));
    free(positions);
    free(counts);
}

static void test_sparse_positions_keep_sink_recent_and_routed_keys(void) {
    float scores[160];
    uint8_t eligible[160] = {0};
    int32_t selected[4], positions[140];
    for (int i = 0; i < 160; ++i) scores[i] = (float)i;
    eligible[10] = eligible[20] = 1;
    const size_t n = kolibri1_build_sparse_positions(scores, eligible, 159, 2, selected, positions);
    assert(n == 138);
    assert(positions[0] == 0 && positions[7] == 7);
    assert(positions[8] == 10 && positions[9] == 20);
    assert(positions[10] == 32);
    assert(positions[n - 1] == 159);

    uint8_t early_eligible[16] = {0};
    float early_scores[16] = {0};
    int32_t early_selected[2], early_positions[16];
    const size_t early_n = kolibri1_build_sparse_positions(
        early_scores, early_eligible, 5, 2, early_selected, early_positions);
    assert(early_n == 6);
    for (int i = 0; i < 6; ++i) assert(early_positions[i] == i);
}

static void test_candidate_mask_clips_sink_recent_and_block_pool(void) {
    uint8_t all_candidates[256] = {0};
    kolibri1_candidate_mask(all_candidates, 200, 16, NULL, SIZE_MAX);
    for (int p = 0; p < 256; ++p)
        assert(all_candidates[p] == (p >= 8 && p <= 72));

    const int32_t pool[] = {0, 2, 4, 100};
    uint8_t pooled[256] = {0};
    kolibri1_candidate_mask(pooled, 200, 16, pool, 4);
    for (int p = 0; p < 256; ++p) {
        const int expected = (p >= 8 && p <= 15) ||
                             (p >= 32 && p <= 47) ||
                             (p >= 64 && p <= 72);
        assert(pooled[p] == expected);
    }

    kolibri1_candidate_mask(pooled, 127, 16, NULL, SIZE_MAX);
    for (int p = 0; p < 128; ++p) assert(pooled[p] == 0);
}

static void test_route_score_and_candidate_blocks(void) {
    const float queries[] = {1, 0, -1, 0};
    const float key[] = {1, 0};
    const float score = kolibri1_route_score(queries, key, 2, 2);
    assert(fabsf(score - 0.35355338f) < 1e-6f);

    const float block_scores[] = {0.1f, 0.9f, 0.4f, 0.7f, 0.2f};
    uint8_t eligible[10];
    assert(kolibri1_build_candidate_pool(block_scores, 10, 2, 2, eligible) == 2);
    const uint8_t expected[] = {0, 0, 1, 1, 0, 0, 1, 1, 0, 0};
    for (size_t i = 0; i < 10; ++i) assert(eligible[i] == expected[i]);
}

int main(void) {
    test_pack_workspace_and_rows();
    test_sparse_route_builds_and_reuses_per_row_pools();
    test_nvfp4_rounding();
    test_topk_is_stable_and_respects_candidates();
    test_topk_matches_reference();
    test_sparse_route_long_prompt_matches_reference();
    test_sparse_positions_keep_sink_recent_and_routed_keys();
    test_candidate_mask_clips_sink_recent_and_block_pool();
    test_route_score_and_candidate_blocks();
    puts("Kolibri-1 kernels: OK");
    return 0;
}
