#include "../kolibri1.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    size_t rows;
} TestKv;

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
    test_sparse_route_builds_and_reuses_per_row_pools();
    test_nvfp4_rounding();
    test_topk_is_stable_and_respects_candidates();
    test_sparse_positions_keep_sink_recent_and_routed_keys();
    test_candidate_mask_clips_sink_recent_and_block_pool();
    test_route_score_and_candidate_blocks();
    puts("Kolibri-1 kernels: OK");
    return 0;
}
