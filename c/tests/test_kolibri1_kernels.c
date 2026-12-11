#include "../kolibri1.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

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
    test_nvfp4_rounding();
    test_topk_is_stable_and_respects_candidates();
    test_sparse_positions_keep_sink_recent_and_routed_keys();
    test_candidate_mask_clips_sink_recent_and_block_pool();
    test_route_score_and_candidate_blocks();
    puts("Kolibri-1 kernels: OK");
    return 0;
}
