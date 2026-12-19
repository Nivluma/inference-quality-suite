// Offline C++ boundary verification against physical snapshot of deepseek1214@9827709.
// Tests:
//   1. Prompt::bound == 1024 enforcement (accepts 1024 wide, rejects 1025 wide).
//   2. CompactKV analytical upper-bound estimates across 128..32768 (cross-checkable with Python).
//   3. First-ever 0-ULP parity test of Layer 20 -> Layer 24 level-1 candidate block pruning
//      at visible = 16384 (2048 blocks, no drop) vs visible = 16385 (2049 blocks, 1 block masked!),
//      comparing compact_kv=1 vs compact_kv=0 on the actual AttentionBase<MockBackend>::index() path.
//   4. Direct witness of sequential (nulls-first) vs official prefill (nulls-last) BF16 attention
//      divergence at pos < 128 when prompts > 1024 fall back to sequential step() in 9827709.

#include <prompt.hpp>
#include <attention.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ds1214;

namespace {

// Deterministic synthetic backend implementing linear() and values() for AttentionBase::index()
struct MockIndexBackend {
    static uint32_t hash32(uint32_t x) {
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return x;
    }
    static float unit_val(uint32_t seed) {
        return (float(hash32(seed) & 0xFFFFu) / 32768.0f) - 1.0f;
    }

    Vec linear(const string &name, const Vec &x, bool = false, int = 1, bool = false) {
        (void)x;
        if (name.find("wk") != string::npos) {
            Vec out(kIndexDim);
            for (int i = 0; i < kIndexDim; ++i) out[i] = bf(0.25f * unit_val(1000u + uint32_t(i)));
            return out;
        }
        if (name.find("wq_b") != string::npos) {
            Vec out(32 * kIndexDim);
            for (int i = 0; i < 32 * kIndexDim; ++i) {
                uint32_t tag = (name.find("layers.24.") != string::npos) ? 70000u : 20000u;
                out[i] = bf(0.35f * unit_val(tag + uint32_t(i)));
            }
            return out;
        }
        if (name.find("weights_proj") != string::npos) {
            Vec out(32);
            for (int i = 0; i < 32; ++i) out[i] = bf(1.0f + 0.5f * unit_val(5000u + uint32_t(i)));
            return out;
        }
        throw std::runtime_error("unexpected mock linear: " + name);
    }

    Vec values(const string &key) {
        if (key.find("k_norm.weight") != string::npos) return Vec(kIndexDim, 1.0f);
        throw std::runtime_error("unexpected mock values: " + key);
    }
};

struct MockAttention : AttentionBase<MockIndexBackend> {
    using AttentionBase<MockIndexBackend>::AttentionBase;
};

void test_prompt_bound_1024() {
    // Standard prefill: 1..128 OK, 129 rejected
    Prompt p128(128, true, true, "0");
    require(p128.n == 128 && p128.padded_width(0) == 128 && p128.padded_width(127) == 128, "p128");
    bool threw_129 = false;
    try {
        Prompt p129(129, true, true, "0");
        (void)p129;
    } catch (const std::runtime_error &) {
        threw_129 = true;
    }
    require(threw_129, "129 must fail when wide=0");

    // Wide prefill: 1024 OK, 1025 rejected
    Prompt p1024(1024, true, true, "1");
    require(p1024.n == 1024 && p1024.padded_width(127) == 128 && p1024.padded_width(128) == 0, "p1024");
    bool threw_1025 = false;
    try {
        Prompt p1025(1025, true, true, "1");
        (void)p1025;
    } catch (const std::runtime_error &) {
        threw_1025 = true;
    }
    require(threw_1025, "1025 must fail under Prompt::bound=1024");
    std::cout << "PASS test_prompt_bound_1024 (wide<=1024 ok, 1025 rejected)" << std::endl;
}

void test_compact_kv_estimates_128_32768() {
    const size_t lengths[] = {128, 129, 256, 512, 513, 1024, 1025, 2048, 4096, 8192, 16384, 16385, 32760, 32768};
    for (size_t L : lengths) {
        auto e = estimate_compact_kv_memory(L);
        require(e.total_upper_bound_bytes < kDefaultCompactKVBudgetBytes, "exceeds 1 GiB");
        std::cout << "COMPACT_EST seq=" << L
                  << " upper_bound_bytes=" << e.total_upper_bound_bytes
                  << " persistent_bytes=" << e.persistent_allocated_bytes
                  << " fp32_baseline_bytes=" << e.baseline_fp32_with_overhead_bytes
                  << std::endl;
    }
    std::cout << "PASS test_compact_kv_estimates_128_32768" << std::endl;
}

void test_layer20_to_layer24_block_pruning_16385() {
    // Populate layer 20 index key cache with 16,385 deterministic keys (2,049 blocks of 8 -> 1 block MUST be pruned!)
    // Compare compact_kv=false vs compact_kv=true bit-for-bit on layer 20 AND layer 24!
    MockAttention dense, compact;
    dense.compact_kv = false;
    compact.compact_kv = true;
    dense.source = 20;
    compact.source = 20;

    const int total_keys = 16385; // pos 0..16384 -> blocks = ceil(16385/8) = 2049 > 2048!
    for (int pos = 0; pos < total_keys - 1; ++pos) {
        Vec k(kIndexDim);
        // Make block 7 (keys 56..63) strongly negative across all dims so it is deterministically pruned!
        float amp = (pos / 8 == 7) ? -4.0f : (0.5f + 0.0001f * float(pos % 997));
        for (int i = 0; i < kIndexDim; ++i) {
            float v = bf(amp * (0.2f + 0.1f * MockIndexBackend::unit_val(uint32_t(pos * 131 + i))));
            k[i] = v;
        }
        rope(k, kIndexDim, pos, true);
        // Push into compact before qdq (push_compact quantizes internally) and into dense after qdq
        compact.state[20].keys.push_compact(k, compact.kv_budget, kMaxRatio1Entries);
        Vec kd = k;
        qdq(kd, Format::Index);
        dense.state[20].keys.push_dense(std::move(kd));
    }

    // Now run actual AttentionBase::index() at pos = 16384 for layer 20 (writes key 16384 and selects 2048/2049 blocks)
    Vec x(D, 0.1f), qr(1280, 0.1f), latent(HD, 0.2f);
    dense.index("layers.20.attn.indexer.", 20, total_keys - 1, x, qr, latent, 1);
    compact.index("layers.20.attn.indexer.", 20, total_keys - 1, x, qr, latent, 1);

    require(dense.candidates.size() == 2049 && compact.candidates.size() == 2049, "expected 2049 blocks");
    int dense_true = 0, compact_true = 0;
    int pruned_block = -1;
    for (size_t b = 0; b < dense.candidates.size(); ++b) {
        require(dense.candidates[b] == compact.candidates[b], "layer 20 candidate mask mismatch");
        if (dense.candidates[b]) ++dense_true;
        else pruned_block = int(b);
        if (compact.candidates[b]) ++compact_true;
    }
    require(dense_true == 2048 && compact_true == 2048, "expected exactly 2048 kept blocks");
    require(dense.candidates.back() && compact.candidates.back(), "last partial block must stay pinned");
    require(dense.selected == compact.selected && dense.selected.size() == 512, "layer 20 selected mismatch");

    // Now run layer 24 (layer > 20: exercises `!candidates.at(j / 8)` early skip in AttentionBase::index()!)
    Vec empty_latent;
    dense.index("layers.24.attn.indexer.", 24, total_keys - 1, x, qr, empty_latent, 1);
    compact.index("layers.24.attn.indexer.", 24, total_keys - 1, x, qr, empty_latent, 1);
    require(dense.selected == compact.selected && dense.selected.size() == 512, "layer 24 selected mismatch");
    // Verify no selected key in layer 24 came from the pruned block
    for (int j : compact.selected) {
        require(j / 8 != pruned_block, "layer 24 selected a key from pruned candidate block");
    }

    auto stats = compact.compact_kv_stats();
    require(stats.key_entries == 16385, "expected 16385 compact index keys");
    std::cout << "PASS test_layer20_to_layer24_block_pruning_16385 (blocks=2049 kept=2048 pruned_block="
              << pruned_block << " compact==dense 0-ULP, key_alloc_B=" << stats.keys_allocated_bytes << ")"
              << std::endl;
}

void test_sequential_vs_official_tile_divergence_witness() {
    // At pos = 5 (< 128), official prefill places valid keys [0..5] in tile 0 (slots 0..5, then 122 nulls).
    // Sequential step() (forced when prompt_len > 1024 in 9827709!) places 122 nulls FIRST (slots 0..121)
    // and valid keys [0..5] in tile 1 (slots 122..127), PLUS compressed keys shift from tile 2 to tile 2!
    // Even with a single extra compressed key spanning the tile boundary, BF16 exp rescaling differs!
    Vec q(64 * HD, 0.0f);
    Vec sink(64, -5.0f);
    vector<Vec> pool(70, Vec(HD, 0.0f));
    for (int i = 0; i < 64 * HD; ++i) q[i] = bf(0.6f * MockIndexBackend::unit_val(9000u + uint32_t(i)));
    for (int k = 0; k < 70; ++k) {
        for (int i = 0; i < HD; ++i) {
            pool[k][i] = bf((k == 65 ? 2.5f : 0.4f) * MockIndexBackend::unit_val(30000u + uint32_t(k * 521 + i)));
        }
    }

    // Official prefill layout at pos = 5, prompt_width = 128: [k0..k5, 122 nulls, comp0..comp2]
    // Sequential step layout at pos = 5, prompt_width = 0:   [122 nulls, k0..k5, comp0..comp2]
    // Notice in official layout k0..k5 are in tile 0 (slots 0..5) and comp0..comp2 are in tile 2 (slots 128..130);
    // in sequential layout k0..k5 are in tile 1 (slots 122..127) — different tile max/rescale sequence when
    // one of k0..k5 exceeds earlier max or vs comp keys!
    // Make k5 sit at pos 65 (>64) vs pos 127: use pos=65 so official puts k0..k63 in tile 0 and k64..k65 in tile 1,
    // while sequential puts 62 nulls + k0..k1 in tile 0 and k2..k65 in tile 1!
    const int pos = 65;
    vector<const float *> off_ptrs, seq_ptrs;
    for (int i = 0; i < 128; ++i) off_ptrs.push_back(i <= pos ? pool[i].data() : nullptr);
    for (int i = 1; i <= 128; ++i) {
        int slot = (pos + i) % 128;
        seq_ptrs.push_back(slot <= pos ? pool[slot].data() : nullptr);
    }
    Vec y_off = AttentionBase<MockIndexBackend>::attend_raw(q, off_ptrs, sink);
    Vec y_seq = AttentionBase<MockIndexBackend>::attend_raw(q, seq_ptrs, sink);
    int diffs = 0;
    for (size_t i = 0; i < y_off.size(); ++i) {
        uint32_t a, b;
        std::memcpy(&a, &y_off[i], 4);
        std::memcpy(&b, &y_seq[i], 4);
        if (a != b) ++diffs;
    }
    require(diffs > 0, "expected BF16 tile-boundary divergence between official prefill and sequential step");
    std::cout << "PASS test_sequential_vs_official_tile_divergence_witness (pos=65 bf16_diffs="
              << diffs << " of " << y_off.size() << ")" << std::endl;
}

} // namespace

int main() {
    test_prompt_bound_1024();
    test_compact_kv_estimates_128_32768();
    test_layer20_to_layer24_block_pruning_16385();
    test_sequential_vs_official_tile_divergence_witness();
    std::cout << "ALL C++ ENGINE BOUNDARY TESTS PASSED" << std::endl;
    return 0;
}
