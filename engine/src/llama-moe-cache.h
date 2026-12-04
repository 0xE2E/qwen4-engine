#pragma once

#include "ggml-backend.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

struct llama_model;
struct llm_graph_context;

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    // elastic: AMB_ELASTIC_COMPUTE banks asked (target context only), elastic_va: bytes of address space per device for
    // lent spans (0 in the --fit pass: the own slots are the same either way)
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share,
            bool elastic = false, size_t elastic_va = 0);
    ~llama_moe_cache();

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const;

    // AMB_MOE_PUBLISH=1 (default off): true if src is a slot map and publishing is on. The scheduler then skips its
    // synchronization before the copy callback: in a graph whose lookup has a published copy of the selected experts
    // (small batches), the callback waits only for that copy (mapped host memory) and orders all its GPU work on the
    // stream; otherwise it synchronizes the backend itself first
    bool publish_owns(const ggml_tensor * src) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // AMB_PF_RING_BORROW: the large-batch upload ring borrows byte ranges of the device banks (no memory of its own)
    // ring_plan (once, after allocation): places up to n_want ring slots of slot_size bytes in the banks, at the same slot
    // range of the banks of a group, and returns how many fit; ptrs: their device addresses in buf
    int32_t ring_plan(size_t slot_size, int32_t n_want, std::vector<void *> & ptrs, ggml_backend_buffer_t & buf);
    // ring_borrow (before each large-batch graph that uploads into the ring): the cache slots under the ring ranges are
    // emptied (host bookkeeping only, the next fills take them first); returns the number of experts evicted
    size_t ring_borrow();

    // AMB_ELASTIC_COMPUTE (default off): the banks lie on CUDA virtual memory and can borrow the mappings ("spans") of a
    // compute buffer as extra slots at their tails, see llama-moe-cache.cpp
    bool   elastic() const;             // elastic banks, allocated (not the --fit pass)
    size_t elastic_granularity() const; // chunk size of the elastic memory
    // the buffer type whose buffers can be lent: fully mapped elastic buffers in spans of span_bytes (nullptr if none)
    ggml_backend_buffer_type_t elastic_compute_buft(ggml_backend_buffer_type_t plain, size_t span_bytes) const;
    // the spans of buf whose head chunk is at or above first_chunk: their bytes (lendable), or lend them (synchronizes
    // the device, zero filled at the bank tails, their slots become active), returns the bytes lent
    size_t elastic_lendable(ggml_backend_buffer_t buf, size_t first_chunk) const;
    size_t elastic_lend(ggml_backend_buffer_t buf, size_t first_chunk);
    // AMB_ELASTIC_KV: lend the mappings of another elastic buffer of the device by their head chunks (any order; the
    // ones nothing has room for stay); zero_back: zero filled when taken back. Returns the bytes lent
    size_t elastic_lend_heads(ggml_backend_buffer_t buf, const std::vector<size_t> & heads, bool zero_back);
    // every lent span back to the buffer it came from: synchronizes the device, parks the slots on them (the experts in
    // them are dropped), maps them back zero filled; returns the experts dropped
    size_t elastic_take();
    size_t elastic_lent() const; // bytes lent now
    std::string elastic_describe() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
