#include "llama-moe-cache.h"

#include "llama-ext.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    // AMB_ELASTIC_COMPUTE: only the slots [0, n_active) exist (their bank memory is mapped); the slots [n_active, n_slots)
    // are parked: in no list, holding no expert, never a victim. n_active == n_slots otherwise
    int32_t n_active = 0;
    std::vector<uint8_t> parked; // [n_slots]

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots, int32_t n_active_init = -1) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        this->n_active = n_active_init < 0 ? n_slots : std::min(n_active_init, n_slots);
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        parked.assign(n_slots, 0);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s]   = s < n_active ? s - 1 : -1;
            next[s]   = s + 1 < n_active ? s + 1 : -1;
            parked[s] = s >= n_active;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = n_active > 0 ? 0 : -1;
        tail[0] = n_active - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // AMB_ELASTIC_COMPUTE: set the active slots to [0, n): the slots that go are emptied (their expert is no longer
    // cached) and leave the lists, the slots that come (empty, their memory just mapped) go to the least recently used
    // end of list 0. Returns the number of experts dropped
    size_t set_active(int32_t n) {
        GGML_ASSERT(n >= 0 && n <= n_slots);
        size_t dropped = 0;
        for (int32_t s = n; s < n_active; ++s) {
            dropped += park(s) ? 1 : 0; // empties it and puts it at the head of list 0, unlinked below
            head[0] = next[s];
            if (head[0] >= 0) {
                prev[head[0]] = -1;
            } else {
                tail[0] = -1;
            }
            next[s]   = -1;
            parked[s] = 1;
        }
        for (int32_t s = n_active; s < n; ++s) {
            GGML_ASSERT(parked[s] && key_of[s] < 0);
            parked[s] = 0;
            prev[s]   = -1;
            next[s]   = head[0];
            if (head[0] >= 0) {
                prev[head[0]] = s;
            } else {
                tail[0] = s;
            }
            head[0]    = s;
            list_of[s] = 0;
        }
        n_active = n;
        return dropped;
    }

    // AMB_PF_RING_BORROW: empty slot s (its expert is no longer cached) and put it at the least recently used end of
    // list 0, so that the next fills take it first; returns true if it held an expert
    bool park(int32_t s) {
        GGML_ASSERT(!parked[s]);
        bool had = false;
        if (key_of[s] >= 0) {
            slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            key_of[s] = -1;
            n_filled--;
            had = true;
        }
        const int from = list_of[s];
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }
        prev[s] = -1;
        next[s] = head[0];
        if (head[0] >= 0) {
            prev[head[0]] = s;
        } else {
            tail[0] = s;
        }
        head[0]    = s;
        list_of[s] = 0;
        return had;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    // tick: advance the clock of layer il, false for the later visits of a looped layer in the same ubatch
    template <typename F>
    bool plan(int32_t il, bool tick, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_active) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        if (tick) {
            clock[il] += n_tokens;
        }
        return true;
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// the weight whose data t reads: t itself, or the weight it views whole (a later visit of a looped layer can hold such a view)
static const ggml_tensor * llama_moe_cache_weight_of(const ggml_tensor * t) {
    while (t->view_src != nullptr && t->view_offs == 0 && t->view_src->type == t->type &&
            ggml_are_same_shape(t, t->view_src) && ggml_are_same_stride(t, t->view_src)) {
        t = t->view_src;
    }
    return t;
}

// LLAMA_MOE_CACHE_DEDUPE=0: the layers that read the same expert weights (looped layers) get one cache entry each
static bool llama_moe_cache_dedupe() {
    const char * env = getenv("LLAMA_MOE_CACHE_DEDUPE");
    return env == nullptr || strcmp(env, "0") != 0;
}

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches, the experts shared by several layers counted once
        bool   shared     = false; // some of its layers read the experts of another layer
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_owners = 0;             // layers with their own experts, the others read the experts of an earlier layer
        int32_t n_slots = 0;
        int32_t n_base  = 0;              // own slots: n_slots, or with elastic banks the slots of the cache's own memory
                                          // (n_slots is then the capacity with lent spans, lru.n_active the slots mapped now)
        moe_cache_lru lru;

        // AMB_ELASTIC_COMPUTE: bank b has the chunks [off/gran, off/gran + m) of its range mapped, the rest of the range
        // (up to m_cap chunks) unmapped; [0, m_base) is the cache's own memory, [m_base, m) lent spans
        struct ebank {
            size_t nb2 = 0, off = 0, m_base = 0, m_cap = 0, m = 0;
        };
        std::vector<ebank> eb;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        int32_t owner = -1;                 // the layer whose cache entry it reads: itself, or the first layer with the same experts
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch

    // AMB_MOE_BATCH_COPY=1 (ported from the AMB engine, Q-Next C8): the expert miss fills of a layer go out in one
    // cudaMemcpyBatchAsync instead of one copy per run of consecutive experts; same bytes, same destinations, same stream
    struct bc_item {
        ggml_tensor * bank;
        const void *  src;
        size_t        offset;
        size_t        size;
    };
    typedef bool (*batch_fn_t)(ggml_backend_t, void **, const void **, const size_t *, size_t);
    bool        batch_copy     = [] { const char * v = getenv("AMB_MOE_BATCH_COPY"); return v != nullptr && strcmp(v, "1") == 0; }();
    batch_fn_t  batch_fn       = nullptr;
    bool        batch_resolved = false;
    std::vector<bc_item>      bc_items;
    std::vector<void *>       bc_dsts;
    std::vector<const void *> bc_srcs;
    std::vector<size_t>       bc_sizes;
    size_t bc_calls = 0, bc_copies = 0, bc_bytes_total = 0, bc_fallbacks = 0;
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;

    // AMB_MOE_PUBLISH: per layer, room for 8 tokens x n_used ids in mapped pinned host memory, written by a copy node of
    // the graph and read by the copy callback; -1 marks an entry not written yet
    bool pub_on = [] { const char * v = getenv("AMB_MOE_PUBLISH"); return v != nullptr && strcmp(v, "1") == 0; }();
    ggml_backend_buffer_ptr pub_buf;
    ggml_context_ptr        pub_ctx;
    int32_t *               pub_host = nullptr;
    int64_t                 pub_stride = 0;          // ints per layer
    std::vector<ggml_tensor *> pub_tensor;           // [n_layer]
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, int64_t>> pub_map; // lookup node -> (layer, ids published)
    uint64_t pub_waits = 0, pub_fallbacks = 0;
    double   pub_spin_us = 0.0;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding

    bool pinned_maps = [] { const char * v = getenv("AMB_MOE_PINNED_MAPS"); return v != nullptr && strcmp(v, "1") == 0; }();

    // AMB_PF_RING_BORROW: slots [0, s_end) of group ig lie under the ring ranges
    struct ring_part {
        int32_t ig;
        int32_t s_end;
    };
    std::vector<ring_part> ring_parts;

    int32_t ring_plan(size_t slot_size, int32_t n_want, std::vector<void *> & ptrs, ggml_backend_buffer_t & buf) {
        ptrs.clear();
        ring_parts.clear();
        buf = nullptr;
        // groups with the most slots first; only the device of the first one (the ring has one device)
        std::vector<int32_t> order;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            if (groups[ig].n_slots > 0 && !groups[ig].banks.empty() && groups[ig].banks[0]->data != nullptr) {
                order.push_back((int32_t) ig);
            }
        }
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return groups[a].n_base > groups[b].n_base; });
        if (order.empty() || !devices[groups[order[0]].id].buf) {
            return 0;
        }
        const int32_t id = groups[order[0]].id;
        for (int32_t ig : order) {
            const group & g = groups[ig];
            if (g.id != id || (int32_t) ptrs.size() >= n_want) {
                continue;
            }
            // ring slots go to the bank where the next one ends at the lowest slot index: the banks of a group share
            // their slot indices, so the evicted range is the largest end over the banks, not their sum
            std::vector<size_t> off(g.banks.size(), 0);
            int32_t extent = 0;
            while ((int32_t) ptrs.size() < n_want) {
                int32_t best = -1;
                int64_t best_end = INT64_MAX;
                for (size_t b = 0; b < g.banks.size(); ++b) {
                    const size_t nb2 = g.banks[b]->nb[2];
                    const size_t end = off[b] + slot_size;
                    // only the own slots: never the zero slots and the extra slot after them, nor (AMB_ELASTIC_COMPUTE)
                    // a slot on lent memory, so the ring is always mapped and never meets a parked slot
                    if (end > (size_t) g.n_base*nb2) {
                        continue;
                    }
                    const int64_t end_slot = (int64_t) ((end + nb2 - 1)/nb2);
                    if (end_slot < best_end) {
                        best     = (int32_t) b;
                        best_end = end_slot;
                    }
                }
                if (best < 0) {
                    break;
                }
                ptrs.push_back((char *) g.banks[best]->data + off[best]);
                off[best] += slot_size;
                extent = std::max(extent, (int32_t) best_end);
            }
            if (extent > 0) {
                ring_parts.push_back({ ig, extent });
            }
        }
        buf = devices[id].buf.get();
        return (int32_t) ptrs.size();
    }

    // the host slot maps are edited here without a synchronization (copy() synchronizes before it edits them): safe
    // because their buffer is pageable host memory (ggml_backend_cpu_buffer_type), so a pending async upload of a map
    // has already staged it; if that buffer ever becomes pinned, synchronize the backend before this call
    size_t ring_borrow() {
        if (pinned_maps && !ring_parts.empty()) {
            // the maps are read by zero-copy kernels at execution time: no upload of a map may still be pending
            ggml_backend_synchronize(devices[groups[ring_parts[0].ig].id].backend);
        }
        size_t n = 0;
        for (const ring_part & p : ring_parts) {
            group & g = groups[p.ig];
            for (int32_t s = 0; s < p.s_end; ++s) {
                n += g.lru.park(s) ? 1 : 0;
            }
        }
        return n;
    }
    int32_t  n_zero    = 0; // zero slots per group

    //
    // AMB_ELASTIC_COMPUTE (default off): elastic banks
    //
    // Invariants (one device): the banks lie in one reserved address range, each bank at a fixed offset with room for its
    // capacity, so bank (and view) data pointers never change. Bank b of group g has its chunks [off, off + m) mapped:
    // m_base own chunks (allocated at load, never moved) and lent spans of a compute buffer above them. lru.n_active =
    // the slots whose memory, plus the over-read slot after them (MMQ reads past the last expert), is mapped in every bank
    // of the group (el_active), never below n_base. A slot is parked (emptied, its slot-map entry cleared) on an idle
    // device before its memory is unmapped, and activated only after its memory is mapped and zero filled. The graphs
    // decide whether to read the cache with n_base (get_slot_map), so a graph never depends on what is lent.
    //
    struct {
        size_t (*granularity)(ggml_backend_buffer_type_t) = nullptr;
        ggml_backend_buffer_type_t (*span_buft)(ggml_backend_buffer_type_t, size_t) = nullptr;
        ggml_backend_buffer_t (*reserve)(ggml_backend_buffer_type_t, size_t) = nullptr;
        size_t (*n_chunks)(ggml_backend_buffer_t) = nullptr;
        size_t (*span_of)(ggml_backend_buffer_t, size_t) = nullptr;
        void   (*sync)(ggml_backend_buffer_t) = nullptr;
        bool   (*map_new)(ggml_backend_buffer_t, const size_t *, size_t) = nullptr;
        bool   (*move_spans)(ggml_backend_buffer_t, const size_t *, ggml_backend_buffer_t, const size_t *, size_t, bool, size_t *) = nullptr;
        bool   (*memset2d)(ggml_backend_buffer_t, void *, size_t, int, size_t, size_t) = nullptr; // AMB_ELASTIC_POISON only
    } el_fns;
    bool   el      = false; // elastic banks (decided from the environment and the configuration only)
    bool   el_live = false; // and allocated (not the --fit pass)
    size_t el_gran = 0;
    bool   el_check  = false; // AMB_ELASTIC_CHECK=1: slot-map checks after every plan, lend and take (aborts on a violation)
    bool   el_poison = false; // AMB_ELASTIC_POISON=1: slots activated by lending are filled with 0xFF (their first 512 bytes zero)
    static constexpr size_t el_poison_head = 512; // the MMQ over-read into the next slot head reads zeros as before

    struct el_span {
        size_t  head;  // first chunk in src
        size_t  start; // first chunk in the bank range
        size_t  k;     // chunks
        int32_t ig, ib;
        ggml_backend_buffer_t src; // the buffer it belongs to (the compute buffer, or an AMB_ELASTIC_KV buffer)
        bool    zero_back;         // zero filled when it goes back (KV cells read under the mask must be finite)
    };
    std::vector<el_span>  el_spans; // lent, in lending order

    bool el_lent_from(ggml_backend_buffer_t src) const {
        for (const el_span & s : el_spans) {
            if (s.src == src) {
                return true;
            }
        }
        return false;
    }
    uint64_t el_dropped = 0, el_n_lend = 0, el_n_take = 0, el_checks = 0, el_poisoned = 0;

    int32_t el_active(const group & g) const {
        int64_t s = g.n_slots;
        for (const auto & b : g.eb) {
            s = std::min<int64_t>(s, (int64_t) (b.m*el_gran/b.nb2) - 1);
        }
        GGML_ASSERT(s >= g.n_base);
        return (int32_t) s;
    }

    static size_t el_lent_chunks(const group & g) {
        size_t res = 0;
        for (const auto & b : g.eb) {
            res += b.m - b.m_base;
        }
        return res;
    }

    // AMB_ELASTIC_CHECK=1: every slot-map entry of the group points to an active, unparked slot holding that expert,
    // parked slots hold nothing, and the active slots are backed by mapped memory
    void el_verify(const group & g, const char * what) {
        if (!el_check || !el_live || g.n_slots == 0) {
            return;
        }
        const moe_cache_lru & lru = g.lru;
        if (lru.n_active > el_active(g) || lru.n_active < g.n_base) {
            GGML_ABORT("amb_elastic: check (%s): %d active slots, %d backed, %d own", what, lru.n_active, el_active(g), g.n_base);
        }
        for (int32_t s = 0; s < lru.n_slots; ++s) {
            if ((s >= lru.n_active) != (lru.parked[s] != 0) || (lru.parked[s] && lru.key_of[s] >= 0)) {
                GGML_ABORT("amb_elastic: check (%s): slot %d parked=%d key=%d with %d active", what, s, (int) lru.parked[s], lru.key_of[s], lru.n_active);
            }
        }
        for (int32_t il : g.layers) {
            const int32_t * map = lru.slot_map[il];
            if (map == nullptr) {
                continue; // a layer that shares the slots of its owner
            }
            for (int32_t e = 0; e < lru.n_expert; ++e) {
                const int32_t s = map[e];
                if (s < lru.n_slots && (s >= lru.n_active || lru.parked[s] || lru.key_of[s] != lru.make_key(il, e))) {
                    GGML_ABORT("amb_elastic: check (%s): layer %d expert %d maps to slot %d (active %d, parked %d, key %d)",
                        what, il, e, s, lru.n_active, (int) lru.parked[s], lru.key_of[s]);
                }
            }
        }
        el_checks++;
    }

    // the device buffer: one reserved range for all banks at their capacity; the own chunks get their own memory
    void el_alloc(device & d) {
        size_t va = 0;
        std::vector<size_t> own;
        for (const group & g : groups) {
            for (const auto & b : g.eb) {
                va = std::max(va, b.off + b.m_cap*el_gran);
                for (size_t c = 0; c < b.m_base; ++c) {
                    own.push_back(b.off/el_gran + c);
                }
            }
        }
        d.buf.reset(el_fns.reserve(d.buft, va));
        if (!d.buf || !el_fns.map_new(d.buf.get(), own.data(), own.size())) {
            throw std::runtime_error("failed to allocate the MoE cache (AMB_ELASTIC_COMPUTE)");
        }
        // placed as a compute buffer: the CUDA init_tensor then does not zero the tail row pad of a quantized bank, which
        // lies in the unmapped part of its range (never read: reads past the last active slot land in the over-read slot)
        ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        char * base = (char *) ggml_backend_buffer_get_base(d.buf.get());
        for (const group & g : groups) {
            for (size_t ip = 0; ip < g.eb.size(); ++ip) {
                GGML_ASSERT(ggml_backend_buffer_get_alloc_size(d.buf.get(), g.banks[ip]) <= g.eb[ip].m_cap*el_gran);
                if (ggml_backend_tensor_alloc(d.buf.get(), g.banks[ip], base + g.eb[ip].off) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("failed to place a MoE cache bank (AMB_ELASTIC_COMPUTE)");
                }
            }
        }
        for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
            if (t->view_src != nullptr && t->buffer == nullptr && ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("failed to init a MoE cache view (AMB_ELASTIC_COMPUTE)");
            }
        }
        d.buf_size = own.size()*el_gran;
    }

    // the heads of the spans of src at or above chunk `first`, from the top down: if the banks take only part, what
    // stays mapped is contiguous with the region below `first`
    std::vector<size_t> el_heads(ggml_backend_buffer_t src, size_t first) const {
        std::vector<size_t> heads;
        const size_t n = el_fns.n_chunks(src);
        for (size_t c = 0; c < n; ) {
            const size_t k = el_fns.span_of(src, c);
            GGML_ASSERT(k > 0 && "amb_elastic: the compute buffer is not fully mapped while nothing is lent");
            if (c >= first) {
                heads.push_back(c);
            }
            c += k;
        }
        std::reverse(heads.begin(), heads.end());
        return heads;
    }

    size_t el_lendable(ggml_backend_buffer_t src, size_t first) const {
        if (!el_live || el_lent_from(src) || el_fns.n_chunks(src) == 0) {
            return 0;
        }
        size_t res = 0;
        for (size_t h : el_heads(src, first)) {
            res += el_fns.span_of(src, h);
        }
        return res*el_gran;
    }

    // after spans arrived (zero filled): the slots they complete become active (AMB_ELASTIC_POISON: filled with 0xFF
    // except their first el_poison_head bytes, so a read of a lent slot nothing filled shows up as NaN)
    void el_activate() {
        for (group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            const int32_t a = g.lru.n_active;
            g.lru.set_active(el_active(g));
            const int32_t b = g.lru.n_active;
            if (el_poison && b > a) {
                for (ggml_tensor * bank : g.banks) {
                    const size_t nb2 = bank->nb[2];
                    char * p = (char *) bank->data + (size_t) a*nb2;
                    const size_t n = (size_t) (b - a);
                    if (!el_fns.memset2d(devices[0].buf.get(), p, n*nb2, 0xFF, n*nb2, 1) ||
                        !el_fns.memset2d(devices[0].buf.get(), p, nb2, 0, std::min(el_poison_head, nb2), n)) {
                        GGML_ABORT("amb_elastic: AMB_ELASTIC_POISON: memset of lent slots failed");
                    }
                }
                el_poisoned += (uint64_t) (b - a);
            }
            el_verify(g, "lend");
        }
    }

    // spans onto the bank tails: each to the group that borrowed least for the size of its experts (among those with a
    // bank that has room for it), in it to the bank that limits its slots; stops at the first span nothing has room for
    size_t el_lend(ggml_backend_buffer_t src, size_t first) {
        if (!el_live || el_lent_from(src) || el_fns.n_chunks(src) == 0) {
            return 0;
        }
        return el_lend_heads(src, el_heads(src, first), false);
    }

    // the mappings of src whose heads are given, in this order, onto the bank tails (see el_lend)
    size_t el_lend_heads(ggml_backend_buffer_t src, const std::vector<size_t> & heads, bool zero_back) {
        if (!el_live || heads.empty()) {
            return 0;
        }
        std::vector<size_t> src_heads;
        std::vector<size_t> dst;
        size_t chunks = 0;
        for (size_t h : heads) {
            const size_t k = el_fns.span_of(src, h);
            int32_t gi = -1;
            double  gs = 0.0;
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                const group & g = groups[ig];
                if (g.n_slots == 0) {
                    continue;
                }
                bool room = false;
                for (const auto & b : g.eb) {
                    room = room || b.m + k <= b.m_cap;
                }
                const double s = (double) el_lent_chunks(g)/g.host_bytes;
                if (room && (gi < 0 || s < gs)) {
                    gi = (int32_t) ig;
                    gs = s;
                }
            }
            if (gi < 0) {
                break;
            }
            group & g = groups[gi];
            int32_t bi = -1;
            for (size_t ib = 0; ib < g.eb.size(); ++ib) {
                const auto & b = g.eb[ib];
                if (b.m + k <= b.m_cap && (bi < 0 || b.m*el_gran/b.nb2 < g.eb[bi].m*el_gran/g.eb[bi].nb2)) {
                    bi = (int32_t) ib;
                }
            }
            auto & b = g.eb[bi];
            const size_t start = b.off/el_gran + b.m;
            b.m += k;
            el_spans.push_back({ h, start, k, gi, bi, src, zero_back });
            src_heads.push_back(h);
            dst.push_back(start);
            chunks += k;
        }
        if (dst.empty()) {
            return 0;
        }
        // synchronizes the device first: the last graphs may still use the compute buffer region
        if (!el_fns.move_spans(src, src_heads.data(), devices[0].buf.get(), dst.data(), dst.size(), true, nullptr)) {
            GGML_ABORT("amb_elastic: moving %zu spans into the MoE cache failed (driver error)", dst.size());
        }
        el_n_lend++;
        el_activate();
        return chunks*el_gran;
    }

    size_t el_take() {
        if (el_spans.empty()) {
            return 0;
        }
        // the kernels of the last graph may still read the banks and its miss uploads write them, and with
        // AMB_MOE_PINNED_MAPS kernels read the host slot maps: slots and maps change only on an idle device
        el_fns.sync(devices[0].buf.get());
        for (auto it = el_spans.rbegin(); it != el_spans.rend(); ++it) {
            auto & b = groups[it->ig].eb[it->ib];
            GGML_ASSERT(it->start + it->k == b.off/el_gran + b.m && "amb_elastic: a lent span is not at the top of its bank");
            b.m -= it->k;
        }
        // park the slots on these spans before they are unmapped (host only, the device is idle)
        size_t dropped = 0;
        for (group & g : groups) {
            if (g.n_slots > 0) {
                dropped += g.lru.set_active(el_active(g));
                el_verify(g, "take");
            }
        }
        // per source buffer; no zero fill for the compute buffer (its tensors are written before they are read), zero fill
        // for KV buffers (cells past the ones in use are read under the mask and must hold finite values)
        while (!el_spans.empty()) {
            ggml_backend_buffer_t src = el_spans.front().src;
            const bool zero = el_spans.front().zero_back;
            std::vector<size_t> starts;
            std::vector<size_t> heads;
            std::vector<el_span> rest;
            for (const el_span & sp : el_spans) {
                if (sp.src == src) {
                    starts.push_back(sp.start);
                    heads.push_back(sp.head);
                } else {
                    rest.push_back(sp);
                }
            }
            if (!el_fns.move_spans(devices[0].buf.get(), starts.data(), src, heads.data(), heads.size(), zero, nullptr)) {
                GGML_ABORT("amb_elastic: moving %zu spans out of the MoE cache failed (driver error)", heads.size());
            }
            el_spans.swap(rest);
        }
        el_dropped += dropped;
        el_n_take++;
        return dropped;
    }

    size_t el_lent_bytes() const {
        size_t res = 0;
        for (const el_span & s : el_spans) {
            res += s.k*el_gran;
        }
        return res;
    }

    std::string el_describe() const {
        std::string res = "slots=";
        for (const group & g : groups) {
            if (g.n_slots > 0) {
                res += (res.size() > 6 ? "," : "") + std::to_string(g.n_base) + "+" + std::to_string(g.lru.n_active - g.n_base);
            }
        }
        char buf[192];
        snprintf(buf, sizeof(buf), " lent=%.1f MiB (%zu spans) lends=%llu takes=%llu dropped=%llu",
            el_lent_bytes()/1024.0/1024.0, el_spans.size(), (unsigned long long) el_n_lend, (unsigned long long) el_n_take,
            (unsigned long long) el_dropped);
        return res + buf;
    }

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share,
            bool elastic, size_t elastic_va) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        const bool dedupe = llama_moe_cache_dedupe();

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            // a layer that reads the same expert weights as an earlier layer of the group (a looped layer) shares its slots:
            // one cache entry and one upload per expert, its experts are counted once in the host bytes and the budget split
            int32_t owner = (int32_t) il;
            for (size_t j = 0; dedupe && j < it->layers.size() && owner == (int32_t) il; ++j) {
                const int32_t jl = it->layers[j];
                if (layers[jl].owner != jl) {
                    continue;
                }
                const auto ref = llama_moe_cache_layer_experts(model.layers[jl]);
                bool same = true;
                for (size_t ip = 0; ip < experts.size() && same; ++ip) {
                    same = llama_moe_cache_weight_of(experts[ip]) == llama_moe_cache_weight_of(ref[ip]);
                }
                if (same) {
                    owner = jl;
                }
            }
            layers[il].owner = owner;
            it->layers.push_back(il);
            if (owner == (int32_t) il) {
                it->n_owners++;
                it->n_scalar += n_scalar;
                for (size_t ip = 0; ip < experts.size(); ++ip) {
                    const size_t bytes = ggml_nbytes(experts[ip]) + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                    it->host_bytes         += bytes;
                    devices[id].host_bytes += bytes;
                }
            } else {
                devices[id].shared = true;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        // AMB_ELASTIC_COMPUTE: elastic banks, decided from the environment and the configuration only, so that the --fit
        // pass (no_alloc) sizes the same own slots (with whole chunks per bank: at most one chunk per bank less)
        if (elastic) {
            const char * why = nullptr;
            int n_dev_host = 0;
            for (const device & d : devices) {
                n_dev_host += d.host_bytes > 0 ? 1 : 0;
            }
            if (cpu_share > 0.0f) {
                why = "the cache has a CPU share (--moe-cache-cpu-share)";
            } else if (trace != nullptr) {
                why = "LLAMA_MOE_CACHE_TRACE is set";
            } else if (devices.size() != 1 || n_dev_host != 1) {
                why = "more than one GPU";
            } else {
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[0].backend));
                auto get = [&](const char * name) { return reg ? ggml_backend_reg_get_proc_address(reg, name) : nullptr; };
                el_fns.granularity = (decltype(el_fns.granularity)) get("ggml_backend_cuda_elastic_granularity");
                el_fns.span_buft   = (decltype(el_fns.span_buft))   get("ggml_backend_cuda_elastic_span_buffer_type");
                el_fns.reserve     = (decltype(el_fns.reserve))     get("ggml_backend_cuda_elastic_buffer_reserve");
                el_fns.n_chunks    = (decltype(el_fns.n_chunks))    get("ggml_backend_cuda_elastic_n_chunks");
                el_fns.span_of     = (decltype(el_fns.span_of))     get("ggml_backend_cuda_elastic_span_of");
                el_fns.sync        = (decltype(el_fns.sync))        get("ggml_backend_cuda_elastic_sync");
                el_fns.map_new     = (decltype(el_fns.map_new))     get("ggml_backend_cuda_elastic_map_new");
                el_fns.move_spans  = (decltype(el_fns.move_spans))  get("ggml_backend_cuda_elastic_move_spans");
                el_fns.memset2d    = (decltype(el_fns.memset2d))    get("ggml_backend_cuda_elastic_memset2d");
                const bool ok = el_fns.granularity && el_fns.span_buft && el_fns.reserve && el_fns.n_chunks && el_fns.span_of &&
                    el_fns.sync && el_fns.map_new && el_fns.move_spans;
                el_gran = ok ? el_fns.granularity(devices[0].buft) : 0;
                if (el_gran == 0) {
                    why = "no CUDA virtual memory (VMM)";
                }
                for (const group & g : groups) {
                    if (g.n_scalar > 0 || std::any_of(g.scale_rows.begin(), g.scale_rows.end(), [](const auto & r) { return r[0] > 0 || r[1] > 0; })) {
                        why = why ? why : "the experts have separate scales";
                    }
                    for (const ggml_tensor * t : g.ref) {
                        // MMQ reads up to the row pad past the last row: it lies at the end of the bank range, unmapped
                        if (ggml_backend_buft_get_alloc_size(devices[0].buft, t) - ggml_nbytes(t) >= (size_t) t->nb[2]) {
                            why = why ? why : "an expert tensor has a row pad of a whole slot or more";
                        }
                    }
                }
            }
            if (why) {
                LLAMA_LOG_WARN("%s: amb_elastic: AMB_ELASTIC_COMPUTE=1: no elastic MoE cache banks: %s (no lending)\n", __func__, why);
            } else {
                el        = true;
                el_check  = getenv("AMB_ELASTIC_CHECK")  != nullptr && strcmp(getenv("AMB_ELASTIC_CHECK"),  "1") == 0;
                el_poison = getenv("AMB_ELASTIC_POISON") != nullptr && strcmp(getenv("AMB_ELASTIC_POISON"), "1") == 0;
                if (el_poison && el_fns.memset2d == nullptr) {
                    el_poison = false;
                }
            }
        }
        // chunks of a bank of experts of nb2 bytes with n slots and the over-read slot, starting on a chunk boundary
        auto el_chunks_b = [&](size_t nb2, int64_t n) { return (nb2*(size_t) (n + 1) + el_gran - 1)/el_gran; };
        auto el_chunks   = [&](const group & g, int64_t n) {
            size_t res = 0;
            for (const ggml_tensor * t : g.ref) {
                res += el_chunks_b(t->nb[2], n);
            }
            return res;
        };

        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.n_owners*n_expert;
            while (g.n_slots < max_slots && (el ? el_chunks(g, g.n_slots + 1)*el_gran : alloc_size(g, g.n_slots + 1)) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.n_base = g.n_slots;
            if (el) {
                // the capacity: the own slots plus this group's share (by the size of its experts) of the address space
                // for lent spans; addresses only, no memory
                const size_t lend_chunks = (size_t) ((double) (elastic_va/el_gran)*g.host_bytes/d.host_bytes);
                int32_t n_cap = g.n_base;
                while (n_cap < max_slots && el_chunks(g, n_cap + 1) <= el_chunks(g, g.n_base) + lend_chunks) {
                    n_cap++;
                }
                g.n_slots = n_cap;
                for (const ggml_tensor * t : g.ref) {
                    group::ebank b;
                    b.nb2    = t->nb[2];
                    b.m_base = el_chunks_b(b.nb2, g.n_base);
                    b.m_cap  = (b.nb2*(size_t) (n_cap + 1) + ggml_backend_buft_get_alloc_size(d.buft, t) - ggml_nbytes(t) + el_gran - 1)/el_gran;
                    b.m      = b.m_base;
                    g.eb.push_back(b);
                }
                g.lru.init(model.layers.size(), n_expert, g.n_slots, el_active(g));
            } else {
                g.lru.init(model.layers.size(), n_expert, g.n_slots);
            }
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        // AMB_MOE_PINNED_MAPS=1 (default off): the slot maps in pinned host memory of the cache device, so that their
        // upload before each small-batch MoE layer can take the zero-copy path (AMB_H2D_ZC) instead of a DMA with its
        // fixed latency. A zero-copy kernel reads the map when it runs: every edit of a map happens after the layer's ids
        // readback synchronized the stream (copy/plan), or in ring_borrow, which synchronizes first in this mode
        if (pinned_maps && !devices.empty()) {
            if (ggml_backend_buffer_type_t b = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(devices[0].backend))) {
                buft_host = b;
            } else {
                pinned_maps = false;
            }
        }
        // AMB_MOE_PUBLISH: the mapped host entries of the selected experts, one row of 8 x n_used ids per layer
        if (pub_on && !no_alloc && devices.size() == 1) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[0].backend));
            auto mk = reg ? (ggml_backend_buffer_t (*)(ggml_backend_buffer_type_t, size_t, void **))
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_mapped_buffer") : nullptr;
            pub_stride = 8*(int64_t) n_expert_used;
            const size_t row = GGML_PAD(pub_stride*sizeof(int32_t), 256);
            void * host = nullptr;
            ggml_backend_buffer_t b = mk ? mk(devices[0].buft, row*layers.size(), &host) : nullptr;
            if (b != nullptr) {
                pub_buf.reset(b);
                pub_host = (int32_t *) host;
                pub_stride = (int64_t) (row/sizeof(int32_t));
                std::fill(pub_host, pub_host + pub_stride*layers.size(), -1);
                pub_ctx.reset(ggml_init({ layers.size()*ggml_tensor_overhead(), nullptr, true }));
                pub_tensor.assign(layers.size(), nullptr);
                char * base = (char *) ggml_backend_buffer_get_base(b);
                for (size_t il = 0; il < layers.size(); ++il) {
                    ggml_tensor * t = ggml_new_tensor_1d(pub_ctx.get(), GGML_TYPE_I32, pub_stride);
                    ggml_format_name(t, "moe_cache.pub.%zu", il);
                    if (ggml_backend_tensor_alloc(b, t, base + il*row) != GGML_STATUS_SUCCESS) {
                        GGML_ABORT("AMB_MOE_PUBLISH: placing the entries failed");
                    }
                    pub_tensor[il] = t;
                }
                LLAMA_LOG_INFO("%s: AMB_MOE_PUBLISH=1: selected experts published to mapped host memory (%zu layers)\n", __func__, layers.size());
            } else {
                pub_on = false;
                LLAMA_LOG_WARN("%s: AMB_MOE_PUBLISH=1: no mapped host buffer on this device, off\n", __func__);
            }
        }
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    if (l.owner != il) {
                        // the experts of the owner, which comes first in g.layers, and the host scale rows a fill uploads
                        bindings[l.experts[ip]] = bindings.at(layers[l.owner].experts[ip]);
                        l.scales[ip] = layers[l.owner].scales[ip];
                        continue;
                    }
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += el ? el_chunks(g, g.n_base)*el_gran : alloc_size(g, g.n_slots);
        }
        if (el) {
            // bank ranges: consecutive, each on a chunk boundary
            size_t off = 0;
            for (group & g : groups) {
                for (auto & b : g.eb) {
                    b.off = off;
                    off  += b.m_cap*el_gran;
                }
            }
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            if (el && !no_alloc) {
                el_alloc(d); // AMB_ELASTIC_COMPUTE: zero filled by map_new
                el_live = true;
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        if (layers[il].owner == il) {
                            g.lru.slot_map[il] = slots; // the layers that share the slots of il upload this map
                        }
                    }
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            size_t n_visits = 0;
            size_t n_owners = 0;
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2d layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.n_owners, ggml_type_name(g.ref.back()->type), g.n_base, 100.0*g.n_base/(g.n_owners*g.ref[0]->ne[2]),
                        (double) g.n_base/(g.layers.size()*n_expert_used));
                    if (el) {
                        LLAMA_LOG_INFO("%s: amb_elastic: elastic banks: %d own slots, %d active, capacity %d with lent compute spans\n",
                            __func__, g.n_base, g.lru.n_active, g.n_slots);
                    }
                    n_visits += g.layers.size();
                    n_owners += g.n_owners;
                }
            }
            if (d.shared) {
                LLAMA_LOG_INFO("%s: %zu layers read the experts of %zu layers, one cache entry per expert (LLAMA_MOE_CACHE_DEDUPE=0 to disable)\n",
                    __func__, n_visits, n_owners);
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", or "MCT2" if some layers share the experts of another layer, then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32; MCT2: u32 layer and u32 owner, the layer whose slots it shares),
    //            f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        const bool shared = std::any_of(devices.begin(), devices.end(), [](const device & d) { return d.shared; });
        fwrite(shared ? "MCT2" : "MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
                if (shared) {
                    u32(layers[il].owner);
                }
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        if (el_live) {
            LLAMA_LOG_INFO("llama_moe_cache: amb_elastic: final %s; AMB_ELASTIC_CHECK=%d: %llu slot-map checks passed; "
                "AMB_ELASTIC_POISON=%d: %llu lent slots poisoned\n", el_describe().c_str(), (int) el_check,
                (unsigned long long) el_checks, (int) el_poison, (unsigned long long) el_poisoned);
        }
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        // n_base: the slots that always exist (AMB_ELASTIC_COMPUTE lends more at times), so a graph never depends on lending
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_base) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (ggml_backend_get_device(backend) != ggml_backend_get_device(devices[g.id].backend)) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(ggml_backend_get_device(backend) == ggml_backend_get_device(devices[g.id].backend));

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        const auto pub_it = pub_on ? pub_map.find(lookup) : pub_map.end();
        if (pub_it != pub_map.end() && pub_it->second.first == il && pub_it->second.second == (int64_t) ids.size()) {
            // AMB_MOE_PUBLISH: the scheduler did not synchronize; the graph writes the ids to mapped host memory, wait
            // for every entry (each is written whole, -1 until then), then mark them unwritten for the next use
            volatile int32_t * p = pub_host + (size_t) il*pub_stride;
            const int64_t n = (int64_t) ids.size();
            const int64_t t0 = ggml_time_us();
            for (int64_t i = 0; i < n; ) {
                if (p[i] >= 0) {
                    i++;
                    continue;
                }
                if (ggml_time_us() - t0 > 20000000) {
                    GGML_ABORT("AMB_MOE_PUBLISH: layer %d: the published experts did not arrive", il);
                }
            }
            for (int64_t i = 0; i < n; ++i) {
                ids[i] = p[i];
                p[i]   = -1;
            }
            pub_spin_us += (double) (ggml_time_us() - t0);
            pub_waits++;
        } else {
            if (pub_on) {
                ggml_backend_synchronize(backend); // the scheduler skipped it (publish_owns)
                pub_fallbacks++;
            }
            ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
            ggml_backend_synchronize(backend);
        }

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        // a layer that shares the slots of its owner plans in its slot map, the owner's visit advances the clock once per ubatch
        if (!g.lru.plan(l.owner, l.owner == il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        el_verify(g, "plan");
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        // AMB_MOE_BATCH_COPY: collect the expert copies of the layer and issue them with one batched call below
        if (batch_copy && !batch_resolved) {
            batch_resolved = true;
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
            batch_fn = reg ? (batch_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_memcpy_batch_async") : nullptr;
            LLAMA_LOG_INFO("%s: AMB_MOE_BATCH_COPY=1: batched miss fills %s\n", __func__, batch_fn ? "enabled" : "unavailable (not a CUDA backend)");
        }
        const bool batching = batch_copy && batch_fn != nullptr;
        if (batching) {
            bc_items.clear();
        }
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                if (batching) {
                    bc_items.push_back({bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size});
                } else {
                    ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                }
                bytes += n*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }

        if (batching && !bc_items.empty()) {
            bool done = false;
            if (bc_items.size() >= 2) {
                bc_dsts.resize(bc_items.size());
                bc_srcs.resize(bc_items.size());
                bc_sizes.resize(bc_items.size());
                size_t bc_bytes = 0;
                for (size_t k = 0; k < bc_items.size(); ++k) {
                    // the address ggml_backend_tensor_set_async(backend, bank, src, offset, size) writes to
                    bc_dsts[k]  = (char *) bc_items[k].bank->data + bc_items[k].offset;
                    bc_srcs[k]  = bc_items[k].src;
                    bc_sizes[k] = bc_items[k].size;
                    bc_bytes   += bc_items[k].size;
                }
                done = batch_fn(backend, bc_dsts.data(), bc_srcs.data(), bc_sizes.data(), bc_items.size());
                if (done) {
                    bc_calls++;
                    bc_copies      += bc_items.size();
                    bc_bytes_total += bc_bytes;
                } else {
                    bc_fallbacks++;
                }
            }
            if (!done) {
                for (const bc_item & it : bc_items) {
                    ggml_backend_tensor_set_async(backend, it.bank, it.src, it.offset, it.size);
                }
            }
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, g.lru.slot_map[l.owner], 0, ggml_nbytes(l.slot_map));

        return true;
    }

    void log_stats() const {
        if (pub_waits + pub_fallbacks > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: AMB_MOE_PUBLISH: %llu published reads (spin %.2f us avg), %llu synchronized reads\n",
                (unsigned long long) pub_waits, pub_waits ? pub_spin_us/pub_waits : 0.0, (unsigned long long) pub_fallbacks);
        }
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (batch_copy) {
            LLAMA_LOG_INFO("llama_moe_cache: amb_batch_copy: %zu batched calls, %zu copies, %.2f MiB, %zu fallbacks\n",
                bc_calls, bc_copies, bc_bytes_total/1024.0/1024.0, bc_fallbacks);
        }
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share,
        bool elastic, size_t elastic_va) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share, elastic, elastic_va)) {
}

llama_moe_cache::~llama_moe_cache() = default;

// smallest budget that gives every group of host-resident expert layers on dev the slots for the experts of one token
static size_t llama_moe_cache_min_size_dev(const llama_model & model, ggml_backend_dev_t dev) {
    const int32_t n_expert_used = model.hparams.n_expert_used_max();
    const size_t  alignment     = ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(dev));

    // same grouping as the constructor, the budget is split by the size of the experts
    // the layers that read the same expert weights (looped layers, a whole view of a weight is the weight) count them once, as the cache does unless LLAMA_MOE_CACHE_DEDUPE=0
    const char * dedupe_env = getenv("LLAMA_MOE_CACHE_DEDUPE");
    const bool   dedupe     = dedupe_env == nullptr || strcmp(dedupe_env, "0") != 0;
    auto weights_of = [](const std::vector<ggml_tensor *> & experts) {
        std::vector<const ggml_tensor *> res;
        for (const ggml_tensor * t : experts) {
            while (t->view_src != nullptr && t->view_offs == 0 && t->view_src->type == t->type &&
                    ggml_are_same_shape(t, t->view_src) && ggml_are_same_stride(t, t->view_src)) {
                t = t->view_src;
            }
            res.push_back(t);
        }
        return res;
    };
    std::vector<std::vector<ggml_tensor *>> refs;
    std::vector<size_t> group_bytes;
    std::vector<std::vector<const ggml_tensor *>> counted; // the expert weights already counted
    size_t host_bytes = 0;
    for (size_t il = 0; il < model.layers.size(); ++il) {
        auto experts = llama_moe_cache_layer_experts(model.layers[il]);
        if (experts.empty() || model.dev_layer(il) != dev ||
            !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
            continue;
        }
        auto it = std::find_if(refs.begin(), refs.end(), [&](const std::vector<ggml_tensor *> & ref) { return llama_moe_cache_same_layout(ref, experts); });
        if (it == refs.end()) {
            refs.push_back(experts);
            group_bytes.push_back(0);
            it = refs.end() - 1;
        }
        if (dedupe) {
            auto weights = weights_of(experts);
            if (std::find(counted.begin(), counted.end(), weights) != counted.end()) {
                continue;
            }
            counted.push_back(std::move(weights));
        }
        for (const ggml_tensor * t : experts) {
            group_bytes[it - refs.begin()] += ggml_nbytes(t);
            host_bytes                     += ggml_nbytes(t);
        }
    }

    size_t res = 0;
    for (size_t ig = 0; ig < refs.size(); ++ig) {
        size_t need = 0; // n_expert_used slots + the extra slot
        for (const ggml_tensor * t : refs[ig]) {
            need += GGML_PAD(t->nb[2]*(n_expert_used + 1), alignment);
        }
        res = std::max(res, (size_t) std::ceil((double) need*host_bytes/group_bytes[ig]) + 1);
    }
    return res;
}

size_t llama_model_moe_cache_min_size(const llama_model * model) {
    if (model->hparams.n_expert == 0 || model->hparams.n_expert_used_max() == 0 || model->devices.size() != 1 ||
            model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        return 0;
    }
    // same devices as the cache itself
    const auto dev_type = ggml_backend_dev_type(model->devices[0].dev);
    if (dev_type != GGML_BACKEND_DEVICE_TYPE_GPU && dev_type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
        return 0;
    }
    return llama_moe_cache_min_size_dev(*model, model->devices[0].dev);
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

bool llama_moe_cache::publish_owns(const ggml_tensor * src) const {
    return pimpl->pub_on && pimpl->pub_buf && pimpl->layer_of.count(src) > 0;
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    // AMB_MTP_SHARED_CACHE: an MTP draft context has its own backend for the cache's device; the copy callback then
    // fills and maps the slots on the draft's stream (the two contexts run one after the other, each synchronized)
    ggml_backend_t be = pimpl->backend(il);
    {
        ggml_backend_t same_dev = nullptr;
        bool found = false;
        for (int i = 0; i < ggml_backend_sched_get_n_backends(g.sched) && !found; ++i) {
            ggml_backend_t b = ggml_backend_sched_get_backend(g.sched, i);
            found = b == be;
            if (same_dev == nullptr && ggml_backend_get_device(b) == ggml_backend_get_device(be)) {
                same_dev = b;
            }
        }
        if (!found) {
            if (same_dev == nullptr) {
                return {};
            }
            be = same_dev;
        }
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, be);
    g.cb(slots, "ffn_moe_slots", il);
    // AMB_MOE_PUBLISH: small batches also copy the selected experts to the layer's mapped host entries (same split as
    // the selection, before the lookup); every lookup gets a fresh entry in pub_map
    if (pimpl->pub_buf && (size_t) il < pimpl->pub_tensor.size() && pimpl->pub_tensor[il] != nullptr &&
            ggml_nelements(ids) <= pimpl->pub_stride && ids->type == GGML_TYPE_I32) {
        ggml_tensor * pub = ggml_view_1d(ctx0, pimpl->pub_tensor[il], ggml_nelements(ids), 0);
        ggml_tensor * cpy = ggml_cpy(ctx0, ids, pub);
        ggml_backend_sched_set_tensor_backend(g.sched, cpy, be);
        ggml_build_forward_expand(g.gf, cpy);
        pimpl->pub_map[slots] = { il, ggml_nelements(ids) };
    } else {
        pimpl->pub_map.erase(slots);
    }

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_scales(w, kind);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

int32_t llama_moe_cache::ring_plan(size_t slot_size, int32_t n_want, std::vector<void *> & ptrs, ggml_backend_buffer_t & buf) {
    return pimpl->ring_plan(slot_size, n_want, ptrs, buf);
}

size_t llama_moe_cache::ring_borrow() {
    return pimpl->ring_borrow();
}

bool llama_moe_cache::elastic() const {
    return pimpl->el_live;
}

size_t llama_moe_cache::elastic_granularity() const {
    return pimpl->el_live ? pimpl->el_gran : 0;
}

ggml_backend_buffer_type_t llama_moe_cache::elastic_compute_buft(ggml_backend_buffer_type_t plain, size_t span_bytes) const {
    return pimpl->el_live ? pimpl->el_fns.span_buft(plain, span_bytes) : nullptr;
}

size_t llama_moe_cache::elastic_lendable(ggml_backend_buffer_t buf, size_t first_chunk) const {
    return pimpl->el_lendable(buf, first_chunk);
}

size_t llama_moe_cache::elastic_lend_heads(ggml_backend_buffer_t buf, const std::vector<size_t> & heads, bool zero_back) {
    return pimpl->el_lend_heads(buf, heads, zero_back);
}

size_t llama_moe_cache::elastic_lend(ggml_backend_buffer_t buf, size_t first_chunk) {
    return pimpl->el_lend(buf, first_chunk);
}

size_t llama_moe_cache::elastic_take() {
    return pimpl->el_take();
}

size_t llama_moe_cache::elastic_lent() const {
    return pimpl->el_lent_bytes();
}

std::string llama_moe_cache::elastic_describe() const {
    return pimpl->el_describe();
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[d.buft] += d.buf_size; // the buffer's type, or (AMB_ELASTIC_COMPUTE) the plain type of its elastic one
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}
