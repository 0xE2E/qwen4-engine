#include "top-k-mask.cuh"
#include "convert.cuh"

#define CUDA_TOP_K_MASK_BLOCK_SIZE 512

// one block per row: fill the row with -inf, then copy the mask cells of the live picks and the extra cells
template <typename T>
static __global__ void top_k_mask_kernel(
        const T * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        const bool vec) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const T       * mask_row  = mask  + (i1 % m1)*sm1 + (i2 % m2)*sm2 + (i3 % m3)*sm3;
    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    if (vec) {
        constexpr int nv = sizeof(int4)/sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int64_t i = threadIdx.x; i < n_kv/nv; i += blockDim.x) {
            ((int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_kv; i += blockDim.x) {
            dst_row[i] = ninf;
        }
    }

    __syncthreads();

    // one thread per pick or extra cell; cells kept twice get the same value
    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
            continue;
        }

        const int32_t p = top_k_row[i*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            if (p < n_kv) {
                dst_row[p] = mask_row[p];
            }
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k*sb0 + p*sb1];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
        }
    }
}

template <typename T>
static void top_k_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv = mask->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T) && mask->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && mask->nb[1] % sizeof(T) == 0);

    // 16-byte stores need every dst row aligned
    const bool vec = (n_kv*sizeof(T)) % sizeof(int4) == 0 &&
        dst->nb[1] % sizeof(int4) == 0 && dst->nb[2] % sizeof(int4) == 0 && dst->nb[3] % sizeof(int4) == 0 &&
        (uintptr_t) dst->data % sizeof(int4) == 0;

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_mask_kernel<T>, launch_params,
            (const T *) mask->data, (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_kv, dst->ne[1], dst->ne[2],
            mask->ne[1], mask->ne[2], mask->ne[3],
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            mask->nb[1]/sizeof(T), mask->nb[2]/sizeof(T), mask->nb[3]/sizeof(T),
            dst->nb[1]/sizeof(T),  dst->nb[2]/sizeof(T),  dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
            vec);
}

// AMB_QSA_DIRECT: the index list of one query row, the cells that the materialized row would keep (a live pick's
// cells or an extra cell, in range, where the mask row is finite), ascending and unique, as
// flash_attn_mask_to_sparse_indices<1> would compact them from that row; -1 after the count. A bitmap of the n_kv
// cells in shared memory takes the place of the dense row.
static __global__ void top_k_mask_virtual_indices(
        const half * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra,
        int32_t * indices, int32_t * counts, const int n_kv, const int n_kv_max,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sk0, const int64_t sk1, const int64_t ss0, const int64_t ss1,
        const int64_t sb0, const int64_t sb1, const int64_t se0, const int64_t se1) {
    extern __shared__ uint32_t bits[];
    __shared__ int warp_sums[32];
    __shared__ int running;

    ggml_cuda_pdl_sync();

    const int q      = blockIdx.x;
    const int tid    = threadIdx.x;
    const int lane   = tid % WARP_SIZE;
    const int warp   = tid / WARP_SIZE;
    const int nwarps = blockDim.x / WARP_SIZE;
    const int nwords = (n_kv + 31) / 32;

    for (int w = tid; w < nwords; w += blockDim.x) {
        bits[w] = 0u;
    }
    if (tid == 0) {
        running = 0;
    }
    __syncthreads();

    const int32_t * top_k_row = top_k + q*sk1;
    auto keep = [&](const int32_t c) {
        if (c >= 0 && c < n_kv && isfinite(__half2float(mask[c]))) {
            atomicOr(&bits[c / 32], 1u << (c % 32));
        }
    };
    for (int64_t i = tid; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            keep(extra[(i - n_top)*se0 + q*se1]);
            continue;
        }
        const int32_t p = top_k_row[i*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + q*ss1] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            keep(p);
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            keep(blocks[k*sb0 + p*sb1]);
        }
    }
    __syncthreads();

    int32_t * list = indices + int64_t(q)*n_kv_max;
    for (int w0 = 0; w0 < nwords; w0 += blockDim.x) {
        const int w = w0 + tid;
        uint32_t word = w < nwords ? bits[w] : 0u;
        const int cnt = __popc(word);
        // exclusive prefix over the block, in word order
        int incl = cnt;
#pragma unroll
        for (int off = 1; off < WARP_SIZE; off *= 2) {
            const int v = __shfl_up_sync(0xffffffff, incl, off, WARP_SIZE);
            if (lane >= off) {
                incl += v;
            }
        }
        if (lane == WARP_SIZE - 1) {
            warp_sums[warp] = incl;
        }
        __syncthreads();
        int before = 0;
        int total  = 0;
        for (int iw = 0; iw < nwarps; ++iw) {
            before += iw < warp ? warp_sums[iw] : 0;
            total  += warp_sums[iw];
        }
        int pos = running + before + incl - cnt;
        while (word) {
            const int b = __ffs(word) - 1;
            if (pos < n_kv_max) {
                list[pos] = w*32 + b;
            }
            pos++;
            word &= word - 1;
        }
        __syncthreads();
        if (tid == 0) {
            running += total;
        }
        __syncthreads();
    }

    const int count = min(running, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
        list[i] = -1;
    }
    if (tid == 0) {
        counts[q] = count;
    }
    __syncthreads();

    ggml_cuda_pdl_lc();
}

void ggml_cuda_top_k_mask_virtual_indices(const ggml_tensor * vmask, int32_t * indices, int32_t * counts, const int n_queries,
        const int n_kv_max, cudaStream_t stream) {
    GGML_ASSERT(ggml_top_k_mask_is_virtual(vmask));
    const ggml_tensor * mask   = vmask->src[0];
    const ggml_tensor * top_k  = vmask->src[1];
    const ggml_tensor * score  = vmask->src[2];
    const ggml_tensor * blocks = vmask->src[3];
    const ggml_tensor * extra  = vmask->src[4];
    GGML_ASSERT(vmask->ne[2] == 1 && vmask->ne[3] == 1 && n_queries <= vmask->ne[1]);

    const int n_kv = int(mask->ne[0]);
    const size_t nbytes_bits = size_t((n_kv + 31)/32)*sizeof(uint32_t);
    GGML_ASSERT(nbytes_bits <= 48*1024 - 256 && "AMB_QSA_DIRECT: the cell bitmap of one row must fit 48 KiB of shared memory");

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const ggml_cuda_kernel_launch_params lp(dim3(n_queries, 1, 1), dim3(256, 1, 1), nbytes_bits, stream);
    ggml_cuda_kernel_launch(top_k_mask_virtual_indices, lp,
        (const half *) mask->data, (const int32_t *) top_k->data,
        score  ? (const float   *) score->data  : nullptr,
        blocks ? (const int32_t *) blocks->data : nullptr,
        extra  ? (const int32_t *) extra->data  : nullptr,
        indices, counts, n_kv, n_kv_max,
        top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
        top_k->nb[0]/si, top_k->nb[1]/si,
        score  ? score->nb[0]/sf  : 0, score  ? score->nb[1]/sf  : 0,
        blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
        extra  ? extra->nb[0]/si  : 0, extra  ? extra->nb[1]/si  : 0);
    CUDA_CHECK(cudaGetLastError());
}

// AMB_QSA_DIRECT, tiles of 8 queries: the union list of the tile's 8 rows (ascending, unique, -1 after the count), as
// flash_attn_mask_to_sparse_indices<8> would compact the materialized rows, plus a compact mask cmask[q][j] = the
// materialized value of row q at the list's j-th cell (the mask row's value if q keeps that cell, else -inf). The
// sparse kernel reads cmask[q][j] where the materialized path reads mask[q][cell(j)]: the same values.
static __global__ void top_k_mask_virtual_indices_wide(
        const half * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra,
        int32_t * indices, int32_t * counts, half * cmask, const int n_kv, const int n_kv_max, const int n_queries,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sk0, const int64_t sk1, const int64_t ss0, const int64_t ss1,
        const int64_t sb0, const int64_t sb1, const int64_t se0, const int64_t se1) {
    constexpr int ncols1 = 8;
    extern __shared__ uint32_t bits[]; // [nwords] cell bitmap, then [nwords] exclusive prefix counts
    __shared__ int warp_sums[32];
    __shared__ int running;

    ggml_cuda_pdl_sync();

    const int tile   = blockIdx.x;
    const int q0     = tile*ncols1;
    const int q1     = min(q0 + ncols1, n_queries);
    const int tid    = threadIdx.x;
    const int lane   = tid % WARP_SIZE;
    const int warp   = tid / WARP_SIZE;
    const int nwarps = blockDim.x / WARP_SIZE;
    const int nwords = (n_kv + 31) / 32;
    int * prefix = (int *) (bits + nwords);

    for (int w = tid; w < nwords; w += blockDim.x) {
        bits[w] = 0u;
    }
    if (tid == 0) {
        running = 0;
    }
    __syncthreads();

    // visits every kept cell of row q (cells may repeat)
    auto for_each_cell = [&](const int q, auto && f) {
        const int32_t * top_k_row = top_k + q*sk1;
        auto keep = [&](const int32_t c) {
            if (c >= 0 && c < n_kv && isfinite(__half2float(mask[c]))) {
                f(c);
            }
        };
        for (int64_t i = tid; i < n_top + n_extra; i += blockDim.x) {
            if (i >= n_top) {
                keep(extra[(i - n_top)*se0 + q*se1]);
                continue;
            }
            const int32_t p = top_k_row[i*sk0];
            if (p < 0 || p >= n_pick) {
                continue;
            }
            if (score && !(score[p*ss0 + q*ss1] > -INFINITY)) {
                continue;
            }
            if (!blocks) {
                keep(p);
                continue;
            }
            for (int64_t k = 0; k < n_blk; ++k) {
                keep(blocks[k*sb0 + p*sb1]);
            }
        }
    };

    for (int q = q0; q < q1; ++q) {
        for_each_cell(q, [&](const int32_t c) { atomicOr(&bits[c / 32], 1u << (c % 32)); });
    }
    __syncthreads();

    int32_t * list = indices + int64_t(tile)*n_kv_max;
    for (int w0 = 0; w0 < nwords; w0 += blockDim.x) {
        const int w = w0 + tid;
        uint32_t word = w < nwords ? bits[w] : 0u;
        const int cnt = __popc(word);
        int incl = cnt;
#pragma unroll
        for (int off = 1; off < WARP_SIZE; off *= 2) {
            const int v = __shfl_up_sync(0xffffffff, incl, off, WARP_SIZE);
            if (lane >= off) {
                incl += v;
            }
        }
        if (lane == WARP_SIZE - 1) {
            warp_sums[warp] = incl;
        }
        __syncthreads();
        int before = 0;
        int total  = 0;
        for (int iw = 0; iw < nwarps; ++iw) {
            before += iw < warp ? warp_sums[iw] : 0;
            total  += warp_sums[iw];
        }
        int pos = running + before + incl - cnt;
        if (w < nwords) {
            prefix[w] = pos;
        }
        while (word) {
            const int b = __ffs(word) - 1;
            if (pos < n_kv_max) {
                list[pos] = w*32 + b;
            }
            pos++;
            word &= word - 1;
        }
        __syncthreads();
        if (tid == 0) {
            running += total;
        }
        __syncthreads();
    }

    const int count = min(running, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
        list[i] = -1;
    }
    if (tid == 0) {
        counts[tile] = count;
    }

    // the compact rows of the tile's queries: -inf, then the mask value at each cell the query keeps
    const half ninf = __float2half(-INFINITY);
    for (int q = q0; q < q1; ++q) {
        half * row = cmask + int64_t(q)*n_kv_max;
        for (int j = tid; j < n_kv_max; j += blockDim.x) {
            row[j] = ninf;
        }
    }
    __syncthreads();
    for (int q = q0; q < q1; ++q) {
        half * row = cmask + int64_t(q)*n_kv_max;
        for_each_cell(q, [&](const int32_t c) {
            const int w   = c / 32;
            const int pos = prefix[w] + __popc(bits[w] & ((1u << (c % 32)) - 1u));
            if (pos < n_kv_max) {
                row[pos] = mask[c];
            }
        });
    }
    __syncthreads();

    ggml_cuda_pdl_lc();
}

void ggml_cuda_top_k_mask_virtual_indices_wide(const ggml_tensor * vmask, int32_t * indices, int32_t * counts, half * cmask,
        const int n_queries, const int n_kv_max, cudaStream_t stream) {
    GGML_ASSERT(ggml_top_k_mask_is_virtual(vmask));
    const ggml_tensor * mask   = vmask->src[0];
    const ggml_tensor * top_k  = vmask->src[1];
    const ggml_tensor * score  = vmask->src[2];
    const ggml_tensor * blocks = vmask->src[3];
    const ggml_tensor * extra  = vmask->src[4];
    GGML_ASSERT(vmask->ne[2] == 1 && vmask->ne[3] == 1 && n_queries <= vmask->ne[1]);

    const int n_kv = int(mask->ne[0]);
    const size_t nbytes_smem = 2*size_t((n_kv + 31)/32)*sizeof(uint32_t);
    GGML_ASSERT(nbytes_smem <= 48*1024 - 256 && "AMB_QSA_DIRECT: bitmap + prefix of one tile must fit 48 KiB of shared memory");

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const ggml_cuda_kernel_launch_params lp(dim3((n_queries + 7)/8, 1, 1), dim3(256, 1, 1), nbytes_smem, stream);
    ggml_cuda_kernel_launch(top_k_mask_virtual_indices_wide, lp,
        (const half *) mask->data, (const int32_t *) top_k->data,
        score  ? (const float   *) score->data  : nullptr,
        blocks ? (const int32_t *) blocks->data : nullptr,
        extra  ? (const int32_t *) extra->data  : nullptr,
        indices, counts, cmask, n_kv, n_kv_max, n_queries,
        top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
        top_k->nb[0]/si, top_k->nb[1]/si,
        score  ? score->nb[0]/sf  : 0, score  ? score->nb[1]/sf  : 0,
        blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
        extra  ? extra->nb[0]/si  : 0, extra  ? extra->nb[1]/si  : 0);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_top_k_mask_materialize(ggml_backend_cuda_context & ctx, const ggml_tensor * vmask, half * dst) {
    GGML_ASSERT(ggml_top_k_mask_is_virtual(vmask) && vmask->type == GGML_TYPE_F16);
    ggml_tensor t = *vmask;
    t.data  = dst;
    t.nb[1] = t.ne[0]*sizeof(half);
    t.nb[2] = t.nb[1]*t.ne[1];
    t.nb[3] = t.nb[2]*t.ne[2];
    top_k_mask_cuda<half>(ctx, &t);
}

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_top_k_mask_is_virtual(dst)) {
        return; // never materialized: its flash attention reads the picks (AMB_QSA_DIRECT)
    }
    switch (dst->type) {
        case GGML_TYPE_F16:
            top_k_mask_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_mask_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}
