#pragma once
#include "llm_config.h"
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#ifdef LLM_USE_NCCL
#include <nccl.h>
#endif

// Single-Process Multi-Thread Multi-GPU Data Parallel (DDP) Communicator
// - Zero external deps by default: portable CUDA P2P / pinned-host chunked FP32 all-reduce!
// - Optional NCCL fast path when compiled with `-DLLM_USE_NCCL -lnccl`.
// - Supports simulated multi-rank mode (`allow_oversubscribe = true`) so full multi-rank DDP
//   gradient synchronization & optimizer parity can be exhaustively verified on 1-GPU machines!

struct LLMDDPBarrier {
    int total = 1;
    std::mutex mtx;
    std::condition_variable cv;
    int arrived = 0;
    int generation = 0;

    void init(int n) {
        total = n;
        arrived = 0;
        generation = 0;
    }

    void wait() {
        std::unique_lock<std::mutex> lk(mtx);
        int gen = generation;
        if (++arrived == total) {
            arrived = 0;
            generation++;
            cv.notify_all();
        } else {
            cv.wait(lk, [&]() { return generation != gen; });
        }
    }
};

__global__ void llm_ddp_add_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

struct LLMDDPGroup {
    int world_size = 1;
    int num_physical_gpus = 1;
    bool use_p2p = false;
    std::vector<int> dev_ids;
    LLMDDPBarrier barrier;

    // Shared staging buffers for portable host-pinned reduction & scalar all-reduce
    std::vector<double> scalar_slots;
    std::vector<float*> h_stage; // per-rank pinned chunk buffer (4M floats = 16 MB)
    float* h_sum = nullptr;      // reduced chunk buffer on host (4M floats = 16 MB)
    static constexpr size_t CHUNK_FLOATS = 4ull * 1024ull * 1024ull;

    // Optional P2P device pointers (when all ranks are on distinct peer-accessible GPUs)
    std::vector<float*> peer_ptrs;

#ifdef LLM_USE_NCCL
    std::vector<ncclComm_t> nccl_comms;
#endif

    void init(int n_ranks, bool allow_oversubscribe = false) {
        world_size = n_ranks;
        LLM_CUDA_CHECK(cudaGetDeviceCount(&num_physical_gpus));
        LLM_CHECK(num_physical_gpus > 0, "no CUDA devices found");
        LLM_CHECK(allow_oversubscribe || world_size <= num_physical_gpus,
            "requested --gpus exceeds available CUDA devices");

        dev_ids.resize(world_size);
        for (int r = 0; r < world_size; r++) dev_ids[r] = r % num_physical_gpus;
        barrier.init(world_size);
        scalar_slots.assign(world_size, 0.0);
        peer_ptrs.assign(world_size, nullptr);

        if (world_size > 1) {
            // Check if all ranks are on distinct, P2P-accessible GPUs
            use_p2p = (world_size <= num_physical_gpus);
            if (use_p2p) {
                for (int i = 0; i < world_size && use_p2p; i++) {
                    for (int j = 0; j < world_size && use_p2p; j++) {
                        if (i == j) continue;
                        int can = 0;
                        LLM_CUDA_CHECK(cudaDeviceCanAccessPeer(&can, dev_ids[i], dev_ids[j]));
                        if (!can) use_p2p = false;
                    }
                }
            }
            if (use_p2p) {
                for (int i = 0; i < world_size; i++) {
                    LLM_CUDA_CHECK(cudaSetDevice(dev_ids[i]));
                    for (int j = 0; j < world_size; j++) {
                        if (i == j) continue;
                        cudaError_t err = cudaDeviceEnablePeerAccess(dev_ids[j], 0);
                        if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                            cudaGetLastError();
                            use_p2p = false;
                        }
                    }
                }
            }

            h_stage.resize(world_size, nullptr);
            for (int r = 0; r < world_size; r++) {
                LLM_CUDA_CHECK(cudaHostAlloc(&h_stage[r], CHUNK_FLOATS * sizeof(float), cudaHostAllocDefault));
            }
            LLM_CUDA_CHECK(cudaHostAlloc(&h_sum, CHUNK_FLOATS * sizeof(float), cudaHostAllocDefault));

#ifdef LLM_USE_NCCL
            if (world_size <= num_physical_gpus) {
                nccl_comms.resize(world_size);
                ncclResult_t nr = ncclCommInitAll(nccl_comms.data(), world_size, dev_ids.data());
                LLM_CHECK(nr == ncclSuccess, "ncclCommInitAll failed");
            }
#endif
        }
    }

    // Exact double-precision scalar sum across all ranks (for global valid token count & loss!)
    double allreduce_sum_f64(int rank, double val) {
        if (world_size <= 1) return val;
        scalar_slots[rank] = val;
        barrier.wait();
        double s = 0.0;
        for (int r = 0; r < world_size; r++) s += scalar_slots[r];
        barrier.wait();
        return s;
    }

    // In-place FP32 gradient buffer all-reduce (SUM) across all ranks!
    // Each rank passes its own device pointer `d_buf` of length `n_floats` on `dev_ids[rank]`.
    void allreduce_sum_f32(int rank, float* d_buf, size_t n_floats, cudaStream_t stream) {
        if (world_size <= 1 || n_floats == 0) return;

#ifdef LLM_USE_NCCL
        if (!nccl_comms.empty()) {
            ncclResult_t nr = ncclAllReduce(d_buf, d_buf, n_floats, ncclFloat, ncclSum, nccl_comms[rank], stream);
            LLM_CHECK(nr == ncclSuccess, "ncclAllReduce failed");
            return;
        }
#endif

        LLM_CUDA_CHECK(cudaStreamSynchronize(stream));

        if (use_p2p) {
            peer_ptrs[rank] = d_buf;
            barrier.wait();
            if (rank == 0) {
                LLM_CUDA_CHECK(cudaSetDevice(dev_ids[0]));
                int grid = (int)((n_floats + 255) / 256);
                for (int r = 1; r < world_size; r++) {
                    llm_ddp_add_f32_kernel<<<grid, 256, 0, stream>>>(peer_ptrs[0], peer_ptrs[r], n_floats);
                }
                LLM_CUDA_CHECK(cudaStreamSynchronize(stream));
                for (int r = 1; r < world_size; r++) {
                    LLM_CUDA_CHECK(cudaMemcpyPeerAsync(peer_ptrs[r], dev_ids[r], peer_ptrs[0], dev_ids[0],
                        n_floats * sizeof(float), stream));
                }
                LLM_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            barrier.wait();
            return;
        }

        // Portable pinned-host chunked FP32 all-reduce (works on any multi-GPU or simulated multi-rank!)
        for (size_t off = 0; off < n_floats; off += CHUNK_FLOATS) {
            size_t cn = (off + CHUNK_FLOATS <= n_floats) ? CHUNK_FLOATS : (n_floats - off);
            LLM_CUDA_CHECK(cudaMemcpy(h_stage[rank], d_buf + off, cn * sizeof(float), cudaMemcpyDeviceToHost));
            barrier.wait();
            if (rank == 0) {
                memcpy(h_sum, h_stage[0], cn * sizeof(float));
                for (int r = 1; r < world_size; r++) {
                    const float* sr = h_stage[r];
                    for (size_t i = 0; i < cn; i++) h_sum[i] += sr[i];
                }
            }
            barrier.wait();
            LLM_CUDA_CHECK(cudaMemcpy(d_buf + off, h_sum, cn * sizeof(float), cudaMemcpyHostToDevice));
            barrier.wait();
        }
    }

    void destroy() {
#ifdef LLM_USE_NCCL
        for (auto& c : nccl_comms) if (c) ncclCommDestroy(c);
        nccl_comms.clear();
#endif
        for (auto* p : h_stage) if (p) cudaFreeHost(p);
        h_stage.clear();
        if (h_sum) { cudaFreeHost(h_sum); h_sum = nullptr; }
    }
};
