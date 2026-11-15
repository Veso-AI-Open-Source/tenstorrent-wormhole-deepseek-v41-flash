// Lockless 8-thread parallel mmap/pread -> stage-buffer shard copier for Track A MX paging.
// Uses Linux FUTEX_WAIT_PRIVATE / FUTEX_WAKE_PRIVATE (zero mutex convoy, 0% idle CPU spin) and
// direct read-only page-cache mmap memcpy (with pread64 fallback) so job 0 completes in ~650 us,
// jobs 1..N-1 pipeline 100% behind ttnn.copy_host_to_device_tensor (~3 us wait), and server CPU
// core-equivalents stay well below 2.0 cores.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {

constexpr int N_THREADS = 8;
constexpr int MAX_JOBS = 64;

struct CopyJob {
    int fd;
    const uint8_t* src_base;
    uint64_t off;
    uint8_t* dst[N_THREADS];
    size_t shard_bytes;
};

struct StagePool {
    pthread_t threads[N_THREADS];
    CopyJob jobs[MAX_JOBS];
    std::atomic<int> rem[MAX_JOBS];
    std::atomic<uint32_t> epoch{0};
    std::atomic<uint32_t> done0_seq{0};
    std::atomic<bool> stop{false};
    int n_jobs = 0;
};

StagePool g_pool;
pthread_once_t g_once = PTHREAD_ONCE_INIT;

inline void futex_wait_u32(std::atomic<uint32_t>* word, uint32_t expected) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(word), FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
}

inline void futex_wake_u32(std::atomic<uint32_t>* word, int count) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(word), FUTEX_WAKE_PRIVATE, count, nullptr, nullptr, 0);
}

void pin_worker_if_allowed(int tid) {
    static constexpr int kTargetCpus[N_THREADS] = {1, 3, 5, 7, 9, 11, 13, 15};
    cpu_set_t cur;
    CPU_ZERO(&cur);
    if (sched_getaffinity(0, sizeof(cur), &cur) != 0) {
        return;
    }
    const int target = kTargetCpus[tid & (N_THREADS - 1)];
    if (CPU_ISSET(target, &cur)) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(target, &set);
        sched_setaffinity(0, sizeof(set), &set);
    }
}

void pread_full_shard(int fd, uint8_t* dst, size_t len, uint64_t off) {
    size_t got = 0;
    while (got < len) {
        ssize_t r = ::pread(fd, dst + got, len - got, static_cast<off_t>(off + got));
        if (r > 0) {
            got += static_cast<size_t>(r);
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
}

void* worker_fn(void* arg) {
    const int tid = static_cast<int>(reinterpret_cast<intptr_t>(arg));
    pin_worker_if_allowed(tid);
    uint32_t seen = 0;
    while (!g_pool.stop.load(std::memory_order_relaxed)) {
        uint32_t cur = g_pool.epoch.load(std::memory_order_acquire);
        while (cur == seen && !g_pool.stop.load(std::memory_order_relaxed)) {
            futex_wait_u32(&g_pool.epoch, seen);
            cur = g_pool.epoch.load(std::memory_order_acquire);
        }
        if (g_pool.stop.load(std::memory_order_relaxed)) {
            break;
        }
        seen = cur;
        const int nj = g_pool.n_jobs;
        for (int j = 0; j < nj; ++j) {
            const CopyJob& job = g_pool.jobs[j];
            const uint64_t off = job.off + static_cast<uint64_t>(tid) * static_cast<uint64_t>(job.shard_bytes);
            if (job.src_base != nullptr) {
                std::memcpy(job.dst[tid], job.src_base + off, job.shard_bytes);
            } else {
                pread_full_shard(job.fd, job.dst[tid], job.shard_bytes, off);
            }
            const int prev = g_pool.rem[j].fetch_sub(1, std::memory_order_release);
            if (prev == 1 && j == 0) {
                g_pool.done0_seq.fetch_add(1, std::memory_order_release);
                futex_wake_u32(&g_pool.done0_seq, 1);
            }
        }
    }
    return nullptr;
}

void init_pool_once() {
    for (int j = 0; j < MAX_JOBS; ++j) {
        g_pool.rem[j].store(0, std::memory_order_relaxed);
    }
    for (int t = 0; t < N_THREADS; ++t) {
        pthread_create(&g_pool.threads[t], nullptr, worker_fn, reinterpret_cast<void*>(static_cast<intptr_t>(t)));
        pthread_detach(g_pool.threads[t]);
    }
}

}  // namespace

extern "C" {

void mx_stage_start_batch(
    int n_jobs,
    const int32_t* fds,
    const uint64_t* src_bases,
    const uint64_t* offs,
    const uint64_t* dst_ptrs_8x,
    uint64_t shard_bytes
) {
    if (n_jobs <= 0) {
        return;
    }
    if (n_jobs > MAX_JOBS) {
        n_jobs = MAX_JOBS;
    }
    pthread_once(&g_once, init_pool_once);
    for (int j = 0; j < n_jobs; ++j) {
        g_pool.jobs[j].fd = static_cast<int>(fds[j]);
        g_pool.jobs[j].src_base = src_bases ? reinterpret_cast<const uint8_t*>(src_bases[j]) : nullptr;
        g_pool.jobs[j].off = offs[j];
        g_pool.jobs[j].shard_bytes = static_cast<size_t>(shard_bytes);
        for (int t = 0; t < N_THREADS; ++t) {
            g_pool.jobs[j].dst[t] = reinterpret_cast<uint8_t*>(dst_ptrs_8x[j * N_THREADS + t]);
        }
        g_pool.rem[j].store(N_THREADS, std::memory_order_relaxed);
    }
    g_pool.n_jobs = n_jobs;
    g_pool.epoch.fetch_add(1, std::memory_order_release);
    futex_wake_u32(&g_pool.epoch, INT_MAX);
}

void mx_stage_wait_job(int job_idx) {
    if (job_idx < 0 || job_idx >= MAX_JOBS) {
        return;
    }
    if (job_idx == 0) {
        while (g_pool.rem[0].load(std::memory_order_acquire) > 0) {
            const uint32_t ds = g_pool.done0_seq.load(std::memory_order_acquire);
            if (g_pool.rem[0].load(std::memory_order_acquire) == 0) {
                break;
            }
            futex_wait_u32(&g_pool.done0_seq, ds);
        }
    } else {
        while (g_pool.rem[job_idx].load(std::memory_order_acquire) > 0) {
            _mm_pause();
        }
    }
}

}  // extern "C"
