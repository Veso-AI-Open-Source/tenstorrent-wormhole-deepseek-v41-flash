// SPDX-License-Identifier: Apache-2.0
// mk41 C++ host pager for stage k15_paging_cards (DESIGN 3.6, I2/I7/I8/RV9).
// Compiled into libk15_pager.so and driven from Python during cards runs.

#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <mutex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

static inline void dmk_cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    asm volatile("" ::: "memory");
#endif
}

#include "../paging_proto.hpp"
#include "pc_policy.h"

using namespace mkp;

extern "C" {

struct PagerJob {
    uint32_t slot;
    uint32_t gen;
    uint32_t layer;
    uint32_t expert;
    uint32_t req_seq;
    uint32_t kind;      // K_DEMAND (1) or K_PREFETCH (2)
    uint32_t promoted;  // 1 if promoted before issue
    uint32_t token;
    uint32_t rdy_w0;
    uint32_t rdy_w1;
    uint32_t rdy_w2;
    uint32_t rdy_w3;
};

struct PagerStats {
    uint32_t records;
    uint32_t magic_err;
    uint32_t crc_err;
    uint32_t seq_err;
    uint32_t req_pages;
    uint32_t consumed;
    uint32_t slot_crc_errors;
    uint32_t ready_order_violations;
    uint32_t rv9_violations;
    uint32_t jobs_created;
    uint32_t jobs_issued;
    uint32_t jobs_retired;
    uint32_t cancel_dropped;
    uint32_t cancel_late;
    uint32_t promote_queued;
    uint32_t promote_late;
    uint32_t window_max;
    uint32_t window_refills;
    uint32_t timeouts;
    uint32_t errors;
    uint32_t stopped;
    uint32_t stop_reason;
    uint32_t last_err_code;
    uint32_t last_err_slot;
};

struct MmapFile {
    const uint8_t* ptr = nullptr;
    size_t len = 0;
};

struct EngramMmapSlot {
    int w_fd = -1;
    size_t w_len = 0;
    int s_fd = -1;
    size_t s_len = 0;
    uint64_t w_off = 0;
    uint64_t s_off = 0;
    const uint8_t* w_map = nullptr;
    size_t w_map_len = 0;
    uint64_t w_map_base = 0;
    const uint8_t* s_map = nullptr;
    size_t s_map_len = 0;
    uint64_t s_map_base = 0;
};

static constexpr uint32_t DMK_EG_WORKERS = 15u;  // + caller thread = 16 work-stealing readers (<= 16 physical cores)

struct HostPager {
    uint32_t nslot;
    uint32_t key;
    uint32_t depth;
    uint32_t expected_seq;
    PagerStats st;

    std::deque<PagerJob> q_demand;
    std::deque<PagerJob> q_promoted;
    std::deque<PagerJob> q_prefetch;
    std::deque<PagerJob> inflight;

    std::vector<uint8_t> slot_queued;
    std::vector<uint16_t> last_gen_sent;
    std::vector<uint32_t> exp_crc_a;
    std::vector<uint32_t> exp_crc_b;
    std::vector<uint16_t> exp_crc_gen;

    MmapFile mx_files[40];
    EngramMmapSlot eg_slots[2];

    std::mutex mtx;
    std::mutex stage_exec_mtx;
    std::condition_variable cv_work;
    std::vector<std::thread> workers;
    bool workers_started = false;
    std::atomic<bool> stop_workers{false};
    std::atomic<uint64_t> job_epoch{0};
    std::atomic<uint32_t> done_workers{0};
    std::atomic<uint32_t> sleeping_workers{0};
    const uint8_t* job_src = nullptr;
    uint64_t job_dsts[8]{};

    std::mutex eg_mtx;
    std::mutex eg_exec_mtx;
    std::condition_variable eg_cv;
    std::condition_variable eg_done_cv;
    std::vector<std::thread> eg_workers;
    bool eg_workers_started = false;
    uint64_t eg_epoch = 0ull;
    std::atomic<uint32_t> eg_next{0u};
    std::atomic<uint32_t> eg_done{0u};
    std::atomic<int> eg_err{0};
    const int64_t* eg_rids = nullptr;
    uint8_t* eg_dst = nullptr;

    mutable std::mutex ring_mtx;
    std::condition_variable cv_ring_work;
    std::condition_variable cv_ring_staged;
    std::condition_variable cv_ring_idle;
    std::thread ring_coord_thread;
    bool ring_enabled = false;
    uint32_t ring_cap = 0u;
    uint32_t ring_cursor = 0u;
    uint32_t ring_staging_active = 0u;
    uint32_t ring_staging_req_seq = 0u;
    uint32_t ring_inflight_plus_staged = 0u;
    std::vector<uint64_t> ring_mx_ptrs;
    std::vector<uint64_t> ring_rdy_ptrs;
    std::vector<uint8_t> ring_slot_busy;
    std::deque<std::pair<uint32_t, PagerJob>> q_staged;
    std::deque<std::pair<uint32_t, PagerJob>> inflight_ring;
};

static inline void close_mmap_file(MmapFile& mf) {
    if (mf.ptr != nullptr && mf.len > 0) {
        munmap(const_cast<uint8_t*>(mf.ptr), mf.len);
    }
    mf.ptr = nullptr;
    mf.len = 0;
}

static inline int open_mmap_file(const char* path, MmapFile& out) {
    close_mmap_file(out);
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return -2;
    }
    void* p = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return -3;
    out.ptr = static_cast<const uint8_t*>(p);
    out.len = static_cast<size_t>(st.st_size);
    return 0;
}

static inline bool gen16_newer(uint32_t a, uint32_t b) {
    if (b == 0u) return a != 0u;
    uint32_t d = (a - b) & 0xFFFFu;
    return d > 0u && d < 0x8000u;
}

static inline void fill_ready(PagerJob& j, uint32_t key) {
    j.rdy_w0 = j.gen & 0xFFFFu;
    j.rdy_w1 = ((j.layer & 0xFFFFu) << 16) | (j.expert & 0xFFFFu);
    j.rdy_w2 = j.req_seq;
    j.rdy_w3 = ready_xor(j.rdy_w0, j.rdy_w1, j.rdy_w2, key);
}

static inline void fill_dmk_ready(PagerJob& j) {
    j.rdy_w0 = j.gen & 0xFFFFu;
    j.rdy_w1 = ((j.expert & 0xFFFFu) << 16) | (j.layer & 0xFFFFu);
    j.rdy_w2 = j.req_seq;
    j.rdy_w3 = j.rdy_w0 ^ j.rdy_w1 ^ j.rdy_w2 ^ 0xA5A55A5Au;
}

HostPager* pager_new(uint32_t nslot, uint32_t key, uint32_t depth) {
    HostPager* p = new HostPager();
    p->nslot = nslot;
    p->key = key;
    p->depth = depth ? depth : 2u;
    p->expected_seq = 1u;
    std::memset(&p->st, 0, sizeof(PagerStats));
    p->slot_queued.assign(nslot, 0u);
    p->last_gen_sent.assign(nslot, 0u);
    p->exp_crc_a.assign(nslot, 0u);
    p->exp_crc_b.assign(nslot, 0u);
    p->exp_crc_gen.assign(nslot, 0u);
    return p;
}

void pager_free(HostPager* p) {
    if (!p) return;
    p->stop_workers.store(true, std::memory_order_seq_cst);
    if (p->ring_enabled) {
        {
            std::lock_guard<std::mutex> rlk(p->ring_mtx);
        }
        p->cv_ring_work.notify_all();
        p->cv_ring_staged.notify_all();
        if (p->ring_coord_thread.joinable()) {
            p->ring_coord_thread.join();
        }
        p->ring_enabled = false;
    }
    if (p->workers_started) {
        {
            std::lock_guard<std::mutex> lk(p->mtx);
        }
        p->cv_work.notify_all();
        for (auto& th : p->workers) {
            if (th.joinable()) th.join();
        }
        p->workers.clear();
        p->workers_started = false;
    }
    if (p->eg_workers_started) {
        {
            std::lock_guard<std::mutex> elk(p->eg_mtx);
        }
        p->eg_cv.notify_all();
        for (auto& th : p->eg_workers) {
            if (th.joinable()) th.join();
        }
        p->eg_workers.clear();
        p->eg_workers_started = false;
    }
    for (uint32_t l = 0; l < 40u; ++l) {
        close_mmap_file(p->mx_files[l]);
    }
    for (uint32_t s = 0; s < 2u; ++s) {
        if (p->eg_slots[s].w_map != nullptr && p->eg_slots[s].w_map_len > 0) {
            munmap(const_cast<uint8_t*>(p->eg_slots[s].w_map), p->eg_slots[s].w_map_len);
            p->eg_slots[s].w_map = nullptr;
            p->eg_slots[s].w_map_len = 0;
            p->eg_slots[s].w_map_base = 0;
        }
        if (p->eg_slots[s].s_map != nullptr && p->eg_slots[s].s_map_len > 0) {
            munmap(const_cast<uint8_t*>(p->eg_slots[s].s_map), p->eg_slots[s].s_map_len);
            p->eg_slots[s].s_map = nullptr;
            p->eg_slots[s].s_map_len = 0;
            p->eg_slots[s].s_map_base = 0;
        }
        if (p->eg_slots[s].w_fd >= 0) {
            close(p->eg_slots[s].w_fd);
            p->eg_slots[s].w_fd = -1;
        }
        if (p->eg_slots[s].s_fd >= 0) {
            close(p->eg_slots[s].s_fd);
            p->eg_slots[s].s_fd = -1;
        }
    }
    delete p;
}

void pager_reset(HostPager* p, uint32_t key) {
    std::unique_lock<std::mutex> rlk(p->ring_mtx);
    if (p->ring_enabled) {
        p->cv_ring_idle.wait(rlk, [&] { return p->ring_staging_active == 0u; });
    }
    p->key = key;
    p->expected_seq = 1u;
    std::memset(&p->st, 0, sizeof(PagerStats));
    p->q_demand.clear();
    p->q_promoted.clear();
    p->q_prefetch.clear();
    p->inflight.clear();
    p->q_staged.clear();
    p->inflight_ring.clear();
    p->ring_cursor = 0u;
    p->ring_staging_req_seq = 0u;
    p->ring_inflight_plus_staged = 0u;
    std::fill(p->ring_slot_busy.begin(), p->ring_slot_busy.end(), 0u);
    std::fill(p->slot_queued.begin(), p->slot_queued.end(), 0u);
    std::fill(p->last_gen_sent.begin(), p->last_gen_sent.end(), 0u);
    std::fill(p->exp_crc_a.begin(), p->exp_crc_a.end(), 0u);
    std::fill(p->exp_crc_b.begin(), p->exp_crc_b.end(), 0u);
    std::fill(p->exp_crc_gen.begin(), p->exp_crc_gen.end(), 0u);
}

void pager_set_expected_crc(HostPager* p, uint32_t slot, uint32_t gen, uint32_t a, uint32_t b) {
    if (p && slot < p->nslot) {
        std::lock_guard<std::mutex> rlk(p->ring_mtx);
        p->exp_crc_a[slot] = a;
        p->exp_crc_b[slot] = b;
        p->exp_crc_gen[slot] = (uint16_t)(gen & 0xFFFFu);
    }
}

void pager_seed_slot_gen(HostPager* p, uint32_t slot, uint32_t gen) {
    if (p && slot < p->nslot) {
        std::lock_guard<std::mutex> rlk(p->ring_mtx);
        p->last_gen_sent[slot] = static_cast<uint16_t>(gen & 0xFFFFu);
    }
}

uint32_t pager_feed_record(HostPager* p, const uint32_t* w) {
    std::unique_lock<std::mutex> rlk(p->ring_mtx);
    p->st.records++;
    // Production DMK mk41::Request format (s_policy.hpp: magic_ver = 0x4D4B5201u, entries[0..13] at w[4..31])
    if (w[0] == 0x4D4B5201u || w[0] == 0x4D4B5251u) {
        const uint32_t seq   = w[1];
        const uint32_t tok   = w[2];
        const uint32_t n_ent = (w[3] >> 16) & 0xFFu;
        p->expected_seq = seq + 1u;
        p->st.req_pages++;
        bool enqueued = false;
        for (uint32_t i = 0u; i < n_ent && i < 14u; i++) {
            const uint32_t e0 = w[4u + 2u * i];
            const uint32_t e1 = w[4u + 2u * i + 1u];
            const uint32_t ekind  = e0 & 0xFFu;
            const uint32_t elayer = (e0 >> 8) & 0xFFu;
            const uint32_t eexp   = e0 >> 16;
            const uint32_t eslot  = e1 & 0xFFFFu;
            const uint32_t egen   = e1 >> 16;
            if (eslot >= p->nslot) {
                p->st.rv9_violations++;
                continue;
            }
            if (ekind == E_DEMAND) {
                if (p->slot_queued[eslot]) {
                    p->st.rv9_violations++;
                }
                PagerJob j{};
                j.slot = eslot;
                j.gen = egen;
                j.layer = elayer;
                j.expert = eexp;
                j.req_seq = seq;
                j.kind = K_DEMAND;
                j.promoted = 0u;
                j.token = tok;
                fill_dmk_ready(j);
                p->q_demand.push_back(j);
                p->slot_queued[eslot] = 1u;
                p->st.jobs_created++;
                enqueued = true;
            } else if (ekind == E_PREFETCH) {
                if (p->slot_queued[eslot]) {
                    p->st.rv9_violations++;
                }
                PagerJob j{};
                j.slot = eslot;
                j.gen = egen;
                j.layer = elayer;
                j.expert = eexp;
                j.req_seq = seq;
                j.kind = K_PREFETCH;
                j.promoted = 0u;
                j.token = tok;
                fill_dmk_ready(j);
                p->q_prefetch.push_back(j);
                p->slot_queued[eslot] = 1u;
                p->st.jobs_created++;
                enqueued = true;
            } else if (ekind == E_PROMOTE) {
                bool found = false;
                for (auto it = p->q_prefetch.begin(); it != p->q_prefetch.end(); ++it) {
                    if (it->slot == eslot && it->gen == egen) {
                        PagerJob j = *it;
                        p->q_prefetch.erase(it);
                        j.promoted = 1u;
                        p->q_promoted.push_back(j);
                        p->st.promote_queued++;
                        found = true;
                        enqueued = true;
                        break;
                    }
                }
                if (!found) {
                    p->st.promote_late++;
                }
            } else if (ekind == E_CANCEL) {
                bool found = false;
                for (auto it = p->q_prefetch.begin(); it != p->q_prefetch.end(); ++it) {
                    if (it->slot == eslot && it->gen == egen) {
                        p->q_prefetch.erase(it);
                        p->slot_queued[eslot] = 0u;
                        p->st.cancel_dropped++;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    p->st.cancel_late++;
                }
            }
        }
        if (p->ring_enabled && enqueued) {
            rlk.unlock();
            p->cv_ring_work.notify_one();
        }
        return 0u;
    }
    if (w[0] != REC_MAGIC) {
        p->st.magic_err++;
        return 1u;
    }
    if (w[REC_CRC_W] != rec_crc(w)) {
        p->st.crc_err++;
        return 2u;
    }
    const uint32_t kind = w[1] & 0xFFu;
    const uint32_t seq  = w[2];
    const uint32_t tok  = w[3];
    if (seq != p->expected_seq) {
        p->st.seq_err++;
    }
    p->expected_seq = seq + 1u;

    const uint32_t n_ent = w[4] >> 16;

    if (kind == R_HELLO) {
        return 0u;
    } else if (kind == R_REQUEST) {
        p->st.req_pages++;
        for (uint32_t i = 0u; i < n_ent && i < MAX_ENTRIES; i++) {
            const uint32_t e0 = w[REC_PAYLOAD0 + 2u * i];
            const uint32_t e1 = w[REC_PAYLOAD0 + 2u * i + 1u];
            const uint32_t ekind  = e0 & 0xFFu;
            const uint32_t elayer = (e0 >> 8) & 0xFFu;
            const uint32_t eexp   = e0 >> 16;
            const uint32_t eslot  = e1 & 0xFFFFu;
            const uint32_t egen   = e1 >> 16;

            if (eslot >= p->nslot) {
                p->st.rv9_violations++;
                continue;
            }
            if (ekind == E_DEMAND) {
                if (p->slot_queued[eslot]) {
                    p->st.rv9_violations++;
                }
                PagerJob j{};
                j.slot = eslot;
                j.gen = egen;
                j.layer = elayer;
                j.expert = eexp;
                j.req_seq = seq;
                j.kind = K_DEMAND;
                j.promoted = 0u;
                j.token = tok;
                fill_ready(j, p->key);
                p->q_demand.push_back(j);
                p->slot_queued[eslot] = 1u;
                p->st.jobs_created++;
            } else if (ekind == E_PREFETCH) {
                if (p->slot_queued[eslot]) {
                    p->st.rv9_violations++;
                }
                PagerJob j{};
                j.slot = eslot;
                j.gen = egen;
                j.layer = elayer;
                j.expert = eexp;
                j.req_seq = seq;
                j.kind = K_PREFETCH;
                j.promoted = 0u;
                j.token = tok;
                fill_ready(j, p->key);
                p->q_prefetch.push_back(j);
                p->slot_queued[eslot] = 1u;
                p->st.jobs_created++;
            } else if (ekind == E_PROMOTE) {
                bool found = false;
                for (auto it = p->q_prefetch.begin(); it != p->q_prefetch.end(); ++it) {
                    if (it->slot == eslot && it->gen == egen) {
                        PagerJob j = *it;
                        p->q_prefetch.erase(it);
                        j.promoted = 1u;
                        p->q_promoted.push_back(j);
                        p->st.promote_queued++;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    p->st.promote_late++;
                }
            } else if (ekind == E_CANCEL) {
                bool found = false;
                for (auto it = p->q_prefetch.begin(); it != p->q_prefetch.end(); ++it) {
                    if (it->slot == eslot && it->gen == egen) {
                        p->q_prefetch.erase(it);
                        p->slot_queued[eslot] = 0u;
                        p->st.cancel_dropped++;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    p->st.cancel_late++;
                }
            }
        }
    } else if (kind == R_CONSUMED) {
        p->st.consumed++;
        const uint32_t s   = w[REC_PAYLOAD0 + 0u];
        const uint32_t gen = w[REC_PAYLOAD0 + 1u] & 0xFFFFu;
        const uint32_t got_a = w[REC_PAYLOAD0 + 3u];
        const uint32_t got_b = w[REC_PAYLOAD0 + 4u];
        if (s < p->nslot && p->exp_crc_gen[s] == gen) {
            if (got_a != p->exp_crc_a[s] || got_b != p->exp_crc_b[s]) {
                p->st.slot_crc_errors++;
            }
        } else {
            p->st.slot_crc_errors++;
        }
    } else if (kind == R_TIMEOUT) {
        p->st.timeouts++;
    } else if (kind == R_ERROR) {
        p->st.errors++;
        p->st.last_err_code = w[REC_PAYLOAD0 + 0u];
        p->st.last_err_slot = w[REC_PAYLOAD0 + 1u];
    } else if (kind == R_STOPPED) {
        p->st.stopped++;
        p->st.stop_reason = w[REC_PAYLOAD0 + 0u];
    }
    return 0u;
}

uint32_t pager_has_queued(const HostPager* p) {
    std::lock_guard<std::mutex> rlk(p->ring_mtx);
    return (uint32_t)(p->q_demand.size() + p->q_promoted.size() + p->q_prefetch.size());
}

uint32_t pager_urgent_queued(const HostPager* p) {
    std::lock_guard<std::mutex> rlk(p->ring_mtx);
    return (uint32_t)(p->q_demand.size() + p->q_promoted.size());
}

uint32_t pager_inflight_count(const HostPager* p) {
    std::lock_guard<std::mutex> rlk(p->ring_mtx);
    if (p->ring_enabled) {
        return (uint32_t)p->inflight_ring.size();
    }
    return (uint32_t)p->inflight.size();
}

uint32_t pager_min_active_req_seq(const HostPager* p, uint32_t* out_min_seq) {
    if (!p || !out_min_seq) {
        return 0u;
    }
    std::lock_guard<std::mutex> rlk(p->ring_mtx);
    bool found = false;
    uint32_t best = 0xFFFFFFFFu;
    auto consider = [&](uint32_t seq) {
        if (!found || seq < best) {
            best = seq;
            found = true;
        }
    };
    for (const auto& j : p->q_demand) consider(j.req_seq);
    for (const auto& j : p->q_promoted) consider(j.req_seq);
    for (const auto& j : p->q_prefetch) consider(j.req_seq);
    for (const auto& j : p->inflight) consider(j.req_seq);
    if (p->ring_enabled) {
        if (p->ring_staging_active) consider(p->ring_staging_req_seq);
        for (const auto& pr : p->q_staged) consider(pr.second.req_seq);
        for (const auto& pr : p->inflight_ring) consider(pr.second.req_seq);
    }
    *out_min_seq = found ? best : 0u;
    return found ? 1u : 0u;
}

uint32_t pager_pop_job(HostPager* p, PagerJob* out_job) {
    std::lock_guard<std::mutex> rlk(p->ring_mtx);
    if (p->inflight.size() >= p->depth) {
        return 0u;
    }
    PagerJob j{};
    if (!p->q_demand.empty()) {
        j = p->q_demand.front();
        p->q_demand.pop_front();
    } else if (!p->q_promoted.empty()) {
        j = p->q_promoted.front();
        p->q_promoted.pop_front();
    } else if (!p->q_prefetch.empty()) {
        j = p->q_prefetch.front();
        p->q_prefetch.pop_front();
    } else {
        return 0u;
    }

    p->slot_queued[j.slot] = 0u;
    if (!gen16_newer(j.gen, p->last_gen_sent[j.slot])) {
        p->st.ready_order_violations++;
    }
    p->last_gen_sent[j.slot] = (uint16_t)(j.gen & 0xFFFFu);

    p->inflight.push_back(j);
    if (p->inflight.size() > p->st.window_max) {
        p->st.window_max = (uint32_t)p->inflight.size();
    }
    p->st.jobs_issued++;
    *out_job = j;
    return 1u;
}

uint32_t pager_retire_oldest(HostPager* p, PagerJob* out_job) {
    std::unique_lock<std::mutex> rlk(p->ring_mtx);
    if (p->ring_enabled) {
        if (p->inflight_ring.empty()) {
            return 0u;
        }
        auto pr = p->inflight_ring.front();
        p->inflight_ring.pop_front();
        p->ring_slot_busy[pr.first] = 0u;
        if (p->ring_inflight_plus_staged > 0u) {
            p->ring_inflight_plus_staged--;
        }
        p->st.jobs_retired++;
        const bool has_q = !(p->q_demand.empty() && p->q_promoted.empty() && p->q_prefetch.empty());
        if (has_q) {
            p->st.window_refills++;
        }
        if (out_job) {
            *out_job = pr.second;
        }
        rlk.unlock();
        p->cv_ring_work.notify_one();
        return 1u;
    }
    if (p->inflight.empty()) {
        return 0u;
    }
    PagerJob j = p->inflight.front();
    p->inflight.pop_front();
    p->st.jobs_retired++;
    if (!(p->q_demand.empty() && p->q_promoted.empty() && p->q_prefetch.empty())) {
        p->st.window_refills++;
    }
    if (out_job) {
        *out_job = j;
    }
    return 1u;
}

void pager_get_stats(HostPager* p, PagerStats* out_st) {
    std::lock_guard<std::mutex> rlk(p->ring_mtx);
    *out_st = p->st;
}

void pager_stripe_sums(
    const uint32_t* slot_words, uint32_t pps, uint32_t pw,
    uint32_t ncons, uint32_t cpages, uint32_t cstride,
    uint32_t* out_a, uint32_t* out_b
) {
    const uint32_t np = (cpages < pps) ? cpages : pps;
    const uint32_t st = cstride ? cstride : 1u;
    const uint32_t nc = ncons ? ncons : 1u;
    uint32_t tot_a = 0u, tot_b = 0u;
    for (uint32_t c = 0u; c < nc; c++) {
        uint32_t a = 0u, b = 0u;
        for (uint32_t pg = c; pg < np; pg += nc) {
            const uint32_t* page = slot_words + (size_t)pg * pw;
            for (uint32_t w = 0u; w < pw; w += st) {
                a += page[w];
                b += a;
            }
        }
        tot_a += a;
        tot_b += b;
    }
    *out_a = tot_a;
    *out_b = tot_b;
}

static constexpr size_t DMK_MX_HDR_BYTES = 40960ull;
static constexpr size_t DMK_MX_SHARD_BYTES = 2350080ull;  // 540 * 4352 B per chip
static constexpr size_t DMK_MX_REC_BYTES = 18800640ull;   // 8 * 540 * 4352 B
static constexpr uint32_t DMK_BG_WORKERS = 7u;            // 7 helpers (1 shard each) + caller (1 shard) = 8 threads

static inline void ensure_stage_workers(HostPager* p) {
    if (p->workers_started) return;
    p->workers.reserve(DMK_BG_WORKERS);
    for (uint32_t w = 0u; w < DMK_BG_WORKERS; ++w) {
        p->workers.emplace_back([p, w]() {
            uint64_t seen_epoch = 0ull;
            for (;;) {
                uint64_t cur = p->job_epoch.load(std::memory_order_acquire);
                if (cur == seen_epoch && !p->stop_workers.load(std::memory_order_relaxed)) {
                    for (uint32_t sp = 0u; sp < 4000u; ++sp) {
                        dmk_cpu_relax();
                        cur = p->job_epoch.load(std::memory_order_acquire);
                        if (cur != seen_epoch || p->stop_workers.load(std::memory_order_relaxed)) {
                            break;
                        }
                    }
                }
                if (cur == seen_epoch && !p->stop_workers.load(std::memory_order_relaxed)) {
                    std::unique_lock<std::mutex> lk(p->mtx);
                    p->sleeping_workers.fetch_add(1u, std::memory_order_seq_cst);
                    p->cv_work.wait(lk, [&] {
                        return p->stop_workers.load(std::memory_order_seq_cst) ||
                               p->job_epoch.load(std::memory_order_seq_cst) != seen_epoch;
                    });
                    p->sleeping_workers.fetch_sub(1u, std::memory_order_relaxed);
                    cur = p->job_epoch.load(std::memory_order_acquire);
                }
                if (p->stop_workers.load(std::memory_order_acquire)) return;
                seen_epoch = cur;
                const uint8_t* src_local = p->job_src;
                const uint32_t s0 = 1u + w;
                std::memcpy(reinterpret_cast<void*>(p->job_dsts[s0]),
                            src_local + static_cast<size_t>(s0) * DMK_MX_SHARD_BYTES, DMK_MX_SHARD_BYTES);
                p->done_workers.fetch_add(1u, std::memory_order_release);
            }
        });
    }
    p->workers_started = true;
}

int pager_open_mx_store(HostPager* p, const char* mx_dir) {
    if (!p || !mx_dir) return -1;
    char path[512];
    for (uint32_t l = 0u; l < 40u; ++l) {
        std::snprintf(path, sizeof(path), "%s/L%02u.mx", mx_dir, l);
        int rc = open_mmap_file(path, p->mx_files[l]);
        if (rc != 0) return rc * 100 - static_cast<int>(l);
        if (p->mx_files[l].len < DMK_MX_HDR_BYTES + 384ull * DMK_MX_REC_BYTES) {
            return -400 - static_cast<int>(l);
        }
    }
    return 0;
}

int pager_open_mx_store_fast(HostPager* p, const char* mx_dir, int populate_ptes) {
    int rc = pager_open_mx_store(p, mx_dir);
    if (rc != 0) return rc;
    if (populate_ptes) {
        std::vector<std::thread> pop_threads;
        pop_threads.reserve(8);
        for (uint32_t t = 0u; t < 8u; ++t) {
            pop_threads.emplace_back([p, t]() {
                for (uint32_t l = t * 5u; l < (t + 1u) * 5u; ++l) {
                    const MmapFile& mf = p->mx_files[l];
                    if (!mf.ptr || mf.len == 0) continue;
                    // MADV_POPULATE_READ == 22 on Linux 5.14+; fallback touches 1 byte per 4 KiB page
                    if (madvise(const_cast<uint8_t*>(mf.ptr), mf.len, 22) != 0) {
                        volatile uint8_t acc = 0;
                        for (size_t off = 0; off < mf.len; off += 4096ull) {
                            acc = static_cast<uint8_t>(acc ^ mf.ptr[off]);
                        }
                        (void)acc;
                    }
                }
            });
        }
        for (auto& th : pop_threads) {
            if (th.joinable()) th.join();
        }
    }
    return 0;
}

const void* pager_mx_expert_ptr(const HostPager* p, uint32_t layer, uint32_t expert) {
    if (!p || layer >= 40u || expert >= 384u) return nullptr;
    const MmapFile& mf = p->mx_files[layer];
    if (!mf.ptr) return nullptr;
    const size_t off = DMK_MX_HDR_BYTES + static_cast<size_t>(expert) * DMK_MX_REC_BYTES;
    if (off + DMK_MX_REC_BYTES > mf.len) return nullptr;
    return mf.ptr + off;
}

int pager_copy_mx_expert(const HostPager* p, uint32_t layer, uint32_t expert, void* dst) {
    const void* src = pager_mx_expert_ptr(p, layer, expert);
    if (!src || !dst) return -1;
    std::memcpy(dst, src, DMK_MX_REC_BYTES);
    return 0;
}

static inline int stage_mx_shards_locked(HostPager* p, uint32_t layer, uint32_t expert, const uint64_t* dst_ptrs_8) {
    const uint8_t* src = static_cast<const uint8_t*>(pager_mx_expert_ptr(p, layer, expert));
    if (!src || !dst_ptrs_8) return -1;
    std::lock_guard<std::mutex> slk(p->stage_exec_mtx);
    ensure_stage_workers(p);
    p->job_src = src;
    for (uint32_t c = 0u; c < 8u; ++c) {
        p->job_dsts[c] = dst_ptrs_8[c];
    }
    p->done_workers.store(0u, std::memory_order_relaxed);
    p->job_epoch.fetch_add(1ull, std::memory_order_seq_cst);
    if (p->sleeping_workers.load(std::memory_order_seq_cst) > 0u) {
        std::lock_guard<std::mutex> lk(p->mtx);
        p->cv_work.notify_all();
    }
    std::memcpy(reinterpret_cast<void*>(dst_ptrs_8[0]), src, DMK_MX_SHARD_BYTES);
    while (p->done_workers.load(std::memory_order_acquire) < DMK_BG_WORKERS) {
        dmk_cpu_relax();
    }
    return 0;
}

int pager_stage_mx_shards(HostPager* p, uint32_t layer, uint32_t expert, const uint64_t* dst_ptrs_8) {
    return stage_mx_shards_locked(p, layer, expert, dst_ptrs_8);
}

int pager_register_stage_ring(
    HostPager* p, uint32_t ring_cap,
    const uint64_t* mx_ptrs_flat, const uint64_t* rdy_ptrs_flat
) {
    if (!p || ring_cap == 0u || (ring_cap & (ring_cap - 1u)) != 0u || !mx_ptrs_flat || !rdy_ptrs_flat) {
        return -1;
    }
    if (p->ring_enabled) return 0;
    {
        std::lock_guard<std::mutex> slk(p->stage_exec_mtx);
        ensure_stage_workers(p);
    }
    p->ring_cap = ring_cap;
    p->ring_cursor = 0u;
    p->ring_staging_active = 0u;
    p->ring_inflight_plus_staged = 0u;
    p->ring_mx_ptrs.assign(mx_ptrs_flat, mx_ptrs_flat + static_cast<size_t>(ring_cap) * 8ull);
    p->ring_rdy_ptrs.assign(rdy_ptrs_flat, rdy_ptrs_flat + static_cast<size_t>(ring_cap) * 8ull);
    p->ring_slot_busy.assign(ring_cap, 0u);
    p->ring_enabled = true;

    p->ring_coord_thread = std::thread([p]() {
        for (;;) {
            PagerJob j{};
            uint32_t ridx = 0u;
            {
                std::unique_lock<std::mutex> rlk(p->ring_mtx);
                p->cv_ring_work.wait(rlk, [&] {
                    if (p->stop_workers.load(std::memory_order_seq_cst)) return true;
                    const bool has_q = !(p->q_demand.empty() && p->q_promoted.empty() && p->q_prefetch.empty());
                    if (!has_q) return false;
                    if (p->ring_inflight_plus_staged >= p->depth) return false;
                    const uint32_t cand = p->ring_cursor & (p->ring_cap - 1u);
                    return p->ring_slot_busy[cand] == 0u;
                });
                if (p->stop_workers.load(std::memory_order_seq_cst)) return;

                if (!p->q_demand.empty()) {
                    j = p->q_demand.front();
                    p->q_demand.pop_front();
                } else if (!p->q_promoted.empty()) {
                    j = p->q_promoted.front();
                    p->q_promoted.pop_front();
                } else {
                    j = p->q_prefetch.front();
                    p->q_prefetch.pop_front();
                }
                p->slot_queued[j.slot] = 0u;
                if (!gen16_newer(j.gen, p->last_gen_sent[j.slot])) {
                    p->st.ready_order_violations++;
                }
                p->last_gen_sent[j.slot] = static_cast<uint16_t>(j.gen & 0xFFFFu);

                ridx = p->ring_cursor & (p->ring_cap - 1u);
                p->ring_cursor++;
                p->ring_slot_busy[ridx] = 1u;
                p->ring_staging_active = 1u;
                p->ring_staging_req_seq = j.req_seq;
                p->ring_inflight_plus_staged++;
                if (p->ring_inflight_plus_staged > p->st.window_max) {
                    p->st.window_max = p->ring_inflight_plus_staged;
                }
                p->st.jobs_issued++;
            }

            // Stage all 8 MX shards + 8 READY words in parallel outside ring_mtx!
            const uint64_t* mx_dsts = &p->ring_mx_ptrs[static_cast<size_t>(ridx) * 8ull];
            const uint64_t* rdy_dsts = &p->ring_rdy_ptrs[static_cast<size_t>(ridx) * 8ull];
            stage_mx_shards_locked(p, j.layer, j.expert, mx_dsts);
            for (uint32_t c = 0u; c < 8u; ++c) {
                uint32_t* rv = reinterpret_cast<uint32_t*>(rdy_dsts[c]);
                rv[0] = j.rdy_w0;
                rv[1] = j.rdy_w1;
                rv[2] = j.rdy_w2;
                rv[3] = j.rdy_w3;
            }

            {
                std::lock_guard<std::mutex> rlk(p->ring_mtx);
                p->ring_slot_busy[ridx] = 2u;
                p->ring_staging_active = 0u;
                p->q_staged.emplace_back(ridx, j);
            }
            p->cv_ring_staged.notify_one();
            p->cv_ring_idle.notify_all();
        }
    });
    return 0;
}

uint32_t pager_has_pending_ring(HostPager* p) {
    if (!p || !p->ring_enabled) return 0u;
    std::lock_guard<std::mutex> rlk(p->ring_mtx);
    return static_cast<uint32_t>(
        p->q_demand.size() + p->q_promoted.size() + p->q_prefetch.size() + p->q_staged.size() + p->ring_staging_active
    );
}

uint32_t pager_pop_staged_job(HostPager* p, PagerJob* out_job, uint32_t* out_ridx) {
    if (!p || !p->ring_enabled || !out_job || !out_ridx) return 0u;
    std::unique_lock<std::mutex> rlk(p->ring_mtx);
    p->cv_ring_staged.wait(rlk, [&] {
        if (!p->q_staged.empty() || p->stop_workers.load(std::memory_order_seq_cst)) return true;
        if (p->ring_staging_active != 0u) return false;
        const bool has_q = !(p->q_demand.empty() && p->q_promoted.empty() && p->q_prefetch.empty());
        if (!has_q) return true;
        const uint32_t cand = p->ring_cursor & (p->ring_cap - 1u);
        const bool can_stage = (p->ring_inflight_plus_staged < p->depth) && (p->ring_slot_busy[cand] == 0u);
        return !can_stage;
    });
    if (p->q_staged.empty()) {
        return 0u;
    }
    auto pr = p->q_staged.front();
    p->q_staged.pop_front();
    p->ring_slot_busy[pr.first] = 3u;
    p->inflight_ring.push_back(pr);
    *out_ridx = pr.first;
    *out_job = pr.second;
    return 1u;
}

static inline int open_engram_fd(const char* path, int& out_fd, size_t& out_len) {
    if (out_fd >= 0) {
        close(out_fd);
        out_fd = -1;
    }
    out_len = 0;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return -2;
    }
#ifdef POSIX_FADV_RANDOM
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
    out_fd = fd;
    out_len = static_cast<size_t>(st.st_size);
    return 0;
}

static inline bool pread_exact(int fd, void* buf, size_t count, uint64_t offset) {
    uint8_t* dst = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < count) {
        ssize_t r = ::pread(fd, dst + done, count - done, static_cast<off_t>(offset + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

static inline int fetch_one_engram_row(const EngramMmapSlot& es, int64_t rid, uint8_t* dst264) {
    if (rid < 0) {
        std::memset(dst264, 0, 264u);
        return 0;
    }
    const uint64_t wo = es.w_off + static_cast<uint64_t>(rid) * 256ull;
    const uint64_t so = es.s_off + static_cast<uint64_t>(rid) * 8ull;
    if (wo + 256ull > es.w_len || so + 8ull > es.s_len) return -3;
    if (es.w_map != nullptr && wo >= es.w_map_base && (wo - es.w_map_base + 256ull) <= es.w_map_len) {
        std::memcpy(dst264, es.w_map + (wo - es.w_map_base), 256u);
    } else {
        if (!pread_exact(es.w_fd, dst264, 256u, wo)) return -4;
    }
    if (es.s_map != nullptr && so >= es.s_map_base && (so - es.s_map_base + 8ull) <= es.s_map_len) {
        std::memcpy(dst264 + 256u, es.s_map + (so - es.s_map_base), 8u);
    } else {
        if (!pread_exact(es.s_fd, dst264 + 256u, 8u, so)) return -5;
    }
    return 0;
}

static inline void drain_eg_rows(HostPager* p) {
    for (;;) {
        const uint32_t idx = p->eg_next.fetch_add(1u, std::memory_order_relaxed);
        if (idx >= 48u) break;
        const uint32_t slot = (idx >= 24u) ? 1u : 0u;
        const int rc = fetch_one_engram_row(p->eg_slots[slot], p->eg_rids[idx], p->eg_dst + idx * 264ull);
        if (rc != 0) {
            p->eg_err.store(rc, std::memory_order_relaxed);
        }
    }
}

static inline void ensure_eg_workers(HostPager* p) {
    if (p->eg_workers_started) return;
    p->eg_workers.reserve(DMK_EG_WORKERS);
    for (uint32_t w = 0u; w < DMK_EG_WORKERS; ++w) {
        p->eg_workers.emplace_back([p]() {
            uint64_t seen_ep = 0ull;
            for (;;) {
                {
                    std::unique_lock<std::mutex> elk(p->eg_mtx);
                    p->eg_cv.wait(elk, [&] {
                        return p->stop_workers.load(std::memory_order_relaxed) || p->eg_epoch != seen_ep;
                    });
                    if (p->stop_workers.load(std::memory_order_relaxed)) return;
                    seen_ep = p->eg_epoch;
                }
                drain_eg_rows(p);
                if (p->eg_done.fetch_add(1u, std::memory_order_acq_rel) + 1u == DMK_EG_WORKERS) {
                    std::lock_guard<std::mutex> elk(p->eg_mtx);
                    p->eg_done_cv.notify_one();
                }
            }
        });
    }
    p->eg_workers_started = true;
}

static inline void unmap_engram_ptr(const uint8_t*& ptr, size_t& len, uint64_t& base) {
    if (ptr != nullptr && len > 0) {
        munmap(const_cast<uint8_t*>(ptr), len);
        ptr = nullptr;
        len = 0;
        base = 0;
    }
}

static inline void mmap_engram_fd(
    int fd, size_t file_len, uint64_t off,
    const uint8_t*& map_out, size_t& len_out, uint64_t& base_out
) {
    if (off >= file_len) return;
    const uint64_t aligned_off = off & ~4095ull;
    const size_t map_len = file_len - static_cast<size_t>(aligned_off);
    void* mp = mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, static_cast<off_t>(aligned_off));
    if (mp != MAP_FAILED) {
#ifdef MADV_RANDOM
        (void)madvise(mp, map_len, MADV_RANDOM);
#endif
        map_out = static_cast<const uint8_t*>(mp);
        len_out = map_len;
        base_out = aligned_off;
    }
}

int pager_open_engram_slot(
    HostPager* p, uint32_t slot,
    const char* w_path, uint64_t w_off,
    const char* s_path, uint64_t s_off
) {
    if (!p || slot >= 2u || !w_path || !s_path) return -1;
    EngramMmapSlot& es = p->eg_slots[slot];
    unmap_engram_ptr(es.w_map, es.w_map_len, es.w_map_base);
    unmap_engram_ptr(es.s_map, es.s_map_len, es.s_map_base);
    int rw = open_engram_fd(w_path, es.w_fd, es.w_len);
    if (rw != 0) return rw;
    int rs = open_engram_fd(s_path, es.s_fd, es.s_len);
    if (rs != 0) return rs - 10;
    es.w_off = w_off;
    es.s_off = s_off;
    mmap_engram_fd(es.w_fd, es.w_len, w_off, es.w_map, es.w_map_len, es.w_map_base);
    mmap_engram_fd(es.s_fd, es.s_len, s_off, es.s_map, es.s_map_len, es.s_map_base);
    return 0;
}

int pager_fetch_engram_24(const HostPager* p, uint32_t slot, const int64_t* row_ids_24, void* dst_6336) {
    if (!p || slot >= 2u || !row_ids_24 || !dst_6336) return -1;
    const EngramMmapSlot& es = p->eg_slots[slot];
    if (es.w_fd < 0 || es.s_fd < 0) return -2;
    uint8_t* out = static_cast<uint8_t*>(dst_6336);
    for (uint32_t r = 0u; r < 24u; ++r) {
        const int rc = fetch_one_engram_row(es, row_ids_24[r], out + r * 264ull);
        if (rc != 0) return rc;
    }
    return 0;
}

int pager_fetch_engram_both_48(HostPager* p, const int64_t* row_ids_48, void* dst_12672) {
    if (!p || !row_ids_48 || !dst_12672) return -1;
    const EngramMmapSlot& es0 = p->eg_slots[0];
    const EngramMmapSlot& es1 = p->eg_slots[1];
    if (es0.w_fd < 0 || es0.s_fd < 0 || es1.w_fd < 0 || es1.s_fd < 0) {
        return -2;
    }
    if (es0.w_map != nullptr && es0.s_map != nullptr &&
        es1.w_map != nullptr && es1.s_map != nullptr) {
        uint8_t* out = static_cast<uint8_t*>(dst_12672);
        for (uint32_t r = 0u; r < 48u; ++r) {
            const EngramMmapSlot& es = (r < 24u) ? es0 : es1;
            const int rc = fetch_one_engram_row(es, row_ids_48[r], out + r * 264ull);
            if (rc != 0) return rc;
        }
        return 0;
    }
    std::lock_guard<std::mutex> xlk(p->eg_exec_mtx);
    ensure_eg_workers(p);
    {
        std::lock_guard<std::mutex> elk(p->eg_mtx);
        p->eg_rids = row_ids_48;
        p->eg_dst = static_cast<uint8_t*>(dst_12672);
        p->eg_next.store(0u, std::memory_order_relaxed);
        p->eg_err.store(0, std::memory_order_relaxed);
        p->eg_done.store(0u, std::memory_order_relaxed);
        ++p->eg_epoch;
    }
    p->eg_cv.notify_all();
    drain_eg_rows(p);
    if (p->eg_done.load(std::memory_order_acquire) < DMK_EG_WORKERS) {
        std::unique_lock<std::mutex> elk(p->eg_mtx);
        p->eg_done_cv.wait(elk, [&] { return p->eg_done.load(std::memory_order_acquire) == DMK_EG_WORKERS; });
    }
    return p->eg_err.load(std::memory_order_relaxed);
}

} // extern "C"
