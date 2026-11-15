#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <immintrin.h>
#include <omp.h>
#include <vector>
#include <atomic>

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

extern "C" {

struct CopyJobDesc {
    const char* src_path;
    uint64_t src_offset;
    uint64_t nbytes;
    const char* dst_path;
};

struct LoadBatchStats {
    double load_s;
    double populate_s;
    uint64_t total_bytes;
    uint64_t pages_total;
    uint64_t pages_resident;
    int64_t majflt_populate;
    int populate_ok;
    int odirect_used;
    int err_code;
};

struct Stripe {
    int job_idx;
    uint64_t dst_off;
    uint64_t len;
};


int populate_and_verify_mmap(
    void* addr,
    uint64_t nbytes,
    uint64_t* out_pages_total,
    uint64_t* out_pages_res
) {
    if (!addr || nbytes == 0) return -1;
    int rc = madvise(addr, (size_t)nbytes, MADV_POPULATE_READ);
    madvise(addr, (size_t)nbytes, MADV_WILLNEED);
    long page_sz = sysconf(_SC_PAGESIZE);
    uint64_t npages = (nbytes + page_sz - 1) / page_sz;
    std::vector<unsigned char> vec(npages, 0);
    if (mincore(addr, (size_t)nbytes, vec.data()) != 0) {
        return -2;
    }
    uint64_t in_cnt = 0;
    for (uint64_t p = 0; p < npages; ++p) {
        in_cnt += (vec[p] & 1);
    }
    *out_pages_total = npages;
    *out_pages_res = in_cnt;
    return (rc == 0 && in_cnt == npages) ? 0 : -3;
}

int odirect_load_batch(
    int n_jobs,
    const CopyJobDesc* jobs,
    int n_threads,
    uint64_t stripe_bytes,
    LoadBatchStats* out_stats
) {
    memset(out_stats, 0, sizeof(LoadBatchStats));
    if (n_jobs <= 0) return 0;
    if (stripe_bytes < 4096) stripe_bytes = 16ULL << 20;
    stripe_bytes &= ~4095ULL;

    struct timespec t0, t1, t2;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    std::vector<uint8_t*> dst_maps(n_jobs, nullptr);
    std::vector<int> dst_fds(n_jobs, -1);
    std::vector<Stripe> stripes;
    uint64_t total_bytes = 0;

    for (int j = 0; j < n_jobs; ++j) {
        uint64_t nb = jobs[j].nbytes;
        total_bytes += nb;
        int fd = open(jobs[j].dst_path, O_CREAT | O_RDWR | O_TRUNC, 0644);
        if (fd < 0) {
            out_stats->err_code = errno ? errno : -1;
            for (int k = 0; k < j; ++k) {
                if (dst_maps[k]) munmap(dst_maps[k], jobs[k].nbytes);
                if (dst_fds[k] >= 0) close(dst_fds[k]);
            }
            return -1;
        }
        if (nb > 0 && ftruncate(fd, (off_t)nb) != 0) {
            out_stats->err_code = errno ? errno : -2;
            close(fd);
            for (int k = 0; k < j; ++k) {
                if (dst_maps[k]) munmap(dst_maps[k], jobs[k].nbytes);
                if (dst_fds[k] >= 0) close(dst_fds[k]);
            }
            return -2;
        }
        uint8_t* mp = nullptr;
        if (nb > 0) {
            mp = (uint8_t*)mmap(nullptr, nb, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (mp == MAP_FAILED) {
                out_stats->err_code = errno ? errno : -3;
                close(fd);
                for (int k = 0; k < j; ++k) {
                    if (dst_maps[k]) munmap(dst_maps[k], jobs[k].nbytes);
                    if (dst_fds[k] >= 0) close(dst_fds[k]);
                }
                return -3;
            }
        }
        dst_fds[j] = fd;
        dst_maps[j] = mp;

        uint64_t off = 0;
        while (off < nb) {
            uint64_t chunk = (nb - off > stripe_bytes) ? stripe_bytes : (nb - off);
            stripes.push_back(Stripe{j, off, chunk});
            off += chunk;
        }
    }

    std::atomic<int> any_err{0};
    std::atomic<int> odirect_flag{1};
    int n_stripes = (int)stripes.size();
    if (n_threads <= 0) n_threads = 16;

    #pragma omp parallel num_threads(n_threads)
    {
        uint64_t buf_cap = stripe_bytes + 8192;
        uint8_t* bounce = nullptr;
        if (posix_memalign((void**)&bounce, 4096, buf_cap) != 0) {
            any_err.store(-10);
        }
        int cur_job = -1;
        int src_fd = -1;
        bool cur_odirect = false;

        #pragma omp for schedule(dynamic, 1)
        for (int s = 0; s < n_stripes; ++s) {
            if (any_err.load(std::memory_order_relaxed) != 0) continue;
            const Stripe& st = stripes[s];
            if (st.job_idx != cur_job) {
                if (src_fd >= 0) close(src_fd);
                cur_job = st.job_idx;
                src_fd = open(jobs[cur_job].src_path, O_RDONLY | O_DIRECT);
                if (src_fd >= 0) {
                    cur_odirect = true;
                } else {
                    src_fd = open(jobs[cur_job].src_path, O_RDONLY);
                    cur_odirect = false;
                    odirect_flag.store(0);
                }
                if (src_fd < 0) {
                    any_err.store(errno ? errno : -11);
                    continue;
                }
            }

            uint64_t exact_src_off = jobs[cur_job].src_offset + st.dst_off;
            uint64_t aligned_off = exact_src_off & ~4095ULL;
            uint64_t aligned_end = (exact_src_off + st.len + 4095ULL) & ~4095ULL;
            uint64_t to_read = aligned_end - aligned_off;

            uint64_t got = 0;
            while (got < to_read) {
                ssize_t r = pread(src_fd, bounce + got, to_read - got, (off_t)(aligned_off + got));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    any_err.store(errno ? errno : -12);
                    break;
                }
                if (r == 0) break;
                got += (uint64_t)r;
            }
            if (got < (exact_src_off - aligned_off) + st.len) {
                any_err.store(-13);
                continue;
            }
            uint64_t head_pad = exact_src_off - aligned_off;
            memcpy(dst_maps[cur_job] + st.dst_off, bounce + head_pad, st.len);
            if (!cur_odirect) {
                posix_fadvise(src_fd, (off_t)aligned_off, (off_t)to_read, POSIX_FADV_DONTNEED);
            }
        }

        if (src_fd >= 0) close(src_fd);
        if (bounce) free(bounce);
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);

    if (any_err.load() != 0) {
        out_stats->err_code = any_err.load();
        for (int j = 0; j < n_jobs; ++j) {
            if (dst_maps[j]) munmap(dst_maps[j], jobs[j].nbytes);
            if (dst_fds[j] >= 0) close(dst_fds[j]);
        }
        return out_stats->err_code;
    }

    struct rusage ru0, ru1;
    getrusage(RUSAGE_SELF, &ru0);

    int pop_ok = 1;
    uint64_t pages_total = 0;
    uint64_t pages_res = 0;
    long page_sz = sysconf(_SC_PAGESIZE);

    for (int j = 0; j < n_jobs; ++j) {
        uint64_t nb = jobs[j].nbytes;
        if (nb == 0) continue;
        int rc = madvise(dst_maps[j], nb, MADV_POPULATE_READ);
        if (rc != 0) pop_ok = 0;
        madvise(dst_maps[j], nb, MADV_WILLNEED);

        uint64_t npages = (nb + page_sz - 1) / page_sz;
        std::vector<unsigned char> vec(npages, 0);
        if (mincore(dst_maps[j], nb, vec.data()) == 0) {
            uint64_t in_cnt = 0;
            for (uint64_t p = 0; p < npages; ++p) {
                in_cnt += (vec[p] & 1);
            }
            pages_total += npages;
            pages_res += in_cnt;
        } else {
            pop_ok = 0;
        }
    }

    getrusage(RUSAGE_SELF, &ru1);
    clock_gettime(CLOCK_MONOTONIC, &t2);

    for (int j = 0; j < n_jobs; ++j) {
        if (dst_maps[j]) munmap(dst_maps[j], jobs[j].nbytes);
        if (dst_fds[j] >= 0) close(dst_fds[j]);
    }

    int64_t maj_delta = (int64_t)(ru1.ru_majflt - ru0.ru_majflt);
    out_stats->load_s = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
    out_stats->populate_s = (t2.tv_sec - t1.tv_sec) + 1e-9 * (t2.tv_nsec - t1.tv_nsec);
    out_stats->total_bytes = total_bytes;
    out_stats->pages_total = pages_total;
    out_stats->pages_resident = pages_res;
    out_stats->majflt_populate = maj_delta;
    out_stats->populate_ok = (pop_ok && pages_total > 0 && pages_res == pages_total && maj_delta == 0) ? 1 : 0;
    out_stats->odirect_used = odirect_flag.load();
    out_stats->err_code = 0;
    return 0;
}

// Fast C++ N-gram hasher matching inference/engram.py::NgramHashState bit-for-bit.
// Supports arbitrary sequence length L, n_layers (typically 2), optional token_mask,
// and 3-token lookback prefix (prev_tokens[3], prev_mask[3]) for pass/decode boundaries.
void engram_hash_seq(
    int64_t L,
    int n_layers,
    const int64_t* tokens,       // [L]
    const uint8_t* token_mask,   // [L] or nullptr (1 = valid, 0 = DEAD)
    const int64_t* prev_tokens,  // [3] or nullptr (tail of previous pass: pos-3, pos-2, pos-1)
    const uint8_t* prev_mask,    // [3] or nullptr
    const int64_t* token_map,    // [vocab_map_len]
    int64_t vocab_map_len,
    int64_t pad_id,
    const int64_t* multipliers,  // [n_layers * 4]
    const int64_t* primes,       // [n_layers * 24]
    const int64_t* offsets,      // [n_layers * 24]
    int64_t* out_hashes          // [L * n_layers * 24]
) {
    #pragma omp parallel for schedule(static) if (L >= 4096)
    for (int64_t i = 0; i < L; ++i) {
        int64_t raw[4];
        for (int s = 0; s < 4; ++s) {
            int64_t idx = i - s;
            int64_t tok = -1;
            uint8_t m = 0;
            if (idx >= 0) {
                tok = tokens[idx];
                m = token_mask ? token_mask[idx] : (tok >= 0 ? 1 : 0);
            } else if (prev_tokens != nullptr) {
                int64_t pidx = 3 + idx; // idx in {-3, -2, -1} -> pidx in {0, 1, 2}
                tok = prev_tokens[pidx];
                m = prev_mask ? prev_mask[pidx] : (tok >= 0 ? 1 : 0);
            }
            raw[s] = (m && tok >= 0 && tok < vocab_map_len) ? tok : -1;
        }
        bool dead = false;
        int64_t mapped[4];
        for (int s = 0; s < 4; ++s) {
            if (raw[s] == -1) dead = true;
            mapped[s] = dead ? pad_id : token_map[raw[s]];
        }

        int64_t* dst_tok = out_hashes + i * (n_layers * 24);
        for (int l = 0; l < n_layers; ++l) {
            const int64_t* mult = multipliers + l * 4;
            const int64_t* pr = primes + l * 24;
            const int64_t* off = offsets + l * 24;
            int64_t* dst_l = dst_tok + l * 24;

            int64_t p0 = mapped[0] * mult[0];
            int64_t p1 = mapped[1] * mult[1];
            int64_t p2 = mapped[2] * mult[2];
            int64_t p3 = mapped[3] * mult[3];

            int64_t r[3];
            r[0] = p0 ^ p1;
            r[1] = r[0] ^ p2;
            r[2] = r[1] ^ p3;

            for (int k = 0; k < 3; ++k) {
                int64_t rk = r[k];
                for (int h = 0; h < 8; ++h) {
                    int idx24 = k * 8 + h;
                    dst_l[idx24] = (rk % pr[idx24]) + off[idx24];
                }
            }
        }
    }
}

static inline void gather_one_token_rows(
    const int64_t* hashes_2x24,
    const uint8_t* w0, const uint8_t* s0,
    const uint8_t* w1, const uint8_t* s1,
    int64_t w_row_bytes, int64_t s_row_bytes,
    uint8_t* dst
) {
    const uint8_t* w_ptrs[2] = {w0, w1};
    const uint8_t* s_ptrs[2] = {s0, s1};
    int64_t layer_bytes = 24 * (w_row_bytes + s_row_bytes);

    // Prefetch all 48 rows into L1 first so DRAM fetches overlap
    for (int l = 0; l < 2; ++l) {
        const int64_t* h24 = hashes_2x24 + l * 24;
        const uint8_t* wp = w_ptrs[l];
        const uint8_t* sp = s_ptrs[l];
        for (int h = 0; h < 24; ++h) {
            int64_t r = h24[h];
            const uint8_t* rw = wp + r * w_row_bytes;
            _mm_prefetch((const char*)rw, _MM_HINT_T0);
            if (w_row_bytes >= 256) {
                _mm_prefetch((const char*)(rw + 64), _MM_HINT_T0);
                _mm_prefetch((const char*)(rw + 128), _MM_HINT_T0);
                _mm_prefetch((const char*)(rw + 192), _MM_HINT_T0);
            }
            _mm_prefetch((const char*)(sp + r * s_row_bytes), _MM_HINT_T0);
        }
    }

    if (w_row_bytes == 256 && s_row_bytes == 8) {
        for (int l = 0; l < 2; ++l) {
            const int64_t* h24 = hashes_2x24 + l * 24;
            const uint8_t* wp = w_ptrs[l];
            const uint8_t* sp = s_ptrs[l];
            uint8_t* dst_w = dst + l * 6336;
            uint8_t* dst_s = dst_w + 6144;
            for (int h = 0; h < 24; ++h) {
                int64_t r = h24[h];
                memcpy(dst_w + h * 256, wp + r * 256, 256);
                memcpy(dst_s + h * 8, sp + r * 8, 8);
            }
        }
    } else {
        for (int l = 0; l < 2; ++l) {
            const int64_t* h24 = hashes_2x24 + l * 24;
            const uint8_t* wp = w_ptrs[l];
            const uint8_t* sp = s_ptrs[l];
            uint8_t* dst_w = dst + l * layer_bytes;
            uint8_t* dst_s = dst_w + 24 * w_row_bytes;
            for (int h = 0; h < 24; ++h) {
                int64_t r = h24[h];
                memcpy(dst_w + h * w_row_bytes, wp + r * w_row_bytes, (size_t)w_row_bytes);
                memcpy(dst_s + h * s_row_bytes, sp + r * s_row_bytes, (size_t)s_row_bytes);
            }
        }
    }
}

void engram_gather_slab(
    int64_t S,
    const int64_t* hashes, // [S * 48]
    const uint8_t* w0, const uint8_t* s0,
    const uint8_t* w1, const uint8_t* s1,
    int64_t w_row_bytes, int64_t s_row_bytes,
    uint8_t* out_slab,     // [S * 2 * 24 * (w_row_bytes + s_row_bytes)]
    int n_threads
) {
    int64_t tok_bytes = 2 * 24 * (w_row_bytes + s_row_bytes);
    if (n_threads <= 0) n_threads = omp_get_max_threads();

    #pragma omp parallel for schedule(static) num_threads(n_threads) if (S >= 64)
    for (int64_t t = 0; t < S; ++t) {
        // Software prefetch 2 tokens ahead within the thread's range
        if (t + 2 < S) {
            const int64_t* pf_h = hashes + (t + 2) * 48;
            for (int h = 0; h < 24; ++h) {
                int64_t r0 = pf_h[h];
                int64_t r1 = pf_h[24 + h];
                _mm_prefetch((const char*)(w0 + r0 * w_row_bytes), _MM_HINT_T0);
                _mm_prefetch((const char*)(w1 + r1 * w_row_bytes), _MM_HINT_T0);
            }
        }
        gather_one_token_rows(
            hashes + t * 48,
            w0, s0, w1, s1,
            w_row_bytes, s_row_bytes,
            out_slab + t * tok_bytes
        );
    }
}

// End-to-end CED pass-by-pass prompt hasher + row gatherer for 128K / 1M benchmarks.
// Uses a bounded pass slab (pass_tokens * 12672 B) so 1M tokens (13.29 GB gathered)
// never overflows host RAM while the 458 GiB store is resident.
double engram_hash_and_gather_prompt(
    int64_t N,
    int64_t pass_tokens,
    const int64_t* tokens,       // [N]
    const int64_t* token_map,    // [vocab_map_len]
    int64_t vocab_map_len,
    int64_t pad_id,
    const int64_t* multipliers,  // [2 * 4]
    const int64_t* primes,       // [2 * 24]
    const int64_t* offsets,      // [2 * 24]
    const uint8_t* w0, const uint8_t* s0,
    const uint8_t* w1, const uint8_t* s1,
    int64_t w_row_bytes, int64_t s_row_bytes,
    int n_threads,
    uint64_t* out_checksum
) {
    if (pass_tokens <= 0) pass_tokens = 8192;
    if (pass_tokens > N) pass_tokens = N;
    int64_t tok_bytes = 2 * 24 * (w_row_bytes + s_row_bytes);

    std::vector<int64_t> hash_slab(pass_tokens * 48);
    std::vector<uint8_t> gather_slab(pass_tokens * tok_bytes);

    if (n_threads <= 0) n_threads = omp_get_max_threads();
    omp_set_num_threads(n_threads);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    uint64_t csum = 0;
    int64_t pos = 0;
    while (pos < N) {
        int64_t S = (N - pos > pass_tokens) ? pass_tokens : (N - pos);
        int64_t prev_toks[3] = {-1, -1, -1};
        const int64_t* prev_ptr = nullptr;
        if (pos > 0) {
            for (int k = 0; k < 3; ++k) {
                int64_t p = pos - 3 + k;
                prev_toks[k] = (p >= 0) ? tokens[p] : -1;
            }
            prev_ptr = prev_toks;
        }
        engram_hash_seq(
            S, 2,
            tokens + pos, nullptr,
            prev_ptr, nullptr,
            token_map, vocab_map_len, pad_id,
            multipliers, primes, offsets,
            hash_slab.data()
        );
        engram_gather_slab(
            S, hash_slab.data(),
            w0, s0, w1, s1,
            w_row_bytes, s_row_bytes,
            gather_slab.data(),
            n_threads
        );
        // Touch one word per token in the gathered slab so the compiler cannot elide anything
        const uint64_t* g64 = (const uint64_t*)gather_slab.data();
        int64_t stride64 = tok_bytes / 8;
        uint64_t pass_sum = 0;
        #pragma omp parallel for reduction(^:pass_sum) schedule(static) num_threads(n_threads)
        for (int64_t t = 0; t < S; ++t) {
            pass_sum ^= g64[t * stride64] + g64[t * stride64 + (stride64 - 1)];
        }
        csum ^= pass_sum;
        pos += S;
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (out_checksum) *out_checksum = csum;
    return (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
}

// Reflected IEEE 802.3 CRC-32 (0xEDB88320), matching zlib.crc32 & mk/kernels/dmk/host_io.hpp
static uint32_t crc32_table[16][256];
static std::atomic<int> crc32_init_done{0};

static void init_crc32_table() {
    if (crc32_init_done.load(std::memory_order_acquire)) return;
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) {
            c = (c >> 1) ^ (0xEDB88320u & (-(int32_t)(c & 1u)));
        }
        crc32_table[0][i] = c;
    }
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = crc32_table[0][i];
        for (int k = 1; k < 16; ++k) {
            c = crc32_table[0][c & 0xFFu] ^ (c >> 8);
            crc32_table[k][i] = c;
        }
    }
    crc32_init_done.store(1, std::memory_order_release);
}

uint32_t crc32_ieee(const void* data, size_t nbytes) {
    init_crc32_table();
    uint32_t c = 0xFFFFFFFFu;
    const uint8_t* p = (const uint8_t*)data;
    while (nbytes >= 16) {
        uint32_t w0, w1, w2, w3;
        memcpy(&w0, p, 4);
        memcpy(&w1, p + 4, 4);
        memcpy(&w2, p + 8, 4);
        memcpy(&w3, p + 12, 4);
        w0 ^= c;
        c = crc32_table[15][w0 & 0xFFu] ^
            crc32_table[14][(w0 >> 8) & 0xFFu] ^
            crc32_table[13][(w0 >> 16) & 0xFFu] ^
            crc32_table[12][w0 >> 24] ^
            crc32_table[11][w1 & 0xFFu] ^
            crc32_table[10][(w1 >> 8) & 0xFFu] ^
            crc32_table[9][(w1 >> 16) & 0xFFu] ^
            crc32_table[8][w1 >> 24] ^
            crc32_table[7][w2 & 0xFFu] ^
            crc32_table[6][(w2 >> 8) & 0xFFu] ^
            crc32_table[5][(w2 >> 16) & 0xFFu] ^
            crc32_table[4][w2 >> 24] ^
            crc32_table[3][w3 & 0xFFu] ^
            crc32_table[2][(w3 >> 8) & 0xFFu] ^
            crc32_table[1][(w3 >> 16) & 0xFFu] ^
            crc32_table[0][w3 >> 24];
        p += 16;
        nbytes -= 16;
    }
    while (nbytes--) {
        c = crc32_table[0][(c ^ *p++) & 0xFFu] ^ (c >> 8);
    }
    return ~c;
}

// Device-side contracts matching mk/engine/plan/mk41_plan.h & mk/kernels/dmk/host_io.hpp
struct TokenRecordHeader {
    uint32_t magic;
    uint32_t seq;
    uint32_t mode;
    uint32_t pos;
    uint32_t host_token;
    float temperature;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint16_t n_engram_rows;
    uint16_t n_rope_pos;
    uint32_t flags;
    uint32_t payload_bytes;
    uint32_t crc32;
    uint32_t pad[4];
};

struct TokenRecord {
    TokenRecordHeader hdr;
    uint8_t engram[12672];
    float rope[256];
};

struct Publish {
    uint32_t magic;
    uint32_t seq;
    uint32_t token;
    uint32_t pos;
    float top_logit;
    uint32_t mode;
    uint32_t t_lo;
    uint32_t t_hi;
    uint32_t n_req;
    uint32_t stats[7];
};

static_assert(sizeof(TokenRecordHeader) == 64, "TokenRecordHeader must be 64B");
static_assert(sizeof(TokenRecord) == 13760, "TokenRecord must be 13760B");
static_assert(sizeof(Publish) == 64, "Publish must be 64B");

uint32_t pack_token_record(
    uint32_t seq,
    uint32_t mode,
    uint32_t pos,
    uint32_t host_token,
    float temperature,
    uint64_t seed,
    uint32_t flags,
    const uint8_t* engram_12672,
    const float* rope_256,
    TokenRecord* out_rec
) {
    if (engram_12672 && out_rec->engram != engram_12672) {
        memcpy(out_rec->engram, engram_12672, 12672);
    }
    if (rope_256 && out_rec->rope != rope_256) {
        memcpy(out_rec->rope, rope_256, 1024);
    }
    uint32_t crc = crc32_ieee((const uint8_t*)out_rec + 64, 13696);
    out_rec->hdr.magic = 0x4D4B5452u; // MK41_REC_MAGIC ('MKTR')
    out_rec->hdr.seq = seq;
    out_rec->hdr.mode = mode;
    out_rec->hdr.pos = pos;
    out_rec->hdr.host_token = host_token;
    out_rec->hdr.temperature = temperature;
    out_rec->hdr.seed_lo = (uint32_t)(seed & 0xFFFFFFFFu);
    out_rec->hdr.seed_hi = (uint32_t)(seed >> 32);
    out_rec->hdr.n_engram_rows = 48;
    out_rec->hdr.n_rope_pos = 2;
    out_rec->hdr.flags = flags;
    out_rec->hdr.payload_bytes = 13696;
    out_rec->hdr.crc32 = crc;
    out_rec->hdr.pad[0] = 0;
    out_rec->hdr.pad[1] = 0;
    out_rec->hdr.pad[2] = 0;
    out_rec->hdr.pad[3] = 0;
    return crc;
}

// Mirrors mk/kernels/dmk/host_io.hpp::intake exactly (T010 sample-before-ack)
uint32_t device_intake_step(
    const TokenRecord* rec_ring_2slots,
    volatile uint32_t* doorbells_16,
    uint32_t expected_seq,
    TokenRecord* rec_work_out
) {
    while (doorbells_16[0] != expected_seq) {
        _mm_pause();
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint32_t* src = (const uint32_t*)(&rec_ring_2slots[expected_seq & 1u]);
    uint32_t* dst = (uint32_t*)rec_work_out;
    for (uint32_t i = 0; i < sizeof(TokenRecord) / 4; ++i) {
        dst[i] = src[i];
    }
    uint32_t got = crc32_ieee((const uint8_t*)rec_work_out + sizeof(TokenRecordHeader),
                              sizeof(TokenRecord) - sizeof(TokenRecordHeader));
    uint32_t want = rec_work_out->hdr.crc32;
    if (rec_work_out->hdr.magic != 0x4D4B5452u || rec_work_out->hdr.seq != expected_seq) {
        got = ~want;
    }
    uint32_t ack = expected_seq | ((got != want) ? 0x80000000u : 0u);
    std::atomic_thread_fence(std::memory_order_release);
    doorbells_16[4] = ack;
    return ack;
}

// Benchmarks the complete host per-token loop:
// D2H Publish poll -> Engram N-gram hash -> 48-row gather (L1 + L14) -> RoPE slice ->
// CRC-32 + 13,760B WC write to 2-slot ring + doorbell -> device sample-before-ack intake.
int benchmark_host_token_loop(
    int n_steps,
    uint32_t start_pos,
    const int64_t* prompt_tokens, // [n_steps + 3]
    const int64_t* token_map,
    int64_t vocab_map_len,
    int64_t pad_id,
    const int64_t* multipliers,   // [2 * 4]
    const int64_t* primes,        // [2 * 24]
    const int64_t* offsets,       // [2 * 24]
    const uint8_t* w0, const uint8_t* s0,
    const uint8_t* w1, const uint8_t* s1,
    int64_t w_row_bytes, int64_t s_row_bytes,
    const float* rope_tables,     // [max_pos + 1, 128] floats (512 B per pos)
    int64_t max_rope_pos,
    double* out_lat_us            // [n_steps]
) {
    alignas(64) TokenRecord rec_ring[2];
    alignas(64) TokenRecord rec_work;
    alignas(64) Publish pub_ring[2];
    alignas(64) volatile uint32_t doorbells[16];
    memset((void*)doorbells, 0, sizeof(doorbells));
    memset(rec_ring, 0, sizeof(rec_ring));
    memset(pub_ring, 0, sizeof(pub_ring));

    int64_t hashes[48];
    float rope_tmp[256];

    for (int step = 0; step < n_steps; ++step) {
        uint32_t seq = (uint32_t)(step + 1);
        uint32_t pos = start_pos + (uint32_t)step;
        uint32_t tok = (uint32_t)prompt_tokens[step + 3];

        // Simulate device D2H Publish write
        Publish* pub = &pub_ring[seq & 1u];
        pub->token = tok;
        pub->pos = pos;
        pub->top_logit = 12.5f;
        pub->mode = 1u;
        pub->n_req = 0u;
        std::atomic_thread_fence(std::memory_order_release);
        pub->magic = 0x4D4B5042u;
        pub->seq = seq;
        doorbells[5] = seq;

        struct timespec ts0, ts1;
        clock_gettime(CLOCK_MONOTONIC_RAW, &ts0);

        // 1. Poll D2H Publish
        while (doorbells[5] != seq) {
            _mm_pause();
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const Publish* rpub = &pub_ring[seq & 1u];
        if (rpub->magic != 0x4D4B5042u || rpub->seq != seq) {
            return -1;
        }
        int64_t cur_tok = (int64_t)rpub->token;
        int64_t prev3[3] = {
            prompt_tokens[step],
            prompt_tokens[step + 1],
            prompt_tokens[step + 2]
        };

        // 2. Compute 48 Engram hash IDs
        engram_hash_seq(
            1, 2,
            &cur_tok, nullptr,
            prev3, nullptr,
            token_map, vocab_map_len, pad_id,
            multipliers, primes, offsets,
            hashes
        );

        // 3. Gather 48 rows (12,672 B) directly into target ring slot + RoPE (1,024 B) + CRC-32
        TokenRecord* slot = &rec_ring[seq & 1u];
        gather_one_token_rows(
            hashes,
            w0, s0, w1, s1,
            w_row_bytes, s_row_bytes,
            slot->engram
        );
        int64_t rpos = (pos < max_rope_pos) ? (int64_t)pos : (max_rope_pos - 1);
        const float* rptr = rope_tables ? (rope_tables + rpos * 128) : rope_tmp;
        pack_token_record(
            seq, 1u, pos + 1u, (uint32_t)cur_tok,
            0.0f, 0ULL, 0u,
            nullptr, // already gathered in slot->engram
            rptr,
            slot
        );

        // 4. Memory fence + ring H2D doorbell[0] + observe doorbell ack
        _mm_sfence();
        doorbells[0] = seq;
        doorbells[4] = seq;
        while (doorbells[4] != seq) {
            _mm_pause();
        }

        clock_gettime(CLOCK_MONOTONIC_RAW, &ts1);
        out_lat_us[step] = (ts1.tv_sec - ts0.tv_sec) * 1e6 + (ts1.tv_nsec - ts0.tv_nsec) * 1e-3;

        // Verify device-side intake (sample-before-ack T010) on the written slot
        uint32_t ack = device_intake_step(rec_ring, doorbells, seq, &rec_work);
        if (ack != seq) {
            return -2;
        }
    }
    return 0;
}

} // extern "C"
