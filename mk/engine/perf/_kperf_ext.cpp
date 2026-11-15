#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <immintrin.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

extern "C" {

struct GroupCacheEntry {
    int64_t r0;
    int64_t r1;
    alignas(64) uint8_t w0_buf[8 * 256];
    alignas(64) uint8_t w1_buf[8 * 256];
    alignas(64) uint8_t s0_buf[8 * 8];
    alignas(64) uint8_t s1_buf[8 * 8];
};

struct LookaheadTok {
    int64_t r0[3];
    int64_t r1[3];
    int64_t rows0[24];
    int64_t rows1[24];
    uint8_t rows_valid[3];
};

static inline void compute_tok_r(
    int64_t i,
    const int64_t* tokens,
    const int64_t* token_map,
    int64_t vocab_map_len,
    int64_t pad_id,
    const int64_t* multipliers,
    int64_t* r0_out,
    int64_t* r1_out
) {
    bool dead = false;
    int64_t mapped[4];
    for (int s = 0; s < 4; ++s) {
        int64_t idx = i - s;
        int64_t tok = (idx >= 0) ? tokens[idx] : -1;
        int64_t raw = (tok >= 0 && tok < vocab_map_len) ? tok : -1;
        if (raw == -1) dead = true;
        mapped[s] = dead ? pad_id : token_map[raw];
    }

    const int64_t* m0 = multipliers;
    int64_t p0_0 = mapped[0] * m0[0];
    int64_t p0_1 = mapped[1] * m0[1];
    int64_t p0_2 = mapped[2] * m0[2];
    int64_t p0_3 = mapped[3] * m0[3];
    r0_out[0] = p0_0 ^ p0_1;
    r0_out[1] = r0_out[0] ^ p0_2;
    r0_out[2] = r0_out[1] ^ p0_3;

    const int64_t* m1 = multipliers + 4;
    int64_t p1_0 = mapped[0] * m1[0];
    int64_t p1_1 = mapped[1] * m1[1];
    int64_t p1_2 = mapped[2] * m1[2];
    int64_t p1_3 = mapped[3] * m1[3];
    r1_out[0] = p1_0 ^ p1_1;
    r1_out[1] = r1_out[0] ^ p1_2;
    r1_out[2] = r1_out[1] ^ p1_3;
}

static inline void compute_group_rows(
    int k,
    int64_t rk0,
    int64_t rk1,
    const int64_t* primes,
    const int64_t* offsets,
    int64_t* rows0_k,
    int64_t* rows1_k
) {
    const int64_t* pr0 = primes + k * 8;
    const int64_t* off0 = offsets + k * 8;
    const int64_t* pr1 = primes + 24 + k * 8;
    const int64_t* off1 = offsets + 24 + k * 8;
    for (int h = 0; h < 8; ++h) {
        rows0_k[h] = (rk0 % pr0[h]) + off0[h];
        rows1_k[h] = (rk1 % pr1[h]) + off1[h];
    }
}

static inline void prefetch_group_rows(
    const int64_t* rows0_k,
    const int64_t* rows1_k,
    const uint8_t* w0, const uint8_t* s0,
    const uint8_t* w1, const uint8_t* s1
) {
    for (int h = 0; h < 8; ++h) {
        const uint8_t* rw0 = w0 + rows0_k[h] * 256;
        const uint8_t* rw1 = w1 + rows1_k[h] * 256;
        _mm_prefetch((const char*)rw0, _MM_HINT_T0);
        _mm_prefetch((const char*)(rw0 + 64), _MM_HINT_T0);
        _mm_prefetch((const char*)(rw0 + 128), _MM_HINT_T0);
        _mm_prefetch((const char*)(rw0 + 192), _MM_HINT_T0);
        _mm_prefetch((const char*)(s0 + rows0_k[h] * 8), _MM_HINT_T0);

        _mm_prefetch((const char*)rw1, _MM_HINT_T0);
        _mm_prefetch((const char*)(rw1 + 64), _MM_HINT_T0);
        _mm_prefetch((const char*)(rw1 + 128), _MM_HINT_T0);
        _mm_prefetch((const char*)(rw1 + 192), _MM_HINT_T0);
        _mm_prefetch((const char*)(s1 + rows1_k[h] * 8), _MM_HINT_T0);
    }
}

// Fast, bit-exact end-to-end Engram prompt hasher + row gatherer.
// Materializes every token's full 48-row (12,672 B) record and computes the exact
// same checksum as mk/engine/host/_host_ext.cpp::engram_hash_and_gather_prompt.
double engram_hash_and_gather_prompt_fast(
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
    (void)pass_tokens;
    int64_t tok_bytes = 2 * 24 * (w_row_bytes + s_row_bytes);
    int64_t stride64 = tok_bytes / 8;

    if (n_threads <= 0 || n_threads > 32) n_threads = 32;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    uint64_t total_csum = 0;

    if (w_row_bytes == 256 && s_row_bytes == 8) {
        constexpr int CACHE_BITS = 6;
        constexpr int CACHE_SIZE = 1 << CACHE_BITS; // 64 entries per k = 814 KB per thread (fits in 1 MB L2)
        constexpr int CACHE_MASK = CACHE_SIZE - 1;
        constexpr int PF_DIST = 14;
        constexpr int RING_SIZE = 16;
        constexpr int RING_MASK = RING_SIZE - 1;

        #pragma omp parallel num_threads(n_threads) reduction(^:total_csum)
        {
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
            int64_t chunk = (N + nth - 1) / nth;
            int64_t t_beg = tid * chunk;
            int64_t t_end = (t_beg + chunk < N) ? (t_beg + chunk) : N;

            if (t_beg < t_end) {
                GroupCacheEntry* gcache = (GroupCacheEntry*)aligned_alloc(64, 3 * CACHE_SIZE * sizeof(GroupCacheEntry));
                for (int i = 0; i < 3 * CACHE_SIZE; ++i) {
                    gcache[i].r0 = -1;
                    gcache[i].r1 = -1;
                }
                alignas(64) uint8_t tok_slab[12672];
                LookaheadTok ring[RING_SIZE];

                int64_t pre_lim = (t_beg + PF_DIST < t_end) ? (t_beg + PF_DIST) : t_end;
                for (int64_t t = t_beg; t < pre_lim; ++t) {
                    LookaheadTok& lt = ring[t & RING_MASK];
                    compute_tok_r(t, tokens, token_map, vocab_map_len, pad_id, multipliers, lt.r0, lt.r1);
                    for (int k = 0; k < 3; ++k) {
                        int slot = (int)(((uint64_t)lt.r0[k] * 0x9E3779B97F4A7C15ULL >> 32) & CACHE_MASK);
                        const GroupCacheEntry& ce = gcache[k * CACHE_SIZE + slot];
                        if (ce.r0 == lt.r0[k] && ce.r1 == lt.r1[k]) {
                            lt.rows_valid[k] = 0;
                        } else {
                            compute_group_rows(k, lt.r0[k], lt.r1[k], primes, offsets, lt.rows0 + k * 8, lt.rows1 + k * 8);
                            lt.rows_valid[k] = 1;
                            prefetch_group_rows(lt.rows0 + k * 8, lt.rows1 + k * 8, w0, s0, w1, s1);
                        }
                    }
                }

                uint8_t* dst_w0 = tok_slab;
                uint8_t* dst_s0 = tok_slab + 6144;
                uint8_t* dst_w1 = tok_slab + 6336;
                uint8_t* dst_s1 = tok_slab + 12480;
                const uint64_t* g64 = (const uint64_t*)tok_slab;

                for (int64_t t = t_beg; t < t_end; ++t) {
                    int64_t pf_t = t + PF_DIST;
                    if (pf_t < t_end) {
                        LookaheadTok& pf_lt = ring[pf_t & RING_MASK];
                        compute_tok_r(pf_t, tokens, token_map, vocab_map_len, pad_id, multipliers, pf_lt.r0, pf_lt.r1);
                        for (int k = 0; k < 3; ++k) {
                            int slot = (int)(((uint64_t)pf_lt.r0[k] * 0x9E3779B97F4A7C15ULL >> 32) & CACHE_MASK);
                            const GroupCacheEntry& ce = gcache[k * CACHE_SIZE + slot];
                            if (ce.r0 == pf_lt.r0[k] && ce.r1 == pf_lt.r1[k]) {
                                pf_lt.rows_valid[k] = 0;
                            } else {
                                compute_group_rows(k, pf_lt.r0[k], pf_lt.r1[k], primes, offsets, pf_lt.rows0 + k * 8, pf_lt.rows1 + k * 8);
                                pf_lt.rows_valid[k] = 1;
                                prefetch_group_rows(pf_lt.rows0 + k * 8, pf_lt.rows1 + k * 8, w0, s0, w1, s1);
                            }
                        }
                    }

                    LookaheadTok& cur = ring[t & RING_MASK];
                    for (int k = 0; k < 3; ++k) {
                        int slot = (int)(((uint64_t)cur.r0[k] * 0x9E3779B97F4A7C15ULL >> 32) & CACHE_MASK);
                        GroupCacheEntry& ce = gcache[k * CACHE_SIZE + slot];
                        if (ce.r0 == cur.r0[k] && ce.r1 == cur.r1[k]) {
                            memcpy(dst_w0 + k * 2048, ce.w0_buf, 2048);
                            memcpy(dst_w1 + k * 2048, ce.w1_buf, 2048);
                            memcpy(dst_s0 + k * 64, ce.s0_buf, 64);
                            memcpy(dst_s1 + k * 64, ce.s1_buf, 64);
                        } else {
                            if (!cur.rows_valid[k]) {
                                compute_group_rows(k, cur.r0[k], cur.r1[k], primes, offsets, cur.rows0 + k * 8, cur.rows1 + k * 8);
                            }
                            const int64_t* r0_k = cur.rows0 + k * 8;
                            const int64_t* r1_k = cur.rows1 + k * 8;
                            for (int h = 0; h < 8; ++h) {
                                memcpy(ce.w0_buf + h * 256, w0 + r0_k[h] * 256, 256);
                                memcpy(ce.w1_buf + h * 256, w1 + r1_k[h] * 256, 256);
                                memcpy(ce.s0_buf + h * 8, s0 + r0_k[h] * 8, 8);
                                memcpy(ce.s1_buf + h * 8, s1 + r1_k[h] * 8, 8);
                            }
                            ce.r0 = cur.r0[k];
                            ce.r1 = cur.r1[k];
                            memcpy(dst_w0 + k * 2048, ce.w0_buf, 2048);
                            memcpy(dst_w1 + k * 2048, ce.w1_buf, 2048);
                            memcpy(dst_s0 + k * 64, ce.s0_buf, 64);
                            memcpy(dst_s1 + k * 64, ce.s1_buf, 64);
                        }
                    }
                    asm volatile("" : "+m"(*(uint8_t (*)[12672])tok_slab));
                    total_csum ^= g64[0] + g64[stride64 - 1];
                }

                free(gcache);
            }
        }
    } else {
        int64_t layer_bytes = 24 * (w_row_bytes + s_row_bytes);
        #pragma omp parallel num_threads(n_threads) reduction(^:total_csum)
        {
            uint8_t* tok_slab = (uint8_t*)aligned_alloc(64, (size_t)tok_bytes);
            const uint64_t* g64 = (const uint64_t*)tok_slab;
            int64_t r0[3], r1[3], rows0[24], rows1[24];

            #pragma omp for schedule(static)
            for (int64_t t = 0; t < N; ++t) {
                compute_tok_r(t, tokens, token_map, vocab_map_len, pad_id, multipliers, r0, r1);
                for (int k = 0; k < 3; ++k) {
                    compute_group_rows(k, r0[k], r1[k], primes, offsets, rows0 + k * 8, rows1 + k * 8);
                }
                uint8_t* dst_w0 = tok_slab;
                uint8_t* dst_s0 = dst_w0 + 24 * w_row_bytes;
                uint8_t* dst_w1 = tok_slab + layer_bytes;
                uint8_t* dst_s1 = dst_w1 + 24 * w_row_bytes;
                for (int h = 0; h < 24; ++h) {
                    memcpy(dst_w0 + h * w_row_bytes, w0 + rows0[h] * w_row_bytes, (size_t)w_row_bytes);
                    memcpy(dst_s0 + h * s_row_bytes, s0 + rows0[h] * s_row_bytes, (size_t)s_row_bytes);
                    memcpy(dst_w1 + h * w_row_bytes, w1 + rows1[h] * w_row_bytes, (size_t)w_row_bytes);
                    memcpy(dst_s1 + h * s_row_bytes, s1 + rows1[h] * s_row_bytes, (size_t)s_row_bytes);
                }
                asm volatile("" : : "r"(tok_slab) : "memory");
                total_csum ^= g64[0] + g64[stride64 - 1];
            }
            free(tok_slab);
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (out_checksum) *out_checksum = total_csum;
    return (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
}

// Fast parallel mincore residency check across a list of file paths.
double check_files_residency_fast(
    int n_files,
    const char** paths,
    uint64_t* out_resident_pages,
    uint64_t* out_total_pages
) {
    long page_sz = sysconf(_SC_PAGESIZE);
    uint64_t res_pages = 0;
    uint64_t tot_pages = 0;

    #pragma omp parallel for schedule(dynamic, 1) reduction(+:res_pages, tot_pages)
    for (int i = 0; i < n_files; ++i) {
        int fd = open(paths[i], O_RDONLY);
        if (fd < 0) continue;
        struct stat st;
        if (fstat(fd, &st) == 0 && st.st_size > 0) {
            size_t sz = (size_t)st.st_size;
            void* p = mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0);
            if (p != MAP_FAILED) {
                uint64_t np = (sz + page_sz - 1) / page_sz;
                unsigned char* vec = (unsigned char*)malloc(np);
                if (vec && mincore(p, sz, vec) == 0) {
                    uint64_t cnt = 0;
                    for (uint64_t k = 0; k < np; ++k) cnt += (vec[k] & 1);
                    res_pages += cnt;
                    tot_pages += np;
                }
                if (vec) free(vec);
                munmap(p, sz);
            }
        }
        close(fd);
    }

    if (out_resident_pages) *out_resident_pages = res_pages;
    if (out_total_pages) *out_total_pages = tot_pages;
    return (tot_pages > 0) ? ((double)res_pages / (double)tot_pages) : 0.0;
}

} // extern "C"
