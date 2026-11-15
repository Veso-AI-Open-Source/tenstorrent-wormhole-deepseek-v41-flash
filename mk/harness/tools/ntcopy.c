// Host DRAM bandwidth probe for tools/host_quiet.sh (h01, DESIGN 7.7, T040).
// N threads, each NT-copies its own SRC -> DST buffers (MB_PER_THREAD MiB each, far beyond L3) for SECONDS,
// with the same inner loop as tt-metal\x27s memcpy_to_device (AVX2 loadu + _mm256_stream_si256, 256 B blocks,
// sfence per pass: tt_metal/impl/dispatch/memcpy.hpp), i.e. the CQ H2D staging copy.
// Prints one JSON line: {"gbps": copy GB/s (1e9 B/s, bytes copied once), "threads", "seconds", "mb_per_thread", ...}.
//   ntcopy [threads=8] [seconds=2.0] [mb_per_thread=64]
#define _GNU_SOURCE
#include <fcntl.h>
#include <immintrin.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

typedef struct { int id; size_t bytes; double seconds; double t_end; uint64_t copied; double elapsed;
                 uint8_t *src, *dst; int from_shm; pthread_barrier_t *bar; } job_t;

__attribute__((target("avx2"))) static void nt_copy(uint8_t *restrict dst, const uint8_t *restrict src, size_t n) {
    size_t blocks = n / 256;
    for (size_t b = 0; b < blocks; b++) {
        for (int i = 0; i < 8; i++) {
            _mm256_stream_si256((__m256i *)dst, _mm256_loadu_si256((const __m256i *)src));
            src += 32; dst += 32;
        }
    }
    _mm_sfence();
}

static void *worker(void *arg) {
    job_t *j = (job_t *)arg;
    if (!j->from_shm) {
        if (posix_memalign((void **)&j->src, 4096, j->bytes) || posix_memalign((void **)&j->dst, 4096, j->bytes)) {
            fprintf(stderr, "alloc failed\n"); exit(2);
        }
    }
    memset(j->src, j->id + 1, j->bytes);      // first touch outside the timed window
    memset(j->dst, 0, j->bytes);
    for (int w = 0; w < 2; w++) nt_copy(j->dst, j->src, j->bytes); // ramp schedutil cpufreq before timed window
    pthread_barrier_wait(j->bar);
    double t0 = now_s(), t = t0;
    uint64_t copied = 0;
    while (t - t0 < j->seconds) {
        nt_copy(j->dst, j->src, j->bytes);
        copied += j->bytes;
        t = now_s();
    }
    j->copied = copied; j->elapsed = t - t0;
    if (j->dst[j->bytes - 1] != (uint8_t)(j->id + 1)) { fprintf(stderr, "copy check failed\n"); exit(3); }
    return NULL;
}

int main(int argc, char **argv) {
    int threads = argc > 1 ? atoi(argv[1]) : 8;
    double seconds = argc > 2 ? atof(argv[2]) : 2.0;
    size_t mb = argc > 3 ? (size_t)atol(argv[3]) : 64;
    if (threads < 1 || threads > 256 || seconds <= 0 || mb < 1) { fprintf(stderr, "bad args\n"); return 1; }
    if (!__builtin_cpu_supports("avx2")) { printf("{\"error\": \"no avx2\"}\n"); return 1; }
    size_t bytes = mb << 20;
    size_t total_need = (size_t)threads * 2 * bytes;
    uint8_t *shm_base = NULL;
    int shm_fd = open("/dev/shm/.ntcopy_scratch", O_RDWR);
    if (shm_fd >= 0) {
        struct stat st;
        if (fstat(shm_fd, &st) == 0 && (size_t)st.st_size >= total_need) {
            void *p = mmap(NULL, total_need, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
            if (p != MAP_FAILED) shm_base = (uint8_t *)p;
        }
    }
    pthread_barrier_t bar; pthread_barrier_init(&bar, NULL, threads);
    job_t *jobs = calloc(threads, sizeof(job_t));
    pthread_t *tids = calloc(threads, sizeof(pthread_t));
    for (int i = 0; i < threads; i++) {
        jobs[i] = (job_t){.id = i, .bytes = bytes, .seconds = seconds, .bar = &bar};
        if (shm_base) {
            jobs[i].src = shm_base + (size_t)(2 * i) * bytes;
            jobs[i].dst = shm_base + (size_t)(2 * i + 1) * bytes;
            jobs[i].from_shm = 1;
        }
        pthread_create(&tids[i], NULL, worker, &jobs[i]);
    }
    uint64_t total = 0; double tmax = 0, tmin_gbps = 1e30;
    for (int i = 0; i < threads; i++) {
        pthread_join(tids[i], NULL);
        total += jobs[i].copied;
        if (jobs[i].elapsed > tmax) tmax = jobs[i].elapsed;
        double g = jobs[i].copied / jobs[i].elapsed / 1e9;
        if (g < tmin_gbps) tmin_gbps = g;
    }
    printf("{\"gbps\": %.2f, \"threads\": %d, \"seconds\": %.3f, \"mb_per_thread\": %zu, \"min_thread_gbps\": %.2f, "
           "\"bytes_copied\": %llu}\n", total / tmax / 1e9, threads, tmax, mb, tmin_gbps, (unsigned long long)total);
    for (int i = 0; i < threads; i++) {
        if (!jobs[i].from_shm) { free(jobs[i].src); free(jobs[i].dst); }
    }
    if (shm_base) munmap(shm_base, total_need);
    if (shm_fd >= 0) close(shm_fd);
    return 0;
}
