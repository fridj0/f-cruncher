#include <gmp.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#ifdef _WIN32
    #include <windows.h>
    #include <psapi.h>
    #define FILE_PERMISSIONS 0644
#else
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <fcntl.h>
    #include <unistd.h>
    #define FILE_PERMISSIONS 0644
#endif

/* --- UNIVERSAL CONSTANTS (should not be changed) --- */
#define SECONDS_PER_MINUTE 60
#define PRIME_START 2
#define TRAILING_ZEROS_BASE 5
#define PROGRESS_PERCENT_MULTIPLIER 100.0
#define MEMORY_GB_DIVISOR 1024.0
#define MB_TO_BYTES (1024 * 1024)
#define MICROSECOND_THRESHOLD 0.001 
#define MILLISECOND_THRESHOLD 1.0
#define MINUTE_THRESHOLD 60.0
#define MICROSECOND_MULTIPLIER 1000000.0
#define MILLISECOND_MULTIPLIER 1000.0

/* --- TUNABLE MAGIC NUMBERS (performance/configurable) --- */
#define PRIME_SIEVE_SEGMENT_SIZE (1 << 18)
#define PRODUCT_TREE_BASE_CASE 8
#define PRIME_SWING_MIN_N 3
#define SWING_SEQ_ARRAY_SIZE 128
#define FIRST_DIGITS_TO_PRINT 50
#define ETA_WORK_MULTIPLIER 2
#define PRIME_DENSITY_FACTOR 1.2

/* --- GLOBAL THRESHOLDS --- */
static size_t IO_THRESHOLD = 250000;
static size_t PROD_THRESHOLD = 5000;

typedef struct { uint32_t *primes; size_t count; } PrimeList;

/* --- DIAGNOSTICS --- */
double get_mem_mb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&pmc, sizeof(pmc))) {
        return (double)pmc.WorkingSetSize / 1024.0 / 1024.0;
    }
    return 0.0;
#else
    FILE* fp = fopen("/proc/self/statm", "r");
    if (!fp) return 0.0;
    long pages;
    if (fscanf(fp, "%ld", &pages) != 1) { fclose(fp); return 0.0; }
    fclose(fp);
    return (double)pages * sysconf(_SC_PAGESIZE) / 1024.0 / 1024.0;
#endif
}

void format_time(double seconds, char* buf) {
    if (seconds < MICROSECOND_THRESHOLD) sprintf(buf, "%.2f us", seconds * MICROSECOND_MULTIPLIER);
    else if (seconds < MILLISECOND_THRESHOLD) sprintf(buf, "%.2f ms", seconds * MILLISECOND_MULTIPLIER);
    else if (seconds < MINUTE_THRESHOLD) sprintf(buf, "%.3f s", seconds);
    else sprintf(buf, "%d m %d s", (int)seconds / SECONDS_PER_MINUTE, (int)seconds % SECONDS_PER_MINUTE);
}

/* --- BIT-SIEVE --- */
PrimeList get_primes(uint32_t n) {
    uint32_t limit = (uint32_t)sqrt(n);
    uint8_t *is_prime_small = calloc(limit + 1, 1);
    memset(is_prime_small, 1, limit + 1);
    uint32_t *small_primes = malloc(limit * sizeof(uint32_t));
    size_t small_count = 0;
    for (uint32_t p = PRIME_START; p <= limit; p++) {
        if (is_prime_small[p]) {
            small_primes[small_count++] = p;
            for (uint32_t i = p * p; i <= limit; i += p) is_prime_small[i] = 0;
        }
    }
    uint32_t *all_primes = malloc((size_t)(n / log(n) * PRIME_DENSITY_FACTOR) * sizeof(uint32_t));
    size_t total_count = 0;
    uint32_t segment_size = PRIME_SIEVE_SEGMENT_SIZE; 
    uint8_t *segment = malloc(segment_size);
    for (uint32_t low = PRIME_START; low <= n; low += segment_size) {
        memset(segment, 1, segment_size);
        uint32_t high = (low + segment_size - 1 > n) ? n : low + segment_size - 1;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < small_count; i++) {
            uint32_t p = small_primes[i];
            uint32_t start = (low + p - 1) / p * p;
            if (start < p * p) start = p * p;
            for (uint32_t j = start; j <= high; j += p) segment[j - low] = 0;
        }
        for (uint32_t i = low; i <= high; i++) if (segment[i - low]) all_primes[total_count++] = i;
    }
    free(is_prime_small); free(small_primes); free(segment);
    return (PrimeList){all_primes, total_count};
}

/* --- PARALLEL PRODUCT TREE --- */
static void product_tree(mpz_t result, uint64_t* factors, size_t start, size_t len) {
    if (len == 0) { mpz_set_ui(result, 1); return; }
    if (len < PRODUCT_TREE_BASE_CASE) {
        mpz_set_ui(result, factors[start]);
        for (size_t i = 1; i < len; i++) mpz_mul_ui(result, result, factors[start + i]);
        return;
    }
    size_t mid = len / 2;
    mpz_t L, R; mpz_inits(L, R, NULL);
    if (len > PROD_THRESHOLD) {
        #pragma omp task shared(L) firstprivate(start, mid)
        product_tree(L, factors, start, mid);
        #pragma omp task shared(R) firstprivate(start, mid, len)
        product_tree(R, factors, start + mid, len - mid);
        #pragma omp taskwait
    } else {
        product_tree(L, factors, start, mid);
        product_tree(R, factors, start + mid, len - mid);
    }
    mpz_mul(result, L, R); mpz_clears(L, R, NULL);
}

/* --- LUSCHNY PRIME SWING --- */
static void compute_luschny_swing(mpz_t result, uint64_t n, PrimeList *pl) {
    if (n < PRIME_SWING_MIN_N) { mpz_set_ui(result, 1); return; }
    size_t low = 0, high = pl->count;
    while (low < high) {
        size_t mid = low + (high - low) / 2;
        if (pl->primes[mid] <= n) low = mid + 1; else high = mid;
    }
    size_t active_prime_count = low;
    uint64_t* factors = malloc(active_prime_count * sizeof(uint64_t));
    size_t fi = 0, sqrtN = (uint64_t)sqrt(n);
    for (size_t i = 0; i < active_prime_count; i++) {
        uint32_t p = pl->primes[i];
        if (p == 2) continue;
        if (p <= sqrtN) {
            uint64_t q = n, p_acc = 1;
            while ((q /= p) > 0) if (q & 1) p_acc *= p;
            if (p_acc > 1) factors[fi++] = p_acc;
        } else if (p <= n / 3) {
            if ((n / p) & 1) factors[fi++] = p;
        } else if (p > n / 2) {
            factors[fi++] = p;
        }
    }
    #pragma omp parallel
    #pragma omp single
    product_tree(result, factors, 0, fi);
    free(factors);
}

/* --- PARALLEL FILE WRITER (Windows-Compatible) --- */
static void parallel_write_recursive(FILE *fp, mpz_t n, size_t offset, size_t len) {
    if (len < IO_THRESHOLD) { 
        char *s = mpz_get_str(NULL, 10, n);
        size_t slen = strlen(s);
        char *padded = malloc(len);
        if (slen < len) memset(padded, '0', len - slen);
        memcpy(padded + (len - slen), s, slen);
        
        #ifdef _WIN32
        _fseeki64(fp, offset, SEEK_SET);
        #else
        fseeko(fp, offset, SEEK_SET);
        #endif
        fwrite(padded, 1, len, fp);
        free(padded);
        free(s); 
        return;
    }
    mpz_t q, r, p10; mpz_inits(q, r, p10, NULL);
    size_t mid = len / 2;
    mpz_ui_pow_ui(p10, 10, mid);
    mpz_tdiv_qr(q, r, n, p10);
    #pragma omp task firstprivate(fp, offset, mid, len)
    parallel_write_recursive(fp, q, offset, len - mid);
    #pragma omp task firstprivate(fp, offset, mid, len)
    parallel_write_recursive(fp, r, offset + (len - mid), mid);
    #pragma omp taskwait
    mpz_clears(q, r, p10, NULL);
}

/* --- MAIN --- */
int main(int argc, char **argv) {
    if (argc != 2) { printf("Usage: %s <n>\n", argv[0]); return 1; }
    
    uint64_t n = strtoull(argv[1], NULL, 10);
    char t_buf1[64], t_buf2[64], t_buf3[64];
    double m_start = get_mem_mb();

    printf("\n=== fridj's F-CRUNCHER ===\n");
    printf("Computing %llu!\n", (unsigned long long)n);
    printf("OpenMP threads: %d\n\n", omp_get_max_threads());

    // 1. sieve primes
    double t_start = omp_get_wtime();
    PrimeList pl = get_primes(n);
    
    // 2. prepare swing sequence
    mpz_t fact; mpz_init_set_ui(fact, 1);
    uint64_t m = n, seq[SWING_SEQ_ARRAY_SIZE]; int slen = 0;
    while (m > 0) { seq[slen++] = m; m >>= 1; }
    
    // 3. compute swing phases with ETA
    uint64_t total_work = n * ETA_WORK_MULTIPLIER; 
    uint64_t work_done = 0;

    for (int i = slen - 1; i >= 0; i--) {
        if (seq[i] < 3) continue;

        double p_start = omp_get_wtime();
        
        mpz_mul(fact, fact, fact);
        mpz_t swing; mpz_init(swing);
        compute_luschny_swing(swing, seq[i], &pl);
        mpz_mul(fact, fact, swing);
        mpz_clear(swing);

        double p_end = omp_get_wtime();
        work_done += seq[i]; 
        
        double progress = (double)work_done / total_work * PROGRESS_PERCENT_MULTIPLIER;
        double time_for_this_phase = p_end - p_start;
        double remaining_work = total_work - work_done;
        double eta_seconds = (time_for_this_phase / seq[i]) * remaining_work;
        format_time(eta_seconds, t_buf1);

        printf("\r[1/2] Progress: %6.2f%% | Phase: %2d/%2d | ETA: %-10s | Mem: %5.2f GB", 
               progress, slen - i, slen, t_buf1, get_mem_mb() / MEMORY_GB_DIVISOR);
        fflush(stdout);
    }

#ifdef _WIN32
    mpz_mul_2exp(fact, fact, n - __popcnt64(n));
#else
    mpz_mul_2exp(fact, fact, n - __builtin_popcountll(n));
#endif
    
    double t_comp = omp_get_wtime() - t_start;
    double m_after_comp = get_mem_mb();

    // 4. determine digit count
    size_t digits = mpz_sizeinbase(fact, 10);
    mpz_t p10; mpz_init(p10); mpz_ui_pow_ui(p10, 10, digits - 1);
    if (mpz_cmp(fact, p10) < 0) digits--;
    mpz_clear(p10);

    // 5. parallel I/O Write
    printf("\n[2/2] Writing results (Parallel write)...\n");
    FILE *fp = fopen("factorial.txt", "wb");
    if (!fp) { perror("File open failed"); return 1; }
    
    // Pre-allocate file
    char zero = '0';
    #ifdef _WIN32
    _fseeki64(fp, digits - 1, SEEK_SET);
    #else
    fseeko(fp, digits - 1, SEEK_SET);
    #endif
    fwrite(&zero, 1, 1, fp);
    
    double t_io_start = omp_get_wtime();
    #pragma omp parallel
    #pragma omp single
    parallel_write_recursive(fp, fact, 0, digits);
    fflush(fp);
    double t_io = omp_get_wtime() - t_io_start;
    double m_final = get_mem_mb();

    // 6. diagnostics and verification
    printf("\nFirst %d digits of %llu!:\n", FIRST_DIGITS_TO_PRINT, (unsigned long long)n);
    rewind(fp);
    for(int i = 0; i < FIRST_DIGITS_TO_PRINT && i < digits; i++) {
        int c = fgetc(fp);
        if (c != EOF) putchar(c);
    }
    printf("\n... (total %zu digits)\n", digits);
    fclose(fp);

    // calculate expected trailing zeros
    uint64_t zeros = 0;
    for (uint64_t j = TRAILING_ZEROS_BASE; j <= n; j *= TRAILING_ZEROS_BASE) {
        zeros += n / j;
        if (n / TRAILING_ZEROS_BASE < j) break;
    }

    format_time(t_comp, t_buf1);
    format_time(t_io, t_buf2);
    format_time(omp_get_wtime() - t_start, t_buf3);

    printf("\n=== TIMING ===\n");
    printf("compute:      %s\n", t_buf1);
    printf("decimal I/O:  %s  (%.2f MB/s)\n", t_buf2, (double)digits / MB_TO_BYTES / t_io);
    printf("total:        %s\n", t_buf3);

    printf("\n=== MEMORY ===\n");
    printf("  start:         %.2f MB\n", m_start);
    printf("  after compute: %.2f MB\n", m_after_comp);
    printf("  peak (final):  %.2f MB (%.1f GB)\n", m_final, m_final / MEMORY_GB_DIVISOR);

    printf("\n=== VERIFICATION ===\n");
    printf("  Expected trailing zeros: %llu\n\n", (unsigned long long)zeros);

    mpz_clear(fact); free(pl.primes);
    return 0;
}
