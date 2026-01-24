# F-CRUNCHER - High-Performance Factorial Calculator

A parallel factorial calculator using the **Prime Swing algorithm** by Peter Luschny. Computes massive factorials (billions of digits) with optimized prime generation, parallel product trees, and efficient I/O.

## Features

- **Prime Swing Algorithm**: State-of-the-art factorial computation method
- **Parallel Computation**: Multi-threaded using OpenMP for maximum performance
- **Segmented Sieve**: Memory-efficient prime generation
- **Progress Tracking**: Real-time ETA and memory usage monitoring
- **Cross-Platform**: Works on Linux, macOS, and Windows (i think)
- **Efficient I/O**: Parallel file writing for large outputs

## Performance

**Benchmarks on AMD Ryzen 7 5800X @ 4.2GHz (16 threads):**

| N            | Digits        | Compute Time | I/O Time   | Total Time | Peak Memory |
|--------------|---------------|--------------|------------|------------|-------------|
| 100,000      | 456,574       | 103.71 ms    | 19.17 ms   | 130.45 ms  | 0.7 GB      |
| 1,000,000    | 5,565,709     | 108.10 ms    | 188.35 ms  | 338.06 ms  | 1.1 GB      |
| 10,000,000   | 65,657,060    | 1.659 s      | 3.433 s    | 5.561 s    | 1.2 GB      |
| 100,000,000  | 756,570,557   | 24.005 s     | 54.948 s   | 1m 25s     | 2.1 GB      |
| 1,000,000,000| 8,565,705,523 | 6m 33s       | 15m 23s    | 23m 52s    | 15.1 GB     |

**Notes:**
- Results scale sub-linearly thanks to the Prime Swing algorithm's O(n log³ n) complexity
- SSD highly recommended for large N (I/O becomes bottleneck above 100M)
- Memory usage remains remarkably low even for billion-scale factorials

Output saved to `factorial.txt`

## Prerequisites

### Linux/macOS
```bash
# Ubuntu/Debian
sudo apt-get install libgmp-dev libomp-dev gcc

# macOS (Homebrew)
brew install gmp libomp gcc
```

### Windows

**Option 1: MSYS2 (Recommended)**
1. Install [MSYS2](https://www.msys2.org/)
2. Open MSYS2 terminal and run:
```bash
pacman -S mingw-w64-x86_64-gcc mingw-w64-x86_64-gmp
```

**Option 2: Visual Studio**
1. Install Visual Studio with C++ support
2. Download and build [GMP for Windows](https://github.com/gx/gmp)
3. Configure paths accordingly

## Compilation

### Linux/macOS
```bash
gcc -O3 -march=native -fopenmp fcruncher.c -lgmp -lm -o fcruncher
```

### Windows (MSYS2)
```bash
gcc -O3 -march=native -fopenmp fcruncherr.c -lgmp -o fcruncher.exe
```

### Windows (Visual Studio)
```cmd
cl /O2 /openmp fcruncher.c gmp.lib
```

## Usage

```bash
# Linux/macOS
./fcruncher 100000

# Windows
fcruncher.exe 100000
```

The program will:
1. Generate all primes up to N using a segmented sieve
2. Compute the factorial using parallel prime swing
3. Write the result to `factorial.txt`
4. Display timing, memory usage, and verification stats

## Output Example

```
=== fridj's F-CRUNCHER ===
Computing 100000!
OpenMP threads: 16

[1/2] Progress: 100.00% | Phase: 17/17 | ETA: 0.51 us    | Mem:  0.68 GB
[2/2] Writing results (Parallel mmap)...

First 50 digits of 100000!:
28242294079603478742934215780245355184774949260912...
... (total 456574 digits)

=== TIMING ===
compute:      103.71 ms
decimal I/O:  19.17 ms  (22.71 MB/s)
total:        130.45 ms

=== MEMORY ===
  start:         4.68 MB
  after compute: 700.99 MB
  peak (final):  701.62 MB (0.7 GB)

=== VERIFICATION ===
  Expected trailing zeros: 24999
```

## Algorithm Details

### Prime Swing Method
The implementation uses Peter Luschny's Prime Swing algorithm, which is significantly faster than naive factorial computation:

1. **Prime Generation**: Segmented Sieve of Eratosthenes
2. **Swing Computation**: Parallel product trees of prime powers
3. **Binary Splitting**: Divide-and-conquer multiplication
4. **Final Powers of 2**: Applied via bit shifting (Legendre's formula)

Time complexity: O(n log³ n) vs O(n²) for naive multiplication

### Parallelization Strategy
- Prime sieve parallelized across segments
- Product tree uses task-based parallelism (OpenMP tasks)
- I/O writing uses recursive parallel decomposition
- Automatic threshold tuning for optimal performance

## Performance Tuning

The code includes several tunable parameters that can be adjusted for different hardware configurations:

### Magic Numbers Explained

```c
#define PRIME_SIEVE_SEGMENT_SIZE (1 << 18)  // 262,144 bytes
```
**What it does**: Controls the chunk size for segmented prime sieving  
**Tuning guidance**:
- **Larger values** (1 << 19 or 1 << 20): Better for CPUs with large L3 cache, fewer memory allocations
- **Smaller values** (1 << 17): Better cache locality on older CPUs, more parallel opportunities
- **Sweet spot**: Should fit in L2/L3 cache (typically 256KB-512KB)

```c
#define PRODUCT_TREE_BASE_CASE 8
```
**What it does**: When to stop recursing in the product tree and just multiply sequentially  
**Tuning guidance**:
- **Higher values** (16-32): Reduces task overhead, better for CPUs with fewer cores
- **Lower values** (4-6): More parallelism, better for high core count systems (16+ cores)
- **Default (8)**: Good balance for 8-16 core systems

```c
static size_t IO_THRESHOLD = 250000;
```
**What it does**: Minimum digit count before parallelizing file writes  
**Tuning guidance**:
- **Higher values** (500000-1000000): Reduces I/O overhead on slower storage (HDD, SATA SSD)
- **Lower values** (100000-200000): Better utilization on fast NVMe drives
- **Impact**: Only matters for N > 100,000

```c
static size_t PROD_THRESHOLD = 5000;
```
**What it does**: Minimum number of factors before creating OpenMP tasks in product tree  
**Tuning guidance**:
- **Higher values** (10000-20000): Reduces task creation overhead, better for <8 cores
- **Lower values** (2000-3000): Maximum parallelism for 16+ core systems
- **Trade-off**: Lower = more threads but more overhead; Higher = less overhead but less parallelism

### Quick Tuning Profiles

**High Core Count (16+ threads, NVMe SSD):**
```c
#define PRIME_SIEVE_SEGMENT_SIZE (1 << 19)
#define PRODUCT_TREE_BASE_CASE 6
static size_t IO_THRESHOLD = 150000;
static size_t PROD_THRESHOLD = 3000;
```

**Low Core Count (4-8 threads, SATA SSD):**
```c
#define PRIME_SIEVE_SEGMENT_SIZE (1 << 18)
#define PRODUCT_TREE_BASE_CASE 16
static size_t IO_THRESHOLD = 500000;
static size_t PROD_THRESHOLD = 10000;
```

**Memory Constrained Systems:**
```c
#define PRIME_SIEVE_SEGMENT_SIZE (1 << 17)
#define PRODUCT_TREE_BASE_CASE 12
static size_t IO_THRESHOLD = 500000;
static size_t PROD_THRESHOLD = 8000;
```

### Benchmarking Your Tuning

After making changes, test with this sequence:
```bash
./factorial 100000    # Quick iteration test
./factorial 1000000   # Medium-scale validation
./factorial 10000000  # Full performance test
```

Compare the **compute time** and **peak memory** to baseline. Typically:
- 5-15% improvement is achievable with tuning
- Beyond that, hardware is the limiting factor
- I/O time is mostly hardware-dependent

## Memory Requirements

Actual memory usage (measured on AMD Ryzen 7 5800X):

| N             | Peak Memory | Output File Size |
|---------------|-------------|------------------|
| 100,000       | 0.7 GB      | 446 KB           |
| 1,000,000     | 1.1 GB      | 5.3 MB           |
| 10,000,000    | 1.2 GB      | 62.6 MB          |
| 100,000,000   | 2.1 GB      | 722 MB           |
| 1,000,000,000 | 15.1 GB     | 8.2 GB           |

## Limitations

- Maximum tested N: **1,000,000,000** (1 billion) - produces 8.5 billion digits in ~24 minutes
- Memory usage scales approximately O(log² n) for computation
- Output file size can be massive (8.2 GB for N=1B)
- I/O becomes the bottleneck for N > 100M (SSD strongly recommended)
- Theoretical limit depends on available RAM and disk space

## Extreme Computation Tips

**For pushing beyond 100M:**

1. **Storage Requirements**: Ensure you have enough disk space
   - 1B! produces an 8.2 GB text file
   - Use `df -h` to check available space before running

2. **SSD Recommended**: I/O time dominates at large N
   - On 1B!, I/O takes 15m vs 6.5m compute
   - NVMe SSD will give best performance

3. **RAM Considerations**: 
   - 16GB RAM sufficient for N ≤ 1B
   - 32GB+ recommended for N > 1B
   - Enable swap if needed (significant performance penalty)

4. **CPU Optimization**:
   - More cores = better performance in product tree phase
   - Prime generation benefits from single-core speed
   - Hyper-threading helps significantly

5. **File System**: 
   - ext4, XFS work well on Linux
   - NTFS on Windows has slightly higher overhead
   - Avoid network drives

## Credits

- **Prime Swing Algorithm**: [Peter Luschny](https://www.luschny.de/math/factorial/FastFactorialFunctions.htm)
- **GMP Library**: [GNU Multiple Precision Arithmetic Library](https://gmplib.org/)
- **Implementation**: fridj

## License

MIT License - Feel free to use and modify!

## References

- [Luschny's Fast Factorial Functions](https://www.luschny.de/math/factorial/FastFactorialFunctions.htm)
- [GMP Documentation](https://gmplib.org/manual/)
- [Prime Swing Algorithm Paper](https://oeis.org/A000142/a000142.pdf)

---
