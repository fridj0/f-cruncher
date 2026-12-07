# F-CRUNCHER

n! in decimal, written to a file, as fast as one machine can make it. One C file: `factorial.c`.

## Performance

Ryzen 7 5800X (16 threads, 46 GB), from start to the `.txt` on disk (`--no-bin`):

| n   | time   |
|-----|--------|
| 1e6 | 0.04 s |
| 1e7 | 0.24 s |
| 1e8 | 1.9 s  |
| 3e8 | 5.8 s  |
| 1e9 | 21.3 s |

1e10! has been computed out of core: a 95.7 GB file in 52 minutes under a 32 GB memory cap (with an earlier, slower build).

## Build

Linux, with GCC, GMP, FLINT 3.6 and a CPU with AVX2:

```bash
gcc -O3 -march=native -fopenmp -o factorial factorial.c -lflint -lgmp -lm
```

Without FLINT (GMP only, about 12x slower):

```bash
gcc -O3 -march=native -fopenmp -DNO_FLINT -o factorial factorial.c -lgmp -lm
```

## Usage

```bash
./factorial 1000000000 --no-bin
```

- `factorial_of_N.txt`: the decimal digits and a newline
- `factorial_of_N.bin`: a `size_t` byte count, then n! big-endian

Some options (run `./factorial` with no arguments for all of them):

| option          | effect |
|-----------------|--------|
| `--no-bin`      | skip the binary output |
| `--no-txt`      | skip the decimal output |
| `-t N`          | number of threads |
| `--mem GB`      | memory budget (default 85% of what's available) |
| `--scratch DIR` | where scratch files go when the number outgrows memory |
| `--check`       | compare against GMP's `mpz_fac_ui` (slow, for testing) |

## How it works

n! is built from its primes, `n! = 2^v2 * 5^z * prod_k Q_k^(2^k)`, with numbers kept in radix 10^18 so that no base conversion is needed (FLINT build). The comment at the top of `factorial.c` describes the method and lays out the file.

## License

The project is under the MIT license (`LICENSE`), except sections I.2 and I.3 of `factorial.c`. Those are FLINT 3.6.0's `sd_fft.c` and `sd_ifft.c`, Copyright (C) 2022 Daniel Schultz, under the GNU LGPL version 3 or later (`COPYING.LESSER` and `COPYING`).
