/*
 * factorial.c - fridj's factorial calculator
 *
 * n! in decimal, to a file, as fast as one machine can make it. On a Ryzen 7 5800X
 * (16 threads, 46 GB), from start to the .txt on disk (--no-bin):
 *
 *        1e6  0.04 s      1e7  0.24 s      1e8  1.9 s      3e8  5.8 s      1e9  21.3 s
 *
 * and 1e10! out of core: a 95.7 GB file in 52 min under a 32 GB memory cap (an earlier,
 * slower build). One file; it links GMP, and FLINT for the fast build.
 *
 * ----------------------------------------------------------------------------------------
 * how
 *
 *   n! from its primes, not from 1 * 2 * ... * n:
 *
 *       n! = 2^v2 * 5^z * prod_k Q_k^(2^k)
 *
 *   Q_k is the product of the odd primes p != 5 whose exponent in n! has bit k set. A
 *   parallel segmented sieve finds the primes and multiplies up each segment's share, the
 *   Q_k come out of product trees over the segments, and square-and-multiply from the top
 *   Q_k down does the rest: most of the work is a handful of huge squares. The bottom few
 *   Q_k are folded into one first when a cost model says that's cheaper.
 *
 *   2s and 5s pair up into the z trailing zeros, so the digits only ever come from
 *   y = n! / 10^z (the leftover 2^(v2-z) goes into the Q_k bit by bit), and the zeros are
 *   written into the file while the sieve is still running.
 *
 *   No base conversion (FLINT build): every number is kept in radix 10^18, 18 decimal
 *   digits to a 64-bit limb, from the sieve on. Printing is a few instructions a limb.
 *
 *   The products are FFTs: three primes near 2^50, FLINT's AVX2 small-prime transform
 *   (part I, which reaches into its column and row passes), and a CRT straight back to
 *   radix 10^18. Reduction, transforms, pointwise product and CRT take four passes over
 *   memory for a square instead of seven, on every thread.
 *
 *   The last multiply never makes y whole: it runs in pieces from the bottom, each
 *   piece's digits going to their place in the .txt from writer threads while the next
 *   piece is computed. The digits are checked against n! mod 2^61 - 1 taken straight
 *   from 1 * 2 * ... * n.
 *
 *   Past RAM (--no-bin): squares bigger than one FFT go Toom-k (k <= 5), and when even
 *   that won't fit, one more Toom level keeps its pieces in scratch files (--scratch).
 *
 *   The .bin comes from the same Q_k through a binary chain (GMP numbers, FLINT
 *   multiplying) run alongside. The GMP-only build, or --convert, makes y in binary and
 *   converts it: parallel divide and conquer with 10^m kept as 5^m, Newton reciprocals
 *   and Barrett division, the leaves writing straight to their place in the file.
 *
 *   Memory: big products reserve an estimate of their peak against a budget (--mem,
 *   default 85% of what's available). When it's tight they take leaner methods, go piece
 *   by piece or wait their turn, and the phases run one after another.
 *
 * ----------------------------------------------------------------------------------------
 * build
 *
 *   gcc -O3 -march=native -fopenmp -o factorial factorial.c -lflint -lgmp -lm
 *
 *   needs FLINT 3.6 (part I is that version's FFT code) and AVX2 (-march=native).
 *   GMP alone (~12x slower: 2.9 s at 1e7): add -DNO_FLINT and drop -lflint.
 *
 * run
 *
 *   ./factorial 1000000000 --no-bin          (./factorial alone lists the options)
 *
 *   factorial_of_N.txt   the decimal digits and a '\n'
 *   factorial_of_N.bin   a size_t byte count, then n! big-endian (--no-bin skips it)
 *
 * ----------------------------------------------------------------------------------------
 * contents
 *
 *   PART I    THE FFT  (FLINT build)
 *     I.1     the deepest twiddles, made on the fly
 *     I.2     FLINT 3.6.0 sd_fft.c, the forward transform   (LGPL v3+, D. Schultz)
 *     I.3     FLINT 3.6.0 sd_ifft.c, the inverse            (LGPL v3+, D. Schultz)
 *     I.4     the fused products: fz_mul, radix 10^18 in and out
 *   PART II   THE FACTORIAL
 *     II.1    tunables and helpers
 *     II.2    memory budget
 *     II.3    parallel multiplication, binary
 *     II.4    parallel division (Newton reciprocal + Barrett)
 *     II.5    compute y: the sieve, the Q_k, numbers in radix 10^18, the checksum
 *     II.6    file i/o
 *     II.7    the chain in radix 10^18: Toom past one FFT, scratch files past RAM, the
 *             last multiply streamed into the .txt  (FLINT build)
 *     II.8    decimal conversion, for a binary y  (GMP build, --convert)
 *     II.9    binary output
 *     II.10   main
 *
 *   I.2 and I.3 are FLINT's code under the GNU LGPL, version 3 or later; their notices
 *   are kept in place.
 */
#define _GNU_SOURCE

/* the FLINT build unless -DNO_FLINT */
#if !defined(USE_FLINT) && !defined(NO_FLINT)
#define USE_FLINT
#endif
#if defined(USE_FLINT) && defined(__has_include)
#if !__has_include(<flint/radix.h>)
#error "FLINT 3.6 not found: install it (with -lflint), or build with -DNO_FLINT for GMP alone"
#endif
#endif

#include <gmp.h>
#include <omp.h>
#include <pthread.h>
#include <sched.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <linux/fs.h>
#include <unistd.h>
#include <malloc.h>
#ifdef USE_FLINT
#include <flint/flint.h>
#include <flint/mpn_extras.h>
#include <flint/fmpz.h>
#include <flint/fft_small.h>
#include <flint/fft.h>
#include <flint/radix.h>
#include <flint/machine_vectors.h>
#include <flint/crt_helpers.h>
#include <flint/nmod.h>
#include <sys/mman.h>
#if __FLINT_RELEASE < 30600 || __FLINT_RELEASE >= 30700
#warning "part I is FLINT 3.6.0's FFT code: other FLINT versions are untested (a mismatch would fail the checksum)"
#endif
#endif

/* ##########################################################################################
 *
 *   PART I   THE FFT  (FLINT build)
 *
 *   A product of numbers in radix 10^18 is a cyclic convolution mod three primes near 2^50,
 *   each an FFT in AVX2 doubles (FLINT's fft_small), put back together by the CRT. FLINT's
 *   radix_mul does that in seven passes over gigabytes of transform; fz_mul (I.4) runs the
 *   same arithmetic in four (a square), by calling into the column and row passes of the
 *   transform. Those are static inside libflint, so I.2 and I.3 are the two FLINT files
 *   they are in, compiled in here. I.1 lets them make their deepest twiddles instead of
 *   reading them from a table.
 *
 * ########################################################################################## */
#ifdef USE_FLINT

/* ======================================================================
 * I.1  the deepest twiddles, made on the fly
 * ====================================================================== */

/* a 2^L-point transform's 256-point base blocks take 2^(L-1) twiddles between them from
   the table's last 8 levels: as many bytes as the data, streamed from memory once a
   transform (and 6.4 GB of table at L = 29). fz fits the table to depth fz_tw_depth(L)
   only, and a base block that wants deeper levels makes its 255 (511) from one number:
   w2((j << t) + i) = w2(i) w2(j << t) (bit reversal adds when the bits don't overlap),
   w2(j << t) = w2(j << (t+1))^2, and w2(j << 7) = w2(hi << m) w2(lo) for j << 7 =
   hi 2^m + lo, lo inside the table and w2(hi << m) = R^revbin(hi << m, V-1) by powering
   (kept per thread: a row's blocks share it). exact mod p and reduced to [-p/2, p/2] as
   FLINT's are, so the same numbers as its table bit for bit. the base block reads them
   through a copy of the context whose 8 (9) deep levels point into them */
#define FZ_TG_NC 4
static __thread struct { const sd_fft_ctx_struct *Q; ulong m, hi; double c; } fz_tg_c[FZ_TG_NC];
static __thread unsigned fz_tg_ci;
static __thread sd_fft_ctx_struct fz_tg_Q;
static __thread const sd_fft_ctx_struct *fz_tg_src;
static __thread double fz_tg_buf[512] __attribute__((aligned(64)));

static ulong fz_tg_depth(const sd_fft_ctx_struct *Q)
{
#if FLINT_USES_PTHREAD
    return (ulong)atomic_load_explicit(&Q->w2tab_depth, memory_order_acquire);
#else
    return (ulong)Q->w2tab_depth;
#endif
}

/* w2(hi << m) */
static double fz_tg_hi(const sd_fft_ctx_struct *Q, ulong m, ulong hi)
{
    for (int i = 0; i < FZ_TG_NC; i++)
        if (fz_tg_c[i].Q == Q && fz_tg_c[i].m == m && fz_tg_c[i].hi == hi) return fz_tg_c[i].c;
    ulong V = n_trailing_zeros(Q->mod.n - 1);
    if (n_nbits(hi) + m > V - 1) {
        fprintf(stderr, "fz: twiddle past the prime's 2-power roots\n");
        abort();
    }
    ulong w = nmod_pow_ui(Q->primitive_2power_root, n_revbin(hi << m, V - 1), Q->mod);
    double c = vec1d_reduce_0n_to_pmhn((double)w, Q->p);
    unsigned k = fz_tg_ci++ % FZ_TG_NC;
    fz_tg_c[k].Q = Q; fz_tg_c[k].m = m; fz_tg_c[k].hi = hi; fz_tg_c[k].c = c;
    return c;
}

/* the context for a base block of nl levels (8 or 9) at j_bits whose twiddles are table
   index j's (the forward's j, the inverse's mirror), jx its remainder past 2^(j_bits-1),
   with the table at depth d */
static const sd_fft_ctx_struct *fz_tg_make(const sd_fft_ctx_struct *Q, ulong j, ulong j_bits,
                                          ulong jx, ulong nl, ulong d)
{
    double n = Q->p, ninv = Q->pinv;
    ulong m = d - 1, x = j << (nl - 1), lo = x & (n_pow2(m) - 1);
    double D[9];
    D[nl - 1] = fz_tg_hi(Q, m, x >> m);
    if (lo) {
        ulong lb = n_nbits(lo);
        D[nl - 1] = vec1d_reduce_pm1n_to_pmhn(vec1d_mulmod(D[nl - 1], Q->w2tab[lb][lo - n_pow2(lb - 1)], n, ninv), n);
    }
    for (ulong t = nl - 1; t > 0; t--)
        D[t - 1] = vec1d_reduce_pm1n_to_pmhn(vec1d_mulmod(D[t], D[t], n, ninv), n);
    double *g = fz_tg_buf;
    const double *b = Q->w2tab[0];                 /* w2(i) = b[i] for i < 2^11 */
    g[1] = D[0];
    g[2] = D[1];
    g[3] = vec1d_reduce_pm1n_to_pmhn(vec1d_mulmod(b[1], D[1], n, ninv), n);
    vec4d n4 = vec4d_set_d(n), ninv4 = vec4d_set_d(ninv);
    for (ulong t = 2; t < nl; t++) {
        vec4d w = vec4d_set_d(D[t]);
        double *gt = g + n_pow2(t);
        ulong i = 0; do {
            vec4d y = vec4d_mulmod(vec4d_load_aligned(b + i), w, n4, ninv4);
            vec4d_store_aligned(gt + i, vec4d_reduce_pm1n_to_pmhn(y, n4));
        } while (i += 4, i < n_pow2(t));
    }
    if (fz_tg_src != Q) {
        memcpy(&fz_tg_Q, Q, sizeof fz_tg_Q);
        fz_tg_src = Q;
    }
    for (ulong t = 0; t < nl; t++)
        fz_tg_Q.w2tab[j_bits + t] = g + n_pow2(t) - (jx << t);
    return &fz_tg_Q;
}

/* the context a base block of nl levels at j_bits needs: Q itself while the table has them */
#define FZ_TG_FWD(Q, j, j_bits, j_r, nl) \
    (j_bits + nl <= fz_tg_depth(Q) ? (Q) : fz_tg_make(Q, j, j_bits, j_r, nl, fz_tg_depth(Q)))
#define FZ_TG_INV(Q, j_bits, j_mr, nl) \
    (j_bits + nl <= fz_tg_depth(Q) ? (Q) : fz_tg_make(Q, n_pow2(j_bits - 1) + j_mr, j_bits, j_mr, nl, fz_tg_depth(Q)))

/* ======================================================================
 * I.2  FLINT 3.6.0, src/fft_small/sd_fft.c: the forward transform
 *
 * I.2 and I.3 are FLINT's files as released, but for:
 *   - their #include "fft_small.h", which is <flint/fft_small.h> at the top of this file
 *   - the base blocks sd_fft_base_8_1, _8_0 and _9_1 (sd_ifft_base_* in I.3) passing
 *     FZ_TG_FWD(Q, ...) (FZ_TG_INV) to the basecase instead of Q: the context whose
 *     deep twiddle levels I.1 has made, when the table doesn't go that deep
 *   - the interface functions sd_fft_trunc and sd_ifft_trunc, renamed fz_flint_* and
 *     static (unused: fz calls the pieces under them)
 *   - #undef of their local macros at the end
 * ====================================================================== */
/*
    Copyright (C) 2022 Daniel Schultz

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

/* (fft_small.h included above) */

/*
    This module contains the function `sd_fft_trunc` to compute a truncated FFT,
    together with the helper functions and macros to implement it.
    See [vdH2004]_ for a high-level overview of the truncated FFT algorithm.

    For a concrete example, let `L = 3` and `itrunc = otrunc = 8`, so no truncation
    happens. The algorithm can be visualized by the following diagram:

         0   1   2   3   4   5   6   7
        [-------------]X[-------------]  // layer 0
         0   1   2   3   4   5   6   7
        [-----]X[-----] [-----]X[-----]  // layer 1
         0   1   2   3   4   5   6   7
        [-]X[-] [-]X[-] [-]X[-] [-]X[-]  // layer 2
         0   1   2   3   4   5   6   7

    We say:
    - at layer 0, there is 1 transform of length 8,
    - at layer 1, there are 2 independent contiguous transforms each of length 4,
    - at layer 2, there are 4 independent contiguous transforms each of length 2.

    Let `w` be an 8th root of unity. If the input array represents a polynomial
    `f(x) = sum(a[i] * x^i)`, then the output array is

        [f(w^0), f(w^4), f(w^2), f(w^6), f(w^1), f(w^5), f(w^3), f(w^7)].

    Note that the order is bit-flipped, but this is fine for us. The goal
    is to compute the convolution of two sequences, so it suffices for the FFT
    result to be permuted, as long as the inverse FFT takes into account the same
    permutation. This does not affect the pointwise multiplication either.

    The bit-flipped ordering is actually more convenient. To see why, we redraw
    the diagram above with each transform labeled with the twiddle factor:

         0   1   2   3   4   5   6   7
        [------------ w^0 ------------]  // layer 0
         0   1   2   3   4   5   6   7
        [---- w^0 ----] [---- w^2 ----]  // layer 1
         0   1   2   3   4   5   6   7
        [ w^0 ] [ w^2 ] [ w^1 ] [ w^3 ]  // layer 2
         0   1   2   3   4   5   6   7

    This is exactly the ordering of the stored even-index twiddle factors `sd_fft_ctx_w2(Q, j)`.

    Here, the diagram

         a   b
        [ w^i ]
         c   d

    corresponds to the (in-place) calculation `c = a + b * w^i`, `d = a - b * w^i`.

    In the diagram above, layer 1 is shown as 2 independent contiguous transforms
    of length 4, while layer 0 is shown as 1 contiguous transform of length 8.
    However, if we consider the flat array as a 2x4 matrix in row-major order:

        [  0   1   2   3  ]
        [                 ]
        [  4   5   6   7  ]

    the layer 0 transform can be seen as 4 independent transforms operating
    on each column:

        [  0   1   2   3  ]
        [  |   |   |   |  ]
        [  4   5   6   7  ]

    while the layer 1 transform can be seen as 2 independent transforms operating
    on each row:

        [  0---1---2---3  ]
        [                 ]
        [  4---5---6---7  ]

    That's why "column" and "row" are used in the comments henceforth.

    The exact transform above is performed by `sd_fft_basecase_3_1`.
    We call this **one contiguous 3-layer transform with lengths (8, 4, 2)**.
    This is done by one contiguous 1-layer transform with length 8, followed by
    two independent contiguous 2-layer transforms with lengths (4, 2).
    In general, an independent contiguous B-layer transforms with lengths

    (C, C/2, ..., C/2^(B-1))

    means

         0   1  ...   C-1   C   C+1 ...  2C-1    .......    (A-1)C (A-1)C+1 ...  AC-2   AC-1
        [--------X-------] [---------X-------] [-] ... [-] [-----------------X--------------]  // layer 0
         0   1  ...   C-1   C   C+1 ...  2C-1    .......    (A-1)C (A-1)C+1 ...  AC-2   AC-1
        [---X---] [--X---] [---X----] [--X---] [-] ... [-] [-------X--------] [-----X-------]  // layer 1
         0   1  ...   C-1   C   C+1 ...  2C-1    .......    (A-1)C (A-1)C+1 ...  AC-2   AC-1
          .
          .
          .
        [---X---] [--X---] [---X----] [--X---] [-] ... [-] [-------X--------] [-----X-------]  // layer B-1
         0   1  ...   C-1   C   C+1 ...  2C-1    ........   (A-1)C (A-1)C+1 ...  AC-2   AC-1

    Here, "contiguous" emphasizes that each independent transform operates on a contiguous
    block of memory. The "column" transforms are also independent, but not contiguous.

    When `L >= 4`, the order is less consistent: for `w` a 16th root of unity, the
    output array is not

        [f(w^0),  f(w^8),  f(w^4),  f(w^12),
         f(w^2),  f(w^10), f(w^6),  f(w^14),
         f(w^1),  f(w^9),  f(w^5),  f(w^13),
         f(w^3),  f(w^11), f(w^7),  f(w^15)]

    but it is instead

        [f(w^0),  f(w^2),  f(w^1),  f(w^3),
         f(w^8),  f(w^10), f(w^9),  f(w^11),
         f(w^4),  f(w^6),  f(w^5),  f(w^7),
         f(w^12), f(w^14), f(w^13), f(w^15)]

    Formally, each block of 16 consecutive terms is transposed as a 4x4 matrix.

    See the comment in `sd_fft_basecase_4_1`: a final `VEC4D_TRANSPOSE` is omitted.
    This also explains why `sd_fft_ctx_trunc_index` needs to adjust the last 4 bits of `i`.

    Because the column transforms are also independent, it is not necessary
    to handle the earlier layers strictly before the later layers either.
    For example, to do a 2-layer transform with lengths (16, 8):

         0   1   2   3   4   5   6   7   8   9   10  11  12  13  14  15
        [---------------------------- w^0 ----------------------------]
         0   1   2   3   4   5   6   7   8   9   10  11  12  13  14  15
        [------------ w^0 ------------] [------------ w^4 ------------]
         0   1   2   3   4   5   6   7   8   9   10  11  12  13  14  15

    we can first do ("#" marks the transformed entries, "-" marks the
    unmodified entries):

         0   1   2   3   4   5   6   7   8   9   10  11  12  13  14  15
        [#######--------########--------########--------########------]
         0   1   2   3   4   5   6   7   8   9   10  11  12  13  14  15
        [#######--------########------] [#######--------########------]
         0   1   2   3   4   5   6   7   8   9   10  11  12  13  14  15

    followed by:

         0   1   2   3   4   5   6   7   8   9   10  11  12  13  14  15
        [-------#######---------#######---------#######---------######]
         0   1   2   3   4   5   6   7   8   9   10  11  12  13  14  15
        [-------#######---------######] [-------#######---------######]
         0   1   2   3   4   5   6   7   8   9   10  11  12  13  14  15

    We call the two steps above a 2-layer transform with lengths (16, 8) and mask (0..2)
    and a 2-layer transform with lengths (16, 8) and mask (2..4) respectively.

    More generally, we have a B-layer transform with lengths (C, C/2, ..., C/2^(B-1))
    and mask (D..E) for 0 <= D < E <= C/2^B. The mask range is half-open: only entries
    whose index is congruent to some `i` with D <= i < E modulo C/2^B are transformed.

    ********************************************************************************

    N is supposed to be a good fit for the number of points to process per loop
    in the radix 4 butterflies. (i like butterflies. google Morpho menelaus,
    you won't be disappointed. they're beautiful)

        16x 4-wide AVX registers  => N = 8
        32x 2-wide NEON registers => N = 8
        32x 8-wide AVX512 registers  => N = ?
*/

#define N 8
#define VECND vec8d
#define VECNOP(op) TEMPLATE(VECND, op)

/********************* forward butterfly **************************************
    b0 = a0 + w*a1
    b1 = a0 - w*a1

    Many macros here come in pairs; each pair has a `PARAM` macro and a `MOTH` macro.
    They are meant to be used as::

        *_PARAM_*(...);
        ulong i = 0; do {
            *_MOTH_*(...);
        } while (i += N, i < BLK_SZ);

    The `PARAM` macro defines local variables used by the corresponding `MOTH` macro.

    The first argument `V` is usually `VECND` = `vec8d`. This means each `MOTH`
    macro invocation transforms `N = 8` entries from each `X*` argument,
    so `i` is increased by `N` each iteration.

    `j` is the twiddle table index. In the example above, we have:

         0   1   2   3   4   5   6   7
        [------------ j=0 ------------]  // layer 0
         0   1   2   3   4   5   6   7
        [---- j=0 ----] [---- j=1 ----]  // layer 1
         0   1   2   3   4   5   6   7
        [ j=0 ] [ j=1 ] [ j=2 ] [ j=3 ]  // layer 2
         0   1   2   3   4   5   6   7

    When `j == 0`, there is no need to multiply by the twiddle factor. This is why
    there is separate code for the `j == 0` (`J_IS_Z`) and `j != 0` cases.

    When the macros take separate `j_r` and `j_bits`, these values can be
    computed from `j` with the `SET_J_BITS_AND_J_R` macro.

    The following macros perform a 1-layer transform. The mask length of each
    transform is determined by the outer loop, in the example above, it is `BLK_SZ`.
    The spacing between X0 and X1 is half transform length.
*/

// here be dragons!

#define RADIX_2_FORWARD_PARAM_J_IS_Z(V, Q) \
    V n    = CAT(V, set_d)(Q->p); \
    V ninv = CAT(V, set_d)(Q->pinv);

#define RADIX_2_FORWARD_MOTH_J_IS_Z(V, X0, X1) \
{ \
    V x0, x1; \
    x0 = CAT(V, load)(X0); \
    x0 = CAT(V, reduce_to_pm1n)(x0, n, ninv); \
    x1 = CAT(V, load)(X1); \
    x1 = CAT(V, reduce_to_pm1n)(x1, n, ninv); \
    CAT(V, store)(X0, CAT(V, add)(x0, x1)); \
    CAT(V, store)(X1, CAT(V, sub)(x0, x1)); \
}

#define RADIX_2_FORWARD_PARAM_J_IS_NZ(V, Q, j_r, j_bits) \
    V w = CAT(V, set_d)(Q->w2tab[j_bits][j_r]); \
    V n    = CAT(V, set_d)(Q->p); \
    V ninv = CAT(V, set_d)(Q->pinv);

#define RADIX_2_FORWARD_MOTH_J_IS_NZ(V, X0, X1) \
{ \
    V x0, x1; \
    x0 = CAT(V, load)(X0); \
    x0 = CAT(V, reduce_to_pm1n)(x0, n, ninv); \
    x1 = CAT(V, load)(X1); \
    x1 = CAT(V, mulmod)(x1, w, n, ninv); \
    CAT(V, store)(X0, CAT(V, add)(x0, x1)); \
    CAT(V, store)(X1, CAT(V, sub)(x0, x1)); \
}

/**************** forward butterfly with truncation **************************/

#define RADIX_2_FORWARD_MOTH_TRUNC_2_1_J_IS_Z(V, X0, X1) \
{ \
    V x0, x1; \
    x0 = CAT(V, load)(X0); \
    x0 = CAT(V, reduce_to_pm1n)(x0, n, ninv); \
    x1 = CAT(V, load)(X1); \
    x1 = CAT(V, reduce_to_pm1n)(x1, n, ninv); \
    CAT(V, store)(X0, CAT(V, add)(x0, x1)); \
}

#define RADIX_2_FORWARD_MOTH_TRUNC_2_1_J_IS_NZ(V, X0, X1) \
{ \
    V x0, x1; \
    x0 = CAT(V, load)(X0); \
    x0 = CAT(V, reduce_to_pm1n)(x0, n, ninv); \
    x1 = CAT(V, load)(X1); \
    x1 = CAT(V, mulmod)(x1, w, n, ninv); \
    CAT(V, store)(X0, CAT(V, add)(x0, x1)); \
}

/********************* forward butterfly *********************
    b0 = a0 + w^2*a2 +   w*(a1 + w^2*a3)
    b1 = a0 + w^2*a2 -   w*(a1 + w^2*a3)
    b2 = a0 - w^2*a2 + i*w*(a1 - w^2*a3)
    b3 = a0 - w^2*a2 - i*w*(a1 - w^2*a3)

    aka a 2-layer transform.
*/

#define RADIX_4_FORWARD_PARAM_J_IS_Z(V, Q) \
    V iw = CAT(V, set_d)(Q->w2tab[1][0]); \
    V n    = CAT(V, set_d)(Q->p); \
    V ninv = CAT(V, set_d)(Q->pinv);

#define RADIX_4_FORWARD_MOTH_J_IS_Z(V, X0, X1, X2, X3) \
{ \
    V x0, x1, x2, x3, y0, y1, y2, y3; \
    x0 = CAT(V, load)(X0); \
    x0 = CAT(V, reduce_to_pm1n)(x0, n, ninv); \
    x1 = CAT(V, load)(X1); \
    x2 = CAT(V, load)(X2); \
    x3 = CAT(V, load)(X3); \
    x2 = CAT(V, reduce_to_pm1n)(x2, n, ninv); \
    x3 = CAT(V, reduce_to_pm1n)(x3, n, ninv); \
    y0 = CAT(V, add)(x0, x2); \
    y1 = CAT(V, add)(x1, x3); \
    y2 = CAT(V, sub)(x0, x2); \
    y3 = CAT(V, sub)(x1, x3); \
    y1 = CAT(V, reduce_to_pm1n)(y1, n, ninv); \
    y3 = CAT(V, mulmod)(y3, iw, n, ninv); \
    x0 = CAT(V, add)(y0, y1); \
    x1 = CAT(V, sub)(y0, y1); \
    x2 = CAT(V, add)(y2, y3); \
    x3 = CAT(V, sub)(y2, y3); \
    CAT(V, store)(X0, x0); \
    CAT(V, store)(X1, x1); \
    CAT(V, store)(X2, x2); \
    CAT(V, store)(X3, x3); \
}

#define RADIX_4_FORWARD_PARAM_J_IS_NZ(V, Q, j_r, j_bits) \
    FLINT_ASSERT(j_bits > 0); \
    V w  = CAT(V, set_d)(Q->w2tab[1+j_bits][2*j_r]); \
    V w2 = CAT(V, set_d)(Q->w2tab[0+j_bits][j_r]); \
    V iw = CAT(V, set_d)(Q->w2tab[1+j_bits][2*j_r+1]); \
    V n    = CAT(V, set_d)(Q->p); \
    V ninv = CAT(V, set_d)(Q->pinv);

#define RADIX_4_FORWARD_MOTH_J_IS_NZ(V, X0, X1, X2, X3) \
{ \
    V x0, x1, x2, x3, y0, y1, y2, y3; \
    x0 = CAT(V, load)(X0); \
    x0 = CAT(V, reduce_to_pm1n)(x0, n, ninv); \
    x1 = CAT(V, load)(X1); \
    x2 = CAT(V, load)(X2); \
    x3 = CAT(V, load)(X3); \
    x2 = CAT(V, mulmod)(x2, w2, n, ninv); \
    x3 = CAT(V, mulmod)(x3, w2, n, ninv); \
    y0 = CAT(V, add)(x0, x2); \
    y1 = CAT(V, add)(x1, x3); \
    y2 = CAT(V, sub)(x0, x2); \
    y3 = CAT(V, sub)(x1, x3); \
    y1 = CAT(V, mulmod)(y1, w, n, ninv); \
    y3 = CAT(V, mulmod)(y3, iw, n, ninv); \
    x0 = CAT(V, add)(y0, y1); \
    x1 = CAT(V, sub)(y0, y1); \
    x2 = CAT(V, add)(y2, y3); \
    x3 = CAT(V, sub)(y2, y3); \
    CAT(V, store)(X0, x0); \
    CAT(V, store)(X1, x1); \
    CAT(V, store)(X2, x2); \
    CAT(V, store)(X3, x3); \
}

#define LENGTH4_ANY_J(T, x0, x1, x2, x3, n, ninv, w2, w, iw) \
{ \
    T X0 = x0, X1 = x1, X2 = x2, X3 = x3, Y0, Y1, Y2, Y3; \
    X0 = CAT(T, reduce_to_pm1n)(X0, n, ninv); \
    X2 = CAT(T, mulmod)(X2, w2, n, ninv); \
    X3 = CAT(T, mulmod)(X3, w2, n, ninv); \
    Y0 = CAT(T, add)(X0, X2); \
    Y1 = CAT(T, add)(X1, X3); \
    Y2 = CAT(T, sub)(X0, X2); \
    Y3 = CAT(T, sub)(X1, X3); \
    Y1 = CAT(T, mulmod)(Y1, w, n, ninv); \
    Y3 = CAT(T, mulmod)(Y3, iw, n, ninv); \
    x0 = CAT(T, add)(Y0, Y1); \
    x1 = CAT(T, sub)(Y0, Y1); \
    x2 = CAT(T, add)(Y2, Y3); \
    x3 = CAT(T, sub)(Y2, Y3); \
}

#define LENGTH4_ZERO_J(T, x0, x1, x2, x3, n, ninv, e14) \
{ \
    T X0 = x0, X1 = x1, X2 = x2, X3 = x3, Y0, Y1, Y2, Y3; \
    X0 = CAT(T, reduce_to_pm1n)(X0, n, ninv); \
    X2 = CAT(T, reduce_to_pm1n)(X2, n, ninv); \
    X3 = CAT(T, reduce_to_pm1n)(X3, n, ninv); \
    Y0 = CAT(T, add)(X0, X2); \
    Y1 = CAT(T, add)(X1, X3); \
    Y2 = CAT(T, sub)(X0, X2); \
    Y3 = CAT(T, sub)(X1, X3); \
    Y1 = CAT(T, reduce_to_pm1n)(Y1, n, ninv); \
    Y3 = CAT(T, mulmod)(Y3, e14, n, ninv); \
    x0 = CAT(T, add)(Y0, Y1); \
    x1 = CAT(T, sub)(Y0, Y1); \
    x2 = CAT(T, add)(Y2, Y3); \
    x3 = CAT(T, sub)(Y2, Y3); \
}

/* A 3-layer transform. */

#define LENGTH8_ANY_J(T, x0, x1, x2, x3, x4, x5, x6, x7, n, ninv, w2, w, iw, ww0, ww1, ww2, ww3) \
{ \
    T X0 = x0, X1 = x1, X2 = x2, X3 = x3, X4 = x4, X5 = x5, X6 = x6, X7 = x7; \
    T Y0, Y1, Y2, Y3, Y4, Y5, Y6, Y7, Z0, Z1, Z2, Z3, Z4, Z5, Z6, Z7; \
    X0 = CAT(T, reduce_to_pm1n)(X0, n, ninv); \
    X1 = CAT(T, reduce_to_pm1n)(X1, n, ninv); \
    X4 = CAT(T, mulmod)(X4, w2, n, ninv); \
    X5 = CAT(T, mulmod)(X5, w2, n, ninv); \
    X6 = CAT(T, mulmod)(X6, w2, n, ninv); \
    X7 = CAT(T, mulmod)(X7, w2, n, ninv); \
    Y0 = CAT(T, add)(X0, X4); \
    Y1 = CAT(T, add)(X1, X5); \
    Y2 = CAT(T, add)(X2, X6); \
    Y3 = CAT(T, add)(X3, X7); \
    Y4 = CAT(T, sub)(X0, X4); \
    Y5 = CAT(T, sub)(X1, X5); \
    Y6 = CAT(T, sub)(X2, X6); \
    Y7 = CAT(T, sub)(X3, X7); \
    Y2 = CAT(T, mulmod)(Y2, w, n, ninv); \
    Y3 = CAT(T, mulmod)(Y3, w, n, ninv); \
    Y6 = CAT(T, mulmod)(Y6, iw, n, ninv); \
    Y7 = CAT(T, mulmod)(Y7, iw, n, ninv); \
    Z0 = CAT(T, add)(Y0, Y2); \
    Z1 = CAT(T, add)(Y1, Y3); \
    Z2 = CAT(T, sub)(Y0, Y2); \
    Z3 = CAT(T, sub)(Y1, Y3); \
    Z4 = CAT(T, add)(Y4, Y6); \
    Z5 = CAT(T, add)(Y5, Y7); \
    Z6 = CAT(T, sub)(Y4, Y6); \
    Z7 = CAT(T, sub)(Y5, Y7); \
    Z0 = CAT(T, reduce_to_pm1n)(Z0, n, ninv); \
    Z1 = CAT(T, mulmod)(Z1, ww0, n, ninv); \
    Z2 = CAT(T, reduce_to_pm1n)(Z2, n, ninv); \
    Z3 = CAT(T, mulmod)(Z3, ww1, n, ninv); \
    Z4 = CAT(T, reduce_to_pm1n)(Z4, n, ninv); \
    Z5 = CAT(T, mulmod)(Z5, ww2, n, ninv); \
    Z6 = CAT(T, reduce_to_pm1n)(Z6, n, ninv); \
    Z7 = CAT(T, mulmod)(Z7, ww3, n, ninv); \
    x0 = CAT(T, add)(Z0, Z1); \
    x1 = CAT(T, sub)(Z0, Z1); \
    x2 = CAT(T, add)(Z2, Z3); \
    x3 = CAT(T, sub)(Z2, Z3); \
    x4 = CAT(T, add)(Z4, Z5); \
    x5 = CAT(T, sub)(Z4, Z5); \
    x6 = CAT(T, add)(Z6, Z7); \
    x7 = CAT(T, sub)(Z6, Z7); \
}

#define LENGTH8_ZERO_J(T, x0, x1, x2, x3, x4, x5, x6, x7, n, ninv, e14, e18, e38) \
{ \
    T X0 = x0, X1 = x1, X2 = x2, X3 = x3, X4 = x4, X5 = x5, X6 = x6, X7 = x7; \
    T Y0, Y1, Y2, Y3, Y4, Y5, Y6, Y7, Z0, Z1, Z2, Z3, Z4, Z5, Z6, Z7; \
    Y0 = CAT(T, reduce_to_pm1n)(CAT(T, add)(X0, X4), n, ninv); \
    Y1 = CAT(T, reduce_to_pm1n)(CAT(T, add)(X1, X5), n, ninv); \
    Y2 = CAT(T, reduce_to_pm1n)(CAT(T, add)(X2, X6), n, ninv); \
    Y3 = CAT(T, reduce_to_pm1n)(CAT(T, add)(X3, X7), n, ninv); \
    Y4 = CAT(T, reduce_to_pm1n)(CAT(T, sub)(X0, X4), n, ninv); \
    Y5 = CAT(T, reduce_to_pm1n)(CAT(T, sub)(X1, X5), n, ninv); \
    Y6 = CAT(T, reduce_to_pm1n)(CAT(T, sub)(X2, X6), n, ninv); \
    Y7 = CAT(T, reduce_to_pm1n)(CAT(T, sub)(X3, X7), n, ninv); \
    Z0 = CAT(T, add)(Y0, Y2); \
    Z1 = CAT(T, add)(Y1, Y3); \
    Z2 = CAT(T, sub)(Y0, Y2); \
    Z3 = CAT(T, sub)(Y1, Y3); \
    Y6 = CAT(T, mulmod)(e14, Y6, n, ninv); \
    Y7 = CAT(T, mulmod)(e14, Y7, n, ninv); \
    Z4 = CAT(T, add)(Y4, Y6); \
    Z5 = CAT(T, add)(Y5, Y7); \
    Z6 = CAT(T, sub)(Y4, Y6); \
    Z7 = CAT(T, sub)(Y5, Y7); \
    x0 = CAT(T, add)(Z0, Z1); \
    x1 = CAT(T, sub)(Z0, Z1); \
    Z3 = CAT(T, mulmod)(e14, Z3, n, ninv); \
    Z5 = CAT(T, mulmod)(e18, Z5, n, ninv); \
    Z7 = CAT(T, mulmod)(e38, Z7, n, ninv); \
    x2 = CAT(T, add)(Z2, Z3); \
    x3 = CAT(T, sub)(Z2, Z3); \
    x4 = CAT(T, add)(Z4, Z5); \
    x5 = CAT(T, sub)(Z4, Z5); \
    x6 = CAT(T, add)(Z6, Z7); \
    x7 = CAT(T, sub)(Z6, Z7); \
}


/**************** basecase transform of size 2^m **********************/
/* template<int m, bool j_is_zero> sd_fft_basecase(Q, X, j_r, j_bits)

    With notation as above: sd_fft_basecase_{m} performs a contiguous m-layer
    transform with lengths (2^m, 2^(m-1), ..., 2^1).  */

static void sd_fft_basecase_0_1(const sd_fft_ctx_t FLINT_UNUSED(Q), double* FLINT_UNUSED(X))
{
}


static void sd_fft_basecase_1_1(const sd_fft_ctx_t Q, double* X)
{
    double n    = Q->p;
    double ninv = Q->pinv;
    double x0 = vec1d_reduce_to_pm1n(X[0], n, ninv);
    double x1 = vec1d_reduce_to_pm1n(X[1], n, ninv);
    X[0] = vec1d_add(x0, x1);
    X[1] = vec1d_sub(x0, x1);
}


static void sd_fft_basecase_2_1(const sd_fft_ctx_t Q, double* X)
{
    LENGTH4_ZERO_J(vec1d, X[0], X[1], X[2], X[3], Q->p, Q->pinv, Q->w2tab[1][0])
}


static void sd_fft_basecase_3_1(const sd_fft_ctx_t Q, double* X)
{
    LENGTH8_ZERO_J(vec1d, X[0], X[1], X[2], X[3], X[4], X[5], X[6], X[7], Q->p, Q->pinv,
                   Q->w2tab[1][0], Q->w2tab[2][0], Q->w2tab[2][1])
}


/* missing final transpose gives length >= 16 a worse-than-bit-reversed order */
static void sd_fft_basecase_4_1(const sd_fft_ctx_t Q, double* X)
{
    vec4d n    = vec4d_set_d(Q->p);
    vec4d ninv = vec4d_set_d(Q->pinv);
    vec4d w, w2, iw, u, v;

    vec4d x0 = vec4d_load(X+4*0);
    vec4d x1 = vec4d_load(X+4*1);
    vec4d x2 = vec4d_load(X+4*2);
    vec4d x3 = vec4d_load(X+4*3);

    FLINT_ASSERT(SD_FFT_CTX_W2TAB_INIT >= 4); /* Q.w2tab[0] points to consecutive entries */
    iw = vec4d_set_d(Q->w2tab[0][1]);
    LENGTH4_ZERO_J(vec4d, x0,x1,x2,x3, n,ninv, iw);

    u = vec4d_load_aligned(&Q->w2tab[0][0]);
    v = vec4d_load_aligned(&Q->w2tab[0][4]);
    w2 = u;
    w  = vec4d_unpack_lo_permute_0_2_1_3(u, v);
    iw = vec4d_unpack_hi_permute_0_2_1_3(u, v);
    VEC4D_TRANSPOSE(x0,x1,x2,x3, x0,x1,x2,x3);
    LENGTH4_ANY_J(vec4d, x0,x1,x2,x3, n,ninv, w2, w,iw);

    /* VEC4D_TRANSPOSE(x0,x1,x2,x3, x0,x1,x2,x3) */ /* skipped */
    vec4d_store(X+4*0, x0);
    vec4d_store(X+4*1, x1);
    vec4d_store(X+4*2, x2);
    vec4d_store(X+4*3, x3);
}

static void sd_fft_basecase_4_0(const sd_fft_ctx_t Q, double* X, ulong j_r, ulong j_bits)
{
    vec4d n    = vec4d_set_d(Q->p);
    vec4d ninv = vec4d_set_d(Q->pinv);
    vec4d w, w2, iw, u, v;

    vec4d x0 = vec4d_load(X+4*0);
    vec4d x1 = vec4d_load(X+4*1);
    vec4d x2 = vec4d_load(X+4*2);
    vec4d x3 = vec4d_load(X+4*3);

    w2 = vec4d_set_d(Q->w2tab[0+j_bits][1*j_r+0]);
    w  = vec4d_set_d(Q->w2tab[1+j_bits][2*j_r+0]);
    iw = vec4d_set_d(Q->w2tab[1+j_bits][2*j_r+1]);
    LENGTH4_ANY_J(vec4d, x0,x1,x2,x3, n,ninv, w2, w,iw);

    u  = vec4d_load_aligned(&Q->w2tab[3+j_bits][8*j_r+0]);
    v  = vec4d_load_aligned(&Q->w2tab[3+j_bits][8*j_r+4]);
    w2 = vec4d_load_aligned(&Q->w2tab[2+j_bits][4*j_r+0]);
    w  = vec4d_unpack_lo_permute_0_2_1_3(u, v);
    iw = vec4d_unpack_hi_permute_0_2_1_3(u, v);
    VEC4D_TRANSPOSE(x0,x1,x2,x3, x0,x1,x2,x3);
    LENGTH4_ANY_J(vec4d, x0,x1,x2,x3, n,ninv, w2, w,iw);

    /* VEC4D_TRANSPOSE(x0,x1,x2,x3, x0,x1,x2,x3) */ /* skipped */
    vec4d_store(X+4*0, x0);
    vec4d_store(X+4*1, x1);
    vec4d_store(X+4*2, x2);
    vec4d_store(X+4*3, x3);
}

/*
The length 32 transform can be broken up as
   (a) 8 transforms of length 4 within columns, followed by 4 transforms of length 8 in the rows, or
   (b) 4 transforms of length 8 within columns, followed by 8 transforms of length 4 in the rows
Since the length 16 basecase is missing the final 4x4 transpose, so the output
is worse than bit-reversed. If the length 32 transform used a order different from 16's,
then we will have a problem at a higher level since it would be difficult to keep track
of what basecase happened to have been used. Therefore, the length 16 and 32 basecases
should produce the same order, and this is easier with (b).
*/
static void sd_fft_basecase_5_1(const sd_fft_ctx_t Q, double* X)
{
    vec4d n    = vec4d_set_d(Q->p);
    vec4d ninv = vec4d_set_d(Q->pinv);
    vec4d u, v, w0, ww0, ww1, www2, www3;

    vec4d x0 = vec4d_load(X+4*0);
    vec4d x1 = vec4d_load(X+4*1);
    vec4d x2 = vec4d_load(X+4*2);
    vec4d x3 = vec4d_load(X+4*3);
    vec4d x4 = vec4d_load(X+4*4);
    vec4d x5 = vec4d_load(X+4*5);
    vec4d x6 = vec4d_load(X+4*6);
    vec4d x7 = vec4d_load(X+4*7);

    ww1  = vec4d_set_d(Q->w2tab[1][0]);
    www2 = vec4d_set_d(Q->w2tab[2][0]);
    www3 = vec4d_set_d(Q->w2tab[2][1]);
    LENGTH8_ZERO_J(vec4d, x0,x1,x2,x3,x4,x5,x6,x7, n,ninv, ww1, www2,www3);

    VEC4D_TRANSPOSE(x0,x1,x2,x3, x0,x1,x2,x3);
    VEC4D_TRANSPOSE(x4,x5,x6,x7, x4,x5,x6,x7);

    /* j = 0, 1, 2, 3 */
    w0  = vec4d_set_d4(Q->w2tab[0][0], Q->w2tab[0+(1)][1*(0)+0], Q->w2tab[0+(2)][1*(0)+0], Q->w2tab[0+(2)][1*(1)+0]);
    ww0 = vec4d_set_d4(Q->w2tab[0][0], Q->w2tab[1+(1)][2*(0)+0], Q->w2tab[1+(2)][2*(0)+0], Q->w2tab[1+(2)][2*(1)+0]);
    ww1 = vec4d_set_d4(Q->w2tab[1][0], Q->w2tab[1+(1)][2*(0)+1], Q->w2tab[1+(2)][2*(0)+1], Q->w2tab[1+(2)][2*(1)+1]);
    LENGTH4_ANY_J(vec4d, x0,x1,x2,x3, n,ninv, w0,ww0,ww1);

    /* j = 4, 5, 6, 7 */
    w0 = vec4d_set_d4(Q->w2tab[0+(3)][1*(0)+0], Q->w2tab[0+(3)][1*(1)+0], Q->w2tab[0+(3)][1*(2)+0], Q->w2tab[0+(3)][1*(3)+0]);
    u  = vec4d_load_aligned(&Q->w2tab[1+(3)][2*(0)+0]);
    v  = vec4d_load_aligned(&Q->w2tab[1+(3)][2*(0)+4]);
    ww0 = vec4d_unpack_lo_permute_0_2_1_3(u, v);
    ww1 = vec4d_unpack_hi_permute_0_2_1_3(u, v);
    LENGTH4_ANY_J(vec4d, x4,x5,x6,x7, n,ninv, w0,ww0,ww1);

    /* VEC4D_TRANSPOSE(x0,x1,x2,x3, x0,x1,x2,x3); */ /* skipped */
    /* VEC4D_TRANSPOSE(x4,x5,x6,x7, x4,x5,x6,x7); */
    vec4d_store(X+4*0, x0);
    vec4d_store(X+4*1, x1);
    vec4d_store(X+4*2, x2);
    vec4d_store(X+4*3, x3);
    vec4d_store(X+4*4, x4);
    vec4d_store(X+4*5, x5);
    vec4d_store(X+4*6, x6);
    vec4d_store(X+4*7, x7);
}

static void sd_fft_basecase_5_0(const sd_fft_ctx_t Q, double* X, ulong j_r, ulong j_bits)
{
    vec4d n    = vec4d_set_d(Q->p);
    vec4d ninv = vec4d_set_d(Q->pinv);
    vec4d u, v, w0, ww0, ww1, www0, www1, www2, www3;

    vec4d x0 = vec4d_load(X+4*0);
    vec4d x1 = vec4d_load(X+4*1);
    vec4d x2 = vec4d_load(X+4*2);
    vec4d x3 = vec4d_load(X+4*3);
    vec4d x4 = vec4d_load(X+4*4);
    vec4d x5 = vec4d_load(X+4*5);
    vec4d x6 = vec4d_load(X+4*6);
    vec4d x7 = vec4d_load(X+4*7);

    w0   = vec4d_set_d(Q->w2tab[0+j_bits][1*j_r+0]);
    ww0  = vec4d_set_d(Q->w2tab[1+j_bits][2*j_r+0]);
    ww1  = vec4d_set_d(Q->w2tab[1+j_bits][2*j_r+1]);
    www0 = vec4d_set_d(Q->w2tab[2+j_bits][4*j_r+0]);
    www1 = vec4d_set_d(Q->w2tab[2+j_bits][4*j_r+1]);
    www2 = vec4d_set_d(Q->w2tab[2+j_bits][4*j_r+2]);
    www3 = vec4d_set_d(Q->w2tab[2+j_bits][4*j_r+3]);
    LENGTH8_ANY_J(vec4d, x0,x1,x2,x3,x4,x5,x6,x7, n,ninv, w0, ww0,ww1, www0,www1,www2,www3);

    VEC4D_TRANSPOSE(x0,x1,x2,x3, x0,x1,x2,x3);
    VEC4D_TRANSPOSE(x4,x5,x6,x7, x4,x5,x6,x7);

    /* j = 8*j+0, 8*j+1, 8*j+2, 8*j+3 */
    w0 = vec4d_load_aligned(&Q->w2tab[0+(3+j_bits)][1*(8*j_r+0)+0]);
    u  = vec4d_load_aligned(&Q->w2tab[1+(3+j_bits)][2*(8*j_r+0)+0]);
    v  = vec4d_load_aligned(&Q->w2tab[1+(3+j_bits)][2*(8*j_r+0)+4]);
    ww0 = vec4d_unpack_lo_permute_0_2_1_3(u, v);
    ww1 = vec4d_unpack_hi_permute_0_2_1_3(u, v);
    LENGTH4_ANY_J(vec4d, x0,x1,x2,x3,n,ninv, w0, ww0, ww1);

    /* j = 8*j+4, 8*j+5, 8*j+6, 8*j+7 */
    w0 = vec4d_load_aligned(&Q->w2tab[0+(3+j_bits)][1*(8*j_r+4)+0]);
    u  = vec4d_load_aligned(&Q->w2tab[1+(3+j_bits)][2*(8*j_r+4)+0]);
    v  = vec4d_load_aligned(&Q->w2tab[1+(3+j_bits)][2*(8*j_r+4)+4]);
    ww0 = vec4d_unpack_lo_permute_0_2_1_3(u, v);
    ww1 = vec4d_unpack_hi_permute_0_2_1_3(u, v);
    LENGTH4_ANY_J(vec4d, x4,x5,x6,x7,n,ninv, w0, ww0, ww1);

    /* VEC4D_TRANSPOSE(x0,x1,x2,x3, x0,x1,x2,x3); */ /* skipped */
    /* VEC4D_TRANSPOSE(x4,x5,x6,x7, x4,x5,x6,x7); */
    vec4d_store(X+4*0, x0);
    vec4d_store(X+4*1, x1);
    vec4d_store(X+4*2, x2);
    vec4d_store(X+4*3, x3);
    vec4d_store(X+4*4, x4);
    vec4d_store(X+4*5, x5);
    vec4d_store(X+4*6, x6);
    vec4d_store(X+4*7, x7);
}


/* use with n = m-2 and m >= 6 */
#define EXTEND_BASECASE(n, m) \
static void CAT3(sd_fft_basecase, m, 1)(const sd_fft_ctx_t Q, double* X) \
{ \
    ulong l = n_pow2(m - 2); \
    RADIX_4_FORWARD_PARAM_J_IS_Z(VECND, Q) \
    ulong i = 0; do { \
        RADIX_4_FORWARD_MOTH_J_IS_Z(VECND, X+0*l+i, X+1*l+i, X+2*l+i, X+3*l+i) \
    } while (i += N, i < l); \
    CAT3(sd_fft_basecase, n, 1)(Q, X+0*l); \
    CAT3(sd_fft_basecase, n, 0)(Q, X+1*l, 0, 1); \
    CAT3(sd_fft_basecase, n, 0)(Q, X+2*l, 0, 2); \
    CAT3(sd_fft_basecase, n, 0)(Q, X+3*l, 1, 2); \
} \
static void CAT3(sd_fft_basecase, m, 0)(const sd_fft_ctx_t Q, double* X, ulong j_r, ulong j_bits) \
{ \
    ulong l = n_pow2(m - 2); \
    RADIX_4_FORWARD_PARAM_J_IS_NZ(VECND, Q, j_r, j_bits) \
    ulong i = 0; do { \
        RADIX_4_FORWARD_MOTH_J_IS_NZ(VECND, X+0*l+i, X+1*l+i, X+2*l+i, X+3*l+i) \
    } while (i += N, i < l); \
    CAT3(sd_fft_basecase, n, 0)(Q, X+0*l, 4*j_r+0, j_bits+2); \
    CAT3(sd_fft_basecase, n, 0)(Q, X+1*l, 4*j_r+1, j_bits+2); \
    CAT3(sd_fft_basecase, n, 0)(Q, X+2*l, 4*j_r+2, j_bits+2); \
    CAT3(sd_fft_basecase, n, 0)(Q, X+3*l, 4*j_r+3, j_bits+2); \
}
EXTEND_BASECASE(4, 6)
EXTEND_BASECASE(5, 7)
EXTEND_BASECASE(6, 8)
EXTEND_BASECASE(7, 9)
#undef EXTEND_BASECASE

/* The `sd_fft_base_{m}_*` functions take `j`, unlike `sd_fft_basecase_{m}_*`
   which takes `j_r` and `j_bits` (or nothing, if `j` is zero).  */

/* parameter 1: j can be zero */
static void sd_fft_base_8_1(const sd_fft_ctx_t Q, double* x, ulong j)
{
    ulong j_bits, j_r;

    FLINT_ASSERT(8 == LG_BLK_SZ);

    SET_J_BITS_AND_J_R(j_bits, j_r, j);

    if (FLINT_UNLIKELY(j == 0))
        sd_fft_basecase_8_1(Q, x);
    else
        sd_fft_basecase_8_0(FZ_TG_FWD(Q, j, j_bits, j_r, 8), x, j_r, j_bits);   /* fz: was Q */
}

/* parameter 0: j cannot be zero */
static void sd_fft_base_8_0(const sd_fft_ctx_t Q, double* x, ulong j)
{
    ulong j_bits, j_r;

    FLINT_ASSERT(j != 0);
    FLINT_ASSERT(8 == LG_BLK_SZ);

    SET_J_BITS_AND_J_R(j_bits, j_r, j);

    sd_fft_basecase_8_0(FZ_TG_FWD(Q, j, j_bits, j_r, 8), x, j_r, j_bits);   /* fz: was Q */
}

static void sd_fft_base_9_1(const sd_fft_ctx_t Q, double* x, ulong j)
{
    ulong j_bits, j_r;

    FLINT_ASSERT(8 == LG_BLK_SZ);

    SET_J_BITS_AND_J_R(j_bits, j_r, j);

    if (FLINT_UNLIKELY(j == 0))
        sd_fft_basecase_9_1(Q, x);
    else
        sd_fft_basecase_9_0(FZ_TG_FWD(Q, j, j_bits, j_r, 9), x, j_r, j_bits);   /* fz: was Q */
}


/**************** forward butterfly with truncation (i like butterflies :D)**************************/

/*
    Let `D = X1-X0`, measured in `double` entries. Assume `D = X2-X1 = X3-X2` and `D >= BLK_SZ`.
    `sd_fft_moth_trunc_block_{itrunc}_{otrunc}_{j_is_zero}` computes a possibly
    truncated 2-layer transform with lengths (4*D, 2*D) and mask (0..BLK_SZ).
    Only the first `itrunc` blocks are read (`2 <= itrunc <= 4`),
    missing input blocks are treated as zero, and only the first `otrunc` output
    blocks are written (`1 <= otrunc <= 4`).
*/

/* third parameter is j == 0 */
#define DEFINE_IT(itrunc, otrunc) \
static void CAT4(sd_fft_moth_trunc_block, itrunc, otrunc, 1)( \
    const sd_fft_ctx_t Q, \
    ulong FLINT_UNUSED(j_r), ulong FLINT_UNUSED(j_bits), \
    double* X0, double* X1, double* X2, double* X3) \
{ \
    RADIX_4_FORWARD_PARAM_J_IS_Z(VECND, Q); \
    ulong i = 0; do { \
        VECND x0, x1, x2, x3, y0, y1, y2, y3; \
        x0 = x1 = x2 = x3 = VECNOP(zero)(); \
        if (0 < itrunc) x0 = VECNOP(load)(X0+i); \
        if (0 < itrunc) x0 = VECNOP(reduce_to_pm1n)(x0, n, ninv); \
        if (1 < itrunc) x1 = VECNOP(load)(X1+i); \
        if (2 < itrunc) x2 = VECNOP(load)(X2+i); \
        if (2 < itrunc) x2 = VECNOP(reduce_to_pm1n)(x2, n, ninv); \
        if (3 < itrunc) x3 = VECNOP(load)(X3+i); \
        if (3 < itrunc) x3 = VECNOP(reduce_to_pm1n)(x3, n, ninv); \
        y0 = (2 < itrunc) ? VECNOP(add)(x0, x2) : x0; \
        y1 = (3 < itrunc) ? VECNOP(add)(x1, x3) : x1; \
        y2 = (2 < itrunc) ? VECNOP(sub)(x0, x2) : x0; \
        y3 = (3 < itrunc) ? VECNOP(sub)(x1, x3) : x1; \
        y1 = VECNOP(reduce_to_pm1n)(y1, n, ninv); \
        y3 = VECNOP(mulmod)(y3, iw, n, ninv); \
        x0 = VECNOP(add)(y0, y1); \
        x1 = VECNOP(sub)(y0, y1); \
        x2 = VECNOP(add)(y2, y3); \
        x3 = VECNOP(sub)(y2, y3); \
        if (0 < otrunc) VECNOP(store)(X0+i, x0); \
        if (1 < otrunc) VECNOP(store)(X1+i, x1); \
        if (2 < otrunc) VECNOP(store)(X2+i, x2); \
        if (3 < otrunc) VECNOP(store)(X3+i, x3); \
    } while (i += N, i < BLK_SZ); \
    FLINT_ASSERT(i == BLK_SZ); \
} \
static void CAT4(sd_fft_moth_trunc_block, itrunc, otrunc, 0)( \
    const sd_fft_ctx_t Q, \
    ulong j_r, ulong j_bits, \
    double* X0, double* X1, double* X2, double* X3) \
{ \
    RADIX_4_FORWARD_PARAM_J_IS_NZ(VECND, Q, j_r, j_bits); \
    ulong i = 0; do { \
        VECND x0, x1, x2, x3, y0, y1, y2, y3; \
        x0 = x1 = x2 = x3 = VECNOP(zero)(); \
        if (0 < itrunc) x0 = VECNOP(load)(X0+i); \
        if (0 < itrunc) x0 = VECNOP(reduce_to_pm1n)(x0, n, ninv); \
        if (1 < itrunc) x1 = VECNOP(load)(X1+i); \
        if (2 < itrunc) x2 = VECNOP(load)(X2+i); \
        if (2 < itrunc) x2 = VECNOP(mulmod)(x2, w2, n, ninv); \
        if (3 < itrunc) x3 = VECNOP(load)(X3+i); \
        if (3 < itrunc) x3 = VECNOP(mulmod)(x3, w2, n, ninv); \
        y0 = (2 < itrunc) ? VECNOP(add)(x0, x2) : x0; \
        y1 = (3 < itrunc) ? VECNOP(add)(x1, x3) : x1; \
        y2 = (2 < itrunc) ? VECNOP(sub)(x0, x2) : x0; \
        y3 = (3 < itrunc) ? VECNOP(sub)(x1, x3) : x1; \
        y1 = VECNOP(mulmod)(y1, w, n, ninv); \
        y3 = VECNOP(mulmod)(y3, iw, n, ninv); \
        x0 = VECNOP(add)(y0, y1); \
        x1 = VECNOP(sub)(y0, y1); \
        x2 = VECNOP(add)(y2, y3); \
        x3 = VECNOP(sub)(y2, y3); \
        if (0 < otrunc) VECNOP(store)(X0+i, x0); \
        if (1 < otrunc) VECNOP(store)(X1+i, x1); \
        if (2 < otrunc) VECNOP(store)(X2+i, x2); \
        if (3 < otrunc) VECNOP(store)(X3+i, x3); \
    } while (i += N, i < BLK_SZ); \
    FLINT_ASSERT(i == BLK_SZ); \
}

DEFINE_IT(2, 1)
DEFINE_IT(2, 2)
DEFINE_IT(2, 3)
DEFINE_IT(2, 4)
DEFINE_IT(3, 1)
DEFINE_IT(3, 2)
DEFINE_IT(3, 3)
DEFINE_IT(3, 4)
DEFINE_IT(4, 1)
DEFINE_IT(4, 2)
DEFINE_IT(4, 3)
DEFINE_IT(4, 4)
#undef DEFINE_IT

/************************ the recursive stuff ********************************/

/*
    Compute an untruncated k-layer transform with lengths
    (BLK_SZ*S*2^k, BLK_SZ*S*2^(k-1), ..., BLK_SZ*S*2) and mask (0..BLK_SZ).
*/
static void sd_fft_no_trunc_block(
    const sd_fft_ctx_t Q,
    double* x,
    ulong S, /* stride */
    ulong k, /* BLK_SZ transforms each of length 2^k */
    ulong j)
{
    ulong j_bits, j_r;

    if (k > 4)
    {
        ulong k1 = k/2;
        ulong k2 = k - k1;

        ulong l2 = n_pow2(k2);
        ulong a = 0; do {
            sd_fft_no_trunc_block(Q, x + BLK_SZ*(a*S), S<<k2, k1, j);
        } while (a++, a < l2);

        /* row ffts */
        ulong l1 = n_pow2(k1);
        ulong b = 0; do {
            sd_fft_no_trunc_block(Q, x + BLK_SZ*((b<<k2)*S), S, k2, (j<<k1) + b);
        } while (b++, b < l1);

        return;
    }

    SET_J_BITS_AND_J_R(j_bits, j_r, j);

    if (k >= 2)
    {
        ulong k1 = 2;
        ulong k2 = k - k1;
        ulong l2 = n_pow2(k2);

        /* column ffts */
        if (FLINT_UNLIKELY(j_bits == 0))
        {
            RADIX_4_FORWARD_PARAM_J_IS_Z(VECND, Q)
            ulong a = 0; do {
                double* X0 = x + BLK_SZ*(a*S + (S<<k2)*0);
                double* X1 = x + BLK_SZ*(a*S + (S<<k2)*1);
                double* X2 = x + BLK_SZ*(a*S + (S<<k2)*2);
                double* X3 = x + BLK_SZ*(a*S + (S<<k2)*3);
                ulong i = 0; do {
                    RADIX_4_FORWARD_MOTH_J_IS_Z(VECND, X0+i, X1+i, X2+i, X3+i);
                } while (i += N, i < BLK_SZ);
            } while (a++, a < l2);
        }
        else
        {
            RADIX_4_FORWARD_PARAM_J_IS_NZ(VECND, Q, j_r, j_bits)
            ulong a = 0; do {
                double* X0 = x + BLK_SZ*(a*S + (S<<k2)*0);
                double* X1 = x + BLK_SZ*(a*S + (S<<k2)*1);
                double* X2 = x + BLK_SZ*(a*S + (S<<k2)*2);
                double* X3 = x + BLK_SZ*(a*S + (S<<k2)*3);
                ulong i = 0; do {
                    RADIX_4_FORWARD_MOTH_J_IS_NZ(VECND, X0+i, X1+i, X2+i, X3+i);
                } while (i += N, i < BLK_SZ);
            } while (a++, a < l2);
        }

        if (l2 == 1)
            return;

        /* row ffts */
        ulong l1 = n_pow2(k1);
        ulong b = 0; do {
            sd_fft_no_trunc_block(Q, x + BLK_SZ*((b<<k2)*S), S, k2, (j<<k1) + b);
        } while (b++, b < l1);
    }
    else if (k == 1)
    {
        double* X0 = x + BLK_SZ*(S*0);
        double* X1 = x + BLK_SZ*(S*1);
        if (FLINT_UNLIKELY(j_bits == 0))
        {
            RADIX_2_FORWARD_PARAM_J_IS_Z(VECND, Q)
            ulong i = 0; do {
                RADIX_2_FORWARD_MOTH_J_IS_Z(VECND, X0+i, X1+i);
            } while (i += N, i < BLK_SZ);
        }
        else
        {
            RADIX_2_FORWARD_PARAM_J_IS_NZ(VECND, Q, j_r, j_bits)
            ulong i = 0; do {
                RADIX_2_FORWARD_MOTH_J_IS_NZ(VECND, X0+i, X1+i);
            } while (i += N, i < BLK_SZ);
        }
    }
}

/*
    Computes an untruncated (LG_BLK_SZ + k)-layer contiguous transform with
    lengths (BLK_SZ*2^k, BLK_SZ*2^(k-1), ..., BLK_SZ, BLK_SZ/2, ..., 2).
*/
static void sd_fft_no_trunc_internal(
    const sd_fft_ctx_t Q,
    double* x,
    ulong k,    /* 1 transform of length BLK_SZ*2^k */
    ulong j)    /* twist param */
{
    if (k > 2)
    {
        ulong k1 = k/2;
        ulong k2 = k - k1;

        /* column ffts */
        ulong l2 = n_pow2(k2);
        ulong a = 0; do {
            sd_fft_no_trunc_block(Q, x + BLK_SZ*a, n_pow2(k2), k1, j);
        } while (a++, a < l2);

        /* row ffts */
        ulong l1 = n_pow2(k1);
        ulong b = 0; do {
            sd_fft_no_trunc_internal(Q, x + BLK_SZ*(b<<k2), k2, (j<<k1) + b);
        } while (b++, b < l1);

        return;
    }

    if (k == 2)
    {
        /* k1 = 2; k2 = 0 */
        sd_fft_no_trunc_block(Q, x, 1, 2, j);
        sd_fft_base_8_1(Q, x + BLK_SZ*0, 4*j + 0);
        sd_fft_base_8_0(Q, x + BLK_SZ*1, 4*j + 1);
        sd_fft_base_8_0(Q, x + BLK_SZ*2, 4*j + 2);
        sd_fft_base_8_0(Q, x + BLK_SZ*3, 4*j + 3);
    }
    else if (k == 1)
    {
        sd_fft_base_9_1(Q, x, j);
    }
    else
    {
        /* currently unreachable because all ffts are called with k > 0 */
        sd_fft_base_8_1(Q, x, j);
    }
}


static void sd_fft_trunc_block(
    const sd_fft_ctx_t Q,
    double* x,
    ulong S,
    ulong k, /* transform length 2^k */
    ulong j,
    ulong itrunc,
    ulong otrunc)
{
    ulong j_bits, j_r;

    FLINT_ASSERT(itrunc <= n_pow2(k));
    FLINT_ASSERT(otrunc <= n_pow2(k));

    if (otrunc < 1)
        return;

    if (itrunc <= 1)
    {
        if (itrunc < 1)
        {
            for (ulong a = 0; a < otrunc; a++)
            {
                double* X0 = x + BLK_SZ*(S*a);
                VECND z = VECNOP(zero)();
                ulong i = 0; do {
                    VECNOP(store)(X0+i, z);
                } while (i += N, i < BLK_SZ);
            }
        }
        else
        {
            double* X0 = x + BLK_SZ*(S*0);
            for (ulong a = 1; a < otrunc; a++)
            {
                double* X1 = x + BLK_SZ*(S*a);
                ulong i = 0; do {
                    VECND u = VECNOP(load)(X0+i);
                    VECNOP(store)(X1+i, u);
                } while (i += N, i < BLK_SZ);
            }
        }

        return;
    }

    if (itrunc == otrunc && otrunc == n_pow2(k))
    {
        sd_fft_no_trunc_block(Q, x, S, k, j);
        return;
    }

    if (k > 2)
    {
        ulong k1 = k/2;
        ulong k2 = k - k1;

        ulong l2 = n_pow2(k2);
        ulong n1 = otrunc >> k2;
        ulong n2 = otrunc & (l2 - 1);
        ulong z1 = itrunc >> k2;
        ulong z2 = itrunc & (l2 - 1);
        ulong n1p = n1 + (n2 != 0);
        ulong z2p = n_min(l2, itrunc);

        /* columns */
        for (ulong a = 0; a < z2p; a++)
            sd_fft_trunc_block(Q, x + BLK_SZ*(a*S), S << k2, k1, j, z1 + (a < z2), n1p);

        /* full rows */
        for (ulong b = 0; b < n1; b++)
            sd_fft_trunc_block(Q, x + BLK_SZ*(b*(S << k2)), S, k2, (j << k1) + b, z2p, l2);

        /* last partial row */
        if (n2 > 0)
            sd_fft_trunc_block(Q, x + BLK_SZ*(n1*(S << k2)), S, k2, (j << k1) + n1, z2p, n2);

        return;
    }

    SET_J_BITS_AND_J_R(j_bits, j_r, j);

    if (k == 2)
    {
#define IT(ii, oo) CAT4(sd_fft_moth_trunc_block, ii, oo, 0), \
                   CAT4(sd_fft_moth_trunc_block, ii, oo, 1)
#define LOOKUP_IT(ii, oo, j_is_zero) tab[(j_is_zero) + 2*((oo)-1 + 4*((ii)-2))]
        static void (*tab[3*4*2])(const sd_fft_ctx_t, ulong, ulong, double*, double*, double*, double*) =
                        {IT(2,1), IT(2,2), IT(2,3), IT(2,4),
                         IT(3,1), IT(3,2), IT(3,3), IT(3,4),
                         IT(4,1), IT(4,2), IT(4,3), IT(4,4)};

        double* X0 = x + BLK_SZ*(S*0);
        double* X1 = x + BLK_SZ*(S*1);
        double* X2 = x + BLK_SZ*(S*2);
        double* X3 = x + BLK_SZ*(S*3);
        LOOKUP_IT(itrunc, otrunc, j == 0)(Q, j_r, j_bits, X0, X1, X2, X3);
#undef LOOKUP_IT
#undef IT
    }
    else if (k == 1)
    {
        double* X0 = x + BLK_SZ*(S*0);
        double* X1 = x + BLK_SZ*(S*1);
        FLINT_ASSERT(itrunc == 2);
        FLINT_ASSERT(otrunc == 1);
        if (FLINT_UNLIKELY(j_bits == 0))
        {
            RADIX_2_FORWARD_PARAM_J_IS_Z(VECND, Q)
            ulong i = 0; do {
                RADIX_2_FORWARD_MOTH_TRUNC_2_1_J_IS_Z(VECND, X0 + i, X1 + i);
            } while (i += N, i < BLK_SZ);
        }
        else
        {
            RADIX_2_FORWARD_PARAM_J_IS_NZ(VECND, Q, j_r, j_bits)
            ulong i = 0; do {
                RADIX_2_FORWARD_MOTH_TRUNC_2_1_J_IS_NZ(VECND, X0 + i, X1 + i);
            } while (i += N, i < BLK_SZ);
        }
    }
}


static void sd_fft_trunc_internal(
    const sd_fft_ctx_t Q,
    double* x,      /* x = data + BLK_SZ*I  where I = starting index */
    ulong k,        /* transform length BLK_SZ*2^k */
    ulong j,
    ulong itrunc,   /* actual trunc is BLK_SZ*itrunc */
    ulong otrunc)   /* actual trunc is BLK_SZ*otrunc */
{
    if (otrunc < 1)
        return;

    if (itrunc < 1)
    {
        for (ulong a = 0; a < otrunc; a++)
        {
            double* X0 = x + BLK_SZ*a;
            VECND z = VECNOP(zero)();
            ulong i = 0; do {
                VECNOP(store)(X0 + i, z);
            } while (i += N, i < BLK_SZ);
        }

        return;
    }

    if (itrunc == otrunc && otrunc == n_pow2(k))
    {
        sd_fft_no_trunc_internal(Q, x, k, j);
        return;
    }

    if (k > 2)
    {
        ulong k1 = k/2;
        ulong k2 = k - k1;

        ulong l2 = n_pow2(k2);
        ulong n1 = otrunc >> k2;
        ulong n2 = otrunc & (l2 - 1);
        ulong z1 = itrunc >> k2;
        ulong z2 = itrunc & (l2 - 1);
        ulong n1p = n1 + (n2 != 0);
        ulong z2p = n_min(l2, itrunc);

        /* columns */
        for (ulong a = 0; a < z2p; a++)
            sd_fft_trunc_block(Q, x + BLK_SZ*a, n_pow2(k2), k1, j, z1 + (a < z2), n1p);

        /* full rows */
        for (ulong b = 0; b < n1; b++)
            sd_fft_trunc_internal(Q, x + BLK_SZ*(b << k2), k2, (j << k1) + b, z2p, l2);

        /* last partial row */
        if (n2 > 0)
            sd_fft_trunc_internal(Q, x + BLK_SZ*(n1 << k2), k2, (j << k1) + n1, z2p, n2);

        return;
    }

    if (k == 2)
    {
        sd_fft_trunc_block(Q, x, 1, 2, j, itrunc, otrunc);
                        sd_fft_base_8_1(Q, x + BLK_SZ*0, 4*j + 0);
        if (otrunc > 1) sd_fft_base_8_0(Q, x + BLK_SZ*1, 4*j + 1);
        if (otrunc > 2) sd_fft_base_8_0(Q, x + BLK_SZ*2, 4*j + 2);
        if (otrunc > 3) sd_fft_base_8_0(Q, x + BLK_SZ*3, 4*j + 3);
    }
    else if (k == 1)
    {
        sd_fft_trunc_block(Q, x, 1, 1, j, itrunc, otrunc);
                        sd_fft_base_8_1(Q, x + BLK_SZ*0, 2*j + 0);
        if (otrunc > 1) sd_fft_base_8_0(Q, x + BLK_SZ*1, 2*j + 1);
    }
    else
    {
        /* currently unreachable for the same reason */
        sd_fft_base_8_1(Q, x, j);
    }
}

/********************* interface functions ***********************/

/*
Compute a truncated FFT in place in `d`, assuming all terms after the first `itrunc`
are zero.

The output satisfies
    eval_poly(in_data, sd_fft_ctx_w(Q, i)) = out_data[sd_fft_ctx_trunc_index(L, i)]
for all `0 <= i < otrunc`. This invariant is tested in `test/t-sd_fft.c`.
Usually, it only makes sense to have `otrunc >= itrunc` and `n_max(itrunc, otrunc) >= 2^(L-1)`.
The array `d` needs to have size at least `2^L`.
*/
static __attribute__((unused)) void fz_flint_sd_fft_trunc(
    sd_fft_ctx_t Q,
    double* d,
    ulong L,    /* convolution length 2^L */
    ulong itrunc, ulong otrunc)
{
    FLINT_ASSERT(itrunc <= n_pow2(L));
    FLINT_ASSERT(otrunc <= n_pow2(L));

    sd_fft_ctx_fit_depth(Q, L);

    if (L > LG_BLK_SZ)
    {
        ulong new_itrunc, new_otrunc;

        new_itrunc = n_cdiv(itrunc, BLK_SZ);
        new_otrunc = n_cdiv(otrunc, BLK_SZ);
        /* this isn't very clever */
        for (int i = 0; i < ((-(int)itrunc)&(BLK_SZ-1)); i++)
            d[itrunc+i] = 0.0;

        sd_fft_trunc_internal(Q, d, L - LG_BLK_SZ, 0, new_itrunc, new_otrunc);
        return;
    }

    /* neither is this */
    for (int i = itrunc; i < (1<<L); i++)
        d[i] = 0;

    /* L=8 reads from w2tab[7] */
    FLINT_ASSERT(LG_BLK_SZ <= SD_FFT_CTX_W2TAB_INIT);

    switch (L) {
        case 0: sd_fft_basecase_0_1(Q, d); break;
        case 1: sd_fft_basecase_1_1(Q, d); break;
        case 2: sd_fft_basecase_2_1(Q, d); break;
        case 3: sd_fft_basecase_3_1(Q, d); break;
        case 4: sd_fft_basecase_4_1(Q, d); break;
        case 5: sd_fft_basecase_5_1(Q, d); break;
        case 6: sd_fft_basecase_6_1(Q, d); break;
        case 7: sd_fft_basecase_7_1(Q, d); break;
        case 8: sd_fft_basecase_8_1(Q, d); break;
        default: FLINT_ASSERT(0);
    }
}
#undef N
#undef VECND
#undef VECNOP
/* ======================================================================
 * I.3  FLINT 3.6.0, src/fft_small/sd_ifft.c: the inverse transform
 *      (changed as I.2 says)
 * ====================================================================== */
/*
    Copyright (C) 2022 Daniel Schultz

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

/* (fft_small.h included above) */

/*
    N is supposed to be a good fit for the number of points to process per loop
    in the radix 4 inverse butterflies.

    M is supposed to be <= N and is used for truncation formulas that have
    a larger register pressure.
*/

#define N 8
#define VECND vec8d
#define VECNOP(op) vec8d_##op

#define M 4
#define VECMD vec4d
#define VECMOP(op) vec4d_##op


/************************** inverse butterfly *********************************
    2*a0 =      (b0 + b1)
    2*a1 = w^-1*(b0 - b1)
    W := -w^-1
*/
#define RADIX_2_REVERSE_PARAM_J_IS_Z(V, Q) \
    V n    = V##_set_d(Q->p); \
    V ninv = V##_set_d(Q->pinv);

#define RADIX_2_REVERSE_MOTH_J_IS_Z(V, X0, X1) \
{ \
    V x0, x1, y0, y1; \
    x0 = V##_load(X0); \
    x1 = V##_load(X1); \
    y0 = V##_add(x0, x1); \
    y1 = V##_sub(x0, x1); \
    y0 = V##_reduce_to_pm1n(y0, n, ninv); \
    y1 = V##_reduce_to_pm1n(y1, n, ninv); \
    V##_store(X0, y0); \
    V##_store(X1, y1); \
}

#define RADIX_2_REVERSE_PARAM_J_IS_NZ(V, Q, j_mr, j_bits) \
    V W = V##_set_d(Q->w2tab[j_bits][j_mr]); \
    V n    = V##_set_d(Q->p); \
    V ninv = V##_set_d(Q->pinv);

#define RADIX_2_REVERSE_MOTH_J_IS_NZ(V, X0, X1) \
{ \
    V x0, x1, y0, y1; \
    x0 = V##_load(X0); \
    x1 = V##_load(X1); \
    y0 = V##_add(x0, x1); \
    y1 = V##_sub(x1, x0); \
    y0 = V##_reduce_to_pm1n(y0, n, ninv); \
    y1 = V##_mulmod(y1, W, n, ninv); \
    V##_store(X0, y0); \
    V##_store(X1, y1); \
}

#define _RADIX_2_REVERSE_PARAM_J_IS_Z(...)  RADIX_2_REVERSE_PARAM_J_IS_Z(__VA_ARGS__)
#define _RADIX_2_REVERSE_MOTH_J_IS_Z(...)   RADIX_2_REVERSE_MOTH_J_IS_Z(__VA_ARGS__)
#define _RADIX_2_REVERSE_PARAM_J_IS_NZ(...) RADIX_2_REVERSE_PARAM_J_IS_NZ(__VA_ARGS__)
#define _RADIX_2_REVERSE_MOTH_J_IS_NZ(...)  RADIX_2_REVERSE_MOTH_J_IS_NZ(__VA_ARGS__)

/****************** inverse butterfly with truncation ************************/

/* the legal functions must be implemented */
#define DEFINE_IT(nn, zz, ff) \
static void CAT4(radix_2_moth_inv_trunc_block, nn, zz, ff)( \
    const sd_fft_ctx_t FLINT_UNUSED(Q), \
    ulong FLINT_UNUSED(j), \
    double* FLINT_UNUSED(X0), double* FLINT_UNUSED(X1)) \
{ \
    int l = 2; \
    flint_printf("function l = %d, n = %d, z = %d, f = %d", l, nn, zz, ff); \
    if (1 <= zz && zz <= 2 && nn <= zz && 1 <= nn+ff && nn+ff <= l) \
        flint_throw(FLINT_ERROR, " is not implemented\n"); \
    else \
        flint_throw(FLINT_ERROR, " does not exist and should not be called\n"); \
}

DEFINE_IT(0,1,0)
DEFINE_IT(0,2,0)
DEFINE_IT(2,1,0)
DEFINE_IT(2,1,1)
DEFINE_IT(2,2,0)
DEFINE_IT(2,2,1)
#undef DEFINE_IT


/* {x0, x1} = {2*x0 - w*x1, x0 - w*x1} */
static void radix_2_moth_inv_trunc_block_1_2_1(
    const sd_fft_ctx_t Q,
    ulong j,
    double* X0, double* X1)
{
    VECND n    = VECNOP(set_d)(Q->p);
    VECND ninv = VECNOP(set_d)(Q->pinv);
    VECND w = VECNOP(set_d)(sd_fft_ctx_w2(Q, j));
    VECND c = VECNOP(set_d)(2);
    ulong i = 0; do {
        VECND a, b, u, v;
        a = VECNOP(load)(X0 + i);
        b = VECNOP(load)(X1 + i);
        b = VECNOP(nmulmod)(b, w, n, ninv);
        u = VECNOP(fmadd)(c, a, b);
        v = VECNOP(add)(a, b);
        u = VECNOP(reduce_to_pm1n)(u, n, ninv);
        v = VECNOP(reduce_to_pm1n)(v, n, ninv);
        VECNOP(store)(X0 + i, u);
        VECNOP(store)(X1 + i, v);
    } while (i += N, i < BLK_SZ);
    FLINT_ASSERT(i == BLK_SZ);
}

/* {x0} = {2*x0 - w*x1} */
static void radix_2_moth_inv_trunc_block_1_2_0(
    const sd_fft_ctx_t Q,
    ulong j,
    double* X0, double* X1)
{
    VECND n    = VECNOP(set_d)(Q->p);
    VECND ninv = VECNOP(set_d)(Q->pinv);
    VECND w = VECNOP(set_d)(sd_fft_ctx_w2(Q, j));
    VECND c = VECNOP(set_d)(2);
    ulong i = 0; do {
        VECND a, b, u;
        a = VECNOP(load)(X0 + i);
        b = VECNOP(load)(X1 + i);
        b = VECNOP(mulmod)(b, w, n, ninv);
        u = VECNOP(fmsub)(c, a, b);
        u = VECNOP(reduce_to_pm1n)(u, n, ninv);
        VECNOP(store)(X0 + i, u);
    } while (i += N, i < BLK_SZ);
    FLINT_ASSERT(i == BLK_SZ);
}

/* {x0, x1} = {2*x0, x0} */
static void radix_2_moth_inv_trunc_block_1_1_1(
    const sd_fft_ctx_t Q,
    ulong FLINT_UNUSED(j),
    double* X0, double* X1)
{
    VECND n    = VECNOP(set_d)(Q->p);
    VECND ninv = VECNOP(set_d)(Q->pinv);
    ulong i = 0; do {
        VECND a, u;
        a = VECNOP(load)(X0 + i);
        u = VECNOP(add)(a, a);
        u = VECNOP(reduce_to_pm1n)(u, n, ninv);
        VECNOP(store)(X0 + i, u);
        VECNOP(store)(X1 + i, a);
    } while (i += N, i < BLK_SZ);
    FLINT_ASSERT(i == BLK_SZ);
}

/* {x0} = {2*x0} */
static void radix_2_moth_inv_trunc_block_1_1_0(
    const sd_fft_ctx_t Q,
    ulong FLINT_UNUSED(j),
    double* X0, double* FLINT_UNUSED(X1))
{
    VECND n    = VECNOP(set_d)(Q->p);
    VECND ninv = VECNOP(set_d)(Q->pinv);
    ulong i = 0; do {
        VECND a;
        a = VECNOP(load)(X0 + i);
        a = VECNOP(add)(a, a);
        a = VECNOP(reduce_to_pm1n)(a, n, ninv);
        VECNOP(store)(X0 + i, a);
    } while (i += N, i < BLK_SZ);
    FLINT_ASSERT(i == BLK_SZ);
}

/* {x0} = {(x0 + w*x1)/2} */
static void radix_2_moth_inv_trunc_block_0_2_1(
    const sd_fft_ctx_t Q,
    ulong j,
    double* X0, double* X1)
{
    VECND n    = VECNOP(set_d)(Q->p);
    VECND ninv = VECNOP(set_d)(Q->pinv);
    VECND w = VECNOP(set_d)(sd_fft_ctx_w2(Q, j));
    VECND c = VECNOP(set_d)(vec1d_fnmadd(0.5, Q->p, 0.5));
    ulong i = 0; do {
        VECND a, b;
        a = VECNOP(load)(X0 + i);
        b = VECNOP(load)(X1 + i);
        b = VECNOP(mulmod)(b, w, n, ninv);
        a = VECNOP(add)(a, b);
        a = VECNOP(mulmod)(a, c, n, ninv);
        VECNOP(store)(X0 + i, a);
    } while (i += N, i < BLK_SZ);
    FLINT_ASSERT(i == BLK_SZ);
}

/* {x0} = {(x0)/2} */
static void radix_2_moth_inv_trunc_block_0_1_1(
    const sd_fft_ctx_t Q,
    ulong FLINT_UNUSED(j),
    double* X0, double* FLINT_UNUSED(X1))
{
    VECND n    = VECNOP(set_d)(Q->p);
    VECND ninv = VECNOP(set_d)(Q->pinv);
    VECND c = VECNOP(set_d)(vec1d_fnmadd(0.5, Q->p, 0.5));
    ulong i = 0; do {
        VECND a;
        a = VECNOP(load)(X0 + i);
        a = VECNOP(mulmod)(a, c, n, ninv);
        VECNOP(store)(X0 + i, a);
    } while (i += N, i < BLK_SZ);
    FLINT_ASSERT(i == BLK_SZ);
}

/************************* inverse butterfly **********************************
    4*a0 =            (b0 + b1) +        (b2 + b3)
    4*a1 =       w^-1*(b0 - b1) - i*w^-1*(b2 - b3)
    4*a2 = w^-2*(     (b0 + b1) -        (b2 + b3))
    4*a3 = w^-2*(w^-1*(b0 - b1) + i*w^-1*(b2 - b3))
    W  := -w^-1
    W2 := -w^-2
    IW := i*w^-1
*/
#define RADIX_4_REVERSE_PARAM_J_IS_Z(V, Q) \
    V IW = V##_set_d(Q->w2tab[0][1]); \
    V n    = V##_set_d(Q->p); \
    V ninv = V##_set_d(Q->pinv); \

#define RADIX_4_REVERSE_MOTH_J_IS_Z(V, X0, X1, X2, X3) \
{ \
    V x0, x1, x2, x3, y0, y1, y2, y3; \
    x0 = V##_load(X0); \
    x1 = V##_load(X1); \
    x2 = V##_load(X2); \
    x3 = V##_load(X3); \
    y0 = V##_add(x0, x1); \
    y1 = V##_add(x2, x3); \
    y2 = V##_sub(x0, x1); \
    y3 = V##_sub(x2, x3); \
    y0 = V##_reduce_to_pm1n(y0, n, ninv); \
    y1 = V##_reduce_to_pm1n(y1, n, ninv); \
    y2 = V##_reduce_to_pm1n(y2, n, ninv); \
    y3 = V##_mulmod(y3, IW, n, ninv); \
    V##_store(X0, V##_add(y0, y1)); \
    V##_store(X2, V##_sub(y0, y1)); \
    V##_store(X1, V##_sub(y2, y3)); \
    V##_store(X3, V##_add(y2, y3)); \
}

#define RADIX_4_REVERSE_PARAM_J_IS_NZ(V, Q, j_mr, j_bits) \
    V W  = V##_set_d(Q->w2tab[1+j_bits][2*j_mr+1]); \
    V W2 = V##_set_d(Q->w2tab[0+j_bits][j_mr]); \
    V IW = V##_set_d(Q->w2tab[1+j_bits][2*j_mr+0]); \
    V n    = V##_set_d(Q->p); \
    V ninv = V##_set_d(Q->pinv); \

#define RADIX_4_REVERSE_MOTH_J_IS_NZ(V, X0, X1, X2, X3) \
{ \
    V x0, x1, x2, x3, y0, y1, y2, y3; \
    x0 = V##_load(X0); \
    x1 = V##_load(X1); \
    x2 = V##_load(X2); \
    x3 = V##_load(X3); \
    y0 = V##_add(x0, x1); \
    y1 = V##_add(x2, x3); \
    y2 = V##_sub(x0, x1); \
    y3 = V##_sub(x3, x2); \
    y2 = V##_mulmod(y2, W, n, ninv); \
    y3 = V##_mulmod(y3, IW, n, ninv); \
    x0 = V##_add(y0, y1); \
    x1 = V##_sub(y3, y2); \
    V##_store(X1, x1); \
    x2 = V##_sub(y1, y0); \
    x3 = V##_add(y3, y2); \
    x0 = V##_reduce_to_pm1n(x0, n, ninv); \
    x2 = V##_mulmod(x2, W2, n, ninv); \
    x3 = V##_mulmod(x3, W2, n, ninv); \
    V##_store(X0, x0); \
    V##_store(X2, x2); \
    V##_store(X3, x3); \
}

#define _RADIX_4_REVERSE_PARAM_J_IS_Z(...)  RADIX_4_REVERSE_PARAM_J_IS_Z(__VA_ARGS__)
#define _RADIX_4_REVERSE_MOTH_J_IS_Z(...)   RADIX_4_REVERSE_MOTH_J_IS_Z(__VA_ARGS__)
#define _RADIX_4_REVERSE_PARAM_J_IS_NZ(...) RADIX_4_REVERSE_PARAM_J_IS_NZ(__VA_ARGS__)
#define _RADIX_4_REVERSE_MOTH_J_IS_NZ(...)  RADIX_4_REVERSE_MOTH_J_IS_NZ(__VA_ARGS__)


#define LENGTH2INV_ANY_J(T, x0, x1, n, ninv, w0) \
{ \
   T Z0 = x0, Z1 = x1; \
   x0 = CAT(T, reduce_to_pm1n)(CAT(T, add)(Z0, Z1), n, ninv); \
   x1 = CAT(T, mulmod)(CAT(T, sub)(Z1, Z0), w0, n, ninv); \
}

#define LENGTH2INV_ZERO_J(T, x0, x1, n, ninv) \
{ \
   T Z0 = x0, Z1 = x1; \
   x0 = CAT(T, reduce_to_pm1n)(CAT(T, add)(Z0, Z1), n, ninv); \
   x1 = CAT(T, reduce_to_pm1n)(CAT(T, sub)(Z0, Z1), n, ninv); \
}

#define LENGTH4INV_ANY_J(T, x0, x1, x2, x3, n, ninv, w0, ww0, ww1) \
{ \
    T X0 = x0, X1 = x1, X2 = x2, X3 = x3, Y0, Y1, Y2, Y3, Z0, Z1, Z2, Z3; \
    Y0 = CAT(T, add)(X0, X1); \
    Y1 = CAT(T, add)(X2, X3); \
    Y2 = CAT(T, sub)(X0, X1); \
    Y3 = CAT(T, sub)(X3, X2); \
    Y2 = CAT(T, mulmod)(Y2, ww0, n, ninv); \
    Y3 = CAT(T, mulmod)(Y3, ww1, n, ninv); \
    Z0 = CAT(T, add)(Y0, Y1); \
    Z1 = CAT(T, sub)(Y3, Y2); \
    Z2 = CAT(T, sub)(Y1, Y0); \
    Z3 = CAT(T, add)(Y3, Y2); \
    x0 = CAT(T, reduce_to_pm1n)(Z0, n, ninv); \
    x1 = Z1; \
    x2 = CAT(T, mulmod)(Z2, w0, n, ninv); \
    x3 = CAT(T, mulmod)(Z3, w0, n, ninv); \
}

#define LENGTH4INV_ZERO_J(T, x0, x1, x2, x3, n, ninv, ww1) \
{ \
    T X0 = x0, X1 = x1, X2 = x2, X3 = x3, Y0, Y1, Y2, Y3; \
    Y0 = CAT(T, add)(X0, X1); \
    Y1 = CAT(T, add)(X2, X3); \
    Y2 = CAT(T, sub)(X0, X1); \
    Y3 = CAT(T, sub)(X2, X3); \
    Y0 = CAT(T, reduce_to_pm1n)(Y0, n, ninv); \
    Y1 = CAT(T, reduce_to_pm1n)(Y1, n, ninv); \
    Y2 = CAT(T, reduce_to_pm1n)(Y2, n, ninv); \
    Y3 = CAT(T, mulmod)(Y3, ww1, n, ninv); \
    x0 = CAT(T, add)(Y0, Y1); \
    x2 = CAT(T, sub)(Y0, Y1); \
    x1 = CAT(T, sub)(Y2, Y3); \
    x3 = CAT(T, add)(Y2, Y3); \
}

#define LENGTH8INV_ANY_J(T, x0, x1, x2, x3, x4, x5, x6, x7, n, ninv, w0, ww0, ww1, www0, www1, www2, www3) \
{ \
    T A0 = x0, A1 = x1, A2 = x2, A3 = x3, A4 = x4, A5 = x5, A6 = x6, A7 = x7; \
    LENGTH2INV_ANY_J(T, A0,A1, n,ninv, www0) \
    LENGTH2INV_ANY_J(T, A2,A3, n,ninv, www1) \
    LENGTH2INV_ANY_J(T, A4,A5, n,ninv, www2) \
    LENGTH2INV_ANY_J(T, A6,A7, n,ninv, www3) \
    LENGTH4INV_ANY_J(T, A0,A2,A4,A6, n,ninv, w0,ww0,ww1) \
    LENGTH4INV_ANY_J(T, A1,A3,A5,A7, n,ninv, w0,ww0,ww1) \
    x0 = A0; \
    x1 = A1; \
    x2 = A2; \
    x3 = A3; \
    x4 = A4; \
    x5 = A5; \
    x6 = A6; \
    x7 = A7; \
}

#define LENGTH8INV_ZERO_J(T, x0, x1, x2, x3, x4, x5, x6, x7, n, ninv, ww1, www2, www3) \
{ \
    T A0 = x0, A1 = x1, A2 = x2, A3 = x3, A4 = x4, A5 = x5, A6 = x6, A7 = x7; \
    LENGTH2INV_ZERO_J(T, A0,A1, n,ninv) \
    LENGTH2INV_ANY_J(T, A2,A3, n,ninv, ww1) \
    LENGTH2INV_ANY_J(T, A4,A5, n,ninv, www2) \
    LENGTH2INV_ANY_J(T, A6,A7, n,ninv, www3) \
    LENGTH4INV_ZERO_J(T, A0,A2,A4,A6, n,ninv, ww1) \
    LENGTH4INV_ZERO_J(T, A1,A3,A5,A7, n,ninv, ww1) \
    x0 = A0; \
    x1 = A1; \
    x2 = A2; \
    x3 = A3; \
    x4 = A4; \
    x5 = A5; \
    x6 = A6; \
    x7 = A7; \
}

/************ basecase inverse transform of size dividing BLK_SZ *****************/

static void sd_ifft_basecase_0_1(const sd_fft_ctx_t FLINT_UNUSED(Q), double* FLINT_UNUSED(X))
{
}


static void sd_ifft_basecase_1_1(const sd_fft_ctx_t Q, double* X)
{
    LENGTH2INV_ZERO_J(vec1d, X[0], X[1], Q->p, Q->pinv);
}


static void sd_ifft_basecase_2_1(const sd_fft_ctx_t Q, double* X)
{
    LENGTH4INV_ZERO_J(vec1d, X[0], X[1], X[2], X[3], Q->p, Q->pinv, Q->w2tab[1][0]);
}


static void sd_ifft_basecase_3_1(const sd_fft_ctx_t Q, double* X)
{
    LENGTH8INV_ZERO_J(vec1d, X[0], X[1], X[2], X[3], X[4], X[5], X[6], X[7], Q->p, Q->pinv,
                      Q->w2tab[1][0], Q->w2tab[2][1], Q->w2tab[2][0]);
}


static void sd_ifft_basecase_4_1(const sd_fft_ctx_t Q, double* X)
{
    vec4d n    = vec4d_set_d(Q->p);
    vec4d ninv = vec4d_set_d(Q->pinv);
    vec4d W, W2, IW;

    vec4d x0 = vec4d_load(X+4*0);
    vec4d x1 = vec4d_load(X+4*1);
    vec4d x2 = vec4d_load(X+4*2);
    vec4d x3 = vec4d_load(X+4*3);

    W  = vec4d_set_d4(-Q->w2tab[0][0], Q->w2tab[0][3], Q->w2tab[0][7], Q->w2tab[0][5]);
    IW = vec4d_set_d4( Q->w2tab[0][1], Q->w2tab[0][2], Q->w2tab[0][6], Q->w2tab[0][4]);
    W2 = vec4d_set_d4(-Q->w2tab[0][0], Q->w2tab[0][1], Q->w2tab[0][3], Q->w2tab[0][2]);
    LENGTH4INV_ANY_J(vec4d, x0,x1,x2,x3, n,ninv, W2, W, IW);
    VEC4D_TRANSPOSE(x0,x1,x2,x3, x0,x1,x2,x3);

    IW = vec4d_set_d(Q->w2tab[0][1]);
    LENGTH4INV_ZERO_J(vec4d, x0,x1,x2,x3, n,ninv, IW);

    vec4d_store(X+4*0, x0);
    vec4d_store(X+4*1, x1);
    vec4d_store(X+4*2, x2);
    vec4d_store(X+4*3, x3);
}

static void sd_ifft_basecase_4_0(const sd_fft_ctx_t Q, double* X, ulong j_mr, ulong j_bits)
{
    vec4d n    = vec4d_set_d(Q->p);
    vec4d ninv = vec4d_set_d(Q->pinv);
    vec4d W, W2, IW, u, v;

    vec4d x0 = vec4d_load(X+4*0);
    vec4d x1 = vec4d_load(X+4*1);
    vec4d x2 = vec4d_load(X+4*2);
    vec4d x3 = vec4d_load(X+4*3);

    W2 = vec4d_load_aligned(&Q->w2tab[2+j_bits][4*j_mr+0]); /* a b c d */
    W2 = vec4d_permute_3_2_1_0(W2);                         /* d c b a */
    u  = vec4d_load_aligned(&Q->w2tab[3+j_bits][8*j_mr+0]); /* 0 1 2 3 */
    v  = vec4d_load_aligned(&Q->w2tab[3+j_bits][8*j_mr+4]); /* 4 5 6 7 */
    W  = vec4d_unpackhi_permute_3_1_2_0(u, v);              /* 7 5 3 1 */
    IW = vec4d_unpacklo_permute_3_1_2_0(u, v);              /* 6 4 2 0 */
    LENGTH4INV_ANY_J(vec4d, x0,x1,x2,x3, n,ninv, W2, W, IW);
    VEC4D_TRANSPOSE(x0,x1,x2,x3, x0,x1,x2,x3);

    W  = vec4d_set_d(Q->w2tab[1+j_bits][2*j_mr+1]);
    IW = vec4d_set_d(Q->w2tab[1+j_bits][2*j_mr+0]);
    W2 = vec4d_set_d(Q->w2tab[0+j_bits][1*j_mr+0]);
    LENGTH4INV_ANY_J(vec4d, x0,x1,x2,x3, n,ninv, W2, W, IW);

    vec4d_store(X+4*0, x0);
    vec4d_store(X+4*1, x1);
    vec4d_store(X+4*2, x2);
    vec4d_store(X+4*3, x3);
}


static void sd_ifft_basecase_5_1(const sd_fft_ctx_t Q, double* X)
{
    vec4d n    = vec4d_set_d(Q->p);
    vec4d ninv = vec4d_set_d(Q->pinv);
    vec4d w0, ww0, ww1, www2, www3;

    vec4d x0 = vec4d_load(X+4*0);
    vec4d x1 = vec4d_load(X+4*1);
    vec4d x2 = vec4d_load(X+4*2);
    vec4d x3 = vec4d_load(X+4*3);
    vec4d x4 = vec4d_load(X+4*4);
    vec4d x5 = vec4d_load(X+4*5);
    vec4d x6 = vec4d_load(X+4*6);
    vec4d x7 = vec4d_load(X+4*7);

    /* j = 0, 1, 2, 3  then {j,2j+0,2j+1}^-1 in each column */
    w0  = vec4d_set_d4(-Q->w2tab[0][0], Q->w2tab[1][0], Q->w2tab[2][1], Q->w2tab[2][0]);
    ww0 = vec4d_set_d4(-Q->w2tab[0][0], Q->w2tab[2][1], Q->w2tab[3][3], Q->w2tab[3][1]);
    ww1 = vec4d_set_d4( Q->w2tab[1][0], Q->w2tab[2][0], Q->w2tab[3][2], Q->w2tab[3][0]);
    LENGTH4INV_ANY_J(vec4d, x0,x1,x2,x3, n,ninv, w0, ww0, ww1);

    /* j = 4, 5, 6, 7  then {j,2j+0,2j+1}^-1 in each column */
    w0  = vec4d_set_d4(Q->w2tab[3][3], Q->w2tab[3][2], Q->w2tab[3][1], Q->w2tab[3][0]);
    ww0 = vec4d_set_d4(Q->w2tab[4][7], Q->w2tab[4][5], Q->w2tab[4][3], Q->w2tab[4][1]);
    ww1 = vec4d_set_d4(Q->w2tab[4][6], Q->w2tab[4][4], Q->w2tab[4][2], Q->w2tab[4][0]);
    LENGTH4INV_ANY_J(vec4d, x4,x5,x6,x7, n,ninv, w0, ww0, ww1);

    VEC4D_TRANSPOSE(x0,x1,x2,x3, x0,x1,x2,x3);
    VEC4D_TRANSPOSE(x4,x5,x6,x7, x4,x5,x6,x7);

    ww1  = vec4d_set_d(Q->w2tab[1][0]);
    www2 = vec4d_set_d(Q->w2tab[2][1]);
    www3 = vec4d_set_d(Q->w2tab[2][0]);
    LENGTH8INV_ZERO_J(vec4d, x0,x1,x2,x3,x4,x5,x6,x7, n,ninv, ww1, www2,www3);

    vec4d_store(X+4*0, x0);
    vec4d_store(X+4*1, x1);
    vec4d_store(X+4*2, x2);
    vec4d_store(X+4*3, x3);
    vec4d_store(X+4*4, x4);
    vec4d_store(X+4*5, x5);
    vec4d_store(X+4*6, x6);
    vec4d_store(X+4*7, x7);
}

static void sd_ifft_basecase_5_0(const sd_fft_ctx_t Q, double* X, ulong j_mr, ulong j_bits)
{
    vec4d n    = vec4d_set_d(Q->p);
    vec4d ninv = vec4d_set_d(Q->pinv);
    vec4d u, v, w0, ww0, ww1, www0, www1, www2, www3;

    vec4d x0 = vec4d_load(X+4*0);
    vec4d x1 = vec4d_load(X+4*1);
    vec4d x2 = vec4d_load(X+4*2);
    vec4d x3 = vec4d_load(X+4*3);
    vec4d x4 = vec4d_load(X+4*4);
    vec4d x5 = vec4d_load(X+4*5);
    vec4d x6 = vec4d_load(X+4*6);
    vec4d x7 = vec4d_load(X+4*7);

    w0 = vec4d_load_aligned(&Q->w2tab[3+j_bits][8*j_mr+4]);
    w0 = vec4d_permute_3_2_1_0(w0);
    u  = vec4d_load_aligned(&Q->w2tab[4+j_bits][16*j_mr+8]);
    v  = vec4d_load_aligned(&Q->w2tab[4+j_bits][16*j_mr+12]);
    ww0 = vec4d_unpackhi_permute_3_1_2_0(u, v);
    ww1 = vec4d_unpacklo_permute_3_1_2_0(u, v);
    LENGTH4INV_ANY_J(vec4d, x0,x1,x2,x3, n,ninv, w0,ww0,ww1);

    w0 = vec4d_load_aligned(&Q->w2tab[3+j_bits][8*j_mr+0]);
    w0 = vec4d_permute_3_2_1_0(w0);
    u  = vec4d_load_aligned(&Q->w2tab[4+j_bits][16*j_mr+0]);
    v  = vec4d_load_aligned(&Q->w2tab[4+j_bits][16*j_mr+4]);
    ww0 = vec4d_unpackhi_permute_3_1_2_0(u, v);
    ww1 = vec4d_unpacklo_permute_3_1_2_0(u, v);
    LENGTH4INV_ANY_J(vec4d, x4,x5,x6,x7, n,ninv, w0,ww0,ww1);

    VEC4D_TRANSPOSE(x0,x1,x2,x3, x0,x1,x2,x3);
    VEC4D_TRANSPOSE(x4,x5,x6,x7, x4,x5,x6,x7);

    w0   = vec4d_set_d(Q->w2tab[0+j_bits][1*j_mr+0]);
    ww0  = vec4d_set_d(Q->w2tab[1+j_bits][2*j_mr+1]);
    ww1  = vec4d_set_d(Q->w2tab[1+j_bits][2*j_mr+0]);
    www0 = vec4d_set_d(Q->w2tab[2+j_bits][4*j_mr+3]);
    www1 = vec4d_set_d(Q->w2tab[2+j_bits][4*j_mr+2]);
    www2 = vec4d_set_d(Q->w2tab[2+j_bits][4*j_mr+1]);
    www3 = vec4d_set_d(Q->w2tab[2+j_bits][4*j_mr+0]);
    LENGTH8INV_ANY_J(vec4d, x0,x1,x2,x3,x4,x5,x6,x7, n,ninv, w0, ww0,ww1, www0,www1,www2,www3);

    vec4d_store(X+4*0, x0);
    vec4d_store(X+4*1, x1);
    vec4d_store(X+4*2, x2);
    vec4d_store(X+4*3, x3);
    vec4d_store(X+4*4, x4);
    vec4d_store(X+4*5, x5);
    vec4d_store(X+4*6, x6);
    vec4d_store(X+4*7, x7);
}


/* use with n = m-2 and m >= 6 */
#define EXTEND_BASECASE(n, m) \
static void CAT3(sd_ifft_basecase, m, 1)(const sd_fft_ctx_t Q, double* X) \
{ \
    ulong l = n_pow2(m - 2); \
    CAT3(sd_ifft_basecase, n, 1)(Q, X+0*l); \
    CAT3(sd_ifft_basecase, n, 0)(Q, X+1*l, 0, 1); \
    CAT3(sd_ifft_basecase, n, 0)(Q, X+2*l, 1, 2); \
    CAT3(sd_ifft_basecase, n, 0)(Q, X+3*l, 0, 2); \
    { \
        _RADIX_4_REVERSE_PARAM_J_IS_Z(VECND, Q) \
        ulong i = 0; do { \
            _RADIX_4_REVERSE_MOTH_J_IS_Z(VECND, X+0*l+i, X+1*l+i, X+2*l+i, X+3*l+i) \
        } while (i += N, i < l); \
        FLINT_ASSERT(i == l); \
    } \
} \
static void CAT3(sd_ifft_basecase, m, 0)(const sd_fft_ctx_t Q, double* X, ulong j_mr, ulong j_bits) \
{ \
    ulong l = n_pow2(m - 2); \
    FLINT_ASSERT(j_bits != 0); \
    CAT3(sd_ifft_basecase, n, 0)(Q, X+0*l, 4*j_mr+3, 2+j_bits); \
    CAT3(sd_ifft_basecase, n, 0)(Q, X+1*l, 4*j_mr+2, 2+j_bits); \
    CAT3(sd_ifft_basecase, n, 0)(Q, X+2*l, 4*j_mr+1, 2+j_bits); \
    CAT3(sd_ifft_basecase, n, 0)(Q, X+3*l, 4*j_mr+0, 2+j_bits); \
    { \
        _RADIX_4_REVERSE_PARAM_J_IS_NZ(VECND, Q, j_mr, j_bits) \
        ulong i = 0; do { \
            _RADIX_4_REVERSE_MOTH_J_IS_NZ(VECND, X+0*l+i, X+1*l+i, X+2*l+i, X+3*l+i) \
        } while (i += N, i < l); \
        FLINT_ASSERT(i == l); \
    } \
}

EXTEND_BASECASE(4, 6)
EXTEND_BASECASE(5, 7)
EXTEND_BASECASE(6, 8)
EXTEND_BASECASE(7, 9)
#undef EXTEND_BASECASE

/* parameter 1: j can be zero */
static void sd_ifft_base_8_1(const sd_fft_ctx_t Q, double* x, ulong j)
{
    ulong j_bits, j_mr;

    SET_J_BITS_AND_J_MR(j_bits, j_mr, j);

    if (j == 0)
        sd_ifft_basecase_8_1(Q, x);
    else
        sd_ifft_basecase_8_0(FZ_TG_INV(Q, j_bits, j_mr, 8), x, j_mr, j_bits);   /* fz: was Q */
}

/* parameter 0: j cannot be zero */
static void sd_ifft_base_8_0(const sd_fft_ctx_t Q, double* x, ulong j)
{
    ulong j_bits, j_mr;

    FLINT_ASSERT(j != 0);

    SET_J_BITS_AND_J_MR(j_bits, j_mr, j);

    sd_ifft_basecase_8_0(FZ_TG_INV(Q, j_bits, j_mr, 8), x, j_mr, j_bits);   /* fz: was Q */
}

static void sd_ifft_base_9_1(const sd_fft_ctx_t Q, double* x, ulong j)
{
    ulong j_bits, j_mr;

    SET_J_BITS_AND_J_MR(j_bits, j_mr, j);

    if (j == 0)
        sd_ifft_basecase_9_1(Q, x);
    else
        sd_ifft_basecase_9_0(FZ_TG_INV(Q, j_bits, j_mr, 9), x, j_mr, j_bits);   /* fz: was Q */
}


/***************** inverse butterfy with truncation **************************/

/* the legal function are opt-in, and illegal/unimplemented are NULL */

#define radix_4_moth_inv_trunc_block_0_1_0 NULL
#define radix_4_moth_inv_trunc_block_0_1_1 NULL
#define radix_4_moth_inv_trunc_block_0_2_0 NULL
#define radix_4_moth_inv_trunc_block_0_2_1 NULL
#define radix_4_moth_inv_trunc_block_0_3_0 NULL
#define radix_4_moth_inv_trunc_block_0_3_1 NULL
#define radix_4_moth_inv_trunc_block_0_4_0 NULL
#define radix_4_moth_inv_trunc_block_1_2_0 NULL
#define radix_4_moth_inv_trunc_block_1_2_1 NULL
#define radix_4_moth_inv_trunc_block_1_3_0 NULL
#define radix_4_moth_inv_trunc_block_1_3_1 NULL
#define radix_4_moth_inv_trunc_block_2_1_0 NULL
#define radix_4_moth_inv_trunc_block_2_1_1 NULL
#define radix_4_moth_inv_trunc_block_2_3_0 NULL
#define radix_4_moth_inv_trunc_block_2_3_1 NULL
#define radix_4_moth_inv_trunc_block_3_1_0 NULL
#define radix_4_moth_inv_trunc_block_3_1_1 NULL
#define radix_4_moth_inv_trunc_block_3_2_0 NULL
#define radix_4_moth_inv_trunc_block_3_2_1 NULL
#define radix_4_moth_inv_trunc_block_4_1_0 NULL
#define radix_4_moth_inv_trunc_block_4_1_1 NULL
#define radix_4_moth_inv_trunc_block_4_2_0 NULL
#define radix_4_moth_inv_trunc_block_4_2_1 NULL
#define radix_4_moth_inv_trunc_block_4_3_0 NULL
#define radix_4_moth_inv_trunc_block_4_3_1 NULL
#define radix_4_moth_inv_trunc_block_4_4_0 NULL
#define radix_4_moth_inv_trunc_block_4_4_1 NULL

/*
k = 2, n = 3, z = 4, f = true
[      -r + 1           r + 1         2   r*w^3]
[        2//w           -2//w         0    -w^2]
[(r + 1)//w^2   (-r + 1)//w^2   -2//w^2    -r*w]
[          -r               r         1   r*w^3]
*/
static void radix_4_moth_inv_trunc_block_3_4_1(
    const sd_fft_ctx_t Q,
    ulong j, ulong j_bits,
    double* X0, double* X1, double* X2, double* X3)
{
    ulong j_mr = n_pow2(j_bits) - 1 - j;
    ulong j_r = j & (n_pow2(j_bits)/2 - 1);
    VECMD n    = VECMOP(set_d)(Q->p);
    VECMD ninv = VECMOP(set_d)(Q->pinv);
    double W  = FLINT_UNLIKELY(j == 0) ? -1.0 : Q->w2tab[1+j_bits][2*j_mr+1];
    double W2 = FLINT_UNLIKELY(j == 0) ? -1.0 : Q->w2tab[0+j_bits][j_mr];
    double twoW = vec1d_reduce_pm1n_to_pmhn(-2*W, Q->p);
    VECMD f0 = VECMOP(set_d)(Q->w2tab[0][1]);         /* r */
    VECMD f1 = VECMOP(set_d)(twoW);                   /* 2*w^-1 */
    VECMD f2 = VECMOP(set_d)(2);
    VECMD f3 = VECMOP(set_d)(W2);                     /* -w^-2 */
    double rw = FLINT_UNLIKELY(j == 0) ? Q->w2tab[0][1] : Q->w2tab[1+j_bits][2*j_r+1];
    VECMD fr = VECMOP(set_d)(rw);                         /* r*w */
    VECMD fq = VECMOP(set_d)(Q->w2tab[0+j_bits][j_r]);    /* w^2 */
    VECMD fp_ = VECMOP(mulmod)(fr, fq, n, ninv);
    VECMD fp = VECMOP(reduce_pm1n_to_pmhn)(fp_, n);       /* r*w^3 */
    ulong i = 0; do {
        VECMD a, b, c, d, u, v, p, q, r;
        a = VECMOP(load)(X0+i);
        b = VECMOP(load)(X1+i);
        c = VECMOP(load)(X2+i);
        d = VECMOP(load)(X3+i);
        u = VECMOP(add)(a, b);
        v = VECMOP(sub)(a, b);
        p = VECMOP(mulmod)(d, fp, n, ninv);
        q = VECMOP(mulmod)(d, fq, n, ninv);
        r = VECMOP(mulmod)(d, fr, n, ninv);
        c = VECMOP(reduce_to_pm1n)(c, n, ninv);
        u = VECMOP(reduce_to_pm1n)(u, n, ninv);
        b = VECMOP(mulmod)(v, f1, n, ninv);
        v = VECMOP(mulmod)(v, f0, n, ninv);
        d = VECMOP(sub)(c, v);
        c = VECMOP(fmsub)(f2, c, v);
        a = VECMOP(add)(c, u);
        c = VECMOP(sub)(c, u);
        c = VECMOP(mulmod)(c, f3, n, ninv);
        VECMOP(store)(X0+i, VECMOP(add)(a, p));
        VECMOP(store)(X1+i, VECMOP(sub)(b, q));
        VECMOP(store)(X2+i, VECMOP(sub)(c, r));
        VECMOP(store)(X3+i, VECMOP(add)(d, p));
    } while (i += M, i < BLK_SZ);
    FLINT_ASSERT(i == BLK_SZ);
}

/*
k = 2, n = 3, z = 4, f = false
[      -r + 1           r + 1         2   r*w^3]
[        2//w           -2//w         0    -w^2]
[(r + 1)//w^2   (-r + 1)//w^2   -2//w^2    -r*w]
*/
static void radix_4_moth_inv_trunc_block_3_4_0(
    const sd_fft_ctx_t Q,
    ulong j, ulong j_bits,
    double* X0, double* X1, double* X2, double* X3)
{
    ulong j_mr = n_pow2(j_bits) - 1 - j;
    ulong j_r = j & (n_pow2(j_bits)/2 - 1);
    VECMD n    = VECMOP(set_d)(Q->p);
    VECMD ninv = VECMOP(set_d)(Q->pinv);
    double W  = FLINT_UNLIKELY(j == 0) ? -1.0 : Q->w2tab[1+j_bits][2*j_mr+1];
    double W2 = FLINT_UNLIKELY(j == 0) ? -1.0 : Q->w2tab[0+j_bits][j_mr];
    double twoW = vec1d_reduce_pm1n_to_pmhn(-2*W, Q->p);
    VECMD f0 = VECMOP(set_d)(Q->w2tab[0][1]);         /* r */
    VECMD f1 = VECMOP(set_d)(twoW);                   /* 2*w^-1 */
    VECMD f2 = VECMOP(set_d)(2);
    VECMD f3 = VECMOP(set_d)(W2);                     /* -w^-2 */
    double rw = FLINT_UNLIKELY(j == 0) ? Q->w2tab[0][1] : Q->w2tab[1+j_bits][2*j_r+1];
    VECMD fr = VECMOP(set_d)(rw);                         /* r*w */
    VECMD fq = VECMOP(set_d)(Q->w2tab[0+j_bits][j_r]);    /* w^2 */
    VECMD fp_ = VECMOP(mulmod)(fr, fq, n, ninv);
    VECMD fp = VECMOP(reduce_pm1n_to_pmhn)(fp_, n);       /* r*w^3 */
    ulong i = 0; do {
        VECMD a, b, c, d, u, v, p, q, r;
        a = VECMOP(load)(X0+i);
        b = VECMOP(load)(X1+i);
        c = VECMOP(load)(X2+i);
        d = VECMOP(load)(X3+i);
        u = VECMOP(add)(a, b);
        v = VECMOP(sub)(a, b);
        p = VECMOP(mulmod)(d, fp, n, ninv);
        q = VECMOP(mulmod)(d, fq, n, ninv);
        r = VECMOP(mulmod)(d, fr, n, ninv);
        c = VECMOP(reduce_to_pm1n)(c, n, ninv);
        u = VECMOP(reduce_to_pm1n)(u, n, ninv);
        b = VECMOP(mulmod)(v, f1, n, ninv);
        v = VECMOP(mulmod)(v, f0, n, ninv);
        c = VECMOP(fmsub)(f2, c, v);
        a = VECMOP(add)(c, u);
        c = VECMOP(sub)(c, u);
        c = VECMOP(mulmod)(c, f3, n, ninv);
        a = VECMOP(add)(a, p);
        b = VECMOP(sub)(b, q);
        c = VECMOP(sub)(c, r);
        VECMOP(store)(X0+i, a);
        VECMOP(store)(X1+i, b);
        VECMOP(store)(X2+i, c);
    } while (i += M, i < BLK_SZ);
    FLINT_ASSERT(i == BLK_SZ);
}

/*
k = 2, n = 3, z = 3, f = true
[      -r + 1           r + 1         2]
[        2//w           -2//w         0]
[(r + 1)//w^2   (-r + 1)//w^2   -2//w^2]
[          -r               r         1]

    {x0, x1, x3, x4} = {        -r*(x0 - x1) + (x0 + x1) + 2*x2,
                        2*w^-1*    (x0 - x1),
                         -w^-2*(-r*(x0 - x1) - (x0 + x1) + 2*x2),
                                -r*(x0 - x1)             +   x2  }
*/
static void radix_4_moth_inv_trunc_block_3_3_1(
    const sd_fft_ctx_t Q,
    ulong j, ulong j_bits,
    double* X0, double* X1, double* X2, double* X3)
{
    ulong j_mr = n_pow2(j_bits) - 1 - j;
    VECND n    = VECNOP(set_d)(Q->p);
    VECND ninv = VECNOP(set_d)(Q->pinv);
    double W  = (j == 0) ? -1.0 : Q->w2tab[1+j_bits][2*j_mr+1];
    double W2 = (j == 0) ? -1.0 : Q->w2tab[0+j_bits][j_mr];
    double twoW = vec1d_reduce_pm1n_to_pmhn(-2*W, Q->p);
    VECND f0 = VECNOP(set_d)(Q->w2tab[0][1]);  /* r */
    VECND f1 = VECNOP(set_d)(twoW);            /* 2*w^-1 */
    VECND f2 = VECNOP(set_d)(2);
    VECND f3 = VECNOP(set_d)(W2);              /* -w^-2 */
    ulong i = 0; do {
        VECND a, b, c, u, v;
        a = VECNOP(load)(X0+i);
        b = VECNOP(load)(X1+i);
        c = VECNOP(load)(X2+i);
        v = VECNOP(sub)(a, b);
        VECNOP(store)(X1+i, VECNOP(mulmod)(v, f1, n, ninv));
        c = VECNOP(reduce_to_pm1n)(c, n, ninv);
        v = VECNOP(mulmod)(v, f0, n, ninv);
        VECNOP(store)(X3+i, VECNOP(sub)(c, v));
        u = VECNOP(reduce_to_pm1n)(VECNOP(add)(a, b), n, ninv);
        c = VECNOP(fnmadd)(f2, c, v);
        a = VECNOP(sub)(u, c);
        c = VECNOP(add)(u, c);
        c = VECNOP(nmulmod)(c, f3, n, ninv);
        VECNOP(store)(X0+i, a);
        VECNOP(store)(X2+i, c);
    } while (i += N, i < BLK_SZ);
    FLINT_ASSERT(i == BLK_SZ);
}

/*
k = 2, n = 3, z = 3, f = false
[      -r + 1           r + 1         2]
[        2//w           -2//w         0]
[(r + 1)//w^2   (-r + 1)//w^2   -2//w^2]

    {x0, x1, x3} = {        -r*(x0 - x1) + (x0 + x1) + 2*x2,
                    2*w^-1*(x0 - x1),
                     -w^-2*(-r*(x0 - x1) - (x0 + x1) + 2*x2)}

                 = {        2*x2 - r*v + u,
                    2*w^-1*v,
                     -w^-2*(2*x2 - r*v - u)}
*/
static void radix_4_moth_inv_trunc_block_3_3_0(
    const sd_fft_ctx_t Q,
    ulong j, ulong j_bits,
    double* X0, double* X1, double* X2, double* FLINT_UNUSED(X3))
{
    ulong j_mr = n_pow2(j_bits) - 1 - j;
    VECND n    = VECNOP(set_d)(Q->p);
    VECND ninv = VECNOP(set_d)(Q->pinv);
    double W  = (j == 0) ? -1.0 : Q->w2tab[1+j_bits][2*j_mr+1];
    double W2 = (j == 0) ? -1.0 : Q->w2tab[0+j_bits][j_mr];
    double twoW = vec1d_reduce_pm1n_to_pmhn(-2*W, Q->p);
    VECND f0 = VECNOP(set_d)(Q->w2tab[0][1]);  /* r */
    VECND f1 = VECNOP(set_d)(twoW);            /* 2*w^-1 */
    VECND f2 = VECNOP(set_d)(2);
    VECND f3 = VECNOP(set_d)(W2);              /* -w^-2 */
    ulong i = 0; do {
        VECND a, b, c, u, v;
        a = VECNOP(load)(X0+i);
        b = VECNOP(load)(X1+i);
        c = VECNOP(load)(X2+i);
        v = VECNOP(sub)(a, b);
        VECNOP(store)(X1+i, VECNOP(mulmod)(v, f1, n, ninv));
        c = VECNOP(reduce_to_pm1n)(c, n, ninv);
        v = VECNOP(mulmod)(v, f0, n, ninv);
        u = VECNOP(add)(a, b);
        u = VECNOP(reduce_to_pm1n)(u, n, ninv);
        c = VECNOP(fnmadd)(f2, c, v);
        a = VECNOP(sub)(u, c);
        c = VECNOP(add)(u, c);
        c = VECNOP(nmulmod)(c, f3, n, ninv);
        VECNOP(store)(X0+i, a);
        VECNOP(store)(X2+i, c);
    } while (i += N, i < BLK_SZ);
    FLINT_ASSERT(i == BLK_SZ);
}

/*
k = 2, n = 2, z = 4, f = true
[            2                2        -w^2             0]
[         2//w            -2//w           0          -w^2]
[1//2*r + 1//2   -1//2*r + 1//2   -1//2*w^2   -1//2*r*w^3]
*/
static void radix_4_moth_inv_trunc_block_2_4_1(
    const sd_fft_ctx_t Q,
    ulong j, ulong j_bits,
    double* X0, double* X1, double* X2, double* X3)
{
    ulong j_mr = n_pow2(j_bits) - 1 - j;
    ulong j_r = j & (n_pow2(j_bits)/2 - 1);
    VECMD n    = VECMOP(set_d)(Q->p);
    VECMD ninv = VECMOP(set_d)(Q->pinv);
    double W = FLINT_UNLIKELY(j == 0) ? -1.0 : Q->w2tab[1+j_bits][2*j_mr+1];
    double rw = FLINT_UNLIKELY(j == 0) ? Q->w2tab[0][1] : Q->w2tab[1+j_bits][2*j_r+1];
    double w = Q->w2tab[j_bits][j_r];
    double twoW = vec1d_reduce_pm1n_to_pmhn(-2*W, Q->p);
    double rw3 = vec1d_mulmod(w, rw, Q->p, Q->pinv);
    VECMD f0 = VECMOP(set_d)(2);
    VECMD f1 = VECMOP(set_d)(twoW);                                   /* 2*w^-1 */
    VECMD f2 = VECMOP(set_d)(vec1d_fnmadd(0.5, Q->p, 0.5));           /* 1/2 */
    VECMD f3 = VECMOP(set_d)(Q->w2tab[0][1]);                         /* r */
    VECMD f4 = VECMOP(set_d)(w);                                      /* w^2 */
    VECMD f5 = VECMOP(set_d)(vec1d_reduce_pm1n_to_pmhn(rw3, Q->p));   /* r*w^3 */
    ulong i = 0; do {
        VECMD a, b, u, v, s, t, g, h, p, q, r;
        u = VECMOP(load)(X0+i);
        v = VECMOP(load)(X1+i);
        a = VECMOP(load)(X2+i);
        b = VECMOP(load)(X3+i);
        p = VECMOP(mulmod)(a, f4, n, ninv);
        q = VECMOP(mulmod)(b, f4, n, ninv);
        r = VECMOP(mulmod)(b, f5, n, ninv);
        s = VECMOP(add)(u, v);
        s = VECMOP(reduce_to_pm1n)(s, n, ninv);
        t = VECMOP(sub)(u, v);
        g = VECMOP(mulmod)(s, f0, n, ninv);
        h = VECMOP(mulmod)(t, f1, n, ninv);
        t = VECMOP(mulmod)(t, f3, n, ninv);
        VECMOP(store)(X0+i, VECMOP(sub)(g, p));
        VECMOP(store)(X1+i, VECMOP(sub)(h, q));
        u = VECMOP(add)(s, t);
        v = VECMOP(add)(p, r);
        u = VECMOP(sub)(u, v);
        u = VECMOP(mulmod)(u, f2, n, ninv);
        VECMOP(store)(X2+i, u);
    } while (i += M, i < BLK_SZ);
    FLINT_ASSERT(i == BLK_SZ);
}

/*
k = 2, n = 2, z = 4, f = false
[   2       2   -w^2      0]
[2//w   -2//w      0   -w^2]
*/
static void radix_4_moth_inv_trunc_block_2_4_0(
    const sd_fft_ctx_t Q,
    ulong j, ulong j_bits,
    double* X0, double* X1, double* X2, double* X3)
{
    ulong j_mr = n_pow2(j_bits) - 1 - j;
    ulong j_r = j & (n_pow2(j_bits)/2 - 1);
    VECND n    = VECNOP(set_d)(Q->p);
    VECND ninv = VECNOP(set_d)(Q->pinv);
    double wi = FLINT_UNLIKELY(j == 0) ? -1.0 : Q->w2tab[1+j_bits][2*j_mr+1];
    VECND w2 = VECNOP(set_d)(Q->w2tab[j_bits][j_r]);
    VECND twowi = VECNOP(set_d)(vec1d_reduce_pm1n_to_pmhn(-2*wi, Q->p));
    ulong i = 0; do {
        VECND a, b, c, d, u, v;
        a = VECNOP(load)(X0+i);
        b = VECNOP(load)(X1+i);
        c = VECNOP(load)(X2+i);
        d = VECNOP(load)(X3+i);
        c = VECNOP(mulmod)(c, w2, n, ninv);
        d = VECNOP(mulmod)(d, w2, n, ninv);
        u = VECNOP(add)(a, b);
        v = VECNOP(sub)(a, b);
        u = VECNOP(add)(u, u);
        u = VECNOP(reduce_to_pm1n)(u, n, ninv);
        v = VECNOP(mulmod)(v, twowi, n, ninv);
        u = VECNOP(sub)(u, c);
        v = VECNOP(sub)(v, d);
        VECNOP(store)(X0+i, u);
        VECNOP(store)(X1+i, v);
    } while (i += N, i < BLK_SZ);
    FLINT_ASSERT(i == BLK_SZ);
}

/*
k = 2, n = 2, z = 2, f = true
[            2                2]
[         2//w            -2//w]
[1//2*r + 1//2   -1//2*r + 1//2]

{x0, x1, x2} = {2*(x0 + x1), 2*w^-1*(x0 - x1), (x0+x1)/2 + (x0-x1)*i/2}
*/
static void radix_4_moth_inv_trunc_block_2_2_1(
    const sd_fft_ctx_t Q,
    ulong j, ulong j_bits,
    double* X0, double* X1, double* X2, double* FLINT_UNUSED(X3))
{
    ulong j_mr = n_pow2(j_bits) - 1 - j;
    VECND n    = VECNOP(set_d)(Q->p);
    VECND ninv = VECNOP(set_d)(Q->pinv);
    double W = (j == 0) ? -1.0 : Q->w2tab[1+j_bits][2*j_mr+1];
    VECND c1 = VECNOP(set_d)(vec1d_reduce_pm1n_to_pmhn(-2*W, Q->p));  /* 2/w */
    VECND c2 = VECNOP(set_d)(vec1d_fnmadd(0.5, Q->p, 0.5));           /* 1/2 */
    VECND c3 = VECNOP(set_d)(Q->w2tab[1][0]);                         /* r */
    ulong i = 0; do {
        VECND u, v, s, t;
        u = VECNOP(load)(X0+i);
        v = VECNOP(load)(X1+i);
        s = VECNOP(add)(u, v);
        t = VECNOP(sub)(u, v);
        u = VECNOP(add)(s, s);
        u = VECNOP(reduce_to_pm1n)(u, n, ninv);
        v = VECNOP(mulmod)(t, c1, n, ninv);
        t = VECNOP(mulmod)(t, c3, n, ninv);
        s = VECNOP(add)(s, t);
        s = VECNOP(mulmod)(s, c2, n, ninv);
        VECNOP(store)(X0+i, u);
        VECNOP(store)(X1+i, v);
        VECNOP(store)(X2+i, s);
    } while (i += N, i < BLK_SZ);
    FLINT_ASSERT(i == BLK_SZ);
}

/*
k = 2, n = 2, z = 2, f = 0

{x0, x1} = {2*(x0 + x1), 2*w^-1*(x0 - x1)}
*/
static void radix_4_moth_inv_trunc_block_2_2_0(
    const sd_fft_ctx_t Q,
    ulong j, ulong j_bits,
    double* X0, double* X1, double* FLINT_UNUSED(X2), double* FLINT_UNUSED(X3))
{
    ulong j_mr = n_pow2(j_bits) - 1 - j;
    VECND n    = VECNOP(set_d)(Q->p);
    VECND ninv = VECNOP(set_d)(Q->pinv);
    double W = (j == 0) ? -1.0 : Q->w2tab[1+j_bits][2*j_mr+1];
    VECND c0 = VECNOP(set_d)(2);
    VECND c1 = VECNOP(set_d)(vec1d_reduce_pm1n_to_pmhn(-2*W, Q->p));
    ulong i = 0; do {
        VECND u, v, s, t;
        u = VECNOP(load)(X0+i);
        v = VECNOP(load)(X1+i);
        s = VECNOP(add)(u, v);
        t = VECNOP(sub)(u, v);
        u = VECNOP(mulmod)(s, c0, n, ninv);
        v = VECNOP(mulmod)(t, c1, n, ninv);
        VECNOP(store)(X0+i, u);
        VECNOP(store)(X1+i, v);
    } while (i += N, i < BLK_SZ);
    FLINT_ASSERT(i == BLK_SZ);
}


/*
k = 2, n = 1, z = 4, f = true
[4        -w   -w^2        -w^3]
[1   -1//2*w      0   -1//2*w^3]
*/
static void radix_4_moth_inv_trunc_block_1_4_1(
    const sd_fft_ctx_t Q,
    ulong j, ulong j_bits,
    double* X0, double* X1, double* X2, double* X3)
{
    ulong j_r = j & (n_pow2(j_bits)/2 - 1);
    double W2 = Q->w2tab[j_bits][j_r];
    double W  = FLINT_UNLIKELY(j == 0) ? 1.0 : Q->w2tab[1+j_bits][2*j_r];
    VECMD n    = VECMOP(set_d)(Q->p);
    VECMD ninv = VECMOP(set_d)(Q->pinv);
    VECMD f2 = VECMOP(set_d)(2);
    VECMD w2 = VECMOP(set_d)(W2);
    double ha = vec1d_fnmadd(0.5, Q->p, 0.5);
    double haW = vec1d_mulmod(W, ha, Q->p, Q->pinv);
    VECMD wo2 = VECMOP(set_d)(vec1d_reduce_pm1n_to_pmhn(haW, Q->p));
    ulong i = 0; do {
        VECMD a, b, c, d, u;
        a = VECMOP(load)(X0+i);
        a = VECMOP(reduce_to_pm1n)(a, n, ninv);
        b = VECMOP(load)(X1+i);
        c = VECMOP(load)(X2+i);
        d = VECMOP(load)(X3+i);
        c = VECMOP(nmulmod)(c, w2, n, ninv);
        d = VECMOP(mulmod)(d, w2, n, ninv);
        b = VECMOP(add)(b, d);
        b = VECMOP(mulmod)(b, wo2, n, ninv);
        u = VECMOP(fnmadd)(f2, a, b);
        b = VECMOP(sub)(a, b);
        a = VECMOP(reduce_to_pm1n)(VECMOP(add)(u, u), n, ninv);
        a = VECMOP(sub)(c, a);
        VECMOP(store)(X0+i, a);
        VECMOP(store)(X1+i, b);
    } while (i += M, i < BLK_SZ);
    FLINT_ASSERT(i == BLK_SZ);
}

/*
k = 2, n = 1, z = 4, f = false
[4   -w   -w^2   -w^3]
*/
static void radix_4_moth_inv_trunc_block_1_4_0(
    const sd_fft_ctx_t Q,
    ulong j, ulong j_bits,
    double* X0, double* X1, double* X2, double* X3)
{
    ulong j_r = j & (n_pow2(j_bits)/2 - 1);
    VECND n    = VECNOP(set_d)(Q->p);
    VECND ninv = VECNOP(set_d)(Q->pinv);
    VECND f1 = VECNOP(set_d)(4.0);
    VECND w2 = VECNOP(set_d)(Q->w2tab[0+j_bits][j_r]);
    VECND w  = VECNOP(set_d)(FLINT_UNLIKELY(j == 0) ? 1.0 : Q->w2tab[1+j_bits][2*j_r]);
    ulong i = 0; do {
        VECND a, b, c, d;
        a = VECNOP(load)(X0+i);
        b = VECNOP(load)(X1+i);
        c = VECNOP(load)(X2+i);
        d = VECNOP(load)(X3+i);
        a = VECNOP(mul)(a, f1);
        d = VECNOP(mulmod)(d, w, n, ninv);
        a = VECNOP(reduce_to_pm1n)(a, n, ninv);
        b = VECNOP(mulmod)(b, w, n, ninv);
        a = VECNOP(sub)(a, b);
        c = VECNOP(add)(c, d);
        c = VECNOP(mulmod)(c, w2, n, ninv);
        a = VECNOP(sub)(a, c);
        VECNOP(store)(X0+i, a);
    } while (i += N, i < BLK_SZ);
    FLINT_ASSERT(i == BLK_SZ);
}

/*
k = 2, n = 1, z = 1, f = true
[4]
[1]
*/
static void radix_4_moth_inv_trunc_block_1_1_1(
    const sd_fft_ctx_t Q,
    ulong FLINT_UNUSED(j), ulong FLINT_UNUSED(j_bits),
    double* X0, double* X1, double* FLINT_UNUSED(X2), double* FLINT_UNUSED(X3))
{
    VECND n    = VECNOP(set_d)(Q->p);
    VECND ninv = VECNOP(set_d)(Q->pinv);
    VECND f = VECNOP(set_d)(4.0);
    ulong i = 0; do {
        VECND a, b;
        a = VECNOP(load)(X0+i);
        b = VECNOP(mul)(f, a);
        VECNOP(store)(X0+i, VECNOP(reduce_to_pm1n)(b, n, ninv));
        VECNOP(store)(X1+i, VECNOP(reduce_to_pm1n)(a, n, ninv));
    } while (i += N, i < BLK_SZ);
    FLINT_ASSERT(i == BLK_SZ);
}

/*
k = 2, n = 1, z = 1, f = false
[4]
*/
static void radix_4_moth_inv_trunc_block_1_1_0(
    const sd_fft_ctx_t Q,
    ulong FLINT_UNUSED(j), ulong FLINT_UNUSED(j_bits),
    double* X0, double* FLINT_UNUSED(X1), double* FLINT_UNUSED(X2), double* FLINT_UNUSED(X3))
{
    VECND n    = VECNOP(set_d)(Q->p);
    VECND ninv = VECNOP(set_d)(Q->pinv);
    VECND f = VECNOP(set_d)(4.0);
    ulong i = 0; do {
        VECND a, b;
        a = VECNOP(load)(X0+i);
        b = VECNOP(mul)(f, a);
        VECNOP(store)(X0+i, VECNOP(reduce_to_pm1n)(b, n, ninv));
    } while (i += N, i < BLK_SZ);
    FLINT_ASSERT(i == BLK_SZ);
}

/*
k = 2, n = 0, z = 4, f = true
[1//4   1//4*w   1//4*w^2   1//4*w^3]
*/
static void radix_4_moth_inv_trunc_block_0_4_1(
    const sd_fft_ctx_t Q,
    ulong j, ulong j_bits,
    double* X0, double* X1, double* X2, double* X3)
{
    ulong j_r = j & (n_pow2(j_bits)/2 - 1);
    VECND n    = VECNOP(set_d)(Q->p);
    VECND ninv = VECNOP(set_d)(Q->pinv);
    VECND one4th = VECNOP(set_d)(vec1d_fnmadd(0.25, Q->p, 0.25));
    VECND w2 = VECNOP(set_d)(Q->w2tab[j_bits][j_r]);
    VECND w  = VECNOP(set_d)(FLINT_UNLIKELY(j == 0) ? 1.0 : Q->w2tab[1+j_bits][2*j_r]);
    ulong i = 0; do {
        VECND a, b, c, d;
        a = VECNOP(load)(X0+i);
        b = VECNOP(load)(X1+i);
        c = VECNOP(load)(X2+i);
        d = VECNOP(load)(X3+i);
        b = VECNOP(mulmod)(b, w, n, ninv);
        d = VECNOP(mulmod)(d, w, n, ninv);
        a = VECNOP(add)(a, b);
        c = VECNOP(add)(c, d);
        c = VECNOP(mulmod)(c, w2, n, ninv);
        a = VECNOP(add)(a, c);
        VECNOP(store)(X0+i, VECNOP(mulmod)(a, one4th, n, ninv));
    } while (i += N, i < BLK_SZ);
    FLINT_ASSERT(i == BLK_SZ);
}

/************************ the recursive stuff ********************************/

static void sd_ifft_no_trunc_block(
    const sd_fft_ctx_t Q,
    double* x,
    ulong S, /* stride */
    ulong k, /* BLK_SZ transforms each of length 2^k */
    ulong j)
{
    ulong j_bits, j_mr;

    if (k > 2)
    {
        ulong k1 = k/2;
        ulong k2 = k - k1;

        /* row ffts */
        ulong l1 = n_pow2(k1);
        ulong b = 0; do {
            sd_ifft_no_trunc_block(Q, x + BLK_SZ*((b<<k2)*S), S, k2, (j<<k1) + b);
        } while (b++, b < l1);

        /* column ffts */
        ulong l2 = n_pow2(k2);
        ulong a = 0; do {
            sd_ifft_no_trunc_block(Q, x + BLK_SZ*(a*S), S<<k2, k1, j);
        } while (a++, a < l2);

        return;
    }

    SET_J_BITS_AND_J_MR(j_bits, j_mr, j);

    if (k == 2)
    {
        double* X0 = x + BLK_SZ*(S*0);
        double* X1 = x + BLK_SZ*(S*1);
        double* X2 = x + BLK_SZ*(S*2);
        double* X3 = x + BLK_SZ*(S*3);
        if (FLINT_UNLIKELY(j_bits == 0))
        {
            _RADIX_4_REVERSE_PARAM_J_IS_Z(VECND, Q)
            ulong i = 0; do {
                _RADIX_4_REVERSE_MOTH_J_IS_Z(VECND, X0+i, X1+i, X2+i, X3+i);
            } while(i += N, i < BLK_SZ);
        }
        else
        {
            _RADIX_4_REVERSE_PARAM_J_IS_NZ(VECND, Q, j_mr, j_bits)
            ulong i = 0; do {
                _RADIX_4_REVERSE_MOTH_J_IS_NZ(VECND, X0+i, X1+i, X2+i, X3+i);
            } while(i += N, i < BLK_SZ);
        }
    }
    else if (k == 1)
    {
        double* X0 = x + BLK_SZ*(S*0);
        double* X1 = x + BLK_SZ*(S*1);
        if (FLINT_UNLIKELY(j_bits == 0))
        {
            _RADIX_2_REVERSE_PARAM_J_IS_Z(VECND, Q)
            ulong i = 0; do {
                _RADIX_2_REVERSE_MOTH_J_IS_Z(VECND, X0+i, X1+i);
            } while (i += N, i < BLK_SZ);
        }
        else
        {
            _RADIX_2_REVERSE_PARAM_J_IS_NZ(VECND, Q, j_mr, j_bits)
            ulong i = 0; do {
                _RADIX_2_REVERSE_MOTH_J_IS_NZ(VECND, X0+i, X1+i);
            } while (i += N, i < BLK_SZ);
        }
    }
}

static void sd_ifft_no_trunc_internal(
    const sd_fft_ctx_t Q,
    double* x,
    ulong k, /* transform length BLK_SZ*2^k */
    ulong j)
{
    if (k > 2)
    {
        ulong k1 = k/2;
        ulong k2 = k - k1;

        ulong l1 = n_pow2(k1);
        ulong b = 0; do {
            sd_ifft_no_trunc_internal(Q, x + BLK_SZ*(b<<k2), k2, (j<<k1) + b);
        } while (b++, b < l1);

        ulong l2 = n_pow2(k2);
        ulong a = 0; do {
            sd_ifft_no_trunc_block(Q, x + BLK_SZ*a, n_pow2(k2), k1, j);
        } while (a++, a < l2);

        return;
    }

    if (k == 2)
    {
        /* k1 = 2; k2 = 0 */
        sd_ifft_base_8_1(Q, x + BLK_SZ*0, 4*j+0);
        sd_ifft_base_8_0(Q, x + BLK_SZ*1, 4*j+1);
        sd_ifft_base_8_0(Q, x + BLK_SZ*2, 4*j+2);
        sd_ifft_base_8_0(Q, x + BLK_SZ*3, 4*j+3);
        sd_ifft_no_trunc_block(Q, x, 1, 2, j);
    }
    else if (k == 1)
    {
        sd_ifft_base_9_1(Q, x, j);
    }
    else
    {
        sd_ifft_base_8_1(Q, x, j);
    }
}

static void sd_ifft_trunc_block(
    const sd_fft_ctx_t Q,
    double* x,  /* data + BLK_SZ*I */
    ulong S, /* stride */
    ulong k, /* BLK_SZ transforms each of length 2^k */
    ulong j,
    ulong z, /* actual trunc is z */
    ulong n, /* actual trunc is n */
    int f)
{
    FLINT_ASSERT(f == 0 || f == 1);
    FLINT_ASSERT(n <= z);
    FLINT_ASSERT(1 <= z && z <= n_pow2(k));
    FLINT_ASSERT(1 <= n+f && n+f <= n_pow2(k));

    if (!f && z == n && n == n_pow2(k))
    {
        sd_ifft_no_trunc_block(Q, x, S, k, j);
        return;
    }

    if (k == 2)
    {
#define IT(nn, zz, ff) CAT4(radix_4_moth_inv_trunc_block, nn, zz, ff)
#define LOOKUP_IT(nn, zz, ff) tab[(ulong)(ff) + 2*((zz)-1 + 4*(nn))]
        static void (*tab[5*4*2])(const sd_fft_ctx_t, ulong, ulong, double*, double*, double*, double*) =
            {IT(0,1,0),IT(0,1,1), IT(0,2,0),IT(0,2,1), IT(0,3,0),IT(0,3,1), IT(0,4,0),IT(0,4,1),
             IT(1,1,0),IT(1,1,1), IT(1,2,0),IT(1,2,1), IT(1,3,0),IT(1,3,1), IT(1,4,0),IT(1,4,1),
             IT(2,1,0),IT(2,1,1), IT(2,2,0),IT(2,2,1), IT(2,3,0),IT(2,3,1), IT(2,4,0),IT(2,4,1),
             IT(3,1,0),IT(3,1,1), IT(3,2,0),IT(3,2,1), IT(3,3,0),IT(3,3,1), IT(3,4,0),IT(3,4,1),
             IT(4,1,0),IT(4,1,1), IT(4,2,0),IT(4,2,1), IT(4,3,0),IT(4,3,1), IT(4,4,0),IT(4,4,1)};

        static void (*fxn)(const sd_fft_ctx_t, ulong, ulong, double*, double*, double*, double*);
        fxn = LOOKUP_IT(n,z,f);
        if (FLINT_LIKELY(fxn != NULL))
        {
            double* X0 = x + BLK_SZ*(S*0);
            double* X1 = x + BLK_SZ*(S*1);
            double* X2 = x + BLK_SZ*(S*2);
            double* X3 = x + BLK_SZ*(S*3);
            fxn(Q, j, n_nbits(j), X0, X1, X2, X3);
            return;
        }
#undef LOOKUP_IT
#undef IT
    }

    if (k > 1)
    {
        ulong k1 = k/2;
        ulong k2 = k - k1;

        ulong l2 = n_pow2(k2);
        ulong n1 = n >> k2;
        ulong n2 = n & (l2 - 1);
        ulong z1 = z >> k2;
        ulong z2 = z & (l2 - 1);
        int fp = n2 + f > 0;
        ulong z2p = n_min(l2, z);
        ulong m = n_min(n2, z2);
        ulong mp = n_max(n2, z2);

        /* complete rows */
        for (ulong b = 0; b < n1; b++)
            sd_ifft_no_trunc_block(Q, x + BLK_SZ*(b*(S << k2)), S, k2, (j << k1) + b);

        /* rightmost columns */
        for (ulong a = n2; a < z2p; a++)
            sd_ifft_trunc_block(Q, x + BLK_SZ*(a*S), S << k2, k1, j, z1 + (a < mp), n1, fp);

        /* last partial row */
        if (fp)
            sd_ifft_trunc_block(Q, x + BLK_SZ*(n1*(S << k2)), S, k2, (j << k1) + n1, z2p, n2, f);

        /* leftmost columns */
        for (ulong a = 0; a < n2; a++)
            sd_ifft_trunc_block(Q, x + BLK_SZ*(a*S), S << k2, k1, j, z1 + (a < m), n1 + 1, 0);

        return;
    }

    if (k == 1)
    {
#define IT(nn, zz, ff) CAT4(radix_2_moth_inv_trunc_block, nn, zz, ff)
#define LOOKUP_IT(nn, zz, ff) tab[(ulong)(ff) + 2*((zz)-1 + 2*(nn))]
        static void (*tab[3*2*2*2])(const sd_fft_ctx_t, ulong, double*, double*) =
            {IT(0,1,0),IT(0,1,1), IT(0,2,0),IT(0,2,1),
             IT(1,1,0),IT(1,1,1), IT(1,2,0),IT(1,2,1),
             IT(2,1,0),IT(2,1,1), IT(2,2,0),IT(2,2,1)};

        LOOKUP_IT(n, z, f)(Q, j, x + BLK_SZ*(S*0), x + BLK_SZ*(S*1));
        return;
#undef LOOKUP_IT
#undef IT
    }
}


static void sd_ifft_trunc_internal(
    const sd_fft_ctx_t Q,
    double* x,  /* x = data + BLK_SZ*I  where I = starting index */
    ulong k,    /* transform length 2^(k + LG_BLK_SZ) */
    ulong j,
    ulong z,    /* actual trunc is z*BLK_SZ */
    ulong n,    /* actual trunc is n*BLK_SZ */
    int f)
{
    FLINT_ASSERT(f == 0 || f == 1);
    FLINT_ASSERT(n <= z);
    FLINT_ASSERT(1 <= BLK_SZ*z && BLK_SZ*z <= n_pow2(k+LG_BLK_SZ));
    FLINT_ASSERT(1 <= BLK_SZ*n+f && BLK_SZ*n+f <= n_pow2(k+LG_BLK_SZ));

    if (!f && z == n && n == n_pow2(k))
    {
        sd_ifft_no_trunc_internal(Q, x, k, j);
        return;
    }

    if (k > 2)
    {
        ulong k1 = k/2;
        ulong k2 = k - k1;

        ulong l2 = n_pow2(k2);
        ulong n1 = n >> k2;
        ulong n2 = n & (l2 - 1);
        ulong z1 = z >> k2;
        ulong z2 = z & (l2 - 1);
        int fp = n2 + f > 0;
        ulong z2p = n_min(l2, z);
        ulong m = n_min(n2, z2);
        ulong mp = n_max(n2, z2);

        /* complete rows */
        for (ulong b = 0; b < n1; b++)
            sd_ifft_no_trunc_internal(Q, x + BLK_SZ*(b << k2), k2, (j << k1) + b);

        /* rightmost columns */
        for (ulong a = n2; a < z2p; a++)
            sd_ifft_trunc_block(Q, x + BLK_SZ*a, n_pow2(k2), k1, j, z1 + (a < mp), n1, fp);

        /* last partial row */
        if (fp)
            sd_ifft_trunc_internal(Q, x + BLK_SZ*(n1 << k2), k2, (j << k1) + n1, z2p, n2, f);

        /* leftmost columns */
        for (ulong a = 0; a < n2; a++)
            sd_ifft_trunc_block(Q, x + BLK_SZ*a, n_pow2(k2), k1, j, z1 + (a < m), n1 + 1, 0);

        return;
    }

    if (k == 2)
    {
                   sd_ifft_base_8_1(Q, x + BLK_SZ*0, 4*j+0);
        if (n > 1) sd_ifft_base_8_0(Q, x + BLK_SZ*1, 4*j+1);
        if (n > 2) sd_ifft_base_8_0(Q, x + BLK_SZ*2, 4*j+2);
        if (n > 3) sd_ifft_base_8_0(Q, x + BLK_SZ*3, 4*j+3);
        sd_ifft_trunc_block(Q, x, 1, 2, j, z, n, f);
        if (f) sd_ifft_trunc_internal(Q, x + BLK_SZ*n, 0, 4*j+n, 1, 0, f);
    }
    else if (k == 1)
    {
                   sd_ifft_base_8_1(Q, x + BLK_SZ*0, 2*j+0);
        if (n > 1) sd_ifft_base_8_0(Q, x + BLK_SZ*1, 2*j+1);
        sd_ifft_trunc_block(Q, x, 1, 1, j, z, n, f);
        if (f) sd_ifft_trunc_internal(Q, x + BLK_SZ*n, 0, 2*j+n, 1, 0, f);
    }
    else
    {
        FLINT_ASSERT(!f);
        sd_ifft_base_8_1(Q, x, j);
    }
}


/********************* interface functions ***********************/

/*
Truncated inverse Fourier transform, inverse of sd_fft_trunc, assume the entries
past `trunc` first entries of the _output_ are zero. See [vdH2004]_.
The array `d` need to have size at least `n_pow2(L)`.
*/
static __attribute__((unused)) void fz_flint_sd_ifft_trunc(
    sd_fft_ctx_t Q,
    double* d,
    ulong L,    /* convolution length 2^L */
    ulong trunc)
{
    FLINT_ASSERT(trunc <= n_pow2(L));

    sd_fft_ctx_fit_depth(Q, L);

    if (L > LG_BLK_SZ)
    {
        ulong new_trunc = n_cdiv(trunc, BLK_SZ);

        sd_ifft_trunc_internal(Q, d, L - LG_BLK_SZ, 0, new_trunc, new_trunc, 0);
        return;
    }

    switch (L) {
        case 0: sd_ifft_basecase_0_1(Q, d); break;
        case 1: sd_ifft_basecase_1_1(Q, d); break;
        case 2: sd_ifft_basecase_2_1(Q, d); break;
        case 3: sd_ifft_basecase_3_1(Q, d); break;
        case 4: sd_ifft_basecase_4_1(Q, d); break;
        case 5: sd_ifft_basecase_5_1(Q, d); break;
        case 6: sd_ifft_basecase_6_1(Q, d); break;
        case 7: sd_ifft_basecase_7_1(Q, d); break;
        case 8: sd_ifft_basecase_8_1(Q, d); break;
        default: FLINT_ASSERT(0);
    }
}
#undef N
#undef VECND
#undef VECNOP
#undef M
#undef VECMD
#undef VECMOP
/* ---------- end of FLINT's code ---------- */

/* ======================================================================
 * I.4  the fused products: fz_mul, radix 10^18 in and out
 *
 * One FFT of 2^L points per prime is a grid of 2^k1 rows x 2^k2 columns of blocks of
 * BLK_SZ points (k1 + k2 = L - LG_BLK_SZ, split the way FLINT splits it). A forward
 * transform runs down every column, then along every (twisted) row; the inverse runs
 * rows first, then columns. FLINT's radix_mul makes the reduction mod p, the forward
 * columns, forward rows, pointwise product, inverse rows, inverse columns and the CRT
 * seven sweeps over transforms of gigabytes, three primes on three threads, and that is
 * bound by memory bandwidth, not arithmetic. Here the reduction fills each column just
 * before it's transformed and each row goes forward, pointwise and back while it's in
 * cache: four sweeps for a square, the same arithmetic in the same order (the results
 * match FLINT's to the bit), and any number of threads.
 * ====================================================================== */

#define FZ_NP 3
#define FZ_B 1000000000000000000ULL    /* the radix */
typedef unsigned __int128 fz_u128;

static void fz_fatal(const char *msg)
{
    fprintf(stderr, "fz: %s\n", msg);
    exit(1);
}

static mpn_ctx_t fz_R;                     /* the primes, CRT data and twiddles */
static pthread_once_t fz_once = PTHREAD_ONCE_INIT;
static int fz_T[4] = { 12, 8, 6, 16 };     /* tasks in flight: columns, rows, inverse columns, CRT */
static int fz_k2 = 0;                      /* row length 2^k2 blocks (0: FLINT's split) */
static int fz_pad = 1;                     /* blocks between rows: a power-of-two row stride puts a
                                              whole column in the same cache sets (huge pages) */
static double fz_tm[8];                    /* profiling: seconds per phase, summed */

static ulong fz_bninv;                     /* n_preinvert_limb(B << 4) */
typedef struct {                           /* fz_crt_seg's constants */
    ulong c0[FZ_NP], c1[FZ_NP];          /* C_k = c0 + c1 B */
    ulong P0, P1, P2;                    /* P = P0 + P1 B + P2 B^2 */
    double ip[FZ_NP];                    /* 1 / p_k */
} fz_crtc_t;
static fz_crtc_t fz_cc;
static void fz_init_once(void)
{
    mpn_ctx_init(fz_R, UWORD(0x0003f00000000001));
    fz_bninv = n_preinvert_limb(FZ_B << 4);
    crt_data_struct *C = fz_R->crts + FZ_NP - 1;    /* what fz_crt_seg takes for granted */
    if (C->coeff_len != 3 || crt_data_prod_primes(C)[2] >= (UWORD(1) << 40))
        fz_fatal("unexpected CRT data");
    for (int k = 0; k < FZ_NP; k++) {
        const ulong *c = _crt_data_co_prime(C, k, 3);
        fz_u128 ck = (fz_u128)c[1] << 64 | c[0];
        if (c[2] || ck >= (fz_u128)FZ_B * FZ_B) fz_fatal("unexpected CRT data");
        fz_cc.c0[k] = (ulong)(ck % FZ_B);
        fz_cc.c1[k] = (ulong)(ck / FZ_B);
        fz_cc.ip[k] = 1.0 / fz_R->ffts[k].p;
    }
    ulong q[3], q2[3];
    fz_cc.P0 = mpn_divrem_1(q, 0, crt_data_prod_primes(C), 3, FZ_B);
    fz_cc.P1 = mpn_divrem_1(q2, 0, q, 3, FZ_B);
    fz_cc.P2 = q2[0];
    if (q2[1] || q2[2] || fz_cc.P2 >= FZ_B) fz_fatal("unexpected CRT data");
}

typedef struct {
    ulong L, k1, k2, l2;       /* 2^L points, 2^k1 x 2^k2 blocks, l2 = 2^k2 */
    ulong ztr, n1, n2;         /* blocks of output wanted: n1 full rows and n2 of one more */
    ulong rs;                  /* row stride in blocks: l2 + pad */
    ulong stride;              /* doubles per prime */
} fz_grid;

/* the row length for 2^L points. FLINT halves the k = L - 8 levels; measured here
   (Ryzen 5800X: 512 KB L2 a core, 32 MB L3) rows of 2^(L-16) blocks do 5-13% better from
   L = 20 to 24, and past that a row wants to stay under ~2 MB a prime: 2^10 blocks for a
   square or a product against a transform made beforehand, 2^9 when the row task does both
   operands' rows (FLINT's 2^11 at L = 29 is 12% slower for a square). the rest as FLINT */
enum { FZ_SQR, FZ_MUL, FZ_PRE };
static ulong fz_pick_k2(ulong L, int mode)
{
    ulong k = L - LG_BLK_SZ;
    if (fz_k2 > 0 && (ulong)fz_k2 < k) return (ulong)fz_k2;
    if (L >= 20 && L <= 29) return n_min(L - 16, mode == FZ_MUL ? 9 : 10);
    return k - k / 2;
}

static void fz_grid_init(fz_grid *G, ulong L, ulong ztr, ulong k2)
{
    ulong k = L - LG_BLK_SZ;
    G->L = L;
    G->k2 = k2;
    G->k1 = k - k2;
    G->l2 = n_pow2(G->k2);
    G->ztr = ztr;
    G->n1 = ztr >> G->k2;
    G->n2 = ztr & (G->l2 - 1);
    G->rs = G->l2 + (ulong)fz_pad;
    G->stride = n_round_up(BLK_SZ * G->rs << G->k1, 128);
}

/* fault pages in, T tasks on contiguous ranges: the sweeps would fault them all over the
   buffer at once, and the kernel serialises that (several times slower) */
typedef void (*fz_fn)(void *ctx, ulong i);
static void fz_par(int T, ulong n, fz_fn f, void *ctx);
typedef struct { char *p; size_t bytes, per; } fz_touch_job;
static void fz_touch_item(void *ctx, ulong i)
{
    fz_touch_job *J = ctx;
    size_t lo = i * J->per, hi = lo + J->per < J->bytes ? lo + J->per : J->bytes;
    for (size_t o = lo; o < hi; o += 4096) J->p[o] = 0;
}
static int fz_pretouch = 1;
static void fz_touch(char *p, size_t bytes, int T)
{
    if (!fz_pretouch || bytes < (1 << 22)) return;
    fz_touch_job J = { p, bytes, 0 };
    ulong n = (ulong)T * 4;
    J.per = n_round_up((bytes + n - 1) / n, 1 << 21);
    fz_par(T, (bytes + J.per - 1) / J.per, fz_touch_item, &J);
}

/* the transforms' memory. fresh pages cost the kernel zeroing them (~22 GB/s here), as
   long as a big transform's column pass, so the arena keeps them from one product to the
   next: one reserved region used as a stack by one thread at a time (another thread's
   products get their own). as each product starts it's trimmed to what that product
   takes plus what the caller can spare then (fz_arena_room; nothing without it), so a
   smaller product doesn't give back pages the next bigger one would fault in again. what's
   held between products counts as free (fz_arena_used) since the next product takes it
   first. on only while the products come one at a time (factorial.c's chain), so the stack
   is the one product's */
#define FZ_AR_ALIGN ((size_t)1 << 21)
static int fz_ar_on;
static char *fz_ar_base;
static size_t fz_ar_cap, fz_ar_top, fz_ar_res;     /* bytes reserved, in use, faulted in */
static pthread_t fz_ar_owner;
static pthread_mutex_t fz_ar_mu = PTHREAD_MUTEX_INITIALIZER;
static size_t (*fz_ar_room)(void);                 /* bytes the caller can spare right now */

static __attribute__((unused)) void fz_arena_room(size_t (*room)(void)) { fz_ar_room = room; }

static void fz_ar_drop(size_t keep)                /* fz_ar_mu held */
{
    if (fz_ar_res > keep) {
        madvise(fz_ar_base + keep, fz_ar_res - keep, MADV_DONTNEED);
        fz_ar_res = keep;
    }
}

static __attribute__((unused)) void fz_arena(int on)
{
    pthread_mutex_lock(&fz_ar_mu);
    if (on && !fz_ar_base) {
        size_t cap = (size_t)1 << 40;              /* address space only */
        void *m = mmap(NULL, cap + FZ_AR_ALIGN, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (m != MAP_FAILED) {
            fz_ar_base = (char *)n_round_up((ulong)m, FZ_AR_ALIGN);
            fz_ar_cap = cap;
            madvise(fz_ar_base, cap, MADV_HUGEPAGE);
        }
    }
    if (!on) fz_ar_drop(fz_ar_top);
    fz_ar_on = on && fz_ar_base;
    pthread_mutex_unlock(&fz_ar_mu);
}

static __attribute__((unused)) size_t fz_arena_used(void)
{
    pthread_mutex_lock(&fz_ar_mu);
    size_t u = fz_ar_top;
    pthread_mutex_unlock(&fz_ar_mu);
    return u;
}

/* products outside the arena (the Q_k's trees: thousands of them, many at once) take
   their transforms' memory from a pool of what earlier ones gave back, still faulted in:
   fresh pages each time (glibc mmaps anything this big) had the kernel zeroing ~10% of
   the trees' time away. blocks are whole huge pages; a product gets the smallest free
   one that's big enough. on while fz_pool(1) .. fz_pool(0), which gives it all back */
#define FZ_PL_N 128
static int fz_pl_on;
static pthread_mutex_t fz_pl_mu = PTHREAD_MUTEX_INITIALIZER;
static struct { char *p; size_t bytes; int busy; } fz_pl[FZ_PL_N];
static int fz_pl_n;
static size_t fz_pl_bytes;                         /* all of it, in use or not */

static char *fz_pl_map(size_t bytes)               /* bytes on a huge page boundary */
{
    char *m = mmap(NULL, bytes + FZ_AR_ALIGN, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return NULL;
    char *p = (char *)n_round_up((ulong)m, FZ_AR_ALIGN);
    if (p > m) munmap(m, (size_t)(p - m));
    if (p + bytes < m + bytes + FZ_AR_ALIGN) munmap(p + bytes, (size_t)(m + bytes + FZ_AR_ALIGN - (p + bytes)));
    madvise(p, bytes, MADV_HUGEPAGE);
    return p;
}

static void fz_pl_drop(void)                       /* the free blocks back; fz_pl_mu held */
{
    int j = 0;
    for (int i = 0; i < fz_pl_n; i++) {
        if (fz_pl[i].busy) fz_pl[j++] = fz_pl[i];
        else {
            munmap(fz_pl[i].p, fz_pl[i].bytes);
            fz_pl_bytes -= fz_pl[i].bytes;
        }
    }
    fz_pl_n = j;
}

static __attribute__((unused)) void fz_pool(int on)
{
    pthread_mutex_lock(&fz_pl_mu);
    fz_pl_on = on;
    if (!on) fz_pl_drop();
    pthread_mutex_unlock(&fz_pl_mu);
}

/* bytes the pool holds (part of the heap as far as the memory budget goes), and giving
   back what's free of it when the budget needs the room */
static __attribute__((unused)) size_t fz_pool_bytes(void)
{
    pthread_mutex_lock(&fz_pl_mu);
    size_t b = fz_pl_bytes;
    pthread_mutex_unlock(&fz_pl_mu);
    return b;
}

static __attribute__((unused)) void fz_pool_trim(void)
{
    pthread_mutex_lock(&fz_pl_mu);
    fz_pl_drop();
    pthread_mutex_unlock(&fz_pl_mu);
}

static char *fz_pl_get(size_t bytes, int T)
{
    pthread_mutex_lock(&fz_pl_mu);
    if (!fz_pl_on) {
        pthread_mutex_unlock(&fz_pl_mu);
        return NULL;
    }
    int best = -1;
    for (int i = 0; i < fz_pl_n; i++)
        if (!fz_pl[i].busy && fz_pl[i].bytes >= bytes && (best < 0 || fz_pl[i].bytes < fz_pl[best].bytes)) best = i;
    if (best >= 0) {
        fz_pl[best].busy = 1;
        pthread_mutex_unlock(&fz_pl_mu);
        return fz_pl[best].p;
    }
    if (fz_pl_n == FZ_PL_N) {                      /* full: a free one goes, else none for this */
        int k = -1;
        for (int i = 0; i < fz_pl_n; i++)
            if (!fz_pl[i].busy && (k < 0 || fz_pl[i].bytes < fz_pl[k].bytes)) k = i;
        if (k < 0) {
            pthread_mutex_unlock(&fz_pl_mu);
            return NULL;
        }
        munmap(fz_pl[k].p, fz_pl[k].bytes);
        fz_pl_bytes -= fz_pl[k].bytes;
        fz_pl[k] = fz_pl[--fz_pl_n];
    }
    int i = fz_pl_n++;                             /* the slot's taken before the mmap, under the lock */
    fz_pl[i].p = NULL;
    fz_pl[i].bytes = bytes;
    fz_pl[i].busy = 1;
    fz_pl_bytes += bytes;
    pthread_mutex_unlock(&fz_pl_mu);
    char *p = fz_pl_map(bytes);
    pthread_mutex_lock(&fz_pl_mu);
    for (i = 0; i < fz_pl_n && !(fz_pl[i].busy && !fz_pl[i].p && fz_pl[i].bytes == bytes); i++) {}
    if (i == fz_pl_n) fz_fatal("fz pool");
    if (p) fz_pl[i].p = p;
    else {
        fz_pl_bytes -= bytes;
        fz_pl[i] = fz_pl[--fz_pl_n];
    }
    pthread_mutex_unlock(&fz_pl_mu);
    if (p) fz_touch(p, bytes, T);
    return p;
}

static int fz_pl_put(char *p)
{
    pthread_mutex_lock(&fz_pl_mu);
    int i;
    for (i = 0; i < fz_pl_n && fz_pl[i].p != p; i++) {}
    if (i < fz_pl_n) {
        fz_pl[i].busy = 0;
        if (!fz_pl_on) fz_pl_drop();
    }
    pthread_mutex_unlock(&fz_pl_mu);
    return i < fz_pl_n;
}

/* ndoubles, faulted in (T tasks) */
static double *fz_alloc(size_t ndoubles, int T)
{
    size_t bytes = n_round_up(ndoubles * sizeof(double), FZ_AR_ALIGN), from = 0;
    size_t spare = fz_ar_on && fz_ar_room ? fz_ar_room() : 0;    /* before fz_ar_mu: it may take the caller's lock */
    char *p = NULL;
    pthread_mutex_lock(&fz_ar_mu);
    if (fz_ar_on && fz_ar_cap - fz_ar_top >= bytes &&
        (fz_ar_top == 0 || pthread_equal(fz_ar_owner, pthread_self()))) {
        if (fz_ar_top == 0) {                      /* a product starts: what it takes, and what can be spared */
            size_t more = fz_ar_res > bytes ? fz_ar_res - bytes : 0;
            fz_ar_drop(bytes + (n_min(more, spare) & ~(FZ_AR_ALIGN - 1)));
            fz_ar_owner = pthread_self();
        }
        p = fz_ar_base + fz_ar_top;
        fz_ar_top += bytes;
        from = fz_ar_res;                          /* fault in [from, top) */
        if (fz_ar_res < fz_ar_top) fz_ar_res = fz_ar_top;
    }
    pthread_mutex_unlock(&fz_ar_mu);
    if (p) {
        char *f = fz_ar_base + from;
        if (f < p + bytes) {
            if (f < p) f = p;
            fz_touch(f, (size_t)(p + bytes - f), T);
        }
        return (double *)p;
    }
    if ((p = fz_pl_get(bytes, T))) return (double *)p;
    p = aligned_alloc(4096, n_round_up(ndoubles * sizeof(double), 4096));
    if (!p) fz_fatal("out of memory (fft)");
    fz_touch(p, ndoubles * sizeof(double), T);
    return (double *)p;
}

/* doubles from one transform (all the primes) to the next in one allocation */
static size_t fz_tr_n(const fz_grid *G) { return n_round_up(FZ_NP * G->stride, FZ_AR_ALIGN / sizeof(double)); }

static void fz_free(double *p, size_t ndoubles)
{
    if (!p) return;
    char *c = (char *)p;
    if (fz_ar_base && c >= fz_ar_base && c < fz_ar_base + fz_ar_cap) {
        size_t bytes = n_round_up(ndoubles * sizeof(double), FZ_AR_ALIGN);
        pthread_mutex_lock(&fz_ar_mu);
        if (c + bytes != fz_ar_base + fz_ar_top) fz_fatal("arena freed out of order");
        fz_ar_top -= bytes;
        pthread_mutex_unlock(&fz_ar_mu);
        return;
    }
    if (fz_pl_put(c)) return;
    free(p);
}

/* block I of a (an limbs) mod Q's prime into X, zero padded past an (FLINT's _mod) */
static void fz_mod_blk(double *X, const ulong *a, ulong an, ulong I, const sd_fft_ctx_struct *Q)
{
    ulong i = I * BLK_SZ, len = an - i < BLK_SZ ? an - i : BLK_SZ;
    if (len == BLK_SZ) {
        vec8d n = vec8d_set_d(Q->p), ninv = vec8d_set_d(Q->pinv), t32 = vec8d_set_d(n_pow2(32));
        for (ulong j = 0; j < BLK_SZ; j += 8) {
            vec8n t = vec8n_load_unaligned(a + i + j);
            vec8d lo = vec8n_convert_limited_vec8d(vec8n_bit_and(t, vec8n_set_n(n_pow2(32) - 1)));
            vec8d hi = vec8n_convert_limited_vec8d(vec8n_bit_shift_right_32(t));
            vec8d_store_aligned(X + j, vec8d_add(lo, vec8d_mulmod(hi, t32, n, ninv)));
        }
        return;
    }
    for (ulong j = 0; j < len; j++) X[j] = (slong)nmod_set_ui(a[i + j], Q->mod);
    for (ulong j = len; j < BLK_SZ; j++) X[j] = 0;
}

/* forward column c of a (atr blocks of input) into x: FLINT's column loop in
   sd_fft_trunc_internal, the input reduced on the way in */
static void fz_fwd_col(const fz_grid *G, double *x, const sd_fft_ctx_struct *Q,
                       const ulong *a, ulong an, ulong atr, ulong c)
{
    ulong z1 = atr >> G->k2, z2 = atr & (G->l2 - 1), nin = z1 + (c < z2);
    for (ulong i = 0; i < nin; i++) {
        ulong I = c + (i << G->k2);
        fz_mod_blk(x + BLK_SZ * (i * G->rs + c), a, an, I, Q);
    }
    sd_fft_trunc_block(Q, x + BLK_SZ * c, G->rs, G->k1, 0, nin, G->n1 + (G->n2 != 0));
}

/* forward row r (full, or the partial one) of a transform whose input had atr blocks */
static void fz_fwd_row(const fz_grid *G, double *x, const sd_fft_ctx_struct *Q, ulong atr, ulong r)
{
    ulong z2p = n_min(G->l2, atr);
    sd_fft_trunc_internal(Q, x + BLK_SZ * (r * G->rs), G->k2, r, z2p, r < G->n1 ? G->l2 : G->n2);
}

/* x = x * y * m (y NULL: x^2 * m) over nb blocks, as FLINT's point_mul / point_sqr */
static void fz_point(double *x, const double *y, ulong nb, ulong m_, const sd_fft_ctx_struct *Q)
{
    vec8d m = vec8d_set_d(vec1d_reduce_0n_to_pmhn((slong)m_, Q->p));
    vec8d n = vec8d_set_d(Q->p), ninv = vec8d_set_d(Q->pinv);
    ulong e = nb * BLK_SZ;
    if (y)
        for (ulong j = 0; j < e; j += 16) {
            vec8d x0 = vec8d_load(x + j), x1 = vec8d_load(x + j + 8);
            vec8d b0 = vec8d_load(y + j), b1 = vec8d_load(y + j + 8);
            x0 = vec8d_mulmod(x0, m, n, ninv);
            x1 = vec8d_mulmod(x1, m, n, ninv);
            x0 = vec8d_mulmod(x0, b0, n, ninv);
            x1 = vec8d_mulmod(x1, b1, n, ninv);
            vec8d_store(x + j, x0);
            vec8d_store(x + j + 8, x1);
        }
    else
        for (ulong j = 0; j < e; j += 16) {
            vec8d x0 = vec8d_load(x + j), x1 = vec8d_load(x + j + 8);
            x0 = vec8d_mulmod(x0, x0, n, ninv);
            x1 = vec8d_mulmod(x1, x1, n, ninv);
            x0 = vec8d_mulmod(x0, m, n, ninv);
            x1 = vec8d_mulmod(x1, m, n, ninv);
            vec8d_store(x + j, x0);
            vec8d_store(x + j + 8, x1);
        }
}

/* 1 / (cop_p 2^L) mod p: the scale the pointwise product folds in (as FLINT) */
static ulong fz_scale(ulong p, ulong L)
{
    ulong cop = *crt_data_co_prime_red(fz_R->crts + FZ_NP - 1, p), m;
    NMOD_RED2(m, cop >> (FLINT_BITS - L), cop << L, fz_R->ffts[p].mod);
    return nmod_inv(m, fz_R->ffts[p].mod);
}

/* f(ctx, i) for i < n on up to T tasks at once. a taskgroup, not a taskwait: whatever
   else the calling task has running (a write of earlier digits, say) carries on */
static void fz_par(int T, ulong n, fz_fn f, void *ctx)
{
    if (n == 0) return;
    if (T < 1) T = 1;
    if ((ulong)T > n) T = (int)n;
    if (T == 1) {
        for (ulong i = 0; i < n; i++) f(ctx, i);
        return;
    }
    ulong next = 0;
#pragma omp taskgroup
    {
        for (int t = 0; t < T; t++) {
#pragma omp task default(shared)
            for (;;) {
                ulong i = __atomic_fetch_add(&next, 1, __ATOMIC_RELAXED);
                if (i >= n) break;
                f(ctx, i);
            }
        }
    }
}

/* one product's state between the sweeps */
typedef struct {
    fz_grid G;
    double *A, *B;             /* transforms: A = a's (the result ends there), B = b's or NULL */
    const double *Bp;          /* b's transform made beforehand (fz_pre), or NULL */
    ulong Bstride;
    const ulong *a, *b;
    ulong an, bn, atr, btr;
    ulong m[FZ_NP];
    ulong cols_a, cols_b;      /* columns with input */
} fz_job;

static void fz_cols_item(void *ctx, ulong i)
{
    fz_job *J = ctx;
    ulong p = i % FZ_NP, c = i / FZ_NP;      /* a column's primes side by side: its input is read once */
    const sd_fft_ctx_struct *Q = fz_R->ffts + p;
    if (c < J->cols_a) fz_fwd_col(&J->G, J->A + p * J->G.stride, Q, J->a, J->an, J->atr, c);
    else fz_fwd_col(&J->G, J->B + p * J->G.stride, Q, J->b, J->bn, J->btr, c - J->cols_a);
}

static void fz_rows_item(void *ctx, ulong i)
{
    fz_job *J = ctx;
    const fz_grid *G = &J->G;
    ulong nr = G->n1 + (G->n2 != 0), p = i / nr, r = i % nr, off = BLK_SZ * (r * G->rs);
    const sd_fft_ctx_struct *Q = fz_R->ffts + p;
    double *x = J->A + p * G->stride;
    const double *y = NULL;
    fz_fwd_row(G, x, Q, J->atr, r);
    if (J->B) {
        fz_fwd_row(G, J->B + p * G->stride, Q, J->btr, r);
        y = J->B + p * G->stride + off;
    } else if (J->Bp)
        y = J->Bp + p * J->Bstride + off;
    fz_point(x + off, y, r < G->n1 ? G->l2 : G->n2, J->m[p], Q);
    if (r < G->n1) sd_ifft_no_trunc_internal(Q, x + off, G->k2, r);
}

/* the inverse's column sweep, in the three parts FLINT's truncated inverse has */
static void fz_icols_right(void *ctx, ulong i)
{
    fz_job *J = ctx;
    const fz_grid *G = &J->G;
    ulong per = n_min(G->l2, G->ztr) - G->n2, p = i / per, c = G->n2 + i % per;
    double *x = J->A + p * G->stride + BLK_SZ * c;
    if (G->ztr == n_pow2(G->k1 + G->k2)) sd_ifft_no_trunc_block(fz_R->ffts + p, x, G->rs, G->k1, 0);
    else sd_ifft_trunc_block(fz_R->ffts + p, x, G->rs, G->k1, 0, G->n1, G->n1, G->n2 != 0);
}

static void fz_irow_part(void *ctx, ulong p)
{
    fz_job *J = ctx;
    const fz_grid *G = &J->G;
    sd_ifft_trunc_internal(fz_R->ffts + p, J->A + p * G->stride + BLK_SZ * (G->n1 * G->rs),
                           G->k2, G->n1, G->l2, G->n2, 0);
}

static void fz_icols_left(void *ctx, ulong i)
{
    fz_job *J = ctx;
    const fz_grid *G = &J->G;
    ulong p = i / G->n2, c = i % G->n2;
    sd_ifft_trunc_block(fz_R->ffts + p, J->A + p * G->stride + BLK_SZ * c, G->rs, G->k1, 0,
                        G->n1 + 1, G->n1 + 1, 0);
}

/* x = q B + r for x = h 2^64 + l, h < B: by the inverse of B shifted up to the top bit */
#define FZ_BN (FZ_B << 4)
static inline ulong fz_divB(ulong *r, ulong h, ulong l)
{
    /* Moller-Granlund's 2/1 division (FLINT's udiv_qrnnd_preinv, but with the products as
       __int128: its macro's multiplies come out as four 32-bit ones each here) */
    ulong nh = h << 4 | l >> 60, nl = l << 4;
    fz_u128 q = (fz_u128)fz_bninv * nh + ((fz_u128)nh << 64 | nl);
    ulong q1 = (ulong)(q >> 64) + 1, q0 = (ulong)q, s = nl - q1 * FZ_BN;
    ulong m = -(ulong)(s > q0);
    q1 += m;
    s += m & FZ_BN;
    if (FLINT_UNLIKELY(s >= FZ_BN)) {
        q1++;
        s -= FZ_BN;
    }
    *r = s >> 4;
    return q1;
}

/* z[lo, hi) of the product from the inverse transforms, carry out in cyo.
   a coefficient c < P (the primes' product, ~2^150) is r = sum y_k C_k - m P from the
   residues y_k (scaled), C_k = P / p_k < B^2 and m = floor(sum y_k / p_k), which doubles
   get right: the sum is m + c / P with c / P < B^2 / 2^120 < 0.76 (fz_ok), so a nudge of
   2^-30 up covers their rounding. with C_k and P in radix B, a coefficient's share of each
   limb is a sum of products, and each limb is divided by B once, all on its own: what
   carries from limb to limb is only the quotient's add, no chain of divisions and no
   branches on the data */
#define FZ_KB ((ulong)16 * FZ_B)        /* keeps each limb's sum positive (m P's share is < 11 B) */

static void fz_crt_seg(ulong *z, ulong lo, ulong hi, const fz_grid *G, const double *buf, ulong cyo[3])
{
    const fz_crtc_t *K = &fz_cc;
    ulong Xs[BLK_SZ * FZ_NP];
    fz_u128 s1p = 0;                     /* the coefficient before's share of this limb */
    ulong mP1p = 0, mP2p = 0, mP2pp = 0; /* m P1 and m P2 of the one before, m P2 of the one before that */
    slong cy = 0;
    for (ulong i = n_round_down(lo, BLK_SZ); i < hi; i += BLK_SZ) {
        ulong I = i / BLK_SZ;
        _convert_block(Xs, fz_R->ffts, (double *)buf + BLK_SZ * ((I >> G->k2) * G->rs + (I & (G->l2 - 1))),
                       G->stride, FZ_NP, 0);
        ulong js = i < lo ? lo - i : 0, je = n_min(BLK_SZ, hi - i);
        for (ulong j = js; j < je; j++) {
            ulong y0 = Xs[j], y1 = Xs[BLK_SZ + j], y2 = Xs[2 * BLK_SZ + j];
            ulong m = (ulong)((double)y0 * K->ip[0] + (double)y1 * K->ip[1] + (double)y2 * K->ip[2] + 0x1p-30);
            fz_u128 s0 = (fz_u128)y0 * K->c0[0] + (fz_u128)y1 * K->c0[1] + (fz_u128)y2 * K->c0[2];
            fz_u128 s1 = (fz_u128)y0 * K->c1[0] + (fz_u128)y1 * K->c1[1] + (fz_u128)y2 * K->c1[2];
            fz_u128 T = s0 + s1p + (FZ_KB - (m * K->P0 + mP1p + mP2pp));
            ulong r, q = fz_divB(&r, (ulong)(T >> 64), (ulong)T);
            slong s = (slong)r + cy;             /* in [-17, 2B) */
            slong lt = s >> 63, ge;
            s += lt & (slong)FZ_B;
            ge = -(slong)(s >= (slong)FZ_B);
            s -= ge & (slong)FZ_B;
            z[i + j] = (ulong)s;
            cy = (slong)q - 16 + lt - ge;
            s1p = s1;
            mP2pp = mP2p;
            mP1p = m * K->P1;
            mP2p = m * K->P2;
        }
    }
    /* what's left lands at hi, and m P2 one up: not negative, it's the low coefficients'
       sum above the limbs written */
    __int128 v = (__int128)cy + (__int128)s1p - (__int128)(mP1p + mP2pp) - (__int128)mP2p * (__int128)FZ_B;
    if (v < 0) fz_fatal("fz_crt: negative carry");
    cyo[0] = (ulong)v;
    cyo[1] = (ulong)((fz_u128)v >> 64);
    cyo[2] = 0;
}

typedef struct { ulong *z; const fz_grid *G; const double *buf; const ulong *st; ulong (*cy)[3]; } fz_crt_job;

static void fz_crt_item(void *ctx, ulong i)
{
    fz_crt_job *C = ctx;
    fz_crt_seg(C->z, C->st[i], C->st[i + 1], C->G, C->buf, C->cy[i]);
}

/* z[0, zn] from the transforms in buf: zn limbs and the carry out on top */
static void fz_crt(ulong *z, ulong zn, const fz_grid *G, const double *buf, int T)
{
    nmod_t mod;
    nmod_init(&mod, FZ_B);
    ulong S = (ulong)T * 4, st[257], cys[256][3];
    if (S > 256) S = 256;
    if (S > zn / BLK_SZ) S = zn / BLK_SZ > 0 ? zn / BLK_SZ : 1;
    st[0] = 0;
    for (ulong i = 1; i < S; i++) st[i] = n_round_down(i * zn / S, BLK_SZ);
    st[S] = zn;
    fz_crt_job C = { z, G, buf, st, cys };
    fz_par(T, S, fz_crt_item, &C);
    /* each segment's carry into the next, in order */
    for (ulong i = 0; i < S; i++) {
        ulong cy[3] = { cys[i][0], cys[i][1], cys[i][2] };
        if (i == S - 1) {
            if (cy[1] || cy[2] || cy[0] >= FZ_B) fz_fatal("fz_crt: carry out");
            z[zn] = cy[0];
            break;
        }
        for (ulong j = st[i + 1]; j < st[i + 2]; j++) {
            add_sssaaaaaa(cy[2], cy[1], cy[0], cy[2], cy[1], cy[0], 0, 0, z[j]);
            z[j] = flint_mpn_divrem_3_1_preinv_unnorm(cy, cy, mod.n, mod.ninv, mod.norm);
            if (!cy[0] && !cy[1] && !cy[2]) break;
        }
        add_sssaaaaaa(cys[i + 1][2], cys[i + 1][1], cys[i + 1][0], cys[i + 1][2], cys[i + 1][1],
                      cys[i + 1][0], cy[2], cy[1], cy[0]);
    }
}

static int fz_ok(ulong bn)       /* three primes are enough: their product >= bn 2^120 */
{
    pthread_once(&fz_once, fz_init_once);
    crt_data_struct *C = fz_R->crts + FZ_NP - 1;
    return flint_mpn_cmp_ui_2exp(crt_data_prod_primes(C), C->coeff_len, bn, 120) >= 0;
}

/* ---------- twiddle tables ----------
   fz_R's tables are shared by every thread (FLINT keeps a copy per thread). Building them
   is FLINT's: it's bound by page faults (~0.4 s for 6.4 GB at depth 29) and threads don't
   help with that. */

static pthread_mutex_t fz_tw_mu = PTHREAD_MUTEX_INITIALIZER;

/* the table depth a 2^L-point transform takes: from fz_tg_L, what the column and row
   sweeps' own butterflies reach (L - 8 levels), the base blocks making the rest. making
   them is as fast as reading them at 2^24 and 2-4% faster for squares, 5-10% for
   products at 2^25..2^28 (on a 5800X, 16 threads); below 2^24 the table is in cache */
static ulong fz_tg_L = 24;
static ulong fz_tw_depth(ulong L)
{
    return L < fz_tg_L ? L : FLINT_MAX(L - 7, (ulong)SD_FFT_CTX_W2TAB_INIT + 1);
}

static void fz_fit(ulong L)
{
    L = fz_tw_depth(L);
    if (fz_R->ffts[FZ_NP - 1].w2tab_depth >= L) return;
    pthread_mutex_lock(&fz_tw_mu);
    for (int p = 0; p < FZ_NP; p++) sd_fft_ctx_fit_depth(fz_R->ffts + p, L);
    pthread_mutex_unlock(&fz_tw_mu);
}

/* bytes of twiddles held for depth d (all the primes) */
static size_t fz_tw_bytes(ulong d)
{
    size_t t = 0;
    for (ulong k = SD_FFT_CTX_W2TAB_INIT; k < d; k++)
        t += n_round_up(((size_t)1 << (k - 1)) * sizeof(double), 4096);
    return FZ_NP * t;
}

/* ... held now, and what depth d would add */
static size_t fz_tw_held(void) { return fz_tw_bytes(fz_R->ffts[0].w2tab_depth); }
static size_t fz_tw_more(ulong d)
{
    size_t h = fz_tw_held(), w = fz_tw_bytes(d);
    return w > h ? w - h : 0;
}

/* drop the tables past depth keep (no product may be running) */
static __attribute__((unused)) void fz_trim(ulong keep)
{
    if (keep < SD_FFT_CTX_W2TAB_INIT) keep = SD_FFT_CTX_W2TAB_INIT;
    pthread_mutex_lock(&fz_tw_mu);
    for (int p = 0; p < FZ_NP; p++) {
        sd_fft_ctx_struct *Q = fz_R->ffts + p;
        ulong k = Q->w2tab_depth;
        while (k > keep) {
            k--;
            flint_aligned_free(Q->w2tab[k]);
            Q->w2tab[k] = NULL;
        }
        atomic_store(&Q->w2tab_depth, (unsigned int)k);
    }
    pthread_mutex_unlock(&fz_tw_mu);
}

/* the sweeps after the forward columns: rows, inverse columns, CRT; z gets zn + 1 limbs */
static void fz_finish(fz_job *J, ulong *z, ulong zn, int T)
{
    const fz_grid *G = &J->G;
    double t0 = omp_get_wtime();
    fz_par(n_min(T, fz_T[1]), FZ_NP * (G->n1 + (G->n2 != 0)), fz_rows_item, J);
    double t1 = omp_get_wtime();
    fz_par(n_min(T, fz_T[2]), FZ_NP * (n_min(G->l2, G->ztr) - G->n2), fz_icols_right, J);
    if (G->n2) {
        fz_par(n_min(T, fz_T[2]), FZ_NP, fz_irow_part, J);
        fz_par(n_min(T, fz_T[2]), FZ_NP * G->n2, fz_icols_left, J);
    }
    double t2 = omp_get_wtime();
    fz_crt(z, zn, G, J->A, n_min(T, fz_T[3]));
    double t3 = omp_get_wtime();
    fz_tm[1] += t1 - t0;
    fz_tm[2] += t2 - t1;
    fz_tm[3] += t3 - t2;
}

/* z[0, an + bn) = a * b in radix 10^18 (an, bn >= 1; a == b, an == bn squares).
   needs fz_ok(min(an, bn)). any size works: below 2^(LG_BLK_SZ + 3) the grid's sides
   come down to single blocks, which FLINT's pieces take (checked down to an + bn = 2),
   though dec_mul_bc is quicker under ~300 limbs. T tasks at a time. */
static void fz_mul(ulong *z, const ulong *a, ulong an, const ulong *b, ulong bn, int T)
{
    pthread_once(&fz_once, fz_init_once);
    int sq = a == b && an == bn;
    ulong zn = an + bn - 1, ztr = n_cdiv(zn, BLK_SZ);
    ulong L = n_clog2(ztr * BLK_SZ);
    fz_job J;
    memset(&J, 0, sizeof J);
    fz_grid_init(&J.G, L, ztr, fz_pick_k2(L, sq ? FZ_SQR : FZ_MUL));
    fz_fit(L);
    J.a = a; J.an = an; J.atr = n_cdiv(an, BLK_SZ);
    J.b = b; J.bn = bn; J.btr = n_cdiv(bn, BLK_SZ);
    J.cols_a = n_min(J.G.l2, J.atr);
    J.cols_b = sq ? 0 : n_min(J.G.l2, J.btr);
    double t8 = omp_get_wtime();
    J.A = fz_alloc((sq ? 1 : 2) * fz_tr_n(&J.G), T);    /* a's transform, then b's */
    J.B = sq ? NULL : J.A + fz_tr_n(&J.G);
    for (int p = 0; p < FZ_NP; p++) J.m[p] = fz_scale(p, L);
    double t0 = omp_get_wtime();
    fz_tm[5] += t0 - t8;
    fz_par(n_min(T, fz_T[0]), FZ_NP * (J.cols_a + J.cols_b), fz_cols_item, &J);
    fz_tm[0] += omp_get_wtime() - t0;
    fz_finish(&J, z, zn, T);
    double t9 = omp_get_wtime();
    fz_free(J.A, (sq ? 1 : 2) * fz_tr_n(&J.G));
    fz_tm[4] += omp_get_wtime() - t9;
}

/* ---------- b's transform made once, for many a * b ---------- */

typedef struct {
    fz_grid G;                 /* L and the most output blocks any product may want */
    double *B;                 /* b's transform */
    double *A;                 /* room for a's, kept from product to product */
    ulong bn;
} fz_pre;

static void fz_pre_cols(void *ctx, ulong i)
{
    fz_job *J = ctx;
    ulong p = i / J->cols_b, c = i % J->cols_b;
    fz_fwd_col(&J->G, J->B + p * J->G.stride, fz_R->ffts + p, J->b, J->bn, J->btr, c);
}

static void fz_pre_rows(void *ctx, ulong i)
{
    fz_job *J = ctx;
    ulong nr = J->G.n1 + (J->G.n2 != 0), p = i / nr, r = i % nr;
    fz_fwd_row(&J->G, J->B + p * J->G.stride, fz_R->ffts + p, J->btr, r);
}

/* b's transform at 2^L points, enough for products of up to zmax limbs (< 2^L) */
static void fz_pre_init(fz_pre *P, const ulong *b, ulong bn, ulong L, ulong zmax, int T)
{
    pthread_once(&fz_once, fz_init_once);
    fz_job J;
    memset(&J, 0, sizeof J);
    fz_grid_init(&J.G, L, n_cdiv(zmax, BLK_SZ), fz_pick_k2(L, FZ_PRE));
    fz_fit(L);
    J.b = b; J.bn = bn; J.btr = n_cdiv(bn, BLK_SZ);
    J.cols_b = n_min(J.G.l2, J.btr);
    double t8 = omp_get_wtime();
    J.B = fz_alloc(2 * fz_tr_n(&J.G), T);
    fz_tm[5] += omp_get_wtime() - t8;
    fz_par(n_min(T, fz_T[0]), FZ_NP * J.cols_b, fz_pre_cols, &J);
    fz_par(n_min(T, fz_T[1]), FZ_NP * (J.G.n1 + (J.G.n2 != 0)), fz_pre_rows, &J);
    P->G = J.G;
    P->B = J.B;
    P->A = J.B + fz_tr_n(&J.G);
    P->bn = bn;
}

static void fz_pre_clear(fz_pre *P)
{
    fz_free(P->B, 2 * fz_tr_n(&P->G));
    P->B = P->A = NULL;
}

/* can fz_mul_pre do a (an limbs) times P? the product must fit and still need over half
   the transform (FLINT's truncated inverse wants that) */
static int fz_pre_fits(const fz_pre *P, ulong an)
{
    ulong ztr = n_cdiv(an + P->bn - 1, BLK_SZ);
    return ztr <= P->G.ztr && 2 * ztr * BLK_SZ > n_pow2(P->G.L);
}

/* z[0, an + bn) = a * b, b's transform from P (one at a time: P has the room for a's) */
static void fz_mul_pre(ulong *z, const ulong *a, ulong an, const fz_pre *P, int T)
{
    ulong zn = an + P->bn - 1;
    fz_job J;
    memset(&J, 0, sizeof J);
    fz_grid_init(&J.G, P->G.L, n_cdiv(zn, BLK_SZ), P->G.k2);
    fz_fit(P->G.L);
    J.a = a; J.an = an; J.atr = n_cdiv(an, BLK_SZ);
    J.cols_a = n_min(J.G.l2, J.atr);
    J.Bp = P->B;
    J.Bstride = P->G.stride;
    J.A = P->A;                                /* same L, so the same stride */
    for (int p = 0; p < FZ_NP; p++) J.m[p] = fz_scale(p, J.G.L);
    double t0 = omp_get_wtime();
    fz_par(n_min(T, fz_T[0]), FZ_NP * J.cols_a, fz_cols_item, &J);
    fz_tm[0] += omp_get_wtime() - t0;
    fz_finish(&J, z, zn, T);
}

/* ---------- memory ---------- */

/* bytes of one transform (all the primes) of 2^L points: the most any split takes (the
   shorter the rows, the more of them, each with its pad) */
static size_t fz_tr_bytes(ulong L)
{
    size_t m = 0;
    for (int mode = FZ_SQR; mode <= FZ_PRE; mode++) {
        fz_grid G;
        fz_grid_init(&G, L, 1, fz_pick_k2(L, mode));
        m = FLINT_MAX(m, fz_tr_n(&G) * sizeof(double));
    }
    return m;
}

static ulong fz_depth(ulong zn) { return n_clog2(n_round_up(zn, BLK_SZ)); }

/* what fz_mul of an x bn takes past its inputs and output: one transform for a square,
   two for a product, and the twiddles it would add */
static size_t fz_bytes(ulong an, ulong bn, int sq)
{
    ulong L = fz_depth(an + bn - 1);
    pthread_once(&fz_once, fz_init_once);
    return (sq ? 1 : 2) * fz_tr_bytes(L) + fz_tw_more(fz_tw_depth(L));
}

#endif   /* USE_FLINT: part I */


/* ##########################################################################################
 *
 *   PART II   THE FACTORIAL
 *
 * ########################################################################################## */

typedef unsigned __int128 u128;

/* ======================================================================
 * II.1  tunables and helpers
 * ====================================================================== */

static mp_size_t pmul_min = 16384;      /* limbs; below this a product just uses mpz_mul */
static size_t leaf_min = 8192;          /* digits; conversion leaves are [leaf_min, 2*leaf_min) */
#define SIEVE_SPAN (1UL << 22)          /* numbers per sieve segment */

static int nthreads;

static void fatal(const char *msg)
{
    fprintf(stderr, "fatal: %s\n", msg);
    exit(1);
}

static double now(void) { return omp_get_wtime(); }

/* tasks for a taskloop over n iterations. libgomp runs a whole taskloop in the calling
   thread when it would take the team past 64 queued tasks a thread (grainsize(1) did
   that past 1024 iterations: the sieve and the file passes at n = 1e10 went serial),
   so stay well under it with two or three in flight */
static inline long tl_tasks(long n) { long c = 16L * nthreads; return n < 1 ? 1 : n < c ? n : c; }

static size_t peak_rss_mb(void)
{
    FILE *fp = fopen("/proc/self/status", "r");
    if (!fp) return 0;
    char line[256];
    size_t kb = 0;
    while (fgets(line, sizeof line, fp))
        if (sscanf(line, "VmHWM: %zu", &kb) == 1) break;
    fclose(fp);
    return kb / 1024;
}

static const char *fmt_time(double s, char *buf)
{
    if (s < 1e-3) sprintf(buf, "%.1f us", s * 1e6);
    else if (s < 1.0) sprintf(buf, "%.1f ms", s * 1e3);
    else if (s < 60.0) sprintf(buf, "%.3f s", s);
    else if (s < 3600.0) {                /* tenths first, or 59.96 s prints as "60.0s" */
        long d = lround(s * 10);
        sprintf(buf, "%ldm %02ld.%lds", d / 600, d / 10 % 60, d % 10);
    }
    else sprintf(buf, "%dh %02dm %02ds", (int)s / 3600, (int)s / 60 % 60, (int)s % 60);
    return buf;
}

static void stamp(double t0, const char *what)
{
    char tb[32];
#pragma omp critical(progress)
    fprintf(stderr, "  [%10s] %s\n", fmt_time(now() - t0, tb), what);
}

/* ======================================================================
 * II.2  memory budget
 * Big products (and FLINT's radix conversion) reserve an estimate of their peak first.
 * Each takes the fastest method that fits next to what is live and reserved, waits for
 * the others if not even the leanest fits, and runs the leanest anyway when it's alone.
 * ====================================================================== */

static size_t mem_limit;                  /* bytes, 0 = no limit */
static size_t mem_reserved;
static int mem_running;
static pthread_mutex_t mem_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t mem_cv = PTHREAD_COND_INITIALIZER;
static double mem_track_min = 8 << 20;   /* bytes of output; smaller jobs don't bother */

/* heap in use: glibc's big blocks are mmapped (see mallopt in main), the rest is arenas */
static size_t mem_live(void)
{
    struct mallinfo2 mi = mallinfo2();
#ifdef USE_FLINT
    return mi.hblkhd + mi.uordblks + fz_arena_used() + fz_pool_bytes();   /* fz's arena and pool aren't the heap's */
#else
    return mi.hblkhd + mi.uordblks;
#endif
}

/* reserve between need and want bytes (need <= want); returns the amount granted */
static size_t mem_get(size_t want, size_t need)
{
    if (!mem_limit) return want;
    pthread_mutex_lock(&mem_mu);
    size_t got;
    for (;;) {
        size_t used = mem_live() + mem_reserved;
        size_t room = used < mem_limit ? mem_limit - used : 0;
#ifdef USE_FLINT
        if (room < want && fz_pool_bytes()) {        /* fz's pool gives back what's free in it first */
            fz_pool_trim();
            used = mem_live() + mem_reserved;
            room = used < mem_limit ? mem_limit - used : 0;
        }
#endif
        if (room >= need || mem_running == 0) {
            got = room < need ? need : room < want ? room : want;
            break;
        }
        pthread_cond_wait(&mem_cv, &mem_mu);
    }
    mem_reserved += got;
    mem_running++;
    pthread_mutex_unlock(&mem_mu);
    return got;
}

static void mem_put(size_t got)
{
    if (!mem_limit) return;
    pthread_mutex_lock(&mem_mu);
    mem_reserved -= got;
    mem_running--;
    pthread_cond_broadcast(&mem_cv);
    pthread_mutex_unlock(&mem_mu);
}

/* MemAvailable, or what's left under this process's cgroup limit if that's less */
static size_t mem_available(void)
{
    char line[512];
    size_t kb = 0, avail;
    FILE *fp = fopen("/proc/meminfo", "r");
    if (!fp) return 0;
    while (fgets(line, sizeof line, fp))
        if (sscanf(line, "MemAvailable: %zu", &kb) == 1) break;
    fclose(fp);
    avail = kb * 1024;

    fp = fopen("/proc/self/cgroup", "r");
    if (fp && fgets(line, sizeof line, fp) && !strncmp(line, "0::", 3)) {
        line[strcspn(line, "\n")] = 0;
        char path[700];
        size_t max = 0, cur = 0;
        snprintf(path, sizeof path, "/sys/fs/cgroup%s/memory.max", line + 3);
        FILE *g = fopen(path, "r");
        if (g && fscanf(g, "%zu", &max) == 1) {
            snprintf(path, sizeof path, "/sys/fs/cgroup%s/memory.current", line + 3);
            FILE *h = fopen(path, "r");
            if (h && fscanf(h, "%zu", &cur) == 1 && max > cur && max - cur < avail) avail = max - cur;
            if (h) fclose(h);
        }
        if (g) fclose(g);
    }
    if (fp) fclose(fp);
    return avail;
}

/* cores we may run on, counting SMT siblings once (0 if sysfs won't say) */
static int physical_cores(void)
{
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) != 0) return 0;
    int c = 0;
    for (int i = 0; i < CPU_SETSIZE; i++) {
        if (!CPU_ISSET(i, &set)) continue;
        char path[96];
        int first = -1;
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", i);
        FILE *fp = fopen(path, "r");
        if (!fp) return 0;
        if (fscanf(fp, "%d", &first) != 1) first = -1;
        fclose(fp);
        if (first < 0) return 0;
        c += first == i;                  /* the first sibling stands for the core */
    }
    return c;
}

/* threads worth starting for n when nobody said: under ~3e4 the team costs more than it
   saves, and the FFTs get nothing out of SMT siblings (5800X: 8 threads beat 16 at every
   n up to 1e8 and tie there) */
static int auto_threads(uint64_t n, int max)
{
    if (n < 30000) return 1;
    int p = physical_cores();
    if (p < 1 || p > max) p = max;
    if (n < 300000) return p < 4 ? p : 4;
    return n < 100000000 ? p : max;
}

/* ======================================================================
 * II.3  parallel multiplication, binary (GMP numbers; FLINT multiplies when it can)
 * ====================================================================== */

enum { MUL_FAST, MUL_LEAN };

/* peak of one product in bytes per output byte, output included (measured, 16 threads) */
static double mul_factor(int sq, int how)
{
#ifdef USE_FLINT
    return how == MUL_FAST ? (sq ? 6.2 : 9.6) : (sq ? 3.7 : 6.2);   /* fft_small : old FFT */
#else
    return how == MUL_FAST ? (sq ? 6.1 : 10.0) : (sq ? 2.9 : 4.2);  /* Toom tasks : mpz_mul */
#endif
}

/* read-only view of limbs [lo, lo+len) of p[0..n) */
static void piece(mpz_ptr v, const mp_limb_t *p, mp_size_t n, mp_size_t lo, mp_size_t len)
{
    if (lo >= n) len = 0;
    else {
        p += lo;
        if (len > n - lo) len = n - lo;
    }
    while (len > 0 && p[len - 1] == 0) len--;
    mpz_roinit_n(v, p, len);
}

/* rp[off..rn) += |x| */
static void add_at(mp_limb_t *rp, mp_size_t rn, mp_size_t off, mpz_srcptr x)
{
    mp_size_t xn = mpz_size(x);
    if (xn == 0) return;
    mp_limb_t cy = mpn_add_n(rp + off, rp + off, mpz_limbs_read(x), xn);
    for (mp_size_t i = off + xn; cy && i < rn; i++)
        cy = (++rp[i] == 0);
}

static void pmul_run(mpz_ptr r, mpz_srcptr a, mpz_srcptr b, int par, int how);

#ifndef USE_FLINT
/* a much longer than b: cut a into pieces, multiply each by b on its own thread */
static void pmul_chunked(mpz_ptr r, mpz_srcptr a, mpz_srcptr b, int par)
{
    mp_size_t an = mpz_size(a), bn = mpz_size(b);
    mp_size_t minp = bn > pmul_min ? bn : pmul_min;
    int c = par;
    if (an / minp < c) c = (int)(an / minp);
    if (c < 2) { mpz_mul(r, a, b); return; }

    mp_size_t s = (an + c - 1) / c;
    int sub = par / c;
    mpz_t *V = malloc(c * sizeof *V), *P = malloc(c * sizeof *P);
    const mp_limb_t *ap = mpz_limbs_read(a);
    for (int i = 0; i < c; i++) {
        piece(V[i], ap, an, (mp_size_t)i * s, s);
        mpz_init(P[i]);
#pragma omp task firstprivate(i)
        pmul_run(P[i], V[i], b, sub, MUL_FAST);
    }
#pragma omp taskwait

    mp_size_t rn = an + bn;
    mp_limb_t *rp = mpz_limbs_write(r, rn);
    memset(rp, 0, rn * sizeof *rp);
    for (int i = 0; i < c; i++) {
        add_at(rp, rn, (mp_size_t)i * s, P[i]);
        mpz_clear(P[i]);
    }
    mpz_limbs_finish(r, rn);
    free(V);
    free(P);
}

/* x(t) = x0 + x1 t + x2 t^2  ->  x(1), x(-1), x(-2) */
static void toom3_eval(mpz_ptr p1, mpz_ptr m1, mpz_ptr m2, mpz_srcptr x0, mpz_srcptr x1, mpz_srcptr x2)
{
    mpz_add(p1, x0, x2);
    mpz_sub(m1, p1, x1);
    mpz_add(p1, p1, x1);
    mpz_add(m2, m1, x2);
    mpz_mul_2exp(m2, m2, 1);
    mpz_sub(m2, m2, x0);
}

/* balanced product (an >= bn > an/2), 5 half-size products in parallel; a == b squares */
static void pmul_toom3(mpz_ptr r, mpz_srcptr a, mpz_srcptr b, int par)
{
    int sq = (a == b);
    mp_size_t an = mpz_size(a), bn = mpz_size(b), k = (an + 2) / 3;
    const mp_limb_t *ap = mpz_limbs_read(a), *bp = mpz_limbs_read(b);

    mpz_t a0, a1, a2, b0, b1, b2;
    piece(a0, ap, an, 0, k); piece(a1, ap, an, k, k); piece(a2, ap, an, 2 * k, k);
    piece(b0, bp, bn, 0, k); piece(b1, bp, bn, k, k); piece(b2, bp, bn, 2 * k, k);

    mpz_t ap1, am1, am2, bp1, bm1, bm2, w0, w1, wm1, wm2, winf;
    mpz_inits(ap1, am1, am2, bp1, bm1, bm2, w0, w1, wm1, wm2, winf, NULL);
    toom3_eval(ap1, am1, am2, a0, a1, a2);
    if (!sq) toom3_eval(bp1, bm1, bm2, b0, b1, b2);
    mpz_srcptr B0 = sq ? a0 : b0, BP1 = sq ? ap1 : bp1, BM1 = sq ? am1 : bm1,
               BM2 = sq ? am2 : bm2, B2 = sq ? a2 : b2;

    int sub = par / 5 > 0 ? par / 5 : 1;
#pragma omp task default(shared)
    pmul_run(w0, a0, B0, sub, MUL_FAST);
#pragma omp task default(shared)
    pmul_run(w1, ap1, BP1, sub, MUL_FAST);
#pragma omp task default(shared)
    pmul_run(wm1, am1, BM1, sub, MUL_FAST);
#pragma omp task default(shared)
    pmul_run(wm2, am2, BM2, sub, MUL_FAST);
    pmul_run(winf, a2, B2, sub, MUL_FAST);
#pragma omp taskwait

    /* interpolation (Bodrato's sequence) */
    mpz_sub(wm2, wm2, w1);  mpz_divexact_ui(wm2, wm2, 3);   /* r3 = (W(-2) - W(1)) / 3 */
    mpz_sub(w1, w1, wm1);   mpz_divexact_ui(w1, w1, 2);     /* r1 = (W(1) - W(-1)) / 2 */
    mpz_sub(wm1, wm1, w0);                                  /* r2 = W(-1) - W(0)       */
    mpz_sub(wm2, wm1, wm2); mpz_divexact_ui(wm2, wm2, 2);
    mpz_addmul_ui(wm2, winf, 2);                            /* r3 = (r2 - r3)/2 + 2 W(inf) */
    mpz_add(wm1, wm1, w1);  mpz_sub(wm1, wm1, winf);        /* r2 = r2 + r1 - W(inf)   */
    mpz_sub(w1, w1, wm2);                                   /* r1 = r1 - r3            */

    mp_size_t rn = an + bn;
    mp_limb_t *rp = mpz_limbs_write(r, rn);
    memset(rp, 0, rn * sizeof *rp);
    add_at(rp, rn, 0, w0);
    add_at(rp, rn, k, w1);
    add_at(rp, rn, 2 * k, wm1);
    add_at(rp, rn, 3 * k, wm2);
    add_at(rp, rn, 4 * k, winf);
    mpz_limbs_finish(r, rn);

    mpz_clears(ap1, am1, am2, bp1, bm1, bm2, w0, w1, wm1, wm2, winf, NULL);
}
#endif

#ifdef USE_FLINT
static mp_size_t flint_min = 256;       /* limbs; below this GMP is just as good */

/* FLINT's FFT keeps a per-thread scratch buffer the size of the biggest product that
   thread ever did, forever: with 16 threads that grew to ~40x y at n = 1e8. Hand big
   ones back after use (a fresh mmap costs little next to an FFT that size). */
static void flint_trim(void)
{
    mpn_ctx_struct *R = get_default_mpn_ctx();
    if (R->buffer_alloc > (1UL << 24)) {
        flint_aligned_free(R->buffer);
        R->buffer = NULL;
        R->buffer_alloc = 0;
    }
}

/* it also keeps twiddle tables for the deepest FFT the thread ever ran (~3 GB after a
   2^27-limb square), never freed. The chain wants its own, but the product trees leave
   them in every thread that did one of their big products (~12 GB at n = 1e10), so the
   trees drop theirs past depth 20 (4 MB a prime). Rebuilding them costs a few percent
   of the product that needs them. */
static void flint_trim_twiddles(void)
{
    mpn_ctx_struct *R = get_default_mpn_ctx();
    const unsigned keep = 20;
    for (int i = 0; i < MPN_CTX_NCRTS; i++) {
        sd_fft_ctx_struct *Q = &R->ffts[i];
        unsigned k = Q->w2tab_depth;
        if (k <= keep) continue;
        while (k > keep) {
            k--;
            flint_aligned_free(Q->w2tab[k]);
            Q->w2tab[k] = NULL;
        }
        Q->w2tab_depth = keep;
    }
}

/* r = |a| * |b| (an >= bn), par threads: fft_small, or FLINT's older Schönhage-Strassen
   FFT which is ~1.5x slower but needs ~60% of the memory */
static void pmul_flint(mpz_ptr r, mpz_srcptr a, mpz_srcptr b, int par, int how)
{
    mp_size_t an = mpz_size(a), bn = mpz_size(b), rn = an + bn;
    const mp_limb_t *ap = mpz_limbs_read(a), *bp = mpz_limbs_read(b);
    mp_limb_t *rp = mpz_limbs_write(r, rn);
    _flint_set_num_workers(par > 1 ? par - 1 : 0);   /* per calling thread */
    if (how == MUL_LEAN && bn >= 4096) flint_mpn_mul_fft_main(rp, ap, an, bp, bn);
    else if (ap == bp && an == bn) flint_mpn_sqr(rp, ap, an);
    else flint_mpn_mul(rp, ap, an, bp, bn);
    _flint_set_num_workers(0);
    flint_trim();
    mpz_limbs_finish(r, rn);
}
#endif

/* r = a * b using up to `par` threads, outside the memory budget (the caller took care of
   it). r may alias a and/or b. */
static void pmul_run(mpz_ptr r, mpz_srcptr a, mpz_srcptr b, int par, int how)
{
    if (nthreads < 2) par = 1;
    int sq = (a == b);
    if (mpz_size(a) < mpz_size(b)) { mpz_srcptr t = a; a = b; b = t; }
    mp_size_t an = mpz_size(a), bn = mpz_size(b);
#ifdef USE_FLINT
    (void)sq;
    (void)an;
    if (bn < flint_min) {
        mpz_mul(r, a, b);
        return;
    }
    mpz_t t;
    mpz_init(t);
    pmul_flint(t, a, b, par, how);
    if ((mpz_sgn(a) < 0) != (mpz_sgn(b) < 0)) mpz_neg(t, t);
    mpz_swap(r, t);
    mpz_clear(t);
#else
    int chunk = an > 2 * bn;
    if (how == MUL_LEAN || par < 2 || an < 2 * pmul_min || (!chunk && bn < pmul_min)) {
        mpz_mul(r, a, b);
        return;
    }
    if (omp_get_level() == 0) {   /* not omp_in_parallel(): a 1-thread team would recurse forever */
#pragma omp parallel num_threads(nthreads)
#pragma omp single
        pmul_run(r, a, b, par, how);
        return;
    }

    int neg = (mpz_sgn(a) < 0) != (mpz_sgn(b) < 0);
    mpz_t av, bv, t;
    mpz_roinit_n(av, mpz_limbs_read(a), an);
    mpz_roinit_n(bv, mpz_limbs_read(b), bn);
    mpz_init(t);
    if (chunk) pmul_chunked(t, av, bv, par);
    else pmul_toom3(t, av, sq ? av : bv, par);
    if (neg) mpz_neg(t, t);
    mpz_swap(r, t);
    mpz_clear(t);
#endif
}

/* r = a * b for a much longer than b, s limbs of a at a time from the top down, so r can be
   a itself: then the only extra memory is b's size plus one piece's product */
static void pmul_pieces(mpz_ptr r, mpz_srcptr a, mpz_srcptr b, mp_size_t s, int par, int how)
{
    int neg = (mpz_sgn(a) < 0) != (mpz_sgn(b) < 0);
    mp_size_t an = mpz_size(a), bn = mpz_size(b), rn = an + bn;
    mpz_t out, P, V, bv;
    mpz_init(out);
    mpz_init(P);
    mpz_ptr d = r == b ? out : r;             /* b has to last until the final piece */
    mp_limb_t *rp;
    const mp_limb_t *ap;
    if (d == a) {
        rp = mpz_limbs_modify(d, rn);
        ap = rp;
    } else {
        rp = mpz_limbs_write(d, rn);
        ap = mpz_limbs_read(a);
    }
    mpz_roinit_n(bv, mpz_limbs_read(b), bn);
    mp_size_t c = (an + s - 1) / s;
    for (mp_size_t i = c - 1; i >= 0; i--) {
        mp_size_t lo = i * s, len = an - lo < s ? an - lo : s;
        piece(V, ap, an, lo, len);
        pmul_run(P, V, bv, par, how);
        mp_size_t pn = mpz_size(P), k = pn < len ? pn : len;
        const mp_limb_t *pp = mpz_limbs_read(P);
        if (i == c - 1) {                     /* the top piece sets everything above lo */
            memcpy(rp + lo, pp, pn * sizeof *rp);
            memset(rp + lo + pn, 0, (rn - lo - pn) * sizeof *rp);
        } else {                              /* the rest overwrite their own (used up) piece of a */
            memcpy(rp + lo, pp, k * sizeof *rp);
            memset(rp + lo + k, 0, (len - k) * sizeof *rp);
            if (pn > len) {
                mpz_t h;
                mpz_roinit_n(h, pp + len, pn - len);
                add_at(rp, rn, lo + len, h);
            }
        }
    }
    mpz_limbs_finish(d, rn);
    if (neg) mpz_neg(d, d);
    if (d == out) mpz_swap(r, out);
    mpz_clear(out);
    mpz_clear(P);
}

/* r = a * b using up to `par` threads, within the memory budget. r may alias a and/or b. */
static void pmul(mpz_ptr r, mpz_srcptr a, mpz_srcptr b, int par)
{
    int sq = (a == b);
    if (mpz_size(a) < mpz_size(b)) { mpz_srcptr t = a; a = b; b = t; }
    mp_size_t an = mpz_size(a), bn = mpz_size(b);
    double o = (double)(an + bn) * sizeof(mp_limb_t);
    if (!mem_limit || o < mem_track_min || bn == 0) {
        pmul_run(r, a, b, par, MUL_FAST);
        return;
    }
    size_t fast = (size_t)(o * mul_factor(sq, MUL_FAST));
    if (an <= 2 * bn) {
        size_t got = mem_get(fast, (size_t)(o * mul_factor(sq, MUL_LEAN)));
        pmul_run(r, a, b, par, got >= fast ? MUL_FAST : MUL_LEAN);
        mem_put(got);
        return;
    }
    /* lopsided: pieces of a against all of b, as big as the budget allows */
    size_t extra = (size_t)(r == a ? bn : an + bn) * sizeof(mp_limb_t);
    size_t got = mem_get(fast, extra + (size_t)(2.0 * bn * sizeof(mp_limb_t) * mul_factor(0, MUL_LEAN)));
    if (got >= fast) pmul_run(r, a, b, par, MUL_FAST);
    else {
        double room = (double)(got - extra) / sizeof(mp_limb_t), s;
        int how = MUL_FAST;
        s = room / mul_factor(0, MUL_FAST) - bn;
        if (s < bn) {
            how = MUL_LEAN;
            s = room / mul_factor(0, MUL_LEAN) - bn;
        }
        if (s < bn) s = bn;
        pmul_pieces(r, a, b, s < an ? (mp_size_t)s : an, par, how);
    }
    mem_put(got);
}

/* ======================================================================
 * II.4  parallel division (Newton reciprocal + Barrett)
 * GMP's division is single threaded; these are built only from pmul.
 * ====================================================================== */

static mp_bitcnt_t recip_base = 1 << 22;   /* bits; below this GMP divides directly */

/* x ~= 2^K / F, off by at most a few units */
static void recip(mpz_ptr x, mpz_srcptr F, mp_bitcnt_t K, int par)
{
    mp_bitcnt_t s = mpz_sizeinbase(F, 2);
    if (K < s) { mpz_set_ui(x, 0); return; }
    mp_bitcnt_t p = K - s + 1;                  /* bits in the answer */
    if (p <= recip_base || p <= 512) {    /* (p/2 + 64 must actually shrink) */
        mpz_t t;
        mpz_init(t);
        mpz_setbit(t, K);
        mpz_tdiv_q(x, t, F);
        mpz_clear(t);
        return;
    }

    /* half-precision guess from a truncated F */
    mp_bitcnt_t h = p / 2 + 64, keep = h + 64;
    mp_bitcnt_t c = s > keep ? s - keep : 0, s2 = s - c;
    mpz_t Ft, x0, e;
    mpz_inits(Ft, x0, e, NULL);
    mpz_tdiv_q_2exp(Ft, F, c);
    recip(x0, Ft, s2 + h - 1, par);             /* x0 ~= 2^(s2+h-1) / Ft, h bits */
    mpz_clear(Ft);

    /* 2^K/F ~= x0 * 2^sh.  Newton: x = x0*2^sh + x0*2^sh * (2^K - F*x0*2^sh) / 2^K
     * with e = 2^(K-sh) - F*x0, the correction is x0 * e * 2^(2sh-K) */
    mp_bitcnt_t sh = p - h;
    pmul(e, F, x0, par);
    mpz_neg(e, e);
    {
        mpz_t pk;
        mpz_init(pk);
        mpz_setbit(pk, K - sh);
        mpz_add(e, e, pk);
        mpz_clear(pk);
    }
    /* only the top ~(p-h) bits of e matter */
    size_t eb = mpz_sizeinbase(e, 2);
    long d = (long)eb - (long)(p - h + 64);
    if (d < 0) d = 0;
    mpz_fdiv_q_2exp(e, e, d);
    pmul(e, x0, e, par);
    long ex = d + 2 * (long)sh - (long)K;
    if (ex >= 0) mpz_mul_2exp(e, e, ex);
    else mpz_fdiv_q_2exp(e, e, -ex);

    mpz_mul_2exp(x, x0, sh);
    mpz_add(x, x, e);
    mpz_clears(x0, e, NULL);
}

/* F without the low limbs that can't affect a p-bit reciprocal of it; *sh = bits dropped */
static void top_of(mpz_ptr v, mpz_srcptr F, mp_bitcnt_t p, mp_bitcnt_t *sh)
{
    mp_bitcnt_t s = mpz_sizeinbase(F, 2);
    mp_size_t cw = s > p + 128 ? (mp_size_t)((s - p - 128) / GMP_NUMB_BITS) : 0;
    mpz_roinit_n(v, mpz_limbs_read(F) + cw, mpz_size(F) - cw);
    *sh = (mp_bitcnt_t)cw * GMP_NUMB_BITS;
}

/* F_up = F^2, so 1/F = F / F_up: mu ~= F * mu_up / 2^K_up, one multiply instead of a Newton run */
static void derive_recip(mpz_ptr mu, mpz_srcptr mu_up, mp_bitcnt_t K_up, mpz_srcptr F, mp_bitcnt_t K, int par)
{
    mp_bitcnt_t p = K - mpz_sizeinbase(F, 2) + 1, cf;
    long c = (long)mpz_sizeinbase(mu_up, 2) - (long)(p + 64);
    if (c < 0) c = 0;
    mpz_t Fv;
    top_of(Fv, F, p, &cf);
    if (K_up < c + cf + K) fatal("reciprocal precision chain broken");
    mpz_tdiv_q_2exp(mu, mu_up, c);
    pmul(mu, mu, Fv, par);
    mpz_tdiv_q_2exp(mu, mu, K_up - c - cf - K);
}

/* ======================================================================
 * II.5  compute y = n! / 10^z: the sieve, the Q_k, numbers in radix 10^18, the checksum
 * ====================================================================== */

typedef struct { uint64_t *v; size_t n, cap; } vec64;

static inline void vpush(vec64 *a, uint64_t x)
{
    if (a->n == a->cap) {
        a->cap = a->cap ? 2 * a->cap : 4096;
        a->v = realloc(a->v, a->cap * sizeof *a->v);
        if (!a->v) fatal("out of memory");
    }
    a->v[a->n++] = x;
}

static uint64_t legendre(uint64_t n, uint64_t p)
{
    uint64_t e = 0;
    while (n) { n /= p; e += n; }
    return e;
}

static uint64_t isqrt64(uint64_t n)
{
    uint64_t r = (uint64_t)sqrtl((long double)n);
    while (r * r > n) r--;
    while ((r + 1) * (r + 1) <= n) r++;
    return r;
}

static void prod_tree_u64(mpz_ptr r, const uint64_t *v, size_t n)
{
    if (n <= 16) {
        mpz_set_ui(r, v[0]);
        for (size_t i = 1; i < n; i++) mpz_mul_ui(r, r, v[i]);
        return;
    }
    size_t h = n / 2;
    mpz_t t;
    mpz_init(t);
    prod_tree_u64(r, v, h);
    prod_tree_u64(t, v + h, n - h);
    mpz_mul(r, r, t);
    mpz_clear(t);
}

/* product of v[0..n); packs as many factors per limb as fit first. clobbers v. */
static void prod_u64(mpz_ptr r, uint64_t *v, size_t n)
{
    if (n == 0) { mpz_set_ui(r, 1); return; }
    size_t m = 0;
    uint64_t acc = 1;
    for (size_t i = 0; i < n; i++) {
        u128 t = (u128)acc * v[i];
        if (t >> 64) { v[m++] = acc; acc = v[i]; }
        else acc = (uint64_t)t;
    }
    v[m++] = acc;
    prod_tree_u64(r, v, m);
}

/* product of a[0..n), consumes the entries */
static void tree_mpz(mpz_ptr r, mpz_t *a, size_t n, int par)
{
    if (n == 1) { mpz_swap(r, a[0]); return; }
    size_t h = n / 2;
    int sub = par / 2 > 0 ? par / 2 : 1;
    mpz_t L, R;
    mpz_init(L);
    mpz_init(R);
    if (n >= 8) {
#pragma omp task default(shared)
        tree_mpz(L, a, h, sub);
        tree_mpz(R, a + h, n - h, sub);
#pragma omp taskwait
    } else {
        tree_mpz(L, a, h, sub);
        tree_mpz(R, a + h, n - h, sub);
    }
    pmul(r, L, R, par);
#ifdef USE_FLINT
    flint_trim_twiddles();
#endif
    mpz_clear(L);
    mpz_clear(R);
}

#ifdef USE_FLINT
/* ----------------------------------------------------------------------
 * y in radix 10^18
 * FLINT multiplies numbers kept as limbs of 18 decimal digits about as fast as binary
 * ones (3 primes instead of 4), so y can be built straight in decimal and the .txt
 * needs no base conversion at all.
 * ---------------------------------------------------------------------- */

static radix_t DEC;                        /* 10^18 per limb */
#define DEC_B 1000000000000000000ULL

typedef struct { ulong *d; slong n; } dnum;   /* sum d[i] 10^(18 i), d[n-1] != 0 */

static void dn_free(dnum *a)
{
    free(a->d);
    a->d = NULL;
    a->n = 0;
}

/* which products go to fz_mul (part I) rather than radix_mul. fz runs the FFT's
   passes fused, on any number of threads; radix_mul runs one prime per thread. on a 5800X
   fz is 1.4-2.2x faster with 4 threads up to 2^17 limbs and from 2^20, up to ~3x with 8+,
   and about even with one (better past 2^21), its fresh pages costing what it saves. with
   its pool on (the Q_k: thousands of products, mostly small, one thread each) it's ~1.5x
   faster than radix_mul at every size from 320 limbs up, and past dec_mul_bc from ~300. */
static int fz_on = 1;                      /* --no-fz: radix_mul for everything */
static int arena_on = 1;                   /* --no-arena: fresh pages for every fz transform */
static int lop_force = 0;                  /* --no-lop -1, --lop-test 1: lopsided by pieces whenever it can */
static int fz_pooled;                      /* fz's buffer pool is on */
static int dec_fz(slong an, slong bn, int par)
{
    slong zn = an + bn;
    if (!fz_on || bn < 80 || !fz_ok((ulong)bn)) return 0;
    if (fz_pooled) return 1;
    if (zn < 4096 || bn < 1000) return 0;
    return par >= 8 || zn >= ((slong)1 << 21) || (par >= 4 && (zn < ((slong)1 << 17) || zn >= ((slong)1 << 20)));
}

/* peak of an an x bn radix product (an >= bn) on top of its inputs, output included:
   fz takes one transform of the next power of two up (all three primes) for a square, two
   otherwise, and the twiddles it hasn't got yet; fft_small (primes + threads) transforms
   one prime each */
static size_t dec_bytes_sq(slong an, slong bn, int par, int sq)
{
    size_t o = (size_t)(an + bn) * sizeof(ulong);
    if (dec_fz(an, bn, par)) return o + fz_bytes((ulong)an, (ulong)bn, sq);
    if (bn < 80) return o;
    int np = bn < ((slong)1 << 29) ? 3 : 4;
    int nt = bn < 1500 ? 1 : par < np ? par : np;
    ulong depth = n_clog2(n_round_up(an + bn - 1, 256));
    if (depth < 8) depth = 8;
    return o + (size_t)(np + nt) * ((size_t)1 << depth) * sizeof(double);
}

static size_t dec_bytes(slong an, slong bn, int par) { return dec_bytes_sq(an, bn, par, 0); }

static ulong *dec_alloc(slong n)
{
    ulong *p = malloc((size_t)(n ? n : 1) * sizeof *p);
    if (!p) fatal("out of memory");
    return p;
}

/* x / 10^18 for x < 2^128, the remainder to *r: the top limb's share by the compiler's
   multiply-by-inverse, the rest by Moller-Granlund's 2/1 division by 10^18 shifted up to
   the top bit. (FLINT's udiv_qrnnd is plain C in builds without FLINT_WANT_ASSEMBLY, two
   hardware divisions: this takes about half the time) */
#define DEC_BN (DEC_B << 4)
#define DEC_BNINV UWORD(0x2725dd1d243aba0e)   /* n_preinvert_limb(DEC_BN) */
static inline u128 dec_divrem(u128 x, ulong *r)
{
    ulong h = (ulong)(x >> 64), l = (ulong)x, qh = h / DEC_B;
    h -= qh * DEC_B;
    ulong nh = h << 4 | l >> 60, nl = l << 4;
    u128 q = (u128)DEC_BNINV * nh + ((u128)nh << 64 | nl);
    ulong q1 = (ulong)(q >> 64) + 1, q0 = (ulong)q, s = nl - q1 * DEC_BN;
    ulong m = -(ulong)(s > q0);
    q1 += m;
    s += m & DEC_BN;
    if (FLINT_UNLIKELY(s >= DEC_BN)) {
        q1++;
        s -= DEC_BN;
    }
    *r = s >> 4;
    return (u128)qh << 64 | q1;
}

/* p[0, an + bn) = a * b a column at a time, each column's sum in 128 bits and then split
   at 10^18: one division per output limb where radix_mul_1 and FLINT's classical product
   take one per limb product. for an >= bn, bn <= 300 (a column, under bn 10^36 plus the
   carry, then stays under 2^128). 2-4x radix_mul up to ~100 limbs here; the segment
   products are full of those */
static void dec_mul_bc(ulong *p, const ulong *a, slong an, const ulong *b, slong bn)
{
    ulong br[300];
    for (slong j = 0; j < bn; j++) br[j] = b[bn - 1 - j];   /* column k: a[i] br[bn - 1 - k + i] */
    u128 cy = 0;
    for (slong k = 0; k < an + bn - 1; k++) {
        slong i0 = k - bn + 1 > 0 ? k - bn + 1 : 0, m = (k < an - 1 ? k : an - 1) - i0 + 1, i = 0;
        const ulong *x = a + i0, *y = br + bn - 1 - k + i0;
        u128 s0 = cy, s1 = 0, s2 = 0, s3 = 0;   /* four chains: the adds then keep up with mulx */
        for (; i + 3 < m; i += 4) {
            s0 += (u128)x[i] * y[i];
            s1 += (u128)x[i + 1] * y[i + 1];
            s2 += (u128)x[i + 2] * y[i + 2];
            s3 += (u128)x[i + 3] * y[i + 3];
        }
        for (; i < m; i++) s0 += (u128)x[i] * y[i];
        cy = dec_divrem(s0 + s1 + s2 + s3, &p[k]);
    }
    p[an + bn - 1] = (ulong)cy;
}

/* where dec_mul_bc beats radix_mul (an >= bn): FLINT goes classical below 80 limbs and
   to its FFT above, which wins from ~150 x 150 or ~80 limbs lopsided */
static int dec_bc(slong an, slong bn) { return bn < 80 || an + bn < 320; }

/* p[0..n) = a * b, a longer; up to par threads */
static void dec_mul_n(ulong *p, const ulong *a, slong an, const ulong *b, slong bn, int par)
{
    if (an < bn) { const ulong *t = a; a = b; b = t; slong s = an; an = bn; bn = s; }
    if (dec_bc(an, bn)) {
        dec_mul_bc(p, a, an, b, bn);
        return;
    }
    if (dec_fz(an, bn, par)) {
        fz_mul(p, a, (ulong)an, b, (ulong)bn, par);
        return;
    }
    _flint_set_num_workers(par > 1 ? par - 1 : 0);
    radix_mul(p, a, an, b, bn, DEC);
    _flint_set_num_workers(0);
    flint_trim();
}

/* r = a * b outside the budget; r may alias a and/or b */
static void dec_run(dnum *r, const dnum *a, const dnum *b, int par)
{
    slong rn = a->n + b->n;
    ulong *p = dec_alloc(rn), *old = r->d;
    dec_mul_n(p, a->d, a->n, b->d, b->n, par);
    r->d = p;
    r->n = rn - (p[rn - 1] == 0);
    free(old);
}

/* r = a^2 from m pieces of a, one piece product at a time into a fresh accumulator:
   for when the whole square's FFT doesn't fit. r may be a. */
static void dec_sqr_split(dnum *r, const dnum *a, int m, int par)
{
    slong an = a->n, s = (an + m - 1) / m, rn = 2 * an;
    ulong *acc = calloc(rn, sizeof *acc), *P = dec_alloc(2 * s + 1);
    if (!acc) fatal("out of memory");
    const ulong *ap = a->d;
    for (slong i = 0; i * s < an; i++) {
        slong li = an - i * s < s ? an - i * s : s;
        for (slong j = i; j * s < an; j++) {
            slong lj = an - j * s < s ? an - j * s : s, pn = li + lj;
            dec_mul_n(P, ap + j * s, lj, ap + i * s, li, par);
            if (j > i) {                       /* the cross terms come twice */
                P[pn] = radix_add(P, P, pn, P, pn, DEC);
                pn++;
            }
            while (pn > 1 && P[pn - 1] == 0) pn--;
            slong off = (i + j) * s;
            if (radix_add(acc + off, acc + off, rn - off, P, pn, DEC)) fatal("dec_sqr_split carry");
        }
    }
    free(P);
    free(r->d);
    r->d = acc;
    r->n = rn - (acc[rn - 1] == 0);
}

/* r = a * b for a longer than b, s limbs of a at a time from the top down, in place when
   r is a: the extra memory is then b's length plus one piece's product. L: through fz at
   2^L points, b's transform made once */
static int lop_np, lop_L;      /* --prof: the last pieces by fz_pre */
static void dec_mul_pieces(dnum *r, dnum *a, const dnum *b, slong s, int par, int L)
{
    slong an = a->n, bn = b->n, rn = an + bn;
    if (L) { lop_np = (int)((an + s - 1) / s); lop_L = L; }
    fz_pre FP = { .B = NULL };
    if (L) fz_pre_init(&FP, b->d, (ulong)bn, (ulong)L, (ulong)(s + bn - 1), par);
    ulong *rp, *P = dec_alloc(s + bn);
    const ulong *ap;
    if (r == a) {
        rp = realloc(a->d, (size_t)rn * sizeof *rp);
        if (!rp) fatal("out of memory");
        a->d = rp;
        ap = rp;
    } else {
        rp = dec_alloc(rn);
        ap = a->d;
    }
    slong c = (an + s - 1) / s;
    for (slong i = c - 1; i >= 0; i--) {
        slong lo = i * s, len = an - lo < s ? an - lo : s;
        if (FP.B && fz_pre_fits(&FP, (ulong)len)) fz_mul_pre(P, ap + lo, (ulong)len, &FP, par);
        else dec_mul_n(P, ap + lo, len, b->d, bn, par);
        if (i == c - 1) {                      /* the top piece sets everything above lo */
            memcpy(rp + lo, P, (size_t)(len + bn) * sizeof *rp);
        } else {                               /* the rest overwrite their own (used up) piece */
            memcpy(rp + lo, P, (size_t)len * sizeof *rp);
            if (radix_add(rp + lo + len, rp + lo + len, rn - lo - len, P + len, bn, DEC))
                fatal("dec_mul_pieces carry");
        }
    }
    fz_pre_clear(&FP);
    free(P);
    if (r != a) free(r->d);
    r->d = rp;
    r->n = rn - (rp[rn - 1] == 0);
}

/* the memory a split square takes: accumulator, piece product, piece FFT */
static size_t dec_split_bytes(slong an, int m, int par)
{
    slong s = (an + m - 1) / m;
    return (size_t)(2 * an + 1) * sizeof(ulong) + dec_bytes(s, s, par);
}

/* fz's time for np pieces of sp limbs against one b of bn through 2^L transforms, in
   limbs of a square's output (~11 ns each here, a bit less at small L): each piece's
   whole product, and b's transform. one fz_mul of a lopsided product is ~1.55 per limb:
   b's transform at the full size and the rows twice (measured, 2^27 and 2^28) */
static double lop_cost(slong np, slong sp, slong bn, int L)
{
    return (double)np * (double)(sp + bn) + 0.4 * (double)((slong)1 << L);
}

/* a x b (an >= 2 bn) by pieces of a against b's transform made once, if that's cheaper
   than one fz_mul: returns L (else 0) and the piece length, the pieces as even as can be */
static int lop_plan(slong an, slong bn, int par, slong *sp)
{
    if (!fz_on || an < 2 * bn || !dec_fz(an, bn, par)) return 0;
    double best = lop_force > 0 ? 1e300 : 1.55 * (double)(an + bn);
    int bl = 0, Ld = (int)fz_depth((ulong)(an + bn - 1));
    for (int L = (int)fz_depth((ulong)(2 * bn)); L < Ld; L++) {
        slong smax = ((slong)1 << L) - bn + 1;
        if (smax < bn) continue;
        slong np = (an + smax - 1) / smax, s = (an + np - 1) / np;
        /* the shortest piece (the top one) must still fill over half the transform */
        if (np < 2 || 2 * (s - np - 2 + bn) <= ((slong)1 << L) || !dec_fz(s, bn, par)) continue;
        double c = lop_force > 0 ? 1 / (double)np : lop_cost(np, s, bn, L);   /* test: the most pieces */
        if (c < best) {
            best = c;
            bl = L;
            *sp = s;
        }
    }
    return bl;
}

/* r = a * b using up to par threads, within the memory budget. r may alias a and/or b. */
static void dec_mul(dnum *r, dnum *a, dnum *b, int par)
{
    if (a->n < b->n) { dnum *t = a; a = b; b = t; }
    slong an = a->n, bn = b->n, sp = 0;
    int L = a != b && lop_force >= 0 ? lop_plan(an, bn, par, &sp) : 0;
    if (!mem_limit || (double)(an + bn) * sizeof(ulong) < mem_track_min) {
        if (L) dec_mul_pieces(r, a, b, sp, par, L);
        else dec_run(r, a, b, par);
        return;
    }
    size_t fast = dec_bytes_sq(an, bn, par, a == b);
    if (a == b) {
        const int M = 8;
        size_t got = mem_get(fast, dec_split_bytes(an, M, par));
        if (got >= fast) dec_run(r, a, a, par);
        else {
            int m = 2;
            while (m < M && dec_split_bytes(an, m, par) > got) m++;
            dec_sqr_split(r, a, m, par);
        }
        mem_put(got);
        return;
    }
    if (an < 2 * bn) {
        size_t got = mem_get(fast, fast);
        dec_run(r, a, b, par);
        mem_put(got);
        return;
    }
    /* lopsided: pieces of a against all of b, each piece filling a power-of-two FFT. by
       lop_plan's pieces when there's room for them (less than for one product, and faster) */
    size_t extra = (size_t)(r == a ? bn : an + bn) * sizeof(ulong);
    size_t lop = L ? extra + (size_t)(sp + bn) * sizeof(ulong) + fz_bytes((ulong)sp, (ulong)bn, 0) : 0;
    size_t got = mem_get(L ? lop : fast, extra + 2 * dec_bytes(bn, bn, par));
    if (L && got >= lop) dec_mul_pieces(r, a, b, sp, par, L);
    else if (got >= fast) dec_run(r, a, b, par);
    else {
        slong s = bn;
        for (int d = 8; d < 62; d++) {
            slong t = ((slong)1 << d) - bn + 1;
            if (t < bn) continue;
            if (extra + dec_bytes(t, bn, par) > got) break;
            s = t;
            if (t >= an) break;
        }
        dec_mul_pieces(r, a, b, s < an ? s : an, par, 0);
    }
    mem_put(got);
}

/* d = v[0] ... v[n-1], each < 10^18, by halves on the stack: up to n limbs, returns how
   many. (a radix_mul_1 chain divides once per limb per factor: 5x slower at 32) */
static slong dec_prod_bc(ulong *d, const uint64_t *v, size_t n)
{
    if (n == 1) {
        d[0] = v[0];
        return 1;
    }
    if (n == 2) {
        d[1] = (ulong)dec_divrem((u128)v[0] * v[1], &d[0]);
        return 2 - (d[1] == 0);
    }
    size_t h = n / 2;
    ulong L[h], R[n - h];
    slong ln = dec_prod_bc(L, v, h), rn = dec_prod_bc(R, v + h, n - h);
    if (ln >= rn) dec_mul_bc(d, L, ln, R, rn);
    else dec_mul_bc(d, R, rn, L, ln);
    return ln + rn - (d[ln + rn - 1] == 0);
}

/* product of v[0..n), each < 10^18, n >= 1 */
static void dec_tree_u64(dnum *r, const uint64_t *v, size_t n)
{
    if (n <= 64) {
        r->d = dec_alloc((slong)n);
        r->n = dec_prod_bc(r->d, v, n);
        return;
    }
    size_t h = n / 2;
    dnum L = { 0 }, R = { 0 };
    dec_tree_u64(&L, v, h);
    dec_tree_u64(&R, v + h, n - h);
    dec_run(r, &L, &R, 1);
    dn_free(&L);
    dn_free(&R);
}

/* product of v[0..n); packs as many factors per limb as fit first. clobbers v. */
static void dec_prod_u64(dnum *r, uint64_t *v, size_t n)
{
    if (n == 0) {
        r->d = dec_alloc(1);
        r->d[0] = 1;
        r->n = 1;
        return;
    }
    size_t m = 0;
    uint64_t acc = 1;
    for (size_t i = 0; i < n; i++) {
        u128 t = (u128)acc * v[i];
        if (t >= DEC_B) { v[m++] = acc; acc = v[i]; }
        else acc = (uint64_t)t;
    }
    v[m++] = acc;
    dec_tree_u64(r, v, m);
}

/* the Q_k's trees over the segments' products, run without anyone waiting: a product is
   a task started by whichever factor finishes second. (a recursive tree whose nodes wait
   for their halves parks threads: libgomp's taskwait runs nothing but the waiter's own
   children, so at 1e9 its 16 threads did ~40% of what they could.) the halves split the
   limbs evenly, not the entries: segments' products range over 100x (the top Q_0 ones are
   the biggest), and splitting by count makes lopsided products and a long critical path.
   a subtree under DEC_TREE_ONE limbs multiplies on one thread (many of them run at once);
   the products above get all the threads, fz and FLINT sharing them out among the idle */
#define DEC_TREE_ONE ((slong)1 << 18)
typedef struct qnode {
    dnum v;                    /* the product, once done */
    struct qnode *up, *l, *r;  /* l, r NULL: a leaf */
    int left;                  /* factors still to come */
    slong tot;                 /* limbs in its leaves */
} qnode;

static void qn_done(qnode *x);
static void qn_run(qnode *x)
{
    dec_mul(&x->v, &x->l->v, &x->r->v, x->tot < DEC_TREE_ONE ? 1 : nthreads);
    flint_trim_twiddles();
    dn_free(&x->l->v);
    dn_free(&x->r->v);
    qn_done(x);
}

static void qn_done(qnode *x)
{
    qnode *u = x->up;
    if (u && __atomic_sub_fetch(&u->left, 1, __ATOMIC_ACQ_REL) == 0) {
#pragma omp task firstprivate(u)
        qn_run(u);
    }
}

/* the tree over a[0..n) (taking the entries over) from t[*used], 2n - 1 nodes; its root */
static qnode *qn_build(qnode *t, size_t *used, dnum *a, size_t n, qnode *up)
{
    qnode *x = &t[(*used)++];
    x->up = up;
    x->left = 2;
    x->l = x->r = NULL;
    if (n == 1) {
        x->v = a[0];
        x->tot = a[0].n;
        a[0].d = NULL;
        a[0].n = 0;
        return x;
    }
    slong tot = 0, acc = 0;
    for (size_t i = 0; i < n; i++) tot += a[i].n;
    size_t h = 0;
    while (h < n - 1 && 2 * (acc + a[h].n) <= tot) acc += a[h++].n;
    if (h == 0) h = 1;
    else if (h < n - 1 && 2 * (acc + a[h].n) - tot < tot - 2 * acc) h++;   /* nearer the middle */
    x->v.d = NULL;
    x->v.n = 0;
    x->tot = tot;
    x->l = qn_build(t, used, a, h, x);
    x->r = qn_build(t, used, a + h, n - h, x);
    return x;
}

#endif

typedef struct { uint8_t *flags; vec64 v[64], w; } sieve_scratch;

typedef struct {
    uint64_t n, sq, nseg;
    const uint32_t *bp;
    size_t nb;
    int K;
    mpz_t *prod;               /* prod[k * nseg + s], binary, or NULL */
#ifdef USE_FLINT
    dnum *dprod;               /* the same in radix 10^18, or NULL */
#endif
    sieve_scratch *scr;        /* one per thread */
} sieve_job;

static void sieve_segment(const sieve_job *J, uint64_t s)
{
    sieve_scratch *sc = &J->scr[omp_get_thread_num()];
    if (!sc->flags) sc->flags = malloc(SIEVE_SPAN / 2 + 1);

    uint64_t lo = s * SIEVE_SPAN, hi = lo + SIEVE_SPAN;
    if (hi > J->n + 1) hi = J->n + 1;
    uint64_t o0 = lo + 1;                       /* flags[j] <-> o0 + 2j */
    size_t cnt = hi > o0 ? (hi - o0 + 1) / 2 : 0;
    uint8_t *f = sc->flags;
    memset(f, 0, cnt);

    for (size_t i = 0; i < J->nb; i++) {
        uint64_t p = J->bp[i], m = p * p;
        if (m >= hi) break;
        if (m < o0) {
            m = (o0 + p - 1) / p * p;
            if (!(m & 1)) m += p;
        }
        for (uint64_t j = (m - o0) / 2; j < cnt; j += p) f[j] = 1;
    }

    for (int k = 0; k < J->K; k++) sc->v[k].n = 0;
    for (size_t j = 0; j < cnt; j++) {
        if (f[j]) continue;
        uint64_t p = o0 + 2 * j;
        if (p < 3 || p == 5) continue;
        uint64_t e = p > J->sq ? J->n / p : legendre(J->n, p);
        for (int k = 0; e; k++, e >>= 1)
            if (e & 1) vpush(&sc->v[k], p);
    }
    for (int k = 0; k < J->K; k++) {
        vec64 *v = &sc->v[k];
#ifdef USE_FLINT
        if (J->dprod) {                     /* both clobber the list */
            vec64 *u = v;
            if (J->prod) {
                sc->w.n = 0;
                for (size_t i = 0; i < v->n; i++) vpush(&sc->w, v->v[i]);
                u = &sc->w;
            }
            dec_prod_u64(&J->dprod[k * J->nseg + s], u->v, u->n);
        }
#endif
        if (J->prod) prod_u64(J->prod[k * J->nseg + s], v->v, v->n);
    }
}

/* the Q_k: n! = 2^v2 * 5^z * prod_k Q_k^(2^k) */
typedef struct {
    int K;
    mpz_t *Q;                  /* binary, or NULL */
#ifdef USE_FLINT
    dnum *D;                   /* radix 10^18 (64 entries, see chain_dec), or NULL */
#endif
} qset;

static int q_only;            /* --q-only: time the sieve and the Q_k, then stop */
static int prof;              /* --prof: time every step */
#ifdef USE_FLINT
/* --prof: the fused FFT's phases since the last call (thread-seconds when products overlap) */
static void prof_fz(const char *what)
{
    static double last[8];
    if (!prof) return;
    fprintf(stderr, "      (fz in %s: fwd cols %.2f, rows %.2f, inv cols %.2f, crt %.2f, alloc+touch %.2f, free %.2f)\n",
            what, fz_tm[0] - last[0], fz_tm[1] - last[1], fz_tm[2] - last[2], fz_tm[3] - last[3],
            fz_tm[5] - last[5], fz_tm[4] - last[4]);
    memcpy(last, fz_tm, sizeof last);
}
#endif

/* must run inside a parallel region */
static void compute_Q(qset *S, uint64_t n, int bin, int dec)
{
    double tq = now();
    S->K = 0;
    S->Q = NULL;
#ifdef USE_FLINT
    S->D = dec ? calloc(64, sizeof *S->D) : NULL;
#else
    (void)dec;
#endif
    if (n < 3) return;

    uint64_t sq = isqrt64(n);
    uint8_t *comp = calloc(sq + 1, 1);
    uint32_t *bp = malloc((sq / 2 + 2) * sizeof *bp);
    size_t nb = 0;
    for (uint64_t i = 3; i <= sq; i += 2) {
        if (comp[i]) continue;
        bp[nb++] = (uint32_t)i;
        for (uint64_t j = i * i; j <= sq; j += 2 * i) comp[j] = 1;
    }
    free(comp);

    sieve_job J = { .n = n, .sq = sq, .nseg = n / SIEVE_SPAN + 1, .bp = bp, .nb = nb,
                    .K = 64 - __builtin_clzll(legendre(n, 3)) };
    size_t np = (size_t)J.K * J.nseg;
    J.scr = calloc(nthreads, sizeof *J.scr);
    if (bin) {
        J.prod = malloc(np * sizeof *J.prod);
        for (size_t i = 0; i < np; i++) mpz_init(J.prod[i]);
    }
#ifdef USE_FLINT
    if (dec) J.dprod = calloc(np, sizeof *J.dprod);
    fz_pool(1);                /* (thousands of products, mostly small: fz's pool, see dec_fz) */
    fz_pooled = 1;
#endif

#pragma omp taskloop num_tasks(tl_tasks((long)(J.nseg)))
    for (uint64_t s = 0; s < J.nseg; s++)
        sieve_segment(&J, s);
    if (q_only || prof) stamp(tq, "sieved, segment products done");

    S->K = J.K;
#ifdef USE_FLINT
    qnode *qt = NULL, **qroot = NULL;
#endif
#pragma omp taskgroup                  /* (the trees' products are the tasks' descendants) */
    {
        if (bin) {
            S->Q = malloc(J.K * sizeof *S->Q);
            for (int k = 0; k < J.K; k++) {
                mpz_init(S->Q[k]);
#pragma omp task firstprivate(k) shared(J, S)
                tree_mpz(S->Q[k], J.prod + (size_t)k * J.nseg, J.nseg, nthreads);
            }
        }
#ifdef USE_FLINT
        if (dec) {
            qt = malloc((size_t)J.K * (2 * J.nseg - 1) * sizeof *qt);
            qroot = malloc(J.K * sizeof *qroot);
            if (!qt || !qroot) fatal("out of memory");
            size_t used = 0;
            for (int k = 0; k < J.K; k++)
                qroot[k] = qn_build(qt, &used, J.dprod + (size_t)k * J.nseg, J.nseg, NULL);
            for (size_t i = 0; i < used; i++)      /* the leaves are done: start their parents */
                if (!qt[i].l) qn_done(&qt[i]);
        }
#endif
    }
#ifdef USE_FLINT
    fz_pooled = 0;
    fz_pool(0);
    if (dec) {
        for (int k = 0; k < J.K; k++) S->D[k] = qroot[k]->v;
        free(qt);
        free(qroot);
    }
#endif

    if (bin) {
        for (size_t i = 0; i < np; i++) mpz_clear(J.prod[i]);
        free(J.prod);
    }
#ifdef USE_FLINT
    free(J.dprod);            /* the trees took the entries over */
#endif
    for (int t = 0; t < nthreads; t++) {
        free(J.scr[t].flags);
        free(J.scr[t].w.v);
        for (int k = 0; k < 64; k++) free(J.scr[t].v[k].v);
    }
    free(J.scr);
    free(bp);
    malloc_trim(0);           /* the threads' arenas keep ~2 GB of freed segment products at 1e10 */
}

/* y = n! / 10^z = 2^(v2-z) * prod_k Q_k^(2^k), or all of n! if full (5^z goes in bit
   by bit, bit k into Q_k, and z < the exponent of 3 so there's a Q_k for every bit);
   uses up S->Q */
static void chain_bin(mpz_ptr y, qset *S, uint64_t n, int full)
{
    uint64_t v2 = n - __builtin_popcountll(n), z = legendre(n, 5);
    mpz_t *Q = S->Q;
    mpz_set_ui(y, 1);
    if (full && z) {
        for (int k = 0; k < S->K; k++)
            if ((z >> k) & 1) mpz_mul_ui(Q[k], Q[k], 5);
    }
    if (S->K) {
        /* y = Q_{K-1}; y = y^2 * Q_k ... */
        mpz_swap(y, Q[S->K - 1]);
        for (int k = S->K - 2; k >= 0; k--) {
            pmul(y, y, y, nthreads);
            pmul(y, y, Q[k], nthreads);
            mpz_clear(Q[k]);
            mpz_init(Q[k]);
        }
        for (int k = 0; k < S->K; k++) mpz_clear(Q[k]);
        free(Q);
        S->Q = NULL;
    }
    mpz_mul_2exp(y, y, full ? v2 : v2 - z);
}

/* must run inside a parallel region */
static void compute_y(mpz_ptr y, uint64_t n)
{
    qset S;
    compute_Q(&S, n, 1, 0);
    chain_bin(y, &S, n, 0);
}

/* ---------- checksum: value mod 2^61 - 1 ---------- */
#define M61 ((1ULL << 61) - 1)

static inline uint64_t mod61(u128 t)
{
    uint64_t r = ((uint64_t)t & M61) + (uint64_t)(t >> 61);
    r = (r & M61) + (r >> 61);
    return r >= M61 ? r - M61 : r;
}

static uint64_t pow61(uint64_t b, uint64_t e)
{
    uint64_t r = 1;
    for (; e; e >>= 1, b = mod61((u128)b * b))
        if (e & 1) r = mod61((u128)r * b);
    return r;
}

static uint64_t pow10_61(uint64_t e) { return pow61(10, e); }

static uint64_t digits_mod61(const char *s, size_t len)
{
    const uint64_t P18 = 1000000000000000000ULL;   /* < 2^61 - 1 */
    uint64_t h = 0;
    size_t i = 0;
    for (; i + 18 <= len; i += 18) {
        uint64_t v = 0;
        for (int j = 0; j < 18; j++) v = v * 10 + (uint64_t)(s[i + j] - '0');
        h = mod61((u128)h * P18 + v);
    }
    for (; i < len; i++) h = mod61((u128)h * 10 + (uint64_t)(s[i] - '0'));
    return h;
}

/* ======================================================================
 * II.6  file i/o
 * ====================================================================== */

static char zbuf[1 << 20];                /* '0' as far as zbuf_fit has filled it */

/* filled on demand: a megabyte of page faults is a third of the run at small n */
static void zbuf_fit(size_t k)
{
    static size_t have;
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    if (__atomic_load_n(&have, __ATOMIC_ACQUIRE) >= k) return;
    pthread_mutex_lock(&mu);
    if (have < k) {
        memset(zbuf + have, '0', k - have);
        __atomic_store_n(&have, k, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&mu);
}

/* the .txt, empty. --no-compress: not compressed on btrfs, whatever the mount says: the
   writes are then the disk's and dm-crypt's pace, not zstd's, which also takes CPU from the
   products (a digit file only compresses to ~45% anyway) */
static int txt_nocomp;

/* an old file of that name (a rerun's .txt) goes aside and is unlinked on a thread of its
   own: truncating it in place drops its cached pages one by one before the run can start,
   0.77 s for 1e9's 8.5 GB. regular files with one link only (else the plain O_TRUNC) */
static void *unlink_bg(void *p)
{
    unlink((char *)p);
    free(p);
    return NULL;
}

static void clear_old(const char *name)
{
    struct stat st;
    if (lstat(name, &st) != 0 || !S_ISREG(st.st_mode) || st.st_nlink != 1 || st.st_size < ((off_t)1 << 22))
        return;
    size_t len = strlen(name) + 32;
    char *old = malloc(len);
    pthread_t th;
    if (!old) return;
    snprintf(old, len, "%s.old-%ld", name, (long)getpid());
    if (rename(name, old) != 0) {
        free(old);
        return;
    }
    if (pthread_create(&th, NULL, unlink_bg, old) != 0) {
        unlink(old);
        free(old);
        return;
    }
    pthread_detach(th);
}

static int txt_open(const char *name)
{
    clear_old(name);
    int fd = open(name, O_RDWR | O_CREAT | O_TRUNC, 0644), fl;
    if (fd < 0) { perror(name); exit(1); }
    if (txt_nocomp && ioctl(fd, FS_IOC_GETFLAGS, &fl) == 0) {
        fl |= FS_NOCOMP_FL;
        if (ioctl(fd, FS_IOC_SETFLAGS, &fl) != 0) { /* not btrfs, fine */ }
    }
    return fd;
}

static void write_at(int fd, const void *p, size_t len, uint64_t off)
{
    while (len) {
        ssize_t w = pwrite(fd, p, len, (off_t)off);
        if (w <= 0) { perror("pwrite"); exit(1); }
        p = (const char *)p + w;
        len -= (size_t)w;
        off += (uint64_t)w;
    }
}

static void read_at(int fd, void *p, size_t len, uint64_t off)
{
    while (len) {
        ssize_t r = pread(fd, p, len, (off_t)off);
        if (r <= 0) { perror("pread"); exit(1); }
        p = (char *)p + r;
        len -= (size_t)r;
        off += (uint64_t)r;
    }
}

#ifdef USE_FLINT
/* digits of v < 10^9 into p[0..9), zero padded */
static inline void put9(char *p, uint32_t v)
{
    static const char D2[] =
        "00010203040506070809101112131415161718192021222324252627282930313233343536373839"
        "40414243444546474849505152535455565758596061626364656667686970717273747576777879"
        "8081828384858687888990919293949596979899";
    uint32_t a = v / 100000000, b = v / 10000 % 10000, c = v % 10000;
    p[0] = (char)('0' + a);
    memcpy(p + 1, D2 + 2 * (b / 100), 2);
    memcpy(p + 3, D2 + 2 * (b % 100), 2);
    memcpy(p + 5, D2 + 2 * (c / 100), 2);
    memcpy(p + 7, D2 + 2 * (c % 100), 2);
}

/* 8 digits (the first in the low byte) as a number */
static inline uint64_t parse8(uint64_t v)
{
    v = (v & 0x0F0F0F0F0F0F0F0FULL) * 2561 >> 8;
    v = (v & 0x00FF00FF00FF00FFULL) * 6553601 >> 16;
    return (v & 0x0000FFFF0000FFFFULL) * 42949672960001ULL >> 32;
}

/* nonzero if a byte of v isn't a digit */
static inline uint64_t nondigit8(uint64_t v)
{
    return ((v & 0xF0F0F0F0F0F0F0F0ULL) | ((v + 0x0606060606060606ULL) & 0xF0F0F0F0F0F0F0F0ULL) >> 4)
           ^ 0x3333333333333333ULL;
}

/* the digits that went to the .txt, read back from the buffers they went out of: as a number
   mod 2^61-1 with each chunk at its place (times 10^(digits after it)), how many, and whether
   a byte wasn't a digit. once all D are out it's y mod 2^61-1, without reading the file. */
static uint64_t txt_h;
static size_t txt_hn;
static int txt_hbad;

static void txt_hash(const char *s, size_t len, size_t D, size_t off)
{
    const uint64_t P18 = 1000000000000000000ULL;
    uint64_t h = 0, bad = 0;
    size_t i = 0;
    for (; i + 18 <= len; i += 18) {
        uint64_t a, b;
        uint16_t c;
        memcpy(&a, s + i, 8);
        memcpy(&b, s + i + 8, 8);
        memcpy(&c, s + i + 16, 2);
        bad |= nondigit8(a) | nondigit8(b) | nondigit8(0x3030303030300000ULL | c);
        uint64_t v = parse8(a) * 10000000000ULL + parse8(b) * 100 + (uint64_t)((c & 15) * 10 + (c >> 8 & 15));
        h = mod61((u128)h * P18 + v);
    }
    for (; i < len; i++) {
        bad |= (uint64_t)((unsigned char)(s[i] - '0') > 9);
        h = mod61((u128)h * 10 + (uint64_t)(s[i] - '0'));
    }
    h = mod61((u128)h * pow10_61(D - off - len));
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;   /* the writer threads aren't OpenMP's */
    pthread_mutex_lock(&mu);
    txt_h = mod61((u128)txt_h + h);
    txt_hn += len;
    txt_hbad |= bad != 0;
    pthread_mutex_unlock(&mu);
}

/* y's digits to the start of fd, chunks in parallel; returns how many */
static size_t write_dec(int fd, const dnum *y)
{
    slong n = y->n;
    char top[24];
    int t = snprintf(top, sizeof top, "%llu", (unsigned long long)y->d[n - 1]);
    size_t D = (size_t)t + 18 * (size_t)(n - 1);
    txt_hash(top, (size_t)t, D, 0);
    write_at(fd, top, (size_t)t, 0);
    const slong B = 1 << 16;                   /* limbs per chunk */
#pragma omp taskloop num_tasks(tl_tasks((long)((n - 1 + B - 1) / B)))
    for (slong c = 0; c < (n - 1 + B - 1) / B; c++) {
        slong j0 = c * B, j1 = j0 + B < n - 1 ? j0 + B : n - 1;
        char *buf = malloc((size_t)(j1 - j0) * 18);
        for (slong j = j0; j < j1; j++) {
            ulong v = y->d[j];
            char *p = buf + (j1 - 1 - j) * 18;
            put9(p, (uint32_t)(v / 1000000000));
            put9(p + 9, (uint32_t)(v % 1000000000));
        }
        size_t off = (size_t)t + 18 * (size_t)(n - 1 - j1);
        txt_hash(buf, (size_t)(j1 - j0) * 18, D, off);
        write_at(fd, buf, (size_t)(j1 - j0) * 18, off);
        free(buf);
    }
    return D;
}
#endif

#ifdef USE_FLINT
/* ======================================================================
 * II.7  the chain in radix 10^18: squares past one FFT, numbers past RAM, the last
 *       multiply streamed into the .txt  (FLINT build)
 *
 * FLINT squares up to 2^27 limbs in one go (~6.5 s, ~12 GB on a 5800X); one limb more
 * and its FFT doubles. bigger squares are split Toom-k (k = 2..5, points 0, inf, +-1,
 * +-2, +-1/2, 3), each evaluation squared by FLINT, the squares combined by a fixed
 * integer matrix (times d, divided out at the end):
 *   - in RAM ("acc"): the squares are added into the result one at a time;
 *   - past RAM ("fused"): one more Toom level on top keeps its evaluations and their
 *     squares (each one an acc square) in scratch files and combines them in a
 *     single pass. the division by d is left to whatever reads the result next.
 * y * Q_k then streams through in pieces from the bottom, and for the last step the
 * pieces go straight into the .txt at positions fixed by the digit count lgamma gives.
 * ====================================================================== */

static slong leaf_max = ((slong)1 << 27) - 64;   /* limbs FLINT squares in one FFT */
static const char *scratch_base;                 /* --scratch; default "." */
static char scratch_path[4096];
static int ooc_files;                            /* testing: every vec in a file */
static int ooc_fused;                            /* testing: fused as soon as it's past a leaf */
static int force_k1, force_k2;                   /* testing: Toom sizes */
static slong stream_cap;                         /* testing: limbs per stream_mul piece */
static slong stream_chunk;                       /* testing: limbs per chunk of Q_k there */
static slong stream_last_min = (slong)1 << 22;   /* limbs of n! from which its last multiply streams */
static int fold_force = -1;                      /* testing: --fold K, Q_0..Q_{K-1} folded (0: none) */
static double ooc_t0;

/* evaluation points (x : z); [1] is infinity */
static const int toom_pt[9][2] = { {0, 1}, {1, 0}, {1, 1}, {-1, 1}, {2, 1}, {-2, 1}, {1, 2}, {-1, 2}, {3, 1} };
static const int64_t toom_d[6] = { 0, 1, 1, 6, 360, 12600 };
/* toom_M[k][j][p]: d * c_j = sum_p M[j][p] W_p, the W_p the squares at the points above
   and c_j the square's coefficients (from scratchpad toom_gen.py, checked there) */
static const int64_t toom_M[6][9][9] = { // please don't touch. i touched. four hours.
    {{0}}, {{0}},
    { {1, 0, 0},
      {-1, -1, 1},
      {0, 1, 0} },
    { {6, 0, 0, 0, 0},
      {-3, 12, 6, -2, -1},
      {-6, -6, 3, 3, 0},
      {3, -12, -3, -1, 1},
      {0, 6, 0, 0, 0} },
    { {360, 0, 0, 0, 0, 0, 0},
      {-720, -720, -240, -80, 10, 6, 16},
      {-450, 1440, 240, 240, -15, -15, 0},
      {900, 900, 540, -140, -20, 0, -20},
      {90, -1800, -60, -60, 15, 15, 0},
      {-180, -180, -120, 40, 10, -6, 4},
      {0, 360, 0, 0, 0, 0, 0} },
    { {12600, 0, 0, 0, 0, 0, 0, 0, 0},
      {-4200, 37800, -4200, 2100, 210, -42, 84, -60, -12},
      {-66150, -12600, -2800, -2800, 35, 35, 140, 140, 0},
      {22050, -198450, 19250, -8225, -1085, 203, -161, 35, 63},
      {66150, 66150, 11900, 11900, -175, -175, -175, -175, 0},
      {-22050, 198450, -10150, -875, 1015, -133, 91, 35, -63},
      {-12600, -66150, -2800, -2800, 140, 140, 35, 35, 0},
      {4200, -37800, 1400, 700, -140, -28, -14, -10, 12},
      {0, 12600, 0, 0, 0, 0, 0, 0, 0} },
};

static size_t room_now(void)
{
    if (!mem_limit) return (size_t)1 << 62;
    size_t l = mem_live();
    return l < mem_limit ? mem_limit - l : 0;
}

#ifdef USE_FLINT
/* ... and past what's reserved: what fz's arena may keep as a product starts */
static size_t mem_spare(void)
{
    if (!mem_limit) return (size_t)1 << 62;
    pthread_mutex_lock(&mem_mu);
    size_t u = mem_live() + mem_reserved;
    pthread_mutex_unlock(&mem_mu);
    return u < mem_limit ? mem_limit - u : 0;
}
#endif

/* twiddle tables already held that a product of depth d uses: they stay between products
   (fz's in one shared set, FLINT's per thread), so the room left already has them out */
static size_t tw_credit(ulong d)
{
    if (fz_on) {
        size_t h = fz_tw_held(), w = fz_tw_bytes(fz_tw_depth(d));
        return h < w ? h : w;
    }
    mpn_ctx_struct *R = get_default_mpn_ctx();
    size_t t = 0;
    for (int i = 0; i < MPN_CTX_NCRTS; i++)
        for (unsigned k = SD_FFT_CTX_W2TAB_INIT; k < R->ffts[i].w2tab_depth; k++)
            t += n_round_up(((size_t)1 << (k - 1)) * sizeof(double), 4096);
    return t < ((size_t)16 << d) ? t : (size_t)16 << d;
}

/* the twiddles a product of depth d wants: 1.5 transforms of one prime for FLINT's, and
   for fz's while it reads them all from its table; less from 2^fz_tg_L, where it makes
   the deepest 7 levels' */
static size_t tw_bytes(ulong d)
{
    return fz_on ? fz_tw_bytes(fz_tw_depth(d)) : (size_t)(1.5 * 8 * (double)((size_t)1 << d));
}

/* what one square of m limbs takes, input and output included, and one an x bn product,
   less the twiddles already held: fz takes 3 transforms of one prime for a square, 6 for
   a product, and the twiddles (FLINT: 12.0 GB measured at 2^27, 19.0 GB at an + bn =
   2^28, the same) */
static size_t leaf_bytes(slong m)
{
    ulong depth = n_clog2(n_round_up(2 * m, 256));
    return (size_t)(3 * 8 * (double)((size_t)1 << depth)) + tw_bytes(depth) + (size_t)3 * m * sizeof(ulong) - tw_credit(depth);
}

static size_t mul_bytes(slong an, slong bn)
{
    ulong depth = n_clog2(n_round_up(an + bn, 256));
    return (size_t)(6 * 8 * (double)((size_t)1 << depth)) + tw_bytes(depth) + (size_t)2 * (an + bn) * sizeof(ulong) - tw_credit(depth);
}

/* floor(T / 10^18) and the remainder, for |T| < 2^80 */
static inline int64_t fdivB(__int128 T, ulong *r)
{
    int64_t s = (int64_t)(T >> 18);            /* floor(T / 2^18) */
    int64_t q = s / 3814697265625LL;           /* 5^18 */
    if (s < q * 3814697265625LL) q--;
    *r = (ulong)(T - (__int128)q * (__int128)DEC_B);
    return q;
}

/* ---------- vecs: numbers in RAM or in a scratch file ---------- */

typedef struct { ulong *p; int fd; slong off, n; int own; } vec;   /* p == NULL: file */

static void scratch_cleanup(void)
{
    if (scratch_path[0]) rmdir(scratch_path);
}

static const char *scratch_dir(void)
{
    if (!scratch_path[0]) {
        snprintf(scratch_path, sizeof scratch_path, "%s/factorial_scratch.%d",
                 scratch_base ? scratch_base : ".", (int)getpid());
        if (mkdir(scratch_path, 0700) != 0) { perror(scratch_path); exit(1); }
        atexit(scratch_cleanup);
        int dfd = open(scratch_path, O_RDONLY | O_DIRECTORY), fl;
        if (dfd >= 0 && ioctl(dfd, FS_IOC_GETFLAGS, &fl) == 0) {
            fl |= FS_NOCOW_FL;                 /* btrfs: no copy-on-write, no compression (what i use) */
            if (ioctl(dfd, FS_IOC_SETFLAGS, &fl) != 0) { /* not btrfs, fine */ }
        }
        if (dfd >= 0) close(dfd);
    }
    return scratch_path;
}

/* an unnamed file: gone when closed, or when we die */
static vec vec_file(slong n)
{
    static long cnt;
    const char *dir = scratch_dir();
    int fd = open(dir, O_TMPFILE | O_RDWR, 0600);
    if (fd < 0) {
        char name[4200];
        long c = __atomic_fetch_add(&cnt, 1, __ATOMIC_RELAXED);
        snprintf(name, sizeof name, "%s/v%ld", dir, c);
        fd = open(name, O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) { perror(name); exit(1); }
        unlink(name);
    }
    if (ftruncate(fd, (off_t)n * (off_t)sizeof(ulong)) != 0) { perror("ftruncate"); exit(1); }
    return (vec){ NULL, fd, 0, n, 1 };
}

static vec vec_ram(slong n)
{
    return (vec){ dec_alloc(n), -1, 0, n, 1 };
}

static vec vec_view(const vec *a, slong lo, slong n)
{
    vec v = *a;
    v.own = 0;
    v.n = n;
    if (v.p) v.p += lo;
    else v.off += lo;
    return v;
}

static void vec_free(vec *v)
{
    if (v->own) {
        if (v->p) free(v->p);
        else close(v->fd);
    }
    v->p = NULL;
    v->fd = -1;
    v->n = 0;
    v->own = 0;
}

/* a[lo, lo + len), zeros past the end: straight from RAM where it can, else into buf */
static const ulong *vec_rd(const vec *a, slong lo, slong len, ulong *buf)
{
    slong m = lo >= a->n ? 0 : a->n - lo < len ? a->n - lo : len;
    if (a->p && m == len) return a->p + lo;
    if (m > 0) {
        if (a->p) memcpy(buf, a->p + lo, (size_t)m * sizeof(ulong));
        else read_at(a->fd, buf, (size_t)m * sizeof(ulong), (uint64_t)(a->off + lo) * sizeof(ulong));
    }
    memset(buf + m, 0, (size_t)(len - m) * sizeof(ulong));
    return buf;
}

static void vec_wr(vec *a, slong lo, slong len, const ulong *src)
{
    if (lo < 0 || lo + len > a->n) fatal("vec_wr out of range");
    if (a->p) {
        if (a->p + lo != src) memmove(a->p + lo, src, (size_t)len * sizeof(ulong));
    } else
        write_at(a->fd, src, (size_t)len * sizeof(ulong), (uint64_t)(a->off + lo) * sizeof(ulong));
}

/* the same, big and in parallel (must run in a task) */
static void vec_rd_par(const vec *a, slong lo, slong len, ulong *buf)
{
    const slong C = 1 << 22;
#pragma omp taskloop num_tasks(tl_tasks((long)((len + C - 1) / C))) default(shared)
    for (slong c = 0; c < (len + C - 1) / C; c++) {
        slong l = len - c * C < C ? len - c * C : C;
        const ulong *q = vec_rd(a, lo + c * C, l, buf + c * C);
        if (q != buf + c * C) memcpy(buf + c * C, q, (size_t)l * sizeof(ulong));
    }
}

static void vec_wr_par(vec *a, slong lo, slong len, const ulong *src)
{
    const slong C = 1 << 22;
#pragma omp taskloop num_tasks(tl_tasks((long)((len + C - 1) / C))) default(shared)
    for (slong c = 0; c < (len + C - 1) / C; c++) {
        slong l = len - c * C < C ? len - c * C : C;
        vec_wr(a, lo + c * C, l, src + c * C);
    }
}

static ulong vec_get1(const vec *a, slong i)
{
    ulong x;
    return *vec_rd(a, i, 1, &x);
}

static void vec_set1(vec *a, slong i, ulong x)
{
    vec_wr(a, i, 1, &x);
}

/* lanes of a, lane i = [end[i-1], end[i]), were normalised each on its own and lane i left
   the signed carry cout[i] for the limb after it: add them in, low to high. wrap: a is
   only meant mod B^an, so a carry out of the top is dropped */
static void fix_lanes(vec *a, const slong *end, int64_t *cout, slong nl, int wrap)
{
    for (slong i = 0; i < nl; i++) {
        int64_t c = cout[i];
        slong pos = end[i], stop = i + 1 < nl ? end[i + 1] : pos;
        while (c && pos < stop) {
            ulong x = vec_get1(a, pos);
            c = fdivB((__int128)x + c, &x);
            vec_set1(a, pos, x);
            pos++;
        }
        if (i + 1 < nl) cout[i + 1] += c;
        else if (c && !wrap) fatal("carry out of the top");
    }
}

/* ---------- exact division by the Toom denominators ----------
 * d = g * u with g | 10^18 and u | 10^18 - 1 (true for every d here). u goes high to
 * low as usual, but since B = 1 mod u the remainder coming down into limb i is just
 * -(x_0 + ... + x_i) mod u, so it runs in parallel and from the bottom up as well. g
 * then only needs one limb of lookahead. */

static void split_d(uint64_t d, uint64_t *g, uint64_t *u)
{
    uint64_t gg = 1;
    for (int i = 0; i < 18 && d % 2 == 0; i++) d /= 2, gg *= 2;
    for (int i = 0; i < 18 && d % 5 == 0; i++) d /= 5, gg *= 5;
    if ((DEC_B - 1) % d) fatal("toom divisor");
    *g = gg;
    *u = d;
}

/* y[0..m) = limbs lo..lo+m of X / u, x[] the same limbs of X, pre = (sum of X's limbs
   below lo) mod u, X divisible by u. y may be x. returns pre moved up past x[m-1]. */
static uint64_t div_u(ulong *y, const ulong *x, slong m, uint64_t u, uint64_t pre)
{
    if (u == 1) {
        if (y != x) memcpy(y, x, (size_t)m * sizeof(ulong));
        return 0;
    }
    const uint64_t c = (DEC_B - 1) / u;
    const slong C = 1 << 18, nch = (m + C - 1) / C;
    uint64_t *ps = malloc((size_t)(nch + 1) * sizeof *ps);
#pragma omp taskloop num_tasks(tl_tasks((long)(nch))) default(shared)
    for (slong ch = 0; ch < nch; ch++) {
        slong lo = ch * C, hi = lo + C < m ? lo + C : m;
        u128 s = 0;
        for (slong i = lo; i < hi; i++) s += x[i];
        ps[ch] = (uint64_t)(s % u);
    }
    uint64_t acc = pre;
    for (slong ch = 0; ch < nch; ch++) {
        uint64_t t = ps[ch];
        ps[ch] = acc;
        acc = (acc + t) % u;
    }
#pragma omp taskloop num_tasks(tl_tasks((long)(nch))) default(shared)
    for (slong ch = 0; ch < nch; ch++) {
        slong lo = ch * C, hi = lo + C < m ? lo + C : m;
        uint64_t r = ps[ch];
        for (slong i = lo; i < hi; i++) {
            ulong xi = x[i];
            r = (r + xi) % u;                           /* sum up to and including i */
            uint64_t rin = r ? u - r : 0;               /* remainder coming down into i */
            y[i] = rin * c + (rin + xi) / u;
        }
    }
    free(ps);
    return acc;
}

/* y[0..m) = limbs of Y / g, y[m] (the limb above) given as top; in place */
static void div_g(ulong *y, slong m, uint64_t g, ulong top)
{
    if (g == 1) return;
    const uint64_t bg = DEC_B / g;
    const slong C = 1 << 18, nch = (m + C - 1) / C;
    ulong *first = malloc((size_t)(nch + 1) * sizeof *first);
    for (slong ch = 0; ch < nch; ch++) first[ch] = y[ch * C];
    first[nch] = top;
#pragma omp taskloop num_tasks(tl_tasks((long)(nch))) default(shared)
    for (slong ch = 0; ch < nch; ch++) {
        slong lo = ch * C, hi = lo + C < m ? lo + C : m;
        for (slong i = lo; i < hi; i++) {
            ulong nx = i + 1 < hi ? y[i + 1] : first[ch + 1];
            y[i] = y[i] / g + (nx % g) * bg;
        }
    }
    free(first);
}

/* x[0..n) /= d, exact, in place */
static void div_exact(ulong *x, slong n, uint64_t d)
{
    if (d == 1) return;
    uint64_t g, u;
    split_d(d, &g, &u);
    if (div_u(x, x, n, u, 0) != 0) fatal("toom: not divisible (u)");
    if (x[0] % g) fatal("toom: not divisible (g)");
    div_g(x, n, g, 0);
}

/* ---------- Toom evaluation ---------- */

static int64_t ipow(int64_t x, int e)
{
    int64_t r = 1;
    while (e-- > 0) r *= x;
    return r;
}

static void toom_coef(int k, int p, int64_t *e)
{
    for (int t = 0; t < k; t++) e[t] = ipow(toom_pt[p][0], t) * ipow(toom_pt[p][1], k - 1 - t);
}

/* limbs o..o+len of block t (h limbs; zeros past it and past a's end) */
static const ulong *blk_rd(const vec *a, int t, slong h, slong o, slong len, ulong *buf)
{
    slong m = h - o < len ? h - o : len;
    if (m < 0) m = 0;
    if (m == len) return vec_rd(a, (slong)t * h + o, len, buf);
    const ulong *q = vec_rd(a, (slong)t * h + o, m, buf);
    if (q != buf) memcpy(buf, q, (size_t)m * sizeof(ulong));
    memset(buf + m, 0, (size_t)(len - m) * sizeof(ulong));
    return buf;
}

/* sign of sum_t e[t] a_t, from the top limbs down until the rest can't matter */
static int toom_sign(const vec *A, int k, slong h, const int64_t *e)
{
    int64_t E = 0;
    for (int t = 0; t < k; t++) E += e[t] < 0 ? -e[t] : e[t];
    const slong W = 256;
    ulong *buf = dec_alloc(k * W);
    const ulong *b[5];
    __int128 V = 0;
    int s = 0;
    for (slong top = h; top > 0 && !s; top -= W) {
        slong lo = top - W < 0 ? 0 : top - W, len = top - lo;
        for (int t = 0; t < k; t++) b[t] = blk_rd(A, t, h, lo, len, buf + t * W);
        for (slong o = len - 1; o >= 0; o--) {
            __int128 S = 0;
            for (int t = 0; t < k; t++) S += (__int128)e[t] * b[t][o];
            V = V * (__int128)DEC_B + S;
            if (V > E) { s = 1; break; }
            if (V < -E) { s = -1; break; }
        }
    }
    free(buf);
    return s ? s : V < 0 ? -1 : 1;
}

/* the 2k-1 Toom-k evaluations of A in blocks of h limbs, each made non-negative (only
   their squares are wanted). w[0] and w[1] (at 0 and infinity: the first and last block)
   are views into A unless copy; the others have h+1 limbs. new ones in RAM if ram. */
static void toom_eval(vec *w, const vec *A, int k, slong h, int copy, int ram)
{
    int np = 2 * k - 1;
    slong last = A->n - (slong)(k - 1) * h;
    if (last <= 0) fatal("toom_eval: empty top block");
    int64_t e[9][5];
    if (copy) {
        w[0] = ram ? vec_ram(h) : vec_file(h);
        w[1] = ram ? vec_ram(last) : vec_file(last);
    } else {
        w[0] = vec_view(A, 0, h);
        w[1] = vec_view(A, (slong)(k - 1) * h, last);
    }
    for (int p = 2; p < np; p++) {
        toom_coef(k, p, e[p]);
        if (toom_sign(A, k, h, e[p]) < 0)
            for (int t = 0; t < k; t++) e[p][t] = -e[p][t];
        w[p] = ram ? vec_ram(h + 1) : vec_file(h + 1);
    }
    const slong C = 1 << 16, L = h + 1, nch = (L + C - 1) / C;
    int64_t *cout = calloc((size_t)np * nch, sizeof *cout);
#pragma omp taskloop num_tasks(tl_tasks((long)(nch))) default(shared)
    for (slong c = 0; c < nch; c++) {
        slong o0 = c * C, len = L - o0 < C ? L - o0 : C;
        ulong *buf = dec_alloc((k + 1) * C);
        const ulong *b[5];
        for (int t = 0; t < k; t++) b[t] = blk_rd(A, t, h, o0, len, buf + t * C);
        ulong *out = buf + k * C;
        if (copy) {
            if (o0 < h) vec_wr(&w[0], o0, h - o0 < len ? h - o0 : len, b[0]);
            if (o0 < last) vec_wr(&w[1], o0, last - o0 < len ? last - o0 : len, b[k - 1]);
        }
        for (int p = 2; p < np; p++) {
            int64_t cy = 0;
            const int64_t *ep = e[p];
            for (slong o = 0; o < len; o++) {
                __int128 T = cy;
                for (int t = 0; t < k; t++) T += (__int128)ep[t] * b[t][o];
                cy = fdivB(T, &out[o]);
            }
            cout[p * nch + c] = cy;
            vec_wr(&w[p], o0, len, out);
        }
        free(buf);
    }
    slong *end = malloc((size_t)nch * sizeof *end);
    for (slong c = 0; c < nch; c++) end[c] = (c + 1) * C < L ? (c + 1) * C : L;
    for (int p = 2; p < np; p++) fix_lanes(&w[p], end, cout + p * nch, nch, 0);
    free(end);
    free(cout);
}

/* ---------- squares ---------- */

/* acc += (sum_j M[j][p] X^j) * W mod B^N, X = B^h; W zero padded to 2h+2 limbs */
static void acc_add(ulong *acc, slong N, const ulong *W, slong h, int k, int p)
{
    int64_t m[16] = { 0 };                      /* m[b + 2] = M[b][p] */
    for (int b = 0; b <= 2 * k - 2; b++) m[b + 2] = toom_M[k][b][p];
    const slong C = 1 << 18, nch = (N + C - 1) / C;
    int64_t *cout = malloc((size_t)nch * sizeof *cout);
#pragma omp taskloop num_tasks(tl_tasks((long)(nch))) default(shared)
    for (slong c = 0; c < nch; c++) {
        slong P = c * C, P1 = P + C < N ? P + C : N, b = P / h, o = P - b * h;
        int64_t cy = 0;
        while (P < P1) {
            slong run = P1 - P < h - o ? P1 - P : h - o;
            int64_t m0 = b + 2 < 16 ? m[b + 2] : 0, m1 = b + 1 < 16 ? m[b + 1] : 0, m2 = b < 16 ? m[b] : 0;
            const ulong *W0 = W + o, *W1 = W + h + o;
            ulong *a = acc + P;
            for (slong i = 0; i < run; i++) {
                __int128 T = (__int128)a[i] + cy + (__int128)m0 * W0[i] + (__int128)m1 * W1[i];
                if (o + i < 2) T += (__int128)m2 * W[2 * h + o + i];
                cy = fdivB(T, &a[i]);
            }
            P += run;
            o = 0;
            b++;
        }
        cout[c] = cy;
    }
    slong *end = malloc((size_t)nch * sizeof *end);
    for (slong c = 0; c < nch; c++) end[c] = (c + 1) * C < N ? (c + 1) * C : N;
    vec av = { acc, -1, 0, N, 0 };
    fix_lanes(&av, end, cout, nch, 1);
    free(end);
    free(cout);
}

static int toom_k_for(slong n)       /* smallest Toom whose pieces FLINT squares in one go */
{
    for (int k = 2; k <= 5; k++)
        if ((n + k - 1) / k + 1 <= leaf_max) return k;
    return 0;
}

static ulong *sqr_ram(vec *A, int drop, slong *rn, int kforce);

/* A^2 by Toom-k, each square by FLINT (or another acc level), summed up in RAM. returns
   the square, trimmed to *rn limbs. drop: A goes (its RAM right after the evaluation) */
static ulong *sqr_acc(vec *A, int k, int drop, slong *rn)
{
    slong n = A->n, h = (n + k - 1) / k, N = 2 * n + 1;
    int np = 2 * k - 1;
    int copy = drop && A->p;
    size_t accb = (size_t)N * sizeof(ulong), wb = (size_t)np * (h + 1) * sizeof(ulong);
    size_t room = room_now(), freed = copy ? (size_t)n * sizeof(ulong) : 0;
    int ram = !ooc_files && wb <= room && wb + accb + leaf_bytes(h + 1) <= room + freed;
    vec w[9];
    toom_eval(w, A, k, h, copy, ram);
    if (copy) vec_free(A);
    ulong *acc = calloc(N, sizeof *acc);
    if (!acc) fatal("out of memory (toom acc)");
    ulong *W = NULL;
    for (int p = 0; p < np; p++) {
        slong m;
        ulong *sq = sqr_ram(&w[p], 1, &m, 0);        /* w[p] gone */
        if (m > 2 * h + 2) fatal("toom: square too long");
        if (m == 1 && sq[0] == 0) { free(sq); continue; }
        W = sq;
        W = realloc(W, (size_t)(2 * h + 2) * sizeof *W);
        if (!W) fatal("out of memory");
        memset(W + m, 0, (size_t)(2 * h + 2 - m) * sizeof *W);
        acc_add(acc, N, W, h, k, p);
        free(W);
    }
    if (drop && !copy) vec_free(A);
    div_exact(acc, N, toom_d[k]);
    while (N > 1 && acc[N - 1] == 0) N--;
    *rn = N;
    return acc;
}

/* A^2 in RAM: FLINT if it's small enough, else acc Toom. kforce: Toom size (testing) */
static ulong *sqr_ram(vec *A, int drop, slong *rn, int kforce)
{
    slong n = A->n;
    if (n <= leaf_max) {
        ulong *buf = NULL;
        const ulong *a = A->p;
        if (!a) {
            buf = dec_alloc(n);
            vec_rd_par(A, 0, n, buf);
            a = buf;
        }
        slong m = n;
        while (m > 0 && a[m - 1] == 0) m--;
        ulong *r = dec_alloc(m ? 2 * m : 1);
        if (m) {
            dec_mul_n(r, a, m, a, m, nthreads);
            m = 2 * m - (r[2 * m - 1] == 0);
        } else {
            r[0] = 0;
            m = 1;
        }
        free(buf);
        if (drop) vec_free(A);
        *rn = m;
        return r;
    }
    int k = kforce ? kforce : force_k2 ? force_k2 : toom_k_for(n);
    if (!k) k = 5;                             /* more than one level (only when testing) */
    return sqr_acc(A, k, drop, rn);
}

/* R = d * W-combination: the fused Toom-k interpolation from the 2k-1 squares (files),
   one pass, R a new vec of N limbs. carries are fixed up in order afterwards. */
static void toom_interp(vec *R, vec *W, int k, slong h, slong N)
{
    int np = 2 * k - 1, nb = 2 * k + 1;
    int64_t Mx[16][9];
    memset(Mx, 0, sizeof Mx);
    for (int b = 0; b <= 2 * k - 2; b++)
        for (int p = 0; p < np; p++) Mx[b + 2][p] = toom_M[k][b][p];
    const slong C = 1 << 16, nch = (h + C - 1) / C;
    int64_t *cout = calloc((size_t)nb * nch, sizeof *cout);
#pragma omp taskloop num_tasks(tl_tasks((long)(nch))) default(shared)
    for (slong c = 0; c < nch; c++) {
        slong o0 = c * C, len = h - o0 < C ? h - o0 : C;
        ulong *buf = dec_alloc((size_t)np * (2 * C + 2) + C);
        const ulong *lo[9], *mid[9], *top[9];
        for (int p = 0; p < np; p++) {
            ulong *bp = buf + (size_t)p * (2 * C + 2);
            lo[p] = vec_rd(&W[p], o0, len, bp);
            mid[p] = vec_rd(&W[p], h + o0, len, bp + C);
            top[p] = o0 < 2 ? vec_rd(&W[p], 2 * h, 2, bp + 2 * C) : NULL;
        }
        ulong *out = buf + (size_t)np * (2 * C + 2);
        for (int b = 0; b < nb; b++) {
            slong P0 = (slong)b * h + o0;
            if (P0 >= N) continue;
            slong m = N - P0 < len ? N - P0 : len;
            const int64_t *m0 = Mx[b + 2], *m1 = Mx[b + 1], *m2 = Mx[b];
            int64_t cy = 0;
            for (slong o = 0; o < m; o++) {
                __int128 T = cy;
                for (int p = 0; p < np; p++)
                    T += (__int128)m0[p] * lo[p][o] + (__int128)m1[p] * mid[p][o];
                if (o0 + o < 2)
                    for (int p = 0; p < np; p++) T += (__int128)m2[p] * top[p][o0 + o];
                cy = fdivB(T, &out[o]);
            }
            cout[b * nch + c] = cy;
            vec_wr(R, P0, m, out);
        }
        free(buf);
    }
    /* lanes in position order: block by block, chunk by chunk */
    slong nl = 0, *end = malloc((size_t)nb * nch * sizeof *end);
    int64_t *cl = malloc((size_t)nb * nch * sizeof *cl);
    for (int b = 0; b < nb; b++)
        for (slong c = 0; c < nch; c++) {
            slong P0 = (slong)b * h + c * C;
            if (P0 >= N) continue;
            slong e = (slong)b * h + ((c + 1) * C < h ? (c + 1) * C : h);
            end[nl] = e < N ? e : N;
            cl[nl++] = cout[b * nch + c];
        }
    fix_lanes(R, end, cl, nl, 1);
    free(end);
    free(cl);
    free(cout);
}

/* d * A^2 into a new file vec, d = toom_d[k1] (*pend): Toom-k1 with the evaluations and
   their squares in files, each square an acc square (Toom-k2, 0 = pick). A is used up. */
static void sqr_fused(vec *R, vec *A, int k1, int k2, uint64_t *pend)
{
    slong n = A->n, h = (n + k1 - 1) / k1, N = 2 * n + 1;
    int np = 2 * k1 - 1;
    int copy = A->p != NULL;                  /* in RAM: out to files, then the RAM goes */
    vec w[9], W[9];
    char tb[32];
    toom_eval(w, A, k1, h, copy, 0);
    if (copy) vec_free(A);
    fprintf(stderr, "  [%10s]   evaluated at %d points\n", fmt_time(now() - ooc_t0, tb), np);
    for (int p = 0; p < np; p++) {
        slong m;
        ulong *sq = sqr_ram(&w[p], 1, &m, k2);
        W[p] = vec_file(m);
        vec_wr_par(&W[p], 0, m, sq);
        free(sq);
        fprintf(stderr, "  [%10s]   square %d/%d\n", fmt_time(now() - ooc_t0, tb), p + 1, np);
    }
    if (!copy) vec_free(A);
    *R = vec_file(N);
    toom_interp(R, W, k1, h, N);
    for (int p = 0; p < np; p++) vec_free(&W[p]);
    while (R->n > 1 && vec_get1(R, R->n - 1) == 0) R->n--;
    *pend = toom_d[k1];
}

/* ---------- y * Q_k, streamed ---------- */

typedef struct {
    int fd;
    size_t D;          /* digits of y (predicted) */
    slong ntop;        /* limbs of y: the top one has t digits, the rest 18 */
    int t, bad, top_seen;
    int sure;          /* D can't be off: lgamma isn't near a whole number */
} txt_sink;

static void txt_init(txt_sink *s, int fd, size_t D)
{
    s->fd = fd;
    s->D = D;
    s->ntop = 1 + (slong)((D - 1) / 18);
    s->t = (int)(D - 18 * (size_t)(s->ntop - 1));
    s->bad = s->top_seen = s->sure = 0;
}

/* limbs lo..lo+len of y to their places in the .txt */
/* limbs [j0, j1) of a piece (p[0] is limb lo) as text into buf, hashed and written */
static void txt_chunk(const txt_sink *s, const ulong *p, slong lo, slong j0, slong j1, char *buf)
{
    for (slong j = j0; j < j1; j++) {
        ulong v = p[j - lo];
        char *q = buf + (j1 - 1 - j) * 18;
        put9(q, (uint32_t)(v / 1000000000));
        put9(q + 9, (uint32_t)(v % 1000000000));
    }
    txt_hash(buf, (size_t)(j1 - j0) * 18, s->D, s->D - 18 * (size_t)j1);
    write_at(s->fd, buf, (size_t)(j1 - j0) * 18, s->D - 18 * (size_t)j1);
}

/* the streamed .txt goes out through threads of its own: the kernel holds a writer in
   pwrite to the disk's pace (and compresses and encrypts behind it), and an OpenMP
   thread held there is one the FFTs don't get. jobs are chunks, done in any order */
#define TXT_CHUNK (1 << 16)                 /* limbs */
#define TXT_WRITERS 4
typedef struct wjob { struct wjob *next; const txt_sink *s; const ulong *p; slong lo, j0, j1; int *left; } wjob;
static pthread_mutex_t wq_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t wq_cv = PTHREAD_COND_INITIALIZER, wq_done = PTHREAD_COND_INITIALIZER;
static wjob *wq_head, **wq_tail = &wq_head;
static int wq_up;

static void *txt_writer(void *arg)
{
    (void)arg;
    char *buf = malloc((size_t)TXT_CHUNK * 18);
    if (!buf) fatal("out of memory");
    for (;;) {
        pthread_mutex_lock(&wq_mu);
        while (!wq_head) pthread_cond_wait(&wq_cv, &wq_mu);
        wjob *w = wq_head;
        if (!(wq_head = w->next)) wq_tail = &wq_head;
        pthread_mutex_unlock(&wq_mu);
        txt_chunk(w->s, w->p, w->lo, w->j0, w->j1, buf);
        pthread_mutex_lock(&wq_mu);
        if (--*w->left == 0) pthread_cond_broadcast(&wq_done);
        pthread_mutex_unlock(&wq_mu);
        free(w);
    }
    return NULL;
}

/* until the chunks counted in *left are out */
static void txt_wait(int *left)
{
    pthread_mutex_lock(&wq_mu);
    while (*left) pthread_cond_wait(&wq_done, &wq_mu);
    pthread_mutex_unlock(&wq_mu);
}

/* limbs [lo, lo + len) of y into the .txt: the top limb now, the rest queued for the
   writers (p must stay until *left is back to 0) */
static void txt_emit_async(txt_sink *s, const ulong *p, slong lo, slong len, int *left)
{
    slong nreg = s->ntop - 1, e = lo + len < nreg ? lo + len : nreg;
    if (lo < e) {
        pthread_mutex_lock(&wq_mu);
        if (!wq_up) {
            for (int i = 0; i < TXT_WRITERS; i++) {
                pthread_t th;
                if (pthread_create(&th, NULL, txt_writer, NULL)) fatal("pthread_create");
                pthread_detach(th);
            }
            wq_up = 1;
        }
        for (slong j0 = lo; j0 < e; j0 += TXT_CHUNK) {
            wjob *w = malloc(sizeof *w);
            if (!w) fatal("out of memory");
            *w = (wjob){ NULL, s, p, lo, j0, j0 + TXT_CHUNK < e ? j0 + TXT_CHUNK : e, left };
            *wq_tail = w;
            wq_tail = &w->next;
            ++*left;
        }
        pthread_cond_broadcast(&wq_cv);
        pthread_mutex_unlock(&wq_mu);
    }
    for (slong j = lo > nreg ? lo : nreg; j < lo + len; j++) {
        ulong v = p[j - lo];
        if (j == nreg) {
            char top[24];
            int t = snprintf(top, sizeof top, "%llu", (unsigned long long)v);
            if (v == 0 || t != s->t) s->bad = 1;
            else {
                txt_hash(top, (size_t)t, s->D, 0);
                write_at(s->fd, top, (size_t)t, 0);
            }
            s->top_seen = 1;
        } else if (v)
            s->bad = 1;
    }
}

/* y * b in 2^d FFTs: pieces of s limbs of y against b in m chunks of c, s + c = 2^d, the
   most of y per FFT that fits in room. returns m, 0 if none fits */
static int stream_plan(slong bn, int d, size_t room, slong *s, slong *c)
{
    int best = 0;
    double most = 0;
    for (int m = 1; m <= 32; m++) {
        slong cm = (bn + m - 1) / m, t = ((slong)1 << d) - cm;
        if (t <= 0 || t < cm / 4) continue;   /* pieces much shorter than the chunks waste the FFT */
        /* the product with its inputs and output, the other output buffer and the tail; with
           chunks, also the piece's whole product to add them into */
        size_t need = mul_bytes(t, cm) + (size_t)(t + 2 * bn + 1) * sizeof(ulong)
                      + (m > 1 ? (size_t)(t + bn) * sizeof(ulong) : 0);
        if (need > room) continue;
        if ((double)t / m > most) {
            most = (double)t / m;
            best = m;
            *s = t;
            *c = cm;
        }
    }
    return best;
}

/* stream_mul's cost with one chunk and pieces of s limbs (the top one what's left), in
   lop_cost's units (~13 ns a limb here): b's transform (truncated, so by its length), the
   products, the carries between pieces (~0.02 a limb of b, dec_add_par's), and for the
   .txt what's still to write after the last product: the top piece's text and the tail's,
   and the piece before's as far as the top one's product doesn't cover it. ~0.45 a limb, the disk's pace here (btrfs zstd on
   LUKS takes ~3.4 GB/s of digits). The top piece uses b's transform only if it fills over
   half of it, else it's a whole fz_mul */
static double stream_cost(slong nr, slong bn, slong s, int txt)
{
    int L = (int)n_clog2(n_cdiv((ulong)(s + bn - 1), BLK_SZ) * BLK_SZ);
    slong np = (nr + s - 1) / s, top = nr - (np - 1) * s;
    int fits = 2 * n_cdiv((ulong)(top + bn - 1), BLK_SZ) * BLK_SZ > ((ulong)1 << L);
    double last = (fits ? 1 : 1.55) * (double)(top + bn), w = txt ? 0.45 : 0;
    double tail = w * (double)(top + bn) + (np > 1 && w * (double)s > last ? w * (double)s - last : 0);
    return 0.3 * (double)(s + bn) + (double)(np - 1) * (double)(s + bn) + last + 0.02 * (double)np * (double)bn + tail;
}

/* the cheapest piece length for one chunk in a 2^d FFT that fits in room (d <= 28), 0 if
   none, of: the pieces filling it, the top one what's left; as even as can be; or if the
   top one's too short to use b's transform, just long enough to. (more pieces than need
   be measured slower at 1e9: 5 at 2^27, 4 even and a short top one, 0.4 s behind 4) */
static slong stream_size(slong nr, slong bn, size_t room, int txt)
{
    double best = 1e300;
    slong bs = 0;
    for (int d = 28; d >= 18; d--) {
        slong t, c;
        if (stream_plan(bn, d, room, &t, &c) != 1 || !dec_fz(t > bn ? t : bn, t > bn ? bn : t, nthreads))
            continue;
        slong np = (nr + t - 1) / t, mt = ((slong)1 << (d - 1)) - bn + 2 * BLK_SZ;
        slong cand[3] = { t < nr ? t : nr, (nr + np - 1) / np,
                          np > 1 && nr - (np - 1) * t < mt ? (nr - mt) / (np - 1) : 0 };
        for (int i = 0; i < 3; i++) {
            if (cand[i] < 1 || cand[i] > t) continue;
            double cs = stream_cost(nr, bn, cand[i], txt);
            if (cs < best) {
                best = cs;
                bs = cand[i];
            }
        }
    }
    return bs;
}

/* a[0, an) += b[0, bn) in place (an >= bn), returns the carry out: b's chunks added in
   parallel, then each chunk's carry into the next in order, which stops at the first limb
   short of B - 1 (nearly always the first). a chunk can't carry out both its own and one
   passed through it. must run in a task */
static ulong dec_add_par(ulong *a, slong an, const ulong *b, slong bn)
{
    const slong C = 1 << 20;
    slong nc = (bn + C - 1) / C;
    if (nc < 4) return radix_add(a, a, an, b, bn, DEC);
    unsigned char *cy = malloc(nc);
#pragma omp taskloop num_tasks(tl_tasks((long)nc)) default(shared)
    for (slong c = 0; c < nc; c++) {
        slong l = bn - c * C < C ? bn - c * C : C;
        cy[c] = (unsigned char)radix_add(a + c * C, a + c * C, l, b + c * C, l, DEC);
    }
    ulong in = 0;
    for (slong c = 0; c <= nc; c++) {           /* c == nc: past b, up a */
        slong i = c < nc ? c * C : bn, end = c < nc ? (c + 1 < nc ? i + C : bn) : an;
        for (; in && i < end; i++) {
            if (a[i] != DEC_B - 1) {
                a[i]++;
                in = 0;
            } else a[i] = 0;
        }
        if (c < nc) in += cy[c];
    }
    free(cy);
    return in;
}

static slong stream_mul(vec *out, const vec *R, uint64_t pend, const dnum *b, txt_sink *txt)
{
    double ps = now();
    slong bn = b->n, nr = R->n, s = 0, c = bn;
    size_t room = room_now();
    int m = 0;
    for (int d = 28; d >= 18 && !m; d--)
        m = stream_plan(bn, d, room, &s, &c);
    if (!m) {
        if (((slong)1 << 27) - bn >= bn / 4) m = 1, s = ((slong)1 << 27) - bn, c = bn;
        else m = stream_plan(bn, 28, SIZE_MAX, &s, &c);
        fprintf(stderr, "  (stream_mul: short on memory, going ahead with pieces of %ld x %d chunk%s)\n",
                (long)s, m, m > 1 ? "s" : "");
    }
    slong sc = m == 1 && !stream_cap ? stream_size(nr, bn, room, txt != NULL) : 0;
    if (sc) s = sc;
    else if (bn < (1 << 22) && s > (1 << 24)) s = 1 << 24;
    if (stream_cap && s > stream_cap) s = stream_cap;
    if (stream_chunk && c > stream_chunk) {
        m = (int)((bn + stream_chunk - 1) / stream_chunk);
        c = (bn + m - 1) / m;
    }
    if (s > nr) s = nr;
    /* every piece is times the same b: with one chunk, fz makes b's transform once */
    fz_pre FP = { .B = NULL };
    if (m == 1 && dec_fz(s > bn ? s : bn, s > bn ? bn : s, nthreads)) {
        ulong zmax = (ulong)(s + bn - 1);
        fz_pre_init(&FP, b->d, (ulong)bn, n_clog2(n_cdiv(zmax, BLK_SZ) * BLK_SZ), zmax, nthreads);
    }
    uint64_t g = 1, u = 1, pre = 0;
    if (pend > 1) split_d(pend, &g, &u);
    int direct = pend == 1 && R->p;
    ulong *zb = direct ? NULL : dec_alloc(s + 1), *T = m > 1 ? dec_alloc(s + c) : NULL;
    /* tail: the last piece's product past its own limbs, to add into the next (it stays
       where it is, in the other buffer, until then) */
    ulong *P[2] = { dec_alloc(s + bn), dec_alloc(s + bn) }, *tail0 = calloc(bn, sizeof *tail0), *tail = tail0;
    int cur = 0, left[2] = { 0, 0 };
    double pt0 = now(), pt_mul = 0, pt_wait = 0, pt_add = 0;
    slong len, np = (nr + s - 1) / s, step = np >= 10 ? np / 10 : 1, pc = 0;
    char tb[32];
    for (slong lo = 0; lo < nr; lo += len) {
        if (nr > leaf_max && pc++ % step == 0)
            fprintf(stderr, "  [%10s]   piece %ld/%ld (%ld limbs each, Q_k in %d)\n", fmt_time(now() - ooc_t0, tb),
                    (long)pc, (long)np, (long)s, m);
        len = nr - lo < s ? nr - lo : s;
        const ulong *z;
        if (direct) z = R->p + lo;
        else {
            vec_rd_par(R, lo, pend > 1 ? len + 1 : len, zb);
            if (pend > 1) {
                ulong xl = zb[len];
                uint64_t p1 = div_u(zb, zb, len + 1, u, pre);
                pre = (p1 + u - xl % u) % u;
                if (lo == 0 && zb[0] % g) fatal("stream_mul: not divisible (g)");
                div_g(zb, len, g, zb[len]);
            }
            z = zb;
        }
        slong zn = len;
        while (zn > 0 && z[zn - 1] == 0) zn--;
        ulong *Pc = P[cur];
        double pa = now();
        if (txt) txt_wait(&left[cur]);          /* Pc's last text out before it's overwritten */
        double pa2 = now();
        pt_wait += pa2 - pa;
        pa = pa2;
        if (m == 1) {
            if (zn && FP.B && fz_pre_fits(&FP, (ulong)zn)) fz_mul_pre(Pc, z, (ulong)zn, &FP, nthreads);
            else if (zn) dec_mul_n(Pc, z, zn, b->d, bn, nthreads);
            memset(Pc + (zn ? zn + bn : 0), 0, (size_t)(zn ? len - zn : len + bn) * sizeof(ulong));
        } else {                               /* chunk by chunk, each added in at its place */
            memset(Pc, 0, (size_t)(len + bn) * sizeof(ulong));
            for (slong j0 = 0; zn && j0 < bn; j0 += c) {
                slong cn = bn - j0 < c ? bn - j0 : c;
                while (cn > 0 && b->d[j0 + cn - 1] == 0) cn--;
                if (!cn) continue;
                dec_mul_n(T, z, zn, b->d + j0, cn, nthreads);
                if (radix_add(Pc + j0, Pc + j0, len + bn - j0, T, zn + cn, DEC)) fatal("stream_mul: chunk carry");
            }
        }
        double pb = now();
        if (lo && dec_add_par(Pc, len + bn, tail, bn)) fatal("stream_mul: carry");
        tail = Pc + len;
        double pc_ = now();
        if (txt) txt_emit_async(txt, Pc, lo, len, &left[cur]);
        else {
#pragma omp taskwait
            slong l0 = lo, l1 = len;
#pragma omp task default(shared) firstprivate(Pc, l0, l1)
            vec_wr_par(out, l0, l1, Pc);
        }
        pt_mul += pb - pa;
        pt_add += pc_ - pb;
        pt_wait += now() - pc_;
        cur ^= 1;
    }
    double pd = now();
#pragma omp taskwait
    if (txt) {
        txt_emit_async(txt, tail, nr, bn, &left[cur]);
        txt_wait(&left[0]);
        txt_wait(&left[1]);
    }
    if (prof && (nr > leaf_max || getenv("STREAM_PROF")))
        fprintf(stderr, "      (stream_mul: %ld x %ld limbs in %ld piece%s of %ld at 2^%d, set up %.3f s, products %.3f s, carries %.3f s, waiting on the writes %.3f s, the last write %.3f s)\n",
                (long)nr, (long)bn, (long)np, np > 1 ? "s" : "", (long)s, FP.B ? (int)FP.G.L : 0,
                pt0 - ps, pt_mul, pt_add, pt_wait, now() - pd);
    fz_pre_clear(&FP);
    if (pend > 1 && pre != 0) fatal("stream_mul: not divisible (u)");
    if (!txt) vec_wr(out, nr, bn, tail);
    free(zb);
    free(T);
    free(P[0]);
    free(P[1]);
    free(tail0);
    slong on = nr + bn;
    if (!txt)
        while (on > 1 && vec_get1(out, on - 1) == 0) on--;
    return on;
}

/* ---------- the chain ---------- */

/* the Toom sizes for a fused square of n limbs: fewest leaves, then the most RAM left */
static int fused_plan(slong n, size_t room, int *k2)
{
    int best = 0, bl = 1 << 30;
    for (int k1 = 2; k1 <= 5; k1++) {
        if (force_k1 && k1 != force_k1) continue;
        slong sub = (n + k1 - 1) / k1 + 1;
        int kk = sub <= leaf_max ? 1 : force_k2 ? force_k2 : toom_k_for(sub);
        if (!kk) continue;
        slong leaf = kk == 1 ? sub : (sub + kk - 1) / kk + 1;
        size_t need = kk == 1 ? leaf_bytes(leaf) : (size_t)(2 * sub + 1) * sizeof(ulong) + leaf_bytes(leaf);
        if (need > room && !force_k1) continue;
        int leaves = (2 * k1 - 1) * (kk == 1 ? 1 : 2 * kk - 1);
        if (leaves <= bl) {
            bl = leaves;
            best = k1;
            *k2 = kk == 1 ? 0 : kk;
        }
    }
    if (!best) {                  /* two levels short on memory or too few: nest deeper */
        best = force_k1 ? force_k1 : 5;
        *k2 = force_k2 ? force_k2 : 5;
    }
    return best;
}

/* ---------- folding the bottom Q_k ----------
   The chain's dearest multiplies are its last: Q_1 goes into a y half n!'s length, Q_2
   into one a quarter... (2.4, 1.2, 0.5 s at 1e9). R = prod_{j<kf} Q_j^(2^j), made up front
   in products of R's own length, leaves steps 1..kf-1 squares only, and R goes in last in
   Q_0's place, which costs little more: the last multiply's FFTs are about as long either
   way, and the squares get shorter by R. (1e9: 23.7 s folded to kf = 4, 25.9 not; R's
   1.8 s.) kf comes from a model of it all in ns: fz's own times (fz_ns) for the squares
   and R's products, y * Q_k in pieces (lop) at ~10.5 ns a limb of output, and
   stream_cost (~13 ns its unit) for the last multiply into the .txt. what decides it at
   1e9 is that the squares at steps 2, 1, 0 fill 0.736 of their transforms folded to 4
   and 0.767 to 3: past 3/4 each costs ~14% more. */

/* fz's time for a product of z limbs (sq: a square) in ns, fitted on a 5800X at 16 threads
   (2^22..2^29 points, ~1% off): per point of the 2^L transform; from 2^24, more per point
   once z is past 3/4 of it (FLINT's truncated column transforms, forward and inverse, then
   do another quarter in full); and per limb, more as L outgrows the caches. In the chain
   they come out ~10% slower than alone (fresh output pages, the twiddles built alongside). */
static double fz_ns(double z, int sq)
{
    static const double sl[2][8] = { { 5.8, 6.1, 6.5, 8.6, 9.4, 11.0, 12.6, 14.2 },    /* L <= 24 .. >= 31 */
                                     { 3.9, 3.95, 4.35, 4.42, 4.99, 6.38, 7.8, 9.2 } };
    int L = (int)ceil(log2(z > 2 ? z : 2));
    double N = ldexp(1, L), c = N * (sq ? 2.05 : 3.0) + z * sl[sq][L < 24 ? 0 : L > 31 ? 7 : L - 24];
    if (L >= 24 && z > 0.75 * N) c += N * (sq ? 0.75 : 1.1);
    return 1.1 * c;
}

/* y * Q_k (y the longer) in pieces against Q_k's transform: ~10.5 ns a limb of output
   (2^21..2^24 pieces alone; slower in the chain beside the twiddles' build, 1.0-1.5x),
   ~10% more a doubling past 2^26 limbs */
static double lop_ns(double z)
{
    double g = log2(z > 2 ? z : 2);
    return 10.5 * z * (g > 26 ? 1 + 0.1 * (g - 26) : 1);
}

/* log_B d, B = 10^18: its length in limbs, less what its top limb doesn't fill */
static double dn_lg(const dnum *d)
{
    double top = (double)d->d[d->n - 1] + (d->n > 1 ? (double)d->d[d->n - 2] / (double)DEC_B : 0);
    return (double)(d->n - 1) + log(top >= 1 ? top : 1) / log((double)DEC_B);
}

/* the chain's time from the top with Q_0..Q_{kf-1} folded (kf < 2: none) in ns, lg[k] =
   log_B D[k] (lengths by limb counts would be off: a 1-limb square is 1 limb at the top).
   *y1 gets y's length at step 1, *rn R's. stream: the last multiply goes into the .txt */
static double fold_cost(const double *lg, int K, int kf, int stream, size_t room, double *y1, double *rn)
{
    double c = 0, r = lg[kf >= 2 ? kf - 1 : 0];
    for (int j = kf - 2; j >= 0; j--) {        /* R = R^2 Q_j */
        c += fz_ns(2 * r, 1);
        r = 2 * r + lg[j];
        c += fz_ns(r, 0);
    }
    double y = lg[K - 1];
    for (int k = K - 2; k >= 1; k--) {
        c += fz_ns(2 * y, 1);
        y *= 2;
        if (k >= kf && lg[k] > 0) {
            y += lg[k];
            c += lop_ns(y);
        }
    }
    *y1 = y;
    *rn = r;
    c += fz_ns(2 * y, 1);
    if (stream && 2 * y + r >= (double)stream_last_min) {
        slong s = stream_size((slong)(2 * y), (slong)r, room, 1);
        return s ? c + 13 * stream_cost((slong)(2 * y), (slong)r, s, 1) : 1e300;
    }
    return c + (2 * y >= 2 * r ? lop_ns(2 * y + r) : fz_ns(2 * y + r, 0));
}

/* how many Q_k to fold: the cheapest by fold_cost, only while the chain stays in RAM up
   to its last step (y at step 1 a leaf) - past that R would want its own out-of-memory
   plan, and the stream's chunks for an R that size (--fold forces it, for testing) */
static int fold_pick(const dnum *D, int K, int stream)
{
    if (fold_force >= 0) return fold_force < K - 1 ? fold_force : K - 1;
    if (K < 3 || ooc_fused || ooc_files) return 0;
    double lg[64], y1, rn;
    for (int k = 0; k < K; k++) lg[k] = dn_lg(D + k);
    size_t room = room_now();
    double best = fold_cost(lg, K, 0, stream, room, &y1, &rn);
    int kf = 0;
    if (y1 + 1 > (double)leaf_max) return 0;
    if (prof) fprintf(stderr, "      (folding: none %.3g", best * 1e-9);
    for (int f = 2; f < K && f <= 16; f++) {
        double c = fold_cost(lg, K, f, stream, room, &y1, &rn);
        if (rn + 1 > (double)leaf_max) break;
        if (prof) fprintf(stderr, ", %d %.3g", f, c * 1e-9);
        if (c < best) {
            best = c;
            kf = f;
        }
    }
    if (prof) fprintf(stderr, " s by the model)\n");
    return kf;
}

/* the twiddles for the chain's last FFTs, built while the chain runs. FLINT builds them a
   level at a time behind its lock on one thread, page fault by page fault (~0.2 s to
   depth 28, 0.4 more to 29 at 1e9), which otherwise holds up the other threads at the
   step that first wants them. a level at a time, so a product that wants a shallower one
   than is being built waits for that level only. (fz makes the deepest levels' itself
   from 2^fz_tg_L, so that's for --no-twgen: the rest are built by then) */
static double tw_ahead_t[2];                     /* --prof: when it started and finished */
static void *tw_ahead(void *arg)
{
    ulong L = (ulong)(uintptr_t)arg;
    tw_ahead_t[0] = now();
    for (ulong l = fz_R->ffts[FZ_NP - 1].w2tab_depth + 1; l <= L; l++) fz_fit(l);
    tw_ahead_t[1] = now();
    return NULL;
}

/* the depth of y_1's square (one FFT, y_1 a leaf), y_1 = prod_{k>=1} D[k]^(2^(k-1)) from
   the D's top limbs: the shallower of the two if it's that close to a power of two; 0 if
   it's not fz's */
static ulong tw_depth_last(const dnum *D, int K)
{
    double lg = 0;                             /* log_B y_1 */
    for (int k = 1; k < K; k++) lg += ldexp(dn_lg(D + k), k - 1);
    slong yn = (slong)lg + 1;
    if (yn > leaf_max || !dec_fz(yn, yn, nthreads)) return 0;
    ulong L0 = n_clog2(n_cdiv((ulong)(2 * yn - 3), BLK_SZ) * BLK_SZ);
    ulong L1 = n_clog2(n_cdiv((ulong)(2 * yn + 1), BLK_SZ) * BLK_SZ);
    return L0 < L1 ? L0 : L1;
}

/* y = n! / 10^z in radix 10^18. 2^(v2-z) goes in bit by bit, bit k into Q_k, so it costs
   nothing; there can be one more bit than there are Q_k. Uses up S->D. If y gets too big
   for RAM its digits go straight into txt (returns 1) instead of into *y. */
static int chain_dec(dnum *y, qset *S, uint64_t n, txt_sink *txt)
{
    uint64_t e2 = n - __builtin_popcountll(n) - legendre(n, 5);
    dnum *D = S->D;
    int K = S->K, in_txt = 0;
    while (K < 64 && (e2 >> K)) K++;
    for (int k = 0; k < K; k++) {
        if (k >= S->K) {                      /* past the last Q_k */
            D[k].d = malloc(sizeof *D[k].d);
            D[k].d[0] = 1;
            D[k].n = 1;
        }
        if ((e2 >> k) & 1) {
            D[k].d = realloc(D[k].d, (D[k].n + 1) * sizeof *D[k].d);
            ulong cy = radix_add(D[k].d, D[k].d, D[k].n, D[k].d, D[k].n, DEC);
            D[k].d[D[k].n] = cy;
            D[k].n += cy != 0;
        }
    }
    dn_free(y);
    if (K == 0) {
        y->d = malloc(sizeof *y->d);
        y->d[0] = 1;
        y->n = 1;
        free(D);
        S->D = NULL;
        return 0;
    }
    char tb[32];
    int kf = fold_pick(D, K, txt && txt->sure);
    if (fz_on && arena_on) {              /* the products come one at a time from here */
        fz_arena_room(mem_spare);
        fz_arena(1);
    }
    if (kf >= 2) {               /* R = prod_{j<kf} D[j]^(2^j) into D[0]; D[1..kf-1] become 1 */
        double tr = now();
        dnum R = D[kf - 1];
        D[kf - 1].d = NULL;
        D[kf - 1].n = 0;
        for (int j = kf - 2; j >= 0; j--) {
            dec_mul(&R, &R, &R, nthreads);
            dec_mul(&R, &R, &D[j], nthreads);
            dn_free(&D[j]);
        }
        D[0] = R;
        for (int j = 1; j < kf; j++) {
            D[j].d = malloc(sizeof *D[j].d);
            D[j].d[0] = 1;
            D[j].n = 1;
        }
        if (prof || D[0].n > leaf_max / 8)
            fprintf(stderr, "  [%10s] Q_0..Q_%d folded into one: %ld limbs in %.3f s\n",
                    fmt_time(now() - ooc_t0, tb), kf - 1, (long)D[0].n, now() - tr);
    }
    pthread_t tw_th;
    int tw_on = 0;
    ulong tw_L = fz_on ? fz_tw_depth(tw_depth_last(D, K)) : 0, tw_L0 = 0;
    if (tw_L >= 24 && tw_L > (tw_L0 = fz_R->ffts[FZ_NP - 1].w2tab_depth))
        tw_on = !pthread_create(&tw_th, NULL, tw_ahead, (void *)(uintptr_t)tw_L);
    *y = D[K - 1];
    D[K - 1].d = NULL;
    vec Y = { 0 };                 /* y once it's past a leaf: RAM or file */
    int big = 0;
    for (int k = K - 2; k >= 0; k--) {
        slong yn = big ? Y.n : y->n, bn = D[k].n;
        /* the last multiply goes into the .txt piece by piece, the writing under the
           multiplying, when the digit count is sure (else it's checked after) */
        int last = k == 0 && txt && txt->sure && 2 * yn + bn >= stream_last_min;
        if (!big && yn <= leaf_max && !last && !(ooc_fused && 2 * yn + bn > leaf_max)) {
            double t1 = now();
            dec_mul(y, y, y, nthreads);
            double t2 = now();
            lop_np = 0;
            if (D[k].n > 1 || D[k].d[0] != 1)      /* (1 where folded) */
                dec_mul(y, y, &D[k], nthreads);
            if (prof) {
                char lp[48] = "";
                if (lop_np) snprintf(lp, sizeof lp, " (%d pieces at 2^%d)", lop_np, lop_L);
                fprintf(stderr, "  [%10s] step %d: square of %ld limbs %.3f s, times %ld limbs %.3f s%s\n",
                        fmt_time(now() - ooc_t0, tb), k, (long)yn, t2 - t1, (long)bn, now() - t2, lp);
            }
            dn_free(&D[k]);
            continue;
        }
        if (!big) {
            prof_fz("the chain in RAM");
            Y = (vec){ y->d, -1, 0, y->n, 1 };
            y->d = NULL;
            y->n = 0;
            big = 1;
        }
        double ts = now();
        /* the square: acc in RAM if it fits, else fused */
        vec R;
        uint64_t pend = 1;
        size_t room = room_now() + (Y.p ? (size_t)yn * sizeof(ulong) : 0);
        int ka = toom_k_for(yn);
        if (yn <= leaf_max ||
            (!ooc_fused && ka && (size_t)(2 * yn + 1) * sizeof(ulong) + leaf_bytes((yn + ka - 1) / ka + 1) <= room)) {
            fprintf(stderr, "  [%10s] square of %ld limbs in RAM (Toom-%d)\n",
                    fmt_time(now() - ooc_t0, tb), (long)yn, yn <= leaf_max ? 1 : ka);
            slong rn;
            ulong *sq = sqr_ram(&Y, 1, &rn, force_k1);
            R = (vec){ sq, -1, 0, rn, 1 };
            prof_fz("the square");
        } else {
            int k2 = 0, k1 = fused_plan(yn, room, &k2);
            if (!k1) fatal("no Toom plan fits in memory");
            fprintf(stderr, "  [%10s] square of %ld limbs through files (Toom-%d x Toom-%d)\n",
                    fmt_time(now() - ooc_t0, tb), (long)yn, k1, k2 ? k2 : 1);
            sqr_fused(&R, &Y, k1, k2, &pend);
        }
        /* times D[k]: in place in RAM if there's room, to a file if not, to the .txt last */
        slong on;
        size_t need = (size_t)(R.n + bn) * sizeof(ulong) + mul_bytes(((slong)1 << 27) - bn > bn ? ((slong)1 << 27) - bn : bn, bn);
        int to_txt = k == 0 && txt && (last || !R.p || need > room_now() + (size_t)R.n * sizeof(ulong) || ooc_fused);
        if (to_txt) {
            fprintf(stderr, "  [%10s] times Q_0 (%ld limbs) into the .txt\n", fmt_time(now() - ooc_t0, tb), (long)bn);
            stream_mul(NULL, &R, pend, &D[k], txt);
            prof_fz("the last multiply");
            vec_free(&R);
            in_txt = 1;
        } else if (bn == 1 && D[k].d[0] == 1 && pend == 1)
            Y = R;                                 /* folded */
        else if (R.p && !ooc_files && need <= room_now() + (size_t)R.n * sizeof(ulong)) {
            ulong *p = realloc(R.p, (size_t)(R.n + bn) * sizeof *p);
            if (!p) fatal("out of memory");
            R.p = p;
            vec out = R;
            out.n = R.n + bn;
            out.own = 0;
            on = stream_mul(&out, &R, pend, &D[k], NULL);
            Y = (vec){ p, -1, 0, on, 1 };
        } else {
            vec out = vec_file(R.n + bn);
            on = stream_mul(&out, &R, pend, &D[k], NULL);
            vec_free(&R);
            out.n = on;
            Y = out;
        }
        dn_free(&D[k]);
        fprintf(stderr, "  [%10s] step %d done in %s (%s)\n", fmt_time(now() - ooc_t0, tb), k,
                fmt_time(now() - ts, tb + 16), in_txt ? "in the .txt" : Y.p ? "RAM" : "file");
    }
    if (big && !in_txt) {
        if (!Y.p) {                            /* only when testing: bring it back */
            ulong *p = dec_alloc(Y.n);
            vec_rd_par(&Y, 0, Y.n, p);
            vec_free(&Y);
            Y = (vec){ p, -1, 0, Y.n, 1 };
            y->d = p;
        } else y->d = Y.p;
        y->n = Y.n;
    }
    if (tw_on) {
        pthread_join(tw_th, NULL);
        if (prof)
            fprintf(stderr, "      (twiddles from depth %lu to %lu built alongside, from %s for %.3f s)\n",
                    (unsigned long)tw_L0, (unsigned long)tw_L, fmt_time(tw_ahead_t[0] - ooc_t0, tb),
                    tw_ahead_t[1] - tw_ahead_t[0]);
    }
    fz_arena(0);
    free(D);
    S->D = NULL;
    return in_txt;
}

/* testing: A^2 * b for random A, b every way there is, against FLINT in one go */
static int ooc_selftest(slong n, slong bn, int pattern)
{
    flint_rand_t st;
    flint_rand_init(st);
    ulong *a = dec_alloc(n), *b = dec_alloc(bn);
    for (slong i = 0; i < n; i++)
        a[i] = pattern == 1 ? DEC_B - 1 : pattern == 2 ? (i % 997 == 0 ? 7 : 0) : n_randint(st, DEC_B);
    if (pattern == 3) {                       /* blocks nearly equal: evaluations near zero */
        slong h = (n + 3) / 4;
        for (slong i = h; i < n; i++) a[i] = a[i % h];
    }
    a[n - 1] = a[n - 1] ? a[n - 1] : 1;
    for (slong i = 0; i < bn; i++)            /* sparse too for 2: whole chunks of b zero */
        b[i] = pattern == 2 && i % 211 ? 0 : n_randint(st, DEC_B);
    b[bn - 1] |= 1;
    ulong *sq = dec_alloc(2 * n), *ref = dec_alloc(2 * n + bn);
    dec_mul_n(sq, a, n, a, n, nthreads);
    slong sn = 2 * n - (sq[2 * n - 1] == 0);
    dec_mul_n(ref, sq, sn, b, bn, nthreads);
    slong refn = sn + bn - (ref[sn + bn - 1] == 0);
    int ok = 1;
    if (fz_on && arena_on) {
        fz_arena_room(mem_spare);
        fz_arena(1);
    }

    /* acc in RAM */
    vec A = vec_ram(n);
    memcpy(A.p, a, n * sizeof *a);
    slong rn;
    ulong *r = sqr_ram(&A, 1, &rn, force_k1);
    int good = rn == sn && !memcmp(r, sq, sn * sizeof *r);
    fprintf(stderr, "  acc square:      %s\n", good ? "OK" : "MISMATCH");
    ok &= good;
    free(r);

    /* fused, from a file, then streamed to a file */
    vec F = vec_file(n);
    vec_wr(&F, 0, n, a);
    int k2 = 0, k1 = force_k1 ? force_k1 : fused_plan(n, room_now(), &k2);
    if (force_k2) k2 = force_k2;
    vec R;
    uint64_t pend;
    sqr_fused(&R, &F, k1, k2, &pend);
    dnum bd = { b, bn };
    vec out = vec_file(R.n + bn);
    slong on = stream_mul(&out, &R, pend, &bd, NULL);
    ulong *o = dec_alloc(on);
    vec_rd(&out, 0, on, o);
    good = on == refn && !memcmp(o, ref, refn * sizeof *o);
    fprintf(stderr, "  fused Toom-%d x %d, stream (d = %llu): %s\n", k1, k2, (unsigned long long)pend, good ? "OK" : "MISMATCH");
    ok &= good;
    free(o);
    vec_free(&out);

    /* the same square again, streamed into a .txt */
    F = vec_file(n);
    vec_wr(&F, 0, n, a);
    sqr_fused(&R, &F, k1, k2, &pend);
    char top[24];
    size_t D = (size_t)snprintf(top, sizeof top, "%llu", (unsigned long long)ref[refn - 1]) + 18 * (size_t)(refn - 1);
    char name[4200];
    snprintf(name, sizeof name, "%s/selftest.txt", scratch_dir());
    int fd = open(name, O_RDWR | O_CREAT | O_TRUNC, 0600);
    unlink(name);
    txt_sink ts;
    txt_init(&ts, fd, D);
    stream_mul(NULL, &R, pend, &bd, &ts);
    vec_free(&R);
    char *got = malloc(D), *want;
    read_at(fd, got, D, 0);
    int fd2 = open(scratch_dir(), O_TMPFILE | O_RDWR, 0600);
    dnum rd = { ref, refn };
    write_dec(fd2, &rd);
    want = malloc(D);
    read_at(fd2, want, D, 0);
    good = !ts.bad && ts.top_seen && !memcmp(got, want, D);
    fprintf(stderr, "  into the .txt:   %s\n", good ? "OK" : "MISMATCH");
    ok &= good;
    close(fd);
    close(fd2);
    free(got);
    free(want);
    free(a);
    free(b);
    free(sq);
    free(ref);
    fz_arena(0);
    flint_rand_clear(st);
    return ok;
}
#endif

/* ======================================================================
 * II.8  decimal conversion, for a binary y  (GMP build, --convert)
 * ====================================================================== */

static struct {
    int fd;                   /* the .txt */
    size_t L;                 /* leaf size in digits, a multiple of 64 */
    int T;                    /* levels */
    mpz_t *F;                 /* F[i] = 5^(L * 2^i) */
    mpz_t *MU;                /* MU[i] ~= 2^K[i] / F[i], only for the top few levels */
    mp_bitcnt_t *K;
    int *mu_ok;               /* level uses Barrett */
    int *mu_ready;            /* ...and its reciprocal exists */
    int *gone;                /* bit 0: F[i] freed, bit 1: MU[i] freed */
    int derive_next;          /* next level to derive (from derive_next + 1), under derive_lock */
    omp_lock_t derive_lock;
    size_t *splits;           /* divisions finished per node level, to free F/MU early */
    size_t leaves_total, leaves_done, progress_step;
    int handoff;              /* FLINT build: subtrees at this depth go to FLINT's converter */
    double t0;
} CV;

static __thread char *leafbuf;
static __thread size_t leafcap;

static void fill_zeros(int64_t lo, int64_t hi)
{
    if (lo < 0) lo = 0;
    while (hi > lo) {
        size_t k = (size_t)(hi - lo) < sizeof zbuf ? (size_t)(hi - lo) : sizeof zbuf;
        zbuf_fit(k);
        write_at(CV.fd, zbuf, k, (uint64_t)lo);
        lo += (int64_t)k;
    }
}

/* the z trailing zeros after D digits, and the newline */
static __attribute__((unused)) void write_zeros(int fd, size_t D, uint64_t z)
{
    const size_t C = 1 << 24;
#pragma omp taskloop num_tasks(tl_tasks((long)((z + C - 1) / C)))
    for (size_t j = 0; j < (z + C - 1) / C; j++) {
        size_t lo = j * C, l = lo + C > z ? z - lo : C;
        fill_zeros((int64_t)(D + lo), (int64_t)(D + lo + l));
    }
    write_at(fd, "\n", 1, D + z);
}

static void leaves_done(size_t k)
{
    size_t d = __atomic_add_fetch(&CV.leaves_done, k, __ATOMIC_RELAXED);
    if ((d - k) / CV.progress_step != d / CV.progress_step || d == CV.leaves_total) {
        double pct = 100.0 * d / CV.leaves_total;
        char tb[32];
#pragma omp critical(progress)
        fprintf(stderr, "\r      leaves written: %5.1f%%  (%s)   ", pct, fmt_time(now() - CV.t0, tb));
    }
}

#ifdef USE_FLINT
/* a whole subtree through FLINT's radix conversion, par threads. That needs 15-45x the
   input in scratch (more with more threads), so it goes through the budget too. */
static void conv_flint(mpz_srcptr a, int64_t end, size_t width, int par)
{
    double in = (double)mpz_size(a) * sizeof(mp_limb_t), est = in * (20.0 + 1.5 * par);
    size_t got = mem_limit && est >= mem_track_min ? mem_get((size_t)est, (size_t)est) : 0;
    fmpz_t f;
    fmpz_init(f);
    fmpz_set_mpz(f, a);
    _flint_set_num_workers(par > 1 ? par - 1 : 0);
    char *s = fmpz_get_str(NULL, 10, f);
    _flint_set_num_workers(0);
    flint_trim();
    fmpz_clear(f);
    size_t len = strlen(s);
    if ((int64_t)len > end) fatal("digit count underestimated");
    fill_zeros(end - (int64_t)width, end - (int64_t)len);
    write_at(CV.fd, s, len, (uint64_t)(end - (int64_t)len));
    flint_free(s);
    if (got) mem_put(got);
}
#endif

/* a (< 10^width) as exactly width digits, zero-padded, into out[end-width, end) clipped at 0 */
static void conv_leaf(mpz_srcptr a, int64_t end, size_t width)
{
    if (width + 2 > leafcap) {
        free(leafbuf);
        leafcap = width + 66;
        leafbuf = malloc(leafcap);
    }
    char *b = leafbuf;
    size_t len = 0;
    if (mpz_sgn(a)) {
        size_t est = mpz_sizeinbase(a, 10), st = width + 1 - est;   /* est is len or len + 1 */
        mpz_get_str(b + st, 10, a);
        len = strlen(b + st);
        if (len > width) fatal("leaf too big");
        memmove(b + width - len, b + st, len);
    }
    memset(b, '0', width - len);
    int64_t lo = end - (int64_t)width;
    if (lo < 0) {
        for (int64_t i = 0; i < -lo; i++)
            if (b[i] != '0') fatal("digit count underestimated");
        b += -lo;
        width -= (size_t)-lo;
        lo = 0;
    }
    write_at(CV.fd, b, width, (uint64_t)lo);
}

static int level_done(int lvl)
{
    return __atomic_load_n(&CV.splits[lvl], __ATOMIC_ACQUIRE) == (size_t)1 << (CV.T - lvl);
}

static int ready(int i) { return !CV.mu_ok[i] || __atomic_load_n(&CV.mu_ready[i], __ATOMIC_ACQUIRE); }

/* free F[i] and MU[i] once nothing needs them any more (caller holds derive_lock):
   F[i] divides at node level i+1 and derives MU[i], MU[i] also derives MU[i-1] */
static void release_level(int i)
{
    if (i < 0 || i >= CV.T || !level_done(i + 1) || !ready(i)) return;
    if (!(CV.gone[i] & 1)) {
        mpz_clear(CV.F[i]);
        mpz_init(CV.F[i]);
        CV.gone[i] |= 1;
    }
    if (!(CV.gone[i] & 2) && (i == 0 || ready(i - 1))) {
        mpz_clear(CV.MU[i]);
        mpz_init(CV.MU[i]);
        CV.gone[i] |= 2;
    }
}

/*
 * Barrett at level i if that level has a reciprocal. They are derived top-down one level
 * at a time, by the background derive task or by whichever node needs one first, so no
 * node ever waits on a task that hasn't been scheduled.
 */
static int mu_usable(int i)
{
    if (!CV.mu_ok[i]) return 0;
    while (!__atomic_load_n(&CV.mu_ready[i], __ATOMIC_ACQUIRE)) {
        omp_set_lock(&CV.derive_lock);
        int j = CV.derive_next;
        if (j >= i) {
            derive_recip(CV.MU[j], CV.MU[j + 1], CV.K[j + 1], CV.F[j], CV.K[j], nthreads);
            CV.derive_next = j - 1;
            __atomic_store_n(&CV.mu_ready[j], 1, __ATOMIC_RELEASE);
            release_level(j + 1);             /* MU[j + 1] may have been waiting on this */
        } else if (!__atomic_load_n(&CV.mu_ready[i], __ATOMIC_ACQUIRE)) {
            fatal("reciprocal chain out of order");
        }
        omp_unset_lock(&CV.derive_lock);
    }
    return 1;
}

/* k more divisions done at node level lvl; the last one frees that level's F and MU */
static void splits_done(int lvl, size_t k)
{
    size_t d = __atomic_add_fetch(&CV.splits[lvl], k, __ATOMIC_ACQ_REL);
    if (d != (size_t)1 << (CV.T - lvl)) return;
    omp_set_lock(&CV.derive_lock);
    release_level(lvl - 1);
    omp_unset_lock(&CV.derive_lock);
}

/* replace a's limbs from off up by r (which fits there), and give back the memory freed on top */
static void set_above(mpz_ptr a, mp_size_t off, mpz_srcptr r)
{
    mp_size_t rn = mpz_size(r), n = off + rn;
    mp_limb_t *ap = mpz_limbs_modify(a, mpz_size(a));
    memcpy(ap + off, mpz_limbs_read(r), rn * sizeof *ap);
    mpz_limbs_finish(a, n);
    if (a->_mp_alloc - n > (1 << 17)) _mpz_realloc(a, n);
}

/*
 * A = a's limbs from off up:  q = A / F  and  A = A % F  in place, given mu ~= 2^K / F
 * (p = K - s + 1 bits). Each Barrett pass takes the top p - 64 or more bits of the quotient,
 * so A can be any size and no product is ever bigger than p x p and p x F.
 */
static void bdiv_above(mpz_ptr q, mpz_ptr a, mp_size_t off, mpz_srcptr F, mpz_srcptr mu,
                       mp_bitcnt_t K, int par)
{
    mp_bitcnt_t s = mpz_sizeinbase(F, 2);
    mp_size_t cw = (mp_size_t)((s - 1) / GMP_NUMB_BITS), qn = 0, qtop = 0;
    mp_limb_t *qp = NULL;
    mpz_t X, t, T, P;
    mpz_init(T);
    mpz_init(P);
    for (;;) {
        mp_size_t an = mpz_size(a);
        if (an <= off) break;
        const mp_limb_t *ap = mpz_limbs_read(a);
        mp_bitcnt_t nb = (mp_bitcnt_t)(an - off) * GMP_NUMB_BITS - __builtin_clzll(ap[an - 1]);
        if (!qp) {                            /* q < 2^(nb - s + 1); pages get touched as it fills */
            qn = nb >= s ? (mp_size_t)((nb - s + 1 + GMP_NUMB_BITS - 1) / GMP_NUMB_BITS) + 1 : 1;
            qp = mpz_limbs_write(q, qn);
            qtop = qn;
        }
        /* this pass: X = A >> 64hw < 2^K */
        mp_size_t hw = nb > K ? (mp_size_t)((nb - K + GMP_NUMB_BITS - 1) / GMP_NUMB_BITS) : 0;
        mpz_roinit_n(X, ap + off + hw, an - off - hw);
        piece(t, ap, an, off + hw + cw, an);  /* t = X >> 64cw, 64cw <= s - 1 */
        pmul(T, t, mu, par);
        mpz_tdiv_q_2exp(T, T, K - (mp_bitcnt_t)cw * GMP_NUMB_BITS);
        pmul(P, T, F, par);
        mpz_sub(P, X, P);
        /* Barrett guarantees T is at most ~2 low; mu's own error adds a couple more */
        int fix = 0;
        while (mpz_sgn(P) < 0 && fix < 16) { mpz_add(P, P, F); mpz_sub_ui(T, T, 1); fix++; }
        while (mpz_cmp(P, F) >= 0 && fix < 16) { mpz_sub(P, P, F); mpz_add_ui(T, T, 1); fix++; }
        if (fix == 16) mpz_tdiv_qr(T, P, X, F);   /* mu was way off: do this pass exactly */

        /* what's left of A is below F * 2^64hw, so the rest of q fits below limb hw */
        mp_size_t tn = mpz_size(T);
        if (hw + tn > qtop) fatal("quotient slice overflow");
        memcpy(qp + hw, mpz_limbs_read(T), tn * sizeof *qp);
        memset(qp + hw + tn, 0, (qtop - hw - tn) * sizeof *qp);
        qtop = hw;
        set_above(a, off + hw, P);
        mpz_clear(T);
        mpz_clear(P);
        mpz_init(T);
        mpz_init(P);
        if (hw == 0) break;
    }
    if (qp) {
        memset(qp, 0, qtop * sizeof *qp);
        mpz_limbs_finish(q, qn);
    } else {
        mpz_set_ui(q, 0);
    }
    mpz_clear(T);
    mpz_clear(P);
}

/* write a (< 10^(L*2^lvl)) right-aligned, zero-padded, ending at out[end-1]; takes ownership of a */
static void conv_node(mpz_ptr a, int lvl, int64_t end)
{
    size_t width = CV.L << lvl;
    int depth = CV.T - lvl, par = depth < 16 ? nthreads >> depth : 0;
    if (par < 1) par = 1;
#ifdef USE_FLINT
    int whole = lvl > 0 && CV.handoff >= 0 && depth >= CV.handoff;
#else
    int whole = 0;
#endif
    if (lvl == 0 || whole || mpz_sgn(a) == 0) {
        if (mpz_sgn(a) == 0) fill_zeros(end - (int64_t)width, end);
#ifdef USE_FLINT
        else if (whole) conv_flint(a, end, width, par);
#endif
        else conv_leaf(a, end, width);
        mpz_clear(a);
        free(a);
        leaves_done((size_t)1 << lvl);
        for (int l = 1; l <= lvl; l++)          /* a skipped zero subtree still counts */
            splits_done(l, (size_t)1 << (lvl - l));
        return;
    }

    /* a = hi * 10^m + lo  with  10^m = 5^m * 2^m, and m is a whole number of limbs: dividing
       the part of a above limb m/64 by 5^m in place leaves lo + (remainder << m) behind,
       which is the lo child */
    size_t m = width / 2;
    mp_size_t mw = (mp_size_t)(m / GMP_NUMB_BITS);
    mpz_ptr hi = malloc(sizeof *hi);
    mpz_init(hi);
    if ((mp_size_t)mpz_size(a) > mw) {
        if (mu_usable(lvl - 1)) {      /* big divisor: Barrett (parallel near the top) */
            bdiv_above(hi, a, mw, CV.F[lvl - 1], CV.MU[lvl - 1], CV.K[lvl - 1], par);
        } else {                       /* small divisor: GMP */
            mpz_t A, r;
            mpz_roinit_n(A, mpz_limbs_read(a) + mw, mpz_size(a) - mw);
            mpz_init(r);
            mpz_tdiv_qr(hi, r, A, CV.F[lvl - 1]);
            set_above(a, mw, r);
            mpz_clear(r);
        }
    }
    splits_done(lvl, 1);

    int64_t mid = end - (int64_t)m;
    int sub = lvl - 1;
#pragma omp task firstprivate(hi, sub, mid)
    conv_node(hi, sub, mid);
#pragma omp task firstprivate(a, sub, end)
    conv_node(a, sub, end);
}

static mp_bitcnt_t barrett_min = 40000;   /* bits; smaller divisors go to GMP */
static mp_bitcnt_t mu_cap;                /* bits; 0 = none. caps every reciprocal's precision */

/* F table + the top level's Barrett reciprocal (Newton) */
static void build_powers(int T, size_t L)
{
    if (T == 0) return;
    mpz_ui_pow_ui(CV.F[0], 5, L);
    for (int i = 1; i < T; i++)
        pmul(CV.F[i], CV.F[i - 1], CV.F[i - 1], nthreads);

    for (int i = 0; i < T; i++) {
        mp_bitcnt_t s = mpz_sizeinbase(CV.F[i], 2);
        if (s < barrett_min) CV.mu_ok[i] = 0;
        /* levels handed to FLINT whole never divide */
        if (CV.handoff >= 0 && T - 1 - i >= CV.handoff) CV.mu_ok[i] = 0;
        /* a node splitting at m = L*2^i digits has A = a >> m < F^2 * 2^m: one Barrett pass
           needs p = s + m + 1 bits of 1/F. Capped, the division takes several passes; the
           cap grows 64 bits a level so each level can still be derived from the one above */
        mp_bitcnt_t p = s + (L << i) + 1;
        if (mu_cap && p > mu_cap + 64 * (mp_bitcnt_t)i) p = mu_cap + 64 * (mp_bitcnt_t)i;
        CV.K[i] = s - 1 + p;
    }
    if (CV.mu_ok[T - 1]) {
        mp_bitcnt_t sh;
        mpz_t Fv;
        top_of(Fv, CV.F[T - 1], CV.K[T - 1] - mpz_sizeinbase(CV.F[T - 1], 2) + 1, &sh);
        recip(CV.MU[T - 1], Fv, CV.K[T - 1] - sh, nthreads);
        __atomic_store_n(&CV.mu_ready[T - 1], 1, __ATOMIC_RELEASE);
        CV.derive_next = T - 2;
    }
}

/* the other levels' reciprocals, derived downwards ahead of the conversion */
static void derive_powers(void)
{
    for (int i = CV.derive_next; i >= 0 && CV.mu_ok[i]; i--)
        mu_usable(i);
}

/* exact digit count, or one too many when too close to call (fixed up after) */
static size_t digits_of(mpz_srcptr y)
{
    size_t hi = mpz_sizeinbase(y, 10);
    long e;
    double d = mpz_get_d_2exp(&e, y);
    long double lg = log10l((long double)d) + (long double)e * log10l(2.0L);
    long double fl = floorl(lg);
    if (lg - fl < 1e-6L || fl + 1 - lg < 1e-6L) return hi;
    return (size_t)fl + 1;
}

#ifdef USE_FLINT
/* lo * (lo + 1) * ... * hi mod 2^61 - 1 in four chains (one is latency-bound, ~3 ns a
   factor), two factors at a time while i (i + 1) < 2^60 */
static uint64_t range_mod61(uint64_t lo, uint64_t hi)
{
    uint64_t a0 = 1, a1 = 1, a2 = 1, a3 = 1, i = lo;
    if (hi < ((uint64_t)1 << 30)) {
        for (; i + 7 <= hi; i += 8) {
            a0 = mod61((u128)a0 * (i * (i + 1)));
            a1 = mod61((u128)a1 * ((i + 2) * (i + 3)));
            a2 = mod61((u128)a2 * ((i + 4) * (i + 5)));
            a3 = mod61((u128)a3 * ((i + 6) * (i + 7)));
        }
    } else {
        for (; i + 3 <= hi; i += 4) {
            a0 = mod61((u128)a0 * i);
            a1 = mod61((u128)a1 * (i + 1));
            a2 = mod61((u128)a2 * (i + 2));
            a3 = mod61((u128)a3 * (i + 3));
        }
    }
    for (; i <= hi; i++) a0 = mod61((u128)a0 * i);
    return mod61((u128)mod61((u128)a0 * a1) * mod61((u128)a2 * a3));
}

/* n! mod 2^61 - 1 straight from 1 * 2 * ... * n, independent of how n! was built;
   must run inside a parallel region */
static uint64_t fac_mod61(uint64_t n)
{
    const uint64_t C = 1 << 22;
    uint64_t nc = n / C + 1, *h = malloc(nc * sizeof *h), r = 1;
#pragma omp taskloop num_tasks(tl_tasks((long)(nc)))
    for (uint64_t j = 0; j < nc; j++) {
        uint64_t lo = j * C + 1, hi = lo + C - 1 < n ? lo + C - 1 : n;
        h[j] = lo <= hi ? range_mod61(lo, hi) : 1;
    }
    for (uint64_t j = 0; j < nc; j++) r = mod61((u128)r * h[j]);
    free(h);
    return r;
}
#endif

/* the first len digits of the file, mod 2^61 - 1 */
static uint64_t file_mod61(int fd, size_t len)
{
    const size_t C = 1 << 22;
    size_t nc = (len + C - 1) / C;
    uint64_t *h = malloc((nc ? nc : 1) * sizeof *h);
#pragma omp parallel
    {
        char *buf = malloc(C);
#pragma omp for schedule(dynamic)
        for (size_t j = 0; j < nc; j++) {
            size_t lo = j * C, l = lo + C > len ? len - lo : C;
            read_at(fd, buf, l, lo);
            h[j] = digits_mod61(buf, l);
        }
        free(buf);
    }
    uint64_t pc = pow10_61(C), acc = 0;
    for (size_t j = 0; j < nc; j++) {
        size_t l = j * C + C > len ? len - j * C : C;
        acc = mod61((u128)acc * (l == C ? pc : pow10_61(l)) + h[j]);
    }
    free(h);
    return acc;
}

/* drop the file's first byte */
static void file_shift1(int fd, size_t total)
{
    const size_t C = 1 << 24;
    char *buf = malloc(C);
    for (size_t off = 1; off < total; off += C) {
        size_t l = total - off < C ? total - off : C;
        read_at(fd, buf, l, off);
        write_at(fd, buf, l, off - 1);
    }
    free(buf);
}

/* ======================================================================
 * II.9  binary output
 * ====================================================================== */

/* same layout as mpz_export(.., 1, 1, 0, 0, ..) with a size_t header */
static size_t write_bin(const char *fname, mpz_srcptr x)
{
    size_t count = (mpz_sizeinbase(x, 2) + 7) / 8, total = sizeof(size_t) + count;
    int fd = open(fname, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { perror(fname); exit(1); }
    write_at(fd, &count, sizeof count, 0);
    const mp_limb_t *xp = mpz_limbs_read(x);
    size_t full = count / 8, rem = count % 8, B = 1 << 17;

    /* a task inside the main graph: a nested parallel for would get one thread */
#pragma omp taskloop num_tasks(tl_tasks((long)((full + B - 1) / B)))
    for (size_t c = 0; c < (full + B - 1) / B; c++) {
        size_t j0 = c * B, j1 = j0 + B < full ? j0 + B : full;
        unsigned char *buf = malloc((j1 - j0) * 8);
        for (size_t j = j0; j < j1; j++) {
            uint64_t v = __builtin_bswap64(xp[j]);
            memcpy(buf + (j1 - 1 - j) * 8, &v, 8);
        }
        write_at(fd, buf, (j1 - j0) * 8, sizeof(size_t) + count - 8 * j1);
        free(buf);
    }
    unsigned char top[8];
    for (size_t b = 0; b < rem; b++)
        top[rem - 1 - b] = (unsigned char)(xp[full] >> (8 * b));
    write_at(fd, top, rem, sizeof(size_t));
    close(fd);
    return total;
}

/* ======================================================================
 * II.10 main
 * ====================================================================== */

static void usage(const char *prog)
{
    fprintf(stderr,
            "usage: %s n [options]\n"
            "  --no-txt      skip the decimal output\n"
            "  --no-bin      skip the binary output\n"
            "  --no-compress the .txt not compressed on btrfs (~2.2x the space; slower to write\n"
            "                here, where zstd on 16 threads beats the disk)\n"
            "  --check       compare against mpz_fac_ui / mpz_get_str, re-read the .bin (slow, for testing)\n"
            "  --verify-file read the .txt back for its checksum (the FLINT build takes it from the\n"
            "                digits on their way out)\n"
            "  --mem GB      memory budget (default 85%% of what's available, 0 = no limit)\n"
            "  --plain-div   use GMP's division everywhere in the conversion (for comparison)\n"
            "  -t N          threads (default: by n, from 1 up to one a core, all of them\n"
            "                past 1e8)\n"
            "  --leaf N      min decimal leaf size in digits (default %zu)\n"
            "  --pmul N      min limbs before a multiply gets split across threads (default %ld)\n"
#ifdef USE_FLINT
            "  --convert     build y in binary and convert it (the old way) instead of computing\n"
            "                it straight in base 10^18\n"
            "  --handoff D   (--convert) hand subtrees at depth D to FLINT's converter (default 3,\n"
            "                deeper for huge n; 0 = all FLINT)\n"
            "  --scratch DIR where y goes when it outgrows memory (default: here). use --no-bin\n"
            "                for n that big\n"
            "  --no-fz       FLINT's radix_mul for every product, not the fused FFT\n"
            "  --no-arena    fresh memory for every fused FFT (they reuse it in the chain)\n"
            "  --no-lop      lopsided products in one FFT, not by pieces against one transform\n"
            "  --no-twgen    the fused FFT reads all its twiddles from tables (6.4 GB at 2^29)\n"
            "                instead of making the deepest levels' as it goes\n"
            "  --lop-test    lopsided products by as many pieces as can be (testing)\n"
            "  --stream-last N    limbs of n! from which the last multiply goes into the .txt\n"
            "                piece by piece (default 2^22)\n"
            "  --prof        time every step of the chain\n"
            "  testing the out-of-memory path:\n"
            "  --leaf-max N  limbs squared in one FFT (default 2^28-64 if that fits, else 2^27-64)\n"
            "  --ooc-files   every Toom evaluation and product in a file\n"
            "  --ooc-fused   the file-backed square as soon as y is past a leaf\n"
            "  --toom K1,K2  Toom sizes (2..5)\n"
            "  --stream-piece N   limbs per piece when multiplying by Q_k\n"
            "  --fold K      Q_0..Q_{K-1} folded into one before the chain (default: by a model;\n"
            "                0 none)\n"
            "  --stream-chunk N   limbs per chunk of Q_k there (it's cut up when it's huge)\n"
            "  --twgen-from L     the fused FFT makes its deepest twiddles from 2^L points\n"
            "                (default 24)\n"
            "  --ooc-test LIMBS BLIMBS PAT   square and multiply random numbers every way, check\n"
            "                against FLINT, exit (PAT 0 random, 1 all 9s, 2 sparse (both), 3 repeated)\n"
#endif
            "\nbuild: gcc -O3 -march=native -fopenmp -o factorial factorial.c -lflint -lgmp -lm\n"
            "   or: gcc -O3 -march=native -fopenmp -DNO_FLINT -o factorial factorial.c -lgmp -lm  (GMP alone)\n",
            prog, leaf_min, (long)pmul_min);
    exit(1);
}

int main(int argc, char **argv)
{
    if (argc < 2) usage(argv[0]);
#ifdef USE_FLINT
    CV.handoff = 3;           /* best measured on a 5800X at n = 10^7 .. 10^8 */
#else
    CV.handoff = -1;          /* GMP-only build: our own tree all the way down */
#endif
    int want_txt = 1, want_bin = 1, check = 0, barrett = 1, handoff_set = 0, threads_set = 0, verify_file = 0;
#ifdef USE_FLINT
    int direct = 1;           /* y straight in base 10^18, no conversion */
    slong ooc_test_n = 0, ooc_test_bn = 0;
    int ooc_test_pat = 0, leaf_max_set = 0;
#else
    const int direct = 0;
#endif
    double mem_gb = -1;
    char *endp;
    uint64_t n = strtoull(argv[1], &endp, 10);
    if (*endp || argv[1][0] == '-') usage(argv[0]);
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--no-txt")) want_txt = 0;
        else if (!strcmp(argv[i], "--no-bin")) want_bin = 0;
        else if (!strcmp(argv[i], "--check")) check = 1;
        else if (!strcmp(argv[i], "--verify-file")) verify_file = 1;
        else if (!strcmp(argv[i], "--plain-div")) barrett = 0;
        else if (!strcmp(argv[i], "--no-compress")) txt_nocomp = 1;
        else if (!strcmp(argv[i], "--mem") && i + 1 < argc) mem_gb = atof(argv[++i]);
        else if (!strcmp(argv[i], "--handoff") && i + 1 < argc) CV.handoff = atoi(argv[++i]), handoff_set = 1;
#ifdef USE_FLINT
        else if (!strcmp(argv[i], "--convert")) direct = 0;
        else if (!strcmp(argv[i], "--scratch") && i + 1 < argc) scratch_base = argv[++i];
        else if (!strcmp(argv[i], "--leaf-max") && i + 1 < argc) leaf_max = strtol(argv[++i], NULL, 10), leaf_max_set = 1;
        else if (!strcmp(argv[i], "--no-fz")) fz_on = 0;
        else if (!strcmp(argv[i], "--no-arena")) arena_on = 0;
        else if (!strcmp(argv[i], "--no-lop")) lop_force = -1;
        else if (!strcmp(argv[i], "--no-twgen")) fz_tg_L = 99;
        else if (!strcmp(argv[i], "--twgen-from") && i + 1 < argc) fz_tg_L = strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--lop-test")) lop_force = 1;
        else if (!strcmp(argv[i], "--stream-last") && i + 1 < argc) stream_last_min = strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--ooc-files")) ooc_files = 1;
        else if (!strcmp(argv[i], "--stream-piece") && i + 1 < argc) stream_cap = strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--fold") && i + 1 < argc) fold_force = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--stream-chunk") && i + 1 < argc) stream_chunk = strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--ooc-fused")) ooc_fused = 1;
        else if (!strcmp(argv[i], "--q-only")) q_only = 1;
        else if (!strcmp(argv[i], "--prof")) prof = 1;
        else if (!strcmp(argv[i], "--toom") && i + 1 < argc) {
            if (sscanf(argv[++i], "%d,%d", &force_k1, &force_k2) < 1) usage(argv[0]);
        } else if (!strcmp(argv[i], "--ooc-test") && i + 3 < argc) {
            ooc_test_n = strtol(argv[i + 1], NULL, 10);
            ooc_test_bn = strtol(argv[i + 2], NULL, 10);
            ooc_test_pat = atoi(argv[i + 3]);
            i += 3;
        }
#endif
        else if (!strcmp(argv[i], "--recip-base") && i + 1 < argc) recip_base = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--mu-cap") && i + 1 < argc) mu_cap = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--track-min") && i + 1 < argc) mem_track_min = atof(argv[++i]);
        else if (!strcmp(argv[i], "--barrett-min") && i + 1 < argc) barrett_min = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) omp_set_num_threads(atoi(argv[++i])), threads_set = 1;
        else if (!strcmp(argv[i], "--leaf") && i + 1 < argc) leaf_min = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--pmul") && i + 1 < argc) pmul_min = strtol(argv[++i], NULL, 10);
        else usage(argv[0]);
    }
    if (leaf_min < 64) leaf_min = 64;
    if (pmul_min < 64) pmul_min = 64;
    /* big blocks straight back to the OS on free: without this glibc's per-thread arenas
       keep freed temporaries around (~20% of peak memory at n = 1e8). It also makes
       mallinfo2() a good measure of what's in use, which the budget relies on. */
    mallopt(M_MMAP_THRESHOLD, 1 << 20);
    nthreads = omp_get_max_threads();
#ifdef USE_FLINT
    if (ooc_test_n) threads_set = 1;
#endif
    if (!threads_set && !getenv("OMP_NUM_THREADS")) {
        nthreads = auto_threads(n, nthreads);
        omp_set_num_threads(nthreads);
    }
    omp_set_max_active_levels(1);
#ifdef USE_FLINT
    flint_set_num_threads(nthreads);    /* FLINT's own worker pool for the big FFTs */
    radix_init(DEC, 10, 18);
#endif
#ifdef USE_FLINT
    if (leaf_max < 64) leaf_max = 64;
    if (force_k1 && (force_k1 < 2 || force_k1 > 5)) usage(argv[0]);
    if (force_k2 && (force_k2 < 2 || force_k2 > 5)) usage(argv[0]);
    if (ooc_test_n) {
        if (ooc_test_n < 16 || ooc_test_bn < 1) usage(argv[0]);
        ooc_t0 = now();
        int good;
#pragma omp parallel num_threads(nthreads)
#pragma omp single
        good = ooc_selftest(ooc_test_n, ooc_test_bn, ooc_test_pat);
        fprintf(stderr, "ooc self-test: %s\n", good ? "OK" : "FAILED");
        return good ? 0 : 2;
    }
#endif

    uint64_t z = legendre(n, 5);
    long double log10fact = lgammal((long double)n + 1) / logl(10.0L);
    size_t D_est = (size_t)floorl(log10fact) + 1 - z;
    /* lgammal is good to ~1e-9 here: unless it's that close to a whole number, D_est is right */
    long double frac = log10fact - floorl(log10fact), marg = 1e-6L + log10fact * 1e-16L;
    int D_sure __attribute__((unused)) = frac > marg && frac < 1 - marg;
    double ybytes = D_est * 3.321928094887362 / 8;

    /* memory: the budget, whether the phases have to take turns, the reciprocal precision cap */
    mem_limit = mem_gb < 0 ? (size_t)(0.85 * mem_available()) : (size_t)(mem_gb * 1073741824.0);
    int tight = mem_limit && 16 * ybytes > mem_limit;
    if (mem_limit && !mu_cap) {
        mu_cap = (mp_bitcnt_t)(mem_limit / 5);   /* ~1/40 of the budget per reciprocal */
        if (mu_cap < (1 << 24)) mu_cap = 1 << 24;
    }
#ifdef USE_FLINT
    /* fz squares 2^28 limbs in 26 GB (FLINT would take 38): when that fits next to Q_0
       (0.134 bytes a unit of n) the last square of n ~ 1.2e9 is one FFT, not Toom-2 */
    if (!leaf_max_set && fz_on) {
        slong big = ((slong)1 << 28) - 64;
        if (!mem_limit || leaf_bytes(big) + (size_t)(0.15 * (double)n) + ((size_t)1 << 30) <= mem_limit)
            leaf_max = big;
    }
#endif
#ifdef USE_FLINT
    /* FLINT's converter needs 15-45x its input: keep the handed-off pieces under ~6M limbs */
    if (!handoff_set && CV.handoff > 0)
        while (CV.handoff < 40 && ((size_t)(ybytes / 8) >> CV.handoff) > ((size_t)6 << 20)) CV.handoff++;
#else
    (void)handoff_set;
#endif

    /* conversion layout: 2^T leaves of L digits, L*2^T >= digits, L a multiple of 64 so
       every split point 10^m has m a whole number of limbs */
    int T = 0;
    size_t target = D_est + 64;
    while ((leaf_min << (T + 1)) <= target) T++;
    size_t L = (target + ((size_t)1 << T) - 1) >> T;
    L = (L + 63) & ~(size_t)63;
    const int Tcap = T + 8;           /* room for the table to grow if the estimate was low */
    mpz_t *F = malloc(Tcap * sizeof *F), *MU = malloc(Tcap * sizeof *MU);
    for (int i = 0; i < Tcap; i++) { mpz_init(F[i]); mpz_init(MU[i]); }
    CV.F = F;
    CV.MU = MU;
    CV.K = calloc(Tcap, sizeof *CV.K);
    CV.mu_ok = calloc(Tcap, sizeof *CV.mu_ok);
    for (int i = 0; i < T; i++) CV.mu_ok[i] = barrett;

    CV.mu_ready = calloc(Tcap, sizeof *CV.mu_ready);
    CV.gone = calloc(Tcap, sizeof *CV.gone);
    CV.splits = calloc(Tcap, sizeof *CV.splits);
    CV.derive_next = -1;
    omp_init_lock(&CV.derive_lock);

    fprintf(stderr, "\n=== fridj's factorial calculator ===\n");
    fprintf(stderr, "Computing %llu!  (~%zu digits + %llu trailing zeros)\n",
            (unsigned long long)n, D_est, (unsigned long long)z);
#ifdef USE_FLINT
    fprintf(stderr, "OpenMP threads: %d  (multiplication: FLINT %s)\n", nthreads, FLINT_VERSION);
    fprintf(stderr, "decimal:        %s\n", direct ? "computed directly in base 10^18" : "converted from binary");
#else
    fprintf(stderr, "OpenMP threads: %d  (multiplication: GMP %s)\n", nthreads, gmp_version);
#endif
    if (mem_limit)
        fprintf(stderr, "memory budget:  %.1f GB%s\n", mem_limit / 1073741824.0,
                tight ? "  (tight: phases run one at a time)" : "");
    fprintf(stderr, "\n");

    /*
     * task graph:
     *   compute y ----------------+--> x = y * 10^z --> write .bin
     *                              \
     *   5^k table + top 1/x --------+--> decimal conversion --> .txt
     *                    \
     *                     +--> lower 1/x (derived) ... used by the conversion as they land
     *
     * tight on memory: compute y --> x, .bin --> 5^k table, 1/x --> conversion
     */
    char prefix[64], fname[80], tname[80];
    snprintf(prefix, sizeof prefix, "factorial_of_%llu", (unsigned long long)n);
    snprintf(tname, sizeof tname, "%s.txt", prefix);
    mpz_t y, x;
    mpz_init(y);
    mpz_init(x);
    char dep_y, dep_x, dep_pow, dep_bin, dep_none;   /* only used as task dependency tags */
    char *after_y = tight ? &dep_y : &dep_none, *after_bin = tight ? &dep_bin : &dep_none;
    (void)dep_y, (void)dep_x, (void)dep_pow, (void)dep_bin, (void)dep_none, (void)after_y, (void)after_bin;
    double t0 = now(), t_comp = 0, t_pow = 0, t_der = 0, t_bin = 0, t_txt = 0;
    size_t D = 0, total = 0, bin_bytes = 0;
    uint64_t y_mod = 0;
    int fd = -1, ok = 1;

    double t_ydec = 0, t_ybin = 0;
#ifdef USE_FLINT
    uint64_t fac_mod = 0;
    /*
     * direct: sieve --> Q_k in binary and in base 10^18 --+--> decimal chain --> .txt
     *                                                      \
     *                                                       +--> binary chain --> x --> .bin
     * the two chains run side by side (FLINT's FFT only keeps ~4 threads busy) unless
     * memory is tight, then decimal first. the .txt is checked against n! mod 2^61-1
     * taken straight from 1*2*...*n.
     */
    if (direct) {
        int need_bin = want_bin || check, zeros_early = 0;
        char dep_zeros __attribute__((unused));
        qset S;
#pragma omp parallel num_threads(nthreads)
#pragma omp single
        {
#pragma omp task default(shared)
            fac_mod = fac_mod61(n);
            if (want_txt && !q_only) {
                /* opened first: the trailing zeros go out while the sieve runs if the digit
                   count is sure, and the digits as they come if y gets big */
                fd = txt_open(tname);
                if (ftruncate(fd, (off_t)(D_est + z + 1)) != 0) { perror("ftruncate"); exit(1); }
                CV.fd = fd;
                if (D_sure) {
                    zeros_early = 1;
#pragma omp task default(shared) depend(out: dep_zeros)
                    write_zeros(fd, D_est, z);
                }
            }
            compute_Q(&S, n, need_bin, want_txt);
            t_comp = now();
            stamp(t0, "Q_k built");
            prof_fz("the Q_k");
            if (q_only) exit(0);

            if (want_txt) {
#pragma omp task default(shared) depend(in: dep_zeros)
                {
                    txt_sink ts;
                    txt_init(&ts, fd, D_est);
                    ts.sure = D_sure;
                    ooc_t0 = t0;
                    dnum yd = { 0 };
                    int in_txt = chain_dec(&yd, &S, n, &ts);
                    t_ydec = now();
                    stamp(t0, "factorial computed (decimal)");
                    if (in_txt) {
                        if (ts.bad || !ts.top_seen)
                            fatal("the digit count estimate was off (the .txt is wrong)");
                        D = D_est;
                    } else {
                        char top[24];
                        D = (size_t)snprintf(top, sizeof top, "%llu", (unsigned long long)yd.d[yd.n - 1])
                            + 18 * (size_t)(yd.n - 1);
                        if (D != D_est && ftruncate(fd, (off_t)(D + z + 1)) != 0) { perror("ftruncate"); exit(1); }
                        if (write_dec(fd, &yd) != D) fatal("write_dec: digit count");
                        dn_free(&yd);
                    }
                    total = D + z + 1;
                    if (!zeros_early || D != D_est) write_zeros(fd, D, z);
                    t_txt = now();
                    stamp(t0, "decimal written");
                }
            }

            if (need_bin) {
                if (tight) {
#pragma omp taskwait
                }
#pragma omp task default(shared)
                {
                    chain_bin(x, &S, n, 1);
                    t_ybin = now();
                    stamp(t0, "factorial computed (binary)");
                    if (want_bin) {
                        snprintf(fname, sizeof fname, "%s.bin", prefix);
                        bin_bytes = write_bin(fname, x);
                        t_bin = now();
                        stamp(t0, "binary written");
                    }
                }
            }
        }
        y_mod = mod61((u128)fac_mod * pow61(pow10_61(z), M61 - 2));   /* n! / 10^z */
        if (need_bin) {
            int good = mpz_fdiv_ui(x, M61) == fac_mod;
            fprintf(stderr, "  binary checksum (mod 2^61-1): %s\n", good ? "OK" : "MISMATCH");
            ok &= good;
            if (!check) { mpz_clear(x); mpz_init(x); }
        }
    } else
#endif
    {
#pragma omp parallel num_threads(nthreads)
#pragma omp single
        {
#pragma omp task default(shared) depend(out: dep_y)
            {
                compute_y(y, n);
                t_comp = now();
                stamp(t0, "factorial computed");
            }

            if (want_bin || check) {
#pragma omp task default(shared) depend(in: dep_y) depend(out: dep_x)
                {
                    mpz_ui_pow_ui(x, 5, z);
                    pmul(x, y, x, nthreads);
                    mpz_mul_2exp(x, x, z);
                }
                if (want_bin) {
#pragma omp task default(shared) depend(in: dep_x) depend(out: dep_bin)
                    {
                        snprintf(fname, sizeof fname, "%s.bin", prefix);
                        bin_bytes = write_bin(fname, x);
                        if (!check) { mpz_clear(x); mpz_init(x); }
                        t_bin = now();
                        stamp(t0, "binary written");
                    }
                }
            }

            if (want_txt && T && CV.handoff != 0) {
#pragma omp task default(shared) depend(in: after_y[0:1], after_bin[0:1]) depend(out: dep_pow)
                {
                    build_powers(T, L);
                    t_pow = now();
                    stamp(t0, "power table + top reciprocal ready");
#pragma omp task default(shared)
                    {
                        derive_powers();
                        t_der = now();
                    }
                }
            }

            if (want_txt) {
                /* waits for x too, so the conversion can take y over instead of copying it */
#pragma omp task default(shared) depend(in: dep_y, dep_pow, dep_x, after_bin[0:1])
                {
                    D = digits_of(y);
                    y_mod = mpz_fdiv_ui(y, M61);
                    /* the estimate only sized the table; grow it if y turned out bigger */
                    while ((L << T) < D) {
                        if (T + 1 >= Tcap) fatal("digit estimate far too low");
                        if (T == 0) mpz_ui_pow_ui(F[0], 5, L);
                        else pmul(F[T], F[T - 1], F[T - 1], nthreads);
                        T++;
                    }
                    total = D + z + 1;
                    fd = txt_open(tname);
                    if (ftruncate(fd, (off_t)total) != 0) { perror("ftruncate"); exit(1); }
                    CV.fd = fd;
                    CV.L = L;
                    CV.T = T;
                    CV.leaves_total = (size_t)1 << T;
                    CV.progress_step = CV.leaves_total / 200 ? CV.leaves_total / 200 : 1;
                    CV.t0 = t0;

                    mpz_ptr top = malloc(sizeof *top);
                    mpz_init(top);
                    mpz_swap(top, y);
#pragma omp taskgroup
                    conv_node(top, T, (int64_t)D);

                    const size_t C = 1 << 24;
#pragma omp taskloop num_tasks(tl_tasks((long)((z + C - 1) / C)))
                    for (size_t j = 0; j < (z + C - 1) / C; j++) {
                        size_t lo = j * C, l = lo + C > z ? z - lo : C;
                        fill_zeros((int64_t)(D + lo), (int64_t)(D + lo + l));
                    }
                    write_at(fd, "\n", 1, D + z);
                    char c0;
                    read_at(fd, &c0, 1, 0);
                    if (D > 1 && c0 == '0') {      /* digit estimate was one too high */
                        file_shift1(fd, total);
                        D--;
                        total--;
                    }
                    t_txt = now();
                    fprintf(stderr, "\n");
                    stamp(t0, "decimal written");
                }
            }
        }

    }
    if (want_txt) {
        char c0;
        read_at(fd, &c0, 1, 0);
        int good = c0 != '0';
#ifdef USE_FLINT
        if (direct) {                       /* taken on the way out */
            int g = txt_hn == D && !txt_hbad && txt_h == y_mod;
            fprintf(stderr, "  checksum (mod 2^61-1): %s\n", g ? "OK" : "MISMATCH");
            good &= g;
        }
#endif
        if (!direct || verify_file) {
            int g = file_mod61(fd, D) == y_mod;
            fprintf(stderr, "  checksum (mod 2^61-1)%s: %s\n", direct ? " of the .txt read back" : "", g ? "OK" : "MISMATCH");
            good &= g;
        }
        if (c0 == '0') fprintf(stderr, "  the .txt starts with a 0\n");
        ok &= good;
    }
    if (check) {
        mpz_t f;
        mpz_init(f);
        mpz_fac_ui(f, n);
        int same = mpz_cmp(f, x) == 0;
        fprintf(stderr, "  check vs mpz_fac_ui: %s\n", same ? "OK" : "MISMATCH");
        ok &= same;
        if (want_bin) {                     /* read the .bin back from disk */
            snprintf(fname, sizeof fname, "%s.bin", prefix);
            FILE *fp = fopen(fname, "rb");
            size_t cnt = 0;
            same = fp && fread(&cnt, sizeof cnt, 1, fp) == 1 && sizeof cnt + cnt == bin_bytes;
            if (same) {
                unsigned char *buf = malloc(cnt ? cnt : 1);
                mpz_t b;
                mpz_init(b);
                same = fread(buf, 1, cnt, fp) == cnt;
                mpz_import(b, cnt, 1, 1, 0, 0, buf);
                same = same && mpz_cmp(b, f) == 0;
                mpz_clear(b);
                free(buf);
            }
            if (fp) fclose(fp);
            fprintf(stderr, "  check .bin on disk:  %s\n", same ? "OK" : "MISMATCH");
            ok &= same;
        }
        if (want_txt) {
            char *str = mpz_get_str(NULL, 10, f), *txt = malloc(D + z + 2);
            read_at(fd, txt, D + z + 1, 0);
            same = strlen(str) == D + z && memcmp(str, txt, D + z) == 0 && txt[D + z] == '\n';
            fprintf(stderr, "  check vs mpz_get_str: %s\n", same ? "OK" : "MISMATCH");
            ok &= same;
            free(str);
            free(txt);
        }
        mpz_clear(f);
    }
    if (want_txt) {
        size_t show = D + z < 50 ? D + z : 50;
        char head[64];
        read_at(fd, head, show, 0);
        printf("First %zu digits of %llu!:\n%.*s\n", show, (unsigned long long)n, (int)show, head);
        if (D + z > 50)
            printf("... (total %zu digits, %llu trailing zeros)\n", D + z, (unsigned long long)z);
        if (ftruncate(fd, (off_t)total) != 0) perror("ftruncate");
        close(fd);
    }
    double t_end = now();

    char tb[32];
    fprintf(stderr, "\n=== TIMING (from start) ===\n");
    if (direct) {
        fprintf(stderr, "Q_k:            %s\n", fmt_time(t_comp - t0, tb));
        if (t_ydec > 0) fprintf(stderr, "decimal y:      %s\n", fmt_time(t_ydec - t0, tb));
        if (t_ybin > 0) fprintf(stderr, "binary y:       %s\n", fmt_time(t_ybin - t0, tb));
    } else
        fprintf(stderr, "compute:        %s\n", fmt_time(t_comp - t0, tb));
    if (want_txt && T && !direct) {
        fprintf(stderr, "power table:    %s\n", fmt_time(t_pow - t0, tb));
        if (t_der > 0) fprintf(stderr, "reciprocals:    %s\n", fmt_time(t_der - t0, tb));
    }
    if (want_bin)
        fprintf(stderr, "binary done:    %s  (%zu bytes)\n", fmt_time(t_bin - t0, tb), bin_bytes);
    if (want_txt)
        fprintf(stderr, "decimal done:   %s  (%zu bytes)\n", fmt_time(t_txt - t0, tb), total);
    fprintf(stderr, "total:          %s\n"
            "\n=== MEMORY ===\n"
            "  peak: %zu MB (%.1f GB)\n",
            fmt_time(t_end - t0, tb), peak_rss_mb(), peak_rss_mb() / 1024.0);
#ifdef USE_FLINT
    if (prof)                                 /* summed over products running at once */
        fprintf(stderr, "\n=== fused FFT, thread-seconds summed ===\n"
                "  forward cols %.3f  rows %.3f  inverse cols %.3f  crt %.3f  alloc+touch %.3f  free %.3f\n",
                fz_tm[0], fz_tm[1], fz_tm[2], fz_tm[3], fz_tm[5], fz_tm[4]);
#endif

    for (int i = 0; i < Tcap; i++) { mpz_clear(F[i]); mpz_clear(MU[i]); }
    omp_destroy_lock(&CV.derive_lock);
    free(F);
    free(MU);
    free(CV.K);
    free(CV.mu_ok);
    free(CV.mu_ready);
    free(CV.gone);
    free(CV.splits);
    mpz_clear(y);
    mpz_clear(x);
#ifdef USE_FLINT
    radix_clear(DEC);
#endif
    return ok ? 0 : 2;
}

// toom toom toom sahur
// FLINT AND STEEL! -Blackjack
