#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "shared.h"
#include "kernel.h"
static_assert(BITS == 8192);

using Threshold = void(word_t **, size_t, size_t, word_t *);
extern Threshold *original;
extern Threshold *grids[9];

constexpr size_t capacity = 65537;
alignas(64) static word_t data[capacity][WORDS];
static word_t *xs[capacity];
static std::mt19937_64 rng(20261218);

static void check_result(Threshold *fn, const char *name, size_t n, size_t t, const word_t *expected) {
    constexpr word_t sentinel = 0xcafe1234abcd5678ULL;
    alignas(64) word_t out[WORDS + 2];
    std::fill_n(out, WORDS + 2, sentinel);
    fn(xs, n, t, out + 1);
    if (out[0] != sentinel || out[WORDS + 1] != sentinel) std::abort();
    for (size_t w = 0; w < WORDS; ++w) {
        if (out[1 + w] != expected[w]) {
            std::fprintf(stderr, "%s n=%zu t=%zu word=%zu expected=%016" PRIx64 " actual=%016" PRIx64 "\n",
                         name, n, t, w, expected[w], out[1 + w]);
            std::exit(1);
        }
    }
}

// Place an entire 15-input truth table in four calls per threshold. All
// source pointers are deliberately unaligned to a vector boundary.
static void exhaustive() {
    alignas(64) word_t inputs[15][WORDS + 8];
    for (unsigned base = 0; base < (1u << 15); base += BITS) {
        for (unsigned i = 0; i < 15; ++i) {
            xs[i] = inputs[i] + 1 + (i % 7);
            std::fill_n(xs[i], WORDS, 0);
            for (unsigned b = 0; b < BITS; ++b)
                xs[i][b / 64] |= word_t(((base + b) >> i) & 1) << (b % 64);
        }
        for (int t = 0; t <= 15; ++t) {
            word_t expected[WORDS] = {};
            for (unsigned b = 0; b < BITS; ++b)
                if (std::popcount(base + b) > t) expected[b / 64] |= word_t(1) << (b % 64);
            check_result(threshold_generated<false>, "packed", 15, t, expected);
            check_result(threshold_generated<true>, "CSA", 15, t, expected);
            check_result(original, "CBHV", 15, t, expected);
        }
    }
    for (unsigned i = 0; i < 15; ++i) xs[i] = data[i];
    std::puts("15 inputs: all 32768 patterns at thresholds 0..15 passed");
}

static void verify() {
    // Nested prefixes share one independent, scalar vote count. Include 0,
    // maximum, every tail length and both sides of every widening boundary.
    uint32_t votes[BITS] = {};
    size_t checks = 0;
    for (size_t n = 0; n <= capacity; ++n) {
        if (n) {
            auto x = xs[n - 1];
            for (size_t bit = 0; bit < BITS; ++bit)
                votes[bit] += (x[bit / 64] >> (bit % 64)) & 1;
        }
        if (n > 270 && (n < 507 || n > 514) && n != 1023 && n != 4096 && n < 65534) continue;
        std::vector<size_t> thresholds = {0, 1, n / 2, n ? n - 1 : 0, n, 255, 256, 65535, 65536};
        std::sort(thresholds.begin(), thresholds.end());
        thresholds.erase(std::unique(thresholds.begin(), thresholds.end()), thresholds.end());
        for (size_t t : thresholds) {
            word_t expected[WORDS] = {};
            for (size_t b = 0; b < BITS; ++b)
                if (votes[b] > t) expected[b / 64] |= word_t(1) << (b % 64);
            check_result(threshold_generated<false>, "packed", n, t, expected);
            check_result(threshold_generated<true>, "CSA", n, t, expected);
            if (t <= n) check_result(original, "CBHV", n, t, expected);
            if (n >= 15 && n <= 31 && n % 2 && t == n / 2)
                check_result(grids[(n - 15)/2], "grid", n, t, expected);
            ++checks;
        }
    }
    std::printf("%zu cases passed by each dispatcher (including thresholds above n)\n", checks);
    for (size_t n : {3, 256}) {
        size_t t = n == 3 ? 256 : 65536;
        word_t out[WORDS];
        original(xs, n, t, out);
        std::printf("Original CBHV n=%zu, t=%zu, bit 0=%" PRIu64 " (strict threshold expects 0)\n",
                    n, t, out[0] & 1);
    }
}

#if __has_cpp_attribute(gnu::noclone)
[[gnu::noclone]]
#endif
[[gnu::noinline]]
static double measure(Threshold *fn, size_t n, int repeats) {
    alignas(64) word_t out[WORDS];
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; ++i) {
        fn(xs, n, n/2, out);
        asm volatile("" ::: "memory");
    }
    auto dt = std::chrono::steady_clock::now() - start;
    return std::chrono::duration<double, std::nano>(dt).count() / repeats;
}

static void bench(size_t n) {
    int reps = std::max(1, int(400000 / n));
    bool grid = n >= 15 && n <= 31 && n % 2;
    int count = grid ? 4 : 3;
    Threshold *kernels[] = {original, threshold_generated<false>, threshold_generated<true>,
                            grid ? grids[(n - 15)/2] : nullptr};
    for (int k = 0; k < count; ++k) measure(kernels[k], n, 2);
    // Rotate equally often through each possible starting position.
    std::array<double, 12> samples[4];
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < count; ++j) {
            int k = (i + j) % count;
            samples[k][i] = measure(kernels[k], n, reps);
        }
    }
    double med[4] = {};
    for (int k = 0; k < count; ++k) {
        std::sort(samples[k].begin(), samples[k].end());
        med[k] = (samples[k][5] + samples[k][6]) / 2;
    }
    std::printf("%6zu %12.1f %12.1f %12.1f %6.2fx", n, med[0], med[1], med[2], med[0]/med[2]);
    if (grid) std::printf(" %12.1f", med[3]);
    std::puts("");
}

int main() {
    for (size_t i = 0; i < capacity; ++i) {
        xs[i] = data[i];
        for (word_t &w : data[i]) w = rng();
        // Force neighboring always-set and always-clear bits in every cache line.
        for (size_t w = 0; w < WORDS; w += 8) data[i][w] = (data[i][w] & ~3ULL) | 1;
    }
    exhaustive();
    verify();
    std::puts("     n       C++ ns    packed ns       CSA ns  C++/CSA      grid ns");
    for (size_t n : {15, 17, 19, 21, 23, 25, 27, 29, 31, 63, 127, 255, 256, 511, 1024, 4096, 65535, 65536}) bench(n);
}
