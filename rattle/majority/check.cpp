#include <algorithm>
#include <array>
#include <cstdint>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <random>
#include "shared.h"

using Kernel = void(word_t **, word_t *);
extern Kernel *originals[10];
extern "C" {
    Kernel grid1, grid3, grid5, grid7, grid9, grid11, grid13, grid15, grid17, grid19;
}
static Kernel *generated[] = {grid1, grid3, grid5, grid7, grid9, grid11, grid13, grid15, grid17, grid19};
constexpr int max_n = 19;
using Buffer = std::array<word_t, WORDS + 2>;
alignas(64) static word_t data[max_n][WORDS + 8];
static word_t *xs[max_n];
alignas(64) static Buffer got, ref;
static std::mt19937_64 rng(42);

void check(int N, int offset, bool random, unsigned base) {
    // Deliberately change both input order and alignment. Each vector is contiguous.
    for (int i = 0; i < N; ++i) xs[i] = data[N - 1 - i] + offset;
    for (int i = 0; i < N; ++i) {
        for (int w = 0; w < WORDS; ++w) {
            word_t v = 0;
            if (random) v = rng();
            else for (int b = 0; b < 64; ++b)
                v |= word_t(((base + 64*w + b) >> i) & 1) << b;
            xs[i][w] = v;
        }
    }
    got.fill(0x123456789abcdef0ULL);
    ref = got;
    auto *out = got.data() + offset;
    auto *cpp = ref.data() + offset;
    generated[N/2](xs, out);
    originals[N/2](xs, cpp);
    for (int w = 0; w < WORDS; ++w) {
        word_t expected = 0;
        for (int b = 0; b < 64; ++b) {
            int votes = 0;
            for (int i = 0; i < N; ++i) votes += (xs[i][w] >> b) & 1;
            expected |= word_t(votes > N/2) << b;
        }
        if (out[w] != expected || cpp[w] != expected) {
            fprintf(stderr, "N=%d base=%u word=%d expected=%" PRIx64 " emitted=%" PRIx64 " cpp=%" PRIx64 "\n",
                    N, base, w, expected, out[w], cpp[w]);
            exit(1);
        }
    }
    if (got != ref || got.back() != 0x123456789abcdef0ULL ||
        (offset && got.front() != 0x123456789abcdef0ULL)) abort();
}

// Both kernels have the same ABI, one indirect call per result. The barrier
// prevents moving calls out of the loop even if the compiler specializes it.
#if __has_cpp_attribute(gnu::noclone)
[[gnu::noclone]]
#endif
[[gnu::noinline]]
double sample(Kernel *fn) {
    constexpr int reps = 20000;
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) {
        fn(xs, got.data());
        asm volatile("" ::: "memory");
    }
    auto dt = std::chrono::steady_clock::now() - start;
    return std::chrono::duration<double, std::nano>(dt).count() / reps;
}

void run(int N) {
    for (unsigned base = 0; base < (1u << N); base += BITS)
        check(N, 0, false, base);
    for (int test = 0; test < 12; ++test)
        check(N, 1 - test % 2, true, 0);
    auto *original = originals[N/2];
    auto *kernel = generated[N/2];
    sample(original);
    sample(kernel);
    std::array<double, 11> a, b;
    for (int i = 0; i < 11; ++i) {
        if (i % 2) { a[i] = sample(original); b[i] = sample(kernel); }
        else       { b[i] = sample(kernel); a[i] = sample(original); }
    }
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    printf("%2d  %6d passed  %9.1f  %9.1f  %6.2fx\n", N, 1 << N, a[5], b[5], a[5] / b[5]);
}

int main() {
    puts(" N   patterns          C++ ns   AnTT ns   ratio");
    for (int n = 1; n <= max_n; n += 2) run(n);
}
