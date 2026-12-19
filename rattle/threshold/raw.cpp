// Directly exercise each ABI, including inputs that the C++ dispatcher bypasses.
#include "kernel.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using Vector = std::array<word_t, 128>;
constexpr word_t guard = 0xd00d123456789abcULL;

template<class Counter, auto function>
void call(word_t **xs, size_t n, size_t t, word_t *out) {
    if constexpr (sizeof(Counter) == 1) {
        function(xs, n, t, out);
    } else {
        alignas(64) Counter scratch[8192 + 2];
        constexpr Counter mark = static_cast<Counter>(guard);
        std::fill_n(scratch, 8194, mark);
        function(xs, n, t, out, scratch + 1);
        if (scratch[0] != mark || scratch[8193] != mark) std::abort();
    }
}

int main() {
    // Repeated, sometimes unaligned sources with both constant and random bits.
    alignas(64) word_t inputs[17][129];
    std::mt19937_64 rng(123);
    for (auto &v : inputs) {
        for (auto &w : v) w = (rng() | 1) & ~word_t(2);
    }
    word_t copy[17][129]; std::memcpy(copy, inputs, sizeof inputs);
    std::vector<word_t *> xs;
    std::array<uint32_t, 8192> votes{};
    size_t tested = 0;
    for (size_t n : {0, 1, 2, 3, 14, 15, 16, 254, 255, 256, 509, 510, 511, 65535, 65536, 65537}) {
        while (xs.size() < n) {
            word_t *x = inputs[rng() % 17] + 1;
            xs.push_back(x);
            for (size_t i = 0; i < votes.size(); ++i) votes[i] += (x[i / 64] >> (i % 64)) & 1;
        }
        for (size_t t : std::array<size_t, 7>{0, n / 2, n ? n - 1 : 0, n, 255, 65535, UINT32_MAX}) {
            Vector expected{};
            for (size_t i = 0; i < votes.size(); ++i)
                if (votes[i] > t) expected[i / 64] |= word_t(1) << (i % 64);
            auto check = [&](const char *name, auto fn) {
                alignas(64) word_t out[130];
                std::fill_n(out, 130, guard);
                fn(xs.data(), n, t, out + 1);
                if (out[0] != guard || out[129] != guard ||
                    !std::equal(expected.begin(), expected.end(), out + 1)) {
                    std::fprintf(stderr, "%s failed at n=%zu t=%zu\n", name, n, t);
                    std::exit(1);
                }
                ++tested;
            };
            if (n <= UINT8_MAX && t <= UINT8_MAX) {
                check("counts8", call<uint8_t, counts8>);
                check("csa8", call<uint8_t, csa8>);
            }
            if (n <= UINT16_MAX && t <= UINT16_MAX) {
                check("counts16", call<uint16_t, counts16>);
                check("csa16", call<uint16_t, csa16>);
            }
            check("counts32", call<uint32_t, counts32>);
            check("csa32", call<uint32_t, csa32>);
        }
    }
    if (std::memcmp(copy, inputs, sizeof inputs) != 0) std::abort();
    std::printf("%zu direct threshold calls passed\n", tested);
}
