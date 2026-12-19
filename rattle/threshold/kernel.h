#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

// These assembly entry points assume 8192 bits and the dispatch bounds below.
using word_t = std::uint64_t;
extern "C" {
    void counts8(word_t **, size_t, size_t, word_t *);
    void counts16(word_t **, size_t, size_t, word_t *, uint16_t *);
    void counts32(word_t **, size_t, size_t, word_t *, uint32_t *);
    void csa8(word_t **, size_t, size_t, word_t *);
    void csa16(word_t **, size_t, size_t, word_t *, uint16_t *);
    void csa32(word_t **, size_t, size_t, word_t *, uint32_t *);
}

// Keep scratch space out of the byte kernel's frame. n is at most UINT32_MAX.
template<bool CSA>
[[gnu::noinline]] inline void threshold16(word_t **xs, size_t n, size_t t, word_t *out) {
    alignas(64) uint16_t scratch[8192];
    (CSA ? csa16 : counts16)(xs, n, t, out, scratch);
}

template<bool CSA>
[[gnu::noinline]] inline void threshold32(word_t **xs, size_t n, size_t t, word_t *out) {
    alignas(64) uint32_t scratch[8192];
    (CSA ? csa32 : counts32)(xs, n, t, out, scratch);
}

template<bool CSA = false>
inline void threshold_generated(word_t **xs, size_t n, size_t t, word_t *out) {
    if (t >= n) std::memset(out, 0, 1024);
    else if (n < 256) (CSA ? csa8 : counts8)(xs, n, t, out);
    else if (n < 65536) threshold16<CSA>(xs, n, t, out);
    else threshold32<CSA>(xs, n, t, out);
}
