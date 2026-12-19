#include "core.h"
using Threshold = void(word_t **, size_t, size_t, word_t *);
Threshold *original = bhv::threshold_into_avx512;

// Only for benchmarks with t = floor(n/2). Instantiate the actual grid even
// past the production dispatch cutoff so its crossover can be measured.
template<uint8_t N>
static void majority(word_t **xs, size_t, size_t, word_t *out) {
    bhv::logic_majority_into_avx512<N>(xs, out);
}
Threshold *grids[] = {majority<15>, majority<17>, majority<19>, majority<21>, majority<23>,
                     majority<25>, majority<27>, majority<29>, majority<31>};
