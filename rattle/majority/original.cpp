// Build the unmodified CBHV template in its own translation unit. The timed
// call site is identical whichever compiler supplies these function pointers.
#include "core.h"
using bhv::logic_majority_into_avx512;
using Kernel = void(word_t **, word_t *);
Kernel *originals[] = {
    logic_majority_into_avx512<1>,  logic_majority_into_avx512<3>,
    logic_majority_into_avx512<5>,  logic_majority_into_avx512<7>,
    logic_majority_into_avx512<9>,  logic_majority_into_avx512<11>,
    logic_majority_into_avx512<13>, logic_majority_into_avx512<15>,
    logic_majority_into_avx512<17>, logic_majority_into_avx512<19>
};
