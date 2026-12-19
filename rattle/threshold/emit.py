"""Wrap the bytes from RattleAssembly.Encoding.assemble as ELF functions."""
import re
import sys

# Fail closed on 'none', a partial normal form, a different number of kernels, etc.
names = ["counts8", "counts16", "counts32", "csa8", "csa16", "csa32"]
items = sys.stdin.read().strip().split(") ∷ ")
if len(items) != len(names) + 1 or items.pop() != "[]":
    sys.exit("expected six successfully assembled kernels")
print(".text")
for symbol, item in zip(names, items):
    result = re.fullmatch(r"std\.Option\.some \(((?:[0-9]+ ∷ )+)\[\]", item)
    if not result:
        sys.exit(f"unexpected normal form for {symbol}")
    data = bytes(map(int, result[1].split(" ∷ ")[:-1]))
    print(f".p2align 6\n.globl {symbol}\n.type {symbol}, @function\n{symbol}:")
    for start in range(0, len(data), 16):
        print(".byte", ", ".join(map(str, data[start:start+16])))
    print(f".size {symbol}, .-{symbol}")
print('.section .note.GNU-stack,"",@progbits')
