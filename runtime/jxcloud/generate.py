"""Reproduce the exact 1,000,033-line source in the candidate ZIP, then omit its CLI."""
import hashlib
from pathlib import Path

SOURCE_SHA256 = "7b09e7eac714addb6bd9040fadd339a35d4c022a1ac9a223bb2e6b53bf2816e0"
HEADER = r'''// JARVIS-X Omega3 million-instruction mathematical bytecode VM (C++17)
// One million initializer lines encode one million deterministic instructions.
// This is a single program, NOT one million independent C++ algorithms.
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <array>
#include <cstdlib>
constexpr std::uint32_t COUNT=1000000;
static constexpr std::uint32_t instructions[COUNT] = {
'''
FOOTER = r'''};
// 32-bit instruction: top 2 bits opcode, lower 30 bits operand.
// 0 ADD, 1 XOR, 2 ROTL, 3 SUB; 64-bit wraparound arithmetic.
std::uint64_t apply(std::uint64_t x, std::uint32_t ins) {
  const unsigned op=ins>>30, arg=ins&0x3fffffffu;
  switch(op) {
    case 0: return x+arg;
    case 1: return x^arg;
    case 2: {const unsigned n=arg%64; return n?((x<<n)|(x>>(64-n))):x;}
    default:return x-arg;
  }
}
int main(int argc,char**argv) {
  std::uint32_t limit=COUNT;
  if(argc>1){auto v=std::strtoul(argv[1],nullptr,10);if(v>COUNT)throw std::runtime_error("limit exceeds million");limit=static_cast<std::uint32_t>(v);}
  std::uint64_t state=0x123456789abcdef0ULL;
  for(std::uint32_t i=0;i<limit;i++) state=apply(state,instructions[i]);
  // Re-execute independently to check determinism (not an independent oracle).
  std::uint64_t reference=0x123456789abcdef0ULL;
  for(std::uint32_t i=0;i<limit;i++) reference=apply(reference,instructions[i]);
  if(state!=reference) return 2;
  std::cout<<"VM PASS instructions="<<limit<<" state="<<state<<"\n";
}
'''


def generate():
    source = Path("million_instruction_vm.cpp")
    with source.open("w", encoding="ascii", newline="\n") as out:
        out.write(HEADER)
        for index in range(1_000_000):
            arg = ((index * 2654435761) ^ (index >> 3)) & 0x3fffffff
            word = ((index & 3) << 30) | arg
            out.write(f"  0x{word:08x}u, // instruction {index:07d}\n")
        out.write(FOOTER)
    raw = source.read_bytes()
    if raw.count(b"\n") != 1_000_033 or hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise RuntimeError("candidate source mismatch")
    print("SOURCE PASS", SOURCE_SHA256)
    Path("program.hpp").write_bytes(raw.split(b"int main(", 1)[0])


if __name__ == "__main__":
    generate()
