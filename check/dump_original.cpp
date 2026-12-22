// SPDX-License-Identifier: GPL-3.0-only
// Writes the target file with the original, unported reader, to check the port.
//   cl /std:c++20 /O2 /EHsc /I. dump_original.cpp   (from this folder)
#ifdef _MSC_VER
#define __attribute__(x)
#define __builtin_unreachable() __assume(0)
#endif
#include "../upstream/src/tf1/weights_io_compressed.cpp"

int main(int argc, char** argv) {
  using namespace fx2;
  if (argc != 3) return 2;
  WeightsFile w = WeightsFile::load_compressed(argv[1]);
  FILE* f = std::fopen(argv[2], "wb");
  if (!f) return 1;
  for (int c = 0; c < namen::kN; c++) {
    if (c == TID("rope.sin") || c == TID("rope.cos")) continue;
    for (int blk = -1; blk < 16; blk++) {
      const WTensor& t = w.T(c, blk);
      if (!t.data) continue;
      const char* n = namen::kNamen[c];
      std::fputc(int(std::strlen(n)), f);
      std::fwrite(n, 1, std::strlen(n), f);
      std::fputc(blk + 1, f);
      std::fputc(t.dtype, f);
      std::fputc(t.ndim, f);
      std::fwrite(t.shape, 4, t.ndim, f);
      std::fwrite(t.data, 1, t.numel * Elementbytes(t.dtype), f);
    }
  }
  return std::fclose(f) ? 1 : 0;
}
