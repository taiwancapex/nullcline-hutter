# nullcline-hutter

GPL-3.0 material for the Hutter Prize cause of Nullcline. It is separate from the
MIT-licensed `nullcline` repository because it derives from GPL-3.0 entries.
Not affiliated with the Hutter Prize or with the authors below.

Live progress, rules and how to take part: <https://nullcline.taiwancapex.com/hutter>

| Path | What it is |
|---|---|
| `upstream/` | Unmodified files of [cmix-neif-brainfreeze](https://github.com/RileyLeff/cmix-neif-brainfreeze) at commit `d793f0b97684193c74e43c39b58636a5fb874191`: the packed transformer weights, `src/tf1/` and the licence |
| `weights-l1/` | Rust port of its weight decoder to an import-free WebAssembly module |
| `dist/weights-l1.wasm` | That module, built with rustc 1.96.0 |
| `unpack.mjs` | Writes the unpacked target file |
| `check/` | Writes the same file with the original C++ reader, to check the port |

## Task `hutter-weights-1`

Reproduce the unpacked weights exactly from fewer bytes than this baseline:

| | Bytes |
|---|---|
| Packed weights | 3,223,848 |
| Decoder module | 7,999 |
| Baseline | 3,231,847 |
| Target file | 9,530,220 |

The weights count twice in the prize score, so saving 1 byte saves about 2.

```sh
node unpack.mjs weights.bin     # the target file, about 4 s
cd weights-l1 && cargo build --release   # needs: rustup target add wasm32-unknown-unknown
```

The target file lists the stored tensors, ordered by the name's first appearance in
the container and then by layer. Integers are little-endian.

| Field | Size |
|---|---|
| Name length, name (layer number written as `#`) | 1, n |
| Layer + 1, or 0 for a tensor outside the layers | 1 |
| Type: 0 = int8, 1 = bfloat16, 2 = float32, 3 = int32 | 1 |
| Number of dimensions, then each dimension | 1, 4 each |
| Values, row by row | |

`rope.sin` and `rope.cos` are left out: the engine computes them from `rope.inv_freq`.

## Known limits

- A smaller WebAssembly decoder is only an estimate of a smaller C++ decoder. Savings
  in the blob carry over directly; the verifier reports both sizes.
- The order of some weight rows is free in the model but fixed in this target.

## Checking the port

`check/dump_original.cpp` compiles the original reader. In a Visual Studio x64 prompt:

```bat
cd check
cl /std:c++20 /O2 /EHsc /utf-8 /I shim\inc dump_original.cpp
dump_original.exe ..\upstream\weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 original.bin
```

The result must have sha256
`fc4e4acc3f52937e88a513d33c7d75d36635b67d4ef0a4b88f43427a34acdaf2` (done 2026-12-22, MSVC, x64).

## Credits

Riley Leff (cmix-neif-brainfreeze), Marcus Wölk (cmix-neif), Vladimir Malinovskii
(cmix-neif-beehive), Vladimir Ivanov (fx2-cmix-transformer), Ibrahim Marcouch
(cmix-lex), Kaido Orav (fx2-cmix), Byron Knoll (cmix). GPL-3.0-only, see `LICENSE`.
