// SPDX-License-Identifier: GPL-3.0-only
// Writes the target file of task hutter-weights-1 and checks its hash.
//   node unpack.mjs weights.bin
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";

const BYTES = 9530220;
const SHA256 = "fc4e4acc3f52937e88a513d33c7d75d36635b67d4ef0a4b88f43427a34acdaf2";
const here = (p) => new URL(p, import.meta.url);

if (process.argv.length !== 3) {
  console.error("usage: node unpack.mjs OUTPUT");
  process.exit(2);
}
const blob = readFileSync(here("upstream/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"));
const module = new WebAssembly.Module(readFileSync(here("dist/weights-l1.wasm")));
const { memory, alloc, decode } = new WebAssembly.Instance(module, {}).exports;
const input = alloc(blob.length) >>> 0;
new Uint8Array(memory.buffer, input, blob.length).set(blob);
const output = decode(input, blob.length, BYTES) >>> 0;
const bytes = new Uint8Array(memory.buffer, output, BYTES);
if (createHash("sha256").update(bytes).digest("hex") !== SHA256) throw new Error("wrong output");
writeFileSync(process.argv[2], bytes);
