// Builds the new blob: node pack.mjs encoder.wasm old.c5 out.bin
import { readFileSync, writeFileSync } from "node:fs";
const [wasm, oldPath, out] = process.argv.slice(2);
const old = readFileSync(oldPath);
const u = (i) => old.readUInt32LE(8 + 4 * i);
const [count, inA, lenA, carried, lenM, lenS] = [0, 1, 2, 3, 4, 5].map(u);
const { exports: e } = (await WebAssembly.instantiate(readFileSync(wasm))).instance;
const put = (b) => { const p = e.alloc(b.length); new Uint8Array(e.memory.buffer).set(b, p); return p; };
const head = Buffer.alloc(12);
head.writeUInt32LE((count | (inA << 16)) >>> 0, 0);
head.writeUInt32LE(carried, 8);
const pOld = put(old), pHead = put(head), pOut = e.alloc(1 << 22);
const t = Date.now();
const n = e.encode(pOld, old.length, pHead, pOut);
const stream = Buffer.from(new Uint8Array(e.memory.buffer, pOut, n));
head.writeUInt32LE(n, 4);
// the baseline keeps 7 bytes per weight tensor of stream A before stream B's tail
const tensorsA = Number(process.env.PAR);
const tail = old.subarray(32 + lenA + lenM + lenS + 7 * tensorsA);
writeFileSync(out, Buffer.concat([head, stream, tail]));
console.log(`stream ${n}, tail ${tail.length}, blob ${12 + n + tail.length}, ${(Date.now() - t) / 1000} s`);
