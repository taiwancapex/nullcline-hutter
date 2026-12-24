// SPDX-License-Identifier: GPL-3.0-only
// WASM bytecode shrinker v2: shrink.mjs + alignment canonicalization + full-stack
// type-aware hierarchical greedy outliner (with drop/select & multi-value support).
// Usage: node shrink_opt_v2.mjs in.wasm out.wasm
import { readFileSync, writeFileSync } from "node:fs";

const [src, dst] = process.argv.slice(2);
const b = readFileSync(src);
let i = 8;
const big = () => {
  let r = 0n, s = 0n, x;
  do { x = b[i++]; r |= BigInt(x & 127) << s; s += 7n; } while (x & 128);
  return { r, s, neg: x & 64 };
};
const u = () => Number(big().r);
const s = () => { const { r, s: n, neg } = big(); return neg ? r - (1n << n) : r; };
const U = (x) => { const o = []; do { const c = x % 128; x = Math.floor(x / 128); o.push(x ? c | 128 : c); } while (x); return o; };
const S = (x) => { const o = []; for (;;) { const c = Number(x & 127n); x >>= 7n; if ((x === 0n && !(c & 64)) || (x === -1n && c & 64)) { o.push(c); return o; } o.push(c | 128); } };
const sl = (a) => { let r = 0n, k = 0n; for (const c of a) { r |= BigInt(c & 127) << k; k += 7n; } return a[a.length - 1] & 64 ? r - (1n << k) : r; };
const vec = (a) => [...U(a.length), ...a.flat()];

const sec = {};
while (i < b.length) { const id = b[i++], n = u(); if (id) sec[id] = [i, i + n]; i += n; }
const at = (id, f) => { if (!sec[id]) return []; i = sec[id][0]; const n = u(), o = []; for (let k = 0; k < n; k++) o.push(f(k)); return o; };

const types = at(1, () => {
  const p = i++;
  const np = u();
  const paramTypes = [...b.subarray(i, i + np)];
  i += np;
  const nr = u();
  const resultTypes = [...b.subarray(i, i + nr)];
  i += nr;
  return { all: [...b.subarray(p, i)], params: np, results: nr, paramTypes, resultTypes };
});
let funcs = at(3, () => u());
const globals = at(6, () => {
  const p = i;
  const gtype = b[i];
  i += 2;
  while (b[i] !== 11) { i++; if (b[i - 1] === 0x41) s(); }
  i++;
  return { bytes: [...b.subarray(p, i)], type: gtype };
});
const exps = at(7, () => {
  const n = u(), name = b.toString("latin1", i, i + n);
  i += n;
  const kind = b[i++];
  return { name, kind, idx: u() };
}).filter((e) => /^[a-zA-Z]/.test(e.name));
if (sec[2] || sec[4] || sec[9]) throw new Error("imports, tables and elements are not handled");

const lebs = (a) => { const o = []; let r = 0, k = 1; for (const c of a) { r += (c & 127) * k; k *= 128; if (c < 128) { o.push(r); r = 0; k = 1; } } return o; };

const ins = () => {
  const op = b[i++];
  const raw = (n) => { const o = [...b.subarray(i, i + n)]; i += n; return o; };
  if (op === 0x02 || op === 0x03 || op === 0x04) { if (b[i] >= 0x40) return { op: [op], args: raw(1) }; return { op: [op], args: U(u()), type: 1 }; }
  if (op === 0x0c || op === 0x0d) return { op: [op], args: U(u()) };
  if (op === 0x0e) { const l = []; for (let n = u() + 1; n--;) l.push(U(u())); return { op: [op], args: [...U(l.length - 1), ...l.flat()] }; }
  if (op === 0x10) return { op: [op], call: u() };
  if (op >= 0x20 && op <= 0x22) return { op: [op], local: u() };
  if (op === 0x23 || op === 0x24) return { op: [op], global: u() };
  if (op >= 0x28 && op <= 0x3e) return { op: [op], args: [...U(u()), ...U(u())] };
  if (op === 0x3f || op === 0x40) return { op: [op], args: raw(1) };
  if (op === 0x41 || op === 0x42) return { op: [op], args: S(s()) };
  if (op === 0x43) return { op: [op], args: raw(4) };
  if (op === 0x44) return { op: [op], args: raw(8) };
  if (op === 0xfc) { const x = u(); if (x < 8) return { op: [op, x], args: [] }; if (x === 10) return { op: [op, x], args: raw(2) }; if (x === 11) return { op: [op, x], args: raw(1) }; throw new Error("0xfc " + x); }
  if (op === 0xfd) {
    const x = u(), o = [op, ...U(x)];
    if (x <= 11 || x === 92 || x === 93) return { op: o, args: [...U(u()), ...U(u())], simd: x };
    if (x === 12) return { op: o, args: raw(16), v128: 1, simd: x };
    if (x === 13) return { op: o, args: raw(16), simd: x };
    if (x >= 21 && x <= 34) return { op: o, args: raw(1), simd: x };
    if (x >= 84 && x <= 91) return { op: o, args: [...U(u()), ...U(u()), ...raw(1)], simd: x };
    return { op: o, args: [], simd: x };
  }
  if (op === 0x1c || op === 0xd0 || op === 0xd2 || op === 0x11 || op === 0xfe) throw new Error("opcode " + op);
  return { op: [op], args: [] };
};

const I32 = 0x7f, I64 = 0x7e, F32 = 0x7d, F64 = 0x7c, V128 = 0x7b;

const sig = (x, localTypes, fnType, glType) => {
  const [o, y] = x.op;
  if (x.call !== undefined) { const t = fnType(x.call); return [t.paramTypes, t.resultTypes]; }
  if (o === 0x01) return [[], []];
  if (o === 0x20) return [[], [localTypes[x.local]]];
  if (o === 0x21) return [[localTypes[x.local]], []];
  if (o === 0x22) return [[localTypes[x.local]], [localTypes[x.local]]];
  if (o === 0x23) return [[], [glType(x.global)]];
  if (o === 0x24) return [[glType(x.global)], []];
  if (o === 0x28 || (o >= 0x2c && o <= 0x2f)) return [[I32], [I32]];
  if (o === 0x29 || (o >= 0x30 && o <= 0x35)) return [[I32], [I64]];
  if (o === 0x2a) return [[I32], [F32]];
  if (o === 0x2b) return [[I32], [F64]];
  if (o === 0x36 || o === 0x3a || o === 0x3b) return [[I32, I32], []];
  if (o === 0x37 || (o >= 0x3c && o <= 0x3e)) return [[I32, I64], []];
  if (o === 0x38) return [[I32, F32], []];
  if (o === 0x39) return [[I32, F64], []];
  if (o === 0x3f) return [[], [I32]];
  if (o === 0x40) return [[I32], [I32]];
  if (o === 0x41) return [[], [I32]];
  if (o === 0x42) return [[], [I64]];
  if (o === 0x43) return [[], [F32]];
  if (o === 0x44) return [[], [F64]];
  if (o === 0x45) return [[I32], [I32]];
  if (o >= 0x46 && o <= 0x4f) return [[I32, I32], [I32]];
  if (o === 0x50) return [[I64], [I32]];
  if (o >= 0x51 && o <= 0x5a) return [[I64, I64], [I32]];
  if (o >= 0x5b && o <= 0x60) return [[F32, F32], [I32]];
  if (o >= 0x61 && o <= 0x66) return [[F64, F64], [I32]];
  if (o >= 0x67 && o <= 0x69) return [[I32], [I32]];
  if (o >= 0x6a && o <= 0x78) return [[I32, I32], [I32]];
  if (o >= 0x79 && o <= 0x7b) return [[I64], [I64]];
  if (o >= 0x7c && o <= 0x8a) return [[I64, I64], [I64]];
  if (o >= 0x8b && o <= 0x91) return [[F32], [F32]];
  if (o >= 0x92 && o <= 0x98) return [[F32, F32], [F32]];
  if (o >= 0x99 && o <= 0x9f) return [[F64], [F64]];
  if (o >= 0xa0 && o <= 0xa6) return [[F64, F64], [F64]];
  if (o === 0xa7) return [[I64], [I32]];
  if (o === 0xa8 || o === 0xa9) return [[F32], [I32]];
  if (o === 0xaa || o === 0xab) return [[F64], [I32]];
  if (o === 0xac || o === 0xad) return [[I32], [I64]];
  if (o === 0xae || o === 0xaf) return [[F32], [I64]];
  if (o === 0xb0 || o === 0xb1) return [[F64], [I64]];
  if (o === 0xb2 || o === 0xb3) return [[I32], [F32]];
  if (o === 0xb4 || o === 0xb5) return [[I64], [F32]];
  if (o === 0xb6) return [[F64], [F32]];
  if (o === 0xb7 || o === 0xb8) return [[I32], [F64]];
  if (o === 0xb9 || o === 0xba) return [[I64], [F64]];
  if (o === 0xbb) return [[F32], [F64]];
  if (o === 0xbc) return [[F32], [I32]];
  if (o === 0xbd) return [[F64], [I64]];
  if (o === 0xbe) return [[I32], [F32]];
  if (o === 0xbf) return [[I64], [F64]];
  if (o === 0xc0 || o === 0xc1) return [[I32], [I32]];
  if (o >= 0xc2 && o <= 0xc4) return [[I64], [I64]];
  if (o === 0xfc) {
    if (y === 0 || y === 1) return [[F32], [I32]];
    if (y === 2 || y === 3) return [[F64], [I32]];
    if (y === 4 || y === 5) return [[F32], [I64]];
    if (y === 6 || y === 7) return [[F64], [I64]];
    if (y === 10 || y === 11) return [[I32, I32, I32], []];
  }
  if (o === 0xfd) {
    const v = x.simd;
    if (v <= 10 || v === 92 || v === 93) return [[I32], [V128]];
    if (v === 11) return [[I32, V128], []];
    if (v === 12) return [[], [V128]];
    if (v === 13 || v === 14) return [[V128, V128], [V128]];
    if (v === 15 || v === 16 || v === 17) return [[I32], [V128]];
    if (v === 18) return [[I64], [V128]];
    if (v === 19) return [[F32], [V128]];
    if (v === 20) return [[F64], [V128]];
    if (v === 21 || v === 22 || v === 24 || v === 25 || v === 27) return [[V128], [I32]];
    if (v === 29) return [[V128], [I64]];
    if (v === 31) return [[V128], [F32]];
    if (v === 33) return [[V128], [F64]];
    if (v === 23 || v === 26 || v === 28) return [[V128, I32], [V128]];
    if (v === 30) return [[V128, I64], [V128]];
    if (v === 32) return [[V128, F32], [V128]];
    if (v === 34) return [[V128, F64], [V128]];
    if (v >= 84 && v <= 87) return [[I32, V128], [V128]];
    if (v >= 88 && v <= 91) return [[I32, V128], []];
    if (v === 82) return [[V128, V128, V128], [V128]];
    if (v === 83) return [[V128], [I32]];
    if ([99, 100, 131, 132, 163, 164, 195, 196].includes(v)) return [[V128], [I32]];
    if ([107, 108, 109, 139, 140, 141, 171, 172, 173, 203, 204, 205].includes(v)) return [[V128, I32], [V128]];
    if ([77, 94, 95, 96, 97, 98, 103, 104, 105, 106, 116, 117, 122, 124, 125, 126, 127, 128, 129, 135, 136, 137, 138, 148, 160, 161, 167, 168, 169, 170, 192, 193, 199, 200, 201, 202, 224, 225, 227, 236, 237, 239].includes(v) || v >= 248) return [[V128], [V128]];
    return [[V128, V128], [V128]];
  }
  return null;
};

const arity = (x) => {
  const [o, y] = x.op;
  if (x.call !== undefined) { const t = types[funcs[x.call]]; return [t.params, t.results]; }
  if (o === 0x00 || o === 0x01 || o === 0x0c || o === 0x0f) return [0, 0];
  if (o === 0x0d || o === 0x0e || o === 0x1a || o === 0x21 || o === 0x24) return [1, 0];
  if (o === 0x1b) return [3, 1];
  if (o === 0x20 || o === 0x23 || o === 0x3f || (o >= 0x41 && o <= 0x44)) return [0, 1];
  if (o === 0x22 || o === 0x40 || (o >= 0x28 && o <= 0x35)) return [1, 1];
  if (o >= 0x36 && o <= 0x3e) return [2, 0];
  if (o === 0x45 || o === 0x50 || (o >= 0x67 && o <= 0x69) || (o >= 0x79 && o <= 0x7b) || (o >= 0x8b && o <= 0x91) || (o >= 0x99 && o <= 0x9f) || (o >= 0xa7 && o < 0xfc)) return [1, 1];
  if (o >= 0x46 && o <= 0xa6) return [2, 1];
  if (o === 0xfc) return y < 8 ? [1, 1] : [3, 0];
  const v = x.simd;
  if (v <= 10 || v === 92 || v === 93) return [1, 1];
  if (v === 11) return [2, 0];
  if (v === 12) return [0, 1];
  if (v === 13 || v === 14) return [2, 1];
  if (v >= 15 && v <= 20) return [1, 1];
  if ([21, 22, 24, 25, 27, 29, 31, 33].includes(v)) return [1, 1];
  if (v >= 23 && v <= 34) return [2, 1];
  if (v >= 84 && v <= 87) return [2, 1];
  if (v >= 88 && v <= 91) return [2, 0];
  if (v === 82) return [3, 1];
  if ([77, 83, 94, 95, 96, 97, 98, 99, 100, 103, 104, 105, 106, 116, 117, 122, 124, 125, 126, 127, 128, 129, 131, 132, 135, 136, 137, 138, 148, 160, 161, 163, 164, 167, 168, 169, 170, 192, 193, 195, 196, 199, 200, 201, 202, 224, 225, 227, 236, 237, 239].includes(v) || v >= 248) return [1, 1];
  return [2, 1];
};
const isMem = (x) => (x.op[0] >= 0x28 && x.op[0] <= 0x3e) || (x.op[0] === 0xfd && (x.simd <= 11 || x.simd === 92 || x.simd === 93 || (x.simd >= 84 && x.simd <= 91)));
const accesses = (code) => {
  const st = [], bl = [], out = [];
  code.forEach((x, n) => {
    const o = x.op[0];
    if (o === 4) st.pop();
    if (o >= 2 && o <= 4) { bl.push([st.length, x.args[0]]); return; }
    if (o === 5) { st.length = bl[bl.length - 1][0]; return; }
    if (o === 11) { const t = bl.pop(); if (t) { st.length = t[0]; if (t[1] !== 0x40) st.push(n); } return; }
    const [inp, r] = arity(x), a = inp ? st.splice(-inp, inp) : [];
    if (a.length < inp || a.includes(undefined)) throw new Error("stack at " + n);
    if (isMem(x)) out.push([x, a[0]]);
    for (let j = 0; j < r; j++) st.push(n);
  });
  return out;
};

let bodies = at(10, (k) => {
  const end = u() + i, locals = [];
  for (let n = u(); n--;) { const c = u(), t = b[i++]; for (let j = 0; j < c; j++) locals.push(t); }
  let code = [];
  while (i < end) {
    let x = ins();
    if (x.v128) {
      const f = Buffer.from(x.args), w = f.readInt32LE(0);
      if ([4, 8, 12].every((q) => f.readInt32LE(q) === w)) {
        const a = [0x41, ...S(BigInt(w))], c = a.length <= 5 ? a : [0x43, ...f.subarray(0, 4)];
        code.push({ op: [c[0]], args: c.slice(1) });
        const simdOp = c[0] === 0x41 ? 17 : 19;
        x = { op: [0xfd, simdOp], args: [], simd: simdOp };
      }
    }
    const p = code[code.length - 1];
    if (x.op[0] === 0x20 && p?.op[0] === 0x21 && p.local === x.local) { p.op = [0x22]; continue; }
    code.push(x);
  }
  for (let e = 0; e < code.length; e++) {
    if (code[e].op[0] !== 0xfc || code[e].op[1] < 10 || code[e + 1].op[0] !== 0x0b) continue;
    let g = e, o;
    while (g > e - 12 && g > 0 && !(code[g].op[0] === 0x0d && code[g].args[0] === 0 && code[g - 1].op[0] === 0x45)) g--;
    if (g <= e - 12 || g <= 0) continue;
    for (o = g - 2; o > 0 && ![2, 3, 4, 5, 11, 12, 13, 14, 15].includes(code[o].op[0]); o--);
    if (code[o].op[0] !== 2 || code[o].args[0] !== 0x40) continue;
    const c = code[g - 2];
    if (c.op[0] === 0x22) c.op = [0x21]; else if (c.op[0] !== 0x20) continue;
    code.splice(e + 1, 1);
    code.splice(c.op[0] === 0x20 ? g - 2 : g - 1, c.op[0] === 0x20 ? 3 : 2);
    code.splice(o, 1);
    e -= 4;
  }
  for (let n = 0, seen = new Set(), open = [], np = types[funcs[k]].params; n < code.length; n++) {
    const x = code[n], o = x.op[0];
    if (o === 3 || o === 2 || o === 4) open.push(o);
    if (o === 11) open.pop();
    const w = (o === 0x41 || o === 0x43) && x.args.every((q) => q === 0) ? code[n + 1].op[0] === 0xfd ? 2 : 1 : 0, y = code[n + w];
    if (w && !open.includes(3) && y.op[0] === 0x21 && y.local >= np) {
      let free = !seen.has(y.local);
      if (!free) {
        let d = 0, e = n + w;
        while (++e < code.length) { const q = code[e].op[0]; if (q >= 2 && q <= 4) d++; if (q === 5 && !d) break; if (q === 11 && !d--) break; }
        if (!code.slice(e).some((q) => q.local === y.local)) {
          const t = np + locals.length, from = y.local;
          locals.push(locals[from - np]);
          for (const q of code.slice(n, e)) if (q.local === from) q.local = t;
          free = true;
        }
      }
      if (free) { code.splice(n, w + 1); n--; continue; }
    }
    if (o === 0x21 || o === 0x22) seen.add(x.local);
  }
  for (let e = 0; e < code.length; e++) if (code[e].op[0] === 0x43) {
    let v = Buffer.from(code[e].args).readFloatLE(0);
    if (code[e + 1].op[0] === 0x94 && Math.abs(v) < 0.5 && Number.isInteger(Math.log2(Math.abs(v)))) { v = 1 / v; if (Math.abs(v) <= 8191) code[e + 1] = { op: [0x95], args: [] }; }
    if (v !== Math.trunc(v) || Object.is(v, -0) || Math.abs(v) > 8191) continue;
    code.splice(e, 1, { op: [0x41], args: S(BigInt(v)) }, { op: [0xb2], args: [] });
  }
  const np = types[funcs[k]].params, used = new Map();
  for (const x of code) if (x.local >= np) used.set(x.local, (used.get(x.local) || 0) + 1);
  const sorted = [...used].sort((p, q) => q[1] - p[1]).map((x) => x[0]);
  const low = sorted.slice(0, Math.max(0, 128 - np)), high = sorted.slice(128 - np > 0 ? 128 - np : 0);
  const byType = (a) => [...a].sort((p, q) => locals[p - np] - locals[q - np] || p - q);
  const hs = byType(high), ls = byType(low), map = new Map();
  if (hs.length) { const t = locals[hs[0] - np]; ls.sort((p, q) => (locals[p - np] === t) - (locals[q - np] === t) || locals[p - np] - locals[q - np] || p - q); }
  const order = [...ls, ...hs], runs = [];
  const newLocalTypes = [...types[funcs[k]].paramTypes];
  order.forEach((x, n) => { map.set(x, np + n); const t = locals[x - np]; newLocalTypes.push(t); if (runs.length && runs[runs.length - 1][1] === t) runs[runs.length - 1][0]++; else runs.push([1, t]); });
  for (const x of code) if (x.local >= np) x.local = map.get(x.local);
  return { runs, code, localTypes: newLocalTypes };
});

const emit = (f, fn, gl) => {
  const c = f.code.map((x) => [...x.op, ...(x.args ?? U(x.call !== undefined ? fn(x.call) : x.global !== undefined ? gl(x.global) : x.local))]).flat();
  const h = [...U(f.runs.length), ...f.runs.map(([n, t]) => [...U(n), t]).flat()];
  return [...h, ...c];
};

const to = bodies.map((_, k) => k), seen = new Map();
bodies.forEach((f, k) => { const key = funcs[k] + ":" + emit(f, (x) => to[x], (x) => x).join(); if (seen.has(key)) to[k] = seen.get(key); else seen.set(key, k); });
const live = new Set(), visit = (k) => { k = to[k]; if (live.has(k)) return; live.add(k); for (const x of bodies[k].code) if (x.call !== undefined) visit(x.call); };
for (const e of exps) if (e.kind === 0) visit(e.idx);
const keep = [...live].sort((p, q) => p - q), fi = new Map(keep.map((k, n) => [k, n])), fn = (k) => fi.get(to[k]);
const gu = new Set(exps.filter((e) => e.kind === 3).map((e) => e.idx)); for (const k of keep) for (const x of bodies[k].code) if (x.global !== undefined) gu.add(x.global);
const gk = [...gu].sort((p, q) => p - q), gl = (g) => gk.indexOf(g);

// addresses
{
  const all = [], len = (x) => U(x).length;
  for (const k of keep) {
    const code = bodies[k].code, cut = new Set();
    for (const [x, n] of accesses(code)) {
      const [al, off] = lebs(x.args), rest = x.args.slice(U(al).length + len(off));
      const set = (o) => { x.args = [...U(al), ...U(o), ...rest]; };
      const p = code[n], c = code[n - 1];
      if (p.op[0] === 0x41) all.push({ p, a: Number(sl(p.args)) + off, set, now: 1 + p.args.length + len(off) });
      else if (p.op[0] === 0x6a && c.op[0] === 0x41 && sl(c.args) >= 0n) { set(off + Number(sl(c.args))); cut.add(p).add(c); }
    }
    bodies[k].code = code.filter((x) => !cut.has(x));
  }
  const others = {}, own = new Set(all.map((v) => v.p));
  for (const k of keep) for (const x of bodies[k].code) if (x.op[0] === 0x41 && !own.has(x) && x.args.length > 1) { const q = Number(sl(x.args)); others[q] = (others[q] || 0) + 1; }
  for (;;) {
    let best = [0];
    for (const q of [...all.map((v) => v.a), ...Object.keys(others).map(Number)]) {
      const l = S(BigInt(q)).length, own = (others[q] || 0) * (l - 1) - l - 4;
      if (q < 0) continue;
      const near = all.filter((v) => v.a >= q && v.now > 2 + len(v.a - q));
      const gain = near.reduce((t, v) => t + v.now - 2 - len(v.a - q), Math.min(own, 0));
      if (gain > best[0]) best = [gain, q, near];
    }
    if (!best[0]) break;
    for (const v of best[2]) { v.p.args = S(BigInt(best[1])); v.set(v.a - best[1]); v.now = 2 + len(v.a - best[1]); }
  }
}

// Canonicalize memarg alignment to 0 (always valid in WASM; merges aligned/unaligned loads & stores)
for (const k of keep) {
  for (const x of bodies[k].code) {
    if (isMem(x)) {
      const [al, off] = lebs(x.args);
      const rest = x.args.slice(U(al).length + U(off).length);
      x.args = [0, ...U(off), ...rest];
    }
  }
}

// constants as globals
{
  const c = new Map();
  const note = (k, type, xs, cost, init) => { const v = c.get(k) ?? c.set(k, { type, cost, init, xs: [] }).get(k); v.xs.push(xs); };
  for (const k of keep) {
    const code = bodies[k].code;
    code.forEach((x, n) => {
      if (x.op[0] !== 0x41 && x.op[0] !== 0x43) return;
      const y = code[n + 1], z = code[n + 2], splat = (q) => q.op[0] === 0xfd && (q.op[1] === 17 || q.op[1] === 19);
      const len = x.args.length + 1;
      if (splat(y)) { const w = x.op[0] === 0x43 ? x.args : [...Buffer.from(new Int32Array([Number(BigInt.asIntN(32, sl(x.args)))]).buffer)]; note("v" + w, 0x7b, [code, x, y], len + 2, [0xfd, 12, ...w, ...w, ...w, ...w]); return; }
      if (y.op[0] === 0xb2) {
        const w = [...Buffer.from(new Float32Array([Number(sl(x.args))]).buffer)];
        if (splat(z)) note("v" + w, 0x7b, [code, x, y, z], len + 3, [0xfd, 12, ...w, ...w, ...w, ...w]);
        else note("f" + w, 0x7d, [code, x, y], len + 1, [0x43, ...w]);
        return;
      }
      note(x.op[0] + ":" + x.args, x.op[0] === 0x41 ? 0x7f : 0x7d, [code, x], len, [x.op[0], ...x.args]);
    });
  }
  const best = [...c.values()].map((v) => ({ ...v, gain: v.xs.length * (v.cost - 2) - v.init.length - 3 })).filter((v) => v.gain > 0).sort((p, q) => q.gain - p.gain);
  for (const v of best) {
    if (gk.length > 126) break;
    globals.push({ bytes: [v.type, 0, ...v.init, 11], type: v.type });
    gk.push(globals.length - 1);
    for (const [code, x, ...rest] of v.xs) {
      const n = code.indexOf(x);
      code.splice(n, 1 + rest.length, { op: [0x23], global: globals.length - 1 });
    }
  }
}

// ============================================================================
// HIERARCHICAL GREEDY STACK-AWARE OUTLINER v2
// ============================================================================
const instBytes = (x) => x.op.length + (x.args ? x.args.length : U(x.call !== undefined ? fn(x.call) : x.global !== undefined ? gl(x.global) : x.local).length);
const instKey = (x) => {
  if (x.call !== undefined) return "C" + to[x.call];
  if (x.global !== undefined) return "G" + x.global;
  if (x.local !== undefined) return "L" + x.op[0] + ":" + x.local;
  return x.op.join(".") + ":" + x.args.join(",");
};

const isOutlineable = (x) => {
  const o = x.op[0];
  if (o <= 0x0f) return false;
  if (o === 0x1a || o === 0x1b) return false;
  if (o >= 0x20 && o <= 0x22) return false;
  return true;
};

const fnTypeOf = (callIdx) => types[funcs[to[callIdx]]];
const glTypeOf = (gIdx) => globals[gIdx].type;

const seqSignature = (seq) => {
  const st = [];
  const params = [];
  let byteLen = 0;
  for (const x of seq) {
    if (!isOutlineable(x)) return null;
    const sg = sig(x, null, fnTypeOf, glTypeOf);
    if (!sg) return null;
    const [insT, outsT] = sg;
    byteLen += instBytes(x);
    for (let j = insT.length - 1; j >= 0; j--) {
      if (st.length > 0) {
        const top = st.pop();
        if (top !== insT[j]) return null;
      } else {
        params.unshift(insT[j]);
      }
    }
    for (const t of outsT) st.push(t);
  }
  return { paramTypes: params, resultTypes: st, byteLen };
};

const findOrCreateType = (paramTypes, resultTypes) => {
  const all = [0x60, ...U(paramTypes.length), ...paramTypes, ...U(resultTypes.length), ...resultTypes];
  const key = all.join();
  const idx = types.findIndex((t) => t.all.join() === key);
  if (idx >= 0) return { idx, isNew: false, cost: 0 };
  return { idx: -1, isNew: true, all, cost: all.length };
};

const MAX_LEN = 16;
const MAX_ITERS = Number(process.env.MAX_OUTLINE || 120);
let outlinedCount = 0;
let totalSaved = 0;

for (let iter = 0; iter < MAX_ITERS; iter++) {
  const nextFnIndex = keep.length;
  const callCost = 1 + U(nextFnIndex).length;

  const candMap = new Map();
  for (const k of keep) {
    const code = bodies[k].code;
    const keys = code.map(instKey);
    const ok = code.map(isOutlineable);
    const n = code.length;
    for (let start = 0; start < n; start++) {
      if (!ok[start]) continue;
      let key = "";
      for (let len = 1; len <= MAX_LEN && start + len <= n; len++) {
        if (!ok[start + len - 1]) break;
        key = len === 1 ? keys[start] : key + "|" + keys[start + len - 1];
        let entry = candMap.get(key);
        if (!entry) {
          entry = { func: k, start, len, count: 0, lastFunc: -1, lastEnd: -1 };
          candMap.set(key, entry);
        }
        if (entry.lastFunc !== k || start >= entry.lastEnd) {
          entry.count++;
          entry.lastFunc = k;
          entry.lastEnd = start + len;
        }
      }
    }
  }

  let best = null;
  for (const [key, entry] of candMap) {
    if (entry.count < 2) continue;
    const seq = bodies[entry.func].code.slice(entry.start, entry.start + entry.len);
    const sg = seqSignature(seq);
    if (!sg) continue;
    if (sg.resultTypes.length > 3) continue;
    if (sg.byteLen <= callCost) continue;
    const bodyLen = 1 + sg.paramTypes.length * 2 + sg.byteLen + 1;
    const tInfo = findOrCreateType(sg.paramTypes, sg.resultTypes);
    const overhead = 1 + U(bodyLen).length + bodyLen + tInfo.cost;
    const gain = entry.count * (sg.byteLen - callCost) - overhead;
    if (gain > 0 && (!best || gain > best.gain)) {
      best = { key, seq, sg, count: entry.count, gain, tInfo };
    }
  }

  if (!best) break;

  let tIdx = best.tInfo.idx;
  if (best.tInfo.isNew) {
    tIdx = types.push({
      all: best.tInfo.all,
      params: best.sg.paramTypes.length,
      results: best.sg.resultTypes.length,
      paramTypes: best.sg.paramTypes,
      resultTypes: best.sg.resultTypes,
    }) - 1;
  }
  const helperId = bodies.length;
  const helperCode = [];
  for (let p = 0; p < best.sg.paramTypes.length; p++) {
    helperCode.push({ op: [0x20], local: p });
  }
  for (const x of best.seq) {
    helperCode.push({ ...x, op: [...x.op], args: x.args ? [...x.args] : undefined });
  }
  helperCode.push({ op: [0x0b], args: [] });

  const targetLen = best.seq.length;
  for (const k of keep) {
    const code = bodies[k].code;
    const outCode = [];
    for (let pos = 0; pos < code.length; ) {
      let match = pos + targetLen <= code.length;
      if (match) {
        let key = "";
        for (let j = 0; j < targetLen; j++) {
          if (!isOutlineable(code[pos + j])) { match = false; break; }
          key = j === 0 ? instKey(code[pos + j]) : key + "|" + instKey(code[pos + j]);
        }
        if (match && key !== best.key) match = false;
      }
      if (match) {
        outCode.push({ op: [0x10], call: helperId });
        pos += targetLen;
      } else {
        outCode.push(code[pos]);
        pos++;
      }
    }
    bodies[k].code = outCode;
  }

  bodies.push({ runs: [], code: helperCode, localTypes: [...best.sg.paramTypes] });
  funcs.push(tIdx);
  to.push(helperId);
  fi.set(helperId, keep.length);
  keep.push(helperId);
  outlinedCount++;
  totalSaved += best.gain;
}

const tu = [], ti = (t) => { const key = types[t].all.join(); let n = tu.findIndex((x) => x.join() === key); if (n < 0) { n = tu.length; tu.push(types[t].all); } return n; };
for (const k of keep) for (const x of bodies[k].code) if (x.type) x.args = U(ti(x.args[0]));
const fts = keep.map((k) => U(ti(funcs[k])));
const out = [0, 0x61, 0x73, 0x6d, 1, 0, 0, 0], section = (id, a) => { if (a.length) out.push(id, ...U(a.length), ...a); };
section(1, vec(tu));
section(3, vec(fts));
section(5, [...b.subarray(...sec[5])]);
if (gk.length) section(6, vec(gk.map((g) => globals[g].bytes)));
section(7, vec(exps.map((e) => [...U(e.name.length), ...Buffer.from(e.name), e.kind, ...U(e.kind === 0 ? fn(e.idx) : e.kind === 3 ? gl(e.idx) : e.idx)])));
section(10, vec(keep.map((k) => { const c = emit(bodies[k], fn, gl); return [...U(c.length), ...c]; })));
if (sec[11]) section(11, [...b.subarray(...sec[11])]);
writeFileSync(dst, Buffer.from(out));
console.log(`${b.length} -> ${out.length} (outlined ${outlinedCount} helpers, est saved ${totalSaved}, total funcs ${keep.length})`);
