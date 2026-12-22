// SPDX-License-Identifier: GPL-3.0-only
// Decoder for the Nullcline task "hutter-weights-1", derived from weights-l1:
// magnitudes, signs and floats of stream A have new models (model.rs), and one
// range coder replaces the separate streams. With the feature "enc" the same code
// is the encoder: every coding step gets the true bit and the model stays in step.
//
// weights-l1 is a Rust port, 2026, of the BFSGA002 reader in src/tf1/weights_io_compressed.cpp of
// cmix-neif-brainfreeze (Riley Leff), itself derived from cmix-neif (Marcus Wölk)
// and fx2-cmix-transformer (Vladimir Ivanov). Changes: no stamped name list, the
// rope tables are not computed, and the tensors are written as one flat file
// (the format is described in ../README.md).
//
// Raw pointers keep the module small. A damaged blob can only make it trap or
// return wrong bytes: it has no access to anything outside its own memory.
#![no_std]
use core::arch::wasm32::{memory_grow, memory_size, unreachable};
use core::ptr::{copy_nonoverlapping, null_mut};
mod model;
use model::*;
#[cfg(feature = "enc")]
#[allow(dead_code)]
mod old;
#[cfg(feature = "enc")]
pub static mut BITS: *mut u8 = null_mut();
#[cfg(feature = "enc")]
pub static mut NBITS: usize = 0;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unreachable()
}

extern "C" {
    static __heap_base: u8;
}
static mut TOP: usize = 0;

/// Bump allocator; short-lived buffers are released by resetting TOP.
pub unsafe fn raw(bytes: usize) -> *mut u8 {
    if TOP == 0 {
        TOP = &raw const __heap_base as usize;
    }
    let at = (TOP + 15) & !15;
    TOP = at + bytes;
    let pages = (TOP + 65535) >> 16;
    let have = memory_size(0);
    if pages > have && memory_grow(0, pages - have) == usize::MAX {
        unreachable()
    }
    at as *mut u8
}
pub unsafe fn zeroed<T>(n: usize) -> *mut T {
    let bytes = n * core::mem::size_of::<T>();
    let p = raw(bytes);
    p.write_bytes(0, bytes);
    p as *mut T
}
pub unsafe fn filled<T: Copy>(n: usize, v: T) -> *mut T {
    let p = raw(n * core::mem::size_of::<T>()) as *mut T;
    fill(p, n, v);
    p
}
pub unsafe fn fill<T: Copy>(p: *mut T, n: usize, v: T) {
    for i in 0..n {
        *p.add(i) = v;
    }
}

#[derive(Clone, Copy)]
pub struct Count {
    n0: u16,
    n1: u16,
}
pub const NEW: Count = Count { n0: 1, n1: 1 };
pub const HALF: u16 = 1024;

pub struct Dec {
    p: *const u8,
    end: *const u8,
    range: u32,
    code: u32,
    #[cfg(feature = "enc")]
    low: u64,
    #[cfg(feature = "enc")]
    out: *mut u8,
    #[cfg(feature = "enc")]
    next: usize,
}
impl Dec {
    /// `p` points behind the encoder's initial zero byte.
    unsafe fn new(p: *const u8, end: *const u8) -> Dec {
        let mut d = Dec {
            p,
            end,
            range: u32::MAX,
            code: 0,
            #[cfg(feature = "enc")]
            low: 0,
            #[cfg(feature = "enc")]
            out: null_mut(),
            #[cfg(feature = "enc")]
            next: 0,
        };
        for _ in 0..4 {
            d.shift();
        }
        d
    }
    unsafe fn shift(&mut self) {
        let b = if self.p < self.end {
            let b = *self.p;
            self.p = self.p.add(1);
            b
        } else {
            0
        };
        self.code = (self.code << 8) | b as u32;
    }
    /// Codes one bit that is 0 with probability bound / range.
    #[cfg(not(feature = "enc"))]
    #[inline(never)]
    unsafe fn narrow(&mut self, bound: u32, _truth: u32) -> u32 {
        let bit = (self.code >= bound) as u32;
        if bit == 0 {
            self.range = bound;
        } else {
            self.code -= bound;
            self.range -= bound;
        }
        while self.range < 1 << 24 {
            self.shift();
            self.range <<= 8;
        }
        bit
    }
    #[cfg(feature = "enc")]
    #[inline(never)]
    unsafe fn narrow(&mut self, bound: u32, truth: u32) -> u32 {
        if truth == 0 {
            self.range = bound;
        } else {
            self.low += bound as u64;
            self.range -= bound;
        }
        if self.low >> 32 != 0 {
            // carry into the bytes already written
            self.low &= 0xffff_ffff;
            let mut q = self.out;
            loop {
                q = q.sub(1);
                *q = (*q).wrapping_add(1);
                if *q != 0 {
                    break;
                }
            }
        }
        while self.range < 1 << 24 {
            self.emit();
            self.range <<= 8;
        }
        truth
    }
    #[cfg(feature = "enc")]
    unsafe fn emit(&mut self) {
        *self.out = (self.low >> 24) as u8;
        self.out = self.out.add(1);
        self.low = (self.low << 8) & 0xffff_ffff;
    }
    /// A bit that is 1 with probability p; `truth` matters to the encoder only.
    pub unsafe fn code(&mut self, p: f32, truth: u32) -> u32 {
        self.narrow((self.range >> 16) * ((1.0 - p) * 65536.0) as u32, truth)
    }
    unsafe fn split(&mut self, p: u32) -> u32 {
        #[cfg(feature = "enc")]
        let truth = {
            self.next += 1;
            *BITS.add(self.next - 1) as u32
        };
        #[cfg(not(feature = "enc"))]
        let truth = 0;
        self.narrow((self.range >> 11) * p, truth)
    }
    unsafe fn tree(&mut self, probs: *mut u16, bits: u32) -> u32 {
        let mut node = 1u32;
        for _ in 0..bits {
            let q = &mut *probs.add(node as usize);
            let bit = self.split(*q as u32);
            if bit == 0 {
                *q += (2048 - *q) >> 5;
            } else {
                *q -= *q >> 5;
            }
            node = node << 1 | bit;
        }
        node - (1 << bits)
    }
    pub unsafe fn cbit(&mut self, n: *mut Count, limit: u32) -> u32 {
        let n = &mut *n;
        let p = 2048 * n.n0 as u32 / (n.n0 as u32 + n.n1 as u32);
        let bit = self.split(p.clamp(1, 2047));
        if bit == 0 {
            n.n0 += 1;
        } else {
            n.n1 += 1;
        }
        if n.n0 as u32 + n.n1 as u32 > limit {
            n.n0 = (n.n0 >> 1).max(1);
            n.n1 = (n.n1 >> 1).max(1);
        }
        bit
    }
    unsafe fn ctree(&mut self, nodes: *mut Count, bits: u32, limit: u32) -> u32 {
        let mut node = 1u32;
        for _ in 0..bits {
            node = node << 1 | self.cbit(nodes.add(node as usize), limit);
        }
        node - (1 << bits)
    }
}

const NAMES: usize = 76;
const SLOTS: usize = 17; // no layer, then layers 0..15

#[derive(Clone, Copy)]
struct Name {
    text: *mut u8,
    len: usize,
    block: bool,
    head: [u8; 35], // dtype, ndim, dimensions, encoding
    head_len: usize,
    next: usize,
}
#[derive(Clone, Copy)]
pub struct Tensor {
    pub data: *mut u8,
    pub rows: usize,
    pub cols: usize,
    bytes: usize,
    head: [u8; 35], // the layers of one name may differ in shape
}

unsafe fn same(a: *const u8, b: *const u8, n: usize) -> bool {
    compare(a, b, n) == 0
}
unsafe fn compare(a: *const u8, b: *const u8, n: usize) -> i32 {
    for i in 0..n {
        let d = *a.add(i) as i32 - *b.add(i) as i32;
        if d != 0 {
            return d;
        }
    }
    0
}
unsafe fn contains(n: &Name, part: &[u8]) -> bool {
    (0..(n.len + 1).saturating_sub(part.len()))
        .any(|i| same(n.text.add(i), part.as_ptr(), part.len()))
}

/// Running statistics that pick one of 24 width contexts for the next value.
struct Width {
    cs: *mut u64,
    total: u64,
    seen: u64,
    rows: u64,
}
impl Width {
    unsafe fn bucket(&self, rs: u64, k: usize) -> usize {
        let m = ((self.total * 65536 + 64 * 190054) / (self.seen + 64)).max(1);
        let rr = (rs * 65536 + 64 * m) / (k as u64 + 64);
        let cc = (*self.cs.add(k) * 65536 + 64 * m) / (self.rows + 64);
        let b = 8 * rr * cc / (m * 65536);
        b.clamp(8, 31) as usize - 8
    }
    unsafe fn add(&mut self, k: usize, a: u64) {
        *self.cs.add(k) += a;
        self.total += a;
        self.seen += 1;
    }
}

/// The stored row order of a key tensor carries the first bytes of stream B.
unsafe fn row_order(t: Tensor, key: u8, x: *mut u32, nx: usize) {
    let rn = if key == 0x60 { 64 } else { t.rows };
    let g = if key & 0x20 != 0 { 64 } else { rn };
    let c = t.bytes / t.rows;
    let mut base = 0;
    while base < rn {
        for k in 0..g {
            let mut carry = 0u64;
            for j in k + 1..g {
                carry += (compare(t.data.add((base + j) * c), t.data.add((base + k) * c), c) < 0) as u64;
            }
            for i in 0..nx {
                carry += *x.add(i) as u64 * (g - k) as u64;
                *x.add(i) = carry as u32;
                carry >>= 32;
            }
        }
        base += g;
    }
}

#[no_mangle]
pub unsafe extern "C" fn alloc(len: usize) -> *mut u8 {
    raw(len)
}

#[no_mangle]
pub unsafe extern "C" fn decode(blob: *const u8, blob_len: usize, out_len: usize) -> *mut u8 {
    // Header: tensors in all, tensors before stream B, bytes of the first stream,
    // bytes carried by row orders
    let u = |i: usize| (blob.add(4 * i) as *const u32).read_unaligned() as usize;
    let (count, in_a, len_a, carried) = (u(0) & 0xffff, u(0) >> 16, u(1), u(2));
    let end = blob.add(blob_len);
    let tail = blob.add(12 + len_a);
    let mut dec = Dec::new(blob.add(12), tail);
    #[cfg(feature = "enc")]
    {
        dec.out = ENC_OUT;
    }
    let mut md = Model::new();
    let mut before = usize::MAX;

    let nx = carried / 4 + 1;
    let x: *mut u32 = zeroed(nx);
    let (mut zrow, mut tname, mut tblock, mut tmeta) = (NEW, NEW, NEW, NEW);
    let cmeta = filled(65536, NEW);
    let cplane = filled(512, NEW);
    let plane = filled(1024, HALF);
    let bf_hi = filled(256, HALF);
    let bf_lo = filled(65536, HALF);
    let cint4 = filled(24 * 16, NEW);
    let f32_lo = filled(257 * 256, HALF);
    let char_trees: *mut *mut Count = zeroed(65536);
    let bf16c: *mut *mut u16 = zeroed(NAMES);
    let f32hc: *mut *mut Count = zeroed(NAMES);
    let mut meta_prev = 0usize;

    let none = Tensor { data: null_mut(), rows: 0, cols: 0, bytes: 0, head: [0; 35] };
    let tensors = filled(NAMES * SLOTS, none);
    let names: *mut Name = zeroed(NAMES);
    let mut n_names = 0;
    let (mut prev, mut prev_blk) = (usize::MAX, usize::MAX);

    for i in 0..count {
        if i == in_a {
            #[cfg(feature = "enc")]
            {
                for _ in 0..4 {
                    dec.emit();
                }
                ENC_OUT = dec.out;
                return null_mut();
            }
            let tail_len = end as usize - tail as usize;
            let b = raw(carried + tail_len);
            copy_nonoverlapping(x as *const u8, b, carried);
            copy_nonoverlapping(tail, b.add(carried), tail_len);
            dec = Dec::new(b, b.add(carried + tail_len));
            fill(cint4, 24 * 16, NEW);
            zrow = NEW;
            fill(f32_lo, 257 * 256, HALF);
            for c in 0..NAMES {
                if !(*bf16c.add(c)).is_null() {
                    fill(*bf16c.add(c), 257 * 256, HALF);
                }
                if !(*f32hc.add(c)).is_null() {
                    fill(*f32hc.add(c), 5 * 256, NEW);
                }
            }
        }

        macro_rules! meta {
            () => {{
                meta_prev = dec.ctree(cmeta.add(meta_prev * 256), 8, 255) as usize;
                meta_prev as u8
            }};
        }

        // Name: the one that followed last time, or spelled out.
        let mut blk = usize::MAX;
        let mut ci;
        if dec.cbit(&mut tname, 255) != 0 {
            ci = (*names.add(prev)).next;
            if (*names.add(ci)).block {
                blk = if dec.cbit(&mut tblock, 255) != 0 { prev_blk } else { prev_blk.wrapping_add(1) };
            }
        } else {
            let mut len = meta!() as usize;
            let nm = raw(256);
            let (mut c2, mut c1) = (0usize, 0usize);
            for k in 0..len {
                let slot = &mut *char_trees.add(c2 << 8 | c1);
                if slot.is_null() {
                    *slot = filled(256, NEW);
                }
                c2 = c1;
                c1 = dec.ctree(*slot, 8, 255) as usize;
                *nm.add(k) = c1 as u8;
            }
            if len > 7 && same(nm, b"blocks.".as_ptr(), 7) {
                let mut j = 7;
                let mut n = 0;
                while j < len && (*nm.add(j)).is_ascii_digit() {
                    n = n * 10 + (*nm.add(j) - b'0') as usize;
                    j += 1;
                }
                *nm.add(7) = b'#';
                for k in 0..len - j {
                    *nm.add(8 + k) = *nm.add(j + k);
                }
                len = len - j + 8;
                blk = n;
            }
            ci = 0;
            while ci < n_names {
                let n = &*names.add(ci);
                if n.len == len && same(n.text, nm, len) {
                    break;
                }
                ci += 1;
            }
            if ci == n_names {
                if ci == NAMES {
                    unreachable()
                }
                let n = &mut *names.add(ci);
                n.text = nm;
                n.len = len;
                n.block = blk != usize::MAX;
                n_names += 1;
            }
        }

        let name = &mut *names.add(ci);
        if dec.cbit(&mut tmeta, 255) == 0 {
            name.head[0] = meta!();
            name.head[1] = meta!();
            name.head_len = 3 + 4 * name.head[1] as usize;
            for k in 2..name.head_len {
                name.head[k] = meta!();
            }
        }
        if prev != usize::MAX {
            (*names.add(prev)).next = ci;
        }
        prev = ci;
        if blk != usize::MAX {
            prev_blk = blk;
        }

        let ndim = name.head[1] as usize;
        let dim = |d: usize| (name.head.as_ptr().add(2 + 4 * d) as *const u32).read_unaligned() as usize;
        let numel: usize = (0..ndim).map(dim).product();
        let rows = if ndim > 1 { dim(0) } else { 1 };
        let cols = numel / rows;
        let bytes = numel * match name.head[0] { 0 => 1, 1 => 2, _ => 4 };
        let code = name.head[name.head_len - 1];
        let (key, enc) = (code & 0x60, code & 0x1f);
        let slot = tensors.add(ci * SLOTS + blk.wrapping_add(1));
        if enc == 4 || enc == 5 {
            continue; // rope tables: computed from rope.inv_freq, not stored
        }
        let t = Tensor { data: zeroed(bytes), rows, cols, bytes, head: name.head };
        *slot = t;
        let data = t.data;
        #[cfg(feature = "enc")]
        let truth = (*old::TS.add(ci * SLOTS + blk.wrapping_add(1))).data as *const u8;
        #[cfg(not(feature = "enc"))]
        let truth = null_mut();

        match enc {
            6 if i < in_a => {
                // one id per name; the few tensors outside the layers share one
                let role = if blk == usize::MAX { 0 } else { ci - 22 };
                let mut peer = None;
                if blk != usize::MAX {
                    let want: &[u8] = if contains(name, b"mlp.down.weight.q") { b".mlp.up.weight.q" }
                        else if contains(name, b"n.key_projection.weight.q") { b"n.query_projection.weight.q" }
                        else if contains(name, b"n.value_projection.weight.q") { b"n.key_projection.weight.q" }
                        else { b"" };
                    if !want.is_empty() {
                        let mut pi = 0;
                        while pi < n_names && !contains(&*names.add(pi), want) {
                            pi += 1;
                        }
                        let q = *tensors.add(pi * SLOTS + blk + 1);
                        let flip = contains(name, b"mlp.down");
                        let (er, ec) = if flip { (q.cols, q.rows) } else { (q.rows, q.cols) };
                        if !q.data.is_null() && er == rows && ec == cols {
                            peer = Some((q, flip));
                        }
                    }
                }
                let by_col = matches!(ci, 40 | 47 | 51 | 57) || blk == usize::MAX && rows < cols;
                md.weights(&mut dec, t, role, by_col, peer, truth);
            }
            6 => {
                let mark = TOP;
                let mut w = Width { cs: zeroed(cols), total: 0, seen: 0, rows: 0 };
                for r in 0..rows {
                    if dec.cbit(&mut zrow, 1023) != 0 {
                        continue;
                    }
                    let mut rs = 0;
                    for k in 0..cols {
                        let b = w.bucket(rs, k);
                        let v = dec.ctree(cint4.add(b * 16), 4, 4095) as i32 - 7;
                        *data.add(r * cols + k) = v as u8;
                        let abs = v.unsigned_abs() as u64;
                        rs += abs;
                        w.add(k, abs);
                    }
                    w.rows += 1;
                }
                TOP = mark;
            }
            8 | 10 if i < in_a => {
                let q = if before < NAMES * SLOTS { Some(*tensors.add(before)) } else { None };
                md.floats(&mut dec, t, enc == 10, ci, q, truth);
            }
            8 | 10 => {
                let wide = enc == 10;
                let mut lo_trees = f32_lo;
                if wide {
                    if (*f32hc.add(ci)).is_null() {
                        *f32hc.add(ci) = filled(5 * 256, NEW);
                    }
                } else {
                    if (*bf16c.add(ci)).is_null() {
                        *bf16c.add(ci) = filled(257 * 256, HALF);
                    }
                    lo_trees = *bf16c.add(ci);
                }
                let bits = 8;
                for k in 0..numel {
                    let hi = if wide {
                        dec.ctree((*f32hc.add(ci)).add((k % cols).min(4) * 256), 8, 255)
                    } else {
                        dec.tree(lo_trees, 8)
                    };
                    let lo = dec.tree(lo_trees.add(256 + hi as usize * 256), bits) << (8 - bits);
                    let at = if wide { 4 * k + 2 } else { 2 * k };
                    *data.add(at) = lo as u8;
                    *data.add(at + 1) = hi as u8;
                }
            }
            2 => {
                for k in 0..numel {
                    let hi = dec.tree(bf_hi, 8);
                    *data.add(2 * k) = dec.tree(bf_lo.add(hi as usize * 256), 8) as u8;
                    *data.add(2 * k + 1) = hi as u8;
                }
            }
            3 => {
                for k in 0..bytes {
                    let q = (k & 3) * 256;
                    *data.add(k) = if k & 3 < 2 {
                        dec.ctree(cplane.add(q), 8, 1023)
                    } else {
                        dec.tree(plane.add(q), 8)
                    } as u8;
                }
            }
            _ => unreachable(),
        }
        before = if enc == 6 { ci * SLOTS + blk.wrapping_add(1) } else { usize::MAX };
        if key != 0 {
            row_order(t, key, x, nx);
        }
    }

    // Flat file: every stored tensor by name, then by layer.
    let out = raw(out_len);
    let mut at = 0;
    let mut put = |src: *const u8, n: usize| {
        if at + n > out_len {
            unreachable()
        }
        copy_nonoverlapping(src, out.add(at), n);
        at += n;
    };
    for c in 0..n_names {
        let n = &*names.add(c);
        for s in 0..SLOTS {
            let t = *tensors.add(c * SLOTS + s);
            if t.data.is_null() {
                continue;
            }
            put(&(n.len as u8), 1);
            put(n.text, n.len);
            put(&(s as u8), 1);
            put(t.head.as_ptr(), 2 + 4 * t.head[1] as usize);
            put(t.data, t.bytes);
        }
    }
    out
}

#[cfg(feature = "enc")]
static mut ENC_OUT: *mut u8 = null_mut();

/// `old_blob` is the baseline container and `head` the new 12-byte header; returns
/// the new first stream at `out` and its length.
#[cfg(feature = "enc")]
#[no_mangle]
pub unsafe extern "C" fn encode(old_blob: *const u8, old_len: usize, head: *const u8, out: *mut u8) -> usize {
    BITS = raw(1 << 24);
    old::decode(old_blob, old_len, 9530220);
    old::LOG = false;
    ENC_OUT = out;
    decode(head, 12, 0);
    ENC_OUT as usize - out as usize
}
