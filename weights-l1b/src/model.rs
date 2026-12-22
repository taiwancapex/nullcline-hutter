// SPDX-License-Identifier: GPL-3.0-only
// Models for the magnitudes, signs and floats of stream A. Only + - * / and sqrt on
// f32, so every engine computes the same bits.
use super::{fill, filled, zeroed, Dec, Tensor, TOP};
use core::arch::wasm32::*;

fn all(x: f32) -> v128 {
    f32x4_splat(x)
}
/// a + b * c
fn fma(a: v128, b: v128, c: v128) -> v128 {
    f32x4_add(a, f32x4_mul(b, c))
}
#[inline(never)]
fn ln4(x: v128) -> v128 {
    let e = f32x4_convert_i32x4(i32x4_sub(u32x4_shr(x, 23), i32x4_splat(127)));
    let m = v128_or(v128_and(x, i32x4_splat(0x7fffff)), i32x4_splat(0x3f800000));
    let one = all(1.0);
    let t = f32x4_div(f32x4_sub(m, one), f32x4_add(m, one));
    let t2 = f32x4_mul(t, t);
    let s = fma(one, t2, fma(all(0.33333334), t2, fma(all(0.2), t2, all(0.14285715))));
    fma(f32x4_mul(e, all(0.6931472)), f32x4_add(t, t), s)
}
/// 1 / (1 + exp(-x))
#[inline(never)]
fn squash4(x: v128) -> v128 {
    let y = f32x4_mul(f32x4_max(f32x4_min(x, all(40.0)), all(-40.0)), all(-1.442695));
    let i = f32x4_floor(y);
    let f = f32x4_mul(f32x4_sub(y, i), all(0.6931472));
    let one = all(1.0);
    let p = fma(all(0.041666668), f, all(0.008333334));
    let p = fma(one, f, fma(one, f, fma(all(0.5), f, fma(all(0.16666667), f, p))));
    let two = i32x4_shl(i32x4_add(i32x4_trunc_sat_f32x4(i), i32x4_splat(127)), 23);
    f32x4_div(one, fma(one, p, two))
}
fn stretch4(p: v128) -> v128 {
    ln4(f32x4_div(p, f32x4_sub(all(1.0), p)))
}
fn ln(x: f32) -> f32 {
    f32x4_extract_lane::<0>(ln4(all(x)))
}
fn squash(x: f32) -> f32 {
    f32x4_extract_lane::<0>(squash4(all(x)))
}
fn stretch(p: f32) -> f32 {
    f32x4_extract_lane::<0>(stretch4(all(p)))
}
fn safe(p: f32) -> f32 {
    p.max(0.0005).min(0.9995)
}

/// Adaptive probability with its number of observations.
#[derive(Clone, Copy)]
struct C {
    p: f32,
    n: f32,
}
const C0: C = C { p: 0.5, n: 0.0 };
impl C {
    fn up(&mut self, bit: u32, lim: f32) {
        self.p += (bit as f32 - self.p) / (self.n + 1.6);
        if self.n < lim {
            self.n += 1.0
        }
    }
}

/// d[i] += f * s[i]; n is rounded up to a multiple of 4.
#[inline(never)]
unsafe fn axpy(d: *mut f32, s: *const f32, f: f32, n: usize) {
    let f = f32x4_splat(f);
    let mut i = 0;
    while i < n {
        let q = d.add(i) as *mut v128;
        v128_store(q, f32x4_add(v128_load(q), f32x4_mul(v128_load(s.add(i) as *const v128), f)));
        i += 4;
    }
}

/// Factors (s + lam I) / (n + lam) = L D L' ; row j of l holds what the innovation of
/// component j adds to the prediction of each later one.
unsafe fn factor(s: *const f32, stride: usize, n: f32, lam: f32, l: *mut f32, d: usize) {
    let inv = 1.0 / (n + lam);
    fill(l, d * d, 0.0);
    for a in 0..d {
        axpy(l.add(a * d), s.add(a * stride), inv, d);
        *l.add(a * d + a) += lam * inv;
    }
    for a in 0..d {
        let ra = l.add(a * d);
        let iv = 1.0 / (*ra.add(a)).max(1e-3);
        for b in a + 1..d {
            let from = b & !3;
            axpy(l.add(b * d + from), ra.add(from), -(*ra.add(b) * iv), d - from);
        }
        for b in a + 1..d {
            *ra.add(b) *= iv;
        }
    }
}

/// Component j turned out to be v: moves the predictions of the later ones.
unsafe fn after(p: *mut f32, l: *const f32, j: usize, v: f32, m: usize) {
    let from = j & !3;
    axpy(p.add(from), l.add(j * m + from), v - *p.add(j), m - from);
}

const N: usize = 10; // magnitude contexts, plus a constant input, padded
const NP: usize = 12;
const F: usize = 8; // sign predictors, one unused
const G: usize = 6; // float predictors, plus a constant input, padded
const GP: usize = 8;
const IDS: usize = 40;

/// Logistic mixer over n inputs: returns p, and learns with `up`.
unsafe fn dot(w: *const f32, x: *const f32, n: usize) -> f32 {
    let mut d = all(0.0);
    let mut i = 0;
    while i < n {
        d = fma(d, v128_load(w.add(i) as *const v128), v128_load(x.add(i) as *const v128));
        i += 4;
    }
    f32x4_extract_lane::<0>(d) + f32x4_extract_lane::<1>(d) + f32x4_extract_lane::<2>(d) + f32x4_extract_lane::<3>(d)
}
fn q(x: f32, mul: f32, max: usize) -> usize {
    (((x + 1.5) * mul).max(0.0) as usize).min(max)
}
fn third(x: f32) -> usize {
    (x >= 0.12) as usize + (x >= 0.35) as usize
}

pub struct Model {
    mags: *mut C,
    mix: *mut f32,
    signs: *mut f32,
    mean: *mut f32,
    zero: C,
    fc: [*mut C; 3],
    fw: *mut f32,
    fs: *mut [f32; 2],
}

impl Model {
    pub unsafe fn new() -> Model {
        let signs: *mut f32 = zeroed(IDS * F);
        for i in 0..IDS * F {
            *signs.add(i) = [0.75, 0.6, 1.5, 0.75, 1.0, 0.5, 1.0, 0.0][i % F];
        }
        Model {
            mags: filled(N << 20, C0),
            mix: filled((NP) * 8 * (IDS + 1), 0.15),
            signs,
            mean: filled(IDS, 3.5),
            zero: C0,
            fc: [filled(80 * 4 << 16, C0), filled(2 << 16, C0), filled(80 * 4 << 4, C0)],
            fw: filled(32 * 3 * (GP), 0.25),
            fs: zeroed(80 * 4),
        }
    }

    /// `by_col`: the vectors with something in common are columns. `peer`: a tensor of
    /// the same shape (transposed if flagged) whose weights are correlated.
    pub unsafe fn weights(&mut self, dec: &mut Dec, t: Tensor, role: usize, by_col: bool, peer: Option<(Tensor, bool)>, truth: *const u8) {
        let mark = TOP;
        let (rows, cols) = (t.rows, t.cols);
        let out = t.data as *mut i8;
        let truth = truth as *const i8;
        let at_peer = |i: usize, c: usize| match peer {
            Some((p, flip)) => *(p.data as *const i8).add(if flip { c * p.cols + i } else { i * p.cols + c }),
            None => 8,
        };
        // Magnitudes, three bits from the top.
        let col: *mut [f32; 4] = zeroed(cols); // sums of |v|, zeros, sevens, odd values
        let norm: *mut f32 = zeroed(rows + cols);
        if let Some((p, _)) = peer {
            for r in 0..p.rows {
                for c in 0..p.cols {
                    *norm.add(r) += (*p.data.add(r * p.cols + c) as i8 as f32).abs() / p.cols as f32;
                }
                *norm.add(r) = q(ln(*norm.add(r)), 12.0, 40) as f32;
            }
        }
        let (mut ga, mut gn, mut rn) = (*self.mean.add(role) * 64.0, 64.0f32, 0f32);
        let (mut sum, mut cnt) = (0f32, 0f32);
        for i in 0..rows {
            let mut any = 0;
            #[cfg(feature = "enc")]
            for c in 0..cols {
                any |= (*truth.add(i * cols + c) != 0) as u32;
            }
            any = dec.code(safe(self.zero.p), any);
            self.zero.up(any, 1000.0);
            if any == 0 {
                continue;
            }
            let mut row = [0f32; 4];
            let (mut l1, mut l2) = (3usize, 3usize);
            for c in 0..cols {
                let k = c as f32;
                let g = ga / gn;
                let cs = &mut *col.add(c);
                // logarithms of row mean x column mean / mean, each shrunk by its own amount
                let (g4, r4, c4) = (all(g), all(row[0]), all(cs[0]));
                let est = |nr: v128, nc: v128| {
                    let a = f32x4_mul(fma(r4, g4, nr), fma(c4, g4, nc));
                    let b = f32x4_mul(f32x4_add(all(k), nr), f32x4_add(all(rn), nc));
                    ln4(f32x4_div(a, f32x4_mul(b, g4)))
                };
                let e: [[f32; 4]; 2] = core::mem::transmute([
                    est(f32x4(64.0, 16.0, 64.0, 30.0), f32x4(64.0, 64.0, 300.0, 3000.0)),
                    est(f32x4(300.0, 32.0, 1e9, 1.0), f32x4(1000.0, 1e9, 32.0, 1.0)),
                ]);
                let ob = third((row[3] + 8.0) / (k + 16.0)) * 3 + third((cs[3] + 8.0) / (rn + 16.0));
                let share = |j: usize, m: f32| (row[j] + m * 30.0) / (k + 30.0) + (cs[j] + m * 30.0) / (rn + 30.0) - m;
                let zq = ((share(1, 0.25) * 24.0) as usize).min(23);
                let sq = ((share(2, 0.05).max(0.0) * 48.0) as usize).min(15);
                let e2 = e[0][0];
                let pn = if let Some((_, flip)) = peer { *norm.add(if flip { c } else { i }) as usize } else { 0 };
                let cx = [
                    q(e2, 20.0, 79) * 9 + ob,
                    (q(e[0][1], 12.0, 47) * 9 + ob) * IDS + role,
                    q(e2, 40.0, 159) * IDS + role,
                    (q(e[0][2], 16.0, 63) * 24 + zq) * 16 + sq,
                    (q(e[0][3], 20.0, 79) * 9 + (at_peer(i, c) as i32).unsigned_abs() as usize) * IDS + role,
                    (q(e2, 12.0, 47) * 8 + l1) * 8 + l2,
                    (role * 24 + zq) * 16 + sq,
                    (q(e[1][0], 16.0, 63) * 41 + pn) * IDS + role,
                    q(e[1][1], 14.0, 55) * 56 + q(e[1][2], 14.0, 55),
                    role * 9 + ob,
                ];
                let at = i * cols + c;
                #[cfg(feature = "enc")]
                let real = (*truth.add(at) as i32).unsigned_abs();
                #[cfg(not(feature = "enc"))]
                let real = 0;
                let mut node = 1usize;
                while node < 8 {
                    let mut ps = [0.5f32; NP];
                    let mut ns = [0f32; NP];
                    for j in 0..N {
                        let c = *self.mags.add((j << 20) + cx[j] * 8 + node);
                        ps[j] = c.p;
                        ns[j] = c.n;
                    }
                    let mut x = [0f32; NP];
                    for j in (0..NP).step_by(4) {
                        let p = v128_load(ps.as_ptr().add(j) as *const v128);
                        let p = f32x4_max(f32x4_min(p, all(0.9999)), all(1e-4));
                        v128_store(x.as_mut_ptr().add(j) as *mut v128, stretch4(p));
                    }
                    x[N] = 0.3;
                    let w = [self.mix.add((node * IDS + role) * (NP)), self.mix.add(node * (NP))];
                    let (d0, d1) = (dot(w[0], x.as_ptr(), NP), dot(w[1], x.as_ptr(), NP));
                    let d: [f32; 4] = core::mem::transmute(squash4(f32x4(d0, d1, (d0 + d1) * 0.5, 0.0)));
                    let shift = if node > 3 { 0 } else if node > 1 { 1 } else { 2 };
                    let bit = dec.code(safe(d[2]), real >> shift & 1);
                    for j in 0..2 {
                        axpy(w[j], x.as_ptr(), (bit as f32 - d[j]) * 0.0005, NP);
                    }
                    for j in (0..NP).step_by(4) {
                        let pp = ps.as_mut_ptr().add(j) as *mut v128;
                        let p = v128_load(pp);
                        let n = v128_load(ns.as_ptr().add(j) as *const v128);
                        v128_store(pp, f32x4_add(p, f32x4_div(f32x4_sub(all(bit as f32), p), f32x4_add(n, all(1.6)))));
                    }
                    for j in 0..N {
                        *self.mags.add((j << 20) + cx[j] * 8 + node) = C { p: ps[j], n: (ns[j] + 1.0).min(30000.0) };
                    }
                    node = node * 2 + bit as usize;
                }
                let v = node - 8;
                *out.add(at) = v as i8;
                l2 = l1;
                l1 = v;
                let add = [v as f32, (v == 0) as u32 as f32, (v == 7) as u32 as f32, (v & 1) as f32];
                for j in 0..4 {
                    row[j] += add[j];
                    cs[j] += add[j];
                }
                ga += add[0];
                gn += 1.0;
                sum += add[0];
                cnt += 1.0;
            }
            rn += 1.0;
        }
        *self.mean.add(role) = sum / cnt;

        // Signs: each vector is scaled to unit mean square; its components are
        // predicted by two ridge regressions on the earlier ones (the second also
        // sees the peer's vector) and by a few running means.
        let (nv, d) = if by_col { (cols, rows) } else { (rows, cols) };
        let pd = if peer.is_some() { d } else { 0 };
        let m = pd + d;
        let cov: *mut f32 = zeroed(m * m);
        let l: *mut f32 = zeroed(d * d);
        let lj: *mut f32 = zeroed(m * m);
        let x: *mut f32 = zeroed(m);
        let pj: *mut f32 = zeroed(m);
        let pl: *mut f32 = zeroed(d);
        let cm: *mut [f32; 2] = zeroed(d); // sums of v and v * peer by component
        let mut all = 0f32;
        let w = self.signs.add(role * F);
        for i in 0..nv {
            let nf = i as f32;
            if i % 16 == 0 {
                factor(cov.add(pd * m + pd), m, nf, 50.0, l, d);
                factor(cov, m, nf, 400.0, lj, m);
            }
            fill(pj, m, 0.0);
            fill(pl, d, 0.0);
            let place = |c: usize| if by_col { c * cols + i } else { i * cols + c };
            for part in (if pd > 0 { 0 } else { 1 })..2 {
                let mut s = 0f32;
                for c in 0..d {
                    let v = if part == 0 { let (r, k) = if by_col { (c, i) } else { (i, c) }; at_peer(r, k) } else { *out.add(place(c)) } as f32;
                    *x.add(part * pd + c) = v;
                    s += v * v;
                }
                let s = 1.0 / f32x4_extract_lane::<0>(f32x4_sqrt(f32x4_splat(s / d as f32 + 1e-6)));
                for c in 0..d {
                    *x.add(part * pd + c) *= s;
                }
            }
            for a in 0..pd {
                after(pj, lj, a, *x.add(a), m);
            }
            let (mut rs, mut rp) = (0f32, 0f32);
            for c in 0..d {
                let y = if pd > 0 { *x.add(c) } else { 0.0 };
                let xc = x.add(pd + c);
                if *xc != 0.0 {
                    let k = c as f32 + 32.0;
                    let cc = *cm.add(c);
                    let p = [
                        *pl.add(c),
                        *pj.add(pd + c),
                        y * cc[1] / (nf + 100.0),
                        y * all / (nf + 1.0) / d as f32,
                        cc[0] / (nf + 32.0),
                        rs / k,
                        y * rp / k,
                        0.0,
                    ];
                    let pr = squash(dot(w, p.as_ptr(), F) * *xc);
                    #[cfg(feature = "enc")]
                    let real = (*truth.add(place(c)) > 0) as u32;
                    #[cfg(not(feature = "enc"))]
                    let real = 0;
                    let bit = dec.code(safe(pr), real);
                    axpy(w, p.as_ptr(), (bit as f32 - pr) * 0.04 * *xc, F);
                    if bit == 0 {
                        *xc = -*xc;
                        *out.add(place(c)) *= -1;
                    }
                }
                after(pl, l, c, *xc, d);
                after(pj, lj, pd + c, *xc, m);
                rs += *xc;
                rp += *xc * y;
            }
            for a in 0..m {
                let from = a & !3;
                axpy(cov.add(a * m + from), x.add(from), *x.add(a), m - from);
            }
            for c in 0..d {
                let v = *x.add(pd + c);
                let vy = if pd > 0 { v * *x.add(c) } else { 0.0 };
                (*cm.add(c))[0] += v;
                (*cm.add(c))[1] += vy;
                all += vy;
            }
        }
        TOP = mark;
    }

    /// Upper halves of floats, 16 bits from the top. Every bit splits an interval of
    /// values in two; a logistic distribution around the running centre gives its odds.
    pub unsafe fn floats(&mut self, dec: &mut Dec, t: Tensor, wide: bool, id: usize, weights: Option<Tensor>, truth: *const u8) {
        let step = if wide { 4 } else { 2 };
        let taps = if wide && t.cols == 4 { 4 } else { 1 };
        let mut seen = [3f32; 4];
        for i in 0..t.bytes / step {
            let k = i % taps;
            // Scales are coded in the logarithm, less what the row's weights explain.
            let adj = match weights {
                Some(w) if !wide => {
                    let mut s = 0f32;
                    for c in 0..w.cols {
                        let v = *w.data.add(i * w.cols + c) as i8 as f32;
                        s += v * v;
                    }
                    ln(s / w.cols as f32 + 0.1) * 73.866
                }
                _ => 0.0,
            };
            let key = id * 4 + k;
            let st = &mut *self.fs.add(key);
            if st[1] == 0.0 {
                *st = if wide { [0.0, 0.05] } else { [15424.0, 60.0] };
            }
            let place = |v: u32| {
                if !wide {
                    v as f32 - 0.5 + adj
                } else if v & 0xffff >= 0x7f80 {
                    1e30
                } else {
                    f32::from_bits(v << 16)
                }
            };
            #[cfg(feature = "enc")]
            let real = (truth.add(i * step + step - 2) as *const u16).read_unaligned() as u32;
            #[cfg(not(feature = "enc"))]
            let real = 0;
            let mut node = 1usize;
            for j in (0..16).rev() {
                let mut x = [0f32; GP];
                x[G] = 0.2;
                if j < 15 {
                    let lo = ((node << (j + 1)) & 0x7fff) as u32;
                    let ends = [place(lo), place(lo + (1 << j)), place(lo + (2 << j))];
                    for (q, wd) in [0.35, 0.6, 1.1].iter().enumerate() {
                        // mass above each end, from the side that keeps precision
                        let s = 1.0 / (st[1].max(1e-6) * wd);
                        let mass = |a: f32, b: f32| {
                            let (a, b) = (a - st[0], b - st[0]);
                            let (a, b) = if a > 0.0 { (-b, -a) } else { (a, b) };
                            squash(b * s) - squash(a * s)
                        };
                        let (m0, m1) = (mass(ends[0], ends[1]), mass(ends[1], ends[2]));
                        x[q] = stretch(safe((m1 + 1e-9) / (m0 + m1 + 2e-9)));
                    }
                }
                let cx = [self.fc[0].add(key << 16 | node), self.fc[1].add((wide as usize) << 16 | node), self.fc[2].add(key << 4 | j)];
                for q in 0..3 {
                    let c = *cx[q];
                    x[3 + q] = stretch(c.p.max(0.0002).min(0.9998)) * c.n / (c.n + 1.5);
                }
                let age = (i >= 8) as usize + (i >= 40) as usize;
                let w = self.fw.add(((age * 2 + wide as usize) * 16 + j) * (GP));
                let p = safe(squash(dot(w, x.as_ptr(), GP)));
                let bit = dec.code(p, real >> j & 1);
                axpy(w, x.as_ptr(), (bit as f32 - p) * 0.01, GP);
                for c in cx {
                    (*c).up(bit, 30.0);
                }
                node = node * 2 + bit as usize;
            }
            let v = node as u32 & 0xffff;
            *(t.data.add(i * step + step - 2) as *mut u16) = v as u16;
            let y = if wide { place(v & 0x7fff) } else { v as f32 + adj };
            seen[k] = (seen[k] + 1.0).min(60.0);
            st[1] += ((y - st[0]).abs() - st[1]) / seen[k];
            if !wide {
                st[0] += (y - st[0]) / seen[k];
            }
        }
    }
}
