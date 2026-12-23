// SPDX-License-Identifier: GPL-3.0-only
// Model of the magnitudes and signs of stream A, from lab-net and lab-sign, and the
// arithmetic all models share. Only + - * / and sqrt on
// f32, so every engine computes the same bits.
use super::{fill, zeroed, Dec, Tensor};
use super::net::*;
use super::simd::*;

pub fn all(x: f32) -> v128 {
    f32x4_splat(x)
}
/// a + b * c
fn fma(a: v128, b: v128, c: v128) -> v128 {
    f32x4_add(a, f32x4_mul(b, c))
}
#[inline(never)]
pub extern "C" fn ln4(x: v128) -> v128 {
    // x = m * 2^e with m from .7 to 1.41
    let k = i32x4_shr(i32x4_sub(x, i32x4_splat(0x3f3504f3)), 23);
    let m = i32x4_sub(x, i32x4_shl(k, 23));
    let e = f32x4_convert_i32x4(k);
    let one = all(1.0);
    let t = f32x4_div(f32x4_sub(m, one), f32x4_add(m, one));
    let t2 = f32x4_mul(t, t);
    let s = fma(one, t2, fma(all(0.33333334), t2, all(0.21)));
    fma(f32x4_mul(e, all(0.6931472)), f32x4_add(t, t), s)
}
/// 1 / (1 + exp(-x))
#[inline(never)]
pub extern "C" fn squash4(x: v128) -> v128 {
    // exp(-x) = (1 - x / 1024) ^ 1024, 0 above
    let one = all(1.0);
    let mut y = f32x4_max(fma(one, x, all(-1.0 / 1024.0)), all(0.0));
    each!(_n, 0, 10, {
        y = f32x4_mul(y, y);
    });
    f32x4_div(one, f32x4_add(one, y))
}
#[inline(never)]
pub extern "C" fn stretch4(p: v128) -> v128 {
    ln4(f32x4_div(p, f32x4_sub(all(1.0), p)))
}
pub fn ln(x: f32) -> f32 {
    f32x4_extract_lane::<0>(ln4(all(x)))
}
#[inline(never)]
pub fn squash(x: f32) -> f32 {
    f32x4_extract_lane::<0>(squash4(all(x)))
}
#[inline(never)]
pub fn stretch(p: f32) -> f32 {
    f32x4_extract_lane::<0>(stretch4(all(p)))
}
pub fn sqrt(x: f32) -> f32 {
    f32x4_extract_lane::<0>(f32x4_sqrt(all(x)))
}
/// d[i] += f * s[i]; n is rounded up to a multiple of 4.
#[inline(never)]
pub unsafe fn axpy(d: *mut f32, s: *const f32, f: f32, n: usize) {
    let f = f32x4_splat(f);
    let mut i = 0;
    while i < n {
        let q = d.add(i) as *mut v128;
        v128_store(q, f32x4_add(v128_load(q), f32x4_mul(v128_load(s.add(i) as *const v128), f)));
        i += 4;
    }
}

/// s += z z'.
#[inline(never)]
pub unsafe fn outer(s: *mut f32, z: *const f32, d: usize) {
    each!(a, 0, d, {
        axpy(s.add(a * d), z, *z.add(a), d);
    });
}

/// Starts S = lam I = U' D U, kept as U with D on its diagonal.
#[inline(never)]
pub unsafe fn identity(u: *mut f32, d: usize, lam: f32) {
    fill(u, d * d, 0.0);
    each!(j, 0, d, {
        *u.add(j * d + j) = lam;
    });
}

/// S += z z' in that form; z is lost.
#[inline(never)]
pub unsafe fn absorb(u: *mut f32, z: *mut f32, d: usize) {
    let mut a = 1f32;
    each!(j, 0, d, {
        let row = u.add(j * d);
        let from = (j + 1) & !3;
        let (p, dj) = (*z.add(j), *row.add(j));
        let new = dj + a * p * p;
        axpy(z.add(from), row.add(from), -p, d - from);
        axpy(row.add(from), z.add(from), p * a / new, d - from);
        a *= dj / new;
        *row.add(j) = new;
    });
}

/// Component j turned out to be v: moves the predictions of the later ones.
pub unsafe fn after(p: *mut f32, l: *const f32, j: usize, v: f32, m: usize) {
    let from = j & !3;
    axpy(p.add(from), l.add(j * m + from), v - *p.add(j), m - from);
}

const F: usize = 8; // inputs of the sign
const IDS: usize = 40;

#[inline(never)]
fn hsum(d: v128) -> f32 {
    f32x4_extract_lane::<0>(d) + f32x4_extract_lane::<1>(d) + f32x4_extract_lane::<2>(d) + f32x4_extract_lane::<3>(d)
}

/// Sum of w[i] x[i]; n is rounded up to a multiple of 4.
pub unsafe fn dot(w: *const f32, x: *const f32, n: usize) -> f32 {
    let mut d = all(0.0);
    let mut i = 0;
    while i < n {
        d = fma(d, v128_load(w.add(i) as *const v128), v128_load(x.add(i) as *const v128));
        i += 4;
    }
    hsum(d)
}

const D: usize = 192; // residual components
const K: usize = 16; // inputs of the regression

/// Inverts a symmetric positive matrix of n x n in place (Gauss-Jordan).
#[inline(never)]
pub unsafe fn inverse(c: *mut f32, n: usize) {
    each!(i, 0, n, {
        let r = c.add(i * n);
        let d = 1.0 / *r.add(i);
        *r.add(i) = 1.0;
        axpy(r, r, d - 1.0, n);
        each!(k, 0, n, {
            if k != i {
                let q = c.add(k * n);
                let f = *q.add(i);
                *q.add(i) = 0.0;
                axpy(q, r, -f, n);
            }
        });
    });
}

const CAP: usize = 48128; // vectors in the bank
const NONE: usize = 0; // an empty one
const BL: usize = 16; // components between two searches
const R: usize = 16; // neighbours used at a time
const CUT: f32 = 0.000004; // neighbours per vector below which a tensor is not searched
/// All earlier vectors on the residual axis. Those that fit the known part of the present
/// one (its neighbours) predict its next component. (After lab-sign.)
struct Bank {
    row: [i8; CAP * D],
    inv: [f32; CAP],      // 1 / rms
    y: [u8; CAP * D / 2], // the same, [block of BL components][16 vectors][pair of components][16], 4 bits each
    sums: Sums,
    lp: [f32; CAP],       // log prior odds of being a neighbour
    used: [f32; CAP],     // how often it was one
    t: [i16; CAP],        // the smallest product worth a look, before scaling
    k: usize,             // the present vector; the first 16 stay empty
    src: [[usize; 3]; 256], // first vector, role and layer of each tensor
    ns: usize,            // the present tensor
    hits: [[f32; 2]; IDS * IDS * 3], // neighbours and chances by role, source role, distance in layers
    g: [f32; D * R],      // the neighbours' components, R per component
    now: Now,
    sum: f32,
}
struct Sums {
    s: [i16; CAP],         // products with the present vector / 4
    off: [bool; CAP / 16], // sixteen that can be left out of the rest of the search
}
/// What a search starts from.
struct Now {
    a: [f32; R * R],      // products of the neighbours with each other
    b: [f32; R],          // and with the present vector
    beta: [f32; R],
    p: [f32; R],          // probability of being a neighbour
    id: [[usize; 2]; R],  // vector and tensor
}
static mut BANK: Bank = unsafe { core::mem::zeroed() };
/// The start of an array in BANK.
macro_rules! bank {
    ($($x:ident).+) => {
        first(&raw mut BANK.$($x).+)
    };
}
pub fn first<T, const N: usize>(a: *mut [T; N]) -> *mut T {
    a.cast()
}
/// Component c of vector k, scaled.
#[inline(never)]
unsafe fn at(k: usize, c: usize) -> f32 {
    *bank!(row).add(k * D + c) as f32 * *bank!(inv).add(k)
}
/// Log odds of the evidence of c components without a likeness.
#[inline(never)]
unsafe fn level(c: usize) -> f32 {
    -0.5 * ln(1.0 + c as f32 / 10.0)
}
impl Bank {
    /// Counts for the vectors of tensor j.
    #[inline(never)]
    unsafe fn class(j: usize) -> *mut [f32; 2] {
        let (s, n) = (*bank!(src).add(j), *bank!(src).add(BANK.ns));
        bank!(hits).add((n[1] * IDS + s[1]) * 3 + (n[2] - s[2]).min(2))
    }
    #[inline(never)]
    unsafe fn rate(j: usize) -> f32 {
        let h = *Bank::class(j);
        (h[0] + 0.3) / (h[1] + 6000.0)
    }
    /// Prior of vector k of tensor j.
    #[inline(never)]
    unsafe fn prior(j: usize, k: usize) {
        let l = ln(Bank::rate(j) + *bank!(used).add(k) / 5000.0);
        *bank!(lp).add(k) = l;
        *bank!(t).add(k) = (sqrt(if l < -3.3 { -3.3 - l } else { 0.0 }) * 1024.0 / (*bank!(inv).add(k) + 0.034)) as i32 as i16;
    }
    /// A tensor begins.
    unsafe fn open(role: usize, layer: usize) {
        BANK.k = if BANK.k == 0 { 16 } else { BANK.k + 15 & !15 };
        BANK.ns += 1;
        *bank!(src).add(BANK.ns) = [BANK.k, role, layer];
        let mut j = 1;
        for k in 16..BANK.k {
            while (*bank!(src).add(j + 1))[0] <= k {
                j += 1;
            }
            Bank::prior(j, k);
        }
    }
    /// A vector begins.
    unsafe fn start() {
        (&raw mut BANK.sums).write_bytes(0, 1);
        (*bank!(src).add(BANK.ns + 1))[0] = BANK.k;
        Bank::empty();
    }
    #[inline(never)]
    unsafe fn empty() {
        (&raw mut BANK.now).write_bytes(0, 1);
        BANK.lp[NONE] = -99.0;
    }
    /// Adds the block of components before c and picks the best candidates.
    unsafe fn search(c: usize, xinv: f32) {
        Bank::empty();
        let x = bank!(row).add(BANK.k * D);
        // log odds: b^2 / 2n + prior - ln(n / 10) / 2
        let half = 0.5 / (c as f32 + 10.0);
        let low = -5.0 - level(c);
        // products with each value of 4 bits, / 4
        let t: *mut i8 = bank!(g) as *mut i8; // free until the end
        each!(j, 0, BL * 16, {
            let v = (j % 16 ^ 8) as i32 - 8;
            *t.add(j) = (*x.add(c - BL + j / 16) as i32 * v + 2 >> 2) as i8;
        });
        let mask = i32x4_splat(0x0f0f0f0f);
        let scale = i16x8_splat((8.0 / (xinv * sqrt(half))) as i32 as i16);
        each!(j, 1, BANK.ns + 1, {
            let from = (*bank!(src).add(j))[0];
            let to = (*bank!(src).add(j + 1))[0];
            let mut u = if Bank::rate(j) < CUT { to } else { from };
            while u < to {
                if !*bank!(sums.off).add(u / 16) {
                    let mut y = bank!(y).add((c / BL - 1) * (CAP * 8) + u * 8) as *const v128;
                    let mut hope = c < 112;
                    let mut a = all(0.0);
                    let mut q = t as *const v128;
                    each!(_n, 0, BL / 2, {
                        let v = v128_load(y);
                        a = i8x16_add_sat(a, i8x16_swizzle(v128_load(q), v128_and(v, mask)));
                        a = i8x16_add_sat(a, i8x16_swizzle(v128_load(q.add(1)), v128_and(u32x4_shr(v, 4), mask)));
                        y = y.add(1);
                        q = q.add(2);
                    });
                    let mut k = u;
                    loop {
                        let sp = bank!(sums.s).add(k) as *mut v128;
                        let s = i16x8_add(v128_load(sp), i16x8_extend_low_i8x16(a));
                        a = i64x2_shuffle::<1, 1>(a, a);
                        v128_store(sp, s);
                        let need = i16x8_q15mulr_sat(v128_load(bank!(t).add(k) as *const v128), scale);
                        hope |= v128_any_true(i16x8_gt(i16x8_abs(s), i16x8_q15mulr_sat(need, i16x8_splat(22938))));
                        if v128_any_true(i16x8_gt(i16x8_abs(s), need)) {
                            for k in k..(k + 8).min(to) {
                                let b = *bank!(sums.s).add(k) as f32 * 4.0 * xinv * *bank!(inv).add(k);
                                let o = b * b * half + *bank!(lp).add(k);
                                // in place of the weakest
                                let mut w = 0;
                                each!(i, 1, R, {
                                    if *bank!(now.p).add(i) < *bank!(now.p).add(w) {
                                        w = i;
                                    }
                                });
                                if o - low > *bank!(now.p).add(w) {
                                    *bank!(now.p).add(w) = o - low;
                                    *bank!(now.id).add(w) = [k, j];
                                }
                            }
                        }
                        k += 8;
                        if k & 8 == 0 {
                            break;
                        }
                    }
                    *bank!(sums.off).add(u / 16) = !hope;
                }
                u += 16;
            }
        });
        // their components up to the next search, and the products of the known part
        each!(j, 0, c + BL, {
            each!(i, 0, R, {
                let k = (*bank!(now.id).add(i))[0];
                *bank!(g).add(j * R + i) = at(k, j);
            });
            if j < c {
                Bank::learn(j, *x.add(j) as f32 * xinv);
            }
        });
    }
    /// Component c from the earlier ones, whose rms is 1 / xinv: a ridge regression on the
    /// neighbours, each held back by its odds; `sum` says how sure they are.
    unsafe fn predict(c: usize, xinv: f32) -> f32 {
        if c > 0 && c % BL == 0 {
            Bank::search(c, xinv);
        }
        if c % 2 == 0 {
            let base = level(c);
            let mut sum = 0.0;
            each!(i, 0, R, {
                let b = *bank!(now.b).add(i);
                let p = squash(base + *bank!(lp).add((*bank!(now.id).add(i))[0]) + b * b * 0.5 / (c as f32 + 10.0));
                *bank!(now.p).add(i) = p;
                sum += p * p;
            });
            BANK.sum = sum;
            // Gauss-Seidel steps from the last solution
            let mut n = c % BL;
            loop {
                n += 4; // two where a search came first, else one
                each!(i, 0, R, {
                    let r = bank!(now.a).add(i * R);
                    let q = 30.0 / (*bank!(now.p).add(i) + 1e-6) - 20.0;
                    let t = bank!(now.beta).add(i);
                    *t += (*bank!(now.b).add(i) - dot(r, bank!(now.beta), R) - q * *t) / (*r.add(i) + q);
                });
                if n > 5 {
                    break;
                }
            }
        }
        dot(bank!(now.beta), bank!(g).add(c * R), R)
    }
    /// Component c of the present vector is v (rms 1).
    unsafe fn learn(c: usize, v: f32) {
        let g = bank!(g).add(c * R);
        axpy(bank!(now.b), g, v, R);
        outer(bank!(now.a), g, R);
    }
    /// The vector is complete: counts its neighbours and stores it.
    #[inline(never)]
    unsafe fn close(xinv: f32) {
        let mut sum = 1.0;
        each!(i, 0, R, {
            let p = bank!(now.p).add(i);
            *p /= 1.000001 - *p;
            sum += *p;
        });
        each!(i, 0, R, {
            let [k, j] = *bank!(now.id).add(i);
            let p = *bank!(now.p).add(i) / sum;
            (*Bank::class(j))[0] += p;
            *bank!(used).add(k) += p;
            Bank::prior(j, k);
        });
        each!(j, 1, BANK.ns + 1, {
            let to = (*bank!(src).add(j + 1))[0];
            (*Bank::class(j))[1] += (to - (*bank!(src).add(j))[0]) as f32;
        });
        let k = BANK.k;
        each!(c, 0, D, {
            *bank!(y).add(c / BL * (CAP * 8) + (k / 16 * BL + c % BL) / 2 * 16 + k % 16) |= (*bank!(row).add(k * D + c) as u8 & 15) << c % 2 * 4;
        });
        *bank!(inv).add(k) = xinv;
        Bank::prior(BANK.ns, k);
        BANK.k += 1;
    }
}

/// Regression on K inputs with a long and a short memory.
pub struct Reg {
    new: [f32; K * K], // sums since the last solution, upper triangle
    a: [[f32; K * K]; 2],
    b: [[f32; K]; 2],
    w: [[f32; K]; 2],
    e: [f32; 3], // mean squares of what they leave, and of what RM[2] leaves
    k: usize,
}
/// The inverse of `Reg::predict`.
static mut A: [f32; R * R] = [0.0; R * R];
/// The inputs and the predictions: slow, fast, and their mean, where the one that did better
/// lately counts more.
static mut RX: [f32; K] = [0.0; K];
static mut RM: [f32; 3] = [0.0; 3];
impl Reg {
    #[inline(never)]
    unsafe fn predict(&mut self) {
        if self.k % 16 == 0 {
            for t in 0..2 {
                let fade = if t == 0 { -16.0 / 30000.0 } else { -16.0 / 1000.0 };
                let (a, b, w) = (first(&raw mut self.a[t]), first(&raw mut self.b[t]), first(&raw mut self.w[t]));
                axpy(a, a, fade, K * K);
                axpy(a, first(&raw mut self.new), 1.0, K * K);
                let l = first(&raw mut A);
                l.copy_from_nonoverlapping(a, K * K);
                each!(i, 0, K, {
                    *l.add(i * K + i) += 4.0;
                });
                inverse(l, K);
                product(w, l, K, b, K);
                axpy(b, b, fade, K);
            }
            fill(first(&raw mut self.new), K * K, 0.0);
        }
        self.k += 1;
        let x = first(&raw mut RX);
        let (m, n) = (dot(first(&raw mut self.w[0]), x, K), dot(first(&raw mut self.w[1]), x, K));
        RM[0] = m;
        RM[1] = n;
        RM[2] = n + (m - n) * squash((self.e[1] - self.e[0]) * 50.0);
    }
    #[inline(never)]
    unsafe fn learn(&mut self, y: f32) {
        each!(t, 0, 3, {
            let e = y - RM[t];
            self.e[t] += (e * e - self.e[t]) / 100.0;
        });
        let x = first(&raw mut RX);
        outer(first(&raw mut self.new), x, K);
        axpy(first(&raw mut self.b[0]), x, y, K);
        axpy(first(&raw mut self.b[1]), x, y, K);
    }
}

pub struct Model {
    signs: [[f32; F]; IDS], // by role
    mean: [f32; IDS],
    dead: f32, // probability of an empty vector
    base: [usize; IDS],
    cov: [[f32; D * D]; IDS], // covariance factor per role; 0: this tensor's, 1: the layer's, others: groups of roles
    regs: [Reg; IDS],
}
/// Predictions, by covariance; the vector, scaled.
static mut PS: [[f32; D]; 9] = [[0.0; D]; 9];
/// By role: sums of (row of a unit in the peer) x (its vector here) / 192, older layers fade.
static mut MAP: [[f32; D * D]; IDS] = [[0.0; D * D]; IDS];
/// How often each value came in tensors with sorted rows, and all of them.
static mut COUNT: [f32; 17] = [0.0; 17];
static mut MODEL: Model = unsafe { core::mem::zeroed() };

/// Share of a value.
#[inline(never)]
unsafe fn odds(n: usize) -> f32 {
    (*first(&raw mut COUNT).add(n) + 1.0) / (COUNT[16] + 16.0)
}
/// Odds that n rows behind x0 all lie behind x.
#[inline(never)]
pub unsafe fn past(x: f32, x0: f32, mut n: i32) -> f32 {
    let mut y = 1.0;
    let mut r = (1.0 - f32x4_extract_lane::<0>(f32x4_max(all(x), all(x0)))) / (1.0 - x0);
    while n > 0 {
        if n & 1 != 0 {
            y *= r;
        }
        r *= r;
        n >>= 1;
    }
    y
}
/// Sum of the four taps of a unit.
#[inline(never)]
unsafe fn turned(p: *const u8, unit: usize) -> f32 {
    hsum(v128_load((p as *const v128).add(unit)))
}
impl Model {
    pub unsafe fn new() {
        Net::new();
        each!(i, 0, IDS, {
            MODEL.signs[i][0] = 2.0;
            MODEL.signs[i][1] = 1.0;
            MODEL.regs[i].e[2] = 1.0;
            MODEL.mean[i] = 3.5;
            identity(first(&raw mut MODEL.cov[i]), D, 200.0);
        });
    }

    /// Magnitude and sign of one weight after the other. Vectors lie on the residual axis: rows,
    /// or columns if `by_col`. A regression predicts the signed value from earlier vectors; the
    /// network sees the size of that prediction and statistics of the row and the column.
    #[cfg_attr(feature = "quick", allow(unused, unreachable_code))]
    pub unsafe fn weights(dec: &mut Dec, t: &Tensor, role: usize, layer: usize, by_col: bool, _truth: *const u8) {
        #[cfg(feature = "quick")]
        {
            core::ptr::copy_nonoverlapping(_truth, t.data, t.rows * t.cols);
            return;
        }
        let out = t.data as *mut i8;
        #[cfg(feature = "enc")]
        let truth = _truth as *const i8;
        let (nv, d) = if by_col { (t.cols, t.rows) } else { (t.rows, t.cols) };
        let (skip, step) = if by_col { (1, t.cols) } else { (t.cols, 1) };
        let place = |i: usize, c: usize| i * skip + c * step;
        let res = d == D;
        core::hint::assert_unchecked(role < IDS);
        if res {
            Bank::open(role, layer);
        }
        // covariance factors: of this tensor, of the layer so far, of this role in all layers
        static mut US: [usize; 6] = [0; 6];
        US = [39, 1, role, 2 + by_col as usize, 5 + role / 32, 10];
        let us = |j: usize| first(&raw mut MODEL.cov).add(US[j]) as *mut f32;
        let nr = if res { 6 } else { 1 };
        if role == 3 {
            identity(us(1), D, 200.0);
        }
        identity(us(0), d, 100.0);
        if res {
            each!(u, 2, 6, {
                each!(j, 0, D, {
                    let q = us(u).add(j * D + j);
                    *q = *q * 0.7 + 60.0;
                });
            });
        }
        let base = BANK.k * res as usize; // slot of the first vector
        MODEL.base[role] = base;
        // the tensor whose vectors belong to the same units
        let mut pr = 1;
        if role == 7 || role == 11 {
            pr = role - 4;
        }
        if role == 29 {
            pr = 11;
        }
        if role == 35 || role == 18 || role == 25 {
            pr = role - 3;
        }
        let kin = pr > 1 && role != 11 || nv == 208; // like units there have like vectors here
        let sorted = t.code & 0x60 != 0;
        let ord = (*(t as *const Tensor).sub(if sorted || pr == 1 { 0 } else { (role - pr) * 17 })).ord;
        let map = first(&raw mut MAP[role]);
        axpy(map, map, -0.5, D * D);
        let pb = if nv == 208 { 16 } else { MODEL.base[pr] }; // embeddings of the same bytes, too
        // the units so far: their rows in the tensor of role 32, and in this one
        let hist: *mut [[f32; D]; 2] = zeroed(nv);
        // sums over a column, the row, all: magnitude, zeros, sevens, odd values, sixes,
        // squares, value
        let col: *mut [f32; 8] = zeroed(d);
        let m0 = MODEL.mean[role] * 64.0;
        static mut GA: [f32; 8] = [0.0; 8];
        let ga = &mut *(&raw mut GA);
        *ga = [m0, 16.0, 0.64, 1.28, 8.32, 704.0, 0.0, 0.0];
        let mut gn = 64f32;
        let sw = first(&raw mut MODEL.signs[role]);
        let reg = &mut MODEL.regs[role];
        Net::tensor(role);
        // rows as numbers from 0 to 1 in sorted order: the last one
        let mut x0 = 0f32;
        for i in 0..nv {
            let unit = i + *ord.add(i & if nv == 1024 { 1023 } else { 63 }) as usize;
            // this one lies in lo .. lo + w
            let (mut lo, mut w) = (0f32, 1f32);
            let left = (if role == 11 { 64 } else { nv }) as i32 - i as i32; // rows not yet known, this one included
            #[allow(unused_mut)]
            let mut any = 0;
            #[cfg(feature = "enc")]
            for c in 0..d {
                any |= (*truth.add(place(unit, c)) != 0) as u32;
            }
            let empty = dec.code(MODEL.dead, 1 - any);
            MODEL.dead += (empty as f32 - MODEL.dead) / 50.0;
            if res {
                Bank::start();
            }
            let rn = i as f32;
            if empty != 0 {
                if res {
                    Bank::close(0.0);
                }
                continue;
            }
            (&raw mut PS).write_bytes(0, 1);
            let lag = |n: usize| if i < n || !res { NONE } else { BANK.k - n };
            // heads that share their values have only 64 of them
            let shared = role == 29 && layer & 3 == 0;
            let (peer, l64, l128) = (if pb == NONE { NONE } else { pb + (i & if shared { 63 } else { 1023 }) }, lag(64), lag(128));
            // convolutions may turn the sign of a unit
            let mut sign = 1f32;
            let mut turn = |n: isize| {
                sign *= turned((*(t as *const Tensor).offset(n * 17)).data, unit);
            };
            if layer & 3 != 0 {
                if role == 29 {
                    turn(-15);
                }
                if role == 7 {
                    turn(-1);
                    turn(3);
                }
            }
            sign = 1f32.copysign(sign);
            let ps = |j: usize| first(&raw mut PS[j]);
            let z = hist.add(i) as *mut f32;
            each!(c, 0, D, {
                *z.add(c) = at(peer, c) * sign;
            });
            if kin {
                // units with like rows there have like vectors here
                each!(c, 0, D, {
                    axpy(ps(8), map.add(c * D), *z.add(c), D);
                });
                for j in 0..i {
                    let v = hist.add(j) as *const f32;
                    let g = dot(z, v, D) / 192.0;
                    let w = if pr > 11 || role == 0 { g * g * g.abs() * 5.0 } else if (i ^ j) < 64 { g } else { 0.0 };
                    axpy(ps(6), v.add(D), w, D);
                    axpy(ps(7), v.add(D), g, D);
                }
            }
            // these are what the value embeddings say through the unembedding
            let mut partner = z;
            if shared {
                partner = ps(8);
                let from = |ci: usize| (*(t as *const Tensor).sub(51 * 17 + layer).add(ci * 17)).data as *const i8;
                let (ve, un) = (from(10 + layer / 2), from(67));
                fill(ps(8), D, 0.0);
                each!(n, 0, 208 * D, {
                    *ps(8).add(n % D) += (*ve.add(n / D * 64 + (unit & 63)) as i32 * *un.add(n) as i32) as f32;
                });
                axpy(ps(8), ps(8), sqrt(192.0 / dot(ps(8), ps(8), D)) - 1.0, D);
            }
            let mut rp = 0f32; // products with the peer
            let mut row = core::mem::zeroed::<[f32; 8]>();
            each!(c, 0, d, {
                core::hint::assert_unchecked(c < D);
                let k = c as f32;

                let cs = &mut *col.add(c);
                let rms = sqrt((row[5] + ga[5] / gn * 20.0) / (k + 20.0));
                let y = *partner.add(c);
                let near = if res { Bank::predict(c, 1.0 / rms) } else { 0.0 };
                *(first(&raw mut RX).add(8) as *mut [f32; 8]) = [
                    cs[6] / (i as f32 + 64.0), row[6] / (k + 64.0), y * rp / (k + 32.0), y,
                    near, near * BANK.sum, at(l64, c), if pr < 15 { at(l128, c) } else { PS[8][c] },
                ];
                each!(j, 0, 8, {
                    RX[j] = PS[j][c];
                });
                reg.predict();
                let [slow, _, mu] = RM;
                let e = reg.e[2];
                // around here: in the row and in the column
                let er = (row[7] + e * 20.0) / (k + 20.0) + (cs[7] + e * 50.0) / (rn + 50.0);

                let g = ga[0] / gn;
                let (g4, m) = (all(g), f32x4(40.0, 200.0, 30.0, 150.0));
                let mean = |s: v128, n: v128, m: v128| f32x4_div(f32x4_add(f32x4_div(s, g4), m), f32x4_add(n, m));
                let share = |s: *const f32, n: f32| {
                    let (s, q) = (v128_load(s.add(1) as *const v128), v128_load(ga.as_ptr().add(1) as *const v128));
                    ln4(f32x4_div(f32x4_add(s, all(3.0)), fma(all(3.0), q, all(n / gn))))
                };
                let a = f32x4_extract_lane::<0>(f32x4_min(all(mu.abs()), all(3.0)));
                let long = f32x4_extract_lane::<0>(mean(all(cs[0]), all(rn), all(1000.0)));
                *(first(&raw mut NET.y).add(H) as *mut [v128; I / 4]) = [
                    f32x4_mul(ln4(mean(f32x4(row[0], row[0], cs[0], cs[0]), f32x4(k, k, rn, rn), m)), all(5.0)),
                    f32x4_mul(ln4(f32x4(long, g * 0.3333, er, BANK.sum + 1.0)), f32x4(5.0, 5.0, 1.0, 1.0)),
                    share(row.as_ptr(), k),
                    share(cs.as_ptr(), rn),
                    f32x4(a, a * a, a * (1.0 - e), 1.0),
                ];
                #[cfg(feature = "enc")]
                let real = *truth.add(place(unit, c)) as i32;
                #[cfg(not(feature = "enc"))]
                let real = 0i32;
                let mut v;
                let b;
                let (mut have, mut end) = (0.0, 0.0);
                if sorted && c < 8 {
                    have = past(lo, x0, left);
                    end = past(lo + w, x0, left);
                }
                if end < have * 0.95 {
                    // the least of the rows left lies here with odds that leave the network nothing
                    let mut from = lo;
                    let mut n = 0;
                    loop {
                        from += w * odds(n);
                        let next = past(from, x0, left);
                        if dec.code((have - next) / (have - end + 1e-30), (real & 15 == n as i32) as u32) != 0 {
                            break;
                        }
                        have = next;
                        n += 1;
                    }
                    v = (n as i32 ^ 8) - 8;
                } else {
                    Net::forward();
                    let mut node = 1usize;
                    while node < 8 {
                        let p = Net::node(node);
                        let bit = dec.code(p, real.unsigned_abs() >> 2 - node.ilog2() & 1);
                        Net::learn(node, bit, p);
                        node = node * 2 + bit as usize;
                    }
                    Net::finish();
                    let m = node as i32 - 8;
                    v = m;
                    let xc = m as f32 / rms;
                    if m != 0 {
                        let p = [slow / e, (mu - slow) / e, RX[0], RX[1], RX[2], RX[8], RX[9], RX[10]];
                        let ps = squash(dot(sw, p.as_ptr(), F) * xc);
                        let bit = dec.code(ps, (real > 0) as u32);
                        axpy(sw, p.as_ptr(), (bit as f32 - ps) / 100.0 * xc, F);
                        if bit == 0 {
                            v = -m;
                        }
                    }
                }
                b = v as usize & 15;
                let mut n = 0;
                while n < b {
                    lo += w * odds(n);
                    n += 1;
                }
                w *= odds(b);
                if sorted {
                    *first(&raw mut COUNT).add(b) += 1.0;
                    COUNT[16] += 1.0;
                }
                let m = v.abs();
                let xc = v as f32 / rms;
                *out.add(place(unit, c)) = v as i8;
                let add = [f32x4_convert_i32x4(i32x4(m, (m == 0) as i32, (m == 7) as i32, m & 1)), f32x4((m == 6) as u32 as f32, (m * m) as f32, xc, (xc - mu) * (xc - mu))];
                axpy(row.as_mut_ptr(), add.as_ptr() as *const f32, 1.0, 8);
                axpy(ga.as_mut_ptr(), add.as_ptr() as *const f32, 1.0, 8);
                axpy(cs.as_mut_ptr(), add.as_ptr() as *const f32, 1.0, 8);
                gn += 1.0;
                reg.learn(xc);

                rp += xc * y;
                if res {
                    *bank!(row).add(BANK.k * D + c) = v as i8;
                    Bank::learn(c, xc);
                }
                each!(j, 0, nr, {
                    after(first(&raw mut PS[j]), us(j), c, xc, d);
                });
            });
            x0 = lo + w * 0.5;
            // the whole vector, scaled to unit mean square
            let s = sqrt(d as f32 / row[5]);
            let z = z.add(D);
            each!(c, 0, d, {
                *z.add(c) = *out.add(place(unit, c)) as f32 * s;
            });
            if kin {
                each!(c, 0, D, {
                    axpy(map.add(c * D), z, *(z.sub(D).add(c)) / 192.0, D);
                });
            }
            if res {
                Bank::close(s);
            }
            each!(j, 0, nr, {
                let p = first(&raw mut PS[j]);
                p.copy_from_nonoverlapping(z, D);
                absorb(us(j), p, d);
            });
        }
        MODEL.mean[role] = ga[0] / gn;
    }
}
