# weights-l1b

Entry for the Nullcline task `hutter-weights-1`. GPL-3.0-only, derived from `weights-l1`
in <https://github.com/taiwancapex/nullcline-hutter> and, through it, from
cmix-neif-brainfreeze.

| | Baseline | This entry |
|---|---|---|
| Blob | 3,223,848 | 3,209,288 |
| Decoder | 7,999 | 13,571 |
| Total | 3,231,847 | 3,222,859 |

- Magnitudes: ten adaptive contexts mixed by two small logistic mixers.
- Signs: two online ridge regressions along the residual axis (one also sees the
  correlated peer tensor) and running means, combined by online logistic regression.
- Scales and vectors: every bit splits an interval of values; a logistic distribution
  around the running centre is mixed with adaptive contexts.
- Stream B and the bytes carried by row orders are unchanged.

```sh
cargo build --release --target-dir target/dec
cargo build --release --features enc --target-dir target/enc
PAR=154 node pack.mjs target/enc/wasm32-unknown-unknown/release/weights_l1b.wasm BASELINE.c5 out.bin
```

`PAR` is the number of weight tensors in stream A.
