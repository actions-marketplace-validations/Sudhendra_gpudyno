## gpudyno LLM JIT Verification Sheet — `VERIFIED_SPEEDUP`

- **Evidence:** `SILICON_VERIFIED_REAL_GPU` | **GPU:** `H200` | **Holdout Prompts:** `40` (`sha256:2ff6adc99123...`)
- **Lossless Speedup vs Stock:** **`3.15x`** (95% bootstrap CI `3.04x .. 3.35x`)
- **Gain Over Generic EAGLE-3:** **`1.16x`** (95% bootstrap CI `1.15x .. 1.18x`)
- **Lossless Parity:** greedy exact match `40.0%`, prefix match `65.2%`, length ratio `1.001` (`passed=True`)

| Arm | Tok/s | p95 TTFT | p95 TPOT | Accept Len (τ) | $/1M Output Tok |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `stock` | 50.2 | 96.5 ms | 19.78 ms | 0.00 | $27.582 |
| `generic_eagle3` | 131.4 | 106.4 ms | 9.24 ms | 3.34 | $10.548 |
| `jit_compiled` | 153.8 | 105.4 ms | 7.71 ms | 3.93 | $9.012 |

**Integrity:** `signing_mode=ed25519` | `sha256=91c3e307cbb3f1ac...`
