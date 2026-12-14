## gpudyno LLM JIT Verification Sheet — `VERIFIED_SPEEDUP`

- **Evidence:** `SILICON_VERIFIED_REAL_GPU` | **GPU:** `L40S` | **Holdout Prompts:** `60` (`sha256:5a2fdcbc2b1b...`)
- **Lossless Speedup vs Stock:** **`3.07x`** (95% bootstrap CI `2.95x .. 3.19x`)
- **Gain Over Generic EAGLE-3:** **`1.76x`** (95% bootstrap CI `1.60x .. 1.86x`)
- **Lossless Parity:** greedy exact match `95.0%`, prefix match `95.1%`, length ratio `0.990` (`passed=True`)

| Arm | Tok/s | p95 TTFT | p95 TPOT | Accept Len (τ) | $/1M Output Tok |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `stock` | 45.0 | 53.3 ms | 21.26 ms | 0.00 | $6.721 |
| `generic_eagle3` | 75.3 | 62.8 ms | 15.80 ms | 2.30 | $4.021 |
| `jit_compiled` | 116.9 | 62.5 ms | 8.10 ms | 3.62 | $2.590 |

**Integrity:** `signing_mode=ed25519` | `sha256=37e477013596f0ef...`
