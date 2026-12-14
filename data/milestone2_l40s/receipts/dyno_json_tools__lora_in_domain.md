## gpudyno LLM JIT Verification Sheet — `VERIFIED_SPEEDUP`

- **Evidence:** `SILICON_VERIFIED_REAL_GPU` | **GPU:** `L40S` | **Holdout Prompts:** `60` (`sha256:5a2fdcbc2b1b...`)
- **Lossless Speedup vs Stock:** **`2.95x`** (95% bootstrap CI `2.94x .. 3.07x`)
- **Gain Over Generic EAGLE-3:** **`1.62x`** (95% bootstrap CI `1.58x .. 1.80x`)
- **Lossless Parity:** greedy exact match `95.0%`, prefix match `95.1%`, length ratio `0.990` (`passed=True`)

| Arm | Tok/s | p95 TTFT | p95 TPOT | Accept Len (τ) | $/1M Output Tok |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `stock` | 45.0 | 53.3 ms | 21.26 ms | 0.00 | $6.721 |
| `generic_eagle3` | 75.3 | 62.8 ms | 15.80 ms | 2.30 | $4.021 |
| `jit_compiled` | 113.5 | 62.7 ms | 8.72 ms | 3.40 | $2.668 |

**Integrity:** `signing_mode=ed25519` | `sha256=f40ef81c7075e1cd...`
