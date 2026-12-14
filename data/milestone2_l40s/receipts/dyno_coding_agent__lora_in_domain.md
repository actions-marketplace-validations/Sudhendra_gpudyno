## gpudyno LLM JIT Verification Sheet — `LOSSLESS_PARITY_FAILED`

- **Evidence:** `SILICON_VERIFIED_REAL_GPU` | **GPU:** `L40S` | **Holdout Prompts:** `60` (`sha256:5e3a100ab8d8...`)
- **Lossless Speedup vs Stock:** **`2.23x`** (95% bootstrap CI `2.08x .. 2.31x`)
- **Gain Over Generic EAGLE-3:** **`1.29x`** (95% bootstrap CI `1.26x .. 1.33x`)
- **Lossless Parity:** greedy exact match `70.0%`, prefix match `83.0%`, length ratio `0.983` (`passed=False`)

| Arm | Tok/s | p95 TTFT | p95 TPOT | Accept Len (τ) | $/1M Output Tok |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `stock` | 46.6 | 60.2 ms | 21.29 ms | 0.00 | $6.490 |
| `generic_eagle3` | 75.4 | 69.7 ms | 15.91 ms | 2.12 | $4.017 |
| `jit_compiled` | 95.2 | 69.4 ms | 13.95 ms | 3.25 | $3.182 |

**Integrity:** `signing_mode=ed25519` | `sha256=40ea0043df457368...`
