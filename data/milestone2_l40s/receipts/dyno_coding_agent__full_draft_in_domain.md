## gpudyno LLM JIT Verification Sheet — `LOSSLESS_PARITY_FAILED`

- **Evidence:** `SILICON_VERIFIED_REAL_GPU` | **GPU:** `L40S` | **Holdout Prompts:** `60` (`sha256:5e3a100ab8d8...`)
- **Lossless Speedup vs Stock:** **`2.32x`** (95% bootstrap CI `2.13x .. 2.43x`)
- **Gain Over Generic EAGLE-3:** **`1.33x`** (95% bootstrap CI `1.29x .. 1.41x`)
- **Lossless Parity:** greedy exact match `73.3%`, prefix match `86.0%`, length ratio `0.993` (`passed=False`)

| Arm | Tok/s | p95 TTFT | p95 TPOT | Accept Len (τ) | $/1M Output Tok |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `stock` | 46.6 | 60.2 ms | 21.29 ms | 0.00 | $6.490 |
| `generic_eagle3` | 75.4 | 69.7 ms | 15.91 ms | 2.12 | $4.017 |
| `jit_compiled` | 98.3 | 69.4 ms | 12.68 ms | 3.80 | $3.079 |

**Integrity:** `signing_mode=ed25519` | `sha256=d8d4338655ea92ae...`
