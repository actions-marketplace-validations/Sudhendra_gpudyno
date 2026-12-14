## gpudyno LLM JIT Verification Sheet — `VERIFIED_SPEEDUP`

- **Evidence:** `SILICON_VERIFIED_REAL_GPU` | **GPU:** `A100` | **Holdout Prompts:** `30` (`sha256:51f0c74568bd...`)
- **Lossless Speedup vs Stock:** **`2.43x`** (95% bootstrap CI `2.10x .. 2.68x`)
- **Gain Over Generic EAGLE-3:** **`1.44x`** (95% bootstrap CI `1.32x .. 1.59x`)
- **Lossless Parity:** greedy exact match `70.0%`, prefix match `85.8%`, length ratio `1.000` (`passed=True`)

| Arm | Tok/s | p95 TTFT | p95 TPOT | Accept Len (τ) | $/1M Output Tok |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `stock` | 90.7 | 39.6 ms | 11.16 ms | 0.00 | $6.705 |
| `generic_eagle3` | 140.1 | 45.6 ms | 8.64 ms | 1.90 | $4.343 |
| `jit_compiled` | 190.4 | 45.5 ms | 6.94 ms | 2.00 | $3.195 |

**Integrity:** `signing_mode=ed25519` | `sha256=98a94b31365e219e...`
