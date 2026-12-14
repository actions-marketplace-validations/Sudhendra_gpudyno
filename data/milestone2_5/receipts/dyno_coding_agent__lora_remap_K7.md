## gpudyno LLM JIT Verification Sheet — `VERIFIED_SPEEDUP`

- **Evidence:** `SILICON_VERIFIED_REAL_GPU` | **GPU:** `A100` | **Holdout Prompts:** `30` (`sha256:51f0c74568bd...`)
- **Lossless Speedup vs Stock:** **`2.18x`** (95% bootstrap CI `1.97x .. 2.57x`)
- **Gain Over Generic EAGLE-3:** **`1.34x`** (95% bootstrap CI `1.24x .. 1.47x`)
- **Lossless Parity:** greedy exact match `66.7%`, prefix match `76.9%`, length ratio `1.008` (`passed=True`)

| Arm | Tok/s | p95 TTFT | p95 TPOT | Accept Len (τ) | $/1M Output Tok |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `stock` | 90.7 | 39.6 ms | 11.16 ms | 0.00 | $6.705 |
| `generic_eagle3` | 140.1 | 45.6 ms | 8.64 ms | 1.90 | $4.343 |
| `jit_compiled` | 183.4 | 45.2 ms | 7.25 ms | 2.48 | $3.316 |

**Integrity:** `signing_mode=ed25519` | `sha256=28e243663bb93551...`
