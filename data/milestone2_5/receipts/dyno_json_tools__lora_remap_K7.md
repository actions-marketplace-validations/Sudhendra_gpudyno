## gpudyno LLM JIT Verification Sheet — `VERIFIED_SPEEDUP`

- **Evidence:** `SILICON_VERIFIED_REAL_GPU` | **GPU:** `A100` | **Holdout Prompts:** `30` (`sha256:f989dd58e5af...`)
- **Lossless Speedup vs Stock:** **`4.30x`** (95% bootstrap CI `3.65x .. 4.63x`)
- **Gain Over Generic EAGLE-3:** **`2.46x`** (95% bootstrap CI `2.18x .. 3.00x`)
- **Lossless Parity:** greedy exact match `100.0%`, prefix match `100.0%`, length ratio `1.000` (`passed=True`)

| Arm | Tok/s | p95 TTFT | p95 TPOT | Accept Len (τ) | $/1M Output Tok |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `stock` | 88.2 | 32.6 ms | 10.85 ms | 0.00 | $6.900 |
| `generic_eagle3` | 131.8 | 38.7 ms | 8.73 ms | 2.20 | $4.616 |
| `jit_compiled` | 258.4 | 40.8 ms | 4.13 ms | 5.03 | $2.354 |

**Integrity:** `signing_mode=ed25519` | `sha256=0f73035103b29372...`
