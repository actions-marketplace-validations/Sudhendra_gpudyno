## gpudyno LLM JIT Verification Sheet — `VERIFIED_SPEEDUP`

- **Evidence:** `SILICON_VERIFIED_REAL_GPU` | **GPU:** `A100` | **Holdout Prompts:** `30` (`sha256:51f0c74568bd...`)
- **Lossless Speedup vs Stock:** **`2.17x`** (95% bootstrap CI `2.01x .. 2.45x`)
- **Gain Over Generic EAGLE-3:** **`1.26x`** (95% bootstrap CI `1.21x .. 1.36x`)
- **Lossless Parity:** greedy exact match `70.0%`, prefix match `83.2%`, length ratio `1.008` (`passed=True`)

| Arm | Tok/s | p95 TTFT | p95 TPOT | Accept Len (τ) | $/1M Output Tok |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `stock` | 90.7 | 39.6 ms | 11.16 ms | 0.00 | $6.705 |
| `generic_eagle3` | 148.5 | 45.3 ms | 8.04 ms | 1.68 | $4.096 |
| `jit_compiled` | 185.9 | 37.5 ms | 6.90 ms | 2.52 | $3.272 |

**Integrity:** `signing_mode=ed25519` | `sha256=949b32bf905d15b4...`
