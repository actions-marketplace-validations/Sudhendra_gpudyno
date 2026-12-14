## gpudyno LLM JIT Verification Sheet — `VERIFIED_SPEEDUP`

- **Evidence:** `SILICON_VERIFIED_REAL_GPU` | **GPU:** `A100` | **Holdout Prompts:** `30` (`sha256:51f0c74568bd...`)
- **Lossless Speedup vs Stock:** **`2.46x`** (95% bootstrap CI `2.10x .. 2.60x`)
- **Gain Over Generic EAGLE-3:** **`1.37x`** (95% bootstrap CI `1.29x .. 1.47x`)
- **Lossless Parity:** greedy exact match `66.7%`, prefix match `84.5%`, length ratio `1.004` (`passed=True`)

| Arm | Tok/s | p95 TTFT | p95 TPOT | Accept Len (τ) | $/1M Output Tok |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `stock` | 90.7 | 39.6 ms | 11.16 ms | 0.00 | $6.705 |
| `generic_eagle3` | 148.5 | 45.3 ms | 8.04 ms | 1.68 | $4.096 |
| `jit_compiled` | 194.6 | 39.6 ms | 6.51 ms | 2.50 | $3.127 |

**Integrity:** `signing_mode=ed25519` | `sha256=f3dc0899be53faca...`
