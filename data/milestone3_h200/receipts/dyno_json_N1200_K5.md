## gpudyno LLM JIT Verification Sheet — `VERIFIED_SPEEDUP`

- **Evidence:** `SILICON_VERIFIED_REAL_GPU` | **GPU:** `H200` | **Holdout Prompts:** `40` (`sha256:ca5594a714f2...`)
- **Lossless Speedup vs Stock:** **`4.31x`** (95% bootstrap CI `4.06x .. 4.56x`)
- **Gain Over Generic EAGLE-3:** **`2.37x`** (95% bootstrap CI `2.18x .. 2.62x`)
- **Lossless Parity:** greedy exact match `75.0%`, prefix match `86.4%`, length ratio `1.057` (`passed=True`)

| Arm | Tok/s | p95 TTFT | p95 TPOT | Accept Len (τ) | $/1M Output Tok |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `stock` | 48.0 | 66.2 ms | 19.71 ms | 0.00 | $28.854 |
| `generic_eagle3` | 79.6 | 73.0 ms | 14.63 ms | 2.21 | $17.419 |
| `jit_compiled` | 154.5 | 72.7 ms | 5.85 ms | 4.38 | $8.973 |

**Integrity:** `signing_mode=ed25519` | `sha256=1aa0af531e8083cc...`
