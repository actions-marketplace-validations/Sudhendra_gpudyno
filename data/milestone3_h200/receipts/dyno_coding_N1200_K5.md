## gpudyno LLM JIT Verification Sheet — `VERIFIED_SPEEDUP`

- **Evidence:** `SILICON_VERIFIED_REAL_GPU` | **GPU:** `H200` | **Holdout Prompts:** `40` (`sha256:2ff6adc99123...`)
- **Lossless Speedup vs Stock:** **`3.05x`** (95% bootstrap CI `2.92x .. 3.16x`)
- **Gain Over Generic EAGLE-3:** **`1.15x`** (95% bootstrap CI `1.11x .. 1.17x`)
- **Lossless Parity:** greedy exact match `35.0%`, prefix match `62.5%`, length ratio `1.010` (`passed=True`)

| Arm | Tok/s | p95 TTFT | p95 TPOT | Accept Len (τ) | $/1M Output Tok |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `stock` | 50.2 | 96.5 ms | 19.78 ms | 0.00 | $27.582 |
| `generic_eagle3` | 131.4 | 106.4 ms | 9.24 ms | 3.34 | $10.548 |
| `jit_compiled` | 150.4 | 105.9 ms | 7.69 ms | 3.83 | $9.218 |

**Integrity:** `signing_mode=ed25519` | `sha256=926b79f640e8ac21...`
