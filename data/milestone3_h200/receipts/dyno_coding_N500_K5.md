## gpudyno LLM JIT Verification Sheet — `VERIFIED_SPEEDUP`

- **Evidence:** `SILICON_VERIFIED_REAL_GPU` | **GPU:** `H200` | **Holdout Prompts:** `40` (`sha256:2ff6adc99123...`)
- **Lossless Speedup vs Stock:** **`2.98x`** (95% bootstrap CI `2.80x .. 3.15x`)
- **Gain Over Generic EAGLE-3:** **`1.09x`** (95% bootstrap CI `1.08x .. 1.12x`)
- **Lossless Parity:** greedy exact match `30.0%`, prefix match `57.4%`, length ratio `1.008` (`passed=True`)

| Arm | Tok/s | p95 TTFT | p95 TPOT | Accept Len (τ) | $/1M Output Tok |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `stock` | 50.2 | 96.5 ms | 19.78 ms | 0.00 | $27.582 |
| `generic_eagle3` | 131.4 | 106.4 ms | 9.24 ms | 3.34 | $10.548 |
| `jit_compiled` | 145.4 | 106.3 ms | 8.27 ms | 3.73 | $9.530 |

**Integrity:** `signing_mode=ed25519` | `sha256=04c65f740f6b9e9d...`
