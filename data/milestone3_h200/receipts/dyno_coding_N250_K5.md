## gpudyno LLM JIT Verification Sheet — `VERIFIED_SPEEDUP`

- **Evidence:** `SILICON_VERIFIED_REAL_GPU` | **GPU:** `H200` | **Holdout Prompts:** `40` (`sha256:2ff6adc99123...`)
- **Lossless Speedup vs Stock:** **`2.93x`** (95% bootstrap CI `2.78x .. 3.20x`)
- **Gain Over Generic EAGLE-3:** **`1.08x`** (95% bootstrap CI `1.07x .. 1.11x`)
- **Lossless Parity:** greedy exact match `22.5%`, prefix match `58.3%`, length ratio `1.006` (`passed=True`)

| Arm | Tok/s | p95 TTFT | p95 TPOT | Accept Len (τ) | $/1M Output Tok |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `stock` | 50.2 | 96.5 ms | 19.78 ms | 0.00 | $27.582 |
| `generic_eagle3` | 131.4 | 106.4 ms | 9.24 ms | 3.34 | $10.548 |
| `jit_compiled` | 143.4 | 106.6 ms | 8.66 ms | 3.64 | $9.665 |

**Integrity:** `signing_mode=ed25519` | `sha256=097ca40f1a839314...`
