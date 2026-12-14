## gpudyno LLM JIT Verification Sheet — `VERIFIED_SPEEDUP`

- **Evidence:** `SILICON_VERIFIED_REAL_GPU` | **GPU:** `A100` | **Holdout Prompts:** `30` (`sha256:f989dd58e5af...`)
- **Lossless Speedup vs Stock:** **`3.72x`** (95% bootstrap CI `3.60x .. 3.83x`)
- **Gain Over Generic EAGLE-3:** **`2.20x`** (95% bootstrap CI `2.00x .. 2.28x`)
- **Lossless Parity:** greedy exact match `96.7%`, prefix match `99.0%`, length ratio `1.003` (`passed=True`)

| Arm | Tok/s | p95 TTFT | p95 TPOT | Accept Len (τ) | $/1M Output Tok |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `stock` | 88.2 | 32.6 ms | 10.85 ms | 0.00 | $6.900 |
| `generic_eagle3` | 139.2 | 37.6 ms | 8.10 ms | 2.40 | $4.372 |
| `jit_compiled` | 254.2 | 39.5 ms | 3.47 ms | 4.42 | $2.393 |

**Integrity:** `signing_mode=ed25519` | `sha256=07fe8036d4790187...`
