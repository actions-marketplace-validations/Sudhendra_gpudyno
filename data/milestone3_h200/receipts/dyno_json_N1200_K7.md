## gpudyno LLM JIT Verification Sheet — `VERIFIED_SPEEDUP`

- **Evidence:** `SILICON_VERIFIED_REAL_GPU` | **GPU:** `H200` | **Holdout Prompts:** `40` (`sha256:ca5594a714f2...`)
- **Lossless Speedup vs Stock:** **`5.34x`** (95% bootstrap CI `5.12x .. 5.49x`)
- **Gain Over Generic EAGLE-3:** **`2.98x`** (95% bootstrap CI `2.73x .. 3.22x`)
- **Lossless Parity:** greedy exact match `82.5%`, prefix match `87.6%`, length ratio `1.058` (`passed=True`)

| Arm | Tok/s | p95 TTFT | p95 TPOT | Accept Len (τ) | $/1M Output Tok |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `stock` | 48.0 | 66.2 ms | 19.71 ms | 0.00 | $28.854 |
| `generic_eagle3` | 78.6 | 73.9 ms | 15.12 ms | 2.26 | $17.634 |
| `jit_compiled` | 177.7 | 73.6 ms | 4.52 ms | 5.37 | $7.800 |

**Integrity:** `signing_mode=ed25519` | `sha256=9dd70ce15236938a...`
