# gpudyno

<p>
  <a href="https://pypi.org/project/gpudyno/"><img src="https://img.shields.io/pypi/v/gpudyno?color=5ca8d8" alt="PyPI" height="20"></a>
  <a href="https://github.com/Sudhendra/gpudyno/actions/workflows/ci.yml"><img src="https://github.com/Sudhendra/gpudyno/actions/workflows/ci.yml/badge.svg" alt="CI" height="20"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0 License" height="20"></a>
</p>

**Zero-patch EAGLE-3 draft vocab remapping and single-GPU workload adaptation for stock SGLang.**

Official EAGLE-3 draft checkpoints trim the target vocabulary down to a static 32,000 tokens selected from generic chat corpora. On unseen JSON/tool-calling traffic, [`yuhuili/EAGLE3-LLaMA3.3-Instruct-70B`](https://huggingface.co/yuhuili/EAGLE3-LLaMA3.3-Instruct-70B) leaves **24.93% of target tokens out of vocabulary (`P_draft = 0`)**, making it slower than SGLang's CPU N-gram lookup (`79.6` vs `99.6 tok/s`).

`gpudyno jit` swaps cold slots inside the existing `d2t` / `t2d` buffers for your workload's high-frequency OOV tokens (warm-started from the frozen target `lm_head`) and runs 3 epochs of TTT unrolled KL adaptation with a base-drafter KL anchor on a single GPU. Output checkpoints use standard `LlamaForCausalLMEagle3` `safetensors` and load in unmodified SGLang with zero inference overhead.

---

## Drop-In 70B Draft Checkpoints (Stock SGLang)

| Checkpoint | Target Model | Workload | Result vs Official EAGLE-3 (1x H200 SXM) | Top-5 KL vs Stock | MT-Bench OOD Retention |
| :--- | :--- | :--- | :--- | ---: | ---: |
| [`Sudhendra/Llama-3.3-70B-EAGLE3-JSON-JIT`](https://huggingface.co/Sudhendra/Llama-3.3-70B-EAGLE3-JSON-JIT) | `Llama-3.3-70B-Instruct` (FP8/BF16) | JSON / tool-calling (`~32 tok/call`) | **`177.7 tok/s`** (`+123.3%` vs best-K, `+78.5%` vs N-gram, `5.34x` TPOT vs Stock; OOV `24.93% -> 0.44%`) | `0.00535` | `101.1%` |
| [`Sudhendra/Llama-3.3-70B-EAGLE3-Coding-JIT`](https://huggingface.co/Sudhendra/Llama-3.3-70B-EAGLE3-Coding-JIT) | `Llama-3.3-70B-Instruct` (FP8/BF16) | Coding (`~200-240 tok/req`) | **`1,795 tok/s` at `c=32`** (`+31-34%` at `c=4-8`, `+23.9%` at `c=32`; `153.8 tok/s` at `c=1`) | `0.00779` | `108.3%` |

Run directly on unmodified SGLang:

```bash
python3 -m sglang.launch_server \
  --model-path RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path Sudhendra/Llama-3.3-70B-EAGLE3-Coding-JIT \
  --speculative-num-steps 5 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 6 \
  --dtype bfloat16 \
  --port 30000
```

For JSON tool-calling, swap `--speculative-draft-model-path Sudhendra/Llama-3.3-70B-EAGLE3-JSON-JIT` with `--speculative-num-steps 7 --speculative-num-draft-tokens 8`.

---

## Measured H200 SXM Results (`Llama-3.3-70B-Instruct-FP8-dynamic`)

All 70B runs executed on a Grade-A verified NVIDIA H200 SXM (`4.226 TB/s` HBM3e, 700W, 0 ECC errors, 0 throttles; raw receipts in [`data/milestone3_h200/`](data/milestone3_h200/)). Train/holdout splits enforce `0` group overlap (`Magicoder-OSS-Instruct-75K` for coding, `glaive-function-calling-v2` grouped by tool-schema SHA-256 for JSON, unseen `MT-Bench` for OOD retention, disjoint `alpaca-cleaned` for 15% replay).

![Llama-3.3-70B FP8 Concurrency Crossover on H200](docs/assets/m3_h200_concurrency_70b.png)

### 1. Concurrency Crossover (`c = 1..32`, Coding, `~200 tok/req`)

Higher acceptance length (`tau = 3.94-4.18` vs `3.17-3.37`) converts fixed target verification FLOPs into more accepted tokens per step, keeping speculative decoding ahead of stock past `c = 32` (`$4.99/hr` H200):

| Concurrency (`wave_n`) | Stock 70B FP8 | Official EAGLE-3 (`K=5`) | `gpudyno` (`K=5`) | vs Official (`K=5`) | vs Stock | Cost / 1M Tok (Stock -> `gpudyno`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `c = 1` (`12`) | `50.2 tok/s` | `130.9 tok/s` (`tau=3.36`) | **`158.7 tok/s`** (`tau=3.96`) | `+21.2%` | `3.16x` | `$27.61 -> $8.74` |
| `c = 4` (`12`) | `181.5 tok/s` | `386.5 tok/s` (`tau=3.27`) | **`517.8 tok/s`** (`tau=4.18`) | **`+34.0%`** | `2.85x` | `$7.64 -> $2.68` |
| `c = 8` (`24`) | `347.8 tok/s` | `643.7 tok/s` (`tau=3.17`) | **`846.2 tok/s`** (`tau=4.03`) | **`+31.5%`** | `2.43x` | `$3.99 -> $1.64` |
| `c = 16` (`16`) | `703.9 tok/s` | `1,026.4 tok/s` (`tau=3.37`) | **`1,310.7 tok/s`** (`tau=4.09`) | **`+27.7%`** | `1.86x` | `$1.97 -> $1.06` |
| `c = 32` (`32`) | `1,256.0 tok/s` | `1,448.9 tok/s` (`tau=3.36`) | **`1,795.0 tok/s`** (`tau=3.94`) | **`+23.9%`** | `1.43x` | `$1.10 -> $0.77` |

![Static 32k EAGLE-3 OOV Tax and Adaptation Scaling](docs/assets/m3_h200_oov_and_scaling_70b.png)

### 2. Unseen JSON Tool-Use (`40` prompts, `0` schema overlap, `~31-33 tok/call`)

| Arm | Throughput (`c=1`) | p50 TPOT | Mean `tau` | Unseen Holdout OOV | vs Official Best-K | Cost / 1M Tok |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock 70B FP8 | `48.0 tok/s` | `19.66 ms` | `1.00` | - | - | `$28.85` |
| Official EAGLE-3 (`K=5`, best-K) | `79.6 tok/s` | `10.66 ms` | `2.21` | `24.93%` | `baseline` | `$17.42` |
| SGLang N-gram Lookup | `99.6 tok/s` | `8.53 ms` | `3.65` | - | `+25.1%` | `$13.92` |
| **`gpudyno` (`N=1200`, `K=5`)** | **`154.5 tok/s`** | **`4.48 ms`** | **`4.39`** | **`0.44%`** | **`+94.1%`** | **`$8.97`** |
| **`gpudyno` (`N=1200`, `K=7`)** | **`177.7 tok/s`** | **`3.60 ms`** | **`5.37`** | **`0.44%`** | **`+123.3%`** | **`$7.80`** |

Remapping only `160 / 32,000` cold draft slots (`0.5%`) reduced unseen holdout OOV **56.7x** (`24.93% -> 0.44%`).

### 3. Single-Stream Coding Scaling Curve (`40` unseen prompts, `~240 tok/req`)

| Training Traces (`N`) | Draft Train Time (1x H200) | Throughput (`c=1`, `K=5`) | Mean `tau` | vs Official `K=5` (`131.4`) | vs Official Best `K=7` (`137.7`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `0` (Official EAGLE-3 `K=5`) | - | `131.4 tok/s` | `3.34` | `baseline` | - |
| `250` | `105s` | `143.4 tok/s` | `3.64` | `+9.1%` | `+4.2%` |
| `500` | `114s` | `145.5 tok/s` | `3.73` | `+10.7%` | `+5.7%` |
| `1,200` | `223s` | `150.4 tok/s` | `3.83` | `+14.4%` | `+9.2%` |
| **`3,000`** | **`511s`** | **`153.8 tok/s`** | **`3.93`** | **`+17.1%`** | **`+11.7%`** |

*(One-time frozen 70B FP8 hidden-state extraction took `8.9 min` for `1,200` JSON traces and `24.9 min` for `3,000` Coding traces on 1x H200. Total Modal spend across the entire 70B sweep, parity audit, and 2x H200 swap test was `$19.73`; exact breakdown in [`data/milestone3_h200/milestone3_h200_summary.json`](data/milestone3_h200/milestone3_h200_summary.json).)*

### 4. Lossless Verification, OOD Retention, and Zero-Downtime Swap

- **Top-5 Logprob KL vs Stock 70B FP8** ([`parity_logprob_kl_70b.json`](data/milestone3_h200/parity_logprob_kl_70b.json), 20 prompts/suite):
  - Coding: `gpudyno` mean KL `0.00779` (`70%` greedy exact match) vs Official EAGLE-3 `0.00925` (`55%` greedy exact match).
  - JSON: `gpudyno` mean KL `0.00535` vs Official EAGLE-3 `0.00468`.
- **MT-Bench OOD Retention** (40 unseen general-chat prompts, `K=5`): `108.3%` of Official EAGLE-3 `tau` for Coding (`125.9` vs `119.5 tok/s`) and `101.1%` for JSON (`117.9` vs `119.5 tok/s`).
- **Live Blue/Green SSE Swap** ([`live_blue_green_swap_proof.json`](data/milestone3_h200/live_blue_green_swap_proof.json), 2x H200): `gpudyno jit proxy` hot-swapped live traffic from Stock 70B to `gpudyno` 70B mid-stream with **`0/10` dropped SSE streams**, `4` in-flight streams drained cleanly in `1.96s`, and live TPOT dropping from `20.38 ms` to `5.91 ms` (**`3.45x`**).
- **8B Verification (A100 SXM4, `Qwen/Qwen3-8B`):** Also validated in [`data/milestone2_5/`](data/milestone2_5/): unseen JSON OOV cut `62.5x` (`10.07% -> 0.16%`), `276.8 tok/s` (`+85.8%` pure domain lift over a matched non-thinking Alpaca control, `30/30` exact greedy match, `116.9%` MT-Bench OOD retention).

---

## Adapt an EAGLE-3 Drafter to Your Own Traffic

Requires Python 3.11+ and PyTorch (CUDA GPU required for `gpudyno jit adapt`; CPU-only works for proxy, split, and preflight checks).

```bash
pip install -e ".[jit]"
```

```bash
# 1. Capture live OpenAI-compatible traffic in front of SGLang/vLLM
gpudyno jit proxy --upstream http://127.0.0.1:30000 --out traces/traffic.jsonl --redact

# 2. Build a leak-proof 0-overlap train/holdout split
gpudyno jit compile traces/traffic.jsonl \
  --target-model RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic \
  --out-dir jit_build --gpu h200 --dtype fp8

# 3. Remap cold d2t/t2d vocab slots (ON by default) + run TTT KL adaptation on 1 GPU
gpudyno jit adapt \
  --target-model RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic \
  --base-draft yuhuili/EAGLE3-LLaMA3.3-Instruct-70B \
  --train-jsonl jit_build/train.jsonl \
  --replay-jsonl traces/alpaca_replay.jsonl \
  --out-dir jit_build/compiled_draft \
  --mode full_draft --ttt-steps 5 --epochs 3 --lr 3e-5

# 4. Verify lossless speedup against Stock + Official EAGLE-3 on frozen holdout
gpudyno jit verify \
  --holdout jit_build/holdout.jsonl \
  --split-manifest jit_build/split_manifest.json \
  --stock http://127.0.0.1:30000 \
  --generic http://127.0.0.1:30001 \
  --compiled http://127.0.0.1:30002 \
  --logprobs --out jit_build/dyno_receipt.json

# 5. Hot-swap live proxy traffic to the new SGLang server with zero dropped SSE streams
gpudyno jit swap --proxy http://127.0.0.1:8080 --to http://127.0.0.1:30002 --label jit_v1
```

---

## Scope and Honest Limitations

- **Engine verification:** Silicon-verified on SGLang. Exported weights use standard `LlamaForCausalLMEagle3` `safetensors`, but live vLLM serving has not yet been benchmarked.
- **Adaptation mode:** Off-path batch adaptation (run periodically/nightly on 1 spare GPU, ~15-35 min for 70B). Not yet an in-engine continuous hidden-state streaming trainer.
- **Context length:** 70B experiments trained at `max_seq_len=640`; long-context (8k-32k) repository editing and RAG have not been benchmarked yet.
- **JSON completion length:** JSON tool-use numbers reflect realistic single-turn function calls (`~31-33` output tokens).

---

<details>
<summary><strong>Supporting Tools: Cloud GPU Hardware Certifier, CPU Preflight (FakeTensor), and MCP Server</strong></summary>

`gpudyno` also includes the bare-metal hardware certifier (`PASS / DEGRADED / LEMON`) used to certify every benchmark node above, plus CPU-only PyTorch/Triton/CUDA preflight tools (`dryrun`, `sol`, `diff`, `advise`, `serve`, `size`, `mcp`).

| Command | Purpose |
| :--- | :--- |
| `python3 scripts/verify_gpu.py --soak 60 --out r.json && gpudyno certify r.json` | Measure HBM bandwidth, sustained clocks, thermal droop, ECC, PCIe, and NVMe on a rented GPU node. |
| `gpudyno dryrun model.py [--shape 4,512,4096]` | CPU `FakeTensorMode` crash/OOM check, latency estimate, and unfused op detection. |
| `gpudyno serve --model meta-llama/Llama-3.3-70B-Instruct --gpu h200 --dtype fp8` | Estimate PagedAttention KV-cache cliff, TTFT, TPOT, and `$/1M` tokens from HF `config.json`. |
| `gpudyno sol model.py` / `gpudyno diff a.py b.py` | Speed-of-Light headroom check and 6% noise-floor PR diffing. |
| `gpudyno mcp` / `gpudyno api` | Stdio/HTTP MCP server ([AGENTS.md](AGENTS.md)), REST API, and web workbench ([gpudyno.dev](https://gpudyno.dev)). |

Bare-metal single-kernel calibration receipts across H200 (`5.03%` MAPE), H100 (`7.71%`), A100 (`8.10%`), L40S (`8.85%`), and B200 (`13.56%`) live in `data/real_<sku>_runpod.json`.

</details>

---

## Testing & License

```bash
pytest -q
```

Licensed under **Apache-2.0** (see [`LICENSE`](LICENSE)).

<!-- mcp-name: io.github.Sudhendra/gpudyno -->
