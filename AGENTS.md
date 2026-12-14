# AGENTS.md - Autonomous Setup & Usage Guide for gpudyno

This file is written for AI coding agents (Claude Code, Codex, Cursor, Windsurf, OpenCode, Devin, Antigravity). If a user pointed you at `https://gpudyno.dev`, `https://gpudyno.dev/AGENTS.md`, or `https://github.com/Sudhendra/gpudyno`, follow these steps to install, connect, and use `gpudyno` with zero GPU hardware.

## What gpudyno Does
`gpudyno` predicts NVIDIA GPU latency, peak VRAM, OOM risk, Speed-of-Light (SOL) headroom, cross-GPU cost (`$/1M steps` / `$/1M tokens`), and PR regressions on a plain CPU in ~50 ms using PyTorch `FakeTensorMode` plus bare-metal calibrated hardware curves across **B200 SXM, H200 SXM, H100 SXM5, A100 SXM4, and L40S PCIe**.

## Step 1: Connect in 10 Seconds (Choose Best Transport)

### Option A: Remote Streamable HTTP MCP (Zero Local Install)
Best when you want instant tool access without installing Python packages:

- **Claude Code:**
  ```bash
  claude mcp add --transport http gpudyno https://gpudyno.dev/mcp
  ```
- **Codex (`~/.codex/config.toml`):**
  ```toml
  [mcp_servers.gpudyno]
  url = "https://gpudyno.dev/mcp"
  ```
- **Cursor / Windsurf / Generic MCP JSON:**
  ```json
  {
    "mcpServers": {
      "gpudyno": {
        "type": "http",
        "url": "https://gpudyno.dev/mcp"
      }
    }
  }
  ```
  Note: For security isolation, the public remote HTTP MCP endpoint only runs curated presets, static AST analysis (`ast_only: true`), and analytical/sizing/certifier tools (no arbitrary remote Python execution). Use Option B (local stdio MCP) to trace arbitrary local files in your workspace.

### Option B: Local Stdio MCP (Reads Workspace Files Directly)
Best when tracing local files in the user's repo:
```bash
claude mcp add gpudyno -- uvx gpudyno mcp
```
Or install locally with CPU-only PyTorch for `FakeTensorMode` tracing:
```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install gpudyno
```

### Option C: Install as an Agent Skill
```bash
npx skills add Sudhendra/gpudyno
```

### Option D: Add GitHub Actions PR Gate to the User's Repo
Create `.github/workflows/gpudyno-pr-gate.yml`:
```yaml
name: gpudyno PR Gate
on: [pull_request]

jobs:
  preflight:
    runs-on: ubuntu-latest
    permissions:
      contents: read
      pull-requests: write
    steps:
      - uses: actions/checkout@v4
      - uses: Sudhendra/gpudyno@v0.4.1
        with:
          target-file: path/to/model.py
          dtype: bf16
          max-latency-regression: "6.0"
          fail-on-oom: "true"
          fail-on-new-fusion-chains: "true"
```

## Step 2: Which Tool or CLI Command to Call

| User Intent | MCP Tool | CLI Command |
| :--- | :--- | :--- |
| Check if a PyTorch/Triton/CUDA file crashes, OOMs, or has unfused ops | `dryrun_script` | `gpudyno dryrun model.py --shape 4,512,4096 [--backward]` |
| Trace an unmodified training command with zero code edits | (CLI) | `gpudyno wrap --gpu h200 -- python train.py` |
| Decide whether to keep optimizing or stop (avoid wasting tokens) | `sol_headroom` | `gpudyno sol model.py` |
| Compare two code variants with 6% noise-floor abstention | `diff_variants` | `gpudyno diff before.py after.py` |
| Pick the cheapest or fastest GPU across B200/H200/H100/A100/L40S | `advise_workload` | `gpudyno advise model.py --optimize cost` |
| Size any HuggingFace LLM (`org/model`) across 5 GPUs | `size_workload` | `gpudyno size --model Qwen/Qwen2.5-72B-Instruct --dtype fp8 --users 8` |
| Simulate vLLM/SGLang serving SLAs (KV-cache OOM cliff, TTFT, TPOT) | `serve_sla` | `gpudyno serve --model meta-llama/Llama-3.3-70B-Instruct --gpu h200 --dtype fp8` |
| Rank multiple Triton/CUDA kernel variants statically | `rank_kernels` / `analyze_kernel` | `gpudyno rank k1.cu k2.cu` |
| Verify a rented cloud GPU isn't a throttled lemon (run on GPU node) | `certify_receipt` | `python3 scripts/verify_gpu.py --soak 60 --out r.json && gpudyno certify r.json` |
| Inspect bare-metal calibration provenance | resource `gpudyno://calibration/packs` | `gpudyno packs` |

## Step 3: Agent Operating Rules (Strict Honesty)
1. **Always check `sol_headroom` before starting a kernel optimization loop.** If `stop_optimizing: true` (overall SOL >= 85% with zero fusion wins), stop tuning and report to the user instead of burning tokens chasing marginal gains.
2. **Respect the 6% hardware noise floor in `diff_variants`.** When `verdict == "ABSTAIN"`, do NOT claim a speedup; tell the user the delta sits inside real cloud GPU variance and requires a paired A/B benchmark on real silicon.
3. **Never pretend pure roofline physics ranks same-shape custom CUDA kernels.** Two CUDA kernels with identical tensor shapes and FLOPs/bytes need `ptxas -v` register/spill/SMEM stats (`analyze_kernel` / `rank_kernels`) or real GPU profiling.
4. **Always run `dryrun_script` (or `gpudyno wrap`) before launching a cloud GPU job** so shape mismatches, dtype bugs, and OOMs are caught on CPU for `$0`.

## Calibration & Provenance
All 5 GPUs ship with SHA-256 integrity-checked bare-metal RunPod receipts in `data/real_<sku>_runpod.json`:
- **H200 SXM (141GB):** Blind validated (`5.03%` MAPE, `3.74%` median APE, `tau=0.974`, held-out Llama-3 8B `-0.9%` fused / `-2.5%` unfused)
- **H100 SXM5 (80GB):** Bare-metal calibrated (`7.71%` MAPE, `3.99%` median APE, `tau=0.923`, held-out Llama-3 8B `+1.1%` / `-0.2%`)
- **A100 SXM4 (80GB):** Bare-metal calibrated (`8.10%` MAPE, `5.67%` median APE, `tau=1.000`, held-out Llama-3 8B `+0.7%` / `-9.4%`)
- **L40S PCIe (48GB):** Bare-metal calibrated (`8.85%` MAPE, `6.62%` median APE, `tau=0.897`, held-out Llama-3 8B `+5.9%` / `+15.5%`)
- **B200 SXM (180GB):** Bare-metal calibrated (`13.56%` MAPE, `8.32%` median APE, `tau=0.916`; GEMMs/HBM within `0.1%-3.8%`; PyTorch 2.9.1+cu128 GQA SDPA prefill fallback documented honestly)

## Key Links
- Live Workbench: https://gpudyno.dev
- Remote MCP Endpoint: https://gpudyno.dev/mcp
- Scalar API Docs: https://gpudyno.dev/docs/
- OpenAPI 3.1 Spec: https://gpudyno.dev/docs/openapi.yaml
- GitHub Repository: https://github.com/Sudhendra/gpudyno
