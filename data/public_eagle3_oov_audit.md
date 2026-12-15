# Public EAGLE-3 Draft Vocabulary OOV Audit

Generated UTC: `2026-12-15T07:05:08.474283+00:00` | Models audited: `18` | CPU-only (`$0` GPU spend)

Every public EAGLE-3 draft checkpoint below was audited using its own matched target tokenizer across 4 real public corpora:
- `bfcl_native_json`: 400 BFCL v3 simple reference answers as untagged JSON (`{"name":..., "arguments":...}`).
- `bfcl_xml_tool_call`: Same 400 BFCL v3 answers wrapped in `<tool_call>{...}</tool_call>`.
- `mcp_jsonrpc`: Same 400 BFCL v3 calls wrapped in MCP JSON-RPC 2.0 (`tools/call`).
- `coding_diffs`: 200 real Python coding completions from `ise-uiuc/Magicoder-OSS-Instruct-75K`.

## Summary Table (Ranked by Worst OOV% Across All 4 Formats)

| Drafter Repo (`sha`) | Draft / Target Vocab | Native JSON OOV (Cap) | `<tool_call>` XML OOV (Cap) | MCP JSON-RPC OOV (Cap) | Coding OOV (Cap) | Worst OOV -> Top-256 Remap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B` (`62c24ad`) | 32,000 / 128,256 | `15.67%` (`3.88`) | `24.17%` (`2.95`) | `13.94%` (`4.08`) | `10.52%` (`4.47`) | `24.17% -> 3.65%` |
| `lmsys/sglang-EAGLE3-LLaMA3.1-Instruct-8B` (`28a53ce`) | 32,000 / 128,256 | `13.92%` (`4.04`) | `22.69%` (`3.02`) | `14.31%` (`4.03`) | `9.09%` (`4.66`) | `22.69% -> 2.92%` |
| `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B` (`ada412b`) | 32,000 / 128,256 | `13.92%` (`4.04`) | `22.69%` (`3.02`) | `14.31%` (`4.03`) | `9.09%` (`4.66`) | `22.69% -> 2.92%` |
| `yuhuili/EAGLE3-LLaMA3.3-Instruct-70B` (`dd72266`) | 32,000 / 128,256 | `11.08%` (`4.48`) | `22.69%` (`3.02`) | `12.71%` (`4.31`) | `9.41%` (`4.61`) | `22.69% -> 3.00%` |
| `RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3` (`f4fa34a`) | 32,000 / 128,256 | `10.48%` (`4.53`) | `17.38%` (`3.57`) | `8.81%` (`4.71`) | `6.73%` (`4.97`) | `17.38% -> 2.71%` |
| `Sudhendra/Llama-3.3-70B-EAGLE3-Coding-JIT` (`cb0036d`) | 32,000 / 128,256 | `9.73%` (`4.62`) | `16.75%` (`3.62`) | `10.31%` (`4.72`) | `5.86%` (`5.09`) | `16.75% -> 2.53%` |
| `lmsys/EAGLE3-gpt-oss-120b-bf16` (`21e6240`) | 32,000 / 201,088 | `8.30%` (`4.74`) | `15.53%` (`3.71`) | `6.31%` (`4.88`) | `6.11%` (`5.06`) | `15.53% -> 1.68%` |
| `lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex` (`d1ac703`) | 32,000 / 151,936 | `9.89%` (`4.69`) | `14.51%` (`4.14`) | `7.14%` (`4.77`) | `6.33%` (`5.02`) | `14.51% -> 1.63%` |
| `RedHatAI/Qwen3-32B-speculator.eagle3` (`dc84fe7`) | 32,000 / 151,936 | `8.47%` (`4.77`) | `13.17%` (`4.20`) | `7.19%` (`4.85`) | `5.13%` (`5.19`) | `13.17% -> 2.15%` |
| `RedHatAI/Qwen3-8B-speculator.eagle3` (`08610ff`) | 32,000 / 151,936 | `8.21%` (`4.78`) | `12.93%` (`4.21`) | `7.04%` (`4.85`) | `5.02%` (`5.20`) | `12.93% -> 2.14%` |
| `AngelSlim/Qwen3-1.7B_eagle3` (`94441b4`) | 32,000 / 151,936 | `7.65%` (`4.86`) | `12.39%` (`4.26`) | `6.72%` (`4.91`) | `4.46%` (`5.28`) | `12.39% -> 1.91%` |
| `AngelSlim/Qwen3-8B_eagle3` (`9629dfc`) | 32,000 / 151,936 | `7.65%` (`4.86`) | `12.39%` (`4.26`) | `6.72%` (`4.91`) | `4.46%` (`5.28`) | `12.39% -> 1.91%` |
| `AngelSlim/Qwen3-32B_eagle3` (`74789e1`) | 32,000 / 151,936 | `7.12%` (`4.94`) | `11.89%` (`4.33`) | `6.42%` (`4.92`) | `5.05%` (`5.20`) | `11.89% -> 1.53%` |
| `Sudhendra/Llama-3.3-70B-EAGLE3-JSON-JIT` (`6f3a17f`) | 32,000 / 128,256 | `8.30%` (`4.63`) | `7.02%` (`4.69`) | `10.22%` (`4.51`) | `9.29%` (`4.62`) | `10.22% -> 2.37%` |
| `lmsys/SGLang-EAGLE3-Qwen3-Coder-30B-A3B-Instruct-SpecForge` (`587f168`) | 32,000 / 151,936 | `4.06%` (`5.06`) | `8.99%` (`4.60`) | `3.15%` (`5.44`) | `2.06%` (`5.62`) | `8.99% -> 0.92%` |
| `RedHatAI/gpt-oss-120b-speculator.eagle3` (`4ae5853`) | 64,000 / 201,088 | `2.63%` (`5.41`) | `3.55%` (`5.28`) | `3.09%` (`5.24`) | `2.21%` (`5.59`) | `3.55% -> 0.00%` |
| `RedHatAI/gpt-oss-20b-speculator.eagle3` (`c2825cb`) | 64,000 / 201,088 | `2.63%` (`5.41`) | `3.55%` (`5.28`) | `3.09%` (`5.24`) | `2.21%` (`5.59`) | `3.55% -> 0.00%` |
| `nvidia/Llama-3.3-70B-Instruct-Eagle3` (`3f298f9`) | 128,256 / 128,256 (full) | `0.00%` (`5.62`) | `0.00%` (`5.66`) | `0.00%` (`5.77`) | `0.00%` (`5.93`) | `0.00%` (unpruned) |

*`Cap` = `oracle_tau_cap_k5`: empirical upper bound on accepted tokens per verify step (`K=5`, max `6.00`) for a hypothetical 100%-accurate oracle drafter restricted to the checkpoint's static `t2d` vocabulary.*

## Top Dropped OOV Tokens by Model Family

### `yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B` (Tokenizer: `deepseek-ai/DeepSeek-R1-Distill-Llama-8B`)
- **`<tool_call>` XML** (`24.17%` OOV, oracle cap `2.95`, after top-256 remap `3.65%`): 'tool' (`14506`, 19.9%), '_call' (`13735`, 19.9%), '>{"' (`89963`, 9.9%), '}}</' (`13107`, 9.9%), '_year' (`14987`, 0.6%)
- **MCP JSON-RPC 2.0** (`13.94%` OOV, oracle cap `4.08`, after top-256 remap `2.60%`): '{"' (`5018`, 11.6%), 'rpc' (`30514`, 11.6%), 'tools' (`16297`, 11.6%), 'params' (`3603`, 11.6%), '"}}' (`32075`, 5.2%)
- **Native JSON** (`15.67%` OOV, oracle cap `3.88`, after top-256 remap `4.30%`): '{"' (`5018`, 18.1%), '"}}' (`32075`, 8.1%), '_year' (`14987`, 1.0%), '_rate' (`9430`, 0.9%), '_location' (`13427`, 0.8%)
- **Python Coding** (`10.52%` OOV, oracle cap `4.47`, after top-256 remap `6.42%`): '_config' (`5445`, 0.6%), '_lib' (`16534`, 0.5%), '[str' (`17752`, 0.5%), '_filter' (`8901`, 0.4%), '_view' (`7268`, 0.3%)

### `lmsys/sglang-EAGLE3-LLaMA3.1-Instruct-8B` (Tokenizer: `unsloth/Meta-Llama-3.1-8B-Instruct`)
- **`<tool_call>` XML** (`22.69%` OOV, oracle cap `3.02`, after top-256 remap `2.92%`): 'tool' (`14506`, 21.2%), '_call' (`13735`, 21.2%), '>{"' (`89963`, 10.6%), '}}</' (`13107`, 10.6%), '_location' (`13427`, 0.5%)
- **MCP JSON-RPC 2.0** (`14.31%` OOV, oracle cap `4.03`, after top-256 remap `2.56%`): 'method' (`4492`, 11.4%), '{"' (`5018`, 11.3%), 'rpc' (`30514`, 11.3%), 'tools' (`16297`, 11.3%), '}}}' (`76642`, 6.3%)
- **Native JSON** (`13.92%` OOV, oracle cap `4.04`, after top-256 remap `3.44%`): '{"' (`5018`, 20.4%), '"}}' (`32075`, 9.1%), '_location' (`13427`, 0.9%), '.calculate' (`45065`, 0.7%), 'years' (`42820`, 0.7%)
- **Python Coding** (`9.09%` OOV, oracle cap `4.66`, after top-256 remap `5.47%`): '_lib' (`16534`, 0.6%), '[str' (`17752`, 0.5%), '[int' (`19155`, 0.4%), '.assertEqual' (`8033`, 0.4%), '_func' (`9791`, 0.4%)

### `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B` (Tokenizer: `unsloth/Meta-Llama-3.1-8B-Instruct`)
- **`<tool_call>` XML** (`22.69%` OOV, oracle cap `3.02`, after top-256 remap `2.92%`): 'tool' (`14506`, 21.2%), '_call' (`13735`, 21.2%), '>{"' (`89963`, 10.6%), '}}</' (`13107`, 10.6%), '_location' (`13427`, 0.5%)
- **MCP JSON-RPC 2.0** (`14.31%` OOV, oracle cap `4.03`, after top-256 remap `2.56%`): 'method' (`4492`, 11.4%), '{"' (`5018`, 11.3%), 'rpc' (`30514`, 11.3%), 'tools' (`16297`, 11.3%), '}}}' (`76642`, 6.3%)
- **Native JSON** (`13.92%` OOV, oracle cap `4.04`, after top-256 remap `3.44%`): '{"' (`5018`, 20.4%), '"}}' (`32075`, 9.1%), '_location' (`13427`, 0.9%), '.calculate' (`45065`, 0.7%), 'years' (`42820`, 0.7%)
- **Python Coding** (`9.09%` OOV, oracle cap `4.66`, after top-256 remap `5.47%`): '_lib' (`16534`, 0.6%), '[str' (`17752`, 0.5%), '[int' (`19155`, 0.4%), '.assertEqual' (`8033`, 0.4%), '_func' (`9791`, 0.4%)

### `yuhuili/EAGLE3-LLaMA3.3-Instruct-70B` (Tokenizer: `RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic`)
- **`<tool_call>` XML** (`22.69%` OOV, oracle cap `3.02`, after top-256 remap `3.00%`): 'tool' (`14506`, 21.2%), '_call' (`13735`, 21.2%), '>{"' (`89963`, 10.6%), '}}</' (`13107`, 10.6%), '_location' (`13427`, 0.5%)
- **MCP JSON-RPC 2.0** (`12.71%` OOV, oracle cap `4.31`, after top-256 remap `2.63%`): 'method' (`4492`, 12.9%), 'rpc' (`30514`, 12.8%), 'tools' (`16297`, 12.8%), '}}}' (`76642`, 7.0%), '"}}' (`32075`, 5.7%)
- **Native JSON** (`11.08%` OOV, oracle cap `4.48`, after top-256 remap `3.53%`): '"}}' (`32075`, 11.4%), '_location' (`13427`, 1.1%), '.calculate' (`45065`, 0.8%), 'years' (`42820`, 0.8%), '_details' (`13563`, 0.8%)
- **Python Coding** (`9.41%` OOV, oracle cap `4.61`, after top-256 remap `5.65%`): '_config' (`5445`, 0.6%), '_lib' (`16534`, 0.6%), '[str' (`17752`, 0.5%), '_filter' (`8901`, 0.4%), '[int' (`19155`, 0.4%)

### `RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3` (Tokenizer: `unsloth/Meta-Llama-3.1-8B-Instruct`)
- **`<tool_call>` XML** (`17.38%` OOV, oracle cap `3.57`, after top-256 remap `2.71%`): '_call' (`13735`, 27.6%), '>{"' (`89963`, 13.8%), '}}</' (`13107`, 13.8%), '.calculate' (`45065`, 0.5%), 'years' (`42820`, 0.5%)
- **MCP JSON-RPC 2.0** (`8.81%` OOV, oracle cap `4.71`, after top-256 remap `2.14%`): 'rpc' (`30514`, 18.4%), '}}}' (`76642`, 10.2%), '"}}' (`32075`, 8.2%), '.calculate' (`45065`, 0.6%), 'years' (`42820`, 0.6%)
- **Native JSON** (`10.48%` OOV, oracle cap `4.53`, after top-256 remap `3.20%`): '"}}' (`32075`, 12.1%), '.calculate' (`45065`, 0.9%), 'years' (`42820`, 0.9%), '_currency' (`35810`, 0.9%), 'sports' (`84660`, 0.8%)
- **Python Coding** (`6.73%` OOV, oracle cap `4.97`, after top-256 remap `3.67%`): '_lib' (`16534`, 0.8%), ' empowerment' (`74477`, 0.5%), 'ynet' (`99088`, 0.5%), 'Diff' (`22499`, 0.4%), ' tm' (`17784`, 0.4%)

### `Sudhendra/Llama-3.3-70B-EAGLE3-Coding-JIT` (Tokenizer: `RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic`)
- **`<tool_call>` XML** (`16.75%` OOV, oracle cap `3.62`, after top-256 remap `2.53%`): 'tool' (`14506`, 28.7%), '>{"' (`89963`, 14.3%), '}}</' (`13107`, 14.3%), '_location' (`13427`, 0.7%), 'years' (`42820`, 0.5%)
- **MCP JSON-RPC 2.0** (`10.31%` OOV, oracle cap `4.72`, after top-256 remap `2.31%`): 'rpc' (`30514`, 15.7%), 'tools' (`16297`, 15.7%), '}}}' (`76642`, 8.7%), '"}}' (`32075`, 7.0%), '_location' (`13427`, 0.7%)
- **Native JSON** (`9.73%` OOV, oracle cap `4.62`, after top-256 remap `2.99%`): '"}}' (`32075`, 13.0%), '_location' (`13427`, 1.3%), 'years' (`42820`, 0.9%), '_currency' (`35810`, 0.9%), 'sports' (`84660`, 0.9%)
- **Python Coding** (`5.86%` OOV, oracle cap `5.09`, after top-256 remap `3.24%`): 'ynet' (`99088`, 0.6%), ' tm' (`17784`, 0.4%), '(u' (`8317`, 0.4%), 'vec' (`4175`, 0.4%), '(eq' (`71009`, 0.4%)

### `lmsys/EAGLE3-gpt-oss-120b-bf16` (Tokenizer: `openai/gpt-oss-120b`)
- **`<tool_call>` XML** (`15.53%` OOV, oracle cap `3.71`, after top-256 remap `1.68%`): '_call' (`25158`, 30.8%), '>{"' (`163633`, 15.4%), '}}</' (`28186`, 15.4%), '_location' (`29811`, 0.7%), '.calculate' (`67851`, 0.5%)
- **MCP JSON-RPC 2.0** (`6.31%` OOV, oracle cap `4.88`, after top-256 remap `1.12%`): 'rpc' (`64071`, 25.4%), '"}}' (`57612`, 11.3%), '_location' (`29811`, 1.1%), '.calculate' (`67851`, 0.8%), '_details' (`28541`, 0.8%)
- **Native JSON** (`8.30%` OOV, oracle cap `4.74`, after top-256 remap `1.98%`): '"}}' (`57612`, 15.2%), '_location' (`29811`, 1.5%), '.calculate' (`67851`, 1.1%), '_details' (`28541`, 1.1%), '_currency' (`77722`, 1.1%)
- **Python Coding** (`6.11%` OOV, oracle cap `5.06`, after top-256 remap `3.20%`): '_lib' (`46106`, 0.9%), 'ussian' (`28810`, 0.5%), ' initializes' (`137731`, 0.5%), 'geometry' (`43233`, 0.5%), '_directory' (`35850`, 0.4%)

### `lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex` (Tokenizer: `Qwen/Qwen3-30B-A3B`)
- **`<tool_call>` XML** (`14.51%` OOV, oracle cap `4.14`, after top-256 remap `1.63%`): '<tool_call>' (`151657`, 17.7%), 'arguments' (`16370`, 17.7%), '</tool_call>' (`151658`, 17.7%), '"}}' (`30975`, 7.9%), '_currency' (`34710`, 0.6%)
- **MCP JSON-RPC 2.0** (`7.14%` OOV, oracle cap `4.77`, after top-256 remap `0.97%`): 'rpc' (`29414`, 21.5%), 'arguments' (`16370`, 21.5%), '"}}' (`30975`, 9.6%), '_currency' (`34710`, 0.7%), 'sports' (`83560`, 0.6%)
- **Native JSON** (`9.89%` OOV, oracle cap `4.69`, after top-256 remap `1.71%`): 'arguments' (`16370`, 27.4%), '"}}' (`30975`, 12.2%), '_currency' (`34710`, 0.9%), 'sports' (`83560`, 0.8%), '_velocity' (`39666`, 0.8%)
- **Python Coding** (`6.33%` OOV, oracle cap `5.02`, after top-256 remap `3.50%`): '_lib' (`16142`, 0.8%), 'ynet' (`97988`, 0.5%), ' initializes' (`57857`, 0.5%), ' tm' (`17333`, 0.4%), '(directory' (`38608`, 0.4%)

### `RedHatAI/Qwen3-32B-speculator.eagle3` (Tokenizer: `Qwen/Qwen3-32B`)
- **`<tool_call>` XML** (`13.17%` OOV, oracle cap `4.20`, after top-256 remap `2.15%`): '<tool_call>' (`151657`, 19.5%), '</tool_call>' (`151658`, 19.5%), '"}}' (`30975`, 8.7%), '.calculate' (`43965`, 0.6%), '_currency' (`34710`, 0.6%)
- **MCP JSON-RPC 2.0** (`7.19%` OOV, oracle cap `4.85`, after top-256 remap `1.28%`): 'rpc' (`29414`, 21.4%), '}}}' (`75542`, 11.8%), '"}}' (`30975`, 9.5%), '.calculate' (`43965`, 0.7%), '_currency' (`34710`, 0.7%)
- **Native JSON** (`8.47%` OOV, oracle cap `4.77`, after top-256 remap `2.25%`): '"}}' (`30975`, 14.2%), '.calculate' (`43965`, 1.0%), '_currency' (`34710`, 1.0%), 'sports' (`83560`, 1.0%), '_velocity' (`39666`, 0.9%)
- **Python Coding** (`5.13%` OOV, oracle cap `5.19`, after top-256 remap `2.45%`): '_lib' (`16142`, 1.0%), ' empowerment' (`73377`, 0.7%), '.assertEqual' (`7874`, 0.6%), 'ynet' (`97988`, 0.6%), ' tm' (`17333`, 0.5%)

### `RedHatAI/Qwen3-8B-speculator.eagle3` (Tokenizer: `Qwen/Qwen3-8B`)
- **`<tool_call>` XML** (`12.93%` OOV, oracle cap `4.21`, after top-256 remap `2.14%`): '<tool_call>' (`151657`, 19.9%), '</tool_call>' (`151658`, 19.9%), '"}}' (`30975`, 8.8%), '_currency' (`34710`, 0.7%), 'sports' (`83560`, 0.6%)
- **MCP JSON-RPC 2.0** (`7.04%` OOV, oracle cap `4.85`, after top-256 remap `1.28%`): 'rpc' (`29414`, 21.8%), '}}}' (`75542`, 12.1%), '"}}' (`30975`, 9.7%), '_currency' (`34710`, 0.7%), 'sports' (`83560`, 0.7%)
- **Native JSON** (`8.21%` OOV, oracle cap `4.78`, after top-256 remap `2.25%`): '"}}' (`30975`, 14.7%), '_currency' (`34710`, 1.1%), 'sports' (`83560`, 1.0%), '_velocity' (`39666`, 0.9%), 'diet' (`93842`, 0.8%)
- **Python Coding** (`5.02%` OOV, oracle cap `5.20`, after top-256 remap `2.38%`): '_lib' (`16142`, 1.1%), ' empowerment' (`73377`, 0.7%), '.assertEqual' (`7874`, 0.6%), 'ynet' (`97988`, 0.6%), ' tm' (`17333`, 0.5%)

### `AngelSlim/Qwen3-1.7B_eagle3` (Tokenizer: `Qwen/Qwen3-1.7B`)
- **`<tool_call>` XML** (`12.39%` OOV, oracle cap `4.26`, after top-256 remap `1.91%`): '<tool_call>' (`151657`, 20.7%), '</tool_call>' (`151658`, 20.7%), '"}}' (`30975`, 9.2%), 'sports' (`83560`, 0.6%), '_velocity' (`39666`, 0.6%)
- **MCP JSON-RPC 2.0** (`6.72%` OOV, oracle cap `4.91`, after top-256 remap `1.14%`): 'rpc' (`29414`, 22.8%), '}}}' (`75542`, 12.6%), '"}}' (`30975`, 10.2%), 'sports' (`83560`, 0.7%), '_velocity' (`39666`, 0.6%)
- **Native JSON** (`7.65%` OOV, oracle cap `4.86`, after top-256 remap `2.00%`): '"}}' (`30975`, 15.7%), 'sports' (`83560`, 1.1%), '_velocity' (`39666`, 1.0%), 'diet' (`93842`, 0.9%), 'useum' (`11509`, 0.9%)
- **Python Coding** (`4.46%` OOV, oracle cap `5.28`, after top-256 remap `2.09%`): '_lib' (`16142`, 1.2%), ' empowerment' (`73377`, 0.8%), 'ynet' (`97988`, 0.7%), ' tm' (`17333`, 0.6%), '.books' (`77592`, 0.6%)

### `AngelSlim/Qwen3-8B_eagle3` (Tokenizer: `Qwen/Qwen3-8B`)
- **`<tool_call>` XML** (`12.39%` OOV, oracle cap `4.26`, after top-256 remap `1.91%`): '<tool_call>' (`151657`, 20.7%), '</tool_call>' (`151658`, 20.7%), '"}}' (`30975`, 9.2%), 'sports' (`83560`, 0.6%), '_velocity' (`39666`, 0.6%)
- **MCP JSON-RPC 2.0** (`6.72%` OOV, oracle cap `4.91`, after top-256 remap `1.14%`): 'rpc' (`29414`, 22.8%), '}}}' (`75542`, 12.6%), '"}}' (`30975`, 10.2%), 'sports' (`83560`, 0.7%), '_velocity' (`39666`, 0.6%)
- **Native JSON** (`7.65%` OOV, oracle cap `4.86`, after top-256 remap `2.00%`): '"}}' (`30975`, 15.7%), 'sports' (`83560`, 1.1%), '_velocity' (`39666`, 1.0%), 'diet' (`93842`, 0.9%), 'useum' (`11509`, 0.9%)
- **Python Coding** (`4.46%` OOV, oracle cap `5.28`, after top-256 remap `2.09%`): '_lib' (`16142`, 1.2%), ' empowerment' (`73377`, 0.8%), 'ynet' (`97988`, 0.7%), ' tm' (`17333`, 0.6%), '.books' (`77592`, 0.6%)

### `AngelSlim/Qwen3-32B_eagle3` (Tokenizer: `Qwen/Qwen3-32B`)
- **`<tool_call>` XML** (`11.89%` OOV, oracle cap `4.33`, after top-256 remap `1.53%`): '<tool_call>' (`151657`, 21.6%), '</tool_call>' (`151658`, 21.6%), '"}}' (`30975`, 9.6%), '.calculate' (`43965`, 0.7%), 'years' (`41720`, 0.7%)
- **MCP JSON-RPC 2.0** (`6.42%` OOV, oracle cap `4.92`, after top-256 remap `0.91%`): 'rpc' (`29414`, 23.9%), '}}}' (`75542`, 13.2%), '"}}' (`30975`, 10.7%), '.calculate' (`43965`, 0.8%), 'years' (`41720`, 0.8%)
- **Native JSON** (`7.12%` OOV, oracle cap `4.94`, after top-256 remap `1.60%`): '"}}' (`30975`, 16.9%), '.calculate' (`43965`, 1.2%), 'years' (`41720`, 1.2%), '_currency' (`34710`, 1.2%), '_velocity' (`39666`, 1.1%)
- **Python Coding** (`5.05%` OOV, oracle cap `5.20`, after top-256 remap `2.46%`): '_lib' (`16142`, 1.0%), 'ynet' (`97988`, 0.6%), ' tm' (`17333`, 0.5%), '.books' (`77592`, 0.5%), '_extension' (`31035`, 0.5%)

### `lmsys/SGLang-EAGLE3-Qwen3-Coder-30B-A3B-Instruct-SpecForge` (Tokenizer: `lmsys/SGLang-EAGLE3-Qwen3-Coder-30B-A3B-Instruct-SpecForge`)
- **`<tool_call>` XML** (`8.99%` OOV, oracle cap `4.60`, after top-256 remap `0.92%`): '<tool_call>' (`151657`, 28.6%), '</tool_call>' (`151658`, 28.6%), 'useum' (`11509`, 0.7%), 'hotel' (`38817`, 0.6%), '_near' (`76340`, 0.6%)
- **MCP JSON-RPC 2.0** (`3.15%` OOV, oracle cap `5.44`, after top-256 remap `0.54%`): '}}}' (`75542`, 26.9%), 'useum' (`11509`, 1.2%), 'hotel' (`38817`, 1.1%), '_near' (`76340`, 1.0%), 'league' (`46731`, 0.8%)
- **Native JSON** (`4.06%` OOV, oracle cap `5.06`, after top-256 remap `0.95%`): 'useum' (`11509`, 1.7%), 'hotel' (`38817`, 1.5%), '_near' (`76340`, 1.3%), 'league' (`46731`, 1.2%), 'court' (`62758`, 1.0%)
- **Python Coding** (`2.06%` OOV, oracle cap `5.62`, after top-256 remap `0.45%`): ' empowerment' (`73377`, 1.7%), 'ynet' (`97988`, 1.6%), '(eq' (`69909`, 1.1%), 'xD' (`15764`, 0.9%), '_emp' (`56766`, 0.9%)

### `RedHatAI/gpt-oss-120b-speculator.eagle3` (Tokenizer: `openai/gpt-oss-120b`)
- **`<tool_call>` XML** (`3.55%` OOV, oracle cap `5.28`, after top-256 remap `0.00%`): '>{"' (`163633`, 67.5%), '_currency' (`77722`, 2.2%), '_velocity' (`96187`, 1.9%), '_cards' (`101651`, 1.2%), '_population' (`197327`, 0.8%)
- **MCP JSON-RPC 2.0** (`3.09%` OOV, oracle cap `5.24`, after top-256 remap `0.00%`): 'rpc' (`64071`, 51.9%), '"}}' (`57612`, 23.1%), '_currency' (`77722`, 1.7%), '_velocity' (`96187`, 1.4%), '_cards' (`101651`, 0.9%)
- **Native JSON** (`2.63%` OOV, oracle cap `5.41`, after top-256 remap `0.00%`): '"}}' (`57612`, 48.0%), '_currency' (`77722`, 3.5%), '_velocity' (`96187`, 3.0%), '_cards' (`101651`, 1.9%), '_population' (`197327`, 1.4%)
- **Python Coding** (`2.21%` OOV, oracle cap `5.59`, after top-256 remap `0.48%`): ' initializes' (`137731`, 1.4%), '.books' (`153663`, 1.1%), '(Exception' (`30178`, 0.9%), 'Px' (`77034`, 0.8%), '_segments' (`142925`, 0.8%)

### `RedHatAI/gpt-oss-20b-speculator.eagle3` (Tokenizer: `openai/gpt-oss-20b`)
- **`<tool_call>` XML** (`3.55%` OOV, oracle cap `5.28`, after top-256 remap `0.00%`): '>{"' (`163633`, 67.5%), '_currency' (`77722`, 2.2%), '_velocity' (`96187`, 1.9%), '_cards' (`101651`, 1.2%), '_population' (`197327`, 0.8%)
- **MCP JSON-RPC 2.0** (`3.09%` OOV, oracle cap `5.24`, after top-256 remap `0.00%`): 'rpc' (`64071`, 51.9%), '"}}' (`57612`, 23.1%), '_currency' (`77722`, 1.7%), '_velocity' (`96187`, 1.4%), '_cards' (`101651`, 0.9%)
- **Native JSON** (`2.63%` OOV, oracle cap `5.41`, after top-256 remap `0.00%`): '"}}' (`57612`, 48.0%), '_currency' (`77722`, 3.5%), '_velocity' (`96187`, 3.0%), '_cards' (`101651`, 1.9%), '_population' (`197327`, 1.4%)
- **Python Coding** (`2.21%` OOV, oracle cap `5.59`, after top-256 remap `0.48%`): ' initializes' (`137731`, 1.4%), '.books' (`153663`, 1.1%), '(Exception' (`30178`, 0.9%), 'Px' (`77034`, 0.8%), '_segments' (`142925`, 0.8%)
