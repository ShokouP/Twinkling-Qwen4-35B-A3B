# Twinkling · Qwen4-35B-A3B

**Twinkling project author** · Yian Wang (Guangzhou University)

A training-free llama.cpp experiment for **Qwen4-35B-A3B**. On the final prompt token and on generated tokens containing `=` or a newline, the model runs layers 20–23 twice. The extra pass reuses the first pass’s cache. The official **MTP** head drafts up to two tokens for greedy speculative decoding.

论文中文题名：《Twinkling 为选定的 token 重算四层，历史状态只写一次》。

只给少数 token 多算四层。Qwen4 在提示词末尾，以及生成等号或换行时，再过一次中间四层。两遍共用一套权重，缓存只写一次。这个实验关心两件事：写代码能否多解出题，每个输出 token 要多花多少时间。

[Twinkling Runs Four Layers Twice for Selected Tokens and Writes History Once (PDF)](paper/twinkling.pdf) · [LaTeX source](paper/twinkling.tex) · [中文设计思路](DESIGN.md) · [Hugging Face weights](https://huggingface.co/Shokou1/Twinkling-Qwen4-35B-A3B) · [Build and run locally](#build-and-serve) · [How rereading works](#where-the-extra-computation-goes) · [DeepSWE evaluation](#evaluation)

**Research preview.** The split-weight audit matched all 882 tensors. In the first real-weight probe, grouped and serial evaluation agreed on 8 of 9 greedy choices with the gate disabled. The verifier schedule was revised after that probe. Greedy equivalence of the revision, end-to-end speed and task quality are under evaluation. DeepSWE v1.1 has 0 of 10 tasks scored.

## Why the model rereads

When generating `x =`, the next token starts the value being assigned. A newline can mark the start of the next statement. Twinkling uses these boundaries as a fixed guess about where an extra pass might help. Repeating three recurrent layers followed by one sparse attention layer lets the model process the token again and query different history. The two passes share all weights. The second pass discards its cache writes so that one token advances persistent history once. The current verifier executes each generated target position as a one-row microbatch to match greedy decoding. This choice limits parallelism and requires separate timing. Whether the extra work buys more solved tasks is an empirical question. [Design rationale in Chinese](DESIGN.md)

## Where the extra computation goes

| Input position | Computation |
| --- | --- |
| Prompt before its final token | One pass through layers 0–39 |
| Final token of the rendered prompt | Layers 0–23, then 20–23 again, mix, then layers 24–39 |
| Generated ordinary token whose decoded bytes include an equals sign or a line feed | Same second pass |
| Other generated token | One pass through layers 0–39 |

Layer numbers start at zero. Layers 20–22 repeat the gated delta computation from the recurrent and convolution states that preceded this token. Layer 23 recomputes the index and attention queries, selects up to 512 four-token pools and includes the visible tail. It reuses the first pass's cached keys, values and index. The second pass discards its state writes. Given first and second block outputs A and B, the target passes A + 0.5 × (B − A) to layer 24 on all four residual streams. The head takes the four final 2048-wide residual streams before their output mix. The token trigger is a fixed heuristic.

## Build and serve

Use Python 3.11+, Git, PowerShell, Docker with NVIDIA GPU support and a GPU compatible with the compiled CUDA architecture. The Dockerfile defaults to SM120. The Q4_K_M backbone is 21.93 GB and its required n-gram table is 14.08 GB. The MTP head adds 1.29 GB. The downloader retrieves the backbone and table separately. The launcher passes the table to llama.cpp with `--ple`. [Tensor-by-tensor verification](split-verification.json) The launcher enables llama.cpp lazy mode. Use a separate clean llama.cpp checkout for this build.

```powershell
git init llama.cpp
git -C llama.cpp fetch --depth 1 https://github.com/ggml-org/llama.cpp.git 59b716523f1ba73be12a9f0f51eb4c072b7fa523
git -C llama.cpp checkout --detach FETCH_HEAD
.\build.ps1 -Source ./llama.cpp -WithReread
python -m pip install huggingface_hub
python download_weights.py q4 --models ./models
python download_weights.py q4 --mtp-only --models ./models
python serve.py reread-q4 --models ./models --port 8056 --context 36864 --reasoning-effort xhigh
```

The server listens on loopback. Use one text request at a time and greedy decoding (temperature 0). For the same target with speculation off, pass `--mtp-depth 0`. For the unmodified single-pass target with the same head, pass `--baseline`. The catalog pins the weights and SHA-256 digests. [Qwen checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [GGUF target and head](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF-old)

## Evaluation

[Run the ten-task evaluation locally](eval/README.md)

The published manifest fixes 10 of the 113 DeepSWE v1.1 tasks, their base commits, image tags and task metadata hashes. It reuses a subset selected before evaluation. The protocol calls for one greedy agent trajectory per task at xhigh effort with an 8192-token limit per assistant call. Each task is scored separately in its official verifier environment. Infrastructure errors and completed failures are recorded separately. A result on these 10 tasks describes this subset only. [Task manifest](deepswe10.json) · [DeepSWE revision](https://github.com/datacurve-ai/deep-swe/tree/0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea)

The runtime ships as three ordered patches against the pinned upstream commit. The first two supply the original loop and MTP integration. The third implements selective rereading. Project code and llama.cpp license notices are included. Model weights are downloaded separately under the model's license.
