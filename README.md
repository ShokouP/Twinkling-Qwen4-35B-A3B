# Qwen4 Reread

Qwen4 Reread gives selected tokens a second pass through four middle layers of Qwen4-35B-A3B. Both passes use the same frozen weights. The first pass writes the persistent attention and recurrent state once. The official multi-token prediction (MTP) head proposes up to two tokens, which the modified target verifies.

**Source prerelease.** The real-weight correctness checks and the ten-task DeepSWE v1.1 evaluation are pending. Zero tasks have been scored. Speed and quality are open questions.

## Where the extra computation goes

| Input position | Computation |
| --- | --- |
| Prompt before its final token | One pass through layers 0–39 |
| Final token of the rendered prompt | Layers 0–23, then 20–23 again, mix, then layers 24–39 |
| Generated ordinary token whose decoded bytes include an equals sign or a line feed | Same second pass |
| Other generated token | One pass through layers 0–39 |

Layer numbers start at zero. Layers 20–22 repeat the gated delta computation from the recurrent and convolution states that preceded this token. Layer 23 recomputes the index and attention queries, selects up to 512 four-token pools and includes the visible tail. It reuses the first pass's cached keys, values and index. The second pass discards its state writes. Given first and second block outputs A and B, the target passes A + 0.5 × (B − A) to layer 24 on all four residual streams. The head takes the four final 2048-wide residual streams before their output mix. The token trigger is a fixed heuristic.

## Build and serve

Use Python 3.11+, Git, PowerShell, Docker with NVIDIA GPU support and a GPU compatible with the compiled CUDA architecture. The Dockerfile defaults to SM120. The Q4_K_M target is about 36.0 GB on disk and the MTP head about 1.29 GB. The launcher enables llama.cpp lazy mode. Use a separate clean llama.cpp checkout for this build.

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

The server listens on loopback. Use one text request at a time and greedy decoding (temperature 0). For the same target with speculation off, pass `--mtp-depth 0`. For the unmodified single-pass target with the same head, pass `--baseline`. The catalog pins the weights and SHA-256 digests. [Qwen checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [GGUF target and head](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)

## Evaluation

The published manifest fixes 10 of the 113 DeepSWE v1.1 tasks, their base commits, image tags and task metadata hashes. It reuses a subset selected before evaluation. The protocol calls for one greedy agent trajectory per task at xhigh effort with an 8192-token limit per assistant call. Each task is scored separately in its official verifier environment. Infrastructure errors and completed failures are recorded separately. A result on these 10 tasks describes this subset only. [Task manifest](deepswe10.json) · [DeepSWE revision](https://github.com/datacurve-ai/deep-swe/tree/0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea)

The runtime ships as three ordered patches against the pinned upstream commit. The first two supply the original loop and MTP integration. The third implements selective rereading. Project code and llama.cpp license notices are included. Model weights are downloaded separately under the model's license.
