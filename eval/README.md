# DeepSWE v1.1 · ten-task local evaluation

This harness runs one mini-swe-agent 2.4.6 trajectory on each of the ten tasks in the [fixed task manifest](../deepswe10.json). The agent sees the official instruction and the task's code in a network-isolated container. The host calls the local model. A fresh verifier container grades the committed Git diff with the upstream test script. The following commands run from the release root.

## Prepare the task images

Use Python 3.11 or newer, Git and Docker with Linux/amd64 image support. Install the pinned evaluator packages into your chosen Python environment, then check out the official dataset revision.

```sh
python -m pip install -r eval/requirements.txt
git clone https://github.com/datacurve-ai/deep-swe .deepswe/deep-swe
git -C .deepswe/deep-swe checkout --detach 0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea
python eval/deepswe_reread.py --prepare-images --pull
python eval/deepswe_reread.py
```

The preparation command downloads the ten base images by immutable registry digest, checks their Linux/amd64 platform and official tags, and builds the verifier for each task using the exact `tests/` tree from Git. Passing the Git archive to Docker preserves LF scripts on Windows. Verifier Dockerfile steps use Docker's `--network=none`. Registry access can be needed for pulling base images or resolving builder metadata. If the matching base images are already installed under their official tags, omit `--pull`. Each build writes its image identifiers, Git revision and tests tree hash to `.deepswe/receipts/<task>/verified.json`. [Upstream task format and provenance](https://github.com/datacurve-ai/deep-swe/tree/0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea) · [Linux/amd64 registry image lock](task-images.json)

The last command checks task metadata hashes, prompt availability and all ten solver/verifier image pairs locally. It does not start containers or contact a model server. To use an existing pinned checkout and known local image receipts, pass `--tasks PATH/TO/deep-swe/tasks --receipts PATH/TO/receipts`. Existing receipts must identify the task, solver image ID, verifier tag and verifier image ID. When provenance fields are present, the harness also checks them against the release. Use only receipts you generated or independently checked.

## Evaluate and resume

After building the inference runtime and downloading the GGUF weights as described in the [release instructions](../README.md), start the server and run the harness from a second shell.

```sh
python serve.py reread-q4 --models ./models --port 8056 --context 36864 --reasoning-effort xhigh --mtp-depth 2 --cold-eval
python eval/deepswe_reread.py --run --api-base http://127.0.0.1:8056/v1 --output ../deepswe-reread-greedy
```

Use a fresh output directory for every model build, cache policy, context size or server configuration. This harness queries the local model list, sends greedy requests with thinking enabled at `xhigh`, seed 42 and a limit of 8,192 generated tokens per assistant call. The cap applies to each agent step. Task wall-time, CPU and memory limits come from `task.toml`. Docker storage limits depend on the host's storage driver. Equal decoding settings and equal context limits are required for an architecture comparison. `--sampling legacy` reproduces the older temperature-1 sampling parameters and changes the protocol.

Repeat the same command to resume. Completed scores are reused. After solving, the harness saves the committed diff and its SHA-256 before launching the verifier. A verifier failure can therefore be retried without a second model trajectory. A solver interruption before that checkpoint starts a new attempt and leaves the previous attempt directory intact. To retry a single task from the locked list, add `--task abs-stepped-slices`. Once retries finish, rerun without `--task` to refresh the ten-task summary.

The summary records graded passes, graded failures and infrastructure errors separately. A full pass rate is available when all ten tasks have a valid binary reward. Token totals cover responses for which the model server returned usage information. Each run stores patches, transcripts and diagnostic logs in the specified output directory. For a public score report, use the per-task outcomes and aggregate summary. This Docker harness uses the upstream tasks and verifiers; the project's official leaderboard uses Pier on Modal. [DeepSWE methodology](https://github.com/datacurve-ai/deep-swe/blob/0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea/README.md)
