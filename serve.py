"""Serve Qwen4 with the pinned GGUF target and optional MTP head."""

import argparse
import json
import math
from pathlib import Path, PurePosixPath
import subprocess


CATALOG = json.loads(Path(__file__).with_name("variants.json").read_bytes())
WRITEBACK_IMAGE = "qwen4-loop-local:q4-writeback-mtp-59b7165"
REREAD_IMAGE = "qwen4-reread:oneshot-v1"


def runtime_image(mtp_depth, loop_decay):
    if not mtp_depth and loop_decay is None:
        return "qwen4-loop-local:59b7165"
    if mtp_depth and loop_decay is not None:
        return WRITEBACK_IMAGE
    installed = subprocess.run(["docker", "image", "inspect", WRITEBACK_IMAGE],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if installed.returncode == 0:
        return WRITEBACK_IMAGE
    return "qwen4-loop-local:59b7165-mtp-sidecar" if mtp_depth else "qwen4-loop-local:q4-decay-59b7165"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=[*CATALOG["variants"], "reread-q4"])
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--image")
    parser.add_argument("--mtp-depth", type=int, help="Draft depth; default 2 for reread-q4, otherwise 0.")
    parser.add_argument("--trace-reread", action="store_true", help="Log the position and ID of each triggered input.")
    parser.add_argument("--port", type=int, default=8017)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--reasoning-effort", choices=("off", "low", "high", "xhigh"), default="off")
    parser.add_argument("--container", help="Docker name for local log and cache verification.")
    parser.add_argument("--baseline", action="store_true", help="Run the same quantization once for comparison.")
    parser.add_argument("--cold-eval", action="store_true", help="Turn off the host prompt cache and context checkpoints.")
    parser.add_argument("--loop-decay", type=float, help="Mix the second Q4 block update with weight exp(-decay). Build with -WithWriteback.")
    args = parser.parse_args()
    reread = args.variant == "reread-q4"
    variant = CATALOG["variants"]["2x-q4" if reread else args.variant]
    if args.mtp_depth is None:
        args.mtp_depth = 2 if reread else 0
    if reread and args.mtp_depth > 2:
        parser.error("reread-q4 supports at most two draft tokens.")
    if args.trace_reread and (not reread or args.baseline):
        parser.error("--trace-reread requires the reread target.")
    weights = CATALOG["quantization_sources"][variant["quantization_source"]]
    split = weights.get("split")
    model_root = (args.models / weights["directory"]).resolve()
    if split and (args.models / split["backbone"]["name"]).is_file():
        model_root = args.models.resolve()
    use_split = split is not None and (
        (model_root / split["backbone"]["name"]).is_file()
        or not (model_root / weights["files"][0]["name"]).is_file()
    )
    target = split["backbone"] if use_split else weights["files"][0]
    passes = 1 if args.baseline or reread else variant["passes"]
    if args.mtp_depth < 0 or (args.mtp_depth and (passes > 2 or "mtp_sidecar" not in weights)):
        parser.error("Use a nonnegative draft depth. MTP is enabled for single-pass and 2x Q4.")
    if args.loop_decay is not None and (args.variant != "2x-q4" or passes != 2
                                        or not math.isfinite(args.loop_decay) or args.loop_decay < 0):
        parser.error("--loop-decay requires 2x-q4 and a finite nonnegative decay.")
    image = args.image or (REREAD_IMAGE if reread else runtime_image(args.mtp_depth, args.loop_decay))
    decay_env = []
    if args.loop_decay is not None:
        decay_env = ["--env", f"QWEN4_LOOP_DECAY={args.loop_decay!r}"]
    if reread and not args.baseline:
        decay_env.extend(("--env", "QWEN4_REREAD=1"))
    if args.trace_reread:
        decay_env.extend(("--env", "QWEN4_REREAD_TRACE=1"))
    target_files = [target, split["ple"]] if use_split else weights["files"]
    paths = [(model_root / f["name"], f["bytes"]) for f in target_files]
    if args.mtp_depth:
        head = weights["mtp_sidecar"]
        paths.append((model_root / head["name"], head["bytes"]))
    missing = [str(p) for p, size in paths if not p.is_file() or p.stat().st_size != size]
    if missing:
        parser.error(f"Missing checkpoint files: {', '.join(missing)}")
    alias = f"qwen4-loop-{args.variant}" + ("-baseline" if args.baseline else "")
    container = args.container or alias
    model = PurePosixPath("/models") / target["name"]
    command = [
        "docker", "run", "--rm", "--name", container, "--gpus", "all",
        "--publish", f"127.0.0.1:{args.port}:8080",
        "--mount", f"type=bind,source={model_root},target=/models,readonly",
        "--env", f"QWEN4_LOOP_PASSES={passes}", *decay_env, image,
        "--model", str(model), "--alias", alias, "--host", "0.0.0.0", "--port", "8080",
        "--ctx-size", str(args.context), "--parallel", "1", "--n-gpu-layers", "all", "--fit", "off",
        "--lazy-mode", "on", "--reasoning", "off" if args.reasoning_effort == "off" else "on", "--verbosity", "4",
    ]
    if use_split:
        command.extend(("--ple", str(PurePosixPath("/models") / split["ple"]["name"])))
    if args.reasoning_effort != "off":
        command.extend(("--reasoning-effort", args.reasoning_effort))
    if args.mtp_depth:
        command.extend(("--spec-type", "draft-mtp", "--spec-draft-n-max", str(args.mtp_depth),
                        "-md", str(PurePosixPath("/models") / head["name"])))
    else:
        command.extend(("--spec-type", "none"))
    if reread:
        command.extend(("--temp", "0", "--no-context-shift", "--no-cache-prompt"))
    if args.cold_eval or reread:
        command.extend(("--cache-ram", "0", "--ctx-checkpoints", "0"))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
