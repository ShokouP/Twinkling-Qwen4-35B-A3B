"""Run an isolated DeepSWE v1.1 evaluation against an already running local model.

By default only preflight checks are performed. Pass --run --output DIR to evaluate.
A verifier retry reuses the saved committed patch. A solver retry starts in a fresh image.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import tomllib
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener
import uuid

HERE = Path(__file__).resolve().parent
RELEASE = "0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea"
MINI = "2.4.6"


def read_json(path):
    return json.loads(path.read_bytes())


def save(path, data):
    # Unique sibling + replace keeps an interrupted write out of subsequent runs.
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def command(args, **kwargs):
    return subprocess.run(args, check=True, stdout=subprocess.PIPE, timeout=kwargs.pop("timeout", 45),
                          stderr=subprocess.PIPE, **kwargs).stdout


def git(repo, *args):
    return command(["git", "-C", str(repo), *args]).decode().strip()


def digest(b):
    return hashlib.sha256(b).hexdigest()


def local_image(tag):
    identity = command(["docker", "image", "inspect", "--format", "{{.Id}}", tag]).decode().strip()
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", identity):
        raise ValueError(f"Unexpected image ID for {tag}")
    return identity


def select_tasks(args):
    root = args.tasks.resolve()
    repo = root.parent
    if git(repo, "rev-parse", "HEAD") != RELEASE:
        raise ValueError(f"Expected DeepSWE v1.1 checkout at {RELEASE}")
    published = git(repo, "ls-tree", "-d", "--name-only", "HEAD:tasks").splitlines()
    manifest = read_json(args.manifest)
    if manifest["revision"] != RELEASE or len(published) != manifest["n_all"]:
        raise ValueError("Official Git tree disagrees with the task manifest")
    known = {x["id"]: x for x in manifest["tasks"]}
    if len(known) != 10 or len(manifest["tasks"]) != 10 or set(known) - set(published):
        raise ValueError("Expected the ten distinct preselected official tasks")
    ids = args.task or list(known)
    if len(set(ids)) != len(ids) or set(ids) - set(known):
        raise ValueError("Only IDs in the locked ten-task manifest are eligible; repeats are invalid")
    return root, known, ids


def prepare_verifier(root, task_id, tag, receipts, pinned_ref, pull):
    """Build the official verifier from its Git objects, preserving Unix permissions and LF."""
    if pull:
        subprocess.run(["docker", "pull", "--platform=linux/amd64", pinned_ref], check=True, timeout=3600)
        # Only give the digest its official tag when that tag is absent. Existing tags must match.
        probe = subprocess.run(["docker", "image", "inspect", tag], capture_output=True, timeout=30)
        if probe.returncode:
            command(["docker", "tag", pinned_ref, tag])
    agent_id = check_agent_image(tag, pinned_ref)
    verifier_tag = f"qwen4-reread-verifier:{task_id}"
    tree = f"{RELEASE}:tasks/{task_id}/tests"
    dockerfile = git(root.parent, "show", tree + "/Dockerfile")
    if re.findall(r"(?im)^FROM\s+(\S+)\s*$", dockerfile) != [tag]:
        raise ValueError(f"Unexpected verifier base image for {task_id}")
    context = command(["git", "-C", str(root.parent), "archive", "--format=tar", tree])
    subprocess.run(["docker", "build", "--platform=linux/amd64", "--pull=false", "--network=none",
                    "-t", verifier_tag, "-"], input=context, check=True, timeout=1850)
    receipt = receipts / task_id / "verified.json"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    save(receipt, dict(ok=True, id=task_id, task_image=agent_id, verifier_tag=verifier_tag,
                       verifier_image=local_image(verifier_tag), revision=RELEASE,
                       tests_tree=git(root.parent, "rev-parse", tree), registry_ref=pinned_ref))


def check_agent_image(tag, pinned_ref):
    header = json.loads(command(["docker", "image", "inspect", tag]))[0]
    if (header["Os"], header["Architecture"]) != ("linux", "amd64") or pinned_ref not in (header["RepoDigests"] or []):
        raise ValueError(f"Task image digest or platform differs from the linux/amd64 release lock: {tag}")
    return header["Id"]


def inspect_task(root, task_id, known, receipts, image_lock, prepare=False, pull=False):
    folder = root / task_id
    # Git on Windows can check out tracked task documents as CRLF.
    raw = (folder / "task.toml").read_bytes().replace(b"\r\n", b"\n")
    doc = tomllib.loads(raw.decode("utf-8"))
    meta, env, verifier = doc["metadata"], doc["environment"], doc["verifier"]
    if (meta["task_id"] != task_id or verifier["environment_mode"] != "separate"
            or verifier["network_mode"] != "no-network" or doc["agent"]["network_mode"] != "no-network"
            or env["gpus"] != 0):
        raise ValueError(f"Unsupported task contract for {task_id}")
    if git(root.parent, "status", "--porcelain", "--", f"tasks/{task_id}"):
        raise ValueError(f"Local task differs from pinned Git tree: {task_id}")
    if (digest(raw), env["docker_image"], meta["base_commit_hash"]) != (
            known[task_id]["task_toml_sha256"], known[task_id]["image"], known[task_id]["base"]):
        raise ValueError(f"Manifest mismatch for {task_id}")
    brief = (folder / "instruction.md").read_text(encoding="utf-8").encode("utf-8")
    ref = image_lock[task_id]
    if prepare:
        prepare_verifier(root, task_id, env["docker_image"], receipts, ref, pull)
    agent = check_agent_image(env["docker_image"], ref)
    receipt = receipts / task_id / "verified.json"
    rec = read_json(receipt)
    verifier_tag = rec["verifier_tag"]
    if verifier_tag not in {f"qwen4-reread-verifier:{task_id}", f"qwen4-capability:deep-{task_id}"}:
        raise ValueError(f"Unexpected local verifier tag for {task_id}")
    judge = local_image(verifier_tag)
    if (rec.get("ok"), rec["id"], rec["task_image"], rec["verifier_image"], rec["verifier_tag"]) != (
            True, task_id, agent, judge, verifier_tag):
        raise ValueError(f"Verifier image receipt does not match Docker for {task_id}")
    tests_tree = git(root.parent, "rev-parse", f"{RELEASE}:tasks/{task_id}/tests")
    if any(k in rec and rec[k] != v for k, v in {
        "revision": RELEASE, "tests_tree": tests_tree, "registry_ref": ref
    }.items()):
        raise ValueError(f"Verifier receipt provenance mismatch for {task_id}")
    return dict(id=task_id, base=meta["base_commit_hash"], image=agent, verifier_image=judge,
                tests_tree=tests_tree, registry_ref=ref,
                verifier_tag=verifier_tag, prompt_sha256=digest(brief), task_sha256=digest(raw),
                agent_cpus=env["cpus"], agent_memory_mb=env["memory_mb"],
                verifier_cpus=verifier["environment"]["cpus"],
                verifier_memory_mb=verifier["environment"]["memory_mb"],
                agent_timeout=int(doc["agent"]["timeout_sec"]), verifier_timeout=int(verifier["timeout_sec"]))


def agent_packages():
    if importlib.metadata.version("mini-swe-agent") != MINI:
        raise ValueError(f"Install mini-swe-agent=={MINI} in the current Python environment")
    from minisweagent.models.litellm_model import LitellmModel  # confirm the actual provider import
    from minisweagent.environments.docker import DockerEnvironment
    from minisweagent.agents.default import DefaultAgent
    return LitellmModel, DockerEnvironment, DefaultAgent


def options(sampling):
    return dict(temperature=0.0 if sampling == "greedy" else 1.0, top_p=.95, seed=42, max_tokens=8192,
                timeout=900, reasoning_effort="xhigh", extra_body={
                    "top_k": 20, "min_p": 0, "chat_template_kwargs": {"reasoning_effort": "xhigh", "enable_thinking": True}})


def resolve_model(url, requested):
    opener = build_opener(ProxyHandler({}))
    with opener.open(url + "/models", timeout=10) as response:
        names = [item["id"] for item in json.load(response)["data"]]
    if requested in names:
        return requested
    if not requested and len(names) == 1:
        return names[0]
    raise ValueError(f"Specify an advertised --model, available: {names}")


def solve(task, brief, stage, name, base_url, sampling, classes):
    import yaml
    from importlib import resources
    model_class, env_class, agent_class = classes
    cfg = yaml.safe_load(resources.files("minisweagent").joinpath("config/mini.yaml").read_text(encoding="utf-8"))
    cfg["model"].pop("model_class", None)
    cfg["model"].update(model_name="openai/" + name, cost_tracking="ignore_errors")
    cfg["model"]["model_kwargs"].update(api_base=base_url, api_key="local-only", **options(sampling))
    cfg["agent"].update(output_path=stage/"trajectory.json", step_limit=0, cost_limit=0,
                        wall_time_limit_seconds=task["agent_timeout"])
    model = model_class(**cfg["model"])
    env = env_class(image=task["image"], executable="docker", cwd="/app", env={}, forward_env=[],
                    run_args=["--rm", "--pull=never", "--network=none", "--cpus", str(task["agent_cpus"]),
                              "--memory", f"{task['agent_memory_mb']}m"],
                    timeout=180, container_timeout=str(task["agent_timeout"] + 900))
    start = time.monotonic()
    try:
        git_exec = ["docker", "exec", "-w", "/app", env.container_id, "git", "-c", "safe.directory=/app"]
        if command(git_exec + ["rev-parse", "HEAD"]).decode().strip() != task["base"]:
            raise ValueError("Agent image at wrong base commit")
        agent = agent_class(model, env, **cfg["agent"])
        try:
            status = agent.run(brief)["exit_status"]
        except Exception as exc:
            if type(exc).__name__ != "ContextWindowExceededError":
                raise
            status = "ContextWindowExceededError"
        # Task-supplied git collect contract. Uncommitted work is not part of v1.1.
        patch = command(git_exec + ["diff", "--binary", task["base"], "HEAD"], timeout=300)
        (stage/"model.patch").write_bytes(patch)
        responses = [m.get("extra", {}).get("response") for m in agent.messages]
        usage = [r["usage"] for r in responses if isinstance(r, dict) and isinstance(r.get("usage"), dict)]
        return dict(exit_status=status, calls=agent.n_calls, seconds=round(time.monotonic()-start, 3),
                    reported_calls=len(usage), completion_tokens=sum(u.get("completion_tokens", 0) or 0 for u in usage),
                    prompt_tokens=sum(u.get("prompt_tokens", 0) or 0 for u in usage),
                    patch_sha256=digest(patch), patch_bytes=len(patch))
    finally:
        cid, env.container_id = env.container_id, None
        subprocess.run(["docker", "rm", "-f", cid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)


def grade(task, saved_patch, stage):
    inp, out = stage/"artifacts", stage/"verifier"
    inp.mkdir()
    out.mkdir()
    (inp/"model.patch").write_bytes(saved_patch.read_bytes())
    name = "deepswe-grade-" + uuid.uuid4().hex
    cmd = ["docker", "run", "--rm", "--pull=never", "--network=none", "--name", name,
           "--cpus", str(task["verifier_cpus"]), "--memory", f"{task['verifier_memory_mb']}m",
           "--mount", f"type=bind,source={inp},target=/logs/artifacts,readonly",
           "--mount", f"type=bind,source={out},target=/logs/verifier",
           task["verifier_image"], "bash", "/tests/test.sh"]
    try:
        with (stage/"verifier-output.log").open("wb") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=task["verifier_timeout"] + 50).returncode
    finally:
        subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)
    if rc != 0 or not (out/"reward.json").is_file():
        raise RuntimeError(f"Verifier did not finish normally (exit {rc}); see {out}")
    scores = read_json(out/"reward.json")
    if scores.get("reward") not in (0, 1):
        raise ValueError(f"No valid binary verifier reward: {out}")
    return scores


class StageFailure(Exception):
    def __init__(self, phase, exc):
        self.phase = phase
        super().__init__(f"{type(exc).__name__}: {exc}")


def run_task(task, root, result_dir, model, url, sampling, classes):
    from filelock import FileLock
    folder = result_dir/task["id"]
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder/"run.lock"), timeout=0):
        contract = dict(version=1, release=RELEASE, agent=f"mini-swe-agent {MINI}", model=model,
                        endpoint=url, sampling=sampling, options=options(sampling), task=task)
        cp = folder/"contract.json"
        if cp.exists() and read_json(cp) != contract:
            raise ValueError(f"Changed run configuration, choose a different --output ({folder})")
        if not cp.exists():
            save(cp, contract)
        if (folder/"result.json").exists():
            return read_json(folder/"result.json")
        stage = folder/("attempt-" + uuid.uuid4().hex[:12])
        stage.mkdir()
        phase = "agent"
        try:
            checkpoint = folder/"solver.json"
            if not checkpoint.exists():
                agent = solve(task, (root/task["id"]/"instruction.md").read_text(encoding="utf-8"),
                              stage, model, url, sampling, classes)
                save(checkpoint, {"stage": stage.name, **agent})
            agent = read_json(checkpoint)
            patch = folder/agent["stage"]/"model.patch"
            if digest(patch.read_bytes()) != agent["patch_sha256"]:
                raise ValueError("Saved committed patch does not match solver checkpoint")
            phase = "verifier"
            scores = grade(task, patch, stage)
            result = dict(task=task["id"], status="scored", official=scores, solver=agent, verifier_attempt=stage.name)
            save(folder/"result.json", result)
            return result
        except Exception as exc:
            save(stage/"error.json", dict(phase=phase, error=type(exc).__name__, message=str(exc)[:800]))
            raise StageFailure(phase, exc) from exc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="evaluate; default is image/dependency preflight only")
    mode.add_argument("--prepare-images", action="store_true", help="build the separate verifiers from the official Git tree")
    p.add_argument("--pull", action="store_true", help="pull locked base images before verifier builds")
    p.add_argument("--tasks", type=Path, default=Path(".deepswe/deep-swe/tasks"))
    p.add_argument("--manifest", type=Path, default=HERE.parent/"deepswe10.json")
    p.add_argument("--receipts", type=Path, default=Path(".deepswe/receipts"))
    p.add_argument("--task", action="append", help="retry a specific ID from the locked ten, repeatable")
    p.add_argument("--api-base", default="http://127.0.0.1:8056/v1")
    p.add_argument("--model", help="defaults to the sole model advertised by the server")
    p.add_argument("--sampling", choices=["greedy", "legacy"], default="greedy")
    p.add_argument("--output", type=Path, help="unique persistent directory for this model/build and sampling mode")
    a = p.parse_args()
    u = urlsplit(a.api_base)
    if u.scheme != "http" or u.hostname not in {"127.0.0.1", "localhost", "::1"} or u.username or u.password or u.path.rstrip("/") != "/v1" or u.query or u.fragment:
        p.error("--api-base must be a loopback HTTP /v1 endpoint")
    if a.run and not a.output:
        p.error("--run requires --output")
    if a.pull and not a.prepare_images:
        p.error("--pull requires --prepare-images")
    with tempfile.TemporaryDirectory(prefix="deepswe-mini-") as clean_config:
        os.environ.update(MSWEA_GLOBAL_CONFIG_DIR=clean_config, MSWEA_SILENT_STARTUP="1",
                          LITELLM_LOCAL_MODEL_COST_MAP="True", PYTHON_DOTENV_DISABLED="1")
        classes = None if a.prepare_images else agent_packages()
        root, known, ids = select_tasks(a)
        lock = read_json(HERE/"task-images.json")
        if set(lock) != set(known):
            p.error("Manifest and image lock must describe the same ten tasks")
        model = resolve_model(a.api_base.rstrip("/"), a.model) if a.run else None
        result_dir = a.output.resolve() if a.output else None
        rows = []
        for task_id in ids:
            phase = "preflight"
            try:
                task = inspect_task(root, task_id, known, a.receipts, lock, a.prepare_images, a.pull)
                if a.run:
                    phase = "execution"
                    row = run_task(task, root, result_dir, model, a.api_base.rstrip("/"), a.sampling, classes)
                    reward = row["official"]["reward"]
                    row = dict(task=task_id, status="scored", outcome="pass" if reward else "fail", reward=reward)
                else:
                    row = dict(task=task_id, status="ready",
                               image=task["image"], verifier_image=task["verifier_image"])
            except Exception as exc:
                row = dict(task=task_id, status="infrastructure_error", phase=getattr(exc, "phase", phase),
                           error=type(exc).__name__, message=str(exc)[:800])
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        scored = [r for r in rows if r["status"] == "scored"]
        errors = sum(r["status"] == "infrastructure_error" for r in rows)
        passed = sum(r["reward"] for r in scored)
        summary = dict(locked=10, selected=len(ids), scored=len(scored), passed=passed, failed=len(scored)-passed,
                       passed_per_scored=passed/len(scored) if scored else None,
                       completed_subset_rate=passed/len(ids) if len(scored) == len(ids) else None,
                       infrastructure_errors=errors, release=RELEASE, mode=a.sampling, rows=rows)
        if a.run:
            result_dir.mkdir(parents=True, exist_ok=True)
            # Per-task files are authoritative if several disjoint selections share a directory.
            selection = digest("\n".join(ids).encode())[:12]
            save(result_dir/f"summary-{selection}.json", summary)
        print(f"locked=10 selected={len(ids)} scored={len(scored)} passed={passed} failed={len(scored)-passed} infra_errors={errors}")
        return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
