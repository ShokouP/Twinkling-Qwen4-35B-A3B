"""Fetch and SHA-256 check each pinned GGUF without duplicating model weights."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
from time import monotonic, sleep
from urllib.request import Request, urlopen

from huggingface_hub import hf_hub_download, hf_hub_url

from serve import CATALOG


def save_ranges(path, ranges):
    updated = path.with_suffix(path.suffix + ".tmp")
    updated.write_text(json.dumps(sorted(ranges)), encoding="utf-8")
    updated.replace(path)


def ranged_download(url, path, size, workers, recover_unrecorded):
    """Resume verified HTTP ranges when the Xet transfer endpoint is slow."""
    if path.is_file() and path.stat().st_size == size:
        return path
    part = path.with_suffix(".ranged.partial")
    index = path.with_suffix(".ranged.json")
    recovery_index = path.with_suffix(".ranged.recovered.json")
    chunk_size = 16 * 1024 ** 2
    chunks = (size + chunk_size - 1) // chunk_size
    path.parent.mkdir(parents=True, exist_ok=True)
    if not part.exists():
        if index.exists():
            raise ValueError(f"Missing partial model for saved ranges: {part}")
        with part.open("xb") as out:
            out.truncate(size)
    if part.stat().st_size != size:
        raise ValueError(f"Partial model size changed: {part}")
    complete = set(json.loads(index.read_bytes())) if index.exists() else set()
    if not complete.issubset(range(chunks)):
        raise ValueError(f"Invalid saved range list: {index}")
    if recover_unrecorded:
        recoverable = set()
        with part.open("rb") as data:
            for chunk in set(range(chunks)) - complete:
                # This file was zero-extended and the previous downloader wrote each pinned range
                # from its start in order. A nonzero final byte identifies a range worth retaining.
                data.seek(min(size, (chunk + 1) * chunk_size) - 1)
                if data.read(1) not in (b"", b"\0"):
                    recoverable.add(chunk)
        complete.update(recoverable)
        earlier = set(json.loads(recovery_index.read_bytes())) if recovery_index.exists() else set()
        save_ranges(recovery_index, earlier | recoverable)
        save_ranges(index, complete)
        print(f"{path.name}: retained {len(recoverable)} unrecorded ranges pending whole-file SHA-256", flush=True)

    def transfer(chunk):
        start = chunk * chunk_size
        end = min(size, start + chunk_size) - 1
        req = Request(url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(4):
            try:
                with urlopen(req, timeout=60) as response, part.open("r+b") as out:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise OSError("The server did not return the requested byte range")
                    out.seek(start)
                    remaining = end - start + 1
                    while remaining:
                        data = response.read(min(remaining, 256 * 1024))
                        if not data:
                            raise OSError("Short byte range from the server")
                        out.write(data)
                        remaining -= len(data)
                    out.flush()
                    os.fsync(out.fileno())
                return chunk
            except OSError:
                if attempt == 3:
                    raise
                sleep(2 ** attempt)

    clock = monotonic()
    failed = []
    failures_in_a_row = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(transfer, i): i for i in range(chunks) if i not in complete}
        for future in as_completed(pending):
            try:
                finished = future.result()
            except OSError as exc:
                failed.append(pending[future])
                failures_in_a_row += 1
                print(f"{path.name}: range {pending[future]} failed ({type(exc).__name__})", flush=True)
                if failures_in_a_row >= workers:
                    for other in pending:
                        other.cancel()
                    break
                continue
            complete.add(finished)
            failures_in_a_row = 0
            save_ranges(index, complete)
            if len(complete) == 1 or len(complete) % 8 == 0 or len(complete) == chunks:
                print(f"{path.name}: {len(complete)}/{chunks} ranges in {monotonic() - clock:.0f}s", flush=True)
    if len(complete) != chunks:
        raise OSError(f"Transfer incomplete: {len(complete)}/{chunks} ranges saved; {len(failed)} reported failures")
    return part


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quant", nargs="+", choices=CATALOG["quantization_sources"])
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--http-ranges", action="store_true")
    parser.add_argument("--combined", action="store_true", help="Fetch the original, combined GGUF instead of the split backbone and PLE weights.")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--shard", type=int, help="Fetch one numbered shard (starting at 1).")
    parser.add_argument("--mtp-only", action="store_true", help="Fetch just the matching ggml-org Q4 MTP head.")
    parser.add_argument("--recover-unrecorded", action="store_true",
                        help="Reuse candidate ranges from a stopped earlier transfer of the same pinned file.")
    args = parser.parse_args()
    if args.mtp_only and (args.quant != ["q4"] or args.shard is not None):
        parser.error("--mtp-only requires q4 with no shard selector.")
    if args.workers < 1 or args.recover_unrecorded and not args.http_ranges:
        parser.error("Use a positive worker count, and use --recover-unrecorded only with --http-ranges.")
    if args.shard is not None:
        if len(args.quant) != 1 or not 1 <= args.shard <= len(CATALOG["quantization_sources"][args.quant[0]]["files"]):
            parser.error("Select one quantization and a valid shard number.")
    for quant in dict.fromkeys(args.quant):
        source = CATALOG["quantization_sources"][quant]
        files = source["files"] if args.shard is None else [source["files"][args.shard - 1]]
        if source.get("split") and not args.combined:
            if args.shard is not None:
                parser.error("--shard is for numbered GGUF shards. Omit it for the backbone and PLE pack.")
            files = [source["split"]["backbone"], source["split"]["ple"]]
        if args.mtp_only:
            files = [source["mtp_sidecar"]]
        for file in files:
            repo = file.get("repo", source["repo"])
            revision = file.get("revision", source["revision"])
            print(f"Fetching {repo} {file['name']} ({file['bytes']} bytes)", flush=True)
            root = args.models / source["directory"]
            target = root / file["name"]
            if args.http_ranges:
                url = hf_hub_url(repo, file["name"], revision=revision)
                path = ranged_download(url, target, file["bytes"], args.workers, args.recover_unrecorded)
            else:
                path = Path(hf_hub_download(repo, file["name"], revision=revision, local_dir=root))
            with path.open("rb") as data:
                digest = hashlib.file_digest(data, "sha256").hexdigest()
            recovery_index = target.with_suffix(".ranged.recovered.json")
            if digest != file["sha256"] or path.stat().st_size != file["bytes"]:
                if path != target and recovery_index.exists():
                    index = target.with_suffix(".ranged.json")
                    saved = set(json.loads(index.read_bytes()))
                    recovered = set(json.loads(recovery_index.read_bytes()))
                    save_ranges(index, saved - recovered)
                    recovery_index.unlink()
                    raise ValueError(f"Hash mismatch: retry the unrecorded ranges without --recover-unrecorded: {target}")
                raise ValueError(f"Checkpoint checksum or size mismatch: {path}")
            if path != target:
                path.replace(target)
                target.with_suffix(".ranged.json").unlink()
                recovery_index.unlink(missing_ok=True)
            print(f"Verified {target}", flush=True)


if __name__ == "__main__":
    main()
