#!/usr/bin/env python3
"""Phase 15b H1: download the HSSD Habitat dataset (HuggingFace `hssd/hssd-hab`, public, CC BY-NC 4.0) at one pinned
revision, anonymously (Naz 11-10: the repo is not gated, no token needed). Standard library only, host side:

    python3 mapmad/scripts/p15b_hssd_download.py --out /mnt/shared_disk/nazli/datasets/hssd-hab \
        --revision 4369cb9876214c7fbebcf552eb532380e4d287e4 [--workers 8]

- lists every file of the revision (HF tree API, recursive, paginated) -> <out>/_meta/tree.json;
- downloads each file to <out>/<path> through <path>.part (renamed when complete and verified);
- verifies each file: LFS files by their sha256 (the LFS oid), other files by their git blob sha1;
- resumes: a file already present with the right hash is skipped (a wrong one is moved to <out>/_meta/_bad/, never
  deleted);
- `--reverse` walks the list from the end (a second instance can start from the other end; both skip verified files,
  a file both wrote at once fails its hash and is fetched again);
- writes <out>/_meta/sha256.txt (sha256 of every file, sorted by path), <out>/_meta/download.json (revision, counts,
  bytes, time) and exits 0 only when every listed file is present and verified (else 1).
Nothing is written outside <out>.
"""

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

API = "https://huggingface.co/api/datasets/{repo}/tree/{rev}?recursive=true&expand=false"
RESOLVE = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
UA = "mapmad-thesis-downloader/1.0"


def get(url: str, timeout: float = 60.0) -> Tuple[bytes, Dict[str, str]]:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), dict(r.headers)


def next_link(headers: Dict[str, str]) -> Optional[str]:
    """The rel="next" URL of a paginated HF API reply, or None."""
    link = headers.get("Link") or headers.get("link") or ""
    for part in link.split(","):
        if 'rel="next"' in part:
            return part.split(";")[0].strip().strip("<>")
    return None


def list_tree(repo: str, rev: str) -> List[Dict]:
    """Every file entry {path, size, oid, lfs?} of the revision."""
    url: Optional[str] = API.format(repo=repo, rev=rev)
    out: List[Dict] = []
    while url:
        body, headers = get(url)
        out += [x for x in json.loads(body) if x.get("type") == "file"]
        url = next_link(headers)
    return sorted(out, key=lambda x: x["path"])


def blob_sha1(path: Path) -> str:
    h = hashlib.sha1()
    h.update(b"blob %d\0" % path.stat().st_size)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verified(path: Path, entry: Dict) -> bool:
    """The file on disk matches the tree entry (size + LFS sha256 or git blob sha1)."""
    if not path.exists():
        return False
    lfs = entry.get("lfs")
    size = int(lfs["size"]) if lfs else int(entry["size"])
    if path.stat().st_size != size:
        return False
    return sha256(path) == lfs["oid"] if lfs else blob_sha1(path) == entry["oid"]


def fetch(repo: str, rev: str, out: Path, entry: Dict, tries: int = 4) -> Tuple[str, str]:
    """Download one file (skip when verified); -> (path, "skip" | "ok" | "fail: ...")."""
    dst = out / entry["path"]
    if verified(dst, entry):
        return entry["path"], "skip"
    if dst.exists():  # wrong content: moved aside, never deleted
        bad = out / "_meta" / "_bad" / f"{entry['path']}.{int(time.time())}"
        bad.parent.mkdir(parents=True, exist_ok=True)
        os.replace(dst, bad)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    url = RESOLVE.format(repo=repo, rev=rev, path=urllib.parse.quote(entry["path"]))
    err = ""
    for k in range(tries + 4):  # HTTP 429 (rate limit): wait as HF asks (Retry-After), more tries
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(part, dst)
            if verified(dst, entry):
                return entry["path"], "ok"
            err = "hash mismatch"
            bad = out / "_meta" / "_bad" / f"{entry['path']}.{int(time.time())}"
            bad.parent.mkdir(parents=True, exist_ok=True)
            os.replace(dst, bad)
        except urllib.error.HTTPError as e:
            err = str(e)[:120]
            if e.code == 429:  # rate limited: wait as long as HF asks (at least 30 s, growing)
                ra = e.headers.get("Retry-After") if e.headers else None
                time.sleep(max(float(ra) if ra and ra.replace(".", "", 1).isdigit() else 0.0, 30.0 * (k + 1)))
                continue
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            err = str(e)[:120]
        time.sleep(5 * (k + 1))
    return entry["path"], f"fail: {err}"


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default="hssd/hssd-hab")
    p.add_argument("--revision", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args(argv)
    meta = a.out / "_meta"
    meta.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cached = meta / "tree.json"  # the tree of a pinned revision never changes: listed once (fewer API calls)
    tree = json.loads(cached.read_text()) if cached.exists() else list_tree(a.repo, a.revision)
    if not a.reverse:
        (meta / "tree.json").write_text(json.dumps(tree, indent=0) + "\n")
    total = sum(int((e.get("lfs") or e)["size"]) for e in tree)
    print(f"{len(tree)} files, {total / 1e9:.2f} GB at {a.revision}", flush=True)
    done: Dict[str, str] = {}
    with ThreadPoolExecutor(a.workers) as ex:
        order = list(reversed(tree)) if a.reverse else tree
        for i, (path, how) in enumerate(ex.map(lambda e: fetch(a.repo, a.revision, a.out, e), order), 1):
            done[path] = how
            if how.startswith("fail") or i % 500 == 0 or i == len(tree):
                print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(tree)} {path}: {how}", flush=True)
    fails = sorted(p for p, h in done.items() if h.startswith("fail"))
    if not fails and not a.reverse:  # the forward instance writes the list (after its own pass)
        lines = [f"{sha256(a.out / e['path'])}  {e['path']}" for e in tree]
        (meta / "sha256.txt").write_text("\n".join(lines) + "\n")
    (meta / ("download_reverse.json" if a.reverse else "download.json")).write_text(json.dumps({
        "repo": a.repo, "revision": a.revision, "files": len(tree), "bytes": total, "failed": fails,
        "downloaded": sum(1 for h in done.values() if h == "ok"), "skipped": sum(1 for h in done.values() if h == "skip"),
        "seconds": round(time.time() - t0), "anonymous": True, "finished": time.strftime("%Y-%m-%d %H:%M:%S")},
        indent=1) + "\n")
    print(f"done: {len(tree) - len(fails)}/{len(tree)} verified, {len(fails)} failed", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
