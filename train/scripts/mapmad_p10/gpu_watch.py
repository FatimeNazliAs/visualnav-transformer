#!/usr/bin/env python3
"""Phase 10 GPU watcher (v2 plan §8 GPU rule, Phase 10 block item 9). Host side, standard library only, never
touches a GPU:

    screen -dmS p10_gpuwatch python3 train/scripts/mapmad_p10/gpu_watch.py /mnt/shared_disk/nazli/nomad_outputs/mapmad/p10_v2_train/driver

Every CHECK_S seconds (default 300) it lists every compute process per GPU (nvidia-smi) and gives each an owner:
- "chain" / "twin": our own Phase 10 processes, marked with MAPMAD_P10_OWNER=chain|twin in their environment
  (docker exec -e ...; /proc/<pid>/environ, readable because every container runs as our uid);
- "other": everything else -- other users' jobs AND Phase 9's processes (they count as busy, block item 9).
Per GPU and per owner it keeps a streak: the number of consecutive checks with no process of anyone else (for
"any": no process at all). A GPU is free for an owner when that streak >= FREE_CHECKS (4 = 20 min, §0.4). Written
atomically to <dir>/gpu_free.json:
    {"time", "check_s", "free_checks", "gpus": {"0": {"procs": [...], "streak": {"any", "chain", "twin"}}},
     "free": {"any": [...], "chain": [...], "twin": [...]}}
Every change of the free sets and every process that appears or ends goes to <dir>/gpu_watch.log (GPU events).
`gpu_watch.py --check <gpu> <owner>`: exit 0 if that GPU holds no process of anyone but the owner right now.
Phase 11 reuses it with MAPMAD_OWNER_ENV=MAPMAD_P11_OWNER (the environment variable that marks our processes; default
MAPMAD_P10_OWNER).
Phase 12 (§8 rule 11, "recently used counts as busy"): with RECENT_S=3600 a GPU is free for an owner only if, on top of
the streak, no process of anyone else has been seen on it during the last RECENT_S seconds (default 0 = off, the
Phase 10/11 behaviour). The last time is kept per GPU in gpu_free.json ("last_foreign").
Phase 15a (Naz's decision 11-10): MAPMAD_GPU_TOLERATE_USERS="ollama" (comma-separated user names) leaves those users'
processes out of the lists, so they never make a GPU busy (default empty = every other process counts). Both the
watcher and the chain (gpu_place.py -> check_now) must run with the same value.
Phase 15b (kickoff §3.2): with MAPMAD_GPU_POLICY=<gpu_policy.yaml> (gpu_policy.py) every setting comes from that one
file (owner variable, check interval, free checks, recent window, tolerated users) and two rules are added:
- a GPU holding a tolerated service and none of our processes is busy at a check while its utilisation is above
  idle_util_pct (the service is working); this resets the streaks but not the 60-min window (that one is for other
  users' jobs);
- a GPU with none of our processes is free only if its free VRAM covers headroom + one pair + a YOLOE server.
gpu_free.json then adds per GPU "util", "free_mib", "tolerated" and "service_busy". Without the variable: unchanged.
"""

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_policy  # noqa: E402

OWNERS = ("any", "chain", "twin")
POLICY = gpu_policy.load()  # Phase 15b: None = the environment settings below (earlier chains)
OWNER_ENV = (POLICY.owner_env if POLICY else os.environ.get("MAPMAD_OWNER_ENV", "MAPMAD_P10_OWNER")).encode()
TOLERATED = set(POLICY.tolerated) if POLICY else {u for u in os.environ.get("MAPMAD_GPU_TOLERATE_USERS", "").split(",")
                                                  if u.strip()}


def owner_of(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            env = f.read().split(b"\0")
    except OSError:
        return "other"
    for item in env:
        if item.startswith(OWNER_ENV + b"="):
            value = item.split(b"=", 1)[1].decode()
            return value if value in ("chain", "twin") else "other"
    return "other"


def gpu_processes() -> Dict[str, List[Dict]]:
    """{gpu index: [{pid, owner, mib, user, cmd}]} for every GPU (tolerated users' processes left out)."""
    return {g: s["procs"] for g, s in gpu_status().items()}


def gpu_status() -> Dict[str, Dict[str, Any]]:
    """{gpu index: {"procs": [...] (not tolerated), "tolerated": [...], "util": %, "free_mib": MiB}} for every GPU."""
    idx, util, free = {}, {}, {}
    for line in subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.free",
                                         "--format=csv,noheader,nounits"], text=True).splitlines():
        i, uuid, u, f = [x.strip() for x in line.split(",")]
        idx[uuid] = i
        util[i] = float(u) if u.replace(".", "", 1).isdigit() else 0.0
        free[i] = float(f) if f.replace(".", "", 1).isdigit() else 0.0
    out: Dict[str, Dict[str, Any]] = {i: {"procs": [], "tolerated": [], "util": util[i], "free_mib": free[i]}
                                      for i in idx.values()}
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
                                    "--format=csv,noheader,nounits"], text=True)
    for line in apps.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        try:
            user = subprocess.check_output(["ps", "-o", "user=", "-p", str(pid)], text=True).strip()
            cmd = subprocess.check_output(["ps", "-o", "args=", "-p", str(pid)], text=True).strip()[:160]
        except subprocess.CalledProcessError:
            user, cmd = "?", "?"
        g = idx.get(parts[1], parts[1])
        out.setdefault(g, {"procs": [], "tolerated": [], "util": 0.0, "free_mib": 0.0})
        out[g]["tolerated" if user in TOLERATED else "procs"].append(
            {"pid": pid, "owner": owner_of(pid), "mib": parts[2], "user": user, "cmd": cmd})
    return out


def policy_busy(st: Dict[str, Any], owner: str) -> str:
    """Phase 15b policy rules for one GPU's status, for `owner`: '' (free by these rules) or why it is busy."""
    if POLICY is None:
        return ""
    own = any(p["owner"] == owner for p in st["procs"])
    if POLICY.service_busy(st["util"], bool(st["tolerated"]), own):
        return f"tolerated service working ({st['util']:.0f} % > {POLICY.idle_util_pct:.0f} %)"
    if not own and st["free_mib"] < POLICY.launch_need_mib(1):
        return f"free VRAM {st['free_mib']:.0f} MiB < {POLICY.launch_need_mib(1)} MiB (headroom + one pair + YOLOE)"
    return ""


def write_atomic(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def check_now(gpu: str, owner: str) -> int:
    """Exit code 0 if GPU `gpu` holds no process right now except the owner's own (launchers re-check right before a
    start, so they never share a GPU between two watcher checks)."""
    st = gpu_status().get(gpu, {"procs": [], "tolerated": [], "util": 0.0, "free_mib": 0.0})
    foreign = [p for p in st["procs"] if p["owner"] != owner]
    if foreign:
        print(f"GPU {gpu} busy: " + "; ".join(f"{p['pid']} {p['owner']} {p['user']} {p['cmd'][:60]}" for p in foreign))
        return 1
    why = policy_busy(st, owner)
    if why:
        print(f"GPU {gpu} busy: {why}")
        return 1
    return 0


def main() -> None:
    if sys.argv[1] == "--check":
        sys.exit(check_now(sys.argv[2], sys.argv[3]))
    folder = sys.argv[1]
    check_s = POLICY.check_s if POLICY else int(os.environ.get("CHECK_S", "300"))
    need = POLICY.free_checks if POLICY else int(os.environ.get("FREE_CHECKS", "4"))
    os.makedirs(folder, exist_ok=True)
    log_path = os.path.join(folder, "gpu_watch.log")

    def say(msg: str) -> None:
        with open(log_path, "a") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")

    recent_s = POLICY.recent_s if POLICY else int(os.environ.get("RECENT_S", "0"))
    if POLICY:
        say(f"policy {os.environ[gpu_policy.ENV]} sha256 {gpu_policy.file_sha256(os.environ[gpu_policy.ENV])}: "
            f"tolerated {sorted(TOLERATED)} (busy while > {POLICY.idle_util_pct:.0f} % util), headroom "
            f"{POLICY.headroom_mib} MiB")
    say(f"watcher start: every {check_s} s, free = {need} consecutive checks"
        + (f" and no other user's process in the last {recent_s} s" if recent_s else "")
        + f"; owners by {OWNER_ENV.decode()}")
    streak: Dict[str, Dict[str, int]] = {}
    last_foreign: Dict[str, Dict[str, float]] = {}  # gpu -> owner -> time a process of someone else was last seen
    last_free, last_pids = None, {}
    last_busy: Dict[str, str] = {}
    while True:
        status = gpu_status()
        procs = {g: st["procs"] for g, st in status.items()}
        now = time.time()
        mem_ok: Dict[str, Dict[str, bool]] = {}
        for g, ps in procs.items():
            s = streak.setdefault(g, {o: 0 for o in OWNERS})
            lf = last_foreign.setdefault(g, {o: 0.0 for o in OWNERS})
            owners = {p["owner"] for p in ps}
            service = {o: policy_busy(status[g], o) for o in OWNERS}  # Phase 15b ('' without a policy)
            mem_ok[g] = {o: not service[o].startswith("free VRAM") for o in OWNERS}
            working = {o: service[o].startswith("tolerated") for o in OWNERS}
            if service.get("chain", "") != last_busy.get(g, ""):
                say(f"GPU {g}: policy -> {service.get('chain') or 'nothing busy by the policy rules'}")
                last_busy[g] = service.get("chain", "")
            s["any"] = 0 if (ps or working["any"]) else s["any"] + 1
            if ps:
                lf["any"] = now
            for o in ("chain", "twin"):
                s[o] = 0 if (owners - {o} or working[o]) else s[o] + 1
                if owners - {o}:
                    lf[o] = now
        free = {o: sorted(g for g, s in streak.items()
                          if s[o] >= need and (not recent_s or now - last_foreign[g][o] >= recent_s)
                          and mem_ok[g][o]) for o in OWNERS}
        pids = {(g, p["pid"]): p for g, ps in procs.items() for p in ps}
        for key in pids.keys() - last_pids.keys():
            p = pids[key]
            say(f"GPU {key[0]}: process {p['pid']} appeared (owner {p['owner']}, user {p['user']}, {p['mib']} MiB): {p['cmd']}")
        for key in last_pids.keys() - pids.keys():
            say(f"GPU {key[0]}: process {key[1]} ended (owner {last_pids[key]['owner']})")
        if free != last_free:
            say(f"free={free} streaks={streak}")
        last_free, last_pids = free, pids
        write_atomic(os.path.join(folder, "gpu_free.json"),
                     json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "check_s": check_s, "free_checks": need,
                                 "gpus": {g: {"procs": procs[g], "streak": streak[g],
                                              "tolerated": status[g]["tolerated"], "util": status[g]["util"],
                                              "free_mib": status[g]["free_mib"],
                                              "last_foreign": {o: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))
                                                               if t else None for o, t in last_foreign[g].items()}}
                                          for g in sorted(procs)},
                                 "free": free}) + "\n")
        time.sleep(check_s)


if __name__ == "__main__":
    main()
