"""Phase 15b driver helpers (train/scripts/mapmad_p10; kickoff §3.1-§3.2, gate row 4): the budget ledger (relaunch
keeps the count; 1.5 x budget + 1 run stops; Phase 15a's D2 replayed from its chain log stops) and the GPU policy
(one file; tolerated idle service; >= 5 GB headroom; pairs that fit; the watcher and the placer read it)."""

import importlib.util
import os
import sys

import pytest

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "..", "..", "scripts", "mapmad_p10")
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
POLICY = os.path.join(REPO, "mapmad", "configs", "p15b_gpu_policy.yaml")


def script(name: str):
    sys.path.insert(0, SCRIPTS)
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPTS, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- budget ledger --------------------------------------------------------------------------------------------------
def test_relaunch_keeps_the_count(tmp_path):
    led = script("budget_ledger")
    f = tmp_path / "budget.json"
    a = led.Ledger(f)
    a.init("E1", 6.0)
    a.add("E1", 100.0, runs=40)
    b = led.Ledger(f)  # a relaunch: a new process reads the same file
    b.init("E1", 6.0)  # idempotent
    b.add("E1", 50.0, runs=20)
    assert led.Ledger(f).total("E1") == pytest.approx(150.0)
    assert sum(e["runs"] for e in led.Ledger(f).entries("E1")) == 60
    with pytest.raises(led.LedgerError):
        b.init("E1", 8.0)  # a changed budget is refused
    with pytest.raises(led.LedgerError):
        b.add("nope", 1.0)


def test_cli_reads_a_decimal_comma(tmp_path):
    """The host shell is tr_TR: awk prints 0,666667 (the 15b DRY lost entries to this)."""
    led = script("budget_ledger")
    f = tmp_path / "budget.json"
    assert led.main([str(f), "init", "E1", "6"]) == 0
    assert led.main([str(f), "add", "E1", "0,5", "--runs", "1"]) == 0
    assert led.Ledger(f).total("E1") == pytest.approx(0.5)


def test_one_run_past_one_and_a_half_budgets_stops(tmp_path):
    led = script("budget_ledger")
    lg = led.Ledger(tmp_path / "budget.json")
    lg.init("D0", 0.5)  # stop line 45 GPU-min
    lg.add("D0", 45.0, runs=4)
    assert not lg.over("D0")  # exactly 1.5 x: not over
    lg.add("D0", 0.5, runs=1)  # + 1 run
    assert lg.over("D0")
    assert led.main([str(tmp_path / "budget.json"), "check", "D0"]) == led.OVER_EXIT


# Phase 15a D2 (C2, budget 8 GPU-h, stop line 12 GPU-h), its GPU sessions in order, from p15a_stop/driver/chain.log:
# each (re)launch restarted the per-invocation guard, so it never fired (summary §7 item 5: ~15 GPU-h).
P15A_D2_SESSIONS = [  # (launch, GPU-minutes, runs, chain.log source)
    (1, 190.0, 360, "11-09 21:26-23:01 c2_p13d_net: used 190 min"),
    (1, 90.0, 0, "11-09 23:01-23:47 c2_p14d_net, 2 GPUs x ~45 min until the withdrawal (ollama)"),
    (2, 8.0, 0, "11-10 06:51-06:55 c2_p14d_net, 2 GPUs x 4 min (relaunched with 1 pair)"),
    (3, 370.0, 297, "11-10 07:01-10:06 c2_p14d_net: used 370 min"),
    (3, 130.0, 120, "11-10 10:06-11:11 c2_p13d_f: used 130 min"),
    (3, 90.0, 96, "11-10 11:11-11:56 c2_p14d_f: used 90 min (3 crashed -> stop)"),
    (4, 10.0, 3, "11-10 12:20-12:25 c2_p14d_f: used 10 min"),
]


def test_p15a_d2_replay_triggers_the_stop(tmp_path):
    led = script("budget_ledger")
    f = tmp_path / "budget.json"
    stopped_at, launch_seen = None, 0
    for i, (launch, gpu_min, runs, src) in enumerate(P15A_D2_SESSIONS):
        lg = led.Ledger(f)  # every launch (and every session) re-reads the file
        if launch != launch_seen:
            lg.init("D2", 8.0)
            launch_seen = launch
        lg.add("D2", gpu_min, runs=runs, note=src)
        if lg.over("D2") and stopped_at is None:
            stopped_at = i
    total = led.Ledger(f).total("D2")
    assert total == pytest.approx(888.0)  # 14.8 GPU-h, as the 15a summary reports (~15)
    # 190 + 90 + 8 + 370 = 658 <= 720 after the 07:01 session; + 130 = 788 > 720 in the 10:06 session (C2's F runs,
    # relaunch 3): the ledger stops there (with 5-min entries: ~30 min into it), long before the 14.8 GPU-h end
    assert stopped_at == 4
    per_launch_max = max(sum(g for la, g, _, _ in P15A_D2_SESSIONS if la == k) for k in (1, 2, 3, 4))
    assert per_launch_max <= 720.0  # what the old per-invocation guard saw: never above the stop line


# --- GPU policy -----------------------------------------------------------------------------------------------------
def test_policy_file_rules():
    gp = script("gpu_policy")
    p = gp.load(POLICY)
    assert p.free_checks == 4 and p.check_s == 300 and p.recent_s == 3600 and p.live_check  # normal rule restored
    assert "ollama" in p.tolerated and p.headroom_mib >= 5120
    assert not p.service_busy(3.0, True, False)  # idle service: tolerated
    assert p.service_busy(48.0, True, False)  # working service: busy
    assert not p.service_busy(48.0, True, True)  # our own runs are the load: not judged
    full = 24000.0
    assert p.pairs_that_fit(full) == p.pairs_per_gpu
    assert p.pairs_that_fit(full, cut=1) == p.pairs_per_gpu - 1  # OOM batch: one pair less
    assert p.pairs_that_fit(full, cut=99) == 1  # floor 1
    assert p.pairs_that_fit(1600.0) == 0  # 15b start: ollama holds 22.7 of 24 GB -> no pair fits
    assert p.pairs_that_fit(p.launch_need_mib(1)) == 1


def test_watcher_and_placer_read_the_policy(monkeypatch):
    monkeypatch.setenv("MAPMAD_GPU_POLICY", POLICY)
    w = script("gpu_watch")
    assert w.POLICY is not None and "ollama" in w.TOLERATED and w.OWNER_ENV == b"MAPMAD_P13_OWNER"
    state = {"util": "50", "free": "1600"}

    def fake(cmd, text=True):
        if cmd[0] == "nvidia-smi":
            if cmd[1].startswith("--query-gpu"):
                return f"0, U0, {state['util']}, {state['free']}\n"
            return "7, U0, 22000\n"
        return {"user=": {"7": "ollama"}, "args=": {"7": "llama-server"}}[cmd[2]][cmd[4]]

    monkeypatch.setattr(w.subprocess, "check_output", fake)
    st = w.gpu_status()["0"]
    assert st["procs"] == [] and [p["pid"] for p in st["tolerated"]] == [7]
    assert w.check_now("0", "chain") == 1  # working service -> busy
    state["util"] = "0"
    assert w.check_now("0", "chain") == 1  # idle, but only 1.6 GB free -> busy (headroom)
    state["free"] = "20000"
    assert w.check_now("0", "chain") == 0  # idle service with room: tolerated
    place = script("gpu_place")
    monkeypatch.setattr(place, "live_check", lambda g, o: w.check_now(g, o) == 0)
    assert place.usable(["0"], "chain") == ["0"]


def test_pytest_log_reader():
    """Gate row 4 reads the chain's pytest -v record by its summary line, not by words in test names."""
    from vint_train.mapmad.closed_loop.p15b_checks import pytest_passed

    ok = ("tests/test_p15b_driver.py::test_a PASSED\n"
          "tests/test_p10_driver.py::test_run_c_decide_reads_missing_inputs_as_failed PASSED\n"
          "============================== 12 passed in 0.05s ==============================\n")
    assert pytest_passed(ok, "test_p15b_driver")
    assert not pytest_passed(ok, "test_p15b_exam_guard")
    assert not pytest_passed(ok.replace("12 passed", "11 passed, 1 failed"), "test_p15b_driver")
    assert not pytest_passed(ok.replace("12 passed", "11 passed, 1 error"), "test_p15b_driver")
    assert not pytest_passed("", "test_p15b_driver")
