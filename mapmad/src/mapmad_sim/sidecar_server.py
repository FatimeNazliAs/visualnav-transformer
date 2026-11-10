"""Simulator server for closed-loop runs: the virtual LIMO behind a TCP socket on mapmad-net (protocol in
mapmad_bridge/protocol.py). Runs in naz_mapmad_habitat; the policy runs in naz_mapmad and connects by name.

    MAPMAD_SIDECAR_KEY=<hex> python -m mapmad_sim.sidecar_server --port 5550 --gpu 0

Listens on all interfaces of the container, which only mapmad-net reaches (never publish the port with -p).
One client at a time; after `bye` the next client may connect, `close` ends the server.
"""

import argparse
import hmac
import json
import math
import socket
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from mapmad_bridge import protocol

RobotFactory = Callable[..., Any]  # (split, home, hfov_deg[, depth=True][, camera={...}][, semantic=True]) -> LimoSim-like


def limo_factory(gpu: int, seed: int = 0) -> RobotFactory:
    """Robots built from configs/robot_limo.yaml (LIMO-sized floor map) with the requested camera FOV; depth=True
    adds the depth camera the online map needs (Phase 5); camera = a Phase 7 camera setting (CameraSetting config
    dict with its "name": lens, height, pitch, floor map); semantic=True adds the semantic camera (Phase 11 search
    map: simulator-truth detections)."""
    from mapmad_sim import config
    from mapmad_sim.camera_setting import CameraSetting
    from mapmad_sim.robot import LimoSim, RobotSpec

    def make(split: str, home: str, hfov_deg: float, depth: bool = False, camera: Optional[Dict[str, Any]] = None,
             semantic: bool = False) -> Any:
        spec = RobotSpec.from_config(config.robot(), hfov_deg=hfov_deg)
        if camera is not None:
            spec = CameraSetting.from_wire(camera).apply(spec)
        return LimoSim(split, home, spec, semantic=semantic, depth=depth, gpu=gpu, seed=seed)

    return make


def dets_record(dets: Any) -> list:
    """Phase 13: recogniser detections -> [{"box": [x0, y0, x1, y1] px or None, "point", "score" (raw), "value" (map
    value)}] rounded to 2 / 6 digits (the step log's own rounding is 6 digits)."""
    out = []
    for d in dets:
        out.append({"box": None if d.box is None else [round(float(v), 2) for v in d.box],
                    "point": None if d.point is None else [round(float(v), 2) for v in d.point],
                    "score": round(float(d.raw_score), 6), "value": round(float(d.score), 6)})
    return out


class SimService:
    """Answers protocol requests; keeps one home loaded and reloads it only when home, camera FOV, the need for a
    depth camera or the Phase 7 camera setting (`camera` at reset; absent = robot_limo.yaml's camera) change.

    Phase 5 (`outputs` at reset): "map" -> every reply carries the policy's 3 x 64 x 64 map tensor ("map"), "grid"
    -> the whole-storey grids for the planner ("grid", plus "goal_rect" at reset), both from mapmad_sim.online_map
    with `map_settings` = {"builder": p2_datagen.yaml `map`, "crop": the train config's `map`}. Episodes with
    `target.view_points` (snapped navmesh points) also get the walking distance to the nearest one in `state`
    ("vp_geodesic_m", the Phase 5 primary metric).

    Phase 11 (`outputs` = {"search_v2": settings}, settings from search_v2.search_settings + "noise_seed" + "record"):
    the robot gets depth and semantic cameras; every reply carries the v2 map input "maps" [2, 4, 64, 64]
    (search_v2.SearchMap, simulator-truth target layer with the Phase 8 noise seeded by noise_seed) and `state` the
    truth "in_view" / "first_in_view_step" / "seen_instances"; `save` writes a recorded episode in the Phase 8 drive
    format. The episode's `target.instances` and `target.category_ids` say what counts as the target.

    Phase 12 (search_exam.py; optional keys of the search_v2 settings, absent = Phase 11 exactly): "target" =
    {"source": truth_noisy | recogniser | none, "recogniser": {host, port, model, threshold, p99, vlm}} -> what draws
    the noisy layer (the recogniser is asked with the episode's `target.prompt`, else photo_labels.PROMPTS[category]);
    "rule" = run.rule_stop -> every reply carries "rule" = {"value", "cell"} (the rule-stop value of this frame);
    "teacher" = {spec, tau, seen, mode, mark_radius_m} -> every reply carries "teacher" (arm F's decision); every
    reply carries "timing" = {"rec_ms"} (recogniser round trip; timing only, never in a step log) and `state` the
    frame's detection count "n_dets".

    Phase 13 arm VF ("vf" = search_wire.vf_wire block in the search_v2 settings): search_vf.VFAgent decides every
    step (its ITM server at vf.itm, connection kept across episodes); its decision goes out as "teacher" (so
    closed_loop/frontier_policy.py steers it as arm F) and its extras as "vf" (cosine, chosen frontier, its value).

    Phase 13 ("log_dets": true in the search_v2 settings): every reply also carries "dets" (dets_record: the
    recogniser's boxes and scores of the frame; [] for other target sources), which the runner writes to a file of
    its own beside the step log.

    Phase 14a ("log_evidence": true in the search_v2 settings): stop_evidence.EvidenceRecorder records every frame's
    pose, view cells, recogniser masks -> cells and true target boxes -> cells; `save_evidence` writes them (plus the
    first-seen maps and bump events) as one npz. `step` with "reverse": true lets v go below 0 (the get-unstuck rule
    W4 only; without it the robot never reverses, as before).
    """

    def __init__(self, factory: RobotFactory) -> None:
        self.factory = factory
        self.robot: Optional[Any] = None
        self.key: Optional[Tuple[str, str, float, bool, Optional[str]]] = None
        self.target = None
        self.view_points: Optional[Any] = None
        self.online_map: Optional[Any] = None
        self.search: Optional[Any] = None  # Phase 11: search_v2.SearchMap of the current episode
        self.episode: Optional[Dict[str, Any]] = None
        self.outputs: Dict[str, Any] = {}
        self.target_source: Optional[Any] = None  # Phase 12: search_exam.TargetSource (kept across episodes)
        self.rule: Optional[Any] = None  # Phase 12: search_exam.RuleSpec of the episode
        self.agent: Optional[Any] = None  # Phase 12: search_exam.FrontierAgent (arm F)
        self.itm: Optional[Any] = None  # Phase 13: search_vf.ITMSource (arm VF; kept across episodes)
        self.vf: Optional[Any] = None  # Phase 13: search_vf.VFAgent (arm VF)
        self.evidence: Optional[Any] = None  # Phase 14a: stop_evidence.EvidenceRecorder of the episode
        self.vlm: Optional[Any] = None  # Phase 15a: stop_check.VlmCheck of the episode
        self.vlm_source: Optional[Any] = None  # Phase 15a: stop_check.VlmSource (kept across episodes)

    def handle(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        cmd = msg["cmd"]
        if cmd == "hello":
            return {"version": protocol.PROTOCOL_VERSION, "home": self.key[1] if self.key else None,
                    "hfov_deg": self.key[2] if self.key else None}
        if cmd == "reset":
            return self.reset(msg["episode"], msg["hfov_deg"], msg["goal_photo"], msg["topdown_m_per_px"],
                              msg.get("outputs") or {}, msg.get("camera"))
        if cmd == "step":
            if self.robot is None or self.target is None:
                raise RuntimeError("step before reset")
            move = self.robot.drive(msg["v"], msg["w"], allow_reverse=True) if msg.get("reverse") else \
                self.robot.drive(msg["v"], msg["w"])
            if self.search is not None:
                self.search.after_move(move, self.pose2d(), self.robot.spec.dt)
            return {**self.observation(), "state": self.state(), "move": asdict(move)}
        if cmd == "save":
            return self.save(msg["folder"], msg.get("meta") or {})
        if cmd == "save_evidence":
            return self.save_evidence(msg["path"])
        if cmd == "stop_check_result":  # Phase 15a
            if self.vlm is None:
                raise RuntimeError("stop_check_result without a stop_check")
            return self.vlm.result()
        raise ValueError(f"unknown command {cmd!r}")

    def reset(self, episode: Dict[str, Any], hfov_deg: float, goal_photo: bool, m_per_px: float,
              outputs: Dict[str, Any], camera: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        searching = bool(outputs.get("search_v2"))
        depth = bool(outputs.get("map") or outputs.get("grid")) or searching
        camera_key = json.dumps(camera, sort_keys=True) if camera is not None else None
        key = (episode["split"], episode["home"], float(hfov_deg), depth, camera_key, searching)
        if key != self.key:
            self.close()
            kwargs: Dict[str, Any] = {"depth": True} if depth else {}
            if camera is not None:
                kwargs["camera"] = camera
            if searching:
                kwargs["semantic"] = True
            self.robot = self.factory(*key[:3], **kwargs)
            self.key = key
        self.target = episode["target"]["point"]
        self.view_points = episode["target"].get("view_points")
        self.outputs = outputs
        goal_rgb = None
        if goal_photo:  # rendered with this arm's camera (a 120 deg photo for the 120 deg arms), same pose
            self.robot.place(episode["goal_photo_position"], episode["goal_photo_yaw"])
            goal_rgb = self.robot.observe()["rgb"]
        self.robot.place(episode["start_position"], episode["start_yaw"])
        self.online_map = None
        self.search = None
        self.episode = episode
        self.rule, self.agent, self.vf, self.evidence, self.amark, self.vlm = None, None, None, None, None, None
        self.care = None  # Phase 15b CARE: the obstacle points of every frame (care_sensor.py)
        if searching:
            from mapmad_sim.search_v2 import SearchMap, SearchSpec, instances_of

            sv = outputs["search_v2"]
            source, rec, prompt = self._target(sv.get("target"), episode)
            self.search = SearchMap(self.robot, SearchSpec.from_wire(sv), episode["target"]["category_ids"],
                                    instances_of(episode), np.random.default_rng(sv["noise_seed"]),
                                    record=bool(sv.get("record")), source=source, recogniser=rec, prompt=prompt)
            if sv.get("rule") or sv.get("teacher"):
                from mapmad_sim.search_exam import FrontierAgent, FrontierSpec, RuleSpec

                self.rule = RuleSpec.from_wire(sv.get("rule"))
                if sv.get("teacher"):
                    self.agent = FrontierAgent(FrontierSpec.from_wire(sv["teacher"]))
            if sv.get("stop_marks"):  # Phase 15a F1-med: the stop module's own marks (recogniser source only)
                if self.search.source != "recogniser":
                    raise ValueError("search_v2 'stop_marks' needs a recogniser target layer")
                self.search.stop_med_d = float(sv["stop_marks"]["med_d"])
            if sv.get("vf"):
                self.vf = self._vf_agent(sv["vf"], episode)
            if sv.get("amark"):  # Phase 14b-2 R4: drive to the mark (needs the rule value)
                from mapmad_sim.amark import AMarkAgent, AMarkSpec

                if self.rule is None:
                    raise ValueError("search_v2 'amark' needs 'rule' (the stop rule value)")
                self.amark = AMarkAgent(AMarkSpec.from_wire(sv["amark"]))
            if sv.get("stop_check"):  # Phase 15a: the VLM check at the stop (needs the rule value's settings)
                if self.rule is None:
                    raise ValueError("search_v2 'stop_check' needs 'rule' (the stop rule)")
                self.vlm = self._vlm_check(sv["stop_check"], episode, prompt)
            if sv.get("care"):  # Phase 15b: CARE's local obstacle points from the current depth frame only
                from mapmad_sim.care_sensor import CareSensorSpec

                self.care = CareSensorSpec.from_wire(sv["care"])
            if sv.get("log_evidence"):
                from mapmad_sim.stop_evidence import EvidenceRecorder

                self.evidence = EvidenceRecorder(self.search.fmap.shape, self.search.fmap.origin,
                                                 self.search.spec.map_spec.resolution, episode["target"]["category_ids"],
                                                 med_d=self.search.stop_med_d)
        extra: Dict[str, Any] = {}
        if outputs.get("map") or outputs.get("grid"):  # Phase 5 online map (v1 tensor / planner grid)
            from mapmad_sim.depth_map import MapSpec
            from mapmad_sim.online_map import OnlineMap

            settings = outputs["map_settings"]
            self.online_map = OnlineMap(self.robot, episode, MapSpec.from_config(settings["builder"]), settings["crop"])
            if outputs.get("grid"):
                extra["goal_rect"] = list(self.online_map.goal_rect())
        grid, origin = self.robot.topdown(m_per_px, float(episode["start_position"][1]))
        return {**self.observation(), **extra, "goal_rgb": goal_rgb, "state": self.state(),
                "topdown": {"grid": grid, "origin": [float(origin[0]), float(origin[1])], "m_per_px": m_per_px},
                "navmesh_sha256": self.robot.navmesh_sha256}

    def _target(self, target: Optional[Dict[str, Any]], episode: Dict[str, Any]):
        """Phase 12: (source, recogniser or None, prompt) of the reset settings' "target" block (None = Phase 11)."""
        if not target:
            return "truth_noisy", None, None
        source = target["source"]
        if source != "recogniser":
            return source, None, None
        from mapmad_sim.photo_labels import PROMPTS
        from mapmad_sim.search_exam import TargetSource

        if self.target_source is None:
            self.target_source = TargetSource()
        self.target_source.ensure(target["recogniser"])
        t = episode["target"]
        return source, self.target_source, t.get("prompt") or PROMPTS[t["category"]]

    def _vlm_check(self, wire: Dict[str, Any], episode: Dict[str, Any], prompt: Optional[str]) -> Any:
        """Phase 15a: the episode's VLM check (stop_check.VlmCheck), its VLM connection kept across episodes."""
        from mapmad_sim.photo_labels import PROMPTS
        from mapmad_sim.stop_check import AnswerCache, VlmCheck, VlmSource, VlmSpec

        spec = VlmSpec.from_wire(wire, self.rule)
        if self.vlm_source is None:
            self.vlm_source = VlmSource()
        self.vlm_source.ensure(spec.vlm)
        word = prompt or episode["target"].get("prompt") or PROMPTS[episode["target"]["category"]]
        return VlmCheck(spec, self.vlm_source, AnswerCache(spec.cache_dir, spec.cache_mode), episode, word,
                        float(self.robot.spec.hfov_deg))

    def _look(self, obs: Dict[str, np.ndarray]) -> Any:
        """Phase 15a: this frame as the VLM check keeps it (picture, view cells, detections with their stop cells)."""
        from mapmad_sim.recogniser import detection_cells
        from mapmad_sim.stop_check import Look

        s = self.search
        dets = []
        for d in (s.last_dets if s.source == "recogniser" else []):
            cells = np.sort(detection_cells(d, s.last_cells, obs["depth"].shape, obs["depth"], s.stop_med_d))
            dets.append((float(d.score), int(d.mask.sum()) if d.mask is not None else 1, d.box, cells))
        return Look(s.t, obs["rgb"], obs.get("semantic"), np.asarray(s.last_cells.view, np.int64), dets,
                    np.asarray(self.robot.camera_transform()), float(self.robot.floor_y))

    def _vf_agent(self, wire: Dict[str, Any], episode: Dict[str, Any]) -> Any:
        """Phase 13: arm VF's agent of the episode (search_vf.VFAgent), its ITM connection kept across episodes."""
        from mapmad_sim.search_vf import ITMSource, VFAgent, VFSpec, vf_word

        spec = VFSpec.from_wire(wire)
        if self.itm is None:
            self.itm = ITMSource()
        self.itm.ensure(spec.itm)
        return VFAgent(spec, self.itm, VFAgent.text(spec.value, vf_word(episode)), self.search.fmap.shape)

    def observation(self) -> Dict[str, Any]:
        """The picture at the current pose; with an online map also its new frame and the requested map outputs."""
        obs = self.robot.observe()
        out: Dict[str, Any] = {"rgb": obs["rgb"]}
        if self.online_map is not None:
            self.online_map.add_frame(self.robot, obs["depth"])
            if self.outputs.get("map"):
                out["map"] = self.online_map.tensor(self.robot)
            if self.outputs.get("grid"):
                out["grid"] = self.online_map.grid(self.robot)
        if self.search is not None:
            self.search.add_frame(self.robot, obs)
            if self.evidence is not None:
                s = self.search
                self.evidence.add(s.t, self.pose2d(), s.last_cells, s.last_dets if s.source == "recogniser" else [],
                                  obs["semantic"], depth=obs["depth"])
            out["maps"] = self.search.windows(self.pose2d())
            if self.care is not None:  # Phase 15b (absent when the switch is off: replies unchanged)
                from mapmad_sim.care_sensor import obstacle_points

                out["care"] = {"points": obstacle_points(obs["depth"], float(self.robot.spec.hfov_deg),
                                                         self.robot.camera_transform(), self.robot.floor_y, self.care)}
            if self.rule is not None or self.agent is not None or self.vf is not None:
                out.update(self.exam_outputs(obs))
        return out

    def exam_outputs(self, obs: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, Any]:
        """Phase 12: the rule-stop value, arm F's decision and the recogniser's timing of the frame just added
        (Phase 13 arm VF: its decision as "teacher", its extras as "vf", the ITM round trip as timing "itm_ms")."""
        from mapmad_sim.search_exam import rule_value

        pose, s = self.pose2d(), self.search
        out: Dict[str, Any] = {}
        if self.rule is not None:
            fus = s.stop_fusion  # P*: the noisy layer; Phase 15a F1-med: the stop module's own fusion
            v, cell = rule_value(fus.value, fus.count, s.fmap.shape, s.fmap.origin, s.spec.map_spec.resolution, pose,
                                 self.rule)
            out["rule"] = {"value": v, "cell": list(cell) if cell is not None else None}
        if self.agent is not None:
            out["teacher"] = self.agent.step(s, pose)
        own = None
        if self.vlm is not None:  # Phase 15a: the VLM check decides before A-mark (it pauses A-mark while it steers)
            from mapmad_sim.search_exam import own_map

            own = own_map(s)
            n_rej = len(self.vlm.rejected)
            out["vlm"] = self.vlm.step(s.t, self._look(obs), s, own, pose)
            if self.amark is not None:  # a rejected spot is a handled cluster for A-mark too (one memory)
                self.amark.handled.extend(self.vlm.rejected[n_rej:])
        if self.amark is not None:
            from mapmad_sim.search_exam import own_map

            if out.get("vlm", {}).get("steer"):
                out["amark"] = {"steer": False, "event": None, "cluster": None, "pose": [float(x) for x in pose],
                                "paused": True}
            else:
                out["amark"] = self.amark.step(s, own if own is not None else own_map(s), pose,
                                               float(out["rule"]["value"]))
        if self.vf is not None:
            from mapmad_sim.search_vf import CameraView

            view = CameraView(obs["depth"], self.robot.camera_transform(), float(self.robot.spec.hfov_deg),
                              float(s.spec.map_spec.max_depth_m))
            out["teacher"] = self.vf.step(s, pose, obs["rgb"], view)
            out["vf"] = out["teacher"].pop("vf")
        src = self.target_source
        out["timing"] = {"rec_ms": src.last_ms if (src is not None and s.source == "recogniser") else 0.0}
        if self.vf is not None:
            out["timing"]["itm_ms"] = self.itm.last_ms
        if self.outputs["search_v2"].get("log_dets"):  # Phase 13: this frame's recogniser boxes + scores
            out["dets"] = dets_record(s.last_dets if s.source == "recogniser" else [])
        return out

    def pose2d(self) -> Tuple[float, float, float]:
        """(X, Y, yaw) of the turning centre in the 2D frame of traj_data.pkl."""
        from mapmad_sim.frames import to_2d

        x, y = to_2d(self.robot.position)
        return float(x), float(y), float(self.robot.yaw)

    def save(self, folder: str, meta: Dict[str, Any]) -> Dict[str, Any]:
        """Phase 11: write the recorded search episode (Phase 8 drive format) to `folder` (must not exist)."""
        if self.search is None:
            raise RuntimeError("save without a search episode")
        e = self.episode
        full = {**meta, "home": e["home"], "split": e["split"], "kind": "search", "category": e["target"]["category"],
                "instances": e["target"]["instances"], "navmesh_sha256": self.robot.navmesh_sha256,
                "floor_y": round(float(np.median(self.search.rec.floor_y)), 4), "student_drive": True,
                "frontier_ignore_trajectory_m": 0.0, "metric_waypoint_spacing": 0.05,
                "frame_convention": "traj_data.pkl: X = -z, Y = -x of Habitat, yaw unchanged (mapmad_sim/frames.py)"}
        return {"bytes": self.search.write(Path(folder), full, e["target"]["category"])}

    def save_evidence(self, path: str) -> Dict[str, Any]:
        """Phase 14a: write the episode's stop evidence (stop_evidence.py) to `path` (inside this container)."""
        if self.evidence is None:
            raise RuntimeError("save_evidence without log_evidence")
        s = self.search
        return {"bytes": self.evidence.save(Path(path), s.fmap.first_seen, s.bump_log)}

    def state(self) -> Dict[str, Any]:
        geo = self.robot.geodesic(self.robot.position, self.target)
        out = {"position": [float(x) for x in self.robot.position], "yaw": float(self.robot.yaw),
               "geodesic_m": geo if math.isfinite(geo) else None,
               "floor_below_feet_m": float(self.robot.floor_below_feet)}
        if self.view_points:
            vp = self.robot.geodesic_to_any(self.robot.position, self.view_points)
            out["vp_geodesic_m"] = vp if math.isfinite(vp) else None
        if self.search is not None:
            out.update(in_view=self.search.in_view, first_in_view_step=self.search.first_in_view,
                       seen_instances=sorted(self.search.seen))
            if self.rule is not None:
                out["n_dets"] = self.search.n_dets
        return out

    def close(self) -> None:
        if self.robot is not None:
            self.robot.close()
        self.robot, self.key, self.target, self.view_points, self.online_map = None, None, None, None, None
        self.search, self.episode = None, None

    def shutdown(self) -> None:
        """close() plus the recogniser connection (kept across homes while the server runs)."""
        self.close()
        if self.target_source is not None:
            self.target_source.close()
            self.target_source = None
        if self.itm is not None:
            self.itm.close()
            self.itm = None
        if self.vlm_source is not None:
            self.vlm_source.close()
            self.vlm_source = None


def serve(listener: socket.socket, service: SimService, key: str) -> None:
    """Answer clients one after another until one sends `close`; then close the simulator (in this thread,
    which created it: habitat-sim must not be torn down from another thread)."""
    try:
        while True:
            conn, _ = listener.accept()
            with conn:
                if not answer(conn, service, key):
                    return
    finally:
        service.shutdown()


def answer(conn: socket.socket, service: SimService, key: str) -> bool:
    """Serve one client; False once it asked the server to stop. A first message other than `hello` with the
    right key ends the connection."""
    try:
        first = protocol.recv(conn)
    except (EOFError, ValueError):
        return True
    if first.get("cmd") != "hello" or not hmac.compare_digest(str(first.get("key", "")), key):
        protocol.send(conn, {"error": "PermissionError: wrong or missing key"})
        print("refused a client without the right key", flush=True)
        return True
    protocol.send(conn, service.handle(first))
    while True:
        try:
            msg = protocol.recv(conn)
        except EOFError:
            return True
        if msg["cmd"] in ("bye", "close"):
            protocol.send(conn, {})
            return msg["cmd"] == "bye"
        try:
            reply = service.handle(msg)
        except Exception as exc:  # report to the client instead of dying
            traceback.print_exc()
            reply = {"error": f"{type(exc).__name__}: {exc}"}
        protocol.send(conn, reply)


def listen(host: str, port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(1)
    return sock


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=5550)
    p.add_argument("--host", default="0.0.0.0", help="inside the container; only mapmad-net reaches it")
    p.add_argument("--gpu", type=int, default=0, help="GPU that renders")
    args = p.parse_args()
    key = protocol.auth_key()
    with listen(args.host, args.port) as listener:
        print(f"ready on port {args.port}, GPU {args.gpu}", flush=True)
        serve(listener, SimService(limo_factory(args.gpu)), key)


if __name__ == "__main__":
    main()
