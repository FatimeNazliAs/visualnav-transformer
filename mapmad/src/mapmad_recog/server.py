"""Recogniser sidecar: one Phase 9 recogniser (+ MobileSAM for box models) behind a TCP socket on mapmad-net, in
naz_mapmad_recog. The Habitat side (mapmad_sim.recogniser.SidecarRecogniser) connects by container name.

    docker exec -e CUDA_VISIBLE_DEVICES=1 -e MAPMAD_SIDECAR_KEY=<hex> -e HOME=/model_cache/home naz_mapmad_recog \
        python -m mapmad_recog.server --model grounding_dino --port 5560

Wire format = mapmad_bridge.protocol (length-prefixed JSON + raw arrays; first message `hello` with the shared key;
never publish the port with -p). Requests:
- hello(key)                                 -> {"model", "name", "family", "kind", "output"}
- detect(rgb (H, W, 3) uint8, prompt[, min_score][, max_det])
      -> {"scores" (N,) f32, "boxes" (N, 4) f32 (NaN rows for point detections), "points" (N, 2) f32 (NaN rows
          for box / mask detections), "masks" (N, ceil(H*W/8)) uint8 packed bits or absent, "model_ms", "sam_ms",
          "text" (VLM answer; "" otherwise)}
  min_score: raw pass = the config floor (0.01); driving / timing pass = the model's tuned threshold.
- stats -> {"peak_vram_mb", "reserved_vram_mb"};  reset_stats -> {}
- bye -> {} (client leaves);  close -> {} (server exits)
"""

import argparse
import hmac
import socket
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

from mapmad_bridge import detections, protocol
from mapmad_recog.models import MaskMaker, RawDet, build, text_reuse_check

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "p9_models.yaml"


def pack(dets: List[RawDet]) -> Dict[str, np.ndarray]:
    """RawDets -> the reply arrays (mapmad_bridge.detections)."""
    return detections.pack([d.score for d in dets], [d.box for d in dets], [d.point for d in dets],
                           [d.mask for d in dets])


class RecogService:
    """Holds one recogniser and, for box models, MobileSAM."""

    def __init__(self, key: str, cfg: Dict[str, Any], device: str = "cuda:0", text_reuse_out: Path = None) -> None:
        import torch

        self.torch, self.key = torch, key
        self.sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
        self.spec = cfg["models"][key]
        cache = Path(cfg["cache"])
        self.model = build(key, self.spec, cache, device, float(cfg["min_score"]), int(cfg["max_detections"]))
        self.defaults = (float(cfg["min_score"]), int(cfg["max_detections"]))
        self.text_reuse_out = text_reuse_out  # Phase 12: never rewrite Phase 9's photo_test files
        self.sam = None
        if self.spec["output"] == "box":
            ms = cfg["mobile_sam"]
            weights = next((cache / "hf").glob(f"hub/models--{ms['hf'].replace('/', '--')}/snapshots/{ms['revision']}/{ms['file']}"))
            self.sam = MaskMaker(weights, device)
        self.text_reuse = self.check_text_reuse()

    def check_text_reuse(self) -> Dict[str, Any]:
        """Timing rule (text reuse): identical detections with reuse on and off on 2 fixed frames x alternating
        prompts, else off; written to photo_test/<model>/text_reuse.json and the server log."""
        import json

        import cv2

        img_dir = Path("/outputs/mapmad/p9_recognisers/frames/img")
        files = sorted(img_dir.glob("*_rgb.png"))[:2]
        images = [np.ascontiguousarray(cv2.imread(str(f))[..., ::-1]) for f in files]
        rec = text_reuse_check(self.model, images, ["chair", "tv", "chair", "potted plant", "tv"]) if images else \
            {"reuse": self.model.reuse_text, "reason": "no frames to check"}
        rec.update({"model": self.key, "frames": [f.name for f in files]})
        out = self.text_reuse_out or img_dir.parents[1] / "photo_test" / self.key / "text_reuse.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rec, indent=1) + "\n")
        print(f"text reuse: {rec}", flush=True)
        return rec

    def handle(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        cmd = msg["cmd"]
        if cmd == "hello":
            return {"model": self.key, **{k: self.spec[k] for k in ("name", "family", "kind", "output")},
                    "text_reuse": bool(self.text_reuse.get("reuse"))}
        if cmd == "detect":
            return self.detect(msg)
        if cmd == "ask":  # Phase 14a: a VLM's short answer about pictures (the Qwen3-VL stop check)
            if not hasattr(self.model, "ask"):
                raise ValueError(f"model {self.key} cannot answer questions")
            self.sync()
            t0 = time.perf_counter()
            text = self.model.ask([np.asarray(im, np.uint8) for im in msg["images"]], str(msg["question"]),
                                  int(msg.get("max_new_tokens", 8)))
            self.sync()
            return {"text": text, "model_ms": (time.perf_counter() - t0) * 1e3}
        cuda = self.torch.cuda.is_available()
        if cmd == "stats":
            return {"peak_vram_mb": self.torch.cuda.max_memory_allocated() / 2**20 if cuda else 0.0,
                    "reserved_vram_mb": self.torch.cuda.max_memory_reserved() / 2**20 if cuda else 0.0}
        if cmd == "reset_stats":
            if cuda:
                self.torch.cuda.reset_peak_memory_stats()
            return {}
        raise ValueError(f"unknown command {cmd!r}")

    def detect(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        rgb = np.ascontiguousarray(msg["rgb"], dtype=np.uint8)
        self.model.min_score = float(msg.get("min_score", self.defaults[0]))
        self.model.max_det = int(msg.get("max_det", self.defaults[1]))
        self.sync()
        t0 = time.perf_counter()
        dets = self.model.detect(rgb, str(msg["prompt"]))
        self.sync()
        t1 = time.perf_counter()
        if self.sam is not None and dets:
            for d, m in zip(dets, self.sam.masks(rgb, [d.box for d in dets])):
                d.mask = m
            self.sync()
        t2 = time.perf_counter()
        return {**pack(dets), "model_ms": (t1 - t0) * 1e3, "sam_ms": (t2 - t1) * 1e3,
                "text": getattr(self.model, "last_text", "")}


def answer(conn: socket.socket, service: RecogService, key: str) -> bool:
    """Serve one client; False once it asked the server to stop."""
    try:
        first = protocol.recv(conn)
    except (EOFError, ValueError):
        return True
    if first.get("cmd") != "hello" or not hmac.compare_digest(str(first.get("key", "")), key):
        protocol.send(conn, {"error": "PermissionError: wrong or missing key"})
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
        except Exception as exc:  # reported to the client, which records it
            traceback.print_exc()
            reply = {"error": f"{type(exc).__name__}: {exc}"}
        protocol.send(conn, reply)


def serve_many(sock: socket.socket, service: RecogService, key: str, clients: int) -> None:
    """Phase 15a (`--clients` > 1): one thread per connection, up to `clients` at once; every model call goes through
    one lock (the model answers one request at a time, as with a single client). Ends when a client sends `close`."""
    import threading

    lock = threading.Lock()
    stop = threading.Event()
    slots = threading.BoundedSemaphore(clients)

    class Locked:
        def handle(self, msg: Dict[str, Any]) -> Dict[str, Any]:
            with lock:
                return service.handle(msg)

    def one(conn: socket.socket) -> None:
        try:
            with conn:
                if not answer(conn, Locked(), key):
                    stop.set()
        finally:
            slots.release()

    sock.settimeout(1.0)
    while not stop.is_set():
        try:
            conn, _ = sock.accept()
        except socket.timeout:
            continue
        conn.settimeout(None)
        slots.acquire()
        threading.Thread(target=one, args=(conn,), daemon=True).start()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--port", type=int, default=5560)
    p.add_argument("--host", default="0.0.0.0", help="inside the container; only mapmad-net reaches it")
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--device", default="cuda:0", help="cuda:0 = the GPU in CUDA_VISIBLE_DEVICES; cpu for smoke tests")
    p.add_argument("--text-reuse-out", type=Path, default=None,
                   help="where the text-reuse check is written (default: Phase 9's photo_test/<model>/text_reuse.json)")
    p.add_argument("--clients", type=int, default=1,
                   help="Phase 15a: > 1 = serve that many clients at once (one model, calls serialised by a lock)")
    a = p.parse_args()
    key = protocol.auth_key()
    import os
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))  # the driver sets 4 (CPU oversubscription)
    service = RecogService(a.model, yaml.safe_load(a.config.read_text()), a.device, a.text_reuse_out)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((a.host, a.port))
    sock.listen(max(1, a.clients))
    print(f"ready: {a.model} on port {a.port}", flush=True)
    if a.clients > 1:
        with sock:
            serve_many(sock, service, key, a.clients)
        return
    with sock:
        while True:
            conn, _ = sock.accept()
            with conn:
                if not answer(conn, service, key):
                    return


if __name__ == "__main__":
    main()
