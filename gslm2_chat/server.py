"""Single-session coordinator spawning persistent CPU native worker and GPU LM worker in parallel.

Can be used both as a JSON-lines stdio subprocess (for Windows WSL2 CLI) and imported directly
in-process by the FastAPI Web UI (gslm2_chat.web_ui).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gslm2_chat.paths import get_lm_python, get_native_python  # noqa: E402

PKG_DIR = Path(__file__).resolve().parent


def _log(msg: str) -> None:
    print(f"[Server] {msg}", file=sys.stderr, flush=True)


def _forward_stderr(pipe) -> None:
    try:
        for line in pipe:
            sys.stderr.write(line)
            sys.stderr.flush()
    except Exception:
        pass


class GSLM2Engine:
    """In-process handle managing the persistent Native (CPU) and LM (GPU) worker processes."""

    def __init__(self, adapter_path: str = "", model_dir: str = "") -> None:
        self.adapter_path = adapter_path
        self.model_dir = model_dir
        self.native_proc: subprocess.Popen | None = None
        self.lm_proc: subprocess.Popen | None = None
        self.ready_info: dict = {}
        self._lock = threading.Lock()

    def start(self) -> dict:
        t0 = time.time()
        native_py, native_lib = get_native_python()
        lm_py = get_lm_python()
        base_path = os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")

        native_env = os.environ.copy()
        native_env["PATH"] = f"{native_py.parent}:{base_path}"
        if native_lib is not None:
            native_env["LD_LIBRARY_PATH"] = str(native_lib)

        lm_env = os.environ.copy()
        lm_env["PATH"] = f"{lm_py.parent}:{base_path}"
        # Critical: keep fairseq2/PyTorch 2.9+cu128 on its bundled cuDNN 9.10
        lm_env.pop("LD_LIBRARY_PATH", None)
        lm_env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

        lm_cmd = [str(lm_py), "-u", str(PKG_DIR / "worker_lm.py")]
        if self.adapter_path:
            lm_cmd += ["--adapter", self.adapter_path]
        if self.model_dir:
            lm_cmd += ["--model-dir", self.model_dir]

        _log("Starting CPU native worker and GPU LM worker in parallel...")
        self.native_proc = subprocess.Popen(
            [str(native_py), "-u", str(PKG_DIR / "worker_native.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=native_env,
        )
        self.lm_proc = subprocess.Popen(
            lm_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=lm_env,
        )

        for proc in (self.native_proc, self.lm_proc):
            threading.Thread(target=_forward_stderr, args=(proc.stderr,), daemon=True).start()

        assert self.native_proc.stdout is not None and self.lm_proc.stdout is not None
        native_ready_line = self.native_proc.stdout.readline()
        if not native_ready_line:
            raise RuntimeError("Native worker died during startup.")
        native_ready = json.loads(native_ready_line)

        lm_ready_line = self.lm_proc.stdout.readline()
        if not lm_ready_line:
            raise RuntimeError("LM worker died during startup.")
        lm_ready = json.loads(lm_ready_line)

        total_sec = time.time() - t0
        _log(f"All models ready in {total_sec:.1f}s!")
        self.ready_info = {
            "ready": True,
            "total_load_seconds": round(total_sec, 2),
            "native": native_ready,
            "lm": lm_ready,
        }
        return self.ready_info

    def _rpc(self, proc: subprocess.Popen | None, payload: dict) -> dict:
        if proc is None or proc.stdin is None or proc.stdout is None:
            raise RuntimeError("Worker not started.")
        if proc.poll() is not None:
            raise RuntimeError(f"Worker exited unexpectedly (code {proc.returncode}).")
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()
        resp_line = proc.stdout.readline()
        if not resp_line:
            raise RuntimeError(f"Worker closed stdout unexpectedly (code {proc.poll()}).")
        resp = json.loads(resp_line)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "Unknown worker error"))
        return resp

    def request(self, payload: dict) -> dict:
        cmd = payload.get("cmd")
        with self._lock:
            if cmd == "ping":
                return {"ok": True, "cmd": "ping"}
            elif cmd in ("encode", "vocode"):
                return self._rpc(self.native_proc, payload)
            elif cmd == "generate":
                return self._rpc(self.lm_proc, payload)
            raise ValueError(f"Unknown command: {cmd}")

    def shutdown(self) -> None:
        for name, proc in (("LM", self.lm_proc), ("Native", self.native_proc)):
            if proc is not None and proc.poll() is None:
                try:
                    if proc.stdin:
                        proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                        proc.stdin.flush()
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.terminate()
                        proc.wait(timeout=3)
                    except Exception:
                        proc.kill()
                _log(f"{name} worker stopped.")
        self.lm_proc = None
        self.native_proc = None


def main() -> None:
    parser = argparse.ArgumentParser(description="Persistent JSON-lines coordinator for GSLM2-Chat.")
    parser.add_argument("--adapter", type=str, default="")
    parser.add_argument("--model-dir", type=str, default="")
    args = parser.parse_args()

    engine = GSLM2Engine(adapter_path=args.adapter, model_dir=args.model_dir)

    def _handle_sig(_signum, _frame):
        engine.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    try:
        info = engine.start()
        sys.stdout.write(json.dumps(info) + "\n")
        sys.stdout.flush()

        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                if req.get("cmd") == "shutdown":
                    engine.shutdown()
                    sys.stdout.write(json.dumps({"ok": True, "cmd": "shutdown"}) + "\n")
                    sys.stdout.flush()
                    break
                resp = engine.request(req)
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
            except Exception as exc:
                _log(f"ERROR: {exc}")
                sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}) + "\n")
                sys.stdout.flush()
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
