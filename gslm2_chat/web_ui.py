"""Nearfield Signal local Web UI + REST API for GSLM2-Chat.

Runs in the native Python env (gslm2 / .venv_native) and manages the persistent
GSLM2Engine (CPU SpidR 2.0 + Vocoder worker, GPU GSLM2-6.5B LM worker) in-process.
Works identically on Linux, Windows (via WSL2 localhost forwarding), and RunPod.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gslm2_chat.paths import get_conversations_dir, get_default_adapter_path  # noqa: E402
from gslm2_chat.server import GSLM2Engine  # noqa: E402

SAMPLE_RATE = 16000
UNIT_OFFSET = 2
USER_TOKEN = 258
ASSISTANT_TOKEN = 259
EOT_TOKEN = 260
STATIC_DIR = Path(__file__).resolve().parent / "static"


def crossfade_concat(a: np.ndarray, b: np.ndarray, fade_samples: int = 320) -> np.ndarray:
    if len(a) == 0:
        return b
    if len(b) == 0:
        return a
    fade = min(fade_samples, len(a) // 4, len(b) // 4)
    if fade <= 0:
        return np.concatenate([a, b])
    ramp_out = np.linspace(1.0, 0.0, fade, dtype=np.float32)
    ramp_in = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    mid = a[-fade:] * ramp_out + b[:fade] * ramp_in
    return np.concatenate([a[:-fade], mid, b[fade:]])


def stitch_conversation(turns: list[dict], out_path: Path) -> None:
    if not turns:
        if out_path.exists():
            out_path.unlink(missing_ok=True)
        return
    combined = np.zeros(0, dtype=np.float32)
    pause = np.zeros(int(0.18 * SAMPLE_RATE), dtype=np.float32)
    for t in turns:
        u_data, _ = sf.read(t["user_wav_path"], dtype="float32")
        a_data, _ = sf.read(t["ai_wav_path"], dtype="float32")
        if u_data.ndim > 1:
            u_data = u_data.mean(axis=1)
        if a_data.ndim > 1:
            a_data = a_data.mean(axis=1)
        if len(combined) > 0:
            combined = np.concatenate([combined, pause])
        combined = crossfade_concat(combined, u_data, fade_samples=240)
        combined = crossfade_concat(combined, a_data, fade_samples=320)
    sf.write(out_path, combined, SAMPLE_RATE)


class SettingsPatch(BaseModel):
    temperature: float | None = None
    top_p: float | None = None
    temp_anneal: float | None = None
    steps: int | None = None
    max_seconds: float | None = None
    min_steps: int | None = None
    seed: int | None = None
    snap_to_pause: bool | None = None
    trim_silence: bool | None = None


class ChatAppState:
    def __init__(self, adapter_path: str, model_dir: str, conversations_root: Path) -> None:
        self.engine = GSLM2Engine(adapter_path=adapter_path, model_dir=model_dir)
        self.conversations_root = conversations_root
        self.conversations_root.mkdir(parents=True, exist_ok=True)

        self.ready = False
        self.boot_stage = "INITIALIZING WORKERS"
        self.boot_error: str | None = None
        self.busy = False
        self.busy_stage = ""
        self.ready_info: dict[str, Any] = {}
        self.chat_mode = False
        self.max_context_steps = 4095

        self.settings: dict[str, Any] = {
            "temperature": 1.05,
            "top_p": 0.90,
            "temp_anneal": 0.50,
            "steps": 240,
            "max_seconds": 18.0,
            "min_steps": 12,
            "seed": -1,
            "snap_to_pause": False,
            "trim_silence": True,
        }

        self._lock = threading.Lock()
        self.session_id = ""
        self.session_dir = Path()
        self.turns: list[dict[str, Any]] = []
        self.history_dedup: list[list[int]] = [[] for _ in range(6)]
        self.history_full: list[list[int]] = [[] for _ in range(6)]
        self.history_lm_ids: list[list[int]] = [[] for _ in range(6)]
        self.new_session()

    def start_background(self) -> None:
        def _boot() -> None:
            try:
                self.boot_stage = "LOADING SPIDR 2.0 + GSLM2-6.5B"
                info = self.engine.start()
                self.ready_info = info
                lm = info.get("lm", {})
                self.chat_mode = bool(lm.get("chat_mode", False))
                self.max_context_steps = int(lm.get("max_context_steps", 4095))
                if not self.chat_mode:
                    self.settings["steps"] = 140
                    self.settings["snap_to_pause"] = True
                self.ready = True
                self.boot_stage = "SIGNAL READY"
            except Exception as exc:
                self.boot_error = str(exc)
                self.boot_stage = "BOOT FAILED"
                print(f"[WebUI] Boot error: {exc}", file=sys.stderr, flush=True)

        threading.Thread(target=_boot, daemon=True).start()

    def new_session(self) -> None:
        self.session_id = f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.session_dir = self.conversations_root / self.session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.turns = []
        self.history_dedup = [[] for _ in range(6)]
        self.history_full = [[] for _ in range(6)]
        self.history_lm_ids = [[] for _ in range(6)]

    def _rebuild_history(self) -> None:
        self.history_dedup = [[] for _ in range(6)]
        self.history_full = [[] for _ in range(6)]
        self.history_lm_ids = [[] for _ in range(6)]
        for t in self.turns:
            for s in range(6):
                self.history_dedup[s].extend(t["user_dedup"][s])
                self.history_dedup[s].extend(t["ai_dedup"][s])
                self.history_full[s].extend(t["user_full"][s])
                self.history_full[s].extend(t["ai_full"][s])
                self.history_lm_ids[s].append(USER_TOKEN)
                self.history_lm_ids[s].extend([u + UNIT_OFFSET for u in t["user_dedup"][s]])
                self.history_lm_ids[s].append(ASSISTANT_TOKEN)
                self.history_lm_ids[s].extend([u + UNIT_OFFSET for u in t["ai_dedup"][s]])
                self.history_lm_ids[s].append(EOT_TOKEN)

    def _save_session_json(self) -> None:
        meta = {
            "session_id": self.session_id,
            "chat_mode": self.chat_mode,
            "settings": self.settings,
            "turns": [
                {
                    "turn": t["turn"],
                    "user_wav": t["user_wav_path"],
                    "ai_wav": t["ai_wav_path"],
                    "user_duration_s": t["user_duration_s"],
                    "ai_duration_s": t["ai_duration_s"],
                    "user_steps": t["user_steps"],
                    "ai_steps": t["ai_steps"],
                    "seed": t["seed"],
                    "hit_eot": t["hit_eot"],
                    "encode_s": t["encode_s"],
                    "generate_s": t["generate_s"],
                    "vocode_s": t["vocode_s"],
                    "steps_per_sec": t["steps_per_sec"],
                }
                for t in self.turns
            ],
        }
        (self.session_dir / "session.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def _trim_oldest_turns_if_needed(self, next_user_steps: int) -> bool:
        budget = self.max_context_steps - int(self.settings["steps"]) - next_user_steps - 16
        trimmed = False
        while self.turns and self.current_context_steps() > max(256, budget):
            self.turns.pop(0)
            self._rebuild_history()
            trimmed = True
        return trimmed

    def current_context_steps(self) -> int:
        return len(self.history_lm_ids[0]) if self.chat_mode else len(self.history_dedup[0])

    def _public_turn(self, t: dict[str, Any]) -> dict[str, Any]:
        return {
            "turn": t["turn"],
            "user_audio_url": f"/api/audio/{self.session_id}/{Path(t['user_wav_path']).name}",
            "ai_audio_url": f"/api/audio/{self.session_id}/{Path(t['ai_wav_path']).name}",
            "user_duration_s": t["user_duration_s"],
            "ai_duration_s": t["ai_duration_s"],
            "user_steps": t["user_steps"],
            "ai_steps": t["ai_steps"],
            "seed": t["seed"],
            "hit_eot": t["hit_eot"],
            "encode_s": t["encode_s"],
            "generate_s": t["generate_s"],
            "vocode_s": t["vocode_s"],
            "steps_per_sec": t["steps_per_sec"],
        }

    def status_dict(self) -> dict[str, Any]:
        lm = self.ready_info.get("lm", {})
        return {
            "ready": self.ready,
            "boot_stage": self.boot_stage,
            "boot_error": self.boot_error,
            "busy": self.busy,
            "busy_stage": self.busy_stage,
            "chat_mode": self.chat_mode,
            "device": lm.get("device", "unknown"),
            "vram_alloc_mb": lm.get("vram_alloc_mb", 0),
            "vram_free_mb": lm.get("vram_free_mb", 0),
            "load_seconds": self.ready_info.get("total_load_seconds", 0),
            "max_context_steps": self.max_context_steps,
            "context_steps": self.current_context_steps(),
            "session_id": self.session_id,
            "has_conversation_wav": (self.session_dir / "conversation.wav").exists(),
            "settings": self.settings,
            "turns": [self._public_turn(t) for t in self.turns],
        }

    def run_turn_from_audio_file(self, raw_audio_path: Path) -> dict[str, Any]:
        if not self.ready:
            raise RuntimeError("Models are still loading.")
        with self._lock:
            self.busy = True
            try:
                turn_idx = (self.turns[-1]["turn"] + 1) if self.turns else 1
                user_wav = self.session_dir / f"turn_{turn_idx:02d}_user.wav"
                ai_wav = self.session_dir / f"turn_{turn_idx:02d}_ai.wav"

                self.busy_stage = "ENCODING SPIDR 2.0"
                enc = self.engine.request(
                    {
                        "cmd": "encode",
                        "audio_path": str(raw_audio_path),
                        "out_wav": str(user_wav),
                        "trim_silence": bool(self.settings["trim_silence"]),
                        "pad_end_sec": 0.22,
                    }
                )
                user_dedup = enc["dedup_streams"]
                user_full = enc["full_streams"]
                return self._generate_and_commit(
                    turn_idx=turn_idx,
                    user_wav=user_wav,
                    ai_wav=ai_wav,
                    user_dedup=user_dedup,
                    user_full=user_full,
                    user_duration_s=enc["duration_seconds"],
                    encode_s=enc["elapsed_seconds"],
                )
            finally:
                self.busy = False
                self.busy_stage = ""

    def retry_last_turn(self) -> dict[str, Any]:
        if not self.ready:
            raise RuntimeError("Models are still loading.")
        with self._lock:
            if not self.turns:
                raise ValueError("No previous turn to retry.")
            self.busy = True
            try:
                last = self.turns.pop()
                self._rebuild_history()
                return self._generate_and_commit(
                    turn_idx=last["turn"],
                    user_wav=Path(last["user_wav_path"]),
                    ai_wav=Path(last["ai_wav_path"]),
                    user_dedup=last["user_dedup"],
                    user_full=last["user_full"],
                    user_duration_s=last["user_duration_s"],
                    encode_s=last["encode_s"],
                    force_random_seed=True,
                )
            finally:
                self.busy = False
                self.busy_stage = ""

    def _generate_and_commit(
        self,
        *,
        turn_idx: int,
        user_wav: Path,
        ai_wav: Path,
        user_dedup: list[list[int]],
        user_full: list[list[int]],
        user_duration_s: float,
        encode_s: float,
        force_random_seed: bool = False,
    ) -> dict[str, Any]:
        self._trim_oldest_turns_if_needed(len(user_dedup[0]))

        prompt_dedup = [self.history_dedup[s] + user_dedup[s] for s in range(6)]
        prompt_full = [self.history_full[s] + user_full[s] for s in range(6)]

        self.busy_stage = "GENERATING 6-STREAM LM"
        gen_req: dict[str, Any] = {
            "cmd": "generate",
            "steps": int(self.settings["steps"]),
            "temperature": float(self.settings["temperature"]),
            "top_p": float(self.settings["top_p"]),
            "temp_anneal": float(self.settings["temp_anneal"]),
            "min_steps": int(self.settings["min_steps"]),
            "seed": -1 if force_random_seed else int(self.settings["seed"]),
        }
        if self.chat_mode:
            prompt_lm_ids = [
                self.history_lm_ids[s]
                + [USER_TOKEN]
                + [u + UNIT_OFFSET for u in user_dedup[s]]
                + [ASSISTANT_TOKEN]
                for s in range(6)
            ]
            gen_req["prompt_lm_ids"] = prompt_lm_ids
        else:
            gen_req["prompt_dedup"] = prompt_dedup

        gen = self.engine.request(gen_req)
        reply_dedup = gen["reply_dedup"]
        hit_eot = bool(gen.get("hit_eot", False))

        self.busy_stage = "VOCODING HIFI-GAN"
        snap = False if (self.chat_mode and hit_eot) else bool(self.settings["snap_to_pause"])
        voc = self.engine.request(
            {
                "cmd": "vocode",
                "context_dedup": prompt_dedup,
                "context_full": prompt_full,
                "reply_dedup": reply_dedup,
                "out_wav": str(ai_wav),
                "max_seconds": float(self.settings["max_seconds"]),
                "snap_to_pause": snap,
            }
        )

        ai_dedup = voc["reply_dedup"]
        ai_full = voc["reply_full"]

        turn_record = {
            "turn": turn_idx,
            "user_wav_path": str(user_wav),
            "ai_wav_path": str(ai_wav),
            "user_dedup": user_dedup,
            "user_full": user_full,
            "ai_dedup": ai_dedup,
            "ai_full": ai_full,
            "user_duration_s": user_duration_s,
            "ai_duration_s": voc["duration_seconds"],
            "user_steps": len(user_dedup[0]),
            "ai_steps": len(ai_dedup[0]),
            "seed": gen["seed"],
            "hit_eot": hit_eot,
            "encode_s": encode_s,
            "generate_s": gen["elapsed_seconds"],
            "vocode_s": voc["elapsed_seconds"],
            "steps_per_sec": gen["steps_per_sec"],
        }
        self.turns.append(turn_record)
        self._rebuild_history()
        stitch_conversation(self.turns, self.session_dir / "conversation.wav")
        self._save_session_json()
        return self._public_turn(turn_record)

    def undo_last_turn(self) -> None:
        with self._lock:
            if not self.turns:
                return
            self.turns.pop()
            self._rebuild_history()
            stitch_conversation(self.turns, self.session_dir / "conversation.wav")
            self._save_session_json()

    def reset_session(self) -> None:
        with self._lock:
            self.new_session()


def create_app(adapter_path: str = "", model_dir: str = "") -> FastAPI:
    app = FastAPI(title="GSLM2-Chat // Nearfield Signal")
    state = ChatAppState(
        adapter_path=adapter_path,
        model_dir=model_dir,
        conversations_root=get_conversations_dir(),
    )

    @app.on_event("startup")
    def _startup() -> None:
        state.start_background()

    @app.on_event("shutdown")
    def _shutdown() -> None:
        state.engine.shutdown()

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        return state.status_dict()

    @app.post("/api/settings")
    def api_settings(patch: SettingsPatch) -> dict[str, Any]:
        data = patch.model_dump(exclude_none=True)
        for k, v in data.items():
            if k in state.settings:
                state.settings[k] = v
        return {"ok": True, "settings": state.settings}

    @app.post("/api/turn")
    async def api_turn(audio: UploadFile = File(...)) -> dict[str, Any]:
        if not state.ready:
            raise HTTPException(status_code=503, detail="Models are still loading.")
        if state.busy:
            raise HTTPException(status_code=409, detail="Already processing a turn.")
        suffix = Path(audio.filename or "input.wav").suffix or ".wav"
        raw_path = state.session_dir / f"upload_{int(time.time() * 1000)}{suffix}"
        content = await audio.read()
        if len(content) < 512:
            raise HTTPException(status_code=400, detail="Audio recording is empty or too short.")
        raw_path.write_bytes(content)
        try:
            turn = await asyncio.to_thread(state.run_turn_from_audio_file, raw_path)
            return {"ok": True, "turn": turn, "status": state.status_dict()}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            try:
                raw_path.unlink(missing_ok=True)
            except OSError:
                pass

    @app.post("/api/retry")
    async def api_retry() -> dict[str, Any]:
        if not state.ready:
            raise HTTPException(status_code=503, detail="Models are still loading.")
        try:
            turn = await asyncio.to_thread(state.retry_last_turn)
            return {"ok": True, "turn": turn, "status": state.status_dict()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/undo")
    def api_undo() -> dict[str, Any]:
        state.undo_last_turn()
        return {"ok": True, "status": state.status_dict()}

    @app.post("/api/reset")
    def api_reset() -> dict[str, Any]:
        state.reset_session()
        return {"ok": True, "status": state.status_dict()}

    @app.get("/api/audio/{session_id}/{filename}")
    def api_audio(session_id: str, filename: str) -> FileResponse:
        safe_session = Path(session_id).name
        safe_name = Path(filename).name
        path = state.conversations_root / safe_session / safe_name
        if not path.exists() or not path.is_file():
            raise HTTPException(status_code=404, detail="Audio file not found.")
        return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @app.get("/api/conversation/{session_id}")
    def api_conversation(session_id: str) -> FileResponse:
        safe_session = Path(session_id).name
        path = state.conversations_root / safe_session / "conversation.wav"
        if not path.exists():
            raise HTTPException(status_code=404, detail="No conversation audio yet.")
        return FileResponse(
            path,
            media_type="audio/wav",
            filename=f"{safe_session}.wav",
            headers={"Cache-Control": "no-store"},
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the GSLM2-Chat Nearfield Signal Web UI.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--adapter", type=str, default="", help="Path to adapter_best.pt (auto-detected if omitted)")
    parser.add_argument("--no-adapter", action="store_true", help="Run base GSLM2 without Chat-SFT adapter")
    parser.add_argument("--model-dir", type=str, default="", help="Optional base GSLM2 checkpoint directory override")
    args = parser.parse_args()

    adapter_path = ""
    if not args.no_adapter:
        if args.adapter:
            adapter_path = args.adapter
        else:
            default_ad = get_default_adapter_path()
            if default_ad is not None:
                adapter_path = str(default_ad)

    print(f"[WebUI] Starting Nearfield Signal UI at http://{args.host}:{args.port}", file=sys.stderr, flush=True)
    if adapter_path:
        print(f"[WebUI] Chat-SFT adapter: {adapter_path}", file=sys.stderr, flush=True)
    else:
        print("[WebUI] Mode: Base GSLM2 (no adapter)", file=sys.stderr, flush=True)

    app = create_app(adapter_path=adapter_path, model_dir=args.model_dir)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
