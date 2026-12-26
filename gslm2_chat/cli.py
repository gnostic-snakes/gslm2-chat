"""Cross-platform terminal voice chat CLI for GSLM2-Chat.

Supports native Linux (direct in-process GSLM2Engine) and Windows (spawns server.py inside WSL2
while capturing microphone audio and playing replies natively via sounddevice).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 16000
UNIT_OFFSET = 2
USER_TOKEN = 258
ASSISTANT_TOKEN = 259
EOT_TOKEN = 260


def to_wsl_path(p: Path) -> str:
    resolved = str(p.resolve())
    if len(resolved) >= 2 and resolved[1] == ":":
        drive = resolved[0].lower()
        rest = resolved[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return resolved


def pick_input_device(device_arg: str | None) -> int | None:
    if device_arg is None or device_arg.strip() == "":
        return None
    if device_arg.isdigit():
        return int(device_arg)
    needle = device_arg.lower()
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0 and needle in dev["name"].lower():
            return idx
    return None


def record_until_enter(device: int | None) -> np.ndarray:
    frames: list[np.ndarray] = []
    stop_event = threading.Event()

    def _cb(indata, _frames, _time_info, _status):
        if not stop_event.is_set():
            frames.append(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", device=device, callback=_cb):
        print("  [REC] Speaking... press ENTER to stop.", flush=True)
        input()
        stop_event.set()

    if not frames:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(frames, axis=0).reshape(-1)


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


class _SubprocessClient:
    def __init__(self, cmd: list[str]) -> None:
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        threading.Thread(target=self._drain_stderr, daemon=True).start()
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Server exited before becoming ready.")
        self.ready_info = json.loads(line)

    def _drain_stderr(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            sys.stderr.write(line)
            sys.stderr.flush()

    def request(self, payload: dict) -> dict:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Server disconnected.")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "Unknown server error"))
        return resp

    def shutdown(self) -> None:
        try:
            self.request({"cmd": "shutdown"})
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description="Terminal push-to-talk speech chat for GSLM2-Chat.")
    parser.add_argument("--adapter", type=str, default="", help="Path to Chat-SFT adapter_best.pt")
    parser.add_argument("--no-adapter", action="store_true", help="Run base GSLM2 without Chat-SFT adapter")
    parser.add_argument("--model-dir", type=str, default="")
    parser.add_argument("--device", type=str, default="", help="Input microphone device name or index")
    parser.add_argument("--wsl-distro", type=str, default="Ubuntu", help="WSL distro name on Windows")
    parser.add_argument("--temperature", type=float, default=1.05)
    parser.add_argument("--top-p", type=float, default=0.90)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--max-seconds", type=float, default=18.0)
    parser.add_argument("--seed", type=int, default=-1)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    is_win = platform.system().lower().startswith("win")
    convo_dir = repo_root / "conversations" / f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    convo_dir.mkdir(parents=True, exist_ok=True)

    adapter_arg = "" if args.no_adapter else args.adapter
    if not adapter_arg and not args.no_adapter:
        for cand in (
            repo_root / "checkpoints" / "gslm2-6.5b-chat-lora" / "adapter_best.pt",
            repo_root / "checkpoints" / "gslm2-chat" / "adapter_best.pt",
        ):
            if cand.exists():
                adapter_arg = str(cand)
                break

    if is_win:
        server_wsl = to_wsl_path(repo_root / "gslm2_chat" / "server.py")
        cmd = [
            "wsl",
            "-d",
            args.wsl_distro,
            "--",
            "bash",
            "-lc",
            (
                f"PY=$(command -v '{to_wsl_path(repo_root / '.venv_native/bin/python')}' "
                f"|| ls $HOME/micromamba/envs/gslm2/bin/python $HOME/conda/envs/gslm2/bin/python 2>/dev/null | head -n1); "
                f"exec \"$PY\" -u '{server_wsl}'"
                + (f" --adapter '{to_wsl_path(Path(adapter_arg))}'" if adapter_arg else "")
                + (f" --model-dir '{to_wsl_path(Path(args.model_dir))}'" if args.model_dir else "")
            ),
        ]
        client = _SubprocessClient(cmd)
        ready = client.ready_info
    else:
        sys.path.insert(0, str(repo_root))
        from gslm2_chat.paths import get_default_adapter_path
        from gslm2_chat.server import GSLM2Engine

        if not adapter_arg and not args.no_adapter:
            d = get_default_adapter_path()
            adapter_arg = str(d) if d else ""
        client = GSLM2Engine(adapter_path=adapter_arg, model_dir=args.model_dir)
        ready = client.start()

    chat_mode = bool(ready.get("lm", {}).get("chat_mode", False))
    in_dev = pick_input_device(args.device)
    print(f"\n=== GSLM2-Chat CLI ({'CHAT-SFT' if chat_mode else 'BASE'}) ===")
    print(f"Session dir: {convo_dir}")
    print("Commands: [ENTER]=talk  |  r=retry  |  u=undo  |  reset  |  q=quit\n")

    turns: list[dict] = []
    hist_dedup: list[list[int]] = [[] for _ in range(6)]
    hist_full: list[list[int]] = [[] for _ in range(6)]
    hist_lm_ids: list[list[int]] = [[] for _ in range(6)]

    def _rebuild() -> None:
        nonlocal hist_dedup, hist_full, hist_lm_ids
        hist_dedup = [[] for _ in range(6)]
        hist_full = [[] for _ in range(6)]
        hist_lm_ids = [[] for _ in range(6)]
        for t in turns:
            for s in range(6):
                hist_dedup[s].extend(t["u_dedup"][s] + t["a_dedup"][s])
                hist_full[s].extend(t["u_full"][s] + t["a_full"][s])
                hist_lm_ids[s].extend(
                    [USER_TOKEN]
                    + [u + UNIT_OFFSET for u in t["u_dedup"][s]]
                    + [ASSISTANT_TOKEN]
                    + [u + UNIT_OFFSET for u in t["a_dedup"][s]]
                    + [EOT_TOKEN]
                )

    def _path_for_server(p: Path) -> str:
        return to_wsl_path(p) if is_win else str(p)

    try:
        while True:
            cmd_in = input(f"[Turn {len(turns) + 1}] > ").strip().lower()
            if cmd_in in ("q", "quit", "exit"):
                break
            if cmd_in == "reset":
                turns.clear()
                _rebuild()
                print("  Context cleared.\n")
                continue
            if cmd_in == "u":
                if turns:
                    turns.pop()
                    _rebuild()
                    print("  Undid last turn.\n")
                continue

            if cmd_in == "r":
                if not turns:
                    print("  Nothing to retry.\n")
                    continue
                last = turns.pop()
                _rebuild()
                turn_idx = last["turn"]
                u_dedup, u_full = last["u_dedup"], last["u_full"]
                user_wav = Path(last["user_wav"])
                ai_wav = Path(last["ai_wav"])
            else:
                turn_idx = (turns[-1]["turn"] + 1) if turns else 1
                raw_wav = convo_dir / f"turn_{turn_idx:02d}_raw.wav"
                user_wav = convo_dir / f"turn_{turn_idx:02d}_user.wav"
                ai_wav = convo_dir / f"turn_{turn_idx:02d}_ai.wav"
                audio = record_until_enter(in_dev)
                if len(audio) < int(0.3 * SAMPLE_RATE):
                    print("  Too short, try again.\n")
                    continue
                sf.write(raw_wav, audio, SAMPLE_RATE)
                enc = client.request(
                    {
                        "cmd": "encode",
                        "audio_path": _path_for_server(raw_wav),
                        "out_wav": _path_for_server(user_wav),
                        "trim_silence": True,
                    }
                )
                raw_wav.unlink(missing_ok=True)
                u_dedup, u_full = enc["dedup_streams"], enc["full_streams"]

            prompt_dedup = [hist_dedup[s] + u_dedup[s] for s in range(6)]
            prompt_full = [hist_full[s] + u_full[s] for s in range(6)]
            gen_req = {
                "cmd": "generate",
                "steps": args.steps,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "temp_anneal": 0.5,
                "seed": -1 if cmd_in == "r" else args.seed,
            }
            if chat_mode:
                gen_req["prompt_lm_ids"] = [
                    hist_lm_ids[s] + [USER_TOKEN] + [u + UNIT_OFFSET for u in u_dedup[s]] + [ASSISTANT_TOKEN]
                    for s in range(6)
                ]
            else:
                gen_req["prompt_dedup"] = prompt_dedup

            gen = client.request(gen_req)
            voc = client.request(
                {
                    "cmd": "vocode",
                    "context_dedup": prompt_dedup,
                    "context_full": prompt_full,
                    "reply_dedup": gen["reply_dedup"],
                    "out_wav": _path_for_server(ai_wav),
                    "max_seconds": args.max_seconds,
                    "snap_to_pause": not (chat_mode and gen.get("hit_eot", False)),
                }
            )
            turns.append(
                {
                    "turn": turn_idx,
                    "user_wav": str(user_wav),
                    "ai_wav": str(ai_wav),
                    "u_dedup": u_dedup,
                    "u_full": u_full,
                    "a_dedup": voc["reply_dedup"],
                    "a_full": voc["reply_full"],
                }
            )
            _rebuild()
            print(
                f"  [AI] {voc['duration_seconds']:.2f}s | {gen['steps']} steps | "
                f"eot={gen.get('hit_eot')} | {gen['elapsed_seconds']:.2f}s | seed={gen['seed']}"
            )
            reply_audio, sr = sf.read(ai_wav, dtype="float32")
            sd.play(reply_audio, sr)
            sd.wait()
    finally:
        client.shutdown()


if __name__ == "__main__":
    main()
