import json
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path
from typing import List, Optional, Tuple

from loguru import logger as eval_logger
from tqdm import tqdm

from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model


def _as_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _infer_task_type(task_name: str) -> str:
    lowered = task_name.lower()
    if "mcq" in lowered:
        return "mcq"
    if "scq" in lowered:
        return "scq"
    if "tf" in lowered:
        return "tf"
    return "unknown"


def _normalize_runner_payload(payload) -> str:
    """Convert a runner payload into the string expected by task parsers."""
    if isinstance(payload, str):
        return payload.strip()

    if isinstance(payload, dict):
        for key in ("text", "output", "response", "prediction"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return json.dumps(payload, ensure_ascii=False)

    return json.dumps(payload, ensure_ascii=False)


@register_model("streaming_external")
class StreamingExternal(lmms):
    """Adapter for external online-video runners.

    The runner is responsible for model-specific streaming inference. This
    lmms-eval model writes one request JSON per sample, calls the runner, then
    returns the runner's final text/JSON to the existing task scorers.
    """

    def __init__(
        self,
        runner: str,
        model_path: str = "",
        python: str = "python",
        stream_fps: float = 1.0,
        tick_seconds: float = 1.0,
        timeout: int = 0,
        extra_args: str = "",
        tmp_dir: str = "/mnt/users/fengbailong-20250924/streaming_service_eval/tmp",
        keep_requests: bool = True,
        fail_on_error: bool = True,
        persistent_runner: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        self.runner = str(runner)
        self.model_path = str(model_path)
        self.python = str(python)
        self.stream_fps = _as_float(stream_fps, 1.0)
        self.tick_seconds = _as_float(tick_seconds, 1.0)
        self.timeout = _as_int(timeout, 0)
        self.extra_args = shlex.split(str(extra_args)) if extra_args else []
        self.tmp_dir = Path(tmp_dir)
        self.keep_requests = _as_bool(keep_requests, True)
        self.fail_on_error = _as_bool(fail_on_error, True)
        self.persistent_runner = _as_bool(persistent_runner, False)
        self._persistent_process = None
        self._persistent_stderr_handle = None
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

        if not self.runner:
            raise ValueError("streaming_external requires model_args runner=/path/to/runner.py")
        if not Path(self.runner).exists():
            raise FileNotFoundError(f"Streaming runner does not exist: {self.runner}")

    def _base_command(self) -> List[str]:
        command = [
            self.python,
            self.runner,
            "--model-path",
            self.model_path,
            "--stream-fps",
            str(self.stream_fps),
            "--tick-seconds",
            str(self.tick_seconds),
        ]
        command.extend(self.extra_args)
        return command

    def _request_paths(self, task: str, split: str, doc_id) -> Tuple[Path, Path]:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        safe_task = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in task)
        stem = f"{timestamp}_{safe_task}_{split}_{doc_id}"
        return self.tmp_dir / f"{stem}.request.json", self.tmp_dir / f"{stem}.output.json"

    def _build_request_payload(
        self,
        context: str,
        gen_kwargs: dict,
        visuals: List[str],
        doc: dict,
        doc_id,
        task: str,
        split: str,
    ) -> dict:
        return {
            "task": task,
            "task_type": _infer_task_type(task),
            "split": split,
            "doc_id": doc_id,
            "doc": doc,
            "prompt": context,
            "generation_kwargs": gen_kwargs or {},
            "visuals": visuals,
            "video_path": visuals[0] if visuals else None,
            "model_path": self.model_path,
            "stream_fps": self.stream_fps,
            "tick_seconds": self.tick_seconds,
            "protocol": {
                "mcq": "Return final selected letters only, for example AB.",
                "scq": "Return JSON {\"option\":\"A\",\"time\":\"HH:MM:SS\"}; time is the first response time.",
                "tf": "Return JSON {\"answer\":true,\"time\":\"HH:MM:SS\"} for true, or {\"answer\":false} for false.",
            },
        }

    def _run_external(self, request_path: Path, output_path: Path) -> str:
        command = self._base_command() + [
            "--request",
            str(request_path),
            "--output",
            str(output_path),
        ]

        timeout = None if self.timeout <= 0 else self.timeout
        completed = subprocess.run(
            command,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )

        if completed.returncode != 0:
            message = (
                f"Streaming runner failed with code {completed.returncode}: {' '.join(command)}\n"
                f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
            )
            if self.fail_on_error:
                raise RuntimeError(message)
            eval_logger.error(message)
            return ""

        if output_path.exists():
            raw = output_path.read_text(encoding="utf-8").strip()
        else:
            raw = completed.stdout.strip()

        if raw == "":
            return ""

        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return raw

        return _normalize_runner_payload(payload)

    def _start_persistent(self) -> subprocess.Popen:
        if self._persistent_process is not None and self._persistent_process.poll() is None:
            return self._persistent_process

        command = self._base_command() + ["--persistent"]
        stderr_path = self.tmp_dir / "persistent_runner.stderr.log"
        self._persistent_stderr_handle = stderr_path.open("a", encoding="utf-8")
        self._persistent_process = subprocess.Popen(
            command,
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._persistent_stderr_handle,
            bufsize=1,
        )
        return self._persistent_process

    def _run_external_persistent(self, request_path: Path, output_path: Path) -> str:
        process = self._start_persistent()
        assert process.stdin is not None
        assert process.stdout is not None

        payload = {
            "request": str(request_path),
            "output": str(output_path),
        }
        process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        process.stdin.flush()

        line = process.stdout.readline()
        if line == "":
            stderr_path = self.tmp_dir / "persistent_runner.stderr.log"
            message = (
                f"Persistent streaming runner exited unexpectedly with code {process.poll()}.\n"
                f"See stderr log: {stderr_path}"
            )
            if self.fail_on_error:
                raise RuntimeError(message)
            eval_logger.error(message)
            return ""

        try:
            reply = json.loads(line)
        except json.JSONDecodeError:
            if self.fail_on_error:
                raise RuntimeError(f"Persistent streaming runner returned non-JSON line: {line}")
            eval_logger.error(f"Persistent streaming runner returned non-JSON line: {line}")
            return ""

        if reply.get("ok") is not True:
            message = reply.get("error") or json.dumps(reply, ensure_ascii=False)
            if self.fail_on_error:
                raise RuntimeError(f"Persistent streaming runner failed: {message}")
            eval_logger.error(f"Persistent streaming runner failed: {message}")
            return ""

        raw = reply.get("result", "")
        if raw == "" and output_path.exists():
            raw = output_path.read_text(encoding="utf-8").strip()

        if raw == "":
            return ""

        try:
            runner_payload = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            return str(raw).strip()

        return _normalize_runner_payload(runner_payload)

    def _stop_persistent(self) -> None:
        process = self._persistent_process
        self._persistent_process = None
        if process is None:
            return
        try:
            if process.poll() is None:
                try:
                    if process.stdin is not None:
                        process.stdin.write(json.dumps({"quit": True}) + "\n")
                        process.stdin.flush()
                except Exception:
                    pass
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
        finally:
            if self._persistent_stderr_handle is not None:
                self._persistent_stderr_handle.close()
                self._persistent_stderr_handle = None

    def generate_until(self, requests) -> List[str]:
        responses = []
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Streaming External")

        for context, gen_kwargs, doc_to_visual, doc_id, task, split in [reg.args for reg in requests]:
            doc = self.task_dict[task][split][doc_id]
            raw_visuals = doc_to_visual(doc)
            if raw_visuals is None:
                visuals = []
            elif isinstance(raw_visuals, list):
                visuals = [str(x) for x in raw_visuals]
            else:
                visuals = [str(raw_visuals)]

            request_path, output_path = self._request_paths(task, split, doc_id)
            payload = self._build_request_payload(context, gen_kwargs, visuals, doc, doc_id, task, split)
            request_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

            if self.persistent_runner:
                response = self._run_external_persistent(request_path, output_path)
            else:
                response = self._run_external(request_path, output_path)
            responses.append(response)
            self.cache_hook.add_partial("generate_until", (context, gen_kwargs), response)

            if not self.keep_requests:
                for path in (request_path, output_path):
                    try:
                        path.unlink()
                    except FileNotFoundError:
                        pass

            pbar.update(1)

        pbar.close()
        self._stop_persistent()
        return responses

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        return [(0.0, False)] * len(requests)

    def generate_until_multi_round(self, requests) -> List[str]:
        return self.generate_until(requests)
