"""Stdlib-only JSON-RPC process boundary for isolated simulation episodes.

Heavy simulator runtimes (such as MuJoCo/RoboCasa, OmniGibson/Isaac Sim,
Habitat-Sim, and Habitat-GS) frequently require dedicated Python environments,
containers, or GPU hosts separate from the Thea Harness process, and their
EGL / OpenGL / Isaac rendering contexts are thread-affine.

This module provides one benchmark-neutral, loopback-first transport so any
:class:`SimulationEpisode` can run out-of-process without ``pickle`` or
simulator imports on the Harness side:

- :class:`SimulationRpcServer` exposes one ``SimulationEpisode`` over
  ``POST /rpc`` using strict JSON serialization, loopback binding by default,
  optional Bearer-token authentication, and atomic timeout cancellation so
  timed-out write requests never execute later.
- Calling :meth:`SimulationRpcServer.serve_forever` dispatches every episode
  call onto the calling (simulator-owning) thread, preserving EGL/OpenGL/Isaac
  thread affinity.
- :class:`RemoteSimulationEpisode` implements :class:`SimulationEpisode` over
  stdlib ``urllib.request``.
- :func:`project_remote_observation` converts the JSON-serialized visual frames
  and optional ``base_clearance`` back into :class:`harness.Observation`.
"""

from __future__ import annotations

import base64
import hmac
import ipaddress
import json
import math
import queue
import threading
import time
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse
from urllib.request import ProxyHandler, Request, build_opener

from harness.world.observation import Observation, VisualEvidence

from thea_simulation.adapters._common import parse_base_clearance
from thea_simulation.runtime import (
    SimulationEpisode,
    SimulationObservationProjector,
    SimulationTransition,
)

DEFAULT_MAX_REQUEST_BYTES = 1_048_576
DEFAULT_DISPATCH_TIMEOUT_SECONDS = 60.0
_STOP_SENTINEL = object()


class _QueuedCommand:
    """One queued RPC request with atomic claim/cancel coordination.

    Prevents a timed-out HTTP request from mutating the simulator after the
    client has already received a 504 timeout response.
    """

    __slots__ = ("answer", "deadline", "payload", "_lock", "_state", "_timed_out")

    def __init__(
        self,
        payload: Mapping[str, Any],
        *,
        deadline: float,
    ) -> None:
        self.payload = payload
        self.deadline = deadline
        self.answer: queue.Queue[tuple[int, dict[str, Any]]] = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._state = "pending"
        self._timed_out = False

    def try_claim(self) -> bool:
        """Atomically claim execution iff still pending and before deadline."""
        with self._lock:
            if self._state != "pending" or time.monotonic() >= self.deadline:
                self._state = "cancelled"
                return False
            self._state = "running"
            return True

    def cancel(self) -> bool:
        """Cancel before execution begins; returns True if cancelled pre-start."""
        with self._lock:
            if self._state == "pending":
                self._state = "cancelled"
                return True
            self._timed_out = True
            return False

    def finish_ok(self) -> bool:
        """Mark execution complete; returns False if the caller already timed out."""
        with self._lock:
            if self._timed_out:
                return False
            self._state = "completed"
            return True


def _is_loopback_ip(address: str) -> bool:
    try:
        return ipaddress.ip_address(str(address).strip()).is_loopback
    except ValueError:
        return False


def _format_http_url(host: str, port: int) -> str:
    host_str = str(host).strip()
    if ":" in host_str and not (host_str.startswith("[") and host_str.endswith("]")):
        return f"http://[{host_str}]:{port}/rpc"
    return f"http://{host_str}:{port}/rpc"


def _is_loopback_host(host: str) -> bool:
    normalized = str(host or "").strip().lower()
    if normalized == "localhost":
        return True
    return _is_loopback_ip(normalized)


def project_remote_observation(
    raw_observation: Mapping[str, Any],
    turn: int,
) -> Observation:
    """Project a JSON-RPC remote observation payload into ``harness.Observation``."""
    raw_visuals = raw_observation.get("visuals")
    if not isinstance(raw_visuals, list) or not raw_visuals:
        raise ValueError("Remote observation payload contains no visual frames")

    visuals: list[VisualEvidence] = []
    for item in raw_visuals:
        if not isinstance(item, Mapping):
            raise TypeError("Each remote visual frame must be a mapping")
        name = str(item.get("name") or "").strip()
        data_b64 = item.get("data_b64")
        if not name or not isinstance(data_b64, str) or not data_b64.strip():
            raise ValueError(
                "Each remote visual frame requires non-empty name and data_b64"
            )
        media_type = str(item.get("media_type") or "image/png").strip().lower()
        caption = str(item.get("caption") or f"Current remote {name} observation.")
        visuals.append(
            VisualEvidence.from_bytes(
                name,
                base64.b64decode(data_b64),
                media_type=media_type,
                caption=caption,
                freshness="current",
            )
        )

    clearance = parse_base_clearance(raw_observation.get("base_clearance"))
    provenance = str(raw_observation.get("provenance") or "remote-simulation").strip()
    summary = str(raw_observation.get("summary") or "").strip()
    return Observation(
        visuals=tuple(visuals),
        base_clearance=clearance,
        captured_at=turn,
        provenance=provenance,
        summary=summary,
    )


def _serialize_observation(
    raw_observation: Mapping[str, Any],
    projector: SimulationObservationProjector,
    *,
    turn: int,
) -> dict[str, Any]:
    projected = projector(raw_observation, turn)
    if not isinstance(projected, Observation):
        raise TypeError("observation_projector must return harness.Observation")
    visuals: list[dict[str, Any]] = []
    for item in projected.visuals:
        if item.data is None:
            raise ValueError(
                "SimulationRpcServer requires byte-backed VisualEvidence frames"
            )
        visuals.append(
            {
                "name": item.name,
                "media_type": item.media_type or "image/png",
                "caption": item.caption,
                "data_b64": base64.b64encode(item.data).decode("ascii"),
            }
        )
    payload: dict[str, Any] = {
        "provenance": projected.provenance,
        "summary": projected.summary,
        "captured_at": projected.captured_at,
        "visuals": visuals,
    }
    if projected.base_clearance is not None:
        payload["base_clearance"] = projected.base_clearance.as_dict()
    return payload


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


class SimulationRpcServer:
    """Serve one :class:`SimulationEpisode` over loopback HTTP JSON-RPC.

    Security and lifecycle guarantees:
    - Refuses non-loopback bind addresses unless ``allow_non_loopback=True``
      is explicitly opted into.
    - Supports optional Bearer-token authentication via ``auth_token`` for
      shared multi-user hosts.
    - Enforces single-lifecycle dispatch: each server instance creates a fresh
      command queue per run and refuses to start a second dispatcher if a
      previous dispatcher thread is still alive.
    - Atomically cancels timed-out queued commands before dispatch so a 504
      response never mutates the episode afterward.

    For thread-affine GPU simulators (MuJoCo/EGL, Isaac Sim, Habitat-Sim,
    Habitat-GS), construct the episode on the main thread and call
    :meth:`serve_forever` on that same thread so every simulator operation runs
    with the owning rendering context.
    """

    def __init__(
        self,
        episode: SimulationEpisode,
        *,
        observation_projector: SimulationObservationProjector,
        host: str = "127.0.0.1",
        port: int = 0,
        allow_reset: bool = True,
        allow_close: bool = True,
        allow_non_loopback: bool = False,
        auth_token: str | None = None,
        max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
        dispatch_timeout: float = DEFAULT_DISPATCH_TIMEOUT_SECONDS,
    ) -> None:
        normalized_host = str(host).strip() or "127.0.0.1"
        if not allow_non_loopback and not _is_loopback_host(normalized_host):
            raise ValueError(
                f"Refusing to bind SimulationRpcServer on non-loopback host "
                f"{normalized_host!r} without allow_non_loopback=True"
            )
        if max_request_bytes < 1024:
            raise ValueError("max_request_bytes must be at least 1024")
        if (
            isinstance(dispatch_timeout, bool)
            or not isinstance(dispatch_timeout, (int, float))
            or not math.isfinite(float(dispatch_timeout))
            or float(dispatch_timeout) <= 0
        ):
            raise ValueError("dispatch_timeout must be a finite positive number")
        normalized_token: str | None = None
        if auth_token is not None:
            normalized_token = str(auth_token).strip()
            if not normalized_token:
                raise ValueError("auth_token must not be empty when provided")

        self._episode = episode
        self._projector = observation_projector
        self._host = normalized_host
        self._port = int(port)
        self._allow_reset = bool(allow_reset)
        self._allow_close = bool(allow_close)
        self._allow_non_loopback = bool(allow_non_loopback)
        self._auth_token = normalized_token
        self._max_request_bytes = int(max_request_bytes)
        self._dispatch_timeout = float(dispatch_timeout)
        self._turn = 0
        self._state_lock = threading.Lock()
        self._commands: queue.Queue[Any] = queue.Queue()
        self._stop_event = threading.Event()
        self._server: ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self._dispatch_thread: threading.Thread | None = None
        self._serving = False
        self._desynchronized = False
        self._generation = 0

    @property
    def url(self) -> str:
        with self._state_lock:
            if self._server is None:
                raise RuntimeError("SimulationRpcServer is not bound")
            host, port = self._server.server_address[:2]
        return _format_http_url(str(host), int(port))

    def bind(self) -> str:
        """Bind the HTTP listener on a background thread without starting a worker.

        Pair with :meth:`serve_forever` on the simulator-owning main thread so
        callers can inspect :attr:`url` before entering the dispatch loop.
        """
        with self._state_lock:
            if self._dispatch_thread is not None and self._dispatch_thread.is_alive():
                raise RuntimeError(
                    "Cannot bind while a previous RPC dispatcher thread is still alive"
                )
            if self._server is not None:
                host, port = self._server.server_address[:2]
                return _format_http_url(str(host), int(port))
            stop_event = threading.Event()
            commands: queue.Queue[Any] = queue.Queue()
            generation = self._generation + 1
            server = ThreadingHTTPServer(
                (self._host, self._port),
                self._build_handler(commands, stop_event, generation),
            )
            bound_host, bound_port = server.server_address[:2]
            if not self._allow_non_loopback and not _is_loopback_ip(str(bound_host)):
                server.server_close()
                raise ValueError(
                    f"Resolved bind address {bound_host!r} for host {self._host!r} "
                    "is not loopback; pass allow_non_loopback=True to permit it"
                )
            self._generation = generation
            self._stop_event = stop_event
            self._commands = commands
            server.daemon_threads = True
            http_thread = threading.Thread(
                target=server.serve_forever,
                name="thea-simulation-rpc-http",
                daemon=True,
            )
            http_thread.start()
            self._server = server
            self._http_thread = http_thread
            return _format_http_url(str(bound_host), int(bound_port))

    def serve_forever(self) -> None:
        """Process all simulator RPC operations on the calling thread until stopped.

        This keeps EGL, OpenGL, Isaac Sim, and Habitat contexts on the exact
        thread that created the episode.
        """
        self.bind()
        with self._state_lock:
            if self._serving:
                raise RuntimeError("SimulationRpcServer is already serving")
            self._serving = True
            commands = self._commands
            stop_event = self._stop_event
            server = self._server
            generation = self._generation
        try:
            self._dispatch_loop(commands, stop_event, generation)
        finally:
            self._shutdown_http(expected_server=server)
            with self._state_lock:
                self._serving = False

    def start(self) -> str:
        """Bind HTTP and run a single dedicated background dispatcher thread."""
        url = self.bind()
        with self._state_lock:
            if self._serving or (
                self._dispatch_thread is not None and self._dispatch_thread.is_alive()
            ):
                raise RuntimeError("SimulationRpcServer is already serving")
            self._serving = True
            commands = self._commands
            stop_event = self._stop_event
            generation = self._generation

            def _run() -> None:
                try:
                    self._dispatch_loop(commands, stop_event, generation)
                finally:
                    with self._state_lock:
                        self._serving = False

            dispatch_thread = threading.Thread(
                target=_run,
                name="thea-simulation-rpc-dispatch",
                daemon=True,
            )
            dispatch_thread.start()
            self._dispatch_thread = dispatch_thread
        return url

    def stop(self) -> None:
        """Signal the dispatch loop to exit, cancel queued work, and close HTTP."""
        with self._state_lock:
            stop_event = self._stop_event
            commands = self._commands
            dispatch_thread = self._dispatch_thread
            server = self._server
        stop_event.set()
        commands.put(_STOP_SENTINEL)
        self._shutdown_http(expected_server=server)
        if (
            dispatch_thread is not None
            and dispatch_thread is not threading.current_thread()
        ):
            dispatch_thread.join(timeout=5.0)
            if not dispatch_thread.is_alive():
                with self._state_lock:
                    if self._dispatch_thread is dispatch_thread:
                        self._dispatch_thread = None

    def __enter__(self) -> SimulationRpcServer:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.stop()

    def _shutdown_http(
        self,
        *,
        expected_server: ThreadingHTTPServer | None = None,
    ) -> None:
        with self._state_lock:
            server = self._server
            if expected_server is not None and server is not expected_server:
                return
            http_thread = self._http_thread
            self._server = None
            self._http_thread = None
        if server is None:
            return
        server.shutdown()
        server.server_close()
        if http_thread is not None and http_thread is not threading.current_thread():
            http_thread.join(timeout=5.0)

    def _dispatch_loop(
        self,
        commands: queue.Queue[Any],
        stop_event: threading.Event,
        generation: int,
    ) -> None:
        while not stop_event.is_set():
            try:
                item = commands.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is _STOP_SENTINEL:
                break
            if not isinstance(item, _QueuedCommand):
                continue
            if not item.try_claim():
                continue
            try:
                result = self._dispatch(item.payload, item, generation)
                item.answer.put((200, {"ok": True, "result": result}))
            except Exception as exc:
                status = 403 if isinstance(exc, PermissionError) else 400
                item.answer.put(
                    (
                        status,
                        {
                            "ok": False,
                            "error": type(exc).__name__,
                            "message": str(exc)[:300],
                        },
                    )
                )

    def _mark_desynchronized(self, generation: int) -> None:
        with self._state_lock:
            if self._generation == generation:
                self._desynchronized = True

    def _is_desynchronized(self) -> bool:
        with self._state_lock:
            return self._desynchronized

    def _try_clear_desynchronized(
        self,
        cmd: _QueuedCommand,
        generation: int,
    ) -> None:
        with self._state_lock:
            if self._generation == generation and cmd.finish_ok():
                self._desynchronized = False

    def _dispatch(
        self,
        payload: Mapping[str, Any],
        cmd: _QueuedCommand,
        generation: int,
    ) -> dict[str, Any]:
        op = payload.get("op")
        if not isinstance(op, str):
            raise ValueError("Missing string 'op' field")

        if op == "health":
            return {
                "status": "desynchronized" if self._is_desynchronized() else "ok",
                "benchmark": self._episode.benchmark,
            }
        if op == "metadata":
            return {
                "benchmark": self._episode.benchmark,
                "task_id": self._episode.task_id,
                "instruction": self._episode.instruction,
            }
        if op == "reset":
            if not self._allow_reset:
                raise PermissionError("reset is disabled on this RPC server")
            raw_seed = payload.get("seed")
            if raw_seed is not None and (
                isinstance(raw_seed, bool) or not isinstance(raw_seed, int)
            ):
                raise ValueError("seed must be an integer or null")
            raw_obs = self._episode.reset(seed=raw_seed)
            self._turn = 0
            serialized = _serialize_observation(
                raw_obs,
                self._projector,
                turn=self._turn,
            )
            self._try_clear_desynchronized(cmd, generation)
            return {
                "observation": serialized,
                "metadata": {
                    "benchmark": self._episode.benchmark,
                    "task_id": self._episode.task_id,
                    "instruction": self._episode.instruction,
                },
            }
        if op == "close":
            if not self._allow_close:
                raise PermissionError("close is disabled on this RPC server")
            self._episode.close()
            return {"closed": True}
        if self._is_desynchronized():
            raise RuntimeError(
                "Episode state is desynchronized after an in-flight timeout; "
                "reset or close the episode before issuing further commands"
            )
        if op == "observe":
            raw_obs = self._episode.observe()
            return {
                "observation": _serialize_observation(
                    raw_obs,
                    self._projector,
                    turn=self._turn,
                )
            }
        if op == "step":
            if "action" not in payload:
                raise ValueError("step requires an 'action' field")
            transition = self._episode.step(payload["action"])
            self._turn += 1
            return {
                "observation": _serialize_observation(
                    transition.observation,
                    self._projector,
                    turn=self._turn,
                ),
                "reward": (
                    transition.reward
                    if transition.reward is None or math.isfinite(transition.reward)
                    else None
                ),
                "terminated": bool(transition.terminated),
                "truncated": bool(transition.truncated),
                "task_success": bool(transition.task_success),
                "info": _json_safe(transition.info),
            }
        raise ValueError(f"Unsupported RPC operation: {op!r}")

    def _build_handler(
        self,
        commands: queue.Queue[Any],
        stop_event: threading.Event,
        generation: int,
    ) -> type[BaseHTTPRequestHandler]:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                del format, args

            def do_POST(self) -> None:
                status = 200
                cmd: _QueuedCommand | None = None
                try:
                    if self.path != "/rpc":
                        status = 404
                        raise ValueError("Unknown endpoint")
                    if outer._auth_token is not None:
                        auth_header = str(self.headers.get("Authorization") or "")
                        expected = f"Bearer {outer._auth_token}"
                        if not hmac.compare_digest(auth_header, expected):
                            status = 401
                            raise PermissionError("Unauthorized RPC request")
                    content_length = int(self.headers.get("Content-Length", "0"))
                    if content_length <= 0 or content_length > outer._max_request_bytes:
                        status = (
                            413 if content_length > outer._max_request_bytes else 400
                        )
                        raise ValueError("Invalid request content length")
                    raw_body = self.rfile.read(content_length)
                    payload = json.loads(raw_body.decode("utf-8"))
                    if not isinstance(payload, Mapping):
                        status = 400
                        raise ValueError("JSON request body must be an object")
                    if stop_event.is_set():
                        status = 503
                        raise RuntimeError("RPC server is shutting down")
                    cmd = _QueuedCommand(
                        payload,
                        deadline=time.monotonic() + outer._dispatch_timeout,
                    )
                    commands.put(cmd)
                    status, body = cmd.answer.get(timeout=outer._dispatch_timeout)
                except queue.Empty:
                    was_cancelled = cmd.cancel() if cmd is not None else True
                    status = 504
                    if was_cancelled:
                        body = {
                            "ok": False,
                            "error": "TimeoutError",
                            "cancelled": True,
                            "message": "Simulator dispatch timed out before execution",
                        }
                    else:
                        if cmd is not None and cmd.payload.get("op") in {
                            "step",
                            "reset",
                            "close",
                        }:
                            outer._mark_desynchronized(generation)
                        body = {
                            "ok": False,
                            "error": "InFlightTimeoutError",
                            "cancelled": False,
                            "state_ambiguous": True,
                            "message": (
                                "Simulator operation timed out while in-flight; "
                                "episode state may have mutated"
                            ),
                        }
                except Exception as exc:
                    if status == 200:
                        status = 403 if isinstance(exc, PermissionError) else 400
                    body = {
                        "ok": False,
                        "error": type(exc).__name__,
                        "message": str(exc)[:300],
                    }

                encoded = json.dumps(body, allow_nan=False).encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    self.wfile.write(encoded)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        return Handler


class RemoteSimulationEpisode:
    """Client-side :class:`SimulationEpisode` talking to :class:`SimulationRpcServer`.

    Observations returned by ``reset``, ``observe``, and ``step`` contain the
    server-projected visual frames and optional ``base_clearance`` rather than
    raw simulator NumPy/Torch state tensors.
    """

    def __init__(
        self,
        url: str,
        *,
        timeout: float = 60.0,
        close_remote: bool = False,
        auth_token: str | None = None,
    ) -> None:
        parsed = urlparse(str(url).strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(
                "RemoteSimulationEpisode url must be an http:// or https:// URL"
            )
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(float(timeout))
            or float(timeout) <= 0
        ):
            raise ValueError("timeout must be a finite positive number")
        normalized_token: str | None = None
        if auth_token is not None:
            normalized_token = str(auth_token).strip()
            if not normalized_token:
                raise ValueError("auth_token must not be empty when provided")

        self._url = str(url).strip()
        self._timeout = float(timeout)
        self._close_remote = bool(close_remote)
        self._auth_token = normalized_token
        self._opener = build_opener(ProxyHandler({}))
        self._closed = False
        self._observation: Mapping[str, Any] | None = None
        self._last_transition: SimulationTransition | None = None

        metadata = self._call({"op": "metadata"})
        self._benchmark = str(metadata["benchmark"])
        self._task_id = str(metadata["task_id"])
        self._instruction = str(metadata.get("instruction") or "")

    @property
    def benchmark(self) -> str:
        return self._benchmark

    @property
    def task_id(self) -> str:
        return self._task_id

    @property
    def instruction(self) -> str:
        return self._instruction

    @property
    def last_transition(self) -> SimulationTransition | None:
        return self._last_transition

    def reset(self, *, seed: int | None = None) -> Mapping[str, Any]:
        self._require_open()
        result = self._call({"op": "reset", "seed": seed})
        metadata = result.get("metadata")
        if isinstance(metadata, Mapping):
            self._benchmark = str(metadata.get("benchmark", self._benchmark))
            self._task_id = str(metadata.get("task_id", self._task_id))
            self._instruction = str(metadata.get("instruction", self._instruction))
        obs = result["observation"]
        if not isinstance(obs, Mapping):
            raise TypeError("Remote reset returned a non-mapping observation")
        self._observation = obs
        self._last_transition = None
        return self._observation

    def observe(self) -> Mapping[str, Any]:
        self._require_open()
        result = self._call({"op": "observe"})
        obs = result["observation"]
        if not isinstance(obs, Mapping):
            raise TypeError("Remote observe returned a non-mapping observation")
        self._observation = obs
        return self._observation

    def step(self, action: Any) -> SimulationTransition:
        self._require_open()
        result = self._call({"op": "step", "action": _json_safe(action)})
        obs = result["observation"]
        if not isinstance(obs, Mapping):
            raise TypeError("Remote step returned a non-mapping observation")
        self._observation = obs
        raw_reward = result.get("reward")
        self._last_transition = SimulationTransition(
            observation=self._observation,
            reward=None if raw_reward is None else float(raw_reward),
            terminated=bool(result.get("terminated", False)),
            truncated=bool(result.get("truncated", False)),
            task_success=bool(result.get("task_success", False)),
            info=(
                dict(result["info"]) if isinstance(result.get("info"), Mapping) else {}
            ),
        )
        return self._last_transition

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._close_remote:
            self._call({"op": "close"})

    def _call(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._auth_token is not None:
            headers["Authorization"] = f"Bearer {self._auth_token}"
        request = Request(
            self._url,
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=self._timeout) as response:
                reply = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            read_fn = getattr(exc, "read", None)
            if callable(read_fn):
                try:
                    err_reply = json.loads(read_fn().decode("utf-8"))
                    if isinstance(err_reply, Mapping) and not err_reply.get("ok"):
                        raise RuntimeError(
                            f"{err_reply.get('error', 'RpcError')}: "
                            f"{err_reply.get('message', '')}"
                        ) from exc
                except RuntimeError:
                    raise
                except Exception:
                    pass
            raise
        if not isinstance(reply, Mapping) or not reply.get("ok"):
            error = (
                reply.get("error", "RpcError")
                if isinstance(reply, Mapping)
                else "RpcError"
            )
            message = reply.get("message", "") if isinstance(reply, Mapping) else ""
            raise RuntimeError(f"{error}: {message}")
        result = reply.get("result")
        if not isinstance(result, Mapping):
            raise TypeError("RPC server returned a non-mapping result")
        return result

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("RemoteSimulationEpisode is closed")


__all__ = [
    "DEFAULT_DISPATCH_TIMEOUT_SECONDS",
    "DEFAULT_MAX_REQUEST_BYTES",
    "RemoteSimulationEpisode",
    "SimulationRpcServer",
    "project_remote_observation",
]
