#!/usr/bin/env python3
"""Portable neutral acceptance for the serial q36-local HTTP server."""

from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time


MODEL = "qwen3.6-35b-a3b-q4-k-m"


def json_bytes(value: dict) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode()


def base_request(stream: bool = False, *, long: bool = False) -> dict:
    return {
        "model": MODEL,
        "messages": [{
            "role": "user",
            "content": (
                "Give a detailed neutral explanation of binary search, its "
                "invariants, complexity, and common implementation errors."
                if long else
                "What is two plus two? Answer briefly."
            ),
        }],
        "stream": stream,
        "temperature": 0,
        "max_tokens": 1024 if long else 64,
        "reasoning_budget": 512 if long else 16,
        "reasoning_budget_message": "Answer now.",
    }


def validate_usage(usage: dict) -> None:
    detail = usage["completion_tokens_details"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert usage["completion_tokens"] == (
        detail["reasoning_tokens"]
        + detail["final_answer_tokens"]
        + detail["control_tokens"]
    )


def json_request(port: int, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    payload = None if body is None else json_bytes(body)
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    headers = {} if payload is None else {
        "Content-Type": "application/json",
        "Content-Length": str(len(payload)),
        "Connection": "close",
    }
    connection.request(method, path, body=payload, headers=headers)
    response = connection.getresponse()
    raw = response.read()
    status = response.status
    connection.close()
    return status, json.loads(raw)


def raw_sse_request(port: int, body: dict) -> socket.socket:
    payload = json_bytes(body)
    request = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: 127.0.0.1\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode() + payload
    connection = socket.create_connection(("127.0.0.1", port), timeout=10)
    connection.settimeout(300)
    connection.sendall(request)
    return connection


def read_headers(connection: socket.socket) -> tuple[int, bytearray]:
    data = bytearray()
    while b"\r\n\r\n" not in data:
        chunk = connection.recv(4096)
        if not chunk:
            raise RuntimeError("connection closed before HTTP headers")
        data.extend(chunk)
    raw, pending = bytes(data).split(b"\r\n\r\n", 1)
    return int(raw.split(b" ", 2)[1]), bytearray(pending)


def consume_sse(connection: socket.socket, status: int, pending: bytearray) -> dict:
    frames: list[dict] = []
    done = False
    eof = False
    if status != 200:
        while connection.recv(4096):
            pass
        connection.close()
        return {"status": status, "done": False, "eof": True, "frames": []}

    while not done:
        while b"\n\n" in pending:
            block, remainder = bytes(pending).split(b"\n\n", 1)
            pending[:] = remainder
            if not block.startswith(b"data: "):
                continue
            data = block[6:].strip()
            if data == b"[DONE]":
                done = True
                break
            frames.append(json.loads(data))
        if not done:
            chunk = connection.recv(4096)
            if not chunk:
                eof = True
                break
            pending.extend(chunk)

    while not eof:
        chunk = connection.recv(4096)
        if not chunk:
            eof = True
            break
        pending.extend(chunk)
    connection.close()

    reasoning = "".join(
        frame.get("choices", [{}])[0].get("delta", {}).get("reasoning_content", "")
        for frame in frames
    )
    content = "".join(
        frame.get("choices", [{}])[0].get("delta", {}).get("content", "")
        for frame in frames
    )
    mixed = any(
        "reasoning_content" in frame.get("choices", [{}])[0].get("delta", {})
        and "content" in frame.get("choices", [{}])[0].get("delta", {})
        for frame in frames
    )
    usage = next(
        (frame["usage"] for frame in reversed(frames) if frame.get("usage") is not None),
        None,
    )
    return {
        "status": status,
        "done": done,
        "eof": eof,
        "frames": frames,
        "reasoning": reasoning,
        "content": content,
        "mixed_phase_delta": mixed,
        "usage": usage,
    }


def sse_request(port: int, body: dict) -> dict:
    connection = raw_sse_request(port, body)
    status, pending = read_headers(connection)
    return consume_sse(connection, status, pending)


class Server:
    def __init__(
        self,
        executable: Path,
        release: Path,
        memory_bytes: int,
        context: int,
        port: int,
    ):
        self.stderr = bytearray()
        self.lines: list[str] = []
        self.condition = threading.Condition()
        self.command = [
            str(executable),
            "serve",
            "--release-dir", str(release),
            "--memory-bytes", str(memory_bytes),
            "--context", str(context),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--temperature", "0",
            "--max-tokens", "64",
            "--reasoning-budget", "16",
            "--reasoning-budget-message", "Answer now.",
        ]
        environment = dict(os.environ)
        environment["Q36_HTTP_LIFECYCLE_TRACE"] = "1"
        self.process = subprocess.Popen(
            self.command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=environment,
        )
        self.reader = threading.Thread(target=self._read_stderr, daemon=True)
        self.reader.start()
        self.wait_line("q36-local serving", 120)

    def _read_stderr(self) -> None:
        assert self.process.stderr is not None
        pending = bytearray()
        while True:
            chunk = os.read(self.process.stderr.fileno(), 65536)
            if not chunk:
                return
            self.stderr.extend(chunk)
            pending.extend(chunk)
            while b"\n" in pending:
                raw, remainder = bytes(pending).split(b"\n", 1)
                pending[:] = remainder
                with self.condition:
                    self.lines.append(raw.decode("utf-8", "replace"))
                    self.condition.notify_all()

    def wait_line(self, marker: str, timeout: float, after: int = 0) -> str:
        deadline = time.monotonic() + timeout
        with self.condition:
            while True:
                for line in self.lines[after:]:
                    if marker in line:
                        return line
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"server did not report {marker!r}")
                if self.process.poll() is not None:
                    raise RuntimeError(
                        f"server exited {self.process.returncode}: "
                        f"{self.stderr.decode(errors='replace')}"
                    )
                self.condition.wait(remaining)

    def close(self) -> int:
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
        returncode = self.process.wait(timeout=60)
        self.reader.join(timeout=2)
        return returncode


def choose_port() -> int:
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = int(probe.getsockname()[1])
    probe.close()
    return port


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--memory-bytes", type=int, default=6_000_000_000)
    parser.add_argument("--context", type=int, default=4096)
    args = parser.parse_args()

    executable = args.executable.resolve()
    release = args.release_dir.resolve()
    if not executable.is_file():
        parser.error(f"executable does not exist: {executable}")
    if not release.is_dir():
        parser.error(f"release directory does not exist: {release}")

    port = choose_port()
    server = Server(executable, release, args.memory_bytes, args.context, port)
    summary: dict[str, object] = {}
    try:
        status, models = json_request(port, "GET", "/v1/models")
        assert status == 200
        assert any(item.get("id") == MODEL for item in models.get("data", []))
        summary["models"] = True

        status, nonstream = json_request(
            port, "POST", "/v1/chat/completions", base_request()
        )
        assert status == 200
        validate_usage(nonstream["usage"])
        message = nonstream["choices"][0]["message"]
        assert isinstance(message.get("reasoning_content"), str)
        assert isinstance(message.get("content"), str)
        assert message["content"]

        stream = sse_request(port, base_request(stream=True))
        assert stream["status"] == 200 and stream["done"] and stream["eof"]
        assert not stream["mixed_phase_delta"]
        assert stream["reasoning"] == message["reasoning_content"]
        assert stream["content"] == message["content"]
        assert stream["usage"] == nonstream["usage"]
        validate_usage(stream["usage"])
        summary["phase_routing_and_usage"] = True

        nonstream_statuses = [status]
        sse_statuses = [stream["status"]]
        for _ in range(4):
            item_status, item = json_request(
                port, "POST", "/v1/chat/completions", base_request()
            )
            assert item_status == 200 and item["choices"][0]["message"]["content"]
            nonstream_statuses.append(item_status)
            item_stream = sse_request(port, base_request(stream=True))
            assert item_stream["status"] == 200
            assert item_stream["done"] and item_stream["eof"]
            sse_statuses.append(item_stream["status"])
        assert nonstream_statuses == [200] * 5
        assert sse_statuses == [200] * 5
        summary["sequential_nonstream"] = nonstream_statuses
        summary["sequential_sse"] = sse_statuses

        active = raw_sse_request(port, base_request(stream=True, long=True))
        active_status, active_pending = read_headers(active)
        overlap_status, _ = json_request(
            port, "POST", "/v1/chat/completions", base_request()
        )
        active_result = consume_sse(active, active_status, active_pending)
        assert overlap_status == 429
        assert active_result["status"] == 200 and active_result["done"]
        summary["overlap_rejected"] = True

        release_line_count = len(server.lines)
        disconnected = raw_sse_request(port, base_request(stream=True, long=True))
        disconnected_status, _ = read_headers(disconnected)
        assert disconnected_status == 200
        disconnected.close()
        server.wait_line("event=slot_released", 120, after=release_line_count)
        reuse_status, reuse = json_request(
            port, "POST", "/v1/chat/completions", base_request()
        )
        assert reuse_status == 200 and reuse["choices"][0]["message"]["content"]
        summary["disconnect_reuse"] = True
    finally:
        returncode = server.close()

    assert returncode == 0
    summary["clean_shutdown"] = True
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

