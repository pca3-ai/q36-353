#!/usr/bin/env python3
"""Run one loopback chat benchmark sample and retain the raw evidence."""

import argparse
import http.client
import json
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

MODEL = "qwen3.6-35b-a3b-q4-k-m"
LANGUAGE = "Qwen3.6-35B-A3B-Q4_K_M.gguf"
PROJECTOR = "mmproj-Qwen3.6-35B-A3B-Q8_0.gguf"
SYSTEM = {"role": "system", "content": "Use the supplied facts. Do not invent details."}
FIRST = {
    "role": "user",
    "content": "The Cedar trial starts on 14 May at North Dock. Dana owns the sensor check. "
               "The spending cap is $750. Summarize these facts in four bullets.",
}
FIRST_ANSWER = {
    "role": "assistant",
    "content": "- Trial: Cedar\n- Start: 14 May at North Dock\n"
               "- Sensor check owner: Dana\n- Spending cap: $750",
}
SECOND = {
    "role": "user",
    "content": "Keep the same date, place, owner and cap. Add that spare batteries "
               "must be available. Draft a briefing note of 80 to 110 words.",
}
SECOND_ANSWER = {
    "role": "assistant",
    "content": "Briefing note: The Cedar trial starts on 14 May at North Dock. "
               "Dana owns the sensor check and spare batteries must be available. "
               "The spending cap remains $750.",
}
THIRD = {
    "role": "user",
    "content": "Correct the start date to 16 May and keep the other facts. "
               "Draft an operations handoff in 80 to 110 words, followed by one "
               "checklist line with the owner and budget.",
}
SMOKE = [{"role": "user", "content": "What is two plus two? Answer with only the numeral."}]
TURNS = [
    [SYSTEM, FIRST],
    [SYSTEM, FIRST, FIRST_ANSWER, SECOND],
    [SYSTEM, FIRST, FIRST_ANSWER, SECOND, SECOND_ANSWER, THIRD],
]


def memory():
    vm = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    page_size = int(re.search(r"page size of (\d+) bytes", vm).group(1))
    counters = {key: int(value) for key, value in re.findall(
        r"^(Pageouts|Swapins|Swapouts):\s+(\d+)", vm, re.M
    )}
    swap = subprocess.check_output(["/usr/sbin/sysctl", "vm.swapusage"], text=True).strip()
    return {"page_size": page_size, "counters": counters, "swapusage": swap, "vm_stat": vm}


def delta(before, after):
    return {name: (value - before["counters"][name]) * after["page_size"]
            for name, value in after["counters"].items() if name in before["counters"]}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def launch_args(args, port):
    network = ["--host", "127.0.0.1", "--port", str(port)]
    if args.engine == "q36":
        return [str(args.server), "serve", *network, "--release-dir", str(args.release),
                "--context", str(args.context), "--memory-bytes", str(args.q36_budget),
                "--thinking", "disabled"]
    command = [
        "/usr/bin/env", "LLAMA_ATTN_ROT_DISABLE=1", str(args.server), *network,
        "--model", str(args.release / LANGUAGE), "--mmproj", str(args.release / PROJECTOR),
        "--alias", MODEL, "--ctx-size", str(args.context),
        "--fit", "on", "--fit-ctx", str(args.context), "--parallel", "1",
        "--batch-size", "512", "--ubatch-size", "512",
        "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
        "--flash-attn", "on", "--no-cache-prompt", "--cache-ram", "0",
        "--no-context-shift", "--spec-type", "none", "--reasoning", "off",
        "--no-warmup", "--log-colors", "off",
    ]
    if args.llama_cpu_moe is not None:
        command += ["--n-cpu-moe", str(args.llama_cpu_moe)]
    return command


def wait_ready(process, port, route, since):
    while time.monotonic() - since < 240:
        if process.poll() is not None:
            raise RuntimeError(f"server exited during startup ({process.returncode})")
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        try:
            connection.request("GET", route)
            if connection.getresponse().status == 200:
                return round(time.monotonic() - since, 4)
        except (OSError, http.client.HTTPException):
            pass
        finally:
            connection.close()
        time.sleep(0.25)
    raise TimeoutError("server readiness exceeded 240 seconds")



def effective_context(engine, port, output):
    if engine == "q36":
        log = (output / "server.log").read_text(errors="replace")
        matches = re.findall(r"effective_context=(\d+)", log)
        if not matches:
            raise RuntimeError("q36 startup log did not report effective context")
        return int(matches[-1])
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request("GET", "/props")
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"llama.cpp /props returned HTTP {response.status}")
        props = json.load(response)
    finally:
        connection.close()
    write_json(output / "llama-props.json", props)
    context = props.get("default_generation_settings", {}).get("n_ctx")
    if not isinstance(context, int):
        raise RuntimeError("llama.cpp /props did not report effective context")
    return context


def completion(port, engine, out, name, messages, cap, result):
    body = {"model": MODEL, "messages": messages, "stream": True,
            "temperature": 0, "seed": 42, "max_tokens": cap, "reasoning_effort": "none"}
    if engine == "llama":
        body["stream_options"] = {"include_usage": True}
    write_json(out / f"{name}.request.json", body)
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    first = last = None
    content = []
    reasoning = []
    done = False
    result["memory_before"] = memory()
    start = time.monotonic()
    try:
        connection.request("POST", "/v1/chat/completions", json.dumps(body),
                           {"Content-Type": "application/json", "Connection": "close"})
        response = connection.getresponse()
        result["status"] = response.status
        if response.status != 200:
            (out / f"{name}.http-error").write_bytes(response.read(8192))
            raise RuntimeError(f"HTTP {response.status}")
        with (out / f"{name}.sse").open("wb") as raw:
            for line in response:
                now = time.monotonic()
                raw.write(line)
                if now - start > 360:
                    raise TimeoutError("completion exceeded 360 seconds")
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                frame = json.loads(data)
                if frame.get("error"):
                    raise RuntimeError(f"stream error: {frame['error']}")
                if frame.get("usage"):
                    result["usage"] = frame["usage"]
                if frame.get("timings"):
                    result["llama_native_timings"] = frame["timings"]
                for choice in frame.get("choices", []):
                    if choice.get("finish_reason"):
                        result["finish_reason"] = choice["finish_reason"]
                    chunk = choice.get("delta", {})
                    if chunk.get("content"):
                        content.append(chunk["content"])
                        if first is None:
                            first = now
                        last = now
                    if chunk.get("reasoning_content"):
                        reasoning.append(chunk["reasoning_content"])
    finally:
        end = time.monotonic()
        connection.close()
        result["memory_after"] = memory()
        result["memory_delta_bytes"] = delta(result["memory_before"], result["memory_after"])
        result["text"] = "".join(content)
        result["reasoning"] = "".join(reasoning)
        result["done"] = done
        result["seconds"] = round(end - start, 4)
        if first is not None:
            result["ttft_seconds"] = round(first - start, 4)
            count = result.get("usage", {}).get("completion_tokens", 0)
            if count > 1 and last > first:
                result["client_decode_tokens_per_second"] = round((count - 1) / (last - first), 3)
    if not done or not result["text"].strip() or result.get("finish_reason") not in {"stop", "length"}:
        raise RuntimeError("completion lacked visible text, a valid finish reason, or [DONE]")
    if not result.get("usage"):
        raise RuntimeError("completion did not report token usage")
    if reasoning:
        raise RuntimeError("completion emitted reasoning in the thinking-disabled profile")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("q36", "llama"), required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--q36-budget", type=int, default=8000000000)
    parser.add_argument("--llama-cpu-moe", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.server = args.server.resolve()
    args.release = args.release.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = launch_args(args, port)
    summary = {"engine": args.engine, "args": command, "requested_context": args.context,
               "smoke": args.smoke, "before_start": memory(), "requests": []}
    print(f"{args.engine}: {args.out}", flush=True)
    process = None
    try:
        with (args.out / "server.log").open("wb") as log:
            since = time.monotonic()
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            route = "/v1/models" if args.engine == "q36" else "/health"
            summary["startup_seconds"] = wait_ready(process, port, route, since)
            summary["after_start"] = memory()
            summary["effective_context"] = effective_context(args.engine, port, args.out)
            if summary["effective_context"] != args.context:
                raise RuntimeError(f"requested context {args.context}, "
                                   f"effective context {summary['effective_context']}")
            samples = [("warmup", SMOKE, 16)]
            if not args.smoke:
                samples += [(f"turn-{i}", messages, 192) for i, messages in enumerate(TURNS, 1)]
            for name, messages, cap in samples:
                result = {"name": name}
                summary["requests"].append(result)
                completion(port, args.engine, args.out, name, messages, cap, result)
                print(f"  {name}: TTFT {result['ttft_seconds']:.3f}s, "
                      f"finish {result['finish_reason']}, {result['usage']['completion_tokens']} tokens",
                      flush=True)
    except (OSError, RuntimeError, ValueError, http.client.HTTPException) as error:
        summary["failure"] = str(error)
        print(f"  failed: {error}", file=sys.stderr, flush=True)
    finally:
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        summary["server_exit"] = process.returncode if process is not None else None
        summary["after_shutdown"] = memory()
        write_json(args.out / "summary.json", summary)
    return int("failure" in summary)


if __name__ == "__main__":
    sys.exit(main())
