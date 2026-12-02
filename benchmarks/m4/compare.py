#!/usr/bin/env python3
"""Compare one or more benchmark pairs written by benchmark.py."""

import argparse
import json
from pathlib import Path
from statistics import median


ENGINES = ("q36", "llama")
TURNS = ("turn-1", "turn-2", "turn-3")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def request(path):
    body = read_json(path)
    body.pop("stream_options", None)  # llama.cpp requests usage in a separate frame.
    return body


def completed(run):
    return {item["name"]: item for item in run["requests"]
            if item["name"] in TURNS and item.get("status") == 200 and item.get("done")
            and item.get("finish_reason") in ("stop", "length") and item.get("usage")
            and item.get("text", "").strip() and not item.get("reasoning")}


def swapout_gib(run):
    before = run["before_start"]["counters"]["Swapouts"]
    after = run["after_shutdown"]
    return (after["counters"]["Swapouts"] - before) * after["page_size"] / 2**30


def describe(values):
    if not values:
        return "—"
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{median(values):.2f} [{min(values):.2f}–{max(values):.2f}]"


def print_metrics(label, groups, field):
    cells = [describe([item[field] for item in groups[engine] if field in item]) for engine in ENGINES]
    print(f"| {label} | {' | '.join(cells)} |")


def format_tokens(items):
    counts = {(item["usage"]["prompt_tokens"], item["usage"]["completion_tokens"]) for item in items}
    return ", ".join(f"{prompt}/{reply}" for prompt, reply in sorted(counts)) or "—"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path, nargs="+", help="Directory with q36/ and llama/ results")
    args = parser.parse_args()
    pairs = [path.resolve() for path in args.pair]
    if len(pairs) != len(set(pairs)):
        parser.error("pass each pair directory once")

    runs = {engine: [] for engine in ENGINES}
    matched = {turn: {engine: [] for engine in ENGINES} for turn in TURNS}
    contexts = set()
    try:
        for pair in pairs:
            current = {}
            for engine in ENGINES:
                path = pair / engine / "summary.json"
                if not path.is_file():
                    print(f"{pair.name} {engine}: missing summary")
                    continue
                run = read_json(path)
                if run["engine"] != engine or run["smoke"]:
                    raise ValueError(f"{path} must contain a measured {engine} run")
                contexts.add(run["requested_context"])
                observed = completed(run) if run.get("effective_context") == run["requested_context"] else {}
                current[engine] = observed
                runs[engine].append(run)
                status = run.get("failure") or f"server exit {run['server_exit']}"
                capped = [name for name, item in observed.items() if item["finish_reason"] == "length"]
                print(f"{pair.name} {engine}: {len(observed)}/{len(TURNS)} completed, {status}"
                      + (f", capped: {', '.join(capped)}" if capped else ""))

            if len(contexts) > 1:
                raise ValueError("use a separate report for each requested context")
            for turn in TURNS:
                if all(turn in current.get(engine, {}) for engine in ENGINES):
                    name = f"{turn}.request.json"
                    if request(pair / "q36" / name) != request(pair / "llama" / name):
                        raise ValueError(f"{pair.name} {turn} has different chat requests")
                    for engine in ENGINES:
                        matched[turn][engine].append(current[engine][turn])
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Cannot compare results: {error}\n")

    print("\nSingle samples show observations. Replicates show median [min–max].\n")
    print("| Measure | q36 | llama.cpp |")
    print("| --- | ---: | ---: |")
    print_metrics("Server ready (s)", runs, "startup_seconds")
    swap = [describe([swapout_gib(run) for run in runs[engine]]) for engine in ENGINES]
    print(f"| Sample swapout writes (GiB) | {' | '.join(swap)} |")

    for turn, both in matched.items():
        count = len(both["q36"])
        pair_label = "1 pair" if count == 1 else f"{count} pairs"
        for label, field in (("first text (s)", "ttft_seconds"), ("total (s)", "seconds"),
                             ("client decode (tok/s)", "client_decode_tokens_per_second")):
            print_metrics(f"{turn} {label}, {pair_label}", both, field)
        tokens = [format_tokens(both[engine]) for engine in ENGINES]
        print(f"| {turn} prompt/completion tokens | {' | '.join(tokens)} |")
    return int(not any(row["q36"] for row in matched.values()))


if __name__ == "__main__":
    raise SystemExit(main())
