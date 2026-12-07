"""Build an offline neuronal map from delayed-report diagnostics."""

import argparse
import json
from collections import defaultdict
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote

from .games.delayed_report import MOTORS, make_brain


def load_traces(paths):
    controller, _, _ = make_brain(0, protect_used=True)
    positions = sorted(controller.lattice.nodes)
    indices = {position: index for index, position in enumerate(positions)}
    legacy_fixed = {p for p, node in controller.lattice.nodes.items() if node.fixed_infrastructure and p not in MOTORS}
    runs = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            trace = json.loads(line)
            fixed = set(map(tuple, trace["fixed_infrastructure"])) if "fixed_infrastructure" in trace else legacy_fixed
            if trace.get("include_fixed_infrastructure", True):
                policy = "unrestricted"
            else:
                policy = "protected" if fixed.issuperset(MOTORS) else "relay-only"
            key = policy, trace["episodes_per_block"], trace["seed"], trace["treatment"]
            if key in runs:
                raise ValueError(f"duplicate diagnostic run {key}")
            changes = defaultdict(list)
            for record in trace["threshold_updates"]:
                changes[tuple(record["position"])].append([
                    record[field] for field in ("wake_tick", "after", "driven_spikes", "driven_ticks")
                ])
            training = trace["training"][-1]
            spikes = {tuple(position): count for position, count in training["spikes"]}
            thresholds = {tuple(position): (original, treated) for position, original, treated in trace["thresholds"]}
            cases = {}
            for name in ("intact", "all_restored", "baseline_synapses_altered_thresholds"):
                if name in trace["cases"]:
                    case = trace["cases"][name]
                    cases[name] = {
                        "score": case["score"],
                        "stages": case["stages"],
                        "examples": [pack_trial(trial, indices) for trial in case["examples"]],
                    }
            runs[key] = {
                "policy": policy, "budget": key[1], "seed": key[2], "treatment": key[3],
                "wakeTicks": training["wake_tick"],
                "neurons": [[*thresholds[p], spikes[p], changes[p], p in fixed] for p in positions],
                "cases": cases,
            }
    if not runs:
        raise ValueError("supply at least one diagnostic run")
    return {"nodes": [[*position, controller.lattice.nodes[position].refractory_ticks] for position in positions],
            "runs": list(runs.values())}


def pack_trial(trial, indices):
    return {
        "label": trial["label"], "delay": trial["delay"], "go": trial["go_tick"],
        "expected": trial["expected_action"], "action": trial["action"],
        "frames": [
            {
                "spikes": [indices[tuple(p)] for p in frame["spikes"]],
                "stimulus": [indices[tuple(p)] for p in frame.get("stimulus", ())],
                "cells": [
                    [indices[tuple(cell["position"])], *(cell[field] for field in
                     ("drive", "potential_before", "refractory_before", "potential_after"))]
                    for cell in frame.get("cells", ())
                ],
            }
            for frame in trial["ticks"]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+", help="JSONL output from delayed_report_diagnostics")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--serve", type=int, metavar="PORT", help="serve the generated map on localhost")
    args = parser.parse_args()
    try:
        data = load_traces(args.traces)
        packed = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
        template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
        args.output.write_text(template.replace("/* TRACE_DATA */", packed, 1), encoding="utf-8")
        if args.serve is not None:
            output = args.output.resolve()
            handler = partial(SimpleHTTPRequestHandler, directory=output.parent)
            with ThreadingHTTPServer(("127.0.0.1", args.serve), handler) as server:
                print(f"http://127.0.0.1:{server.server_port}/{quote(output.name)}", flush=True)
                server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
