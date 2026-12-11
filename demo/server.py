"""A small local UI around the ordinary Rule Crossing experience interface."""

from __future__ import annotations

import json
import random
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import RLock
from urllib.parse import urlparse

from brain import create_brain
from rule_crossing.neural import channels
from rule_crossing.simulator import Crossing, GATES, LEVELS


ROOT = Path(__file__).parent
MENU = GATES


class DemoSession:
    """One learner and one hidden-rule world, kept separate by the task interface."""

    def __init__(self, level: int = 2, seed: int = 17):
        self.lock = RLock()
        self.reset(level, seed)

    def reset(self, level: int, seed: int) -> None:
        if level not in LEVELS:
            raise ValueError("level must be between 1 and 6")
        self.level = level
        self.seed = seed
        rule = random.Random(seed ^ 0x5A17).choice(LEVELS[level])
        self.world = Crossing(level, rule, seed)
        self.practice, self.held_out = self.world.parties()
        self.brain = create_brain((MENU,), seed + 1000)
        self.rng = random.Random(seed + 2000)
        self.trials = 0
        self.correct = 0
        self.last_trial = None
        self.revealed = False

    def step(self) -> dict:
        """Run one ordinary observe → choose → outcome interaction."""
        party = self.rng.choice(self.practice)
        observed = channels(party)
        with self.brain.research.record_ticks() as tick_rows:
            gate = self.brain.choose(frozenset(observed), MENU, learn=True)
        accepted = gate is not None and self.world.attempt(party, gate)
        self.brain.feedback(1.0 if accepted else -1.0, terminal=True)
        self.trials += 1
        self.correct += int(accepted)
        self.last_trial = {
            "party": [dict(traveler) for traveler in party],
            "action": gate,
            "accepted": accepted,
            "reward": 1 if accepted else -1,
            "trial": self.trials,
            "route": self._route(tick_rows),
        }
        return self.state()

    def _route(self, tick_rows: list[dict]) -> dict:
        """Summarize the observed propagation path for display only."""
        sensory_labels = {}
        for key, position in self.brain.research.channels():
            label = " × ".join(key) if key else "shared sensory input"
            sensory_labels[tuple(position)] = label
        motor_labels = {
            tuple(position): action.capitalize()
            for position, action in zip(self.brain.research.motors(MENU), MENU, strict=True)
        }

        def node(position):
            if position in sensory_labels:
                return {"position": list(position), "kind": "sensory", "label": sensory_labels[position]}
            if position in motor_labels:
                return {"position": list(position), "kind": "motor", "label": motor_labels[position]}
            if position[0] == -1:
                return {"position": list(position), "kind": "relay", "label": f"Relay {position[1]}"}
            return {"position": list(position), "kind": "neuron", "label": f"Neuron {position[0]}:{position[1]}"}

        ticks = []
        for row in tick_rows:
            previous = {tuple(position) for position in row["previous"]}
            fired = {tuple(position) for position in row["fired"]}
            edges = []
            for source, target, _weight, effective_weight in row["incoming"]:
                source, target = tuple(source), tuple(target)
                if source in previous and target in fired:
                    edges.append({"from": list(source), "to": list(target), "weight": effective_weight})
            ticks.append({
                "tick": row["tick"],
                "nodes": [node(tuple(position)) for position in row["fired"]],
                "edges": edges,
            })
        return {"ticks": ticks}

    def evaluate(self) -> dict:
        """Measure held-out performance on an isolated, non-learning copy."""
        probe = deepcopy(self.brain)
        hits = 0
        rows = []
        for party in self.held_out:
            action = probe.choose(frozenset(channels(party)), MENU, learn=False)
            accepted = action is not None and self.world.attempt(party, action)
            hits += int(accepted)
            rows.append({"party": [dict(traveler) for traveler in party], "accepted": accepted})
        total = len(rows)
        return {"correct": hits, "total": total, "accuracy": hits / total if total else 0}

    def state(self) -> dict:
        neurons, synapses = self.brain.network_size()
        drive = self.brain.last_motor_drive(MENU)
        spikes = self.brain.spikes()
        return {
            "level": self.level,
            "seed": self.seed,
            "trials": self.trials,
            "training_accuracy": self.correct / self.trials if self.trials else None,
            "evaluation": self.evaluate(),
            "last_trial": self.last_trial,
            "neural": {
                "neurons": neurons,
                "synapses": synapses,
                "sensory_channels": len(self.brain.research.channels()),
                "active_spikes": len(spikes),
                "spikes": [list(position) for position in spikes[:80]],
                "motor_drive": drive,
                "clock": self.brain.research.clock,
            },
            "rule": self.world.describe_rule() if self.revealed else None,
        }


SESSION = DemoSession()


class Handler(BaseHTTPRequestHandler):
    server_version = "SpikebrainDemo/1.0"

    def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler API
        path = urlparse(self.path).path
        if path == "/api/state":
            with SESSION.lock:
                return self._json(SESSION.state())
        if path == "/":
            data = (ROOT / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_error(404)

    def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
        path = urlparse(self.path).path
        try:
            payload = self._read_json()
            with SESSION.lock:
                if path == "/api/step":
                    state = SESSION.step()
                elif path == "/api/reset":
                    level = int(payload.get("level", SESSION.level))
                    seed = int(payload.get("seed", SESSION.seed + 1))
                    SESSION.reset(level, seed)
                    state = SESSION.state()
                elif path == "/api/reveal":
                    SESSION.revealed = True
                    state = SESSION.state()
                else:
                    return self.send_error(404)
            self._json(state)
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            self._json({"error": str(error)}, status=400)

    def _read_json(self) -> dict:
        size = int(self.headers.get("Content-Length", "0"))
        if size > 4096:
            raise ValueError("request too large")
        if not size:
            return {}
        value = json.loads(self.rfile.read(size))
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        return value

    def _json(self, value: dict, status: int = 200):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        print(f"[demo] {format % args}")


def main() -> None:
    # The PyO3 engine is intentionally bound to its creating thread. Keep all
    # requests on this main server thread instead of dispatching worker threads.
    server = HTTPServer(("127.0.0.1", 8000), Handler)
    print("Spikebrain demo at http://127.0.0.1:8000 (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
