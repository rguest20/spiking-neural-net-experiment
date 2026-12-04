"""A local pulse-routing experiment with reward applied to traversed links."""

import argparse
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from brain.routing import Lattice, Pulse, SHAPE

VOWELS = b"AEIOUaeiou"


def target_bits(data: bytes, targets: Path | None) -> list[int]:
    if targets is None:
        return [int(byte in VOWELS) for byte in data]
    bits = "".join(targets.read_text(encoding="utf-8").split())
    if len(bits) != len(data) or set(bits) - {"0", "1"}:
        raise ValueError("the target file must contain one 0 or 1 per input byte")
    return [int(bit) for bit in bits]


def evaluate(lattice: Lattice, data: bytes, seed: int) -> list[Pulse]:
    rng = random.Random(seed)
    return [lattice.route(offset, byte, rng, 0.0) for offset, byte in enumerate(data)]


def score(pulses: list[Pulse], targets: list[int]) -> int:
    return sum(pulse.output == target for pulse, target in zip(pulses, targets))


def train(lattice: Lattice, data: bytes, targets: list[int], epochs: int, seed: int):
    rng = random.Random(seed)
    offsets = list(range(len(data)))
    for _ in range(epochs):
        rng.shuffle(offsets)
        for offset in offsets:
            pulse = lattice.route(offset, data[offset], rng, exploration=0.2)
            reward = 1 if pulse.output == targets[offset] else -1
            lattice.reinforce(pulse, reward)


def pulse_records(pulses: list[Pulse], targets: list[int]):
    for pulse, target in zip(pulses, targets):
        yield {
            "offset": pulse.offset,
            "byte": pulse.byte,
            "path": pulse.path,
            "output": pulse.output,
            "target": target,
            "reward": 1 if pulse.output == target else -1,
        }


def write_trace(path: Path, records):
    with path.open("w", encoding="utf-8") as trace:
        for record in records:
            trace.write(json.dumps(record) + "\n")


def run_memory(lattice: Lattice, instructions: str, seed: int):
    rng = random.Random(seed)
    for line_number, line in enumerate(instructions.splitlines(), start=1):
        parts = line.strip().split(maxsplit=1)
        if not parts:
            continue
        operation = parts[0]
        argument = parts[1] if len(parts) == 2 else ""
        if operation == "PULSE" and argument:
            for offset, byte in enumerate(argument.encode("utf-8")):
                pulse = lattice.route(offset, byte, rng, 0.0)
                yield {"line": line_number, "operation": operation, "byte": byte, "path": pulse.path}
            continue

        if operation == "WRITE" and argument in ("0", "1"):
            bit = int(argument)
        elif operation in ("READ", "CLEAR") and not argument:
            bit = None
        else:
            raise ValueError(f"line {line_number}: expected WRITE 0, WRITE 1, READ, CLEAR, or PULSE text")

        path, payload = lattice.route_memory(operation, bit, rng)
        record = {"line": line_number, "operation": operation, "path": path, "memory": payload}
        if operation == "READ":
            # A recall pulse carries the sampled memory bit to its final node.
            record["output"] = payload if payload is not None else "EMPTY"
        yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "run", "memory"):
        subparser = commands.add_parser(command)
        subparser.add_argument("input", type=Path, help="input text or memory instruction file")
        subparser.add_argument("--output", type=Path, required=True, help="response file")
        subparser.add_argument("--model", type=Path, required=command == "train", help="model checkpoint")
        if command != "memory":
            subparser.add_argument("--targets", type=Path, help="optional file of expected bits")
        subparser.add_argument("--trace", type=Path, help="optional JSON Lines file of pulse paths")
        subparser.add_argument("--seed", type=int, default=42)
        if command == "train":
            subparser.add_argument("--epochs", type=int, default=30)

    args = parser.parse_args()
    try:
        targets_path = getattr(args, "targets", None)
        paths = [p.resolve() for p in (args.input, args.output, args.model, targets_path, args.trace) if p]
        if len(set(paths)) != len(paths):
            raise ValueError("use distinct paths for input, output, model, targets, and trace")
        data = args.input.read_bytes()
        if not data:
            raise ValueError("the input file is empty")
        lattice = Lattice()
        if args.model is not None and (args.command != "train" or args.model.exists()):
            lattice.load(args.model)
        if args.command == "memory":
            records = list(run_memory(lattice, data.decode("utf-8"), args.seed))
            reads = [record["output"] for record in records if "output" in record]
            args.output.write_text("".join(f"{bit}\n" for bit in reads), encoding="utf-8")
            if args.trace:
                write_trace(args.trace, records)
            print(f"Memory reads: {len(reads)}")
            return

        targets = target_bits(data, targets_path)
        if args.command == "train":
            if args.epochs < 1:
                raise ValueError("epochs must be at least 1")
            before = score(evaluate(lattice, data, args.seed), targets)
            train(lattice, data, targets, args.epochs, args.seed)
            lattice.save(args.model)
            print(f"Before training: {before}/{len(data)} correct ({before / len(data):.1%})")

        pulses = evaluate(lattice, data, args.seed)
        args.output.write_text("".join(str(pulse.output) for pulse in pulses) + "\n", encoding="utf-8")
        if args.trace:
            write_trace(args.trace, pulse_records(pulses, targets))
        correct = score(pulses, targets)
        print(f"Output score: {correct}/{len(data)} correct ({correct / len(data):.1%})")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
