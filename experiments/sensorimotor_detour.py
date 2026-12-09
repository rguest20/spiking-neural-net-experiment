"""Learn to take a detour and remember a brief cue using terminal rewards."""

import argparse
import json
from dataclasses import dataclass

Position = tuple[int, int]


MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
START = (1, 2)
GOALS = ((2, 0), (2, 4))
OPEN = {(0, col) for col in range(5)} | {START, (1, 0), (1, 4), *GOALS}
SEEDS = (11, 22, 33, 44, 55)


def move(position: Position, action: int) -> Position:
    row, col = position
    dr, dc = MOVES[action]
    return row + dr, col + dc


@dataclass
class Detour:
    goal: int
    position: Position = START
    steps: int = 0
    max_steps: int = 5

    def exit_sensor(self) -> Position:
        exits = sum(1 << action for action in range(len(MOVES)) if move(self.position, action) in OPEN)
        return (1, exits)

    def step(self, action: int | None) -> float:
        if action is not None and (next_position := move(self.position, action)) in OPEN:
            self.position = next_position
        self.steps += 1
        if self.position == GOALS[self.goal]:
            return 1
        return -0.03 if self.steps == self.max_steps else 0

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=6000, help="training episodes per seed")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)

    from brain.options import add_config_arguments, config_selections
    from .game_retention import CONDITIONS
    from .knowledge_stability import FULL
    from .shared_detour import run

    add_config_arguments(parser, CONDITIONS)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    # Without a selection, keep the legacy aversive baseline/recurrent comparison.
    selections = None
    if args.config or args.conditions or args.override:
        selections = [(label, {"systems": FULL, **options}) for label, options in config_selections(
            parser, args, CONDITIONS, (), {"full-biological-64": "biological_64",
                                          "d2-nogo-brake-3.5": "dungeon_brake_3_5"})]

    for seed in args.seeds:
        print(json.dumps(run(seed, args.episodes, selections)), flush=True)


if __name__ == "__main__":
    main()
