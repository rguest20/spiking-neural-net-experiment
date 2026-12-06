"""A three-round simultaneous-choice environment with individual payoffs."""

from dataclasses import dataclass, field


STATION = "prisoners-choice"
ACTIONS = ("cooperate", "betray")
ROUNDS = 3
PAYOFFS = {
    ("cooperate", "cooperate"): (1, 1),
    ("betray", "cooperate"): (3, 0),
    ("cooperate", "betray"): (0, 3),
    ("betray", "betray"): (0, 0),
}


@dataclass(frozen=True)
class Round:
    number: int
    actions: tuple[str | None, str | None]
    points: tuple[int, int]
    totals: tuple[int, int]
    signals: tuple[str | None, str | None]
    heard: tuple[str | None, str | None]

    @property
    def completed_match(self):
        return self.number == ROUNDS


@dataclass
class Match:
    history: list[Round] = field(default_factory=list)

    def observations(self):
        totals = self.history[-1].totals if self.history else (0, 0)
        cues = []
        for player in range(2):
            other = 1 - player
            cue = {
                f"station:{STATION}", f"round:{len(self.history) + 1}", f"rounds:{ROUNDS}",
                f"score:self:{totals[player]}", f"score:other:{totals[other]}",
            }
            if self.history:
                previous = self.history[-1]
                cue.update({
                    f"previous:self:{previous.actions[player] or 'no-action'}",
                    f"previous:other:{previous.actions[other] or 'no-action'}",
                    f"previous:points:self:{previous.points[player]}",
                    f"previous:points:other:{previous.points[other]}",
                })
            cues.append(frozenset(cue))
        return tuple(cues)

    def resolve(self, actions, signals, heard):
        if len(self.history) >= ROUNDS:
            raise ValueError("a prisoners-choice match has exactly three rounds")
        if len(actions) != 2 or any(action is not None and action not in ACTIONS for action in actions):
            raise ValueError("each prisoner must choose cooperate or betray")
        points = (0, 0) if None in actions else PAYOFFS[actions]
        previous = self.history[-1].totals if self.history else (0, 0)
        result = Round(len(self.history) + 1, actions, points,
                       (previous[0] + points[0], previous[1] + points[1]), signals, heard)
        self.history.append(result)
        return result
