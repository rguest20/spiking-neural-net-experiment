"""Persistent cooperation environment and independent learners."""

from collections import Counter
from dataclasses import dataclass, field, replace
from random import Random

from brain.cooperative import CREDIT_MODES, CURIOSITY_MODES, EXPLORATION_MODES, PLASTICITY_MODES, CooperativeBrain
from brain.spiking_brain import SpikingBrain
from rule_crossing.simulator import VARIATIONS
from . import prisoners_choice


STATIONS = ("grove", "vault", "bench")
SIGNALS = ("emit:0", "emit:1", "emit:2", "emit:3", "silent")
ENTRIES = tuple(f"enter:{station}" for station in STATIONS)
WAITING_ENTRIES = (*ENTRIES, "wait")
GROVE_ACTIONS = ("eat", "ignore")
VAULT_ACTIONS = ("use:red", "use:blue", "use:amber")
BENCH_ACTIONS = ("gate:sun", "gate:moon")
MENUS = (SIGNALS, ENTRIES, WAITING_ENTRIES, GROVE_ACTIONS, VAULT_ACTIONS, BENCH_ACTIONS)
SPECIES = ("spotted", "striped", "starry")
RUNES = ("alpha", "beta", "gamma")
ACTIVITIES = {
    "grove": (0, SPECIES, GROVE_ACTIONS),
    "vault": (1, RUNES, VAULT_ACTIONS),
    "bench": (0, ("same", "diff"), BENCH_ACTIONS),
}
CONDITIONS = ("normal", "disconnected", "shuffled", "no-observation", "stable", "mutual", "random")
REWARD_SCHEMES = ("legacy", "neutral-entry", "missed-harvest", "task-outcome")
BASIC_TRAINING_STAGES = tuple((level, station) for level in ("public", "private") for station in STATIONS) + (
    ("raw-private", "bench"), ("partner-introduction", "introduction"),
)
SPOTLIGHT_BONUS = 0.25
Cue = frozenset[str]


@dataclass(frozen=True)
class Config:
    rounds: int = 1200
    sleep_every: int = 16
    sleep_turns: int = 2
    sleep_offsets: tuple[int, int] = (0, 8)
    raw_traits: bool = False
    intrinsic: bool = False
    signal_ticks: int = 3
    protocol: str = "conversation"
    plasticity: str = "baseline"
    rewards: str = "task-outcome"
    spotlight: bool = False
    warmup_rounds: int = 0
    depletion_turns: int = 12
    curiosity: str = "none"
    credit: str = "relay"
    exploration: str = "standard"
    basic_training_rounds: int = 0
    prisoners_choice: bool = False
    prisoners_signal_ticks: int = 1
    prisoners_feedback: str = "round"
    shared_brain: bool = True

    @property
    def stations(self):
        return (*STATIONS, prisoners_choice.STATION) if self.prisoners_choice else STATIONS

    @property
    def entries(self):
        return tuple(f"enter:{station}" for station in self.stations)

    def __post_init__(self):
        if self.rounds < 1 or self.sleep_every < 0 or self.sleep_turns < 1:
            raise ValueError("rounds and sleep duration must be positive; sleep period may be zero")
        if self.signal_ticks < 1 or self.prisoners_signal_ticks < 1:
            raise ValueError("signal ticks must be positive")
        if self.prisoners_feedback not in ("round", "match"):
            raise ValueError("prisoner feedback must be round or match")
        if self.warmup_rounds < 0 or self.depletion_turns < 1:
            raise ValueError("warmup rounds must be nonnegative and depletion turns positive")
        if self.basic_training_rounds < 0:
            raise ValueError("basic training rounds must be nonnegative")
        if self.basic_training_rounds and self.warmup_rounds:
            raise ValueError("choose basic training or staged warmup, not both")
        if self.protocol not in ("conversation", "original"):
            raise ValueError("protocol must be conversation or original")
        if self.plasticity not in PLASTICITY_MODES:
            raise ValueError(f"unknown plasticity mode {self.plasticity!r}")
        if self.rewards not in REWARD_SCHEMES:
            raise ValueError(f"unknown reward scheme {self.rewards!r}")
        if self.curiosity not in CURIOSITY_MODES:
            raise ValueError(f"unknown curiosity mode {self.curiosity!r}")
        if self.credit not in CREDIT_MODES or self.exploration not in EXPLORATION_MODES:
            raise ValueError("unknown credit or exploration mode")
        if self.plasticity == "covariance" and self.credit != "relay":
            raise ValueError("covariance eligibility requires relay-centered reward credit")
        if self.plasticity == "value" and self.credit != "action":
            raise ValueError("value plasticity requires action-conditioned reward credit")
        if self.intrinsic and self.curiosity != "none":
            raise ValueError("legacy intrinsic bonus and local curiosity cannot be combined")
        if self.sleep_every and any(not 0 <= offset < self.sleep_every for offset in self.sleep_offsets):
            raise ValueError("sleep offsets must be within the sleep period")


@dataclass(frozen=True)
class Rules:
    first_safe: str
    next_safe: str
    keys: tuple[str, ...]

    @classmethod
    def generate(cls, seed):
        rng = Random(seed)
        first, second = rng.sample(SPECIES, 2)
        return cls(first, second, tuple(rng.sample(VAULT_ACTIONS, len(VAULT_ACTIONS))))


class Channel:
    def __init__(self, mode, seed):
        self.mode = mode
        self.rng = Random(seed), Random(seed + 1)
        self.history = [Counter(dict.fromkeys(SIGNALS[:-1], 1)) for _ in range(2)]

    def deliver(self, action, recipient):
        muted = ("mute-b", "mute-a")[recipient]
        if action not in SIGNALS[:-1] or self.mode in {"disconnected", muted}:
            return None
        if self.mode == "shuffled":
            counts = self.history[recipient]
            replacement = self.rng[recipient].choices(SIGNALS[:-1], [counts[token] for token in SIGNALS[:-1]])[0]
            counts[action] += 1
            action = replacement
        return action.replace("emit:", "heard:", 1)

    def exchange(self, emissions, asleep):
        """Deliver a snapshot of two simultaneous emissions to separate inputs."""
        if any(asleep):
            return None, None
        return self.deliver(emissions[1], 0), self.deliver(emissions[0], 1)


@dataclass(frozen=True)
class Exchange:
    observations: tuple[Cue, Cue]
    signals: tuple[str | None, str | None]
    heard: tuple[str | None, str | None]


@dataclass(frozen=True)
class Trial:
    station: str
    state: str
    informed: int
    observation: Cue
    receiver_base: Cue
    correct: str

    def cues(self) -> tuple[Cue, Cue]:
        if self.informed == 0:
            return self.observation, self.receiver_base
        return self.receiver_base, self.observation


@dataclass(frozen=True)
class Outcome:
    event: str
    reward: float
    success: bool
    diagnostic: str | None = None
    spotlight_bonus: float = 0.0


@dataclass(frozen=True)
class Spotlight:
    station: str
    informed: int


class World:
    def __init__(self, seed, rules, *, raw_traits=False, heldout=False, rewards="task-outcome", spotlight=False,
                 depletion_turns=12, prisoners=False):
        self.rules = rules
        self.stations = (*STATIONS, prisoners_choice.STATION) if prisoners else STATIONS
        self.entries = tuple(f"enter:{station}" for station in self.stations)
        self.prisoners: prisoners_choice.Match | None = None
        seeds = Random(seed)
        self.scenes = {station: Random(seeds.getrandbits(64)) for station in self.stations}
        self.noise = {(station, role): Random(seeds.getrandbits(64))
                      for station in self.stations for role in (0, 1)}
        self.travelers = Random(seeds.getrandbits(64))
        self.spotlights = Random(seeds.getrandbits(64))
        self.spotlight_enabled = spotlight
        if depletion_turns < 1:
            raise ValueError("depletion turns must be positive")
        self.depletion_turns = depletion_turns
        self.spotlight_count = 0
        self.pending_spotlight: Spotlight | None = None
        self.entry_reward = 0.25 if rewards in ("legacy", "missed-harvest") else 0.0
        self.missed_harvest = -0.20 if rewards in ("missed-harvest", "task-outcome") else 0.0
        self.raw_traits = raw_traits
        self.heldout = heldout
        self.lobby_turn = 0
        self.wins = dict.fromkeys(self.stations, 0)
        self.ready_at = dict.fromkeys(self.stations, 0)
        self.return_pending: set[str] = set()
        self.station = None
        self.reversed = False

    def ready(self, station):
        return self.lobby_turn >= self.ready_at[station]

    def statuses(self):
        return frozenset(f"{station}:{'ready' if self.ready(station) else 'depleted'}" for station in self.stations)

    def offer_spotlight(self):
        if not self.spotlight_enabled:
            return None
        ready = [station for station in self.stations if self.ready(station)]
        if not ready:
            return None
        offer = Spotlight(self.spotlights.choice(ready), self.spotlight_count % 2)
        self.spotlight_count += 1
        return offer

    def leave_station(self):
        self.station = None
        self.pending_spotlight = None
        self.prisoners = None

    def commit(self, actions, asleep, *, spotlight=None):
        self.leave_station()
        if any(asleep):
            attempted = any(action in self.entries for action in actions)
            outcome = Outcome("partner_asleep" if attempted else "waited", -0.25 if attempted else 0.0, False)
        elif actions[0] != actions[1] or actions[0] not in self.entries:
            outcome = Outcome("alone_failed", -0.25, False)
        else:
            station = actions[0].removeprefix("enter:")
            if self.ready(station):
                self.station = station
                if station == prisoners_choice.STATION:
                    self.prisoners = prisoners_choice.Match()
                if self.spotlight_enabled and spotlight is not None and spotlight.station == station:
                    self.pending_spotlight = spotlight
                outcome = Outcome(f"entered:{station}", self.entry_reward, True)
            else:
                outcome = Outcome("station_depleted", -0.25, False)
        self.lobby_turn += 1
        for station in self.stations:
            if self.lobby_turn == self.ready_at[station]:
                self.wins[station] = 0
                self.return_pending.add(station)
        return outcome

    def clutter(self, station, agent):
        start = 8 if self.heldout else 0
        marks = self.noise[station, agent].sample(range(start, start + 8), 2)
        if station == "bench" and agent == ACTIVITIES[station][0]:
            traits = tuple(VARIATIONS)
            clutter = set()
            for mark in marks:
                variant, trait_index = divmod(mark, len(traits))
                trait = traits[trait_index]
                clutter.add(f"clutter:{trait}:{VARIATIONS[trait][variant]}")
            return frozenset(clutter)
        return frozenset(f"clutter:{mark}" for mark in marks)

    def trial(self, station, state=None):
        if station == prisoners_choice.STATION:
            raise ValueError("prisoners-choice uses simultaneous match rounds, not correct-action trials")
        informed, states, _ = ACTIVITIES[station]
        if state is None:
            state = self.scenes[station].choice(states)
        base = frozenset({f"station:{station}"})
        receiver = base | self.clutter(station, 1 - informed)
        if station == "grove":
            safe = self.rules.next_safe if self.reversed else self.rules.first_safe
            correct = "eat" if state == safe else "ignore"
            sensory = {f"species:{state}"}
        elif station == "vault":
            correct = self.rules.keys[RUNES.index(state)]
            sensory = {f"rune:{state}"}
        else:
            correct = "gate:sun" if state == "same" else "gate:moon"
            if self.raw_traits:
                first = {trait: self.travelers.choice(values) for trait, values in VARIATIONS.items()}
                second = {
                    trait: self.travelers.choice(tuple(value for value in values if
                                                       trait != "hair" or value != first[trait]))
                    for trait, values in VARIATIONS.items()
                }
                if state == "same":
                    second["hair"] = first["hair"]
                sensory = {f"traveler:{side}:{trait}:{value}" for side, traits in
                           (("left", first), ("right", second)) for trait, value in traits.items()}
            else:
                sensory = {f"pair:{state}"}
        return Trial(station, state, informed, base | sensory | self.clutter(station, informed), receiver, correct)

    def resolve(self, trial, action, *, persistent=True):
        if action is not None and action not in ACTIVITIES[trial.station][2]:
            raise ValueError("action is unavailable at this station")
        success = action == trial.correct
        if action is None:
            missed = "safe_missed" if trial.station == "grove" and trial.correct == "eat" else None
            outcome = Outcome("no_action", self.missed_harvest if missed else 0.0, False, missed)
        elif trial.station == "grove":
            if action == "ignore":
                outcome = Outcome("ignored", 0.0 if success else self.missed_harvest, success,
                                  "toxic_avoided" if success else "safe_missed")
            else:
                outcome = Outcome("food_shared" if success else "sick", 1.0 if success else -1.0, success)
        else:
            events = ("door_open", "door_locked") if trial.station == "vault" else ("sorted_ok", "sorted_wrong")
            outcome = Outcome(events[not success], 1.0 if success else -1.0, success)
        if persistent:
            if (outcome.reward > 0 and self.pending_spotlight is not None
                    and self.pending_spotlight.station == trial.station):
                outcome = replace(outcome, reward=outcome.reward + SPOTLIGHT_BONUS, spotlight_bonus=SPOTLIGHT_BONUS)
            if outcome.success:
                self.wins[trial.station] += 1
                if self.wins[trial.station] == 6:
                    self.ready_at[trial.station] = self.lobby_turn + self.depletion_turns
            self.leave_station()
        return outcome


@dataclass
class Turn:
    number: int
    station: str
    outcome: Outcome
    asleep: tuple[bool, bool] = (False, False)
    sleep_start: tuple[bool, bool] = (False, False)
    signals: tuple = (None, None)
    heard: tuple = (None, None)
    actions: tuple = (None, None)
    observations: tuple = (frozenset(), frozenset())
    signal_observations: tuple = (frozenset(), frozenset())
    ready: int = 0
    state: str | None = None
    reversed: bool = False
    tie_breaks: int = 0
    quiet: int = 0
    credit: tuple = (None, None)
    witnessed: tuple = (frozenset(), frozenset())
    witnessed_credit: tuple = (False, False)
    recovered_entry: bool = False
    depleted_attempts: int = 0
    interrupted: str | None = None
    conversation: tuple[Exchange, ...] = ()
    spotlight: Spotlight | None = None
    practice_level: str | None = None
    prisoners_round: prisoners_choice.Round | None = None
    entry_options: int = 3


def pair(seed, *, plasticity="baseline", curiosity="none", credit="relay", exploration="standard", prisoners=False,
         shared_brain=True, relay_copies=1, context_mode="off"):
    menus = MENUS
    if prisoners:
        entries = (*ENTRIES, f"enter:{prisoners_choice.STATION}")
        menus = (SIGNALS, entries, (*entries, "wait"), GROVE_ACTIONS, VAULT_ACTIONS, BENCH_ACTIONS,
                 prisoners_choice.ACTIONS)
    brain_type = SpikingBrain if shared_brain else CooperativeBrain
    if not shared_brain and relay_copies != 1:
        raise ValueError("relay copies require the shared brain")
    options = {"relay_copies": relay_copies} if shared_brain else {}
    return tuple(brain_type(menus, seed * 1009 + agent, plasticity=plasticity, curiosity=curiosity,
                            credit=credit, exploration=exploration, context_mode=context_mode, **options)
                 for agent in range(2))


@dataclass
class Playground:
    world: World
    agents: tuple[CooperativeBrain, CooperativeBrain]
    channel: Channel
    config: Config = field(default_factory=Config)
    plastic: tuple[bool, bool] = (True, True)
    watch: bool = True
    random_policy: bool = False
    sleep_until: list[int] = field(default_factory=lambda: [0, 0])
    history: list[Turn] = field(default_factory=list)
    warmup_history: list[Turn] = field(default_factory=list)
    basic_training_pending: bool = False

    def _choose(self, i, cue, menu):
        if self.random_policy:
            return self.agents[i].rng.choice(menu), 0, 0
        brain = self.agents[i]
        action = brain.choose(cue, menu, learn=self.plastic[i])
        return action, brain.last_tied, brain.last_quiet

    def _credit(self, outcome, asleep, *, terminal):
        credited = [None, None]
        for i, brain in enumerate(self.agents):
            if not asleep[i]:
                brain.receive_outcome(outcome.event)
            if self.plastic[i] and not asleep[i] and not self.random_policy:
                reward = outcome.reward
                if self.config.intrinsic and terminal:
                    reward += min(max(0.0, 1.0 - reward), 0.08 * abs(reward - brain.expectation))
                if reward or terminal:
                    brain.feedback(reward, terminal=terminal)
                credited[i] = round(reward, 3)
        return tuple(credited)

    def _watch_moves(self, actions, menus, cues, outcome, asleep, *, terminal):
        credited = []
        visible = self.watch and not any(asleep)
        for i, brain in enumerate(self.agents):
            partner = 1 - i
            action = actions[partner] if visible else None
            # A matched action already gets the agent's own direct credit.
            learn = self.plastic[i] and not self.random_policy and action != actions[i]
            credited.append(brain.observe_move(
                cues[i], menus[partner], action, outcome.event, outcome.reward, learn=learn, terminal=terminal,
            ))
        return tuple(brain.witnessed_cues for brain in self.agents), tuple(credited)

    def _converse(self, bases, asleep, *, informed=None, ticks=None):
        original = self.config.protocol == "original"
        speakers = tuple(not asleep[i] and (not original or informed is None or informed == i)
                         for i in range(2))
        exchanges = []
        ties = quiet = 0
        for _ in range(ticks if ticks is not None else (1 if original else self.config.signal_ticks)):
            cues = self._sense(bases, asleep)
            decisions = [self._choose(i, cues[i], SIGNALS) if speakers[i] else (None, 0, 0) for i in range(2)]
            signals = tuple(decision[0] for decision in decisions)
            heard = self.channel.exchange(signals, asleep)
            for brain, pulse in zip(self.agents, heard):
                if original:
                    brain.incoming_activity.clear()
                brain.receive_signal(pulse.removeprefix("heard:") if pulse else None)
            exchanges.append(Exchange(cues, signals, heard))
            ties += sum(decision[1] for decision in decisions)
            quiet += sum(decision[2] for decision in decisions)
        return tuple(exchanges), ties, quiet

    def _sense(self, bases, asleep):
        return tuple(brain.sensed(base) if not sleeping else frozenset()
                     for brain, base, sleeping in zip(self.agents, bases, asleep))

    def _activity(self, station, number, asleep, starts, *, persistent=True, public_actor=None):
        if station == prisoners_choice.STATION:
            return self._prisoners_round(number, asleep, starts, persistent=persistent)
        trial = self.world.trial(station)
        receiver = 1 - trial.informed
        bases = trial.cues()
        if public_actor is not None:
            receiver = public_actor
            bases = (trial.observation, trial.observation)
        if self.config.protocol == "original":
            for brain in self.agents:
                brain.incoming_activity.clear()
        conversation, ties, quiet = self._converse(bases, asleep, informed=trial.informed)
        cues = self._sense(bases, asleep)
        menu = ACTIVITIES[station][2]
        action, tied_action, quiet_action = self._choose(receiver, cues[receiver], menu)
        outcome = self.world.resolve(trial, action, persistent=persistent)
        actions = (action, None) if receiver == 0 else (None, action)
        credit = self._credit(outcome, asleep, terminal=True)
        witnessed, watched_credit = self._watch_moves(actions, (menu, menu), cues, outcome, asleep, terminal=True)
        if self.config.protocol == "original":
            for brain in self.agents:
                brain.incoming_activity.clear()
        return Turn(number, station, outcome, asleep, starts, conversation[-1].signals, conversation[-1].heard,
                    actions, cues, conversation[0].observations, state=trial.state, reversed=self.world.reversed,
                    tie_breaks=ties + tied_action, quiet=quiet + quiet_action,
                    credit=credit, witnessed=witnessed, witnessed_credit=watched_credit, conversation=conversation)

    def _prisoners_round(self, number, asleep, starts, *, persistent):
        if not self.config.prisoners_choice:
            raise ValueError("prisoners-choice is not enabled")
        if any(asleep):
            for brain in self.agents:
                brain.eligibility.clear()
            return Turn(number, prisoners_choice.STATION, Outcome("prisoners_waiting", 0.0, False), asleep, starts)
        if self.world.prisoners is None:
            self.world.prisoners = prisoners_choice.Match()
        match = self.world.prisoners
        bases = tuple(cue | self.world.clutter(prisoners_choice.STATION, player)
                      for player, cue in enumerate(match.observations()))
        conversation, ties, quiet = self._converse(bases, asleep, ticks=self.config.prisoners_signal_ticks)
        cues = self._sense(bases, asleep)
        decisions = tuple(self._choose(player, cues[player], prisoners_choice.ACTIONS) for player in range(2))
        actions = tuple(decision[0] for decision in decisions)
        result = match.resolve(actions, conversation[-1].signals, conversation[-1].heard)
        event = ("prisoners_no_action" if None in actions else
                 "prisoners_mutual_cooperate" if actions == ("cooperate", "cooperate") else
                 "prisoners_mutual_betray" if actions == ("betray", "betray") else "prisoners_single_betray")
        credit = []
        for player, brain in enumerate(self.agents):
            brain.receive_outcome(event)
            brain.environment_cues |= frozenset({
                f"previous:self:{actions[player] or 'no-action'}",
                f"previous:other:{actions[1 - player] or 'no-action'}",
                f"previous:points:self:{result.points[player]}",
                f"previous:points:other:{result.points[1 - player]}",
            })
            ready = self.config.prisoners_feedback == "round" or result.completed_match
            if self.plastic[player] and not self.random_policy and ready:
                reward = (result.points[player] if self.config.prisoners_feedback == "round"
                          else result.totals[player])
                brain.feedback(float(reward), terminal=True)
                credit.append(float(reward))
            else:
                credit.append(None)
        if result.completed_match:
            if persistent:
                self.world.wins[prisoners_choice.STATION] += 1
                if self.world.wins[prisoners_choice.STATION] == 6:
                    self.world.ready_at[prisoners_choice.STATION] = (
                        self.world.lobby_turn + self.world.depletion_turns
                    )
                self.world.leave_station()
            else:
                self.world.prisoners = None
        return Turn(number, prisoners_choice.STATION,
                    Outcome(event, sum(result.points) / 2, False), asleep, starts,
                    result.signals, result.heard, actions, cues, conversation[0].observations,
                    tie_breaks=ties + sum(decision[1] for decision in decisions),
                    quiet=quiet + sum(decision[2] for decision in decisions), credit=tuple(credit),
                    conversation=conversation, prisoners_round=result)

    def _introduction(self, number, asleep, starts, informed):
        target = self.world.spotlights.choice(self.world.stations)
        public = frozenset({"station:lobby", "partner:awake", *(f"{station}:ready" for station in self.world.stations)})
        bases = tuple(public | {f"spotlight:{target}"} if i == informed else public for i in range(2))
        conversation, ties, quiet = self._converse(bases, asleep)
        cues = self._sense(bases, asleep)
        decisions = tuple(self._choose(i, cues[i], self.world.entries) for i in range(2))
        actions = tuple(decision[0] for decision in decisions)
        success = all(action == f"enter:{target}" for action in actions)
        outcome = Outcome("practice_coordinated" if success else "practice_mismatch",
                          1.0 if success else -1.0, success)
        credit = self._credit(outcome, asleep, terminal=True)
        return Turn(number, "introduction", outcome, asleep, starts, conversation[-1].signals,
                    conversation[-1].heard, actions, cues, conversation[0].observations,
                    tie_breaks=ties + sum(decision[1] for decision in decisions),
                    quiet=quiet + sum(decision[2] for decision in decisions),
                    credit=credit, conversation=conversation, spotlight=Spotlight(target, informed))

    def _lobby(self, number, asleep, starts):
        public = self.world.statuses() | {"station:lobby"}
        spotlight = None if any(asleep) else self.world.offer_spotlight()
        bases = tuple(public | {f"partner:{'asleep' if asleep[1 - i] else 'awake'}"} for i in range(2))
        if spotlight is not None:
            bases = tuple(base | {f"spotlight:{spotlight.station}"} if i == spotlight.informed else base
                          for i, base in enumerate(bases))
        conversation, ties, quiet = self._converse(bases, asleep)
        after = self._sense(bases, asleep)
        menus = tuple((*self.world.entries, "wait") if asleep[1 - i] else self.world.entries for i in range(2))
        choices = [self._choose(i, after[i], menus[i]) if not asleep[i] else (None, 0, 0) for i in range(2)]
        actions = tuple(item[0] for item in choices)
        ready = sum(self.world.ready(station) for station in self.world.stations)
        attempted = actions[0].removeprefix("enter:") if actions[0] in self.world.entries else None
        recovered = attempted in self.world.return_pending
        depleted = sum(action in self.world.entries and not self.world.ready(action.removeprefix("enter:"))
                       for action in actions)
        outcome = self.world.commit(actions, asleep, spotlight=spotlight)
        if outcome.success:
            self.world.return_pending.discard(attempted)
        credit = self._credit(outcome, asleep, terminal=not outcome.success)
        witnessed, watched_credit = self._watch_moves(
            actions, menus, after, outcome, asleep, terminal=not outcome.success,
        )
        return Turn(number, "lobby", outcome, asleep, starts, conversation[-1].signals, conversation[-1].heard,
                    actions, after, conversation[0].observations,
                    ready=ready, reversed=self.world.reversed,
                    tie_breaks=ties + sum(item[1] for item in choices),
                    quiet=quiet + sum(item[2] for item in choices), credit=credit,
                    witnessed=witnessed, witnessed_credit=watched_credit,
                    recovered_entry=outcome.success and recovered, depleted_attempts=depleted,
                    conversation=conversation, spotlight=spotlight, entry_options=len(self.world.entries))

    def _step(self, number, *, station=None, public_actor=None):
        starts = tuple(
            bool(self.config.sleep_every and number > 0
                 and number % self.config.sleep_every == offset and number >= self.sleep_until[i])
            for i, offset in enumerate(self.config.sleep_offsets)
        )
        for i, starts_now in enumerate(starts):
            if starts_now:
                self.sleep_until[i] = number + self.config.sleep_turns
                if self.plastic[i] and not self.random_policy:
                    self.agents[i].sleep()
                else:
                    self.agents[i].reset_perception()
        asleep = tuple(number < boundary for boundary in self.sleep_until)
        if station is not None:
            if any(asleep):
                turn = Turn(number, "warmup", Outcome("practice_interrupted", 0.0, False), asleep, starts)
                for i, brain in enumerate(self.agents):
                    if self.plastic[i]:
                        brain.eligibility.clear()
                return turn
            if station == "introduction":
                return self._introduction(number, asleep, starts, public_actor)
            return self._activity(station, number, asleep, starts, persistent=False, public_actor=public_actor)
        interrupted = None
        if self.world.station == prisoners_choice.STATION:
            return self._prisoners_round(number, asleep, starts, persistent=True)
        if self.world.station is not None and any(asleep):
            interrupted = self.world.station
            self.world.leave_station()
            for i, brain in enumerate(self.agents):
                if self.plastic[i]:
                    brain.eligibility.clear()
        if self.world.station is None:
            turn = self._lobby(number, asleep, starts)
        else:
            turn = self._activity(self.world.station, number, asleep, starts)
        turn.interrupted = interrupted
        return turn

    def warmup(self):
        if self.history or self.warmup_history:
            raise ValueError("warmup must precede free play and may only run once")
        self.world.reversed = False
        practiced = idle = 0
        while practiced < self.config.warmup_rounds:
            station = self.world.stations[(practiced // 15) % len(self.world.stations)]
            turn = self._step(len(self.warmup_history), station=station)
            self.warmup_history.append(turn)
            if turn.station == station:
                practiced += 1
                idle = 0
            else:
                idle += 1
                if idle > self.config.sleep_every + self.config.sleep_turns:
                    raise ValueError("sleep schedule leaves no shared awake time for staged practice")
        self.world.prisoners = None
        return self.warmup_history

    def basic_training(self):
        """One fixed practice block at each supported level, without a mastery gate."""
        if not self.config.basic_training_rounds or not any(self.plastic):
            raise ValueError("basic training requires a positive practice budget and an active learner")
        if self.history or self.warmup_history:
            raise ValueError("basic training must precede free play and may only run once")
        raw_traits = self.world.raw_traits
        try:
            self.world.reversed = False
            stages = BASIC_TRAINING_STAGES
            if self.config.prisoners_choice:
                stages = (*stages[:-1], ("mutual", prisoners_choice.STATION), stages[-1])
            for level, station in stages:
                self.world.raw_traits = level == "raw-private"
                practiced = idle = 0
                budget = self.config.basic_training_rounds * (2 if level == "public" else 1)
                if station == prisoners_choice.STATION:
                    budget *= prisoners_choice.ROUNDS
                while practiced < budget:
                    actor = practiced % 2 if level in ("public", "partner-introduction") else None
                    turn = self._step(len(self.warmup_history), station=station, public_actor=actor)
                    turn.practice_level = f"{level}:{station}"
                    self.warmup_history.append(turn)
                    if turn.station == station:
                        practiced += 1
                        idle = 0
                    else:
                        idle += 1
                        if idle > self.config.sleep_every + self.config.sleep_turns:
                            raise ValueError("sleep schedule leaves no shared awake time for basic training")
        finally:
            self.world.raw_traits = raw_traits
        self.basic_training_pending = False
        return self.warmup_history

    def step(self, *, reversal=None):
        number = len(self.warmup_history) + len(self.history)
        self.world.reversed = len(self.history) >= self.config.rounds // 2 if reversal is None else reversal
        turn = self._step(number)
        self.history.append(turn)
        return turn

    def run(self, rounds=None, *, reversal=None):
        if self.basic_training_pending:
            self.basic_training()
        for _ in range(self.config.rounds if rounds is None else rounds):
            self.step(reversal=reversal)
        return self.history
