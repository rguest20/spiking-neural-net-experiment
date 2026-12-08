"""Scientific instrumentation and explicit research interventions for the Rust brain.

``brain.research`` is separate from the ordinary experience interface
(observations, action groups, elapsed time and outcomes). Environments must not
use it. Experiment harnesses and tests use it for:

* read-only views of neural state: immutable snapshots that never write back;
* explicit interventions: raw lattice ticks, contact and threshold edits,
  context resets, gate assignment, channel preallocation, action-recency mode
  changes and threshold treatments. Each one is a deliberate, named scientific control. Results that
  depend on one must not be presented as an emergent neural capability.
"""

from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from random import Random


class View:
    """An immutable attribute-style snapshot of engine state."""

    __slots__ = ("_data",)

    def __init__(self, data: Mapping):
        object.__setattr__(self, "_data", data)

    def __getattr__(self, name):
        try:
            value = self._data[name]
        except KeyError:
            raise AttributeError(name) from None
        return _wrap(name, value)

    def __setattr__(self, name, value):
        raise AttributeError("research views are read-only snapshots; use brain.research.set_* to intervene")

    def __getitem__(self, name):
        return _wrap(name, self._data[name])

    def __contains__(self, name):
        return name in self._data

    def get(self, name, default=None):
        return _wrap(name, self._data[name]) if name in self._data else default

    def __repr__(self):
        return f"View({self._data!r})"


_POSITION_LISTS = {"neighbours", "association_targets", "association_dirty", "sequence_targets"}


def _wrap(name, value):
    if name == "links" and isinstance(value, Mapping):
        return {target: View(link) for target, link in value.items()}
    if name in _POSITION_LISTS:
        return tuple(value)
    if name in ("prediction", "context", "conjunction_growth", "frustration_growth") and isinstance(value, Mapping):
        return View(value)
    return value


class Nodes(Mapping):
    """Read-only mapping from lattice position to a node snapshot."""

    def __init__(self, native):
        self._native = native

    def __getitem__(self, position):
        state = self._native.r_node(tuple(position))
        if state is None:
            raise KeyError(position)
        return View(state)

    def __contains__(self, position):
        return isinstance(position, tuple) and self._native.r_node(position) is not None

    def __iter__(self):
        return iter(self._native.r_positions())

    def __len__(self):
        return len(self._native.r_positions())

    def items(self):
        return [(position, View(state)) for position, state in self._native.r_nodes().items()]

    def values(self):
        return [View(state) for state in self._native.r_nodes().values()]


class DecisionNoise:
    """Reseedable, saveable decision noise for matched frozen probes."""

    def __init__(self, native):
        self._native = native

    def seed(self, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("the Rust engine accepts integer decision seeds only")
        self._native.seed_decisions(value)

    def getstate(self):
        words, index = self._native.r_decision_state()
        return ("rust-decisions", tuple(words), index)

    def setstate(self, state) -> None:
        tag, words, index = state
        if tag != "rust-decisions":
            raise ValueError("not a Rust decision-noise state")
        self._native.r_set_decision_state(list(words), index)

    def to_random(self) -> Random:
        """A ``random.Random`` holding the same generator state (the engine ports CPython's generator)."""
        _, words, index = self.getstate()
        rng = Random()
        rng.setstate((3, (*words, index), None))
        return rng

    def from_random(self, rng: Random) -> None:
        """Continue decision noise from a ``random.Random``'s current state."""
        version, internal, _ = rng.getstate()
        if version != 3:
            raise ValueError("unsupported random state version")
        self._native.r_set_decision_state(list(internal[:-1]), internal[-1])

    def choice(self, sequence):
        """Draw from decision noise exactly as ``random.Random.choice`` would, advancing it."""
        rng = self.to_random()
        value = rng.choice(sequence)
        self.from_random(rng)
        return value


class Research:
    """Instrumentation and named interventions for one brain (``brain.research``)."""

    def __init__(self, brain):
        self._brain = brain
        self._native = brain._native

    # ----- read-only views ---------------------------------------------------

    @property
    def nodes(self) -> Nodes:
        return Nodes(self._native)

    def node(self, position):
        return self.nodes.get(tuple(position))

    def link(self, source, target):
        state = self._native.r_link(tuple(source), tuple(target))
        return None if state is None else View(state)

    @property
    def spikes(self) -> frozenset:
        return frozenset(self._native.r_spikes())

    @property
    def clock(self) -> int:
        return self._native.r_clock()

    @property
    def lattice(self) -> View:
        """Lattice-wide state: clock, context, pending, traces, drive, gates, dynamics."""
        return View(self._native.r_lattice())

    @property
    def reward(self) -> View | None:
        state = self._native.r_reward()
        return None if state is None else View(state)

    @property
    def prediction(self) -> View | None:
        state = self._native.r_prediction()
        return None if state is None else View(state)

    @property
    def state(self) -> View:
        """Brain-level state: channels, motors, credit traces and grown cells."""
        return View(self._native.r_brain())

    def motors(self, menu) -> tuple:
        return tuple(self._native.motors(self._brain._menu(menu)))

    def receptor(self, menu, key):
        """Sensor position for a sensory channel key, or None if it has not grown."""
        return self._native.r_brain()["receptors"].get((self._brain._menu(menu), tuple(key)))

    def receptor_keys(self, menu) -> list:
        index = self._brain._menu(menu)
        return [key for (owner, key) in self._native.r_brain()["receptors"] if owner == index]

    def channels(self) -> list:
        """Shared sensory channels in allocation order, as (key, sensor) pairs."""
        return list(self._native.r_brain()["shared_receptors"])

    @staticmethod
    def relay(sensor):
        return (-1, sensor[1])

    def encode(self, features: Iterable[str], menu, *, grow: bool = False) -> frozenset:
        """Sensor positions an observation would drive (growth is an intervention)."""
        keys = self._brain._channel_keys(frozenset(features))
        index = self._brain._menu(menu)
        if keys is not None:
            return frozenset(self._native.r_encode_keys([list(key) for key in keys], index))
        return frozenset(self._native.r_encode(list(features), index, grow))

    def motor_gate(self) -> dict:
        """Motor suppression currents applied while sensing and idling."""
        return dict(self._native.r_motor_gate())

    def treatment(self) -> View | None:
        state = self._native.r_treatment()
        return None if state is None else View(state)

    # ----- explicit interventions -------------------------------------------

    @property
    def rng(self) -> DecisionNoise:
        return DecisionNoise(self._native)

    def tick(self, stimulus=(), *, learn: bool = False, competition=(), currents: Mapping | None = None) -> frozenset:
        """Advance the raw lattice one tick, bypassing the sensory and motor interface."""
        currents = [(tuple(position), float(value)) for position, value in (currents or {}).items()]
        return frozenset(self._native.r_tick([tuple(p) for p in stimulus or ()], bool(learn),
                                             [tuple(p) for p in competition], currents))

    def present(self, positions, menu, *, learn: bool) -> None:
        """Drive sensor positions as an action group's controller would (two ticks)."""
        self._native.r_present(self._brain._menu(menu), [tuple(p) for p in positions], bool(learn))

    def reset_activity(self) -> None:
        self._native.r_reset_activity()

    def reset_context(self) -> None:
        self._native.r_reset_context()

    def reset_tags(self) -> None:
        self._native.r_reset_tags()

    def set_context_mode(self, mode: str) -> None:
        self._native.r_set_context_mode(mode)

    def set_action_recency(self, mode: str, *, gain: float = 1.0, decay: float = 0.9) -> None:
        """Set recency mode on an experimental clone during training, as an explicit intervention."""
        if mode not in ("off", "global", "sensory"):
            raise ValueError("mode must be 'off', 'global' or 'sensory'")
        self._native.r_set_action_recency(mode, float(gain), float(decay))

    def set_continuous(self, menu, value: bool) -> None:
        """Override whether an action group keeps activity between observations."""
        self._native.r_set_continuous(self._brain._menu(menu), bool(value))

    def set_node(self, position, **fields) -> None:
        self._native.r_set_node(tuple(position), fields)

    def set_link(self, source, target, **fields) -> None:
        self._native.r_set_link(tuple(source), tuple(target), fields)

    def add_link(self, source, target, weight: float, *, plastic: bool = True) -> None:
        self._native.r_add_link(tuple(source), tuple(target), float(weight), bool(plastic))

    def remove_link(self, source, target) -> bool:
        return self._native.r_remove_link(tuple(source), tuple(target))

    def preallocate(self, key) -> None:
        """Create a sensory channel before experience (an explicit fixed-budget control)."""
        self._native.r_preallocate(list(key))

    def assign_gate(self, keep, release, move_motor, report_motors) -> None:
        """Assign the learned memory gate's winner on a frozen probe."""
        self._native.r_gate_override(tuple(keep), tuple(release), tuple(move_motor),
                                     [tuple(m) for m in report_motors])

    def reward_credit(self, trace: Mapping, reward: float, *, terminal: bool, curiosity: bool = False) -> bool:
        """Apply the brain's reward-credit rule to an explicit eligibility trace."""
        return self._native.r_reward_credit({(tuple(s), tuple(t)): float(v) for (s, t), v in trace.items()},
                                            float(reward), bool(terminal), bool(curiosity))

    def set_eligibility(self, trace: Mapping) -> None:
        self._native.r_set_eligibility([((tuple(s), tuple(t)), float(v)) for (s, t), v in trace.items()])

    def set_motor_bias(self, motor, value: float) -> None:
        self._native.r_set_motor_bias(tuple(motor), float(value))

    def mark_dirty(self, source, target) -> None:
        self._native.r_mark_dirty(tuple(source), tuple(target))

    @contextmanager
    def record_ticks(self):
        """Record every lattice tick while active (read-only instrumentation).

        Yields a list that is filled on exit with one dict per tick: ``tick``,
        ``previous`` and ``fired`` spikes, ``incoming`` (source, target, weight,
        effective weight) for each contact that carried drive, and ``cells``
        (position, potential, refractory, threshold, adaptation, membrane
        retention, adaptation decay before the tick, drive received).
        """
        rows: list = []
        self._native.r_record_ticks(True)
        try:
            yield rows
        finally:
            rows.extend(self._native.r_record_ticks(False))

    def set_counters(self, *, decisions: int | None = None) -> None:
        """Set bookkeeping counters (``decisions`` sets the exploration-annealing schedule)."""
        fields = {} if decisions is None else {"decisions": int(decisions)}
        self._native.r_set_counters(fields)

    def clear_dynamics(self) -> None:
        """Remove short-term facilitation and depression from every contact."""
        self._native.r_clear_dynamics()

    def set_lattice(self, *, spikes=None, traces: Mapping | None = None, learning_ticks: int | None = None) -> None:
        """Inject lattice-level state: the current spike set, recent-firing traces or the learning-tick count."""
        fields = {}
        if spikes is not None:
            fields["spikes"] = [tuple(p) for p in spikes]
        if traces is not None:
            fields["traces"] = {tuple(p): float(v) for p, v in traces.items()}
        if learning_ticks is not None:
            fields["learning_ticks"] = int(learning_ticks)
        self._native.r_set_lattice(fields)

    def install_treatment(self, seed: int, *, spread: float = 0.0, regulate: bool = False,
                          include_fixed_infrastructure: bool = False, sleep_on_reset: bool = True,
                          track_paths: bool = True) -> None:
        """Install threshold diversity/regulation with work measurement (non-associative brains)."""
        self._native.r_install_treatment(seed, float(spread), bool(regulate), bool(include_fixed_infrastructure),
                                         bool(sleep_on_reset), bool(track_paths))

    def treatment_phase(self, training: bool, *, regulate: bool = True) -> None:
        self._native.r_treatment_phase(bool(training), bool(regulate))
