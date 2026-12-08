"""Independent spiking action competition with delayed and observed credit."""

from dataclasses import dataclass, field
from collections.abc import Mapping
from itertools import combinations
from math import isclose, isfinite, log, sqrt
from random import Random

from .lattice import Position, SpikingLattice, SpikingNode
from .motor import MotorController
from .sleep_replay import LABILE_LIMIT, ReplayNode, ReplaySynapse


PLASTICITY_MODES = ("baseline", "habituation", "prediction-error", "accumulation", "combined",
                    "aversive", "competitive", "aversive-competitive", "symmetric", "covariance",
                    "value", "precision-aversive")
CURIOSITY_MODES = ("none", "novelty", "progress")
CREDIT_MODES = ("relay", "action")
EXPLORATION_MODES = ("standard", "broad", "homeostatic", "terminal-homeostatic", "reward-homeostatic",
                     "leaky-homeostatic", "local-homeostatic", "action-recency")


@dataclass
class ActionPrediction:
    intermediate_reward: float = 0.0
    terminal_reward: float = 0.0
    curiosity_prediction: float = 0.0
    fast_error: float = 0.0
    slow_error: float = 0.0
    curiosity_observations: int = 0
    activity_average: float = 0.0


@dataclass
class CreditSynapse(ReplaySynapse):
    prediction: ActionPrediction = field(default_factory=ActionPrediction)
    motor_inhibition: float = 0.0
    # Optional fast, decaying component of reward-learned efficacy (zero unless enabled).
    fast: float = 0.0

    def refresh_weight(self):
        self.weight = max(0.0, max(self.labile, self.stable) + self.fast)


@dataclass
class CreditRelay(ReplayNode):
    """Local firing history and expectations for the two feedback horizons."""

    hits: int = 0
    intermediate_reward: float = 0.0
    terminal_reward: float = 0.0
    curiosity_prediction: float = 0.0
    fast_error: float = 0.0
    slow_error: float = 0.0
    curiosity_observations: int = 0
    self_recurrence: Position | None = None

    def learn(self, spikes: set[Position], excitatory_spikes: set[Position], fired: bool, trace: float,
              *, modulation: Mapping[Position, float] | None = None):
        super().learn(spikes, excitatory_spikes, fired, trace, modulation=modulation)
        if self.self_recurrence is None or fired or trace < 0.25:
            return
        link = self.links.get(self.self_recurrence)
        if link is not None and link.plastic:
            if not isinstance(link, ReplaySynapse):
                raise TypeError("a recurrent credit link must be a replay synapse")
            factor = modulation.get(self.self_recurrence, 1.0) if modulation is not None else 1.0
            link.labile *= 1 - 0.05 * factor
            link.refresh_weight()

    def forge_link(self, target: Position, weight: float, *, plastic: bool = True):
        super().forge_link(target, weight, plastic=plastic)
        link = self.links[target]
        if plastic and not isinstance(link, CreditSynapse):
            self.links[target] = CreditSynapse(**vars(link))


class CooperativeBrain:
    """A sparse sensorimotor lattice with separate effector groups.

    An effector group describes the actions physically available in a sub-step.
    Every group uses the same encoding and local plasticity. No input needs
    to be labelled as significant or as a memory cue.
    """

    _motor_learning = False

    def __init__(self, menus: tuple[tuple[str, ...], ...], seed: int, *, plasticity: str = "baseline",
                 curiosity: str = "none", credit: str = "relay", exploration: str = "standard",
                 context_mode: str = "off", action_recency_gain: float = 1.0,
                 action_recency_decay: float = 0.9):
        if plasticity not in PLASTICITY_MODES:
            raise ValueError(f"unknown plasticity mode {plasticity!r}")
        if curiosity not in CURIOSITY_MODES:
            raise ValueError(f"unknown curiosity mode {curiosity!r}")
        if credit not in CREDIT_MODES or exploration not in EXPLORATION_MODES:
            raise ValueError("unknown credit or exploration mode")
        if (isinstance(action_recency_gain, bool) or not isfinite(action_recency_gain)
                or action_recency_gain <= 0):
            raise ValueError("action recency gain must be finite and positive")
        if (isinstance(action_recency_decay, bool) or not isfinite(action_recency_decay)
                or not 0 < action_recency_decay < 1):
            raise ValueError("action recency decay must be finite and in (0, 1)")
        if plasticity == "covariance" and credit != "relay":
            raise ValueError("covariance eligibility requires relay-centered reward credit")
        if plasticity == "value" and credit != "action":
            raise ValueError("value plasticity requires action-conditioned reward credit")
        self.plasticity_mode = plasticity
        self.credit_mode = credit
        self.exploration_mode = exploration
        self.curiosity = curiosity
        self.action_credit = credit == "action"
        self.broad_exploration = exploration == "broad"
        self.action_recency = exploration == "action-recency"
        self.action_recency_gain = float(action_recency_gain)
        self.action_recency_decay = float(action_recency_decay)
        self.terminal_homeostasis = exploration in ("terminal-homeostatic", "reward-homeostatic")
        self.local_homeostasis = exploration == "local-homeostatic"
        self.leaky_homeostasis = exploration == "leaky-homeostatic" or self.local_homeostasis
        self.homeostatic = exploration == "homeostatic" or self.terminal_homeostasis or self.leaky_homeostasis
        self.reward_homeostasis = exploration == "reward-homeostatic"
        self.motor_bias: dict[Position, float] = {}
        combined = plasticity in ("combined", "aversive", "competitive", "aversive-competitive", "symmetric",
                                  "covariance", "value", "precision-aversive")
        self.covariance = plasticity == "covariance"
        self.value_plasticity = plasticity == "value"
        self.habituation = (plasticity == "habituation" or combined) and not (
            self.covariance or self.value_plasticity
        )
        self.prediction_error = plasticity == "prediction-error" or combined or self.action_credit
        self.accumulation = plasticity == "accumulation" or combined
        self.precision_aversive = plasticity == "precision-aversive"
        self.aversive = plasticity in ("aversive", "aversive-competitive", "symmetric") or self.precision_aversive
        self.symmetric = plasticity == "symmetric"
        self.competitive = plasticity in ("competitive", "aversive-competitive")
        self.rng = Random(seed)
        self.initialization = Random(seed ^ 0x5A17)
        self.lattice = self._make_lattice(context_mode)
        self.controllers = {}
        self.receptors: dict[tuple[tuple[str, ...], tuple[str, ...]], Position] = {}
        for row, menu in enumerate(menus, 1):
            motors = tuple((row, index) for index in range(len(menu)))
            for position in motors:
                self.lattice.nodes[position] = SpikingNode((), threshold=0.02, fixed_infrastructure=True)
                self.motor_bias[position] = 0.0
            self.controllers[menu] = MotorController(self.lattice, motors, self.rng, exploration=0)
        self.eligibility: dict[tuple[Position, Position], float] = {}
        self.dirty: set[tuple[Position, Position]] = set()
        self.decisions = self.sleeps = self.consolidations = 0
        self.reward_updates = 0
        self.curiosity_total = 0.0
        self.curiosity_outcomes = 0
        self.last_tied = self.last_quiet = False
        self.last_exploratory = False
        self.expectation = 0.0
        for menu in menus:
            self._add_receptor((menu, ()), menu)

    def _make_lattice(self, context_mode):
        return SpikingLattice(nodes={}, sparse=True, context_mode=context_mode)

    def sense(self, features: frozenset[str], menu: tuple[str, ...], *, learn: bool) -> None:
        """Present an observation without selecting an action."""
        controller = self.controllers[menu]
        controller._sense(self._encode(features, menu, grow=learn), learning=learn)

    def _encode(self, features, menu, *, grow):
        keys = self._sensory_keys(features)
        active = set()
        for key in keys:
            index = menu, key
            if index not in self.receptors and grow:
                self._add_receptor(index, menu)
            if index in self.receptors:
                active.add(self.receptors[index])
        return active

    def _sensory_keys(self, features):
        # Uniform channels, never selected by outcomes or cross-item equality.
        features = sorted(features)
        return [(), *((feature,) for feature in features), *combinations(features, 2)]

    def _receptor_positions(self, receptor):
        return (receptor,)

    def _add_receptor(self, index, menu):
        position = (0, len(self.receptors))
        relay = (-1, position[1])
        sensor = SpikingNode((relay,), fixed_infrastructure=True)
        sensor.forge_link(relay, 1.1, plastic=False)
        node = CreditRelay(self.controllers[menu].motors)
        for target in node.neighbours:
            node.forge_link(target, 0.12 + self.initialization.choice((-0.002, 0.0, 0.002)))
            node.links[target].prediction.activity_average = 1 / len(node.neighbours)
        self.receptors[index] = position
        self.lattice.add_node(position, sensor)
        self.lattice.add_node(relay, node)

    def _remember(self, controller, sources, action):
        if self.covariance and action is not None:
            tagged = {}
            for source in sources:
                for target in controller.motors:
                    state = self.lattice.nodes[source].links[target].prediction
                    firing = float(target == action)
                    tagged[source, target] = firing - state.activity_average
                    state.activity_average += 0.02 * (firing - state.activity_average)
            return tagged
        controller.eligibility.clear()
        controller._remember_action(sources, action)
        tagged = controller.eligibility.copy()
        controller.eligibility.clear()
        return tagged

    def _accumulate_eligibility(self, tagged):
        self.eligibility = {edge: value * 0.82 for edge, value in self.eligibility.items()}
        for edge, value in tagged.items():
            retained = self.eligibility.get(edge, 0.0) if self.accumulation else 0.0
            self.eligibility[edge] = max(-1.5, min(1.5, retained + value))

    def choose(self, features, menu, *, learn):
        controller = self.controllers[menu]
        controller._sense(self._encode(features, menu, grow=learn), learning=learn)
        return self.motor_step(menu, learn=learn)

    def motor_step(self, menu, *, learn):
        """Compete after sensory or recurrent relays have fired on the lattice."""
        controller = self.controllers[menu]
        sources = set()
        drives = dict.fromkeys(controller.motors, 0.0)
        local_bias = dict.fromkeys(controller.motors, 0.0) if self.local_homeostasis else None
        lingering = dict.fromkeys(controller.motors, 0.0)
        for source, factor in sorted(self._readout_sources().items()):
            node = self.lattice.nodes[source]
            if not isinstance(node, CreditRelay):
                continue
            for target, link in node.links.items():
                if target in drives:
                    sources.add(source)
                    drive = factor * self.lattice.effective_weight(source, target)
                    drives[target] += drive
                    if source not in self.lattice.spikes:
                        lingering[target] += drive
                    if local_bias is not None:
                        local_bias[target] += link.motor_inhibition
        self.last_decision_sources = frozenset(sources)
        best = max(drives.values())
        self.last_tied = sum(isclose(value, best, abs_tol=1e-9) for value in drives.values()) > 1
        order = list(controller.motors)
        self.rng.shuffle(order)
        currents = None
        if self.homeostatic:
            scale = max(0.12, sum(drives.values()) / len(drives))
            if local_bias is not None:
                currents = {motor: -scale * local_bias[motor] / max(1, len(sources)) for motor in order}
            else:
                currents = {motor: -scale * self.motor_bias[motor] for motor in order}
        raw_currents = dict(currents or {})
        raw_winners = {
            motor for motor in order
            if isclose(drives[motor] + raw_currents.get(motor, 0.0),
                       max(drives[target] + raw_currents.get(target, 0.0) for target in order),
                       abs_tol=1e-9)
        }
        if learn and self.action_recency:
            scale = max(0.12, max(drives.values()) - min(drives.values()))
            currents = dict(raw_currents)
            for motor in order:
                node = self.lattice.nodes[motor]
                node.action_recency *= self.action_recency_decay
                currents[motor] = currents.get(motor, 0.0) + (
                    self.action_recency_gain * scale * (1.0 - node.action_recency)
                )
        if learn:
            # Gumbel noise implements soft exploration in the competition.
            # More supported actions always have a greater probability at
            # a fixed temperature. Keep a floor after the initial decay.
            effective = {motor: drive + (currents or {}).get(motor, 0.0) for motor, drive in drives.items()}
            temperature = max(
                0.065, (max(effective.values()) - min(effective.values())) *
                (0.5 if self.broad_exploration else 0.22),
                0.32 / (1 + self.decisions / 150) ** 0.65,
            ) * self._exploration_scale()
            currents = {
                motor: (currents or {}).get(motor, 0.0) +
                temperature * -log(-log(max(1e-15, self.rng.random())))
                for motor in order
            }
            self.decisions += 1
        if any(lingering.values()):
            currents = dict(currents or {})
            for motor, current in lingering.items():
                currents[motor] = currents.get(motor, 0.0) + current
        suppressed = self._inactive_motor_currents(menu)
        if suppressed:
            currents = {**(currents or {}), **suppressed}
        fired = self.lattice.tick(competition=tuple(order), currents=currents,
                                 learning=learn and self._motor_learning)
        winner = next((motor for motor in order if motor in fired), None)
        self.last_exploratory = learn and winner not in raw_winners
        self.last_quiet = winner is None
        self.expectation = 0.0 if winner is None else max(
            -1.0, min(1.0, (drives[winner] / max(1, len(sources)) - 0.12) / 0.12),
        )
        if learn:
            if self.action_recency and winner is not None:
                node = self.lattice.nodes[winner]
                node.action_recency = min(
                    1.0, node.action_recency + 1.0 - self.action_recency_decay
                )
            if self.homeostatic and not self.terminal_homeostasis:
                size = len(controller.motors)
                for motor in controller.motors:
                    change = 0.01 * (float(motor == winner) - 1 / size)
                    if self.local_homeostasis:
                        # Only the relays that contributed to this decision adapt.
                        for source in sources:
                            link = self.lattice.nodes[source].links[motor]
                            link.motor_inhibition = max(-size, min(size, 0.995 * link.motor_inhibition + change))
                    else:
                        retained = 0.995 * self.motor_bias[motor] if self.leaky_homeostasis else self.motor_bias[motor]
                        self.motor_bias[motor] = max(-size, min(size, retained + change))
            if self.habituation:
                for source in sources:
                    self.lattice.nodes[source].hits += 1
            self._accumulate_eligibility(self._remember(controller, sources, winner))
        return None if winner is None else menu[controller.motors.index(winner)]

    def reset_action_recency(self) -> None:
        """Clear transient action sampling state without changing learned weights."""
        for controller in self.controllers.values():
            for motor in controller.motors:
                self.lattice.nodes[motor].action_recency = 0.0

    def _exploration_scale(self):
        """Multiplier on motor exploration noise during learning."""
        return 1.0

    def _readout_sources(self):
        """Presynaptic cells driving the motor readout, with their current factor."""
        return dict.fromkeys(self.lattice.spikes, 1.0)

    def _inactive_motor_currents(self, menu):
        return {}

    def _context_motor_gate(self, menu):
        return {motor: -100.0 for motor in self.controllers[menu].motors}

    def _alternatives(self, node, target):
        return tuple(other for other in node.neighbours if other != target)

    def _reward(self, trace, reward, *, terminal, curiosity=False):
        use_curiosity = curiosity and terminal and self.curiosity != "none"
        if not trace or (not reward and not self.prediction_error and not use_curiosity):
            return False
        horizon = "terminal_reward" if terminal else "intermediate_reward"
        source_strengths = {}
        if self.habituation or self.prediction_error or use_curiosity:
            for (source, _), value in trace.items():
                source_strengths[source] = max(source_strengths.get(source, 0.0), abs(value))
        precision = {
            source: 1 / sqrt(max(1, self.lattice.nodes[source].hits)) for source in source_strengths
        } if self.habituation else {}
        states = {}
        strengths = {}
        for (source, target), value in trace.items():
            key = (source, target) if self.action_credit else source
            states[key] = (self.lattice.nodes[source].links[target].prediction if self.action_credit
                           else self.lattice.nodes[source])
            strengths[key] = max(strengths.get(key, 0.0), abs(value))
        errors = {
            key: reward - getattr(state, horizon) for key, state in states.items()
        } if self.prediction_error else {}
        bonuses = {}
        if use_curiosity:
            for key, node in states.items():
                strength = strengths[key]
                error = min(1.0, abs(reward - node.curiosity_prediction))
                node.curiosity_prediction += 0.1 * min(1.0, strength) * (reward - node.curiosity_prediction)
                if not node.curiosity_observations:
                    node.fast_error = node.slow_error = error
                else:
                    node.fast_error += 0.2 * (error - node.fast_error)
                    node.slow_error += 0.02 * (error - node.slow_error)
                node.curiosity_observations += 1
                signal = (1 / sqrt(node.curiosity_observations) if self.curiosity == "novelty"
                          else max(0.0, node.slow_error - node.fast_error))
                bonuses[key] = 0.08 * signal
            self.curiosity_total += sum(bonuses.values()) / len(bonuses)
            self.curiosity_outcomes += 1
        # Share a bounded update budget among the eligible contacts of an effector.
        # In habituation mode, a frequent relay gets a smaller share.
        totals = {}
        aversive_totals = {}
        for (source, target), value in trace.items():
            totals[target] = totals.get(target, 0.0) + precision.get(source, 1.0) * max(1.0, abs(value))
            if self.aversive and (reward < 0 or self.symmetric):
                weight = precision[source] if self.precision_aversive else 1.0
                aversive_totals[target] = aversive_totals.get(target, 0.0) + weight * max(1.0, value)
        for key, delta in errors.items():
            node = states[key]
            setattr(node, horizon, getattr(node, horizon) + 0.1 * min(1.0, strengths[key]) * delta)
        updated = False
        for (source, target), value in trace.items():
            key = (source, target) if self.action_credit else source
            delta = errors.get(key, reward)
            if self.aversive and reward < 0:
                delta = min(0.0, delta)
            delta += bonuses.get(key, 0.0)
            change = 0.42 * delta * value * precision.get(source, 1.0) / max(1.0, totals[target])
            if self.aversive and (reward < 0 or self.symmetric):
                weight = precision[source] if self.precision_aversive else 1.0
                change += 0.42 * reward * value * weight / max(1.0, aversive_totals[target])
            if self.value_plasticity:
                if not terminal:
                    continue
                prediction = states[key].terminal_reward
                desired = max(0.012, min(LABILE_LIMIT, 0.12 + 0.12 * (prediction + bonuses.get(key, 0.0))))
                change = desired - self.lattice.nodes[source].links[target].labile
            modulation = self.lattice.learning_factor(source, target) * self.lattice.tag_factor(source, target)
            change *= modulation
            node = self.lattice.nodes[source]
            link = node.links[target]
            if not change:
                if self.value_plasticity and reward < 0 and link.stable > link.labile and modulation:
                    contradiction = self.lattice.contradiction_factor(source, target, modulation)
                    if contradiction:
                        link.contradict(0.04 * contradiction)
                        self.dirty.add((source, target))
                        updated = True
                continue
            link.labile = max(0.012, min(LABILE_LIMIT, link.labile + change))
            if change < 0 and ((self.aversive and reward < 0) or link.stable > link.labile):
                # More established contacts integrate contradictory experiences on a slower scale.
                decay = 0.04 * precision[source] if self.precision_aversive else 0.04
                contradiction = self.lattice.contradiction_factor(source, target, modulation)
                if contradiction:
                    link.contradict(decay * contradiction)
            elif change > 0:
                link.contradictions = max(0, link.contradictions - 1)
                self.lattice.reinforce_context(source, target)
            link.refresh_weight()
            self.dirty.add((source, target))
            updated = True
            alternatives = self._alternatives(node, target) if self.competitive else ()
            if alternatives:
                alternative_change = -change / len(alternatives)
                for other in alternatives:
                    alternative = node.links[other]
                    adjusted = (alternative_change * self.lattice.learning_factor(source, other)
                                * self.lattice.tag_factor(source, other))
                    alternative.labile = max(0.012, min(LABILE_LIMIT, alternative.labile + adjusted))
                    if adjusted < 0 and alternative.stable > alternative.labile:
                        factor = self.lattice.learning_factor(source, other) * self.lattice.tag_factor(source, other)
                        contradiction = self.lattice.contradiction_factor(source, other, factor)
                        if contradiction:
                            alternative.contradict(0.04 * contradiction)
                    elif adjusted > 0:
                        alternative.contradictions = max(0, alternative.contradictions - 1)
                    alternative.refresh_weight()
                    self.dirty.add((source, other))
        return updated

    def feedback(self, reward: float, *, terminal: bool):
        self.reward_updates += self._reward(self.eligibility, reward, terminal=terminal, curiosity=True)
        if terminal:
            if self.terminal_homeostasis and reward:
                self._adapt_terminal_bias(reward)
            self.eligibility.clear()

    def cancel_pending_credit(self):
        """Discard credit for an interrupted experience without inventing an outcome."""
        self.eligibility.clear()

    def reset_activity(self):
        """Clear transient neural activity without changing learned synapses."""
        self.lattice.reset_activity()

    def _adapt_terminal_bias(self, reward: float):
        activity = {}
        for (_, target), value in self.eligibility.items():
            activity[target] = max(activity.get(target, 0.0), value)
        rate = 0.01 * min(1.0, abs(reward)) if self.reward_homeostasis else 0.01
        for controller in self.controllers.values():
            total = sum(activity.get(motor, 0.0) for motor in controller.motors)
            if not total:
                continue
            size = len(controller.motors)
            for motor in controller.motors:
                share = activity.get(motor, 0.0) / total
                if self.reward_homeostasis and reward > 0:
                    self.motor_bias[motor] -= rate * share * max(0.0, self.motor_bias[motor])
                else:
                    change = rate * (share - 1 / size)
                    self.motor_bias[motor] = max(-size, min(size, self.motor_bias[motor] + change))

    def sleep(self):
        self.sleeps += 1
        self.eligibility.clear()
        for source, target in sorted(self.dirty):
            link = self.lattice.nodes[source].links[target]
            if link.labile > link.stable:
                link.consolidate()
                self.consolidations += 1
        self.dirty.clear()
        self.lattice.reset_activity()
