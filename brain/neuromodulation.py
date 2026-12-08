"""Sparse spike-timed reward modulation and neural outcome prediction.

This is a reward predictor, not a bootstrapped TD critic.  Its two innate
cells encode positive and negative outcomes; predictions are filtered spikes,
never a table of feature or action values.  Teacher pulses represent observed
outcomes and are excluded from the prediction readout.
"""

from collections.abc import Iterable
from math import isfinite
from numbers import Real

from .cooperative import CreditRelay, CreditSynapse
from .inhibitory_readout import InhibitorySynapse, ReadoutInterneuron
from .lattice import Position, SpikingLattice, SpikingNode
from .sleep_replay import LABILE_LIMIT, ReplaySynapse


Edge = tuple[Position, Position]
POSITIVE_REWARD: Position = (-3, 0)
NEGATIVE_REWARD: Position = (-3, 1)


class NeuralRewardSystem:
    """Track only active relay traces and their locally paired contacts.

    The owner supplies motor positions and may share its consolidation dirty
    set. Call pending_currents before each tick, observe_tick immediately after
    it, and feedback after an observed outcome. Ticks are monotonic neural
    time, including during frozen evaluation; no episode reset is performed.
    ``critic_decay`` controls outcome-predictor source traces independently;
    None retains the same clock as actor contact eligibility.
    ``pairing_decay`` sets the presynaptic spike-timing window in which a
    postsynaptic spike tags a contact; ``decay`` remains the tag's lifetime
    while it awaits an outcome. None retains the legacy behaviour, in which
    one clock sets both, so a postsynaptic spike pairs with any source that
    fired within roughly the whole tag lifetime.
    ``tag_capture`` is the fraction of each actor tag consumed when an outcome
    of unit magnitude converts it into plasticity (scaled by ``|reward|``).
    Zero retains the legacy behaviour, in which a tag can be credited again
    by every later outcome until it decays. Outcomes, not episode
    boundaries, consume tags; without an outcome a tag keeps its lifetime.
    ``reconsolidate`` lets a negative modulated change on a tagged contact
    revise its consolidated component by the same amount (destabilization on
    reactivation). False retains the legacy rule, in which the stable
    component shrinks by at most 4% after three consecutive contradictions.
    Unreactivated contacts are untouched either way.
    ``fast_gain`` adds a fast component to actor readout contacts. Each
    modulated actor change also moves it by ``fast_gain`` times as much, in
    either direction, and it decays toward zero by ``fast_decay`` per learning
    tick. Recent outcomes therefore dominate briefly over the slower weight.
    The scientific context lesion clears it. Zero disables it.
    With ``fast_volatility`` the gain is scaled by ``min(1, 3 * volatility)``,
    so fast memory engages only while recent errors exceed their usual level.
    ``attention`` weights each actor contact's share of credit by its
    reliability, ``1 / (1 + 4 * variance)``, where the variance is that of
    the outcomes observed when the contact was used (slow running averages,
    rate 0.05). A contact whose use always produced the same outcome
    dominates credit over one whose outcomes conflict. ``fast_consolidation``
    moves that fraction of the fast component into the labile weight after
    each outcome, only for registered consolidating sources.
    ``td`` adds temporal-difference bootstrapping. At each decision the
    reward cells' incoming drive from the active sources gives a graded value
    of the new state. The error ``intrinsic + td_discount * value - previous
    value`` then teaches actor contacts through their existing tags, and the
    previous state's sources through a snapshot of their critic traces. An
    observed outcome closes the chain with ``reward - previous value``.
    ``frustration_gain`` compares each TD error with the running expectation
    of the contacts that drove the previous decision. The largest shortfall
    is available to other plasticity rules. With ``frustration_suppression``,
    a shortfall also temporarily reduces that contact's effective weight.
    ``alarm_gain`` scales actor learning from worse-than-predicted outcomes by
    ``1 + alarm_gain * alarm``, where ``alarm`` is a running average of recent
    unexpected badness. Predicted punishment and positive surprise are not
    amplified; zero retains the legacy symmetric rule.
    """

    def __init__(
        self, lattice: SpikingLattice, *, motors: set[Position] | None = None,
        dirty: set[Edge] | None = None, rate: float = 0.1,
        critic_rate: float = 0.16, decay: float = 0.9,
        prediction_decay: float = 0.8, critic_decay: float | None = None,
        pairing_decay: float | None = None, tag_capture: float = 0.0,
        reconsolidate: bool = False, alarm_gain: float = 0.0,
        fast_gain: float = 0.0, fast_decay: float = 0.99, fast_volatility: bool = False,
        attention: bool = False, fast_consolidation: float = 0.0,
        td: bool = False, td_discount: float = 0.9, frustration_gain: float = 0.0,
        frustration_decay: float = 0.95, frustration_suppression: bool = True,
    ) -> None:
        for name, value in (("rate", rate), ("critic_rate", critic_rate)):
            if not isinstance(value, Real) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name, value in (("decay", decay), ("prediction_decay", prediction_decay)):
            if not isinstance(value, Real) or not isfinite(value) or not 0 < value < 1:
                raise ValueError(f"{name} must be finite and in (0, 1)")
        if (critic_decay is not None and
                (not isinstance(critic_decay, Real) or not isfinite(critic_decay)
                 or not 0 <= critic_decay <= 1)):
            raise ValueError("critic_decay must be finite and in [0, 1]")
        if (pairing_decay is not None and
                (not isinstance(pairing_decay, Real) or not isfinite(pairing_decay)
                 or not 0 <= pairing_decay <= 1)):
            raise ValueError("pairing_decay must be finite and in [0, 1]")
        if (isinstance(tag_capture, bool) or not isinstance(tag_capture, Real)
                or not isfinite(tag_capture) or not 0 <= tag_capture <= 1):
            raise ValueError("tag_capture must be finite and in [0, 1]")
        if POSITIVE_REWARD in lattice.nodes or NEGATIVE_REWARD in lattice.nodes:
            raise ValueError("reward cell positions are already occupied")
        self.lattice = lattice
        self.motors = motors if motors is not None else set()
        self.dirty = dirty if dirty is not None else set()
        self.rate = float(rate)
        self.critic_rate = float(critic_rate)
        self.decay = float(decay)
        self.critic_decay = float(decay if critic_decay is None else critic_decay)
        self.pairing_decay = float(decay if pairing_decay is None else pairing_decay)
        self.tag_capture = float(tag_capture)
        if not isinstance(reconsolidate, bool):
            raise ValueError("reconsolidate must be a boolean")
        self.reconsolidate = reconsolidate
        if (isinstance(alarm_gain, bool) or not isinstance(alarm_gain, Real)
                or not isfinite(alarm_gain) or alarm_gain < 0):
            raise ValueError("alarm_gain must be finite and nonnegative")
        self.alarm_gain = float(alarm_gain)
        self.alarm = 0.0
        for name, value in (("fast_gain", fast_gain),):
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if (isinstance(fast_decay, bool) or not isinstance(fast_decay, Real)
                or not isfinite(fast_decay) or not 0 < fast_decay < 1):
            raise ValueError("fast_decay must be finite and in (0, 1)")
        self.fast_gain = float(fast_gain)
        self.fast_decay = float(fast_decay)
        if not isinstance(fast_volatility, bool):
            raise ValueError("fast_volatility must be a boolean")
        self.fast_volatility = fast_volatility
        if not isinstance(attention, bool):
            raise ValueError("attention must be a boolean")
        if (isinstance(fast_consolidation, bool) or not isinstance(fast_consolidation, Real)
                or not isfinite(fast_consolidation) or not 0 <= fast_consolidation <= 1):
            raise ValueError("fast_consolidation must be finite and in [0, 1]")
        self.attention = attention
        self.outcome_stats: dict[Edge, tuple[float, float]] = {}
        self.fast_consolidation = float(fast_consolidation)
        self.consolidating_sources: set[Position] = set()
        if not isinstance(td, bool):
            raise ValueError("td must be a boolean")
        if (isinstance(td_discount, bool) or not isinstance(td_discount, Real)
                or not isfinite(td_discount) or not 0 <= td_discount <= 1):
            raise ValueError("td_discount must be finite and in [0, 1]")
        self.td = td
        self.td_discount = float(td_discount)
        self._td_value: float | None = None
        self._td_pred = [0.0, 0.0]
        self._td_traces: dict[Position, float] = {}
        self.last_td_error = 0.0
        self.td_updates = 0
        if (isinstance(frustration_gain, bool) or not isinstance(frustration_gain, Real)
                or not isfinite(frustration_gain) or frustration_gain < 0):
            raise ValueError("frustration_gain must be finite and nonnegative")
        if (isinstance(frustration_decay, bool) or not isinstance(frustration_decay, Real)
                or not isfinite(frustration_decay) or not 0 < frustration_decay < 1):
            raise ValueError("frustration_decay must be finite and in (0, 1)")
        if not isinstance(frustration_suppression, bool):
            raise ValueError("frustration_suppression must be a boolean")
        self.frustration_gain = float(frustration_gain)
        self.frustration_decay = float(frustration_decay)
        self.frustration_suppression = frustration_suppression
        self.action_expectation: dict[Edge, float] = {}
        self.frustration: dict[Edge, tuple[float, int]] = {}
        self.last_shortfall = 0.0
        self.fast_links: dict[Edge, int] = {}
        # Fast and slow running averages of unsigned prediction error.
        self.surprise_fast = 0.0
        self.surprise_slow = 0.0
        self.prediction_decay = float(prediction_decay)
        self.sources: set[Position] = set()
        self._pre: dict[Position, int] = {}
        self.eligibility: dict[Edge, tuple[float, int]] = {}
        self._prediction = [0.0, 0.0]
        self._tick = 0
        self._learning = False
        self._teacher: dict[int, dict[Position, float]] = {}
        self._teacher_delivered: set[int] = set()
        self.last_prediction_error = 0.0
        self.feedback_count = 0
        self.reward_updates = 0
        self.critic_updates = 0
        for position in (POSITIVE_REWARD, NEGATIVE_REWARD):
            lattice.add_node(position, SpikingNode(
                (), threshold=0.1, refractory_ticks=0, fixed_infrastructure=True,
                membrane_retention=0.0,
            ))

    @property
    def volatility(self) -> float:
        """Unexpected uncertainty: recent unsigned error above its usual level."""
        return max(0.0, self.surprise_fast - self.surprise_slow)

    @property
    def predicted_reward(self) -> float:
        """Signed, bounded activity of the two reward cells at the last tick."""
        return self._prediction[0] - self._prediction[1]

    def register_motor(self, position: Position) -> None:
        if position not in self.lattice.nodes:
            raise ValueError("motor must exist in the lattice")
        self.motors.add(position)

    def reset_activity(self) -> None:
        """Lesion transient reward state between ticks, without changing learning."""
        self._pre.clear()
        self.eligibility.clear()
        self._prediction = [0.0, 0.0]
        self._teacher.clear()
        self._teacher_delivered.clear()
        self.alarm = 0.0
        self.surprise_fast = 0.0
        self.surprise_slow = 0.0
        self._td_value = None
        self._td_pred = [0.0, 0.0]
        self._td_traces = {}
        self.frustration.clear()
        self.last_shortfall = 0.0
        for source, target in self.fast_links:
            link = self.lattice.nodes.get(source, None)
            link = link.links.get(target) if link is not None else None
            if isinstance(link, CreditSynapse):
                link.fast = 0.0
                link.refresh_weight()
        self.fast_links.clear()

    def register_source(self, source: Position) -> None:
        node = self.lattice.nodes.get(source)
        if not isinstance(node, CreditRelay) or node.inhibitory or node.fixed_infrastructure:
            raise ValueError("reward sources must be excitatory plastic credit relays")
        if source in self.sources:
            return
        if any(position in node.links or position in node.neighbours
               for position in (POSITIVE_REWARD, NEGATIVE_REWARD)):
            raise ValueError("reward contacts already exist")
        for position in (POSITIVE_REWARD, NEGATIVE_REWARD):
            node.neighbours += (position,)
            node.forge_link(position, 0.0)
        self.sources.add(source)

    def register_actor_source(self, source: Position) -> None:
        """Enrol a cell for actor credit only, without outcome-predictor contacts.

        Used for feedforward inhibitory interneurons and for the always-present
        observation channel, which would otherwise teach both reward cells to
        respond to every cue and cancel the signed prediction.
        """
        node = self.lattice.nodes.get(source)
        if not isinstance(node, CreditRelay) or node.fixed_infrastructure:
            raise ValueError("actor sources must be plastic credit relays")
        if node.inhibitory and not isinstance(node, ReadoutInterneuron):
            raise ValueError("inhibitory actor sources must be readout interneurons")
        self.sources.add(source)

    def discard_removed_contacts(self, edges: Iterable[Edge]) -> None:
        """Forget explicitly ablated contacts before a shared dirty set is consumed."""
        removed = set(edges)
        if any(source in self.lattice.nodes and target in self.lattice.nodes[source].links
               for source, target in removed):
            raise ValueError("contacts must be removed from the lattice first")
        for source, target in removed:
            self.eligibility.pop((source, target), None)
            self.dirty.discard((source, target))
            node = self.lattice.nodes.get(source)
            association_dirty = getattr(node, "association_dirty", None)
            if association_dirty is not None:
                association_dirty.discard(target)

    @staticmethod
    def _valid_tick(tick: int) -> bool:
        return isinstance(tick, int) and not isinstance(tick, bool) and tick >= 0

    def pending_currents(self, tick: int) -> dict[Position, float]:
        """Consume any raw-outcome teacher impulses scheduled for this tick."""
        if not self._valid_tick(tick) or tick <= self._tick:
            raise ValueError("pending currents require a future neural tick")
        for old in tuple(self._teacher):
            if old < tick:
                del self._teacher[old]
        currents = self._teacher.pop(tick, {})
        if currents:
            self._teacher_delivered.add(tick)
        return currents

    def _eligible_link(self, source: Position, target: Position) -> ReplaySynapse | None:
        node = self.lattice.nodes.get(source)
        target_node = self.lattice.nodes.get(target)
        if isinstance(node, ReadoutInterneuron):
            link = node.links.get(target)
            if (target not in self.motors or not isinstance(link, InhibitorySynapse) or not link.plastic
                    or not all(isfinite(value) and value >= 0 for value in (link.labile, link.stable))):
                return None
            return link
        if (not isinstance(node, CreditRelay) or node.inhibitory or node.fixed_infrastructure
                or target_node is None or target_node.inhibitory):
            return None
        if (target not in self.motors and target not in (POSITIVE_REWARD, NEGATIVE_REWARD)
                and (not isinstance(target_node, CreditRelay) or target_node.fixed_infrastructure)):
            return None
        link = node.links.get(target)
        if (not isinstance(link, ReplaySynapse) or not link.plastic
                or not all(isfinite(value) and value >= 0
                           for value in (link.weight, link.labile, link.stable))):
            return None
        return link

    def observe_tick(self, previous: set[Position], fired: set[Position],
                     tick: int, learning: bool) -> None:
        if not self._valid_tick(tick) or tick <= self._tick:
            raise ValueError("observed ticks must strictly increase")
        if not isinstance(learning, bool):
            raise ValueError("learning must be boolean")
        elapsed = tick - self._tick
        teacher = tick in self._teacher_delivered
        self._teacher_delivered = {t for t in self._teacher_delivered if t > tick}
        for index, position in enumerate((POSITIVE_REWARD, NEGATIVE_REWARD)):
            self._prediction[index] *= self.prediction_decay ** elapsed
            if position in fired and not teacher:
                self._prediction[index] = 1.0
        self._tick = tick
        self._learning = learning
        if not learning:
            return
        if self.fast_links:
            self._decay_fast(tick)

        for source in previous & self.sources:
            self._pre[source] = tick - 1
        if fired:
            for source, pre_tick in tuple(self._pre.items()):
                strength = self.pairing_decay ** max(0, tick - pre_tick - 1)
                if strength < 1e-6:
                    if self.critic_decay ** max(0, tick - pre_tick - 1) < 1e-6:
                        del self._pre[source]
                    continue
                node = self.lattice.nodes.get(source)
                if node is None:
                    continue
                for target in node.links.keys() & fired:
                    if teacher and target in (POSITIVE_REWARD, NEGATIVE_REWARD):
                        continue
                    if self._eligible_link(source, target) is None:
                        continue
                    edge = source, target
                    old, old_tick = self.eligibility.get(edge, (0.0, tick))
                    value = min(1.0, old * self.decay ** (tick - old_tick) + strength)
                    self.eligibility[edge] = value, tick
        for source in fired & self.sources:
            self._pre[source] = tick

    def _reliability(self, edge: Edge) -> float:
        mean, square = self.outcome_stats.get(edge, (0.0, 0.0))
        return 1.0 / (1.0 + 4.0 * max(0.0, square - mean * mean))

    def _consolidate_fast(self) -> None:
        for edge in tuple(self.fast_links):
            source, target = edge
            if source not in self.consolidating_sources:
                continue
            link = self.lattice.nodes[source].links.get(target)
            if not isinstance(link, CreditSynapse) or not link.fast:
                continue
            moved = self.fast_consolidation * link.fast
            link.labile = min(LABILE_LIMIT, max(0.0, link.labile + moved))
            link.fast -= moved
            link.refresh_weight()
            self.dirty.add(edge)

    def _decay_fast(self, tick: int) -> None:
        for edge, last in tuple(self.fast_links.items()):
            source, target = edge
            node = self.lattice.nodes.get(source)
            link = node.links.get(target) if node is not None else None
            if not isinstance(link, CreditSynapse):
                del self.fast_links[edge]
                continue
            link.fast *= self.fast_decay ** (tick - last)
            if abs(link.fast) < 1e-4:
                link.fast = 0.0
                del self.fast_links[edge]
            else:
                self.fast_links[edge] = tick
            link.refresh_weight()

    def _change(self, source: Position, target: Position, change: float) -> bool:
        link = self._eligible_link(source, target)
        if link is None or not change:
            return False
        before = (link.labile, link.stable, link.contradictions, link.weight)
        if isinstance(link, InhibitorySynapse):
            # The same error moves the effective weight; for inhibition that is the opposite magnitude.
            change = -change
        link.labile = min(LABILE_LIMIT, max(0.0, link.labile + change))
        if self.fast_gain and target in self.motors and isinstance(link, CreditSynapse):
            gain = self.fast_gain * (min(1.0, 3.0 * self.volatility) if self.fast_volatility else 1.0)
            link.fast = max(-LABILE_LIMIT, min(LABILE_LIMIT, link.fast + gain * change))
            self.fast_links[source, target] = self._tick
        if change < 0 and link.stable > link.labile and self.reconsolidate:
            # A reactivated, contradicted memory becomes labile: the
            # consolidated component is revised by the same error.
            link.stable = max(link.labile, link.stable + change)
        elif change < 0 and link.stable > link.labile:
            link.contradict(min(0.04, abs(change)))
        elif change > 0:
            link.contradictions = max(0, link.contradictions - 1)
        link.refresh_weight()
        if before == (link.labile, link.stable, link.contradictions, link.weight):
            return False
        self.dirty.add((source, target))
        node = self.lattice.nodes[source]
        association_dirty = getattr(node, "association_dirty", None)
        if association_dirty is not None and target in getattr(node, "association_targets", ()):
            association_dirty.add(target)
        return True

    def _critic_traces(self, tick: int) -> dict[Position, float]:
        traces: dict[Position, float] = {}
        for source, pre_tick in tuple(self._pre.items()):
            elapsed = tick - pre_tick
            value = self.critic_decay ** elapsed
            if source not in self.lattice.nodes or (
                    value < 1e-6 and self.pairing_decay ** elapsed < 1e-6):
                del self._pre[source]
            elif value >= 1e-6:
                traces[source] = value
        return traces

    def _critic_error(self, traces: dict[Position, float], target: float, predicted) -> int:
        total = max(1.0, sum(traces.values()))
        updates = 0
        for source, trace in traces.items():
            for index, cell in enumerate((POSITIVE_REWARD, NEGATIVE_REWARD)):
                desired = max(0.0, target if index == 0 else -target)
                error = desired - predicted[index]
                updates += self._change(source, cell, self.critic_rate * error * trace / total)
        return updates

    def _actor_error(self, error: float, tick: int, actor_gain: float = 1.0, *,
                     outcome: float | None = None) -> int:
        """Apply a signed teaching error to tagged contacts; an outcome also captures tags."""
        reward = 0.0 if outcome is None else outcome
        active: dict[Edge, float] = {}
        totals: dict[Position, float] = {}
        for edge, (value, tagged_tick) in tuple(self.eligibility.items()):
            value *= self.decay ** (tick - tagged_tick)
            if value < 1e-6 or self._eligible_link(*edge) is None:
                del self.eligibility[edge]
                source, target = edge
                if source not in self.lattice.nodes or target not in self.lattice.nodes[source].links:
                    self.discard_removed_contacts((edge,))
                continue
            active[edge] = value
        weighted = {edge: value * (self._reliability(edge)
                                   if self.attention and edge[1] in self.motors else 1.0)
                    for edge, value in active.items()}
        for (_, target), value in weighted.items():
            totals[target] = totals.get(target, 0.0) + value
        updates = 0
        for (source, target), value in weighted.items():
            polarity = -1.0 if target == NEGATIVE_REWARD else 1.0
            gain = 1.0 if target in (POSITIVE_REWARD, NEGATIVE_REWARD) else actor_gain
            change = gain * self.rate * error * polarity * value / max(1.0, totals[target])
            updates += self._change(source, target, change)
        if self.attention and outcome is not None:
            for edge in active:
                if edge[1] in self.motors:
                    mean, square = self.outcome_stats.get(edge, (0.0, 0.0))
                    self.outcome_stats[edge] = (mean + 0.05 * (reward - mean),
                                                square + 0.05 * (reward * reward - square))
        if self.fast_consolidation and self.consolidating_sources:
            self._consolidate_fast()
        remaining = 1.0 - self.tag_capture * min(1.0, abs(float(reward)))
        if remaining < 1.0:
            # Synaptic tag capture: converting a tag into plasticity uses it up.
            for edge, value in active.items():
                if remaining * value < 1e-6:
                    del self.eligibility[edge]
                else:
                    self.eligibility[edge] = remaining * value, tick

        return updates

    def value_of(self, sources) -> tuple[float, float]:
        """Graded valence drive the reward cells would receive from these sources."""
        drive = [0.0, 0.0]
        for source in sources:
            node = self.lattice.nodes.get(source)
            if node is None or source not in self.sources:
                continue
            for index, cell in enumerate((POSITIVE_REWARD, NEGATIVE_REWARD)):
                link = node.links.get(cell)
                if link is not None:
                    drive[index] += max(0.0, link.weight)
        return min(1.0, drive[0]), min(1.0, drive[1])

    def suppression(self, edge: Edge, tick: int) -> float:
        state = self.frustration.get(edge)
        if state is None:
            return 0.0
        value, written = state
        return min(0.9, value * self.frustration_decay ** max(0, tick - written))

    def _frustrate(self, edges, error: float, tick: int) -> float:
        """Compare an error with the expectation of the contacts that drove the decision."""
        shortfall = 0.0
        for edge in edges:
            expected = self.action_expectation.get(edge, 0.0)
            missing = max(0.0, expected - error)
            shortfall = max(shortfall, missing)
            if self.frustration_suppression:
                current = self.suppression(edge, tick)
                if error >= expected:
                    current *= 0.5
                current += self.frustration_gain * missing
                if current > 1e-4:
                    self.frustration[edge] = current, tick
                else:
                    self.frustration.pop(edge, None)
            self.action_expectation[edge] = expected + 0.1 * (error - expected)
        self.last_shortfall = shortfall
        return shortfall

    def bootstrap(self, tick: int, sources, intrinsic: float = 0.0, *, intrinsic_value: bool = True,
                  decision_edges=()) -> int:
        """Temporal-difference step at a decision, before its action is taken.

        With ``intrinsic_value=False`` the intrinsic reward teaches the actor
        only, so outcome predictions never come to expect it.
        """
        if not self.td or not self._learning:
            return 0
        if not isfinite(intrinsic):
            raise ValueError("intrinsic reward must be finite")
        pred = self.value_of(sources)
        value = pred[0] - pred[1]
        updates = 0
        if self._td_value is not None:
            target = self.td_discount * value
            self.last_td_error = intrinsic + target - self._td_value
            updates += self._actor_error(self.last_td_error, tick)
            updates += self._critic_error(self._td_traces, target + (intrinsic if intrinsic_value else 0.0),
                                          self._td_pred)
            self.td_updates += 1
            if self.frustration_gain and decision_edges:
                self._frustrate(decision_edges, self.last_td_error, tick)
        self._td_value = value
        self._td_pred = list(pred)
        self._td_traces = self._critic_traces(tick)
        self.reward_updates += updates
        return updates

    def feedback(self, reward: float, tick: int) -> int:
        """Apply signed prediction error and train reward cells from an outcome."""
        if (not isinstance(reward, Real) or not isfinite(reward)
                or not -1 <= reward <= 1):
            raise ValueError("reward must be finite and in [-1, 1]")
        if not self._valid_tick(tick) or tick < self._tick:
            raise ValueError("feedback cannot precede the last neural tick")
        # A caller may advance time without observations, but cannot create
        # reward-cell spikes during those unobserved ticks.
        elapsed = tick - self._tick
        if elapsed:
            self._prediction = [value * self.prediction_decay ** elapsed for value in self._prediction]
            self._tick = tick
        self.feedback_count += 1
        self.last_prediction_error = float(reward) - (
            self._td_value if self.td and self._td_value is not None else self.predicted_reward)
        if not self._learning:
            return 0
        error = abs(self.last_prediction_error)
        self.surprise_fast += 0.2 * (error - self.surprise_fast)
        self.surprise_slow += 0.02 * (error - self.surprise_slow)
        actor_gain = 1.0
        if self.alarm_gain:
            self.alarm += 0.1 * (max(0.0, -self.last_prediction_error) - self.alarm)
            if self.last_prediction_error < 0:
                actor_gain += self.alarm_gain * self.alarm

        updates = self._actor_error(self.last_prediction_error, tick, actor_gain, outcome=float(reward))

        traces = self._critic_traces(tick)
        predicted = self._prediction
        if self.td and self._td_value is not None:
            traces, predicted = self._td_traces, self._td_pred
        critic_updates = self._critic_error(traces, float(reward), predicted)
        if self.td:
            self._td_value = None
            self._td_traces = {}
        self.critic_updates += critic_updates
        updates += critic_updates
        self.reward_updates += updates
        if reward:
            target = POSITIVE_REWARD if reward > 0 else NEGATIVE_REWARD
            currents = self._teacher.setdefault(tick + 1, {})
            currents[target] = max(currents.get(target, 0.0), abs(float(reward)) + 0.1)
        return updates
