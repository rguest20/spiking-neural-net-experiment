"""A shared sensory and motor lattice for experience across action groups."""

from dataclasses import dataclass, field
from math import isfinite
from numbers import Real
from random import Random

from .associative import AssociativeLattice, AssociativeRelay, InhibitoryRelay, SensoryEvidence
from .cooperative import CooperativeBrain, CreditRelay
from .developing import DevelopingLattice, INTEGRATED_OPTIONS, PREVIOUS_DEFAULTS, SYSTEMS
from .conjunctions import ConjunctionCell, ConjunctionGrowth
from .inhibitory_readout import ReadoutInterneuron
from .working_memory import InhibitoryMemoryCell, MemoryCell
from .lattice import Position, SpikingLattice, SpikingNode, Synapse
from .motor import MotorController


@dataclass
class ActivityRelay(CreditRelay):
    """Record local firing time, including unreinforced and recurrent activity."""

    activity_lattice: SpikingLattice | None = field(default=None, repr=False, compare=False)
    last_spike_tick: int = 0

    def integrate(self, drive: float, *, inhibited: bool = False) -> bool:
        fired = super().integrate(drive, inhibited=inhibited)
        if fired and self.activity_lattice is not None:
            self.last_spike_tick = self.activity_lattice.context_clock
        return fired


class SpikingBrain(CooperativeBrain):
    """Share each sensory channel and its relays across all available effectors.

    Menus describe the effectors available at a particular interaction, not
    separate brains. Every sensory relay projects to every effector group.
    Optional associative recurrence grows from observations, without supplied
    pattern identities, task-specific wiring or direct demonstration credit.
    """

    def __init__(self, menus, seed, *, relay_copies: int = 1, recurrent_context: bool = False,
                 associative: bool = False, systems: tuple[str, ...] = (),
                 reward_pairing_decay: float | None = 0.5, reward_tag_capture: float = 1.0,
                 reward_reconsolidation: bool = True, readout_decay: float | None = None,
                 predictive_associations: bool = True, inhibitory_readout: bool | None = None,
                 bias_credit: bool = True, reward_alarm_gain: float = 0.0,
                 surprise_exploration: float = 0.0, surprise_mode: str = "volatility",
                 reward_fast_gain: float | None = None, reward_fast_volatility: bool = False,
                 conjunctions: bool | None = None, reward_attention: bool | None = None,
                 conjunction_fast_consolidation: float | None = None, sensory_memory: int | None = None,
                 memory_action_reset: bool | None = None, reward_td: bool = False,
                 td_discount: float = 1.0, novelty_gain: float = 0.0, novelty_value: bool = True,
                 frustration_gain: float = 0.0, frustration_decay: float = 0.95,
                 frustration_mode: str = "suppress", learned_memory_release: bool = False,
                 memory_keep_refresh: bool = False, memory_release_scope: str = "global",
                 local_gate_noise: str = "bounded", **options):
        if not menus or any(not menu or len(set(menu)) != len(menu) for menu in menus):
            raise ValueError("menus must be nonempty and contain distinct actions")
        if len(set(menus)) != len(menus):
            raise ValueError("menus must be distinct")
        if isinstance(relay_copies, bool) or not isinstance(relay_copies, int) or relay_copies < 1:
            raise ValueError("relay_copies must be a positive integer")
        if not isinstance(recurrent_context, bool):
            raise ValueError("recurrent_context must be a boolean")
        if not isinstance(associative, bool):
            raise ValueError("associative must be a boolean")
        if (not isinstance(systems, tuple) or any(system not in SYSTEMS for system in systems)
                or len(set(systems)) != len(systems)):
            raise ValueError(f"systems must be a tuple of distinct names from {SYSTEMS}")
        if not isinstance(learned_memory_release, bool):
            raise ValueError("learned_memory_release must be a boolean")
        if memory_release_scope not in ("global", "local"):
            raise ValueError("memory_release_scope must be 'global' or 'local'")
        if memory_release_scope == "local" and not learned_memory_release:
            raise ValueError("local release requires a learned release gate")
        if local_gate_noise not in ("bounded", "gumbel"):
            raise ValueError("local_gate_noise must be 'bounded' or 'gumbel'")
        if local_gate_noise != "bounded" and memory_release_scope != "local":
            raise ValueError("local_gate_noise requires local release")
        if not isinstance(memory_keep_refresh, bool) or (memory_keep_refresh and not learned_memory_release):
            raise ValueError("memory_keep_refresh requires a learned release gate")
        if learned_memory_release:
            if memory_action_reset is not None and memory_action_reset is not False:
                raise ValueError("learned release replaces fixed memory action reset")
            memory_action_reset = False
        # Options left as None take the integrated value when neural reward is
        # present and are off otherwise; explicit values always win.
        integrated = {"inhibitory_readout": inhibitory_readout, "conjunctions": conjunctions,
                      "reward_attention": reward_attention, "reward_fast_gain": reward_fast_gain,
                      "conjunction_fast_consolidation": conjunction_fast_consolidation,
                      "sensory_memory": sensory_memory, "memory_action_reset": memory_action_reset}
        for name, value in integrated.items():
            if value is None:
                integrated[name] = (INTEGRATED_OPTIONS[name] if "reward" in systems
                                    else PREVIOUS_DEFAULTS[name])
        inhibitory_readout = integrated["inhibitory_readout"]
        conjunctions = integrated["conjunctions"]
        reward_attention = integrated["reward_attention"]
        reward_fast_gain = integrated["reward_fast_gain"]
        conjunction_fast_consolidation = integrated["conjunction_fast_consolidation"]
        sensory_memory = integrated["sensory_memory"]
        memory_action_reset = integrated["memory_action_reset"]
        # Neural reward credit: a short spike-timing pairing window tags a
        # contact, an outcome consumes the tags it converts into plasticity,
        # and a negative error revises a reactivated consolidated contact.
        # None/0.0/False reproduce the earlier rule.
        if reward_pairing_decay is not None and (
                isinstance(reward_pairing_decay, bool) or not isinstance(reward_pairing_decay, Real)
                or not isfinite(reward_pairing_decay) or not 0 <= reward_pairing_decay <= 1):
            raise ValueError("reward_pairing_decay must be None or finite and in [0, 1]")
        if (isinstance(reward_tag_capture, bool) or not isinstance(reward_tag_capture, Real)
                or not isfinite(reward_tag_capture) or not 0 <= reward_tag_capture <= 1):
            raise ValueError("reward_tag_capture must be finite and in [0, 1]")
        self.reward_pairing_decay = reward_pairing_decay
        self.reward_tag_capture = float(reward_tag_capture)
        if not isinstance(reward_reconsolidation, bool):
            raise ValueError("reward_reconsolidation must be a boolean")
        self.reward_reconsolidation = reward_reconsolidation
        if readout_decay is not None and (
                isinstance(readout_decay, bool) or not isinstance(readout_decay, Real)
                or not isfinite(readout_decay) or not 0 < readout_decay < 1):
            raise ValueError("readout_decay must be None or finite and in (0, 1)")
        if readout_decay is not None and not (associative or systems):
            raise ValueError("slow readout currents require associative recurrence")
        self.readout_decay = readout_decay
        if not isinstance(predictive_associations, bool):
            raise ValueError("predictive_associations must be a boolean")
        # Evidence-gated recurrent association applies only to associative relays.
        self.predictive_associations = predictive_associations and (associative or bool(systems))
        if not isinstance(inhibitory_readout, bool):
            raise ValueError("inhibitory_readout must be a boolean")
        if inhibitory_readout and "reward" not in systems:
            raise ValueError("inhibitory readout learns only through the neural reward system")
        self.inhibitory_readout = inhibitory_readout
        self._interneurons: list[Position] = []
        if not isinstance(bias_credit, bool):
            raise ValueError("bias_credit must be a boolean")
        # The always-present observation channel can learn action priors and,
        # with inhibition, evidence for the absence of other features.
        self.bias_credit = bias_credit
        if (isinstance(reward_alarm_gain, bool) or not isinstance(reward_alarm_gain, Real)
                or not isfinite(reward_alarm_gain) or reward_alarm_gain < 0):
            raise ValueError("reward_alarm_gain must be finite and nonnegative")
        self.reward_alarm_gain = float(reward_alarm_gain)
        if (isinstance(surprise_exploration, bool) or not isinstance(surprise_exploration, Real)
                or not isfinite(surprise_exploration) or surprise_exploration < 0):
            raise ValueError("surprise_exploration must be finite and nonnegative")
        if surprise_exploration and "reward" not in systems:
            raise ValueError("surprise-scaled exploration needs neural prediction errors")
        if surprise_mode not in ("volatility", "absolute"):
            raise ValueError("surprise_mode must be 'volatility' or 'absolute'")
        self.surprise_exploration = float(surprise_exploration)
        self.surprise_mode = surprise_mode
        if (isinstance(reward_fast_gain, bool) or not isinstance(reward_fast_gain, Real)
                or not isfinite(reward_fast_gain) or reward_fast_gain < 0):
            raise ValueError("reward_fast_gain must be finite and nonnegative")
        self.reward_fast_gain = float(reward_fast_gain)
        if not isinstance(reward_fast_volatility, bool):
            raise ValueError("reward_fast_volatility must be a boolean")
        self.reward_fast_volatility = reward_fast_volatility
        if not isinstance(conjunctions, bool):
            raise ValueError("conjunctions must be a boolean")
        if conjunctions and "reward" not in systems:
            raise ValueError("conjunction growth is driven by neural prediction errors")
        self._conjunction_growth = ConjunctionGrowth() if conjunctions else None
        self._conjunction_cells: list[Position] = []
        if not isinstance(reward_attention, bool):
            raise ValueError("reward_attention must be a boolean")
        if (isinstance(conjunction_fast_consolidation, bool)
                or not isinstance(conjunction_fast_consolidation, Real)
                or not isfinite(conjunction_fast_consolidation) or not 0 <= conjunction_fast_consolidation <= 1):
            raise ValueError("conjunction_fast_consolidation must be finite and in [0, 1]")
        self.reward_attention = reward_attention
        self.conjunction_fast_consolidation = float(conjunction_fast_consolidation)
        if isinstance(sensory_memory, bool) or not isinstance(sensory_memory, int) or sensory_memory < 0:
            raise ValueError("sensory_memory must be a nonnegative integer hold window")
        if not isinstance(memory_action_reset, bool):
            raise ValueError("memory_action_reset must be a boolean")
        if sensory_memory and "reward" not in systems:
            raise ValueError("sensory memory readout learns through the neural reward system")
        if learned_memory_release and not sensory_memory:
            raise ValueError("learned release requires sensory memory")
        self.sensory_memory = sensory_memory
        self.memory_action_reset = memory_action_reset
        self.learned_memory_release = learned_memory_release
        self.memory_release_scope = memory_release_scope
        self.local_gate_noise = local_gate_noise
        self.memory_keep_refresh = memory_keep_refresh
        self._memory_cells: list[Position] = []
        if not isinstance(reward_td, bool):
            raise ValueError("reward_td must be a boolean")
        if reward_td and "reward" not in systems:
            raise ValueError("temporal-difference learning needs the neural reward system")
        if (isinstance(novelty_gain, bool) or not isinstance(novelty_gain, Real)
                or not isfinite(novelty_gain) or novelty_gain < 0):
            raise ValueError("novelty_gain must be finite and nonnegative")
        if novelty_gain and not reward_td:
            raise ValueError("novelty enters learning through the temporal-difference error")
        if (isinstance(td_discount, bool) or not isinstance(td_discount, Real)
                or not isfinite(td_discount) or not 0 <= td_discount <= 1):
            raise ValueError("td_discount must be finite and in [0, 1]")
        self.reward_td = reward_td
        self.td_discount = float(td_discount)
        self.novelty_gain = float(novelty_gain)
        if not isinstance(novelty_value, bool):
            raise ValueError("novelty_value must be a boolean")
        self.novelty_value = novelty_value
        if (isinstance(frustration_gain, bool) or not isinstance(frustration_gain, Real)
                or not isfinite(frustration_gain) or frustration_gain < 0):
            raise ValueError("frustration_gain must be finite and nonnegative")
        if frustration_gain and not reward_td:
            raise ValueError("frustration compares temporal-difference errors with expectations")
        if (isinstance(frustration_decay, bool) or not isinstance(frustration_decay, Real)
                or not isfinite(frustration_decay) or not 0 < frustration_decay < 1):
            raise ValueError("frustration_decay must be finite and in (0, 1)")
        if frustration_mode not in ("suppress", "growth", "attention"):
            raise ValueError("frustration_mode must be suppress, growth or attention")
        if frustration_gain and frustration_mode != "suppress" and not conjunctions:
            raise ValueError("frustration-driven growth requires conjunctions")
        self.frustration_gain = float(frustration_gain)
        self.frustration_decay = float(frustration_decay)
        self.frustration_mode = frustration_mode
        # Shortfalls are smaller than terminal errors and have their own accumulator.
        self._frustration_growth = (ConjunctionGrowth(threshold=0.025)
                                    if frustration_gain and frustration_mode != "suppress" else None)
        self._decision_edges: frozenset = frozenset()
        self._decision_drive: dict[Position, float] = {}
        self._exposures: dict[Position, int] = {}
        associative = associative or bool(systems)
        if associative and recurrent_context:
            raise ValueError("associative recurrence and relay self-recurrence are separate experiments")
        self.relay_copies = relay_copies
        self.recurrent_context = recurrent_context
        self.associative = associative
        self.systems = systems
        self._system_seed = seed ^ 0x5E175
        self._motor_learning = associative
        self._association_rng = Random(seed ^ 0xA550C)
        self._association_relays: list[Position] = []
        self._shared_receptors: dict[tuple[str, ...], Position] = {}
        self._receptor_copies: dict[Position, tuple[Position, ...]] = {}
        self._next_receptor_column = 0
        super().__init__(menus, seed, **options)
        if isinstance(self.lattice, DevelopingLattice):
            self.dirty = self.lattice.reward_dirty
        for controller in self.controllers.values():
            self._configure_controller(controller)
            if isinstance(self.lattice, DevelopingLattice):
                for motor in controller.motors:
                    self.lattice.register_motor(motor)

    def _make_lattice(self, context_mode):
        lattice = self._make_associative_lattice(context_mode)
        if self.predictive_associations and isinstance(lattice, AssociativeLattice):
            lattice.evidence = SensoryEvidence()
        return lattice

    def _make_associative_lattice(self, context_mode):
        if self.systems:
            return DevelopingLattice(nodes={}, systems=self.systems, seed=self._system_seed,
                                     context_mode=context_mode,
                                     reward_pairing_decay=self.reward_pairing_decay,
                                     reward_tag_capture=self.reward_tag_capture,
                                     reward_reconsolidation=self.reward_reconsolidation,
                                     reward_alarm_gain=self.reward_alarm_gain,
                                     reward_fast_gain=self.reward_fast_gain,
                                     reward_fast_volatility=self.reward_fast_volatility,
                                     reward_attention=self.reward_attention,
                                     reward_fast_consolidation=self.conjunction_fast_consolidation,
                                     reward_td=self.reward_td, reward_td_discount=self.td_discount,
                                     reward_frustration_gain=self.frustration_gain,
                                     reward_frustration_decay=self.frustration_decay,
                                     reward_frustration_suppression=self.frustration_mode == "suppress",
                                     learned_memory_release=(self.learned_memory_release
                                                             and self.memory_release_scope == "global"),
                                     local_gate_noise=self.local_gate_noise)
        if self.associative:
            return AssociativeLattice(nodes={}, context_mode=context_mode)
        return super()._make_lattice(context_mode)

    def _configure_controller(self, controller):
        if self.recurrent_context or self.associative:
            controller.continuous = True
            controller.sensory_learning = True
            controller.sensory_currents = self._sensory_motor_gate

    def register_action_group(self, menu: tuple[str, ...]) -> None:
        """Add available effectors without replacing the existing lattice or its learned synapses."""
        if not menu or len(set(menu)) != len(menu):
            raise ValueError("an action group must contain distinct actions")
        if menu in self.controllers:
            return
        row = max(position[0] for position in self.lattice.nodes) + 1
        motors = tuple((row, index) for index in range(len(menu)))
        for position in motors:
            self.lattice.add_node(position, SpikingNode((), threshold=0.02, fixed_infrastructure=True))
            self.motor_bias[position] = 0.0
        self.controllers[menu] = MotorController(self.lattice, motors, self.rng, exploration=0)
        self._configure_controller(self.controllers[menu])
        for key, receptor in self._shared_receptors.items():
            for copy in self._receptor_copies[receptor]:
                relay_position = (-1, copy[1])
                relay = self.lattice.nodes[relay_position]
                if not isinstance(relay, CreditRelay):
                    raise TypeError(f"shared receptor {copy} has no credit relay")
                relay.neighbours += motors
                for motor in motors:
                    relay.forge_link(motor, 0.12 + self.initialization.choice((-0.002, 0.0, 0.002)))
                    relay.links[motor].prediction.activity_average = 1 / len(motors)
            self.receptors[menu, key] = receptor
        for position in self._interneurons:
            for motor in motors:
                self.lattice.nodes[position].connect_motor(motor)
        for position in self._memory_cells:
            self._connect_memory_motors(position, motors)
        for position in self._conjunction_cells:
            cell = self.lattice.nodes[position]
            cell.neighbours += motors
            for motor in motors:
                cell.forge_link(motor, 0.12)
                cell.links[motor].prediction.activity_average = 1 / len(motors)
        if isinstance(self.lattice, DevelopingLattice):
            for motor in motors:
                self.lattice.register_motor(motor)

    def motor_step(self, menu, *, learn):
        if learn and self.reward_td:
            self._bootstrap()
        motors = self.controllers[menu].motors
        if learn and self._frustration_growth is not None:
            # Capture currents before the motor competition advances the lattice.
            drives = {
                source: tuple(max(0.0, self.lattice.effective_weight(source, motor)) for motor in motors)
                for source in self._association_relays if source in self.lattice.spikes
            }
        action = super().motor_step(menu, learn=learn)
        if learn and self.frustration_gain:
            if action is None:
                self._decision_edges = frozenset()
                self._decision_drive = {}
            else:
                index = menu.index(action)
                motor = motors[index]
                self._decision_edges = frozenset(
                    (source, motor) for source in self.last_decision_sources
                    if motor in self.lattice.nodes[source].links)
                if self._frustration_growth is not None:
                    self._decision_drive = {source: weights[index] for source, weights in drives.items()}
        return action

    def _bootstrap(self):
        """Temporal-difference step, with intrinsic reward from habituating sensory novelty."""
        intrinsic = 0.0
        active = [relay for relay in self._association_relays if relay in self.lattice.spikes]
        if self.novelty_gain and active:
            novelty = max(1.0 / (1.0 + self._exposures.get(relay, 0) / 5.0) for relay in active)
            intrinsic = self.novelty_gain * novelty
        for relay in active:
            self._exposures[relay] = self._exposures.get(relay, 0) + 1
        system = self.lattice.reward_system
        system.bootstrap(self.lattice.context_clock, self.lattice.spikes, intrinsic,
                         intrinsic_value=self.novelty_value, decision_edges=self._decision_edges)
        if self._frustration_growth is not None:
            if self._decision_drive:
                self._grow_from_shortfall(system.last_shortfall * self.frustration_gain)
        elif self.frustration_gain and self._decision_edges and system.last_shortfall > 0:
            # Repeated failure of an expected consequence marks the active combination as distinct.
            if self._conjunction_growth is not None:
                self._grow_conjunction(-system.last_shortfall)
        if self.frustration_gain:
            system.last_shortfall = 0.0

    def feedback(self, reward: float, *, terminal: bool):
        if isinstance(self.lattice, DevelopingLattice) and self.lattice.reward_system is not None:
            system = self.lattice.reward_system
            self.reward_updates += system.feedback(reward, self.lattice.context_clock)
            if self._frustration_growth is not None:
                self._decision_drive.clear()
            if self._conjunction_growth is not None and system._learning:
                self._grow_conjunction(system.last_prediction_error)
        else:
            super().feedback(reward, terminal=terminal)

    def _remember(self, controller, sources, action):
        if "reward" in self.systems:
            return {}
        return super()._remember(controller, sources, action)

    def ablate_sequences(self):
        """An explicit frozen-evaluation intervention, not an environment action."""
        if not isinstance(self.lattice, DevelopingLattice) or self.lattice.prediction is None:
            raise ValueError("sequence ablation requires prediction or replay circuitry")
        edges = {(source, target) for source, node in self.lattice.prediction.nodes.items()
                 for target in node.sequence_targets}
        self.lattice.prediction.ablate_sequences()
        self.lattice.discard_removed_contacts(edges)

    def start_episode(self) -> None:
        """Legacy self-recurrence reset; associative state has no episode reset."""
        if self.recurrent_context:
            self.lattice.reset_activity()

    def advance(self, menu: tuple[str, ...], ticks: int, *, learn: bool) -> None:
        """Advance unobserved time while suppressing motor activity."""
        if isinstance(ticks, bool) or not isinstance(ticks, int) or ticks < 0:
            raise ValueError("ticks must be a nonnegative integer")
        for _ in range(ticks):
            self.lattice.tick(learning=learn and (self.recurrent_context or self.associative),
                              currents=self._context_motor_gate(menu))

    def ablate_context(self) -> None:
        """Remove transient and contextual activity without changing learned synapses."""
        self._decision_drive.clear()
        self.reset_action_recency()
        self.lattice.reset_activity()
        self.lattice.reset_context()

    def ablate_associations(self) -> None:
        """Lesion all recurrent associative contacts for an explicit experimental control."""
        if not self.associative:
            raise ValueError("association ablation requires associative recurrence")
        removed = set()
        for position in self._association_relays:
            node = self.lattice.nodes[position]
            if not isinstance(node, AssociativeRelay):
                raise TypeError(f"associative relay {position} has been replaced")
            targets = set(node.association_targets)
            removed.update((position, target) for target in targets)
            for target in targets:
                del node.links[target]
            node.neighbours = tuple(target for target in node.neighbours if target not in targets)
            node.association_targets = ()
            node.association_dirty.clear()
        if isinstance(self.lattice, DevelopingLattice):
            self.lattice.discard_removed_contacts(removed)
        self.cancel_pending_credit()
        self.ablate_context()

    def sleep(self, *, compact: bool = False, min_idle_ticks: int = 1000,
              max_weight: float = 0.04, max_channels: int = 8):
        """Optionally retire bounded weak, inactive sensory channels after consolidation.

        This experimental policy intentionally permits forgetting. All copies
        must have weak outgoing contacts and no recent spikes. Fixed effectors
        and the bias channel survive; retired observations regrow only during
        learning. No memory is ranked by reward, task identity or correctness.
        Channels are considered in allocation order. Retirement discards local
        synaptic, predictive and contextual state; weakness is not redundancy.
        Custom sensory encoders are excluded without a regrowth contract.
        Normal sleep retains its original None result; compact sleep reports counts.
        """
        if not isinstance(compact, bool):
            raise ValueError("compact must be a boolean")
        if compact and self.associative:
            raise ValueError("sensory retirement is not supported with associative recurrent connections")
        if compact and (type(self)._encode is not SpikingBrain._encode
                        or type(self)._add_receptor is not SpikingBrain._add_receptor):
            raise ValueError("retirement requires the regrowing shared sensory encoder")
        for name, value in (("min_idle_ticks", min_idle_ticks), ("max_channels", max_channels)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (isinstance(max_weight, bool) or not isinstance(max_weight, Real)
                or not 0 <= max_weight <= 0.65 or not isfinite(max_weight)):
            raise ValueError("max_weight must be finite and in [0, 0.65]")
        super().sleep()
        if self.associative:
            if not isinstance(self.lattice, AssociativeLattice):
                raise TypeError("associative learning requires its regulated lattice")
            for position in self._association_relays:
                node = self.lattice.nodes[position]
                if not isinstance(node, AssociativeRelay):
                    raise TypeError(f"associative relay {position} has been replaced")
                self.consolidations += node.consolidate_associations()
            self.lattice.intrinsic_sleep()
        retired = 0
        removed = set()
        if compact:
            motors = {motor for controller in self.controllers.values() for motor in controller.motors}
            incoming = {}
            for source, node in self.lattice.nodes.items():
                targets = set(node.neighbours) | node.links.keys()
                if node.fanout is not None:
                    targets.update(node.fanout.targets)
                for target in targets:
                    incoming.setdefault(target, set()).add(source)
            for key, receptor in tuple(self._shared_receptors.items()):
                if retired >= max_channels:
                    break
                if not key:
                    continue
                copies = self._receptor_copies[receptor]
                positions = set(copies) | {(-1, copy[1]) for copy in copies}
                if any(incoming.get(position, set()) - positions for position in positions):
                    continue
                if any(self.lattice.nodes[copy].neighbours != ((-1, copy[1]),)
                       or set(self.lattice.nodes[copy].links) != {(-1, copy[1])}
                       or self.lattice.nodes[copy].fanout is not None for copy in copies):
                    continue
                relays = [self.lattice.nodes[-1, copy[1]] for copy in copies]
                if any(
                    not isinstance(node, ActivityRelay) or node.fixed_infrastructure or node.fanout is not None
                    or self.lattice.context_clock - node.last_spike_tick < min_idle_ticks
                    or any(target not in motors and target != node.self_recurrence
                           for target in set(node.neighbours) | node.links.keys())
                    or any(not link.plastic or max(abs(link.weight), abs(getattr(link, "labile", 0.0)),
                                                   abs(getattr(link, "stable", 0.0))) > max_weight
                           for link in node.links.values())
                    for node in relays
                ):
                    continue
                removed.update(positions)
                del self._shared_receptors[key]
                del self._receptor_copies[receptor]
                for menu in self.controllers:
                    del self.receptors[menu, key]
                retired += 1
        if removed:
            for position in removed:
                del self.lattice.nodes[position]
            self.lattice.spikes.difference_update(removed)
            self.lattice.global_learners.difference_update(removed)
            if self.lattice.pending is not None:
                self.lattice.pending.difference_update(removed)
            for state in (self.lattice.last_drive, self.lattice.eligibility):
                for position in removed:
                    state.pop(position, None)
            for controller in self.controllers.values():
                controller.eligibility = {edge: value for edge, value in controller.eligibility.items()
                                          if not removed.intersection(edge)}
        if compact:
            return {"retired_channels": retired, "retired_nodes": len(removed),
                    "remaining_nodes": len(self.lattice.nodes)}

    def _encode(self, features, menu, *, grow):
        sensory = super()._encode(features, menu, grow=grow)
        return {copy for receptor in sensory for copy in self._receptor_positions(receptor)}

    def _sensory_keys(self, features):
        if self.associative:
            return [(), *((feature,) for feature in sorted(features))]
        return super()._sensory_keys(features)

    def _receptor_positions(self, receptor):
        return self._receptor_copies[receptor]

    def _add_receptor(self, index, menu):
        _, key = index
        if key in self._shared_receptors:
            return
        first = self._next_receptor_column
        self._next_receptor_column += self.relay_copies
        positions = tuple((0, first + copy) for copy in range(self.relay_copies))
        position = positions[0]
        motors = tuple(motor for controller in self.controllers.values() for motor in controller.motors)
        for copy in positions:
            relay_position = (-1, copy[1])
            sensor = SpikingNode((relay_position,), fixed_infrastructure=True)
            sensor.forge_link(relay_position, 1.1, plastic=False)
            if self.associative:
                relay = AssociativeRelay(
                    motors, refractory_ticks=0, adaptation_rate=0.05,
                    association_rate=0.01 if ("replay" in self.systems
                                              or "prediction" in self.systems) else 0.08,
                )
            elif self.recurrent_context:
                relay = ActivityRelay(
                    (*motors, relay_position), threshold=0.5, refractory_ticks=0,
                    adaptation_rate=0.05, potentiation_rate=0.1, synaptic_retention=1.0,
                    self_recurrence=relay_position, activity_lattice=self.lattice,
                    last_spike_tick=self.lattice.context_clock,
                )
            else:
                relay = ActivityRelay(motors, activity_lattice=self.lattice,
                                      last_spike_tick=self.lattice.context_clock)
            for controller in self.controllers.values():
                for target in controller.motors:
                    relay.forge_link(target, 0.12 + self.initialization.choice((-0.002, 0.0, 0.002)))
                    relay.links[target].prediction.activity_average = 1 / len(controller.motors)
            self.lattice.add_node(copy, sensor)
            self.lattice.add_node(relay_position, relay)
            if (not key and self.bias_credit and isinstance(self.lattice, DevelopingLattice)
                    and self.lattice.reward_system is not None):
                self.lattice.reward_system.register_actor_source(relay_position)
            if (isinstance(self.lattice, DevelopingLattice) and self.lattice.memory_gate
                    and (key or self.bias_credit)):
                self._connect_memory_gate_input(relay)
            if self.associative and key:
                if isinstance(self.lattice, AssociativeLattice) and self.lattice.evidence is not None:
                    relay.evidence = self.lattice.evidence
                    self.lattice.sensory_inputs[copy] = relay_position
                self._connect_associative_relay(relay_position)
                if isinstance(self.lattice, DevelopingLattice):
                    self.lattice.register_relay(relay_position)
                if self.inhibitory_readout:
                    self._grow_interneuron(sensor, copy[1], motors)
                if self.sensory_memory:
                    self._grow_memory(sensor, copy[1], motors)
        self._shared_receptors[key] = position
        self._receptor_copies[position] = positions
        for available_menu in self.controllers:
            self.receptors[available_menu, key] = position

    def _grow_conjunction(self, error: float):
        active = [source for source in getattr(self, "last_decision_sources", ())
                  if source in self._association_relays]
        pair = self._conjunction_growth.observe(active, error)
        if pair is not None:
            self._add_conjunction(pair)

    def _grow_from_shortfall(self, shortfall: float):
        """Recruit a coincidence cell for the sensory activity preceding a shortfall."""
        growth = self._frustration_growth
        drive = self._decision_drive
        relative_drive = None
        if self.frustration_mode == "attention":
            strongest = max(drive.values()) or 1.0
            relative_drive = {source: value / strongest for source, value in drive.items()}
        pair = growth.observe(drive, shortfall, relative_drive=relative_drive,
                              existing=self._conjunction_growth.grown)
        if pair is not None:
            growth.grown[pair] = self._add_conjunction(pair)

    def _add_conjunction(self, pair):
        position = (-8, len(self._conjunction_cells))
        cell = ConjunctionCell((), refractory_ticks=0, membrane_retention=0.0, parents=pair)
        self.lattice.add_node(position, cell)
        for controller in self.controllers.values():
            for motor in controller.motors:
                cell.neighbours += (motor,)
                cell.forge_link(motor, 0.12)
                cell.links[motor].prediction.activity_average = 1 / len(controller.motors)
        for relay in pair:
            sensor = self.lattice.nodes[(0, relay[1])]
            sensor.neighbours += (position,)
            sensor.forge_link(position, 0.6, plastic=False)
        self.lattice.reward_system.register_source(position)
        self.lattice.reward_system.consolidating_sources.add(position)
        self._conjunction_growth.grown[pair] = position
        self._conjunction_cells.append(position)
        return position

    def _grow_memory(self, sensor, column, motors):
        """Persistent cells loaded only by this channel's own sensor."""
        memory = (-9, column)
        gate = self.lattice.memory_gate
        if self.memory_release_scope == "local":
            gate = self.lattice.register_local_memory_gate(memory)
        cells = [(memory, MemoryCell((), refractory_ticks=0, hold_ticks=self.sensory_memory))]
        if self.inhibitory_readout:
            cells.append(((-10, column), InhibitoryMemoryCell((), inhibitory=True, refractory_ticks=0,
                                                              hold_ticks=self.sensory_memory)))
        for position, cell in cells:
            self.lattice.add_node(position, cell)
            cell.neighbours += (position,)
            cell.links[position] = Synapse(0.5, plastic=False)
            sensor.neighbours += (position,)
            sensor.forge_link(position, 1.1, plastic=False)
            self._connect_memory_motors(position, motors)
            if isinstance(cell, InhibitoryMemoryCell):
                self.lattice.reward_system.register_actor_source(position)
            else:
                self.lattice.reward_system.register_source(position)
                if self.lattice.memory_gate:
                    self._connect_memory_gate_input(cell)
            if gate:
                keep_position, release_position = gate
                release = self.lattice.nodes[release_position]
                release.neighbours += (position,)
                # Net inhibition through the release pathway, on the same tick as fixed clearing.
                release.forge_link(position, -2.0, plastic=False)
                if self.memory_keep_refresh:
                    keep = self.lattice.nodes[keep_position]
                    keep.neighbours += (position,)
                    # Refresh requires both the keep spike and the memory cell's own recurrence.
                    keep.forge_link(position, 0.7, plastic=False)
            self._memory_cells.append(position)

    def _connect_memory_gate_input(self, relay: CreditRelay):
        for gate in self.lattice.memory_gate:
            relay.neighbours += (gate,)
            relay.forge_link(gate, 0.12)

    def _connect_memory_motors(self, position, motors):
        cell = self.lattice.nodes[position]
        for motor in motors:
            if isinstance(cell, InhibitoryMemoryCell):
                cell.connect_motor(motor)
            else:
                cell.neighbours += (motor,)
                cell.forge_link(motor, 0.12)
            if self.memory_action_reset:
                physical = self.lattice.nodes[motor]
                physical.neighbours += (position,)
                physical.forge_link(position, -2.0, plastic=False)

    def _grow_interneuron(self, sensor, column, motors):
        """Feedforward inhibition: the channel's sensor drives a cell with silent inhibitory readout."""
        position = (-7, column)
        interneuron = ReadoutInterneuron((), inhibitory=True, refractory_ticks=0)
        self.lattice.add_node(position, interneuron)
        for motor in motors:
            interneuron.connect_motor(motor)
        sensor.neighbours += (position,)
        sensor.forge_link(position, 1.1, plastic=False)
        self.lattice.reward_system.register_actor_source(position)
        self._interneurons.append(position)

    def _connect_associative_relay(self, position):
        relay = self.lattice.nodes[position]
        if not isinstance(relay, AssociativeRelay):
            raise TypeError(f"associative relay {position} has been replaced")
        peers = self._association_rng.sample(self._association_relays, min(8, len(self._association_relays)))
        for peer in peers:
            other = self.lattice.nodes[peer]
            if not isinstance(other, AssociativeRelay):
                raise TypeError(f"associative relay {peer} has been replaced")
            for source, target in ((relay, peer), (other, position)):
                source.neighbours += (target,)
                source.association_targets += (target,)
                source.forge_link(target, 0.0)
        inhibitor_position = (-2, len(self._association_relays) // 8)
        if inhibitor_position not in self.lattice.nodes:
            self.lattice.add_node(inhibitor_position, InhibitoryRelay(
                (), inhibitory=True, refractory_ticks=0, adaptation_rate=0.05,
            ))
        inhibitor = self.lattice.nodes[inhibitor_position]
        if not isinstance(inhibitor, InhibitoryRelay):
            raise TypeError(f"inhibitory relay {inhibitor_position} has been replaced")
        relay.neighbours += (inhibitor_position,)
        relay.forge_link(inhibitor_position, 0.35, plastic=False)
        inhibitor.neighbours += (position,)
        inhibitor.forge_link(position, -0.15)
        self._association_relays.append(position)

    def _exploration_scale(self):
        """Raise motor exploration noise while recent outcomes are surprising.

        ``volatility`` uses recent unsigned error above its usual level
        (unexpected uncertainty); ``absolute`` uses the recent unsigned error
        itself. Either sign of surprise counts.
        """
        if not self.surprise_exploration or not isinstance(self.lattice, DevelopingLattice):
            return 1.0
        system = self.lattice.reward_system
        surprise = system.volatility if self.surprise_mode == "volatility" else system.surprise_fast
        return 1.0 + self.surprise_exploration * surprise

    def _readout_sources(self):
        """Include a decaying slow synaptic current from recently fired sensory relays.

        A relay that spiked ``age`` ticks ago still drives its readout targets
        by ``readout_decay ** age``. It is a synaptic time constant, not a
        memory selected by the task; contacts and learning are unchanged.
        """
        sources = super()._readout_sources()
        if self.readout_decay is None or not isinstance(self.lattice, AssociativeLattice):
            return sources
        clock = self.lattice.context_clock
        for position, tick in self.lattice.last_spike_ticks.items():
            if position in sources or not isinstance(self.lattice.nodes.get(position),
                                                      (AssociativeRelay, ReadoutInterneuron)):
                continue
            factor = self.readout_decay ** (clock - tick)
            if factor >= 0.01:
                sources[position] = factor
        return sources

    def _alternatives(self, node, target):
        for controller in self.controllers.values():
            if target in controller.motors:
                return tuple(other for other in controller.motors if other != target and other in node.links)
        return ()

    def _context_motor_gate(self, menu):
        return self._sensory_motor_gate()

    def _sensory_motor_gate(self):
        return self._suppress_motors({motor for controller in self.controllers.values()
                                      for motor in controller.motors})

    def _inactive_motor_currents(self, menu):
        inactive = {motor for other, controller in self.controllers.items() if other != menu
                    for motor in controller.motors}
        return self._suppress_motors(inactive)

    def _suppress_motors(self, motors):
        currents = {motor: -1.0 - self.lattice.nodes[motor].potential for motor in motors}
        for source in self.lattice.spikes:
            node = self.lattice.nodes[source]
            for target, link in node.links.items():
                if target in currents:
                    currents[target] -= max(0.0, link.weight)
            if node.fanout is not None:
                for target in node.fanout.targets:
                    if target in currents and target != node.fanout.exempt:
                        currents[target] -= max(0.0, node.fanout.weight)
        return currents
