"""A shared sensory and motor lattice for experience across action groups."""

from dataclasses import dataclass, field
from math import isfinite
from numbers import Real

from .cooperative import CooperativeBrain, CreditRelay
from .lattice import Position, SpikingLattice, SpikingNode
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
    """

    def __init__(self, menus, seed, *, relay_copies: int = 1, recurrent_context: bool = False, **options):
        if not menus or any(not menu or len(set(menu)) != len(menu) for menu in menus):
            raise ValueError("menus must be nonempty and contain distinct actions")
        if len(set(menus)) != len(menus):
            raise ValueError("menus must be distinct")
        if isinstance(relay_copies, bool) or not isinstance(relay_copies, int) or relay_copies < 1:
            raise ValueError("relay_copies must be a positive integer")
        if not isinstance(recurrent_context, bool):
            raise ValueError("recurrent_context must be a boolean")
        self.relay_copies = relay_copies
        self.recurrent_context = recurrent_context
        self._shared_receptors: dict[tuple[str, ...], Position] = {}
        self._receptor_copies: dict[Position, tuple[Position, ...]] = {}
        self._next_receptor_column = 0
        super().__init__(menus, seed, **options)
        for controller in self.controllers.values():
            self._configure_controller(controller)

    def _configure_controller(self, controller):
        if self.recurrent_context:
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
                relay_position, = self.lattice.nodes[copy].neighbours
                relay = self.lattice.nodes[relay_position]
                if not isinstance(relay, CreditRelay):
                    raise TypeError(f"shared receptor {copy} has no credit relay")
                relay.neighbours += motors
                for motor in motors:
                    relay.forge_link(motor, 0.12 + self.initialization.choice((-0.002, 0.0, 0.002)))
                    relay.links[motor].prediction.activity_average = 1 / len(motors)
            self.receptors[menu, key] = receptor

    def start_episode(self) -> None:
        """Clear transient recurrent activity at an episode boundary."""
        if self.recurrent_context:
            self.lattice.reset_activity()

    def advance(self, menu: tuple[str, ...], ticks: int, *, learn: bool) -> None:
        """Advance unobserved time while suppressing motor activity."""
        if isinstance(ticks, bool) or not isinstance(ticks, int) or ticks < 0:
            raise ValueError("ticks must be a nonnegative integer")
        for _ in range(ticks):
            self.lattice.tick(learning=learn and self.recurrent_context, currents=self._context_motor_gate(menu))

    def ablate_context(self) -> None:
        """Remove transient and contextual activity without changing learned synapses."""
        self.lattice.reset_activity()
        self.lattice.reset_context()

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
            relay = (ActivityRelay((*motors, relay_position), threshold=0.5, refractory_ticks=0,
                                 adaptation_rate=0.05, potentiation_rate=0.1, synaptic_retention=1.0,
                                 self_recurrence=relay_position, activity_lattice=self.lattice,
                                 last_spike_tick=self.lattice.context_clock)
                     if self.recurrent_context else ActivityRelay(
                         motors, activity_lattice=self.lattice, last_spike_tick=self.lattice.context_clock))
            for controller in self.controllers.values():
                for target in controller.motors:
                    relay.forge_link(target, 0.12 + self.initialization.choice((-0.002, 0.0, 0.002)))
                    relay.links[target].prediction.activity_average = 1 / len(controller.motors)
            self.lattice.add_node(copy, sensor)
            self.lattice.add_node(relay_position, relay)
        self._shared_receptors[key] = position
        self._receptor_copies[position] = positions
        for available_menu in self.controllers:
            self.receptors[available_menu, key] = position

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
