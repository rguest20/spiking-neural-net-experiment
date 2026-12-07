"""A shared sensory and motor lattice for experience across action groups."""

from .cooperative import CooperativeBrain, CreditRelay
from .lattice import Position, SpikingNode
from .motor import MotorController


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

    def _encode(self, features, menu, *, grow):
        sensory = super()._encode(features, menu, grow=grow)
        return {copy for receptor in sensory for copy in self._receptor_positions(receptor)}

    def _receptor_positions(self, receptor):
        return self._receptor_copies[receptor]

    def _add_receptor(self, index, menu):
        _, key = index
        if key in self._shared_receptors:
            return
        first = len(self._shared_receptors) * self.relay_copies
        positions = tuple((0, first + copy) for copy in range(self.relay_copies))
        position = positions[0]
        motors = tuple(motor for controller in self.controllers.values() for motor in controller.motors)
        for copy in positions:
            relay_position = (-1, copy[1])
            sensor = SpikingNode((relay_position,), fixed_infrastructure=True)
            sensor.forge_link(relay_position, 1.1, plastic=False)
            relay = (CreditRelay((*motors, relay_position), threshold=0.5, refractory_ticks=0,
                                 adaptation_rate=0.05, potentiation_rate=0.1, synaptic_retention=1.0,
                                 self_recurrence=relay_position)
                     if self.recurrent_context else CreditRelay(motors))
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
