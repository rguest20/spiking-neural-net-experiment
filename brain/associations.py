"""Online associations with a competitive spiking readout."""

from .lattice import InhibitoryFanout, Position, SpikingLattice, SpikingNode


class SpikingAssociations:
    def __init__(
        self, pixels: tuple[Position, ...], words: tuple[Position, ...], outputs: tuple[Position, ...],
        *, protect_used: bool, protection_decay: float | None = None, compact_inhibition: bool = False,
    ):
        self.words = words
        self.outputs = frozenset(outputs)
        self.readouts = set(words) | self.outputs
        row = 1 + max(row for row, _ in (*pixels, *words))
        self.evidence = tuple((row, index) for index in range(len(words)))
        self.nodes = {
            pixel: SpikingNode(self.evidence, protect_used=protect_used, protection_decay=protection_decay,
                               retention_floor=0.04, fixed_infrastructure=True)
            for pixel in pixels
        }
        self.nodes.update({output: SpikingNode((), fixed_infrastructure=True) for output in outputs})
        for index, (word, output) in enumerate(zip(words, outputs, strict=True)):
            self.nodes[word] = SpikingNode((output,), fixed_infrastructure=True)
            self.nodes[word].forge_link(output, 1.0, plastic=False)
            excite, inhibit = (row + 1, index), (row + 2, index)
            self.nodes[self.evidence[index]] = SpikingNode((excite, inhibit))
            for target in (excite, inhibit):
                self.nodes[self.evidence[index]].forge_link(target, 1.0, plastic=False)
            self.nodes[excite] = SpikingNode((word,), fixed_infrastructure=True)
            self.nodes[excite].forge_link(word, 1.0, plastic=False)
            if compact_inhibition:
                self.nodes[inhibit] = SpikingNode(
                    (), inhibitory=True, fanout=InhibitoryFanout(words, word, -1.25), fixed_infrastructure=True,
                )
            else:
                rivals = tuple(other for other in words if other != word)
                self.nodes[inhibit] = SpikingNode(rivals, inhibitory=True, fixed_infrastructure=True)
                for rival in rivals:
                    self.nodes[inhibit].forge_link(rival, -1.25, plastic=False)

    def teach(
        self, lattice: SpikingLattice, picture: set[Position], word: int, *, preserve: frozenset[Position],
        continuous: bool = False, settle: bool = True,
    ):
        if not continuous:
            lattice.reset_activity(preserve=preserve)
        lattice.tick(picture | {self.evidence[word]}, learning=True)
        for _ in range(7 if continuous else 2 if settle else 0):
            lattice.tick()

    def read(
        self, lattice: SpikingLattice, picture: set[Position], *, preserve: frozenset[Position],
        continuous: bool = False,
    ) -> set[Position]:
        if not continuous:
            lattice.reset_activity(preserve=preserve)
        lattice.tick(picture)
        fired: set[Position] = set()
        for _ in range(5):
            fired.update(lattice.tick().intersection(self.readouts))
        return fired
