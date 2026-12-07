"""Homeostatic, sleep-time growth and contraction of a local neural topology.

This module deliberately knows nothing about tasks, labels, rooms, or actions.
It uses only local coordinates and traces recorded on neurons and synapses.
"""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import product
from random import Random


@dataclass
class Region:
    """A temporary high-conflict projection of nearby base cells."""

    identifier: int
    members: tuple[tuple[int, ...], ...]
    fourth: dict[tuple[int, ...], tuple[int, ...]] = field(default_factory=dict)
    fifth: dict[tuple[int, ...], tuple[int, ...]] = field(default_factory=dict)
    quiet_sleeps: int = 0


class HomeostaticTopology:
    """Add weak grid contacts, then locally grow 4D/5D cells under conflict.

    Base cells retain their stable lattice keys. A separate coordinate map holds
    projected 4D/5D positions, while extra cells receive unique tuple keys.
    """

    def __init__(
        self, lattice, *, upper: float = 0.4, lower: float = 0.12,
        quiet_sleeps: int = 3, region_radius: int = 1, max_region: int = 9,
        grid_weight: float = 0.0, branch_weight: float = 0.025,
        base_dimensions: int = 2, max_regions: int = 8, max_expanded_cells: int = 128,
        seed: int = 0, afferent_jitter: float = 0.25, projection_weight_scale: float = 1.0,
        projection_growth: bool = True,
    ):
        if not 0 <= lower < upper <= 1:
            raise ValueError("topology thresholds must satisfy 0 <= lower < upper <= 1")
        if quiet_sleeps < 1 or region_radius < 1 or max_region < 1 or max_regions < 1 or max_expanded_cells < 1:
            raise ValueError("sleep count, region radius, and region size must be positive")
        if not 0 <= grid_weight < 1 or not 0 < branch_weight < 1:
            raise ValueError("grid weight must be in [0, 1) and branch weight in (0, 1)")
        if not 0 <= afferent_jitter < 1:
            raise ValueError("afferent jitter must be in [0, 1)")
        if not 0 < projection_weight_scale <= 1:
            raise ValueError("projection weight scale must be in (0, 1]")
        if base_dimensions not in (2, 3):
            raise ValueError("the base topology must be 2D or 3D")
        if any(len(position) == 3 for position in lattice.nodes):
            base_dimensions = 3
        self.lattice = lattice
        self.upper = upper
        self.lower = lower
        self.required_quiet_sleeps = quiet_sleeps
        self.region_radius = region_radius
        self.max_region = max_region
        self.grid_weight = grid_weight
        self.branch_weight = branch_weight
        self.afferent_jitter = afferent_jitter
        self.projection_weight_scale = projection_weight_scale
        self.projection_growth = projection_growth
        self.rng = Random(seed)
        self.base_dimensions = base_dimensions
        self.max_regions = max_regions
        self.max_expanded_cells = max_expanded_cells
        self.coordinates = {}
        self.gridded_cells = set()
        self.grid_pairs = set()
        for position, node in lattice.nodes.items():
            if self._base(position):
                if len(position) == base_dimensions:
                    self.coordinates[position] = position
                else:
                    self.coordinates[position] = position + (0,) * (base_dimensions - len(position))
                node.topology_dimension = base_dimensions
        self.regions: list[Region] = []
        self.next_region = 0
        self.sleep_cycles = 0
        self.grid_links_added = 0
        self.expansions_4d = 0
        self.expansions_5d = 0
        self.contractions = 0
        self.capacity_limited = 0

    @property
    def dimensions(self) -> int:
        return max((len(coordinate) for coordinate in self.coordinates.values()), default=self.base_dimensions)

    def _base(self, position):
        return (len(position) in (2, 3) and self.lattice.nodes[position].topology_parent is None)

    def _distance(self, left, right):
        a, b = self.coordinates[left], self.coordinates[right]
        return max(abs(x - y) for x, y in zip(a, b, strict=True))

    def _connect(self, source, target, weight, *, plastic=True):
        node = self.lattice.nodes[source]
        if node.inhibitory:
            weight = -abs(weight)
            plastic = False
        if target not in node.neighbours and target not in node.topology_neighbours:
            node.topology_neighbours += (target,)
        if target not in node.links:
            node.forge_link(target, weight, plastic=plastic)
            return True
        return False

    def _grid_contacts(self):
        """Optionally connect Chebyshev-neighbouring base cells with plastic contacts.

        Coordinates assigned from a cell's creation order do not necessarily
        encode meaningful sensory or functional locality. Keep those contacts
        disabled by default; explicit nonzero weights remain available for
        controlled comparisons.
        """
        buckets = defaultdict(list)
        base = [position for position in self.lattice.nodes if self._base(position)]
        for position in base:
            buckets[self.coordinates[position]].append(position)
        for source in sorted(set(base) - self.gridded_cells):
            coordinate = self.coordinates[source]
            nearby = (tuple(value + offset for value, offset in zip(coordinate, offsets, strict=True))
                      for offsets in product((-1, 0, 1), repeat=len(coordinate)))
            for location in nearby:
                for target in buckets.get(location, ()):
                    if target == source:
                        continue
                    edge = tuple(sorted((source, target)))
                    if edge in self.grid_pairs:
                        continue
                    added = reverse = False
                    if self.grid_weight:
                        added = self._connect(source, target, self.grid_weight)
                        reverse = self._connect(target, source, self.grid_weight)
                    self.grid_links_added += added + reverse
                    self.grid_pairs.add(edge)
            self.gridded_cells.add(source)

    def _complexity(self, position):
        node = self.lattice.nodes[position]
        local = getattr(node, "prediction_error_trace", 0.0)
        return max([local, *(getattr(link, "conflict_trace", 0.0)
                             for link in node.links.values() if link.plastic)])

    def _make_regions(self, high_cells):
        remaining = set(high_cells)
        base_cells = [position for position in self.lattice.nodes if self._base(position)]
        regions = []
        while remaining:
            seed = min(remaining)
            group = sorted(position for position in base_cells
                           if self._distance(seed, position) <= self.region_radius)[:self.max_region]
            regions.append(tuple(group))
            remaining.difference_update(group)
        return regions

    def _cell_key(self, parent, region, dimension):
        if dimension == 4:
            return parent + (1, region)
        return parent + (1, region, 1)

    def _copy_projection(self, source, parent, region, dimension):
        """Create an independently plastic local cell with a copied input/output motif."""
        key = self._cell_key(parent, region, dimension)
        if key in self.lattice.nodes:
            return key

        incoming = []
        for position, node in self.lattice.nodes.items():
            if position == key or position == source:
                continue
            link = node.links.get(source)
            if link is not None:
                incoming.append((position, link))

        outgoing = list(source_node_target for source_node_target in self.lattice.nodes[source].links)
        topology_neighbours = set(self.lattice.nodes[source].topology_neighbours)
        topology_neighbours.update(target for target in outgoing
                                   if target not in self.lattice.nodes[source].neighbours)
        topology_neighbours.update(position for position, _ in incoming)
        topology_neighbours.update((source, parent))
        template = deepcopy(self.lattice.nodes[source])
        template.neighbours = tuple(self.lattice.nodes[source].neighbours)
        template.topology_neighbours = tuple(sorted(topology_neighbours))
        template.links = {}
        template.potential = 0.0
        template.refractory = 0
        template.adaptation = 0.0
        template.prediction_error_trace = 0.0
        template.topology_parent = parent
        template.topology_dimension = dimension
        parent_coordinates = self.coordinates[parent]
        if dimension == 4:
            self.coordinates[key] = parent_coordinates + (1, region)[-(4 - self.base_dimensions):]
        else:
            self.coordinates[key] = parent_coordinates + (1, region, 1)[-(5 - self.base_dimensions):]
        if hasattr(template, "hits"):
            template.hits = 0

        for target in outgoing:
            original = deepcopy(self.lattice.nodes[source].links[target])
            original.weight *= self.projection_weight_scale
            if hasattr(original, "labile"):
                original.labile *= self.projection_weight_scale
                original.stable *= self.projection_weight_scale
                original.refresh_weight()
            template.links[target] = original
        self.lattice.nodes[key] = template

        # Copy the local afferent pattern into the new cell. Its outgoing weights
        # are independent and can be shaped by subsequent neural experience.
        for source_position, source_link in incoming:
            source_node = self.lattice.nodes[source_position]
            jitter = self.rng.uniform(1 - self.afferent_jitter, 1 + self.afferent_jitter)
            weight = source_link.weight * jitter
            plastic = source_link.plastic
            if weight > 0 and (not plastic or weight <= 0.65):
                self._connect(source_position, key, weight, plastic=plastic)

        # Divergent afferents and local inhibition let the projection respond
        # differently from its parent without a central winner-selection rule.
        self._connect(source, key, -8 * self.branch_weight, plastic=False)
        self._connect(key, source, -8 * self.branch_weight, plastic=False)
        return key

    def _connect_projection_neighbours(self, region, cells):
        for parent, cell in cells.items():
            for other_parent, other_cell in cells.items():
                if parent == other_parent or self._distance(parent, other_parent) > 1:
                    continue
                self._connect(cell, other_cell, self.branch_weight)
                self._connect(other_cell, cell, self.branch_weight)
            # A projection cell remains locally coupled to nearby base cells.
            for base in region.members:
                if self._distance(parent, base) <= 1:
                    self._connect(cell, base, self.branch_weight)

    def _expand(self, region, dimension):
        if not self.projection_growth:
            return False
        projected = sum(len(item.fourth) + len(item.fifth)
                        for item in self.regions if item is not region)
        projected += len(region.fourth) + len(region.fifth)
        needed = len(region.members)
        if projected + needed > self.max_expanded_cells:
            self.capacity_limited += 1
            return False
        source_map = region.fourth if dimension == 5 else {}
        created = {}
        for parent in region.members:
            source = source_map.get(parent, parent)
            created[parent] = self._copy_projection(source, parent, region.identifier, dimension)
        if dimension == 4:
            region.fourth.update(created)
            self.expansions_4d += len(created)
        else:
            region.fifth.update(created)
            self.expansions_5d += len(created)
        self._connect_projection_neighbours(region, created)
        return bool(created)

    def _merge(self, region):
        """Return learned projection weights to their parent before removing cells."""
        if self._has_opposing_efficacy(region):
            return False
        projection_to_base = {
            cell: parent
            for layer in (region.fourth, region.fifth)
            for parent, cell in layer.items()
        }
        for layer in (region.fifth, region.fourth):
            for parent, position in layer.items():
                child = self.lattice.nodes.get(position)
                base = self.lattice.nodes.get(parent)
                if child is None or base is None:
                    continue
                for target, learned in child.links.items():
                    target = projection_to_base.get(target, target)
                    if target not in self.lattice.nodes or target == parent or not learned.plastic:
                        continue
                    if target not in base.links:
                        if target not in base.neighbours and target not in base.topology_neighbours:
                            base.topology_neighbours += (target,)
                        base.forge_link(target, 0.0)
                    retained = base.links[target]
                    if hasattr(learned, "labile") and hasattr(retained, "labile"):
                        if abs(learned.weight) > abs(retained.weight):
                            retained.labile = learned.labile
                            retained.stable = learned.stable
                        retained.contradictions = max(retained.contradictions, learned.contradictions)
                        retained.refresh_weight()
                    elif retained.plastic and abs(learned.weight) > abs(retained.weight):
                        retained.weight = learned.weight
                self._remove_cell(position)
        self.contractions += 1
        return True

    def _has_opposing_efficacy(self, region):
        """Keep a projection when merging it would cancel a plastic synapse."""
        projection_to_base = {
            cell: parent
            for layer in (region.fourth, region.fifth)
            for parent, cell in layer.items()
        }
        for layer in (region.fifth, region.fourth):
            for parent, position in layer.items():
                child = self.lattice.nodes.get(position)
                base = self.lattice.nodes.get(parent)
                if child is None or base is None:
                    continue
                for target, learned in child.links.items():
                    target = projection_to_base.get(target, target)
                    retained = base.links.get(target)
                    if (target in self.lattice.nodes and target != parent and retained is not None
                            and learned.plastic and retained.plastic
                            and learned.weight * retained.weight < 0):
                        return True
        return False

    def _remove_cell(self, position):
        self.lattice.nodes.pop(position, None)
        self.lattice.spikes.discard(position)
        self.lattice.eligibility.pop(position, None)
        self.lattice.last_drive.pop(position, None)
        self.coordinates.pop(position, None)
        if self.lattice.pending is not None:
            self.lattice.pending.discard(position)
        self.lattice.global_learners.discard(position)
        for node in self.lattice.nodes.values():
            node.neighbours = tuple(target for target in node.neighbours if target != position)
            node.topology_neighbours = tuple(target for target in node.topology_neighbours if target != position)
            node.links.pop(position, None)

    def sleep(self):
        """Rearrange the sparse topology using only local neural conflict traces."""
        self.sleep_cycles += 1
        for position, node in self.lattice.nodes.items():
            if self._base(position) and position not in self.coordinates:
                if len(position) == self.base_dimensions:
                    self.coordinates[position] = position
                else:
                    self.coordinates[position] = position + (0,) * (self.base_dimensions - len(position))
                node.topology_dimension = self.base_dimensions
        self._grid_contacts()
        complexity = {position: self._complexity(position)
                      for position in self.lattice.nodes if self._base(position)}

        # Existing expansions either grow one dimension or count quiet sleeps.
        occupied = set()
        for region in tuple(self.regions):
            occupied.update(region.members)
            score = max((complexity.get(position, 0.0) for position in region.members), default=0.0)
            if score < self.lower:
                region.quiet_sleeps += 1
            else:
                region.quiet_sleeps = 0
            if region.quiet_sleeps >= self.required_quiet_sleeps:
                if self._merge(region):
                    self.regions.remove(region)
                continue
            if score >= self.upper and not region.fifth:
                self._expand(region, 5)

        high = [position for position, score in complexity.items()
                if score >= self.upper and position not in occupied]
        for members in self._make_regions(high):
            if len(self.regions) >= self.max_regions:
                self.capacity_limited += 1
                break
            region = Region(self.next_region, members)
            self.next_region += 1
            if self._expand(region, 4):
                self.regions.append(region)

        # Error traces fall through subsequent low-error experience, while
        # synaptic conflict falls through repeated same-direction updates. Mere
        # inactivity does not erase evidence or force a region to contract.

    def summary(self):
        return {
            "dimensions": self.dimensions,
            "projection_growth": self.projection_growth,
            "grid_weight": self.grid_weight,
            "afferent_jitter": self.afferent_jitter,
            "projection_weight_scale": self.projection_weight_scale,
            "regions": len(self.regions),
            "expanded_cells": sum(len(region.fourth) + len(region.fifth) for region in self.regions),
            "grid_links_added": self.grid_links_added,
            "expansions_4d": self.expansions_4d,
            "expansions_5d": self.expansions_5d,
            "contractions": self.contractions,
            "capacity_limited": self.capacity_limited,
            "sleep_cycles": self.sleep_cycles,
        }
