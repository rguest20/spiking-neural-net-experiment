import unittest
import random
from copy import deepcopy

from brain.cooperative import CooperativeBrain
from brain.lattice import SpikingLattice, SpikingNode
from brain.sleep_replay import ReplayNode, SleepLattice


class HomeostaticTopologyTest(unittest.TestCase):
    def make_lattice(self):
        cells = ((0, 0), (0, 1), (0, 2), (5, 5))
        nodes = {cell: SpikingNode(()) for cell in cells}
        nodes[(0, 0)].neighbours = ((0, 1),)
        nodes[(0, 0)].forge_link((0, 1), 0.2)
        return SpikingLattice(nodes=nodes, sparse=True)

    @staticmethod
    def add_repeated_conflict(lattice):
        synapse = lattice.nodes[(0, 0)].links[(0, 1)]
        for update in (0.1, -0.1, 0.1):
            synapse.observe_update(update)

    def test_opt_in_sleep_adds_local_grid_contacts(self):
        lattice = self.make_lattice()
        self.assertIsNone(lattice.topology)
        topology = lattice.enable_homeostatic_topology(grid_weight=0.005)
        topology.sleep()
        self.assertIn((0, 1), lattice.nodes[(0, 0)].links)
        self.assertIn((0, 0), lattice.nodes[(0, 1)].links)
        self.assertIn((0, 2), lattice.nodes[(0, 1)].links)
        self.assertNotIn((5, 5), lattice.nodes[(0, 0)].links)

    def test_grid_contacts_are_disabled_when_coordinates_are_arbitrary(self):
        left, right = (0, 0), (0, 1)
        lattice = SpikingLattice(nodes={left: SpikingNode(()), right: SpikingNode(())}, sparse=True)
        topology = lattice.enable_homeostatic_topology()
        topology.sleep()
        self.assertNotIn(right, lattice.nodes[left].links)
        self.assertNotIn(left, lattice.nodes[right].links)
        self.assertEqual(topology.grid_links_added, 0)

    def test_conflict_projects_only_nearby_cells_into_4d(self):
        lattice = self.make_lattice()
        topology = lattice.enable_homeostatic_topology()
        self.add_repeated_conflict(lattice)
        topology.sleep()

        cells = [node for node in lattice.nodes.values() if node.topology_dimension == 4]
        self.assertGreaterEqual(len(cells), 2)
        self.assertEqual(topology.dimensions, 4)
        self.assertTrue(all(node.topology_parent in ((0, 0), (0, 1)) for node in cells))
        self.assertTrue(all(node.neighbours or node.topology_neighbours for node in cells))
        self.assertNotIn((5, 5, 1, 0), lattice.nodes)

    def test_projection_growth_can_be_disabled_for_a_control(self):
        lattice = self.make_lattice()
        topology = lattice.enable_homeostatic_topology(projection_growth=False)
        self.add_repeated_conflict(lattice)

        topology.sleep()

        self.assertEqual(topology.dimensions, 2)
        self.assertEqual(topology.regions, [])
        self.assertFalse(topology.summary()["projection_growth"])

    def test_persistent_conflict_grows_5d_then_habituation_contracts(self):
        lattice = self.make_lattice()
        topology = lattice.enable_homeostatic_topology(quiet_sleeps=2)
        self.add_repeated_conflict(lattice)
        topology.sleep()
        topology.sleep()
        self.assertEqual(topology.dimensions, 5)
        self.assertGreater(topology.expansions_5d, 0)

        for _ in range(8):
            synapse = lattice.nodes[(0, 0)].links[(0, 1)]
            for _ in range(8):
                synapse.observe_update(0.1)
            topology.sleep()
        self.assertEqual(topology.dimensions, 2)
        self.assertEqual(topology.regions, [])
        self.assertGreater(topology.contractions, 0)
        self.assertIn((0, 1), lattice.nodes)

    def test_contraction_merges_learned_local_links(self):
        lattice = self.make_lattice()
        topology = lattice.enable_homeostatic_topology(quiet_sleeps=1)
        self.add_repeated_conflict(lattice)
        topology.sleep()
        region = topology.regions[0]
        source, target = region.fourth[(0, 0)], region.fourth[(0, 1)]
        lattice.nodes[source].links[target].weight = 0.4
        for _ in range(20):
            lattice.nodes[(0, 0)].links[(0, 1)].observe_update(0.1)
        topology.sleep()
        self.assertEqual(topology.regions, [])
        self.assertAlmostEqual(lattice.nodes[(0, 0)].links[(0, 1)].weight, 0.4)

    def test_opposing_plastic_weights_keep_projection_expanded(self):
        lattice = self.make_lattice()
        topology = lattice.enable_homeostatic_topology(quiet_sleeps=1)
        self.add_repeated_conflict(lattice)
        topology.sleep()
        region = topology.regions[0]
        source, target = region.fourth[(0, 0)], (0, 1)
        lattice.nodes[(0, 0)].links[target].weight = 0.3
        lattice.nodes[source].links[target].weight = -0.4
        lattice.nodes[(0, 0)].links[target].conflict_trace = 0.0
        for node in lattice.nodes.values():
            node.prediction_error_trace = 0.0
            for link in node.links.values():
                link.conflict_trace = 0.0

        topology.sleep()

        self.assertEqual(topology.regions, [region])
        self.assertIn(source, lattice.nodes)
        self.assertEqual(topology.contractions, 0)

    def test_projection_afferents_diverge_and_have_mutual_inhibition(self):
        sensor, parent, motor = (0, 0), (1, 0), (2, 0)
        lattice = SpikingLattice(nodes={sensor: SpikingNode((parent,)),
                                        parent: SpikingNode((motor,)),
                                        motor: SpikingNode(())}, sparse=True)
        lattice.nodes[sensor].forge_link(parent, 1.1, plastic=False)
        lattice.nodes[parent].forge_link(motor, 0.2)
        topology = lattice.enable_homeostatic_topology(seed=17)
        child = topology._copy_projection(parent, parent, 0, 4)

        self.assertNotEqual(lattice.nodes[sensor].links[parent].weight,
                            lattice.nodes[sensor].links[child].weight)
        self.assertLess(lattice.nodes[parent].links[child].weight, 0.0)
        self.assertFalse(lattice.nodes[parent].links[child].plastic)
        self.assertLess(lattice.nodes[child].links[parent].weight, 0.0)
        self.assertFalse(lattice.nodes[child].links[parent].plastic)

        lattice.tick({sensor})
        fired = lattice.tick()
        self.assertTrue({parent, child}.issubset(fired))

    def test_one_sleep_contracts_every_quiet_region(self):
        lattice = self.make_lattice()
        topology = lattice.enable_homeostatic_topology(quiet_sleeps=1, region_radius=1, max_region=3)
        for position in ((0, 0), (5, 5)):
            lattice.nodes[position].prediction_error_trace = 1.0
        topology.sleep()
        self.assertEqual(len(topology.regions), 2)

        for node in lattice.nodes.values():
            node.prediction_error_trace = 0.0
            for link in node.links.values():
                link.conflict_trace = 0.0
        topology.sleep()

        self.assertEqual(topology.regions, [])
        self.assertEqual(topology.contractions, 2)

    def test_prediction_error_uses_local_hysteresis(self):
        lattice = self.make_lattice()
        topology = lattice.enable_homeostatic_topology()
        lattice.record_prediction_error((0, 0), 1.0)
        lattice.record_prediction_error((0, 0), 1.0)
        lattice.record_prediction_error((0, 0), 1.0)
        topology.sleep()
        self.assertEqual(topology.dimensions, 4)
        self.assertGreater(lattice.nodes[(0, 0)].prediction_error_trace, 0)

    def test_base_grid_can_embed_three_dimensions_before_expansion(self):
        lattice = self.make_lattice()
        topology = lattice.enable_homeostatic_topology(base_dimensions=3)
        self.assertEqual(topology.dimensions, 3)
        self.add_repeated_conflict(lattice)
        topology.sleep()
        self.assertEqual(topology.dimensions, 4)
        child = next(node for node in lattice.nodes.values() if node.topology_dimension == 4)
        self.assertEqual(len(topology.coordinates[next(
            position for position, node in lattice.nodes.items() if node is child
        )]), 4)

    def test_native_three_dimensional_coordinates_connect_spatial_neighbours(self):
        near, adjacent, distant = (0, 0, 0), (0, 0, 1), (0, 0, 3)
        lattice = SpikingLattice(nodes={cell: SpikingNode(()) for cell in (near, adjacent, distant)}, sparse=True)
        topology = lattice.enable_homeostatic_topology(grid_weight=0.005)
        topology.sleep()
        self.assertEqual(topology.dimensions, 3)
        self.assertIn(adjacent, lattice.nodes[near].links)
        self.assertNotIn(distant, lattice.nodes[near].links)

    def test_grid_keeps_inhibitory_contacts_negative_and_fixed(self):
        source, target = (0, 0), (0, 1)
        lattice = SpikingLattice(nodes={source: SpikingNode((), inhibitory=True),
                                        target: SpikingNode(())}, sparse=True)
        lattice.enable_homeostatic_topology(grid_weight=0.005).sleep()
        self.assertLess(lattice.nodes[source].links[target].weight, 0)
        self.assertFalse(lattice.nodes[source].links[target].plastic)
        self.assertGreater(lattice.nodes[target].links[source].weight, 0)

    def test_brain_and_autonomous_sleep_invoke_topology(self):
        brain = CooperativeBrain((("left", "right"),), 5, homeostatic_topology=True)
        brain.sleep()
        self.assertEqual(brain.lattice.topology.sleep_cycles, 1)
        clone = deepcopy(brain)
        self.assertIs(clone.lattice.topology.lattice, clone.lattice)

        nodes = {(0, 0): ReplayNode(()), (1, 0): ReplayNode(())}
        sleeping = SleepLattice(nodes, ((0, 0),), ((1, 0),), random.Random(1),
                                wake_limit=1, replay=False, homeostatic_topology=True)
        sleeping.tick()
        sleeping.tick()
        self.assertEqual(sleeping.topology.sleep_cycles, 1)


if __name__ == "__main__":
    unittest.main()
