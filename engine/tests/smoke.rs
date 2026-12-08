use spikebrain_engine::lattice::{ContextMode, Currents, Lattice};
use spikebrain_engine::node::{Kind, Node};

#[test]
fn stimulated_cell_fires() {
    let mut lattice = Lattice::new(ContextMode::parse("off").unwrap(), false);
    let cell = lattice.add_node(Node::new((0, 0), Kind::Plain, vec![])).unwrap();
    lattice.tick(&[cell], false, &[], &Currents::new()).unwrap();
    assert_eq!(lattice.spikes, vec![cell]);
}
