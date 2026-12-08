//! Spikebrain engine: a Rust implementation of the shared spiking brain.
//!
//! Python environments interact with the brain only through observations,
//! action groups, elapsed time and outcomes. Rust owns all neural state.

pub mod brain;
pub mod conjunctions;
pub mod lattice;
pub mod node;
pub mod ordmap;
pub mod prediction;
pub mod pymath;
pub mod reward;
pub mod rng;

#[cfg(feature = "python")]
mod python {
    use pyo3::exceptions::{PyRuntimeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::{PyDict, PyTuple};

    use crate::brain::{Brain, Config};
    use crate::node::EngineError;
    use crate::rng::PyRandom;

    impl From<EngineError> for PyErr {
        fn from(error: EngineError) -> PyErr {
            PyRuntimeError::new_err(error.0)
        }
    }

    fn get<'py, T: for<'a> FromPyObject<'a, 'py>>(options: &Bound<'py, PyDict>, name: &str) -> PyResult<T>
    where
        for<'a> <T as FromPyObject<'a, 'py>>::Error: Into<PyErr>,
    {
        match options.get_item(name)? {
            Some(value) => value.extract::<T>().map_err(Into::into),
            None => Err(PyValueError::new_err(format!("missing engine option {name:?}"))),
        }
    }

    fn config(options: &Bound<'_, PyDict>) -> PyResult<Config> {
        Ok(Config {
            seed: get(options, "seed")?,
            menus: get(options, "menus")?,
            plasticity: get(options, "plasticity")?,
            curiosity: get(options, "curiosity")?,
            credit: get(options, "credit")?,
            exploration: get(options, "exploration")?,
            context_mode: get(options, "context_mode")?,
            action_recency_gain: get(options, "action_recency_gain")?,
            action_recency_decay: get(options, "action_recency_decay")?,
            relay_copies: get(options, "relay_copies")?,
            recurrent_context: get(options, "recurrent_context")?,
            associative: get(options, "associative")?,
            systems: get(options, "systems")?,
            reward_pairing_decay: get(options, "reward_pairing_decay")?,
            reward_tag_capture: get(options, "reward_tag_capture")?,
            reward_reconsolidation: get(options, "reward_reconsolidation")?,
            readout_decay: get(options, "readout_decay")?,
            predictive_associations: get(options, "predictive_associations")?,
            inhibitory_readout: get(options, "inhibitory_readout")?,
            bias_credit: get(options, "bias_credit")?,
            reward_alarm_gain: get(options, "reward_alarm_gain")?,
            surprise_exploration: get(options, "surprise_exploration")?,
            surprise_mode: get(options, "surprise_mode")?,
            reward_fast_gain: get(options, "reward_fast_gain")?,
            reward_fast_volatility: get(options, "reward_fast_volatility")?,
            conjunctions: get(options, "conjunctions")?,
            reward_attention: get(options, "reward_attention")?,
            conjunction_fast_consolidation: get(options, "conjunction_fast_consolidation")?,
            sensory_memory: get(options, "sensory_memory")?,
            memory_action_reset: get(options, "memory_action_reset")?,
            reward_td: get(options, "reward_td")?,
            td_discount: get(options, "td_discount")?,
            novelty_gain: get(options, "novelty_gain")?,
            novelty_value: get(options, "novelty_value")?,
            frustration_gain: get(options, "frustration_gain")?,
            frustration_decay: get(options, "frustration_decay")?,
            frustration_mode: get(options, "frustration_mode")?,
            learned_memory_release: get(options, "learned_memory_release")?,
            memory_keep_refresh: get(options, "memory_keep_refresh")?,
            memory_release_scope: get(options, "memory_release_scope")?,
            local_gate_noise: get(options, "local_gate_noise")?,
        })
    }

    /// The Rust brain. Menus are addressed by index; the Python wrapper maps action labels.
    #[pyclass(module = "spikebrain_engine", unsendable)]
    pub struct Engine {
        brain: Brain,
    }

    #[pymethods]
    impl Engine {
        #[new]
        fn new(options: &Bound<'_, PyDict>) -> PyResult<Self> {
            Ok(Engine { brain: Brain::new(config(options)?)? })
        }

        fn sense(&mut self, py: Python<'_>, features: Vec<String>, menu: usize, learn: bool) -> PyResult<()> {
            let brain = &mut self.brain;
            py.detach(|| brain.sense(&features, menu, learn)).map_err(Into::into)
        }

        fn choose(&mut self, py: Python<'_>, features: Vec<String>, menu: usize, learn: bool) -> PyResult<Option<usize>> {
            let brain = &mut self.brain;
            py.detach(|| brain.choose(&features, menu, learn)).map_err(Into::into)
        }

        fn motor_step(&mut self, menu: usize, learn: bool) -> PyResult<Option<usize>> {
            Ok(self.brain.motor_step(menu, learn)?)
        }

        fn advance(&mut self, py: Python<'_>, ticks: i64, learn: bool) -> PyResult<()> {
            let brain = &mut self.brain;
            py.detach(|| brain.advance(ticks, learn)).map_err(Into::into)
        }

        fn feedback(&mut self, reward: f64, terminal: bool) -> PyResult<()> {
            Ok(self.brain.feedback(reward, terminal)?)
        }

        #[pyo3(signature = (compact=false, min_idle_ticks=1000, max_weight=0.04, max_channels=8))]
        fn sleep(&mut self, compact: bool, min_idle_ticks: i64, max_weight: f64, max_channels: usize) -> PyResult<Option<(usize, usize, usize)>> {
            let report = self.brain.sleep(compact, min_idle_ticks, max_weight, max_channels)?;
            Ok(report.map(|r| (r.retired_channels, r.retired_nodes, r.remaining_nodes)))
        }

        fn register_action_group(&mut self, size: usize) -> PyResult<usize> {
            Ok(self.brain.register_action_group(size)?)
        }

        fn start_episode(&mut self) {
            self.brain.start_episode();
        }

        fn cancel_pending_credit(&mut self) {
            self.brain.cancel_pending_credit();
        }

        /// Independent copy of the complete neural state, for frozen probes and matched controls.
        fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
            Engine { brain: self.brain.clone() }
        }

        fn __copy__(&self) -> Self {
            Engine { brain: self.brain.clone() }
        }

        // ----- explicit research interventions -----

        fn reset_activity(&mut self) {
            self.brain.reset_activity();
        }

        fn seed_decisions(&mut self, seed: i128) {
            self.brain.seed_decisions(seed);
        }

        fn reset_action_recency(&mut self) {
            self.brain.reset_action_recency();
        }

        fn ablate_context(&mut self) {
            self.brain.ablate_context();
        }

        fn ablate_associations(&mut self) -> PyResult<()> {
            Ok(self.brain.ablate_associations()?)
        }

        fn ablate_sequences(&mut self) -> PyResult<()> {
            Ok(self.brain.ablate_sequences()?)
        }

        // ----- read-only diagnostics -----

        fn network_size(&self) -> (usize, usize) {
            self.brain.network_size()
        }

        fn counters<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let b = &self.brain;
            let lattice = &b.lattice;
            let out = PyDict::new(py);
            out.set_item("decisions", b.decisions)?;
            out.set_item("sleeps", b.sleeps)?;
            out.set_item("consolidations", b.consolidations)?;
            out.set_item("reward_updates", b.reward_updates)?;
            out.set_item("curiosity_total", b.curiosity_total)?;
            out.set_item("curiosity_outcomes", b.curiosity_outcomes)?;
            out.set_item("last_tied", b.last_tied)?;
            out.set_item("last_quiet", b.last_quiet)?;
            out.set_item("last_exploratory", b.last_exploratory)?;
            out.set_item("expectation", b.expectation)?;
            out.set_item("clock", lattice.context_clock)?;
            out.set_item("learning_ticks", lattice.learning_ticks)?;
            out.set_item("intrinsic_updates", lattice.intrinsic_updates)?;
            out.set_item("association_consolidations", lattice.association_consolidations)?;
            let prediction = lattice.prediction.as_ref();
            out.set_item("replay_ticks", prediction.map_or(0, |p| p.replay_ticks))?;
            out.set_item("temporal_updates", prediction.map_or(0, |p| p.temporal_updates))?;
            out.set_item("replayed_edges", prediction.map_or(0, |p| p.replayed_edges))?;
            let reward = lattice.reward.as_ref();
            out.set_item("reward_feedback_count", reward.map_or(0, |r| r.feedback_count))?;
            out.set_item("predicted_reward", reward.map_or(0.0, |r| r.predicted_reward()))?;
            out.set_item("last_prediction_error", reward.map_or(0.0, |r| r.last_prediction_error))?;
            out.set_item("surprise_fast", reward.map_or(0.0, |r| r.surprise_fast))?;
            out.set_item("volatility", reward.map_or(0.0, |r| r.volatility()))?;
            out.set_item("td_updates", reward.map_or(0, |r| r.td_updates))?;
            out.set_item("critic_updates", reward.map_or(0, |r| r.critic_updates))?;
            Ok(out)
        }

        fn spikes(&self) -> Vec<(i32, i32)> {
            self.brain.lattice.snapshot_spikes()
        }

        /// Drive received by each motor of an action group on the last tick.
        fn last_motor_drive(&self, menu: usize) -> Vec<f64> {
            self.brain.controllers[menu].iter().map(|&id| self.brain.lattice.last_drive(id)).collect()
        }

        fn motors(&self, menu: usize) -> Vec<(i32, i32)> {
            self.brain.controllers[menu].iter().map(|&id| self.brain.lattice.pos(id)).collect()
        }

        /// Copy neural state into plain Python values (same layout as `brain.diagnostics.python_snapshot`).
        fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let b = &self.brain;
            let lattice = &b.lattice;
            let pos = |id: usize| lattice.nodes[id].pos;
            let nodes = PyDict::new(py);
            let links = PyDict::new(py);
            for node in lattice.nodes.iter().filter(|n| n.alive) {
                let entry = PyDict::new(py);
                entry.set_item("kind", node.kind.name())?;
                entry.set_item("inhibitory", node.inhibitory)?;
                entry.set_item("threshold", node.threshold)?;
                entry.set_item("potential", node.potential)?;
                entry.set_item("refractory", node.refractory)?;
                entry.set_item("adaptation", node.adaptation)?;
                entry.set_item("action_recency", node.action_recency)?;
                nodes.set_item(node.pos, entry)?;
                for link in &node.links {
                    let entry = PyDict::new(py);
                    entry.set_item("kind", link.kind.name())?;
                    entry.set_item("plastic", link.plastic)?;
                    entry.set_item("weight", link.weight)?;
                    entry.set_item("labile", link.labile)?;
                    entry.set_item("stable", link.stable)?;
                    entry.set_item("fast", link.fast)?;
                    entry.set_item("contradictions", link.contradictions)?;
                    links.set_item(PyTuple::new(py, [node.pos, pos(link.target)])?, entry)?;
                }
            }
            let eligibility = PyDict::new(py);
            for ((s, t), value) in b.eligibility.iter() {
                eligibility.set_item(PyTuple::new(py, [pos(s), pos(t)])?, value)?;
            }
            let motor_bias = PyDict::new(py);
            for (&motor, &bias) in &b.motor_bias {
                motor_bias.set_item(pos(motor), bias)?;
            }
            let out = PyDict::new(py);
            out.set_item("engine", "rust")?;
            out.set_item("clock", lattice.context_clock)?;
            out.set_item("spikes", lattice.snapshot_spikes())?;
            out.set_item("nodes", nodes)?;
            out.set_item("links", links)?;
            out.set_item("eligibility", eligibility)?;
            out.set_item("motor_bias", motor_bias)?;
            out.set_item("counters", self.counters(py)?)?;
            Ok(out)
        }
    }

    /// Draw from the engine's port of `random.Random` for parity checks.
    #[pyfunction]
    fn _random_stream(seed: i128, method: &str, count: usize, arg: usize) -> PyResult<Vec<f64>> {
        let mut rng = PyRandom::new(seed);
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            match method {
                "random" => out.push(rng.random()),
                "uniform" => out.push(rng.uniform(-0.2, 0.2)),
                "randbelow" => out.push(rng.randbelow(arg) as f64),
                "shuffle" => {
                    let mut items: Vec<usize> = (0..arg).collect();
                    rng.shuffle(&mut items);
                    out.extend(items.into_iter().map(|v| v as f64));
                }
                "sample" => {
                    let items: Vec<usize> = (0..arg).collect();
                    out.extend(rng.sample(&items, arg.min(8)).into_iter().map(|v| v as f64));
                }
                _ => return Err(PyValueError::new_err("unknown method")),
            }
        }
        Ok(out)
    }

    #[pymodule]
    fn spikebrain_engine(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add_class::<Engine>()?;
        module.add_function(wrap_pyfunction!(_random_stream, module)?)?;
        Ok(())
    }
}
