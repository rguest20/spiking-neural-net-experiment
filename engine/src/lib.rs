//! Spikebrain engine: a Rust implementation of the shared spiking brain.
//!
//! Python environments interact with the brain only through observations,
//! action groups, elapsed time and outcomes. Rust owns all neural state.

pub mod brain;
pub mod circuits;
pub mod lattice;
pub mod math;
pub mod memory;
pub mod neuromodulation;
pub mod node;

pub use circuits::{conjunctions, treatment};
pub use math::{ordmap, pymath, rng};
pub use memory::prediction;
pub use neuromodulation::reward;

#[cfg(feature = "python")]
mod research;

#[cfg(feature = "python")]
mod python {
    use pyo3::exceptions::{PyKeyError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::{PyDict, PyList, PyTuple};

    use std::collections::HashMap;

    use crate::brain::{Brain, Config};
    use crate::research as r;
    use crate::node::EngineError;
    use crate::math::rng::PyRandom;

    impl From<EngineError> for PyErr {
        fn from(error: EngineError) -> PyErr {
            PyValueError::new_err(error.0)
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

    fn config(options: &Bound<'_, PyDict>, base: Option<Config>) -> PyResult<Config> {
        macro_rules! fields {
            ($($field:ident),+ $(,)?) => {
                if let Some(mut base) = base {
                    for (key, value) in options {
                        match key.extract::<String>()?.as_str() {
                            $(stringify!($field) => base.$field = value.extract()?,)+
                            key => return Err(PyValueError::new_err(format!("unknown engine option {key:?}"))),
                        }
                    }
                    Ok(base)
                } else {
                    Ok(Config { $($field: get(options, stringify!($field))?,)+ })
                }
            };
        }
        fields!(
            seed, menus, plasticity, curiosity, credit, exploration, context_mode,
            action_recency_gain, action_recency_decay, relay_copies, recurrent_context,
            associative, systems, reward_pairing_decay, reward_tag_capture, reward_reconsolidation,
            synaptic_inertia, competence_gated_inertia, synaptic_asymmetry, synaptic_soft_bounds,
            synaptic_error_release, temporal_context, uncertainty_pause, context_gated_plasticity,
            context_protected_contradiction, failed_action_brake, failed_action_decay, failed_action_clear_on_reward,
            ignore_terminal_flag,
            endogenous_omission_threshold,
            endogenous_peak_drop_threshold,
            endogenous_consecutive_omissions,
            endogenous_omissions_value_cap,
            cue_triggered_replay, cue_replay_ticks, cue_replay_cooldown, cue_replay_stabilization,
            failure_jitter_gain, event_uncertainty, readout_decay, predictive_associations,
            inhibitory_readout, bias_credit, reward_alarm_gain, surprise_exploration, surprise_mode,
            reward_fast_gain, reward_fast_volatility, conjunctions, reward_attention,
            conjunction_fast_consolidation, sensory_memory, memory_action_reset, reward_td,
            td_discount, novelty_gain, novelty_value, frustration_gain, frustration_decay,
            frustration_mode, learned_memory_release, memory_keep_refresh, memory_release_scope,
            local_gate_noise, vte_lookahead, spiking_vte, vte_max_depth, vte_rollout_depth, vte_value_gain, vte_change_gain, forward_model_rate,
            vte_habit_attenuation, tonic_motor_drive, subgoal_dopamine_gain,
        )
    }

    /// The Rust brain. Menus are addressed by index; the Python wrapper maps action labels.
    #[pyclass(module = "spikebrain_engine", unsendable)]
    pub struct Engine {
        brain: Brain,
        config: Config,
    }

    impl Engine {
        fn from_config(config: Config) -> PyResult<Self> {
            Ok(Self { brain: Brain::new(config.clone())?, config })
        }
    }

    #[pymethods]
    impl Engine {
        #[new]
        fn new(options: &Bound<'_, PyDict>) -> PyResult<Self> {
            Self::from_config(config(options, None)?)
        }

        #[staticmethod]
        #[pyo3(signature = (path, overrides=None))]
        fn from_toml(path: &str, overrides: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            let base = Config::from_toml_file(path)?;
            Self::from_config(match overrides {
                Some(options) => config(options, Some(base))?,
                None => base,
            })
        }

        /// The resolved construction options, not the mutable neural state.
        fn config_toml(&self) -> PyResult<String> {
            Ok(self.config.to_toml_string()?)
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
            self.__copy__()
        }

        fn __copy__(&self) -> Self {
            Engine { brain: self.brain.clone(), config: self.config.clone() }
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
            out.set_item("endogenous_boundaries", b.endogenous_boundaries)?;
            out.set_item("endogenous_omission_boundaries", b.endogenous_omission_boundaries)?;
            out.set_item("endogenous_peak_drop_boundaries", b.endogenous_peak_drop_boundaries)?;
            out.set_item("endogenous_consecutive_omission_boundaries", b.endogenous_consecutive_omission_boundaries)?;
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
            out.set_item("subgoal_pulses_fired", b.subgoal_pulses_fired)?;
            out.set_item("subgoal_reward_total", b.subgoal_reward_total)?;
            Ok(out)
        }

        fn spikes(&self) -> Vec<(i32, i32)> {
            self.brain.lattice.snapshot_spikes()
        }

        /// Drive received by each motor of an action group on the last tick.
        fn last_motor_drive(&self, menu: usize) -> PyResult<Vec<f64>> {
            self.brain.check_menu(menu)?;
            Ok(self.brain.controllers[menu].iter().map(|&id| self.brain.lattice.last_drive(id)).collect())
        }

        /// Covert forward-model readout per action: predicted activation of each sensory relay.
        fn forward_prediction(&self, menu: usize) -> PyResult<Vec<Vec<((i32, i32), f64)>>> {
            self.brain.check_menu(menu)?;
            Ok(self.brain.controllers[menu].iter().map(|&motor| {
                self.brain.forward_prediction(motor).into_iter()
                    .map(|(relay, activation)| (self.brain.lattice.pos(relay), activation)).collect()
            }).collect())
        }

        /// Forward-model precision of each sensory relay's feature cell.
        fn forward_precision(&self) -> Vec<((i32, i32), f64)> {
            self.brain.forward_precision().into_iter()
                .map(|(relay, precision)| (self.brain.lattice.pos(relay), precision)).collect()
        }

        fn motors(&self, menu: usize) -> PyResult<Vec<(i32, i32)>> {
            self.brain.check_menu(menu)?;
            Ok(self.brain.controllers[menu].iter().map(|&id| self.brain.lattice.pos(id)).collect())
        }

        /// Copy neural state into plain Python values (read-only instrumentation).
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


    /// Scientific instrumentation and explicit research interventions (see `brain/research.py`).
    #[pymethods]
    impl Engine {
        fn r_positions(&self) -> Vec<(i32, i32)> {
            self.brain.lattice.nodes.iter().filter(|n| n.alive).map(|n| n.pos).collect()
        }

        fn r_node<'py>(&self, py: Python<'py>, pos: (i32, i32)) -> PyResult<Option<Bound<'py, PyDict>>> {
            match self.brain.lattice.id(pos) {
                Some(id) => Ok(Some(r::node_dict(py, &self.brain, id)?)),
                None => Ok(None),
            }
        }

        fn r_nodes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let out = PyDict::new(py);
            for (id, node) in self.brain.lattice.nodes.iter().enumerate() {
                if node.alive {
                    out.set_item(node.pos, r::node_dict(py, &self.brain, id)?)?;
                }
            }
            Ok(out)
        }

        fn r_link<'py>(&self, py: Python<'py>, source: (i32, i32), target: (i32, i32)) -> PyResult<Option<Bound<'py, PyDict>>> {
            let (Some(s), Some(t)) = (self.brain.lattice.id(source), self.brain.lattice.id(target)) else { return Ok(None) };
            match self.brain.lattice.nodes[s].link(t) {
                Some(link) => Ok(Some(r::link_dict(py, &self.brain, link)?)),
                None => Ok(None),
            }
        }

        fn r_spikes(&self) -> Vec<(i32, i32)> {
            self.brain.lattice.snapshot_spikes()
        }

        fn r_clock(&self) -> i64 {
            self.brain.lattice.context_clock
        }

        fn r_last_forward_reliability(&self) -> f64 {
            self.brain.last_forward_reliability
        }

        fn r_lattice<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            r::lattice_state(py, &self.brain)
        }

        fn r_reward<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
            r::reward_state(py, &self.brain)
        }

        fn r_prediction<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
            r::prediction_state(py, &self.brain)
        }

        fn r_brain<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            r::brain_state(py, &self.brain)
        }

        fn r_treatment<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
            r::treatment_state(py, &self.brain)
        }

        fn r_encode(&mut self, features: Vec<String>, menu: usize, grow: bool) -> PyResult<Vec<(i32, i32)>> {
            let ids = self.brain.encode(&features, menu, grow)?;
            Ok(ids.into_iter().map(|id| self.brain.lattice.pos(id)).collect())
        }

        fn r_motor_gate(&self) -> Vec<((i32, i32), f64)> {
            let currents = self.brain.research_motor_gate();
            currents.entries.iter().map(|&(id, v)| (self.brain.lattice.pos(id), v)).collect()
        }

        // ----- interventions -----

        #[pyo3(signature = (stimulus, learn=false, competition=Vec::new(), currents=Vec::new()))]
        fn r_tick(&mut self, stimulus: Vec<(i32, i32)>, learn: bool, competition: Vec<(i32, i32)>,
                  currents: Vec<((i32, i32), f64)>) -> PyResult<Vec<(i32, i32)>> {
            let stimulus: Vec<usize> = stimulus.into_iter().map(|p| r::id_of(&self.brain, p)).collect::<PyResult<_>>()?;
            let competition: Vec<usize> = competition.into_iter().map(|p| r::id_of(&self.brain, p)).collect::<PyResult<_>>()?;
            let currents = r::currents_from(&self.brain, currents)?;
            self.brain.lattice.tick(&stimulus, learn, &competition, &currents)?;
            Ok(self.brain.lattice.snapshot_spikes())
        }

        fn r_present(&mut self, menu: usize, positions: Vec<(i32, i32)>, learn: bool) -> PyResult<()> {
            let ids: Vec<usize> = positions.into_iter().map(|p| r::id_of(&self.brain, p)).collect::<PyResult<_>>()?;
            Ok(self.brain.controller_sense(menu, ids, learn)?)
        }

        fn r_reset_activity(&mut self) {
            self.brain.lattice.reset_activity();
        }

        fn r_reset_context(&mut self) {
            self.brain.lattice.reset_context();
        }

        fn r_ablate_temporal_anchors(&mut self) -> usize {
            let mut count = 0;
            for node in &mut self.brain.lattice.nodes {
                for link in &mut node.links {
                    if link.temporal_anchor.take().is_some() {
                        count += 1;
                    }
                }
            }
            count
        }

        fn r_reset_tags(&mut self) {
            self.brain.lattice.tag_generation += 1;
        }

        fn r_set_context_mode(&mut self, mode: &str) -> PyResult<()> {
            r::set_context_mode(&mut self.brain, mode)
        }

        fn r_set_continuous(&mut self, menu: usize, value: bool) -> PyResult<()> {
            self.brain.check_menu(menu)?;
            self.brain.continuous_override.insert(menu, value);
            Ok(())
        }

        fn r_set_node(&mut self, pos: (i32, i32), fields: &Bound<'_, PyDict>) -> PyResult<()> {
            let id = r::id_of(&self.brain, pos)?;
            r::set_node(&mut self.brain, id, fields)
        }

        fn r_set_link(&mut self, source: (i32, i32), target: (i32, i32), fields: &Bound<'_, PyDict>) -> PyResult<()> {
            let s = r::id_of(&self.brain, source)?;
            let t = r::id_of(&self.brain, target)?;
            let link = self.brain.lattice.nodes[s].link_mut(t).ok_or_else(|| PyKeyError::new_err(format!("{source:?}->{target:?}")))?;
            r::set_link(link, fields)
        }

        /// Add a contact with the cell's own `forge_link` rule, adding the neighbour if needed.
        #[pyo3(signature = (source, target, weight, plastic=true))]
        fn r_add_link(&mut self, source: (i32, i32), target: (i32, i32), weight: f64, plastic: bool) -> PyResult<()> {
            let s = r::id_of(&self.brain, source)?;
            let t = r::id_of(&self.brain, target)?;
            let node = &mut self.brain.lattice.nodes[s];
            if !node.neighbours.contains(&t) {
                node.neighbours.push(t);
            }
            Ok(node.forge_link(t, weight, plastic)?)
        }

        fn r_remove_link(&mut self, source: (i32, i32), target: (i32, i32)) -> PyResult<bool> {
            let s = r::id_of(&self.brain, source)?;
            let t = r::id_of(&self.brain, target)?;
            let node = &mut self.brain.lattice.nodes[s];
            let before = node.links.len();
            node.links.retain(|l| l.target != t);
            Ok(node.links.len() != before)
        }

        fn r_preallocate(&mut self, key: Vec<String>) -> PyResult<()> {
            Ok(self.brain.add_receptor(key)?)
        }

        fn r_gate_override(&mut self, keep: (i32, i32), release: (i32, i32), move_motor: (i32, i32),
                           report_motors: Vec<(i32, i32)>) -> PyResult<()> {
            r::gate_override(&mut self.brain, keep, release, move_motor, report_motors)
        }

        fn r_decision_state(&self) -> (Vec<u32>, usize) {
            self.brain.decision_state()
        }

        fn r_set_decision_state(&mut self, words: Vec<u32>, index: usize) -> PyResult<()> {
            Ok(self.brain.set_decision_state(&words, index)?)
        }

        #[pyo3(signature = (seed, spread, regulate, include_fixed=false, sleep_on_reset=true, track_paths=true))]
        fn r_install_treatment(&mut self, seed: i128, spread: f64, regulate: bool, include_fixed: bool,
                               sleep_on_reset: bool, track_paths: bool) -> PyResult<()> {
            r::install_treatment(&mut self.brain, seed, spread, regulate, include_fixed, sleep_on_reset, track_paths)
        }

        fn r_treatment_phase(&mut self, training: bool, regulate: bool) {
            self.brain.lattice.treatment_phase(training, regulate);
        }

        fn r_reward_credit(&mut self, trace: HashMap<((i32, i32), (i32, i32)), f64>, reward: f64, terminal: bool,
                           curiosity: bool) -> PyResult<bool> {
            let trace = r::eligibility_from(&self.brain, trace)?;
            Ok(self.brain.reward(&trace, reward, terminal, curiosity)?)
        }

        fn r_set_eligibility(&mut self, trace: Vec<(((i32, i32), (i32, i32)), f64)>) -> PyResult<()> {
            let mut next = crate::math::ordmap::OrdMap::new();
            for ((s, t), v) in trace {
                next.insert((r::id_of(&self.brain, s)?, r::id_of(&self.brain, t)?), v);
            }
            self.brain.eligibility = next;
            Ok(())
        }

        fn r_set_motor_bias(&mut self, motor: (i32, i32), value: f64) -> PyResult<()> {
            let id = r::id_of(&self.brain, motor)?;
            self.brain.motor_bias.insert(id, value);
            Ok(())
        }

        fn r_mark_dirty(&mut self, source: (i32, i32), target: (i32, i32)) -> PyResult<()> {
            let e = (r::id_of(&self.brain, source)?, r::id_of(&self.brain, target)?);
            self.brain.dirty_insert(e);
            Ok(())
        }

        /// Start (or stop and return) read-only per-tick propagation recording.
        fn r_record_ticks<'py>(&mut self, py: Python<'py>, enable: bool) -> PyResult<Option<Bound<'py, PyList>>> {
            if enable {
                self.brain.lattice.tick_log = Some(Vec::new());
                return Ok(None);
            }
            let rows = r::tick_log(py, &self.brain)?;
            self.brain.lattice.tick_log = None;
            Ok(Some(rows))
        }

        fn r_set_counters(&mut self, fields: &Bound<'_, PyDict>) -> PyResult<()> {
            for (key, value) in fields.iter() {
                let key: String = key.extract()?;
                match key.as_str() {
                    "decisions" => self.brain.decisions = value.extract()?,
                    _ => return Err(PyValueError::new_err(format!("counter {key:?} cannot be set"))),
                }
            }
            Ok(())
        }

        fn r_clear_dynamics(&mut self) {
            self.brain.lattice.clear_dynamics();
        }

        fn r_set_lattice(&mut self, fields: &Bound<'_, PyDict>) -> PyResult<()> {
            for (key, value) in fields.iter() {
                let key: String = key.extract()?;
                match key.as_str() {
                    "learning_ticks" => self.brain.lattice.learning_ticks = value.extract()?,
                    "spikes" => {
                        let positions: Vec<(i32, i32)> = value.extract()?;
                        let ids: Vec<usize> = positions.into_iter().map(|p| r::id_of(&self.brain, p)).collect::<PyResult<_>>()?;
                        self.brain.lattice.set_spikes(&ids);
                    }
                    "traces" => {
                        let traces: HashMap<(i32, i32), f64> = value.extract()?;
                        for (p, v) in traces {
                            let id = r::id_of(&self.brain, p)?;
                            self.brain.lattice.set_trace(id, v);
                        }
                    }
                    _ => return Err(PyValueError::new_err(format!("lattice field {key:?} cannot be set"))),
                }
            }
            Ok(())
        }

        fn r_encode_keys(&mut self, keys: Vec<Vec<String>>, menu: usize) -> PyResult<Vec<(i32, i32)>> {
            let ids = self.brain.encode_keys(&keys, menu, false)?;
            Ok(ids.into_iter().map(|id| self.brain.lattice.pos(id)).collect())
        }

        fn sense_keys(&mut self, keys: Vec<Vec<String>>, menu: usize, learn: bool) -> PyResult<()> {
            Ok(self.brain.sense_keys(&keys, menu, learn)?)
        }

        fn choose_keys(&mut self, keys: Vec<Vec<String>>, menu: usize, learn: bool) -> PyResult<Option<usize>> {
            self.brain.sense_keys(&keys, menu, learn)?;
            Ok(self.brain.motor_step(menu, learn)?)
        }
    }

    /// Draw from the engine's port of `random.Random`, to test its compatibility with CPython's generator.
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
