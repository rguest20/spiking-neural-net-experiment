//! Python bindings for scientific instrumentation and explicit research interventions.
//!
//! Read methods (`r_*` getters) copy state into plain Python values. Methods that
//! change state are research interventions for experiment harnesses and tests;
//! the ordinary environment interface never calls them.

use std::collections::HashMap;

use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::brain::Brain;
use crate::lattice::{ContextMode, Currents, GateOverride};
use crate::node::{ActionPrediction, Id, Node, Pos, Synapse, SynapticContext};
use crate::circuits::treatment::Treatment;

pub fn id_of(brain: &Brain, pos: Pos) -> PyResult<Id> {
    brain.lattice.id(pos).ok_or_else(|| PyKeyError::new_err(format!("{pos:?}")))
}

fn pos_of(brain: &Brain, id: Id) -> Pos {
    brain.lattice.nodes[id].pos
}

fn positions(brain: &Brain, ids: &[Id]) -> Vec<Pos> {
    ids.iter().map(|&id| pos_of(brain, id)).collect()
}

fn edge<'py>(py: Python<'py>, brain: &Brain, (s, t): (Id, Id)) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(py, [pos_of(brain, s), pos_of(brain, t)])
}

fn prediction_dict<'py>(py: Python<'py>, p: &ActionPrediction) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("intermediate_reward", p.intermediate_reward)?;
    d.set_item("terminal_reward", p.terminal_reward)?;
    d.set_item("curiosity_prediction", p.curiosity_prediction)?;
    d.set_item("fast_error", p.fast_error)?;
    d.set_item("slow_error", p.slow_error)?;
    d.set_item("curiosity_observations", p.curiosity_observations)?;
    d.set_item("activity_average", p.activity_average)?;
    Ok(d)
}

fn context_dict<'py>(py: Python<'py>, c: &SynapticContext) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("tag_tick", c.tag_tick)?;
    d.set_item("tag_generation", c.tag_generation)?;
    d.set_item("sample", c.sample)?;
    d.set_item("sample_generation", c.sample_generation)?;
    d.set_item("preference", c.preference)?;
    d.set_item("observations", c.observations)?;
    d.set_item("contradiction_evidence", c.contradiction_evidence)?;
    Ok(d)
}

pub fn link_dict<'py>(py: Python<'py>, brain: &Brain, link: &Synapse) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("kind", link.kind.name())?;
    d.set_item("plastic", link.plastic)?;
    d.set_item("weight", link.weight)?;
    d.set_item("labile", link.labile)?;
    d.set_item("stable", link.stable)?;
    if !link.stable_branches.is_empty() { d.set_item("stable_branches", &link.stable_branches)?; }
    d.set_item("fast", link.fast)?;
    d.set_item("failure_brake", link.failure_brake)?;
    d.set_item("contradictions", link.contradictions)?;
    d.set_item("temporal_gain", brain.lattice.temporal_gain(link))?;
    if let Some(anchor) = &link.temporal_anchor {
        let values: Vec<_> = anchor.iter().copied().collect();
        d.set_item("temporal_anchor", values)?;
    } else {
        d.set_item("temporal_anchor", py.None())?;
    }
    d.set_item("motor_inhibition", link.motor_inhibition)?;
    d.set_item("prediction", prediction_dict(py, &link.prediction)?)?;
    match &link.context {
        Some(c) => d.set_item("context", context_dict(py, c)?)?,
        None => d.set_item("context", py.None())?,
    }
    Ok(d)
}

pub fn node_dict<'py>(py: Python<'py>, brain: &Brain, id: Id) -> PyResult<Bound<'py, PyDict>> {
    let n: &Node = &brain.lattice.nodes[id];
    let d = PyDict::new(py);
    d.set_item("position", n.pos)?;
    d.set_item("kind", n.kind.name())?;
    d.set_item("inhibitory", n.inhibitory)?;
    d.set_item("fixed_infrastructure", n.fixed_infrastructure)?;
    d.set_item("threshold", n.threshold)?;
    d.set_item("potential", n.potential)?;
    d.set_item("refractory", n.refractory)?;
    d.set_item("refractory_ticks", n.refractory_ticks)?;
    d.set_item("adaptation", n.adaptation)?;
    d.set_item("adaptation_rate", n.adaptation_rate)?;
    d.set_item("adaptation_decay", n.adaptation_decay)?;
    d.set_item("membrane_retention", n.membrane_retention)?;
    d.set_item("potentiation_rate", n.potentiation_rate)?;
    d.set_item("synaptic_retention", n.synaptic_retention)?;
    d.set_item("action_recency", n.action_recency)?;
    d.set_item("neighbours", positions(brain, &n.neighbours))?;
    d.set_item("self_recurrence", n.self_recurrence.map(|id| pos_of(brain, id)))?;
    d.set_item("hits", n.hits)?;
    d.set_item("intermediate_reward", n.intermediate_reward)?;
    d.set_item("terminal_reward", n.terminal_reward)?;
    d.set_item("curiosity_prediction", n.curiosity_prediction)?;
    d.set_item("fast_error", n.fast_error)?;
    d.set_item("slow_error", n.slow_error)?;
    d.set_item("curiosity_observations", n.curiosity_observations)?;
    d.set_item("last_spike_tick", n.last_spike_tick)?;
    d.set_item("association_targets", positions(brain, &n.association_targets))?;
    d.set_item("association_dirty", positions(brain, &n.association_dirty))?;
    d.set_item("association_rate", n.association_rate)?;
    d.set_item("sequence_targets", positions(brain, &n.sequence_targets))?;
    d.set_item("replay_activity", n.replay_activity)?;
    d.set_item("replay_tick", n.replay_tick)?;
    d.set_item("hold_ticks", n.hold_ticks)?;
    d.set_item("remaining", n.remaining)?;
    d.set_item("context_activity", n.context_activity)?;
    d.set_item("context_tick", n.context_tick)?;
    d.set_item("context_generation", n.context_generation)?;
    let activity = PyDict::new(py);
    for &(t, v) in &n.target_activity {
        activity.set_item(pos_of(brain, t), v)?;
    }
    d.set_item("target_activity", activity)?;
    let links = PyDict::new(py);
    for link in &n.links {
        links.set_item(pos_of(brain, link.target), link_dict(py, brain, link)?)?;
    }
    d.set_item("links", links)?;
    Ok(d)
}

fn pos_list(value: &Bound<'_, PyAny>, brain: &Brain) -> PyResult<Vec<Id>> {
    let items: Vec<Pos> = value.extract()?;
    items.into_iter().map(|p| id_of(brain, p)).collect()
}

pub fn set_node(brain: &mut Brain, id: Id, fields: &Bound<'_, PyDict>) -> PyResult<()> {
    for (key, value) in fields.iter() {
        let key: String = key.extract()?;
        let ids = |b: &Brain| pos_list(&value, b);
        match key.as_str() {
            "neighbours" => {
                let v = ids(brain)?;
                brain.lattice.nodes[id].neighbours = v;
            }
            "association_targets" => {
                let v = ids(brain)?;
                brain.lattice.nodes[id].association_targets = v;
            }
            "sequence_targets" => {
                let v = ids(brain)?;
                brain.lattice.nodes[id].sequence_targets = v;
            }
            "association_dirty" => {
                let v = ids(brain)?;
                brain.lattice.nodes[id].association_dirty = v;
            }
            "self_recurrence" => {
                let p: Option<Pos> = value.extract()?;
                let v = match p {
                    Some(p) => Some(id_of(brain, p)?),
                    None => None,
                };
                brain.lattice.nodes[id].self_recurrence = v;
            }
            _ => {
                let n = &mut brain.lattice.nodes[id];
                match key.as_str() {
                    "threshold" => n.threshold = value.extract()?,
                    "potential" => n.potential = value.extract()?,
                    "refractory" => n.refractory = value.extract()?,
                    "refractory_ticks" => n.refractory_ticks = value.extract()?,
                    "adaptation" => n.adaptation = value.extract()?,
                    "adaptation_rate" => n.adaptation_rate = value.extract()?,
                    "membrane_retention" => n.membrane_retention = value.extract()?,
                    "action_recency" => n.action_recency = value.extract()?,
                    "hits" => n.hits = value.extract()?,
                    "intermediate_reward" => n.intermediate_reward = value.extract()?,
                    "terminal_reward" => n.terminal_reward = value.extract()?,
                    "remaining" => n.remaining = value.extract()?,
                    "hold_ticks" => n.hold_ticks = value.extract()?,
                    "last_spike_tick" => n.last_spike_tick = value.extract()?,
                    "replay_activity" => n.replay_activity = value.extract()?,
                    "replay_tick" => n.replay_tick = value.extract()?,
                    "potentiation_rate" => n.potentiation_rate = value.extract()?,
                    "synaptic_retention" => n.synaptic_retention = value.extract()?,
                    "adaptation_decay" => n.adaptation_decay = value.extract()?,
                    "curiosity_prediction" => n.curiosity_prediction = value.extract()?,
                    "curiosity_observations" => n.curiosity_observations = value.extract()?,
                    "fast_error" => n.fast_error = value.extract()?,
                    "slow_error" => n.slow_error = value.extract()?,
                    _ => return Err(PyValueError::new_err(format!("node field {key:?} cannot be set"))),
                }
            }
        }
    }
    Ok(())
}

pub fn set_link(link: &mut Synapse, fields: &Bound<'_, PyDict>) -> PyResult<()> {
    for (key, value) in fields.iter() {
        let key: String = key.extract()?;
        match key.as_str() {
            "weight" => link.weight = value.extract()?,
            "labile" => link.labile = value.extract()?,
            "stable" => link.stable = value.extract()?,
            "fast" => link.fast = value.extract()?,
            "contradictions" => link.contradictions = value.extract()?,
            "plastic" => link.plastic = value.extract()?,
            "motor_inhibition" => link.motor_inhibition = value.extract()?,
            "activity_average" => link.prediction.activity_average = value.extract()?,
            "terminal_reward" => link.prediction.terminal_reward = value.extract()?,
            "intermediate_reward" => link.prediction.intermediate_reward = value.extract()?,
            "refresh" => {
                if value.extract::<bool>()? {
                    link.refresh_weight();
                }
            }
            _ => return Err(PyValueError::new_err(format!("synapse field {key:?} cannot be set"))),
        }
    }
    Ok(())
}

pub fn currents_from(brain: &Brain, currents: Vec<(Pos, f64)>) -> PyResult<Currents> {
    let mut out = Currents::new();
    for (p, v) in currents {
        out.add(id_of(brain, p)?, v);
    }
    Ok(out)
}

pub fn lattice_state<'py>(py: Python<'py>, brain: &Brain) -> PyResult<Bound<'py, PyDict>> {
    let l = &brain.lattice;
    let d = PyDict::new(py);
    d.set_item("clock", l.context_clock)?;
    if let Some(context) = &l.temporal_context {
        let pattern: Vec<_> = context.pattern.iter().copied().collect();
        d.set_item("temporal_context_pattern", pattern)?;
    } else {
        d.set_item("temporal_context_pattern", py.None())?;
    }
    let mode = l.context_mode;
    let name = match (mode.on, mode.tags, mode.transmission, mode.plasticity) {
        (false, ..) => "off",
        (_, true, false, false) => "tags",
        (_, false, true, false) => "transmission",
        (_, false, false, true) => "plasticity",
        (_, false, true, true) => "combined",
        (_, true, true, false) => "tags-transmission",
        (_, true, false, true) => "tags-plasticity",
        _ => "full",
    };
    d.set_item("context_mode", name)?;
    d.set_item("context_generation", l.context_generation)?;
    d.set_item("tag_generation", l.tag_generation)?;
    d.set_item("learning_ticks", l.learning_ticks)?;
    d.set_item("intrinsic_updates", l.intrinsic_updates)?;
    d.set_item("association_consolidations", l.association_consolidations)?;
    d.set_item("intrinsic_learning", l.intrinsic_learning)?;
    let live: Vec<Id> = (0..l.nodes.len()).filter(|&i| l.nodes[i].alive).collect();
    let pending = PyList::empty(py);
    let traces = PyDict::new(py);
    let drive = PyDict::new(py);
    let last = PyDict::new(py);
    let reference = PyDict::new(py);
    let wake = PyDict::new(py);
    for &id in &live {
        let p = pos_of(brain, id);
        if l.nodes[id].has_pending_state() {
            pending.append(p)?;
        }
        if l.trace(id) != 0.0 {
            traces.set_item(p, l.trace(id))?;
        }
        if let Some(value) = l.driven(id) {
            drive.set_item(p, value)?;
        }
        if let Some(t) = l.last_spike[id] {
            last.set_item(p, t)?;
        }
        if let Some(r) = l.reference_thresholds[id] {
            reference.set_item(p, r)?;
        }
        if let Some((ticks, spikes)) = l.wake_counts(id) {
            wake.set_item(p, (ticks, spikes))?;
        }
    }
    d.set_item("pending", pending)?;
    d.set_item("eligibility", traces)?;
    d.set_item("last_drive", drive)?;
    d.set_item("last_spike_ticks", last)?;
    d.set_item("reference_thresholds", reference)?;
    d.set_item("wake_activity", wake)?;
    d.set_item("intrinsic_positions", live.iter().filter(|&&i| l.intrinsic_eligible[i]).map(|&i| pos_of(brain, i)).collect::<Vec<_>>())?;
    let mut motors: Vec<Id> = l.motors.iter().copied().collect();
    l.sort_by_pos(&mut motors);
    d.set_item("motors", positions(brain, &motors))?;
    d.set_item("memory_gate", positions(brain, &l.memory_gate))?;
    let gates = PyDict::new(py);
    for (&memory, &(keep, release)) in &l.local_memory_gates {
        gates.set_item(pos_of(brain, memory), (pos_of(brain, keep), pos_of(brain, release)))?;
    }
    d.set_item("local_memory_gates", gates)?;
    let dirty = PyList::empty(py);
    for &e in &l.reward_dirty {
        dirty.append(edge(py, brain, e)?)?;
    }
    d.set_item("reward_dirty", dirty)?;
    let dynamics = PyDict::new(py);
    for (&e, s) in &l.dynamics {
        dynamics.set_item(edge(py, brain, e)?, (s.facilitation_tau, s.recovery_tau, s.utilization, s.facilitation, s.resources, s.last_tick))?;
    }
    d.set_item("dynamics", dynamics)?;
    d.set_item("developing", l.developing)?;
    d.set_item("associative", l.associative)?;
    match &l.evidence {
        Some(e) => {
            let ev = PyDict::new(py);
            ev.set_item("tick", e.tick)?;
            ev.set_item("last_any", e.last_any)?;
            let inputs = PyDict::new(py);
            for (&p, &t) in &e.last_input {
                inputs.set_item(pos_of(brain, p), t)?;
            }
            ev.set_item("last_input", inputs)?;
            d.set_item("evidence", ev)?;
        }
        None => d.set_item("evidence", py.None())?,
    }
    Ok(d)
}

pub fn reward_state<'py>(py: Python<'py>, brain: &Brain) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(r) = brain.lattice.reward.as_ref() else { return Ok(None) };
    let d = PyDict::new(py);
    d.set_item("positive", pos_of(brain, r.positive))?;
    d.set_item("negative", pos_of(brain, r.negative))?;
    let mut sources: Vec<Id> = r.sources.iter().copied().collect();
    brain.lattice.sort_by_pos(&mut sources);
    d.set_item("sources", positions(brain, &sources))?;
    let mut consolidating: Vec<Id> = r.consolidating_sources.iter().copied().collect();
    brain.lattice.sort_by_pos(&mut consolidating);
    d.set_item("consolidating_sources", positions(brain, &consolidating))?;
    let elig = PyDict::new(py);
    for (e, (v, t)) in r.eligibility.iter() {
        elig.set_item(edge(py, brain, e)?, (v, t))?;
    }
    d.set_item("eligibility", elig)?;
    d.set_item("decay", r.decay)?;
    d.set_item("predicted_reward", r.predicted_reward())?;
    d.set_item("prediction", r.prediction_cells().to_vec())?;
    d.set_item("surprise_fast", r.surprise_fast)?;
    d.set_item("surprise_slow", r.surprise_slow)?;
    d.set_item("volatility", r.volatility())?;
    d.set_item("alarm", r.alarm)?;
    d.set_item("learning", r.learning)?;
    d.set_item("last_prediction_error", r.last_prediction_error)?;
    d.set_item("last_td_error", r.last_td_error)?;
    d.set_item("last_td_compared", r.last_compared)?;
    d.set_item("td_updates", r.td_updates)?;
    d.set_item("td_value", r.td_value)?;
    d.set_item("td_prediction", r.td_pred)?;
    d.set_item("feedback_count", r.feedback_count)?;
    d.set_item("reward_updates", r.reward_updates)?;
    d.set_item("context_releases", r.context_releases)?;
    d.set_item("context_release_blocks", r.context_release_blocks)?;
    d.set_item("stable_writes_paused", r.stable_writes_paused)?;
    d.set_item("global_competence", r.global_competence)?;
    d.set_item("paused_outcomes", r.paused_outcomes)?;
    d.set_item("critic_updates", r.critic_updates)?;
    d.set_item("last_shortfall", r.last_shortfall)?;
    if r.has_multiple_branches() {
        d.set_item("regime_belief", &r.regime_belief)?;
        d.set_item("branch_usage", &r.branch_usage)?;
        d.set_item("regime_recoveries", r.regime_recoveries)?;
    }
    let frustration = PyDict::new(py);
    for (&e, &(v, t)) in &r.frustration {
        frustration.set_item(edge(py, brain, e)?, (v, t))?;
    }
    d.set_item("frustration", frustration)?;
    let expectation = PyDict::new(py);
    for (&e, &v) in &r.action_expectation {
        expectation.set_item(edge(py, brain, e)?, v)?;
    }
    d.set_item("action_expectation", expectation)?;
    let stats = PyDict::new(py);
    for (&e, &v) in &r.outcome_stats {
        stats.set_item(edge(py, brain, e)?, v)?;
    }
    d.set_item("outcome_stats", stats)?;
    let fast = PyDict::new(py);
    for (e, t) in r.fast_links.iter() {
        fast.set_item(edge(py, brain, e)?, t)?;
    }
    d.set_item("fast_links", fast)?;
    Ok(Some(d))
}

pub fn prediction_state<'py>(py: Python<'py>, brain: &Brain) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(p) = brain.lattice.prediction.as_ref() else { return Ok(None) };
    let d = PyDict::new(py);
    d.set_item("nodes", positions(brain, &p.nodes))?;
    let features = PyDict::new(py);
    for &(relay, fast) in &p.feature_nodes {
        features.set_item(pos_of(brain, relay), pos_of(brain, fast))?;
    }
    d.set_item("feature_nodes", features)?;
    let motors = PyDict::new(py);
    for (&m, &n) in &p.motor_nodes {
        motors.set_item(pos_of(brain, m), pos_of(brain, n))?;
    }
    d.set_item("motor_nodes", motors)?;
    let traces = PyDict::new(py);
    for (&n, &(v, t)) in &p.pre_traces {
        traces.set_item(pos_of(brain, n), (v, t))?;
    }
    d.set_item("pre_traces", traces)?;
    d.set_item("quiet_ticks", p.quiet_ticks)?;
    d.set_item("replay_remaining", p.replay_remaining)?;
    d.set_item("replay_active", p.replay_active)?;
    d.set_item("next_replay_tick", p.next_replay_tick)?;
    d.set_item("replay_ticks", p.replay_ticks)?;
    d.set_item("replayed_edges", p.replayed_edges)?;
    d.set_item("cue_replay_bursts", p.cue_replay_bursts)?;
    d.set_item("cue_replay_reactivated_contacts", p.cue_replay_reactivated_contacts)?;
    d.set_item("cue_replay_trigger_checks", p.cue_replay_trigger_checks)?;
    d.set_item("cue_replay_familiar_checks", p.cue_replay_familiar_checks)?;
    d.set_item("cue_replay_signal_checks", p.cue_replay_signal_checks)?;
    d.set_item("temporal_updates", p.temporal_updates)?;
    match &p.forward {
        Some(model) => {
            let forward = PyDict::new(py);
            forward.set_item("rate", model.rate)?;
            forward.set_item("updates", model.updates)?;
            forward.set_item("conjunctions", model.conjunctive.len())?;
            forward.set_item("synapses", model.conjunctive.values().chain(model.marginal.values())
                .map(|w| w.len()).sum::<usize>())?;
            forward.set_item("current_features", positions(brain, &model.current_features))?;
            forward.set_item("pending_efference", model.prev_efference.map(|id| pos_of(brain, id)))?;
            d.set_item("forward_model", forward)?;
        }
        None => d.set_item("forward_model", py.None())?,
    }
    Ok(Some(d))
}

fn growth_dict<'py>(py: Python<'py>, brain: &Brain, g: &crate::circuits::conjunctions::ConjunctionGrowth) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let grown = PyDict::new(py);
    for ((a, b), cell) in g.grown.iter() {
        grown.set_item((pos_of(brain, a), pos_of(brain, b)), pos_of(brain, cell))?;
    }
    d.set_item("grown", grown)?;
    let pairs = PyDict::new(py);
    for (&(a, b), s) in &g.pairs {
        pairs.set_item((pos_of(brain, a), pos_of(brain, b)), (s.error, s.count))?;
    }
    d.set_item("pairs", pairs)?;
    Ok(d)
}

pub fn brain_state<'py>(py: Python<'py>, brain: &Brain) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let receptors = PyDict::new(py);
    for ((menu, key), &r) in &brain.receptors {
        receptors.set_item((*menu, PyTuple::new(py, key)?), pos_of(brain, r))?;
    }
    d.set_item("receptors", receptors)?;
    let shared = PyList::empty(py);
    for (key, r) in &brain.shared_receptors {
        shared.append((PyTuple::new(py, key)?, pos_of(brain, *r)))?;
    }
    d.set_item("shared_receptors", shared)?;
    let copies = PyDict::new(py);
    for (&r, c) in &brain.receptor_copies {
        copies.set_item(pos_of(brain, r), positions(brain, c))?;
    }
    d.set_item("receptor_copies", copies)?;
    let motors: Vec<Vec<Pos>> = brain.controllers.iter().map(|c| positions(brain, c)).collect();
    d.set_item("motors", motors)?;
    d.set_item("conflict_cells", positions(brain, &brain.conflict_cells))?;
    let elig = PyDict::new(py);
    for (e, v) in brain.eligibility.iter() {
        elig.set_item(edge(py, brain, e)?, v)?;
    }
    d.set_item("eligibility", elig)?;
    let bias = PyDict::new(py);
    let mut motor_ids: Vec<Id> = brain.motor_bias.keys().copied().collect();
    brain.lattice.sort_by_pos(&mut motor_ids);
    for id in motor_ids {
        bias.set_item(pos_of(brain, id), brain.motor_bias[&id])?;
    }
    d.set_item("motor_bias", bias)?;
    let dirty = PyList::empty(py);
    for &e in &brain.dirty {
        dirty.append(edge(py, brain, e)?)?;
    }
    d.set_item("dirty", dirty)?;
    d.set_item("association_relays", positions(brain, &brain.association_relays))?;
    d.set_item("interneurons", positions(brain, &brain.interneurons))?;
    d.set_item("memory_cells", positions(brain, &brain.memory_cells))?;
    d.set_item("conjunction_cells", positions(brain, &brain.conjunction_cells))?;
    d.set_item("last_decision_sources", positions(brain, &brain.last_decision_sources))?;
    let edges = PyList::empty(py);
    for &e in &brain.decision_edges {
        edges.append(edge(py, brain, e)?)?;
    }
    d.set_item("decision_edges", edges)?;
    let drive = PyDict::new(py);
    for (s, v) in brain.decision_drive.iter() {
        drive.set_item(pos_of(brain, s), v)?;
    }
    d.set_item("decision_drive", drive)?;
    let exposures = PyDict::new(py);
    for (&s, &v) in &brain.exposures {
        exposures.set_item(pos_of(brain, s), v)?;
    }
    d.set_item("exposures", exposures)?;
    d.set_item("pending_subgoal_reward", brain.pending_subgoal_reward)?;
    d.set_item("endogenous_boundaries", brain.endogenous_boundaries)?;
    d.set_item("endogenous_omission_boundaries", brain.endogenous_omission_boundaries)?;
    d.set_item("endogenous_peak_drop_boundaries", brain.endogenous_peak_drop_boundaries)?;
    d.set_item("endogenous_consecutive_omission_boundaries", brain.endogenous_consecutive_omission_boundaries)?;
    d.set_item("subgoal_pulses_fired", brain.subgoal_pulses_fired)?;
    d.set_item("subgoal_reward_total", brain.subgoal_reward_total)?;
    match &brain.conjunction_growth {
        Some(g) => d.set_item("conjunction_growth", growth_dict(py, brain, g)?)?,
        None => d.set_item("conjunction_growth", py.None())?,
    }
    match &brain.frustration_growth {
        Some(g) => d.set_item("frustration_growth", growth_dict(py, brain, g)?)?,
        None => d.set_item("frustration_growth", py.None())?,
    }
    let readout = PyDict::new(py);
    for (s, f) in brain.readout_sources() {
        readout.set_item(pos_of(brain, s), f)?;
    }
    d.set_item("readout_sources", readout)?;
    d.set_item("exploration_scale", brain.exploration_scale())?;
    d.set_item("last_failure_shortfall", brain.last_failure_shortfall)?;
    d.set_item("last_sensory_stall", brain.last_sensory_stall)?;
    d.set_item("last_sensory_overlap", brain.last_sensory_overlap)?;
    d.set_item("last_vte", brain.last_vte.clone())?;
    d.set_item("last_vte_sweeps", brain.last_vte_sweeps.clone())?;
    d.set_item("last_arbiter_active", brain.last_arbiter_active)?;
    d.set_item("last_arbiter_alpha", brain.last_arbiter_alpha)?;
    d.set_item("last_forward_reliability", brain.last_forward_reliability)?;
    d.set_item("last_habit_uncertainty", brain.last_habit_uncertainty)?;
    d.set_item("last_conflict_drive", brain.last_conflict_drive)?;
    d.set_item("last_arbiter_drives", brain.last_arbiter_drives.clone())?;
    let brakes = PyList::empty(py);
    if let Some(reward) = &brain.lattice.reward {
        for ((source, motor), _) in reward.braked_links.iter() {
            if let Some(link) = brain.lattice.nodes[source].link(motor) {
                brakes.append((pos_of(brain, source), pos_of(brain, motor), link.failure_brake))?;
            }
        }
    }
    d.set_item("braked_links", brakes)?;
    let continuous: Vec<bool> = (0..brain.controllers.len())
        .map(|m| brain.continuous_override.get(&m).copied().unwrap_or(brain.recurrent_context || brain.associative))
        .collect();
    d.set_item("continuous", continuous)?;
    Ok(d)
}

pub fn treatment_state<'py>(py: Python<'py>, brain: &Brain) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(t) = brain.lattice.treatment.as_ref() else { return Ok(None) };
    let d = PyDict::new(py);
    let original = PyList::empty(py);
    for (id, value) in t.original.iter() {
        let n = &brain.lattice.nodes[id];
        original.append((
            n.pos, value, t.initial.get(&id).copied().unwrap_or(value), n.threshold, n.fixed_infrastructure,
            brain.lattice.intrinsic_eligible[id], t.spike_counts.get(&id).copied().unwrap_or(0),
            t.blank_spikes.get(&id).copied().unwrap_or(0),
        ))?;
    }
    d.set_item("neurons", original)?;
    let work = PyDict::new(py);
    for &(k, v) in &t.work {
        work.set_item(k, v)?;
    }
    d.set_item("work", work)?;
    d.set_item("active_nodes", t.spike_counts.len())?;
    d.set_item("active_synapses", if t.track_paths { Some(t.propagated.len()) } else { None })?;
    d.set_item("window", t.window)?;
    d.set_item("training", t.training)?;
    d.set_item("sleep_seconds", t.sleep_seconds)?;
    Ok(Some(d))
}

pub fn install_treatment(brain: &mut Brain, seed: i128, spread: f64, regulate: bool, include_fixed: bool,
                         sleep_on_reset: bool, track_paths: bool) -> PyResult<()> {
    let treatment = Treatment::new(seed, spread, sleep_on_reset, track_paths);
    Ok(brain.lattice.install_treatment(treatment, regulate, include_fixed)?)
}

pub fn gate_override(brain: &mut Brain, keep: Pos, release: Pos, move_motor: Pos, report: Vec<Pos>) -> PyResult<()> {
    let rule = GateOverride {
        keep: id_of(brain, keep)?,
        release: id_of(brain, release)?,
        move_motor: id_of(brain, move_motor)?,
        report_motors: report.into_iter().map(|p| id_of(brain, p)).collect::<PyResult<_>>()?,
    };
    brain.lattice.gate_override = Some(rule);
    Ok(())
}

pub fn set_context_mode(brain: &mut Brain, mode: &str) -> PyResult<()> {
    brain.lattice.context_mode = ContextMode::parse(mode)?;
    Ok(())
}

pub fn eligibility_from(brain: &Brain, trace: HashMap<(Pos, Pos), f64>) -> PyResult<Vec<((Id, Id), f64)>> {
    trace.into_iter().map(|((s, t), v)| Ok(((id_of(brain, s)?, id_of(brain, t)?), v))).collect()
}

pub fn tick_log<'py>(py: Python<'py>, brain: &Brain) -> PyResult<Bound<'py, PyList>> {
    let rows = PyList::empty(py);
    for record in brain.lattice.tick_log.iter().flatten() {
        let row = PyDict::new(py);
        row.set_item("tick", record.clock)?;
        row.set_item("previous", positions(brain, &record.previous))?;
        row.set_item("fired", positions(brain, &record.fired))?;
        let incoming = PyList::empty(py);
        for &(s, t, w, e) in &record.incoming {
            incoming.append((pos_of(brain, s), pos_of(brain, t), w, e))?;
        }
        row.set_item("incoming", incoming)?;
        let cells = PyList::empty(py);
        for (c, &drive) in record.cells.iter().zip(&record.drive) {
            cells.append((pos_of(brain, c.0), c.1, c.2, c.3, c.4, c.5, c.6, drive))?;
        }
        row.set_item("cells", cells)?;
        rows.append(row)?;
    }
    Ok(rows)
}
