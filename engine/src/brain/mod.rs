//! Brain orchestration: sensory channel growth, motor competition, reward credit,
//! sleep and explicit research interventions (`CooperativeBrain` + `SpikingBrain`).

use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::circuits::conjunctions::ConjunctionGrowth;
use crate::lattice::{ContextMode, Currents, DevelopingOptions, Edge, Lattice};
use crate::node::{err, EngineError, Evidence, Id, Kind, Node, Pos, Result, Synapse, LABILE_LIMIT};
use crate::math::ordmap::OrdMap;
use crate::math::pymath::{isclose, pmax, pmin, ppow, psum};
use crate::neuromodulation::reward::{RewardOptions, RewardSystem};
use crate::math::rng::PyRandom;

mod config;
mod credit;
mod lifecycle;
mod lookahead;
mod motor;
mod sensory;

pub use config::Config;
pub use lookahead::VtePrediction;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum StateKey {
    Relay(Id),
    Contact(Id, Id),
}

#[derive(Clone, Copy, Default)]
struct OutcomeState {
    intermediate_reward: f64,
    terminal_reward: f64,
    curiosity_prediction: f64,
    fast_error: f64,
    slow_error: f64,
    curiosity_observations: i64,
}

pub struct SleepReport {
    pub retired_channels: usize,
    pub retired_nodes: usize,
    pub remaining_nodes: usize,
}

#[derive(Clone)]
pub struct Brain {
    pub lattice: Lattice,
    pub rng: PyRandom,
    pub initialization: PyRandom,
    pub association_rng: PyRandom,
    pub controllers: Vec<Vec<Id>>,
    pub conflict_cells: Vec<Id>,
    pub receptors: HashMap<(usize, Vec<String>), Id>,
    pub shared_receptors: Vec<(Vec<String>, Id)>,
    pub shared_index: HashMap<Vec<String>, Id>,
    pub receptor_copies: HashMap<Id, Vec<Id>>,
    pub next_receptor_column: i32,
    pub motor_bias: HashMap<Id, f64>,
    pub eligibility: OrdMap<Edge, f64>,
    pub dirty: HashSet<Edge>,
    // CooperativeBrain modes
    pub action_credit: bool,
    pub broad_exploration: bool,
    pub action_recency: bool,
    pub action_recency_gain: f64,
    pub action_recency_decay: f64,
    pub terminal_homeostasis: bool,
    pub local_homeostasis: bool,
    pub leaky_homeostasis: bool,
    pub homeostatic: bool,
    pub reward_homeostasis: bool,
    pub covariance: bool,
    pub value_plasticity: bool,
    pub habituation: bool,
    pub prediction_error: bool,
    pub accumulation: bool,
    pub precision_aversive: bool,
    pub aversive: bool,
    pub symmetric: bool,
    pub competitive: bool,
    pub curiosity: String,
    // SpikingBrain options
    pub relay_copies: usize,
    pub recurrent_context: bool,
    pub associative: bool,
    pub systems: Vec<String>,
    pub reward_system: bool,
    pub readout_decay: Option<f64>,
    pub failed_action_brake: f64,
    pub failed_action_decay: f64,
    pub failed_action_clear_on_reward: bool,
    pub ignore_terminal_flag: bool,
    pub endogenous_omission_threshold: f64,
    pub endogenous_peak_drop_threshold: f64,
    pub endogenous_consecutive_omissions: u32,
    pub endogenous_omissions_require_same_action: bool,
    pub endogenous_event_peak_value: f64,
    pub endogenous_consecutive_omission_streak: u32,
    pub reward_arrived_since_bootstrap: bool,
    pub endogenous_boundaries: u64,
    pub endogenous_omission_boundaries: u64,
    pub endogenous_peak_drop_boundaries: u64,
    pub endogenous_consecutive_omission_boundaries: u64,
    pub cue_triggered_replay: bool,
    pub cue_replay_ticks: usize,
    pub cue_replay_cooldown: i64,
    pub cue_replay_stabilization: f64,
    pub last_conflict_spiked: bool,
    pub last_decision_learning: bool,
    pub failure_jitter_gain: f64,
    pub last_chosen_motor: Option<Id>,
    // Outcome and TD credit can arrive after the next observation.
    last_outcome_motor: Option<Id>,
    pub(super) prev_omission_motor: Option<Id>,
    previous_receptors: Vec<Id>,
    current_receptors: Vec<Id>,
    pub last_sensory_stall: bool,
    /// True after feedback or a lifecycle boundary, false while an action has no outcome yet.
    pub feedback_since_last_action: bool,
    pub last_sensory_overlap: Option<f64>,
    pub last_failure_shortfall: f64,
    pub vte_lookahead: bool,
    pub spiking_vte: bool,
    pub vte_max_depth: usize,
    pub vte_rollout_depth: usize,
    pub vte_value_gain: f64,
    pub vte_change_gain: f64,
    pub vte_habit_attenuation: f64,
    pub vte_stall_uncertainty: bool,
    pub tonic_motor_drive: bool,
    /// Whether the referee arbitrated the last decision (alpha > 0).
    pub last_arbiter_active: bool,
    /// Referee diagnostics of the last decision: arbitration weight, forward reliability,
    /// habit uncertainty and, per motor, the readout drive before and after arbitration.
    pub last_arbiter_alpha: f64,
    pub last_forward_reliability: f64,
    pub last_habit_uncertainty: f64,
    pub last_conflict_drive: f64,
    pub last_arbiter_drives: Vec<(f64, f64)>,
    /// Per-motor (predicted value, predicted change, drive bias) of the last covert rollout.
    pub last_vte: Vec<(f64, f64, f64)>,
    /// Per-motor (attempted depth, peak-value depth, final precision, stop reason).
    pub last_vte_sweeps: Vec<(usize, usize, f64, String)>,
    pub subgoal_dopamine_gain: f64,
    /// Actor-only subgoal pulse computed on the last observation, consumed by the next bootstrap.
    pub pending_subgoal_reward: f64,
    /// Subgoal pulses that entered a TD comparison, and their summed size.
    pub subgoal_pulses_fired: i64,
    pub subgoal_reward_total: f64,
    pub inhibitory_readout: bool,
    pub bias_credit: bool,
    pub surprise_exploration: f64,
    pub surprise_volatility: bool,
    pub sensory_memory: i64,
    pub memory_action_reset: bool,
    pub memory_release_local: bool,
    pub memory_keep_refresh: bool,
    pub reward_td: bool,
    pub novelty_gain: f64,
    pub novelty_value: bool,
    pub frustration_gain: f64,
    pub frustration_mode: String,
    pub conjunction_growth: Option<ConjunctionGrowth>,
    pub frustration_growth: Option<ConjunctionGrowth>,
    pub decision_edges: Vec<Edge>,
    pub decision_drive: OrdMap<Id, f64>,
    pub exposures: HashMap<Id, i64>,
    pub association_relays: Vec<Id>,
    pub interneurons: Vec<Id>,
    pub memory_cells: Vec<Id>,
    pub conjunction_cells: Vec<Id>,
    pub last_decision_sources: Vec<Id>,
    /// Research control: per-action-group override of continuous sensing.
    pub continuous_override: HashMap<usize, bool>,
    // Counters and last-decision diagnostics
    pub decisions: i64,
    pub sleeps: i64,
    pub consolidations: i64,
    pub reward_updates: i64,
    pub curiosity_total: f64,
    pub curiosity_outcomes: i64,
    pub last_tied: bool,
    pub last_quiet: bool,
    pub last_exploratory: bool,
    pub expectation: f64,
}

const INITIAL_JITTER: [f64; 3] = [-0.002, 0.0, 0.002];

impl Brain {
    pub fn new(config: Config) -> Result<Self> {
        config.validate()?;
        let plasticity = config.plasticity.as_str();
        let exploration = config.exploration.as_str();
        let combined = matches!(
            plasticity,
            "combined" | "aversive" | "competitive" | "aversive-competitive" | "symmetric" | "covariance" | "value" | "precision-aversive"
        );
        let covariance = plasticity == "covariance";
        let value_plasticity = plasticity == "value";
        let action_credit = config.credit == "action";
        let terminal_homeostasis = matches!(exploration, "terminal-homeostatic" | "reward-homeostatic");
        let local_homeostasis = exploration == "local-homeostatic";
        let leaky_homeostasis = exploration == "leaky-homeostatic" || local_homeostasis;
        let precision_aversive = plasticity == "precision-aversive";
        let seed = config.seed;
        let system_seed = seed ^ 0x5E175;
        let reward_system = config.systems.iter().any(|s| s == "reward");
        let associative = config.associative;

        let context_mode = ContextMode::parse(&config.context_mode)?;
        let mut lattice = Lattice::new(context_mode, associative);
        if config.temporal_context {
            lattice.temporal_context = Some(Default::default());
        }
        if !config.systems.is_empty() {
            let reward = if reward_system {
                let mut reward = RewardSystem::new(RewardOptions {
                    decay: 0.99,
                    critic_decay: 0.9,
                    pairing_decay: config.reward_pairing_decay,
                    tag_capture: config.reward_tag_capture,
                    reconsolidate: config.reward_reconsolidation,
                    dendritic_branches: config.dendritic_branches,
                    dendritic_competence_threshold: config.dendritic_competence_threshold,
                    dendritic_require_volatility: config.dendritic_require_volatility,
                    synaptic_inertia: config.synaptic_inertia,
                    competence_gated_inertia: config.competence_gated_inertia,
                    synaptic_asymmetry: config.synaptic_asymmetry,
                    synaptic_soft_bounds: config.synaptic_soft_bounds,
                    synaptic_error_release: config.synaptic_error_release,
                    uncertainty_pause: config.uncertainty_pause,
                    event_uncertainty: config.event_uncertainty,
                    context_gated_plasticity: config.context_gated_plasticity,
                    context_protected_contradiction: config.context_protected_contradiction,
                    alarm_gain: config.reward_alarm_gain,
                    fast_gain: config.reward_fast_gain,
                    fast_volatility: config.reward_fast_volatility,
                    attention: config.reward_attention,
                    fast_consolidation: config.conjunction_fast_consolidation,
                    td: config.reward_td,
                    td_discount: config.td_discount,
                    frustration_gain: config.frustration_gain,
                    frustration_decay: config.frustration_decay,
                    frustration_suppression: config.frustration_mode == "suppress",
                });
                if config.failed_action_brake > 0.0 {
                    reward.failure_fast_decay = Some(config.failed_action_decay);
                }
                Some(reward)
            } else {
                None
            };
            lattice.make_developing(
                DevelopingOptions {
                    systems: config.systems.clone(),
                    seed: system_seed,
                    learned_memory_release: config.learned_memory_release && config.memory_release_scope == "global",
                    gumbel_gate_noise: config.local_gate_noise == "gumbel",
                },
                reward,
            )?;
            if config.vte_lookahead {
                if let Some(prediction) = lattice.prediction.as_mut() {
                    prediction.enable_forward_model(config.forward_model_rate);
                    if config.spiking_vte {
                        prediction.enable_spiking_vte();
                    }
                }
            }
        }
        if config.predictive_associations && associative {
            lattice.evidence = Some(Evidence::new());
        }

        let frustration_growth = if config.frustration_gain != 0.0 && config.frustration_mode != "suppress" {
            Some(ConjunctionGrowth::new(0.025))
        } else {
            None
        };
        let mut brain = Brain {
            lattice,
            rng: PyRandom::new(seed),
            initialization: PyRandom::new(seed ^ 0x5A17),
            association_rng: PyRandom::new(seed ^ 0xA550C),
            controllers: Vec::new(),
            conflict_cells: Vec::new(),
            receptors: HashMap::new(),
            shared_receptors: Vec::new(),
            shared_index: HashMap::new(),
            receptor_copies: HashMap::new(),
            next_receptor_column: 0,
            motor_bias: HashMap::new(),
            eligibility: OrdMap::new(),
            dirty: HashSet::new(),
            action_credit,
            broad_exploration: exploration == "broad",
            action_recency: exploration == "action-recency",
            action_recency_gain: config.action_recency_gain,
            action_recency_decay: config.action_recency_decay,
            terminal_homeostasis,
            local_homeostasis,
            leaky_homeostasis,
            homeostatic: exploration == "homeostatic" || terminal_homeostasis || leaky_homeostasis,
            reward_homeostasis: exploration == "reward-homeostatic",
            covariance,
            value_plasticity,
            habituation: (plasticity == "habituation" || combined) && !(covariance || value_plasticity),
            prediction_error: plasticity == "prediction-error" || combined || action_credit,
            accumulation: plasticity == "accumulation" || combined,
            precision_aversive,
            aversive: matches!(plasticity, "aversive" | "aversive-competitive" | "symmetric") || precision_aversive,
            symmetric: plasticity == "symmetric",
            competitive: matches!(plasticity, "competitive" | "aversive-competitive"),
            curiosity: config.curiosity.clone(),
            relay_copies: config.relay_copies,
            recurrent_context: config.recurrent_context,
            associative,
            systems: config.systems.clone(),
            reward_system,
            readout_decay: config.readout_decay,
            failed_action_brake: config.failed_action_brake,
            failed_action_decay: config.failed_action_decay,
            failed_action_clear_on_reward: config.failed_action_clear_on_reward,
            ignore_terminal_flag: config.ignore_terminal_flag,
            endogenous_omission_threshold: config.endogenous_omission_threshold,
            endogenous_peak_drop_threshold: config.endogenous_peak_drop_threshold,
            endogenous_consecutive_omissions: config.endogenous_consecutive_omissions,
            endogenous_omissions_require_same_action: config.endogenous_omissions_require_same_action,
            endogenous_event_peak_value: 0.0,
            endogenous_consecutive_omission_streak: 0,
            reward_arrived_since_bootstrap: false,
            endogenous_boundaries: 0,
            endogenous_omission_boundaries: 0,
            endogenous_peak_drop_boundaries: 0,
            endogenous_consecutive_omission_boundaries: 0,
            cue_triggered_replay: config.cue_triggered_replay,
            cue_replay_ticks: config.cue_replay_ticks,
            cue_replay_cooldown: config.cue_replay_cooldown,
            cue_replay_stabilization: config.cue_replay_stabilization,
            last_conflict_spiked: false,
            last_decision_learning: false,
            failure_jitter_gain: config.failure_jitter_gain,
            last_chosen_motor: None,
            last_outcome_motor: None,
            prev_omission_motor: None,
            previous_receptors: Vec::new(),
            current_receptors: Vec::new(),
            last_sensory_stall: false,
            feedback_since_last_action: true,
            last_sensory_overlap: None,
            last_failure_shortfall: 0.0,
            vte_lookahead: config.vte_lookahead,
            spiking_vte: config.spiking_vte,
            vte_max_depth: config.vte_max_depth,
            vte_rollout_depth: config.vte_rollout_depth,
            vte_value_gain: config.vte_value_gain,
            vte_change_gain: config.vte_change_gain,
            vte_habit_attenuation: config.vte_habit_attenuation,
            vte_stall_uncertainty: config.vte_stall_uncertainty,
            tonic_motor_drive: config.tonic_motor_drive,
            last_arbiter_active: false,
            last_arbiter_alpha: 0.0,
            last_forward_reliability: 0.0,
            last_habit_uncertainty: 0.0,
            last_conflict_drive: 0.0,
            last_arbiter_drives: Vec::new(),
            last_vte: Vec::new(),
            last_vte_sweeps: Vec::new(),
            subgoal_dopamine_gain: config.subgoal_dopamine_gain,
            pending_subgoal_reward: 0.0,
            subgoal_pulses_fired: 0,
            subgoal_reward_total: 0.0,
            inhibitory_readout: config.inhibitory_readout,
            bias_credit: config.bias_credit,
            surprise_exploration: config.surprise_exploration,
            surprise_volatility: config.surprise_mode == "volatility",
            sensory_memory: config.sensory_memory,
            memory_action_reset: config.memory_action_reset,
            memory_release_local: config.memory_release_scope == "local",
            memory_keep_refresh: config.memory_keep_refresh,
            reward_td: config.reward_td,
            novelty_gain: config.novelty_gain,
            novelty_value: config.novelty_value,
            frustration_gain: config.frustration_gain,
            frustration_mode: config.frustration_mode.clone(),
            conjunction_growth: if config.conjunctions { Some(ConjunctionGrowth::new(0.5)) } else { None },
            frustration_growth,
            decision_edges: Vec::new(),
            decision_drive: OrdMap::new(),
            exposures: HashMap::new(),
            association_relays: Vec::new(),
            interneurons: Vec::new(),
            memory_cells: Vec::new(),
            conjunction_cells: Vec::new(),
            last_decision_sources: Vec::new(),
            continuous_override: HashMap::new(),
            decisions: 0,
            sleeps: 0,
            consolidations: 0,
            reward_updates: 0,
            curiosity_total: 0.0,
            curiosity_outcomes: 0,
            last_tied: false,
            last_quiet: false,
            last_exploratory: false,
            expectation: 0.0,
        };
        for (row, &size) in config.menus.iter().enumerate() {
            let mut motors = Vec::new();
            for index in 0..size {
                let mut node = Node::new(((row + 1) as i32, index as i32), Kind::Plain, vec![]);
                node.threshold = 0.02;
                node.fixed_infrastructure = true;
                let id = brain.lattice.add_node(node)?;
                brain.motor_bias.insert(id, 0.0);
                motors.push(id);
            }
            brain.controllers.push(motors);
            brain.allocate_conflict_cell(row)?;
        }
        brain.add_receptor(Vec::new())?;
        if brain.lattice.developing {
            for menu in 0..brain.controllers.len() {
                for motor in brain.controllers[menu].clone() {
                    brain.lattice.register_motor(motor)?;
                }
            }
        }
        Ok(brain)
    }

    fn continuous(&self) -> bool {
        self.recurrent_context || self.associative
    }

    fn all_motors(&self) -> Vec<Id> {
        self.controllers.iter().flatten().copied().collect()
    }

    pub fn dirty_insert(&mut self, edge: Edge) {
        if self.lattice.developing {
            self.lattice.reward_dirty.insert(edge);
        } else {
            self.dirty.insert(edge);
        }
    }

    fn take_dirty(&mut self) -> Vec<Edge> {
        if self.lattice.developing {
            self.lattice.reward_dirty.drain().collect()
        } else {
            self.dirty.drain().collect()
        }
    }
}
