//! Construction options: TOML (de)serialization, neutral defaults and validation.

use super::*;

/// Fully resolved and validated construction options.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    #[serde(with = "toml_seed")]
    pub seed: i128,
    pub menus: Vec<usize>,
    pub plasticity: String,
    pub curiosity: String,
    pub credit: String,
    pub exploration: String,
    pub context_mode: String,
    pub action_recency_gain: f64,
    pub action_recency_decay: f64,
    pub relay_copies: usize,
    pub recurrent_context: bool,
    pub associative: bool,
    pub systems: Vec<String>,
    #[serde(with = "toml_pairing_decay")]
    pub reward_pairing_decay: Option<f64>,
    pub reward_tag_capture: f64,
    pub reward_reconsolidation: bool,
    /// Number of stable dendritic compartments used by reward-plastic synapses (1 keeps legacy behavior).
    pub dendritic_branches: usize,
    /// Minimum global competence required to recruit a new regime during learning.
    pub dendritic_competence_threshold: f64,
    /// Gate learning-time regime switches on sustained surprise (fast minus slow) rather than isolated errors.
    pub dendritic_require_volatility: bool,
    pub synaptic_inertia: f64,
    pub competence_gated_inertia: bool,
    pub synaptic_asymmetry: bool,
    pub synaptic_soft_bounds: bool,
    pub synaptic_error_release: bool,
    pub temporal_context: bool,
    pub uncertainty_pause: bool,
    pub context_gated_plasticity: bool,
    pub context_protected_contradiction: bool,
    pub failed_action_brake: f64,
    pub failed_action_decay: f64,
    /// Clear transient failure brakes on positive reward or terminal feedback (opt-in).
    pub failed_action_clear_on_reward: bool,
    /// Infer event boundaries from brain state while ignoring external terminal flags.
    pub ignore_terminal_flag: bool,
    /// Close an event when an expected positive outcome is omitted; zero disables it.
    pub endogenous_omission_threshold: f64,
    /// Close an event on a non-positive outcome after its TD value peaked above this level; zero disables it.
    pub endogenous_peak_drop_threshold: f64,
    /// Close an event after this many consecutive non-positive outcomes; zero disables it.
    pub endogenous_consecutive_omissions: u32,
    /// Require repeated non-positive feedback to follow the same motor action before closing an event.
    pub endogenous_omissions_require_same_action: bool,
    pub cue_triggered_replay: bool,
    pub cue_replay_ticks: usize,
    pub cue_replay_cooldown: i64,
    pub cue_replay_stabilization: f64,
    pub failure_jitter_gain: f64,
    pub event_uncertainty: bool,
    pub readout_decay: Option<f64>,
    pub predictive_associations: bool,
    pub inhibitory_readout: bool,
    pub bias_credit: bool,
    pub reward_alarm_gain: f64,
    pub surprise_exploration: f64,
    pub surprise_mode: String,
    pub reward_fast_gain: f64,
    pub reward_fast_volatility: bool,
    pub conjunctions: bool,
    pub reward_attention: bool,
    pub conjunction_fast_consolidation: f64,
    pub sensory_memory: i64,
    pub memory_action_reset: bool,
    pub reward_td: bool,
    pub td_discount: f64,
    pub novelty_gain: f64,
    pub novelty_value: bool,
    pub frustration_gain: f64,
    pub frustration_decay: f64,
    pub frustration_mode: String,
    pub learned_memory_release: bool,
    pub memory_keep_refresh: bool,
    pub memory_release_scope: String,
    pub local_gate_noise: String,
    /// Covert efference-copy rollout through learned forward synapses before motor competition.
    pub vte_lookahead: bool,
    /// Use real transient lattice propagation for covert VTE rollouts.
    pub spiking_vte: bool,
    /// Maximum read-only forward sweep depth; one preserves the legacy rollout.
    pub vte_max_depth: usize,
    /// Forward depth used for candidate value backup, capped by `vte_max_depth`.
    pub vte_rollout_depth: usize,
    pub vte_value_gain: f64,
    pub vte_change_gain: f64,
    /// Maximum referee weight. The arbitration weight is this times the forward model's
    /// reliability in the current state, while the habit is uncertain (paused stable
    /// writes or a conflict-cell spike; optionally, an unresolved frozen-recall stall).
    /// It compresses habitual contrast around the mean
    /// drive and substitutes spread-scaled covert scores, preserving total motor drive.
    /// When non-zero, covert scores act only through this term.
    pub vte_habit_attenuation: f64,
    /// Engage the referee on unresolved stalls during frozen recall only.
    pub vte_stall_uncertainty: bool,
    /// Uniform excitatory drive that keeps the active motor menu above firing threshold.
    pub tonic_motor_drive: bool,
    /// Delta-rule rate of conjunctive forward synapses ((feature, efference) -> next feature).
    pub forward_model_rate: f64,
    /// Actor-only phasic dopamine for newly appeared, forward-predictable and rarely
    /// experienced sensory relays after the brain's own action. Zero disables it.
    pub subgoal_dopamine_gain: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            seed: 0,
            menus: vec![2],
            plasticity: "baseline".into(),
            curiosity: "none".into(),
            credit: "relay".into(),
            exploration: "standard".into(),
            context_mode: "off".into(),
            action_recency_gain: 1.0,
            action_recency_decay: 0.9,
            relay_copies: 1,
            recurrent_context: false,
            associative: false,
            systems: vec![],
            reward_pairing_decay: Some(0.5),
            reward_tag_capture: 1.0,
            reward_reconsolidation: true,
            dendritic_branches: 1,
            dendritic_competence_threshold: 0.0,
            dendritic_require_volatility: false,
            synaptic_inertia: 0.0,
            competence_gated_inertia: true,
            synaptic_asymmetry: false,
            synaptic_soft_bounds: false,
            synaptic_error_release: false,
            temporal_context: false,
            uncertainty_pause: false,
            context_gated_plasticity: false,
            context_protected_contradiction: false,
            failed_action_brake: 0.0,
            failed_action_decay: 0.90,
            failed_action_clear_on_reward: false,
            ignore_terminal_flag: false,
            endogenous_omission_threshold: 0.0,
            endogenous_peak_drop_threshold: 0.0,
            endogenous_consecutive_omissions: 0,
            endogenous_omissions_require_same_action: false,
            cue_triggered_replay: false,
            cue_replay_ticks: 4,
            cue_replay_cooldown: 16,
            cue_replay_stabilization: 0.002,
            failure_jitter_gain: 0.0,
            event_uncertainty: true,
            readout_decay: None,
            predictive_associations: false,
            inhibitory_readout: false,
            bias_credit: true,
            reward_alarm_gain: 0.0,
            surprise_exploration: 0.0,
            surprise_mode: "volatility".into(),
            reward_fast_gain: 0.0,
            reward_fast_volatility: false,
            conjunctions: false,
            reward_attention: false,
            conjunction_fast_consolidation: 0.0,
            sensory_memory: 0,
            memory_action_reset: false,
            reward_td: false,
            td_discount: 1.0,
            novelty_gain: 0.0,
            novelty_value: true,
            frustration_gain: 0.0,
            frustration_decay: 0.95,
            frustration_mode: "suppress".into(),
            learned_memory_release: false,
            memory_keep_refresh: false,
            memory_release_scope: "global".into(),
            local_gate_noise: "bounded".into(),
            vte_lookahead: false,
            spiking_vte: false,
            vte_max_depth: 1,
            vte_rollout_depth: 1,
            vte_value_gain: 0.0,
            vte_change_gain: 0.0,
            vte_habit_attenuation: 0.0,
            vte_stall_uncertainty: false,
            tonic_motor_drive: false,
            forward_model_rate: 0.15,
            subgoal_dopamine_gain: 0.0,
        }
    }
}

// TOML integers are signed 64-bit; legacy Python callers can supply i128 seeds.
mod toml_seed {
    use serde::{de, Deserialize, Deserializer, Serializer};

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Seed {
        Integer(i64),
        Decimal(String),
    }

    pub fn serialize<S: Serializer>(seed: &i128, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match i64::try_from(*seed) {
            Ok(value) => serializer.serialize_i64(value),
            Err(_) => serializer.serialize_str(&seed.to_string()),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> std::result::Result<i128, D::Error> {
        match Seed::deserialize(deserializer)? {
            Seed::Integer(value) => Ok(value.into()),
            Seed::Decimal(value) => value.parse().map_err(de::Error::custom),
        }
    }
}

// An omitted value defaults to 0.5; "off" uses the reward system's general decay.
mod toml_pairing_decay {
    use serde::{de, Deserialize, Deserializer, Serializer};

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Decay {
        Rate(f64),
        Mode(String),
    }

    pub fn serialize<S: Serializer>(decay: &Option<f64>, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match decay {
            Some(value) => serializer.serialize_f64(*value),
            None => serializer.serialize_str("off"),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Option<f64>, D::Error> {
        match Decay::deserialize(deserializer)? {
            Decay::Rate(value) => Ok(Some(value)),
            Decay::Mode(value) if value == "off" => Ok(None),
            Decay::Mode(_) => Err(de::Error::custom("reward_pairing_decay must be a number or \"off\"")),
        }
    }
}

const PLASTICITY_MODES: [&str; 12] = ["baseline", "habituation", "prediction-error", "accumulation", "combined",
    "aversive", "competitive", "aversive-competitive", "symmetric", "covariance", "value", "precision-aversive"];
const CURIOSITY_MODES: [&str; 3] = ["none", "novelty", "progress"];
const CREDIT_MODES: [&str; 2] = ["relay", "action"];
const EXPLORATION_MODES: [&str; 8] = ["standard", "broad", "homeostatic", "terminal-homeostatic",
    "reward-homeostatic", "leaky-homeostatic", "local-homeostatic", "action-recency"];
const SYSTEM_NAMES: [&str; 4] = ["short-term", "reward", "replay", "prediction"];

impl Config {
    pub fn from_toml_str(s: &str) -> Result<Self> {
        toml::from_str(s).map_err(|error| EngineError(format!("invalid engine TOML: {error}")))
    }

    pub fn from_toml_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let source = std::fs::read_to_string(path)
            .map_err(|error| EngineError(format!("cannot read {}: {error}", path.display())))?;
        Self::from_toml_str(&source)
            .map_err(|error| EngineError(format!("{}: {}", path.display(), error.0)))
    }

    pub fn to_toml_string(&self) -> Result<String> {
        toml::to_string_pretty(self)
            .map_err(|error| EngineError(format!("cannot serialize engine config: {error}")))
    }

    /// The invariants `SpikingBrain` enforced at construction, checked at the engine boundary.
    ///
    /// Options are expected fully resolved (integrated defaults applied and
    /// `associative` already implied by any enabled system).
    pub fn validate(&self) -> Result<()> {
        let unit = |name: &str, value: f64| -> Result<()> {
            if value.is_finite() && (0.0..=1.0).contains(&value) { Ok(()) } else { err(format!("{name} must be finite and in [0, 1]")) }
        };
        let open_unit = |name: &str, value: f64| -> Result<()> {
            if value.is_finite() && value > 0.0 && value < 1.0 { Ok(()) } else { err(format!("{name} must be finite and in (0, 1)")) }
        };
        let nonnegative = |name: &str, value: f64| -> Result<()> {
            if value.is_finite() && value >= 0.0 { Ok(()) } else { err(format!("{name} must be finite and nonnegative")) }
        };
        if self.menus.is_empty() || self.menus.contains(&0) {
            return err("menus must be nonempty and contain at least one action each");
        }
        if self.relay_copies < 1 {
            return err("relay_copies must be a positive integer");
        }
        for (name, value, allowed) in [("plasticity", &self.plasticity, &PLASTICITY_MODES[..]),
                                       ("curiosity", &self.curiosity, &CURIOSITY_MODES[..]),
                                       ("credit", &self.credit, &CREDIT_MODES[..]),
                                       ("exploration", &self.exploration, &EXPLORATION_MODES[..]),
                                       ("surprise_mode", &self.surprise_mode, &["volatility", "absolute"][..]),
                                       ("frustration_mode", &self.frustration_mode, &["suppress", "growth", "attention"][..]),
                                       ("memory_release_scope", &self.memory_release_scope, &["global", "local"][..]),
                                       ("local_gate_noise", &self.local_gate_noise, &["bounded", "gumbel"][..])] {
            if !allowed.contains(&value.as_str()) {
                return err(format!("unknown {name} {value:?}"));
            }
        }
        ContextMode::parse(&self.context_mode)?;
        let mut seen = Vec::new();
        for system in &self.systems {
            if !SYSTEM_NAMES.contains(&system.as_str()) || seen.contains(system) {
                return err(format!("systems must be distinct names from {SYSTEM_NAMES:?}"));
            }
            seen.push(system.clone());
        }
        let reward = self.systems.iter().any(|s| s == "reward");
        if !(1..=8).contains(&self.dendritic_branches) {
            return err("dendritic_branches must be in 1..=8");
        }
        if self.dendritic_branches > 1 && !reward {
            return err("multiple dendritic branches require the neural reward system");
        }
        unit("dendritic_competence_threshold", self.dendritic_competence_threshold)?;
        if self.synaptic_inertia != 0.0 && !reward {
            return err("synaptic inertia requires the neural reward system");
        }
        if self.synaptic_asymmetry && (self.synaptic_inertia == 0.0 || !reward) {
            return err("synaptic asymmetry requires positive inertia and the neural reward system");
        }
        if self.synaptic_soft_bounds && !self.synaptic_asymmetry {
            return err("soft synaptic bounds require asymmetric synaptic inertia");
        }
        if (self.temporal_context || self.uncertainty_pause) && (!reward || self.synaptic_asymmetry) {
            return err("temporal context and uncertainty pause require symmetric neural reward learning");
        }
        if self.context_gated_plasticity && !self.temporal_context {
            return err("context-gated plasticity requires temporal context");
        }
        if self.context_protected_contradiction && !self.temporal_context {
            return err("context-protected contradiction requires temporal context");
        }
        nonnegative("failed_action_brake", self.failed_action_brake)?;
        nonnegative("endogenous_omission_threshold", self.endogenous_omission_threshold)?;
        nonnegative("endogenous_peak_drop_threshold", self.endogenous_peak_drop_threshold)?;
        unit("failed_action_decay", self.failed_action_decay)?;
        if self.failed_action_clear_on_reward && !reward {
            return err("positive-reward brake reset requires the neural reward system");
        }
        if self.cue_triggered_replay && (!self.associative || !self.systems.iter().any(|s| s == "replay")) {
            return err("cue-triggered replay requires associative mode and the replay system");
        }
        if !(1..=16).contains(&self.cue_replay_ticks) { return err("cue_replay_ticks must be in 1..=16"); }
        if self.cue_replay_cooldown < 1 { return err("cue_replay_cooldown must be at least one tick"); }
        nonnegative("cue_replay_stabilization", self.cue_replay_stabilization)?;
        unit("failure_jitter_gain", self.failure_jitter_gain)?;
        if (self.failed_action_brake > 0.0 || self.failure_jitter_gain > 0.0) && !reward {
            return err("failed-action working memory requires the neural reward system");
        }
        if self.synaptic_error_release && !self.synaptic_asymmetry {
            return err("synaptic error release requires asymmetric synaptic inertia");
        }
        if !self.systems.is_empty() && !self.associative {
            return err("developing systems require associative recurrence");
        }
        if self.associative && self.recurrent_context {
            return err("associative recurrence and relay self-recurrence are separate experiments");
        }
        if !(self.action_recency_gain.is_finite() && self.action_recency_gain > 0.0) {
            return err("action recency gain must be finite and positive");
        }
        open_unit("action recency decay", self.action_recency_decay)?;
        if self.plasticity == "covariance" && self.credit != "relay" {
            return err("covariance eligibility requires relay-centered reward credit");
        }
        if self.plasticity == "value" && self.credit != "action" {
            return err("value plasticity requires action-conditioned reward credit");
        }
        if let Some(value) = self.reward_pairing_decay {
            unit("reward_pairing_decay", value)?;
        }
        unit("reward_tag_capture", self.reward_tag_capture)?;
        if let Some(value) = self.readout_decay {
            open_unit("readout_decay", value)?;
            if !self.associative {
                return err("slow readout currents require associative recurrence");
            }
        }
        nonnegative("reward_alarm_gain", self.reward_alarm_gain)?;
        nonnegative("synaptic_inertia", self.synaptic_inertia)?;
        nonnegative("surprise_exploration", self.surprise_exploration)?;
        nonnegative("reward_fast_gain", self.reward_fast_gain)?;
        unit("conjunction_fast_consolidation", self.conjunction_fast_consolidation)?;
        unit("td_discount", self.td_discount)?;
        nonnegative("novelty_gain", self.novelty_gain)?;
        nonnegative("frustration_gain", self.frustration_gain)?;
        open_unit("frustration_decay", self.frustration_decay)?;
        if self.sensory_memory < 0 {
            return err("sensory_memory must be a nonnegative hold window");
        }
        for (enabled, name) in [(self.inhibitory_readout, "inhibitory readout"), (self.conjunctions, "conjunction growth"),
                                (self.sensory_memory != 0, "sensory memory"), (self.reward_td, "temporal-difference learning"),
                                (self.surprise_exploration != 0.0, "surprise-scaled exploration")] {
            if enabled && !reward {
                return err(format!("{name} requires the neural reward system"));
            }
        }
        if self.novelty_gain != 0.0 && !self.reward_td {
            return err("novelty enters learning through the temporal-difference error");
        }
        if self.frustration_gain != 0.0 && !self.reward_td {
            return err("frustration compares temporal-difference errors with expectations");
        }
        if self.frustration_gain != 0.0 && self.frustration_mode != "suppress" && !self.conjunctions {
            return err("frustration-driven growth requires conjunctions");
        }
        if self.learned_memory_release {
            if self.sensory_memory == 0 {
                return err("learned release requires sensory memory");
            }
            if self.memory_action_reset {
                return err("learned release replaces fixed memory action reset");
            }
        }
        if self.memory_release_scope == "local" && !self.learned_memory_release {
            return err("local release requires a learned release gate");
        }
        if self.local_gate_noise != "bounded" && self.memory_release_scope != "local" {
            return err("local_gate_noise requires local release");
        }
        if self.memory_keep_refresh && !self.learned_memory_release {
            return err("memory_keep_refresh requires a learned release gate");
        }
        nonnegative("vte_value_gain", self.vte_value_gain)?;
        nonnegative("vte_change_gain", self.vte_change_gain)?;
        unit("forward_model_rate", self.forward_model_rate)?;
        unit("vte_habit_attenuation", self.vte_habit_attenuation)?;
        if !(1..=12).contains(&self.vte_max_depth) {
            return err("vte_max_depth must be in 1..=12");
        }
        if !(1..=12).contains(&self.vte_rollout_depth) {
            return err("vte_rollout_depth must be in 1..=12");
        }
        if self.vte_habit_attenuation > 0.0 && !self.vte_lookahead {
            return err("vte_habit_attenuation arbitrates in favour of VTE lookahead and requires it");
        }
        if self.spiking_vte && !self.vte_lookahead {
            return err("spiking_vte requires VTE lookahead");
        }
        if self.vte_lookahead && !(self.associative && reward && self.systems.iter().any(|s| s == "prediction")) {
            return err("VTE lookahead requires associative recurrence and the reward and prediction systems");
        }
        nonnegative("subgoal_dopamine_gain", self.subgoal_dopamine_gain)?;
        if self.subgoal_dopamine_gain > 0.0 {
            if !(reward && self.systems.iter().any(|s| s == "prediction") && self.reward_td) {
                return err("subgoal dopamine requires the reward and prediction systems and temporal-difference learning");
            }
            if !self.vte_lookahead {
                return err("subgoal dopamine reads forward-model precision, which requires VTE lookahead");
            }
        }
        Ok(())
    }
}
