//! Brain orchestration: sensory channel growth, motor competition, reward credit,
//! sleep and explicit research interventions (`CooperativeBrain` + `SpikingBrain`).

use std::collections::{HashMap, HashSet};

use crate::conjunctions::ConjunctionGrowth;
use crate::lattice::{ContextMode, Currents, DevelopingOptions, Edge, Lattice};
use crate::node::{err, Evidence, Id, Kind, Node, Pos, Result, Synapse, LABILE_LIMIT};
use crate::ordmap::OrdMap;
use crate::pymath::{isclose, pmax, pmin, ppow, psum};
use crate::reward::{RewardOptions, RewardSystem};
use crate::rng::PyRandom;

/// Fully resolved and validated construction options.
#[derive(Clone, Debug)]
pub struct Config {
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
    pub reward_pairing_decay: Option<f64>,
    pub reward_tag_capture: f64,
    pub reward_reconsolidation: bool,
    pub synaptic_inertia: f64,
    pub synaptic_asymmetry: bool,
    pub synaptic_soft_bounds: bool,
    pub synaptic_error_release: bool,
    pub temporal_context: bool,
    pub uncertainty_pause: bool,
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
}

const PLASTICITY_MODES: [&str; 12] = ["baseline", "habituation", "prediction-error", "accumulation", "combined",
    "aversive", "competitive", "aversive-competitive", "symmetric", "covariance", "value", "precision-aversive"];
const CURIOSITY_MODES: [&str; 3] = ["none", "novelty", "progress"];
const CREDIT_MODES: [&str; 2] = ["relay", "action"];
const EXPLORATION_MODES: [&str; 8] = ["standard", "broad", "homeostatic", "terminal-homeostatic",
    "reward-homeostatic", "leaky-homeostatic", "local-homeostatic", "action-recency"];
const SYSTEM_NAMES: [&str; 4] = ["short-term", "reward", "replay", "prediction"];

impl Config {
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
        Ok(())
    }
}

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
                Some(RewardSystem::new(RewardOptions {
                    decay: 0.99,
                    critic_decay: 0.9,
                    pairing_decay: config.reward_pairing_decay,
                    tag_capture: config.reward_tag_capture,
                    reconsolidate: config.reward_reconsolidation,
                    synaptic_inertia: config.synaptic_inertia,
                    synaptic_asymmetry: config.synaptic_asymmetry,
                    synaptic_soft_bounds: config.synaptic_soft_bounds,
                    synaptic_error_release: config.synaptic_error_release,
                    uncertainty_pause: config.uncertainty_pause,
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
                }))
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

    // ----- sensory channels ------------------------------------------------

    fn sensory_keys(&self, features: &[String]) -> Vec<Vec<String>> {
        let mut sorted = features.to_vec();
        sorted.sort();
        sorted.dedup();
        let mut keys = vec![Vec::new()];
        keys.extend(sorted.iter().map(|f| vec![f.clone()]));
        if !self.associative {
            for i in 0..sorted.len() {
                for j in i + 1..sorted.len() {
                    keys.push(vec![sorted[i].clone(), sorted[j].clone()]);
                }
            }
        }
        keys
    }

    /// Reject action-group indices that do not exist.
    pub fn check_menu(&self, menu: usize) -> Result<()> {
        if menu < self.controllers.len() {
            Ok(())
        } else {
            err(format!("action group {menu} does not exist ({} registered)", self.controllers.len()))
        }
    }

    pub fn encode(&mut self, features: &[String], menu: usize, grow: bool) -> Result<Vec<Id>> {
        self.check_menu(menu)?;
        let mut active: Vec<Id> = Vec::new();
        for key in self.sensory_keys(features) {
            let index = (menu, key);
            if !self.receptors.contains_key(&index) && grow {
                self.add_receptor(index.1.clone())?;
            }
            if let Some(&receptor) = self.receptors.get(&index) {
                if !active.contains(&receptor) {
                    active.push(receptor);
                }
            }
        }
        Ok(active.iter().flat_map(|r| self.receptor_copies[r].iter().copied()).collect())
    }

    pub fn add_receptor(&mut self, key: Vec<String>) -> Result<()> {
        if self.shared_index.contains_key(&key) {
            return Ok(());
        }
        let first = self.next_receptor_column;
        self.next_receptor_column += self.relay_copies as i32;
        let motors = self.all_motors();
        let replay_or_prediction = self.systems.iter().any(|s| s == "replay" || s == "prediction");
        let clock = self.lattice.context_clock;
        let mut sensors = Vec::new();
        for copy in 0..self.relay_copies as i32 {
            let column = first + copy;
            let relay_pos: Pos = (-1, column);
            // Ids are allocated in order: sensor, then relay.
            let sensor_id = self.lattice.nodes.len();
            let relay_id = sensor_id + 1;
            let mut sensor = Node::new((0, column), Kind::Plain, vec![relay_id]);
            sensor.fixed_infrastructure = true;
            sensor.forge_link(relay_id, 1.1, false)?;
            let mut relay = if self.associative {
                let mut relay = Node::new(relay_pos, Kind::Associative, motors.clone());
                relay.refractory_ticks = 0;
                relay.adaptation_rate = 0.05;
                relay.association_rate = if replay_or_prediction { 0.01 } else { 0.08 };
                relay
            } else if self.recurrent_context {
                let mut neighbours = motors.clone();
                neighbours.push(relay_id);
                let mut relay = Node::new(relay_pos, Kind::Activity, neighbours);
                relay.threshold = 0.5;
                relay.refractory_ticks = 0;
                relay.adaptation_rate = 0.05;
                relay.potentiation_rate = 0.1;
                relay.synaptic_retention = 1.0;
                relay.self_recurrence = Some(relay_id);
                relay.last_spike_tick = clock;
                relay
            } else {
                let mut relay = Node::new(relay_pos, Kind::Activity, motors.clone());
                relay.last_spike_tick = clock;
                relay
            };
            for controller in &self.controllers {
                for &target in controller {
                    let jitter = self.initialization.choice(&INITIAL_JITTER);
                    relay.forge_link(target, 0.12 + jitter, true)?;
                    relay.link_mut(target).unwrap().prediction.activity_average = 1.0 / controller.len() as f64;
                }
            }
            let sensor_id_actual = self.lattice.add_node(sensor)?;
            let relay_id_actual = self.lattice.add_node(relay)?;
            debug_assert_eq!((sensor_id_actual, relay_id_actual), (sensor_id, relay_id));
            sensors.push(sensor_id);
            if key.is_empty() && self.bias_credit && self.lattice.reward.is_some() {
                self.lattice.register_actor_source(relay_id)?;
            }
            if self.lattice.developing && !self.lattice.memory_gate.is_empty() && (!key.is_empty() || self.bias_credit) {
                self.connect_memory_gate_input(relay_id)?;
            }
            if self.associative && !key.is_empty() {
                if self.lattice.evidence.is_some() {
                    self.lattice.nodes[relay_id].has_evidence = true;
                    self.lattice.sensory_inputs.insert(sensor_id, relay_id);
                }
                self.connect_associative_relay(relay_id)?;
                if self.lattice.developing {
                    self.lattice.register_relay(relay_id)?;
                }
                if self.inhibitory_readout {
                    self.grow_interneuron(sensor_id, column, &motors)?;
                }
                if self.sensory_memory != 0 {
                    self.grow_memory(sensor_id, column, &motors)?;
                }
            }
        }
        let position = sensors[0];
        self.shared_receptors.push((key.clone(), position));
        self.shared_index.insert(key.clone(), position);
        self.receptor_copies.insert(position, sensors);
        for menu in 0..self.controllers.len() {
            self.receptors.insert((menu, key.clone()), position);
        }
        Ok(())
    }

    fn connect_associative_relay(&mut self, position: Id) -> Result<()> {
        let count = self.association_relays.len();
        let peers = self.association_rng.sample(&self.association_relays, count.min(8));
        for peer in peers {
            for (source, target) in [(position, peer), (peer, position)] {
                let node = &mut self.lattice.nodes[source];
                node.neighbours.push(target);
                node.association_targets.push(target);
                node.forge_link(target, 0.0, true)?;
            }
        }
        let inhibitor_pos = (-2, (count / 8) as i32);
        let inhibitor = match self.lattice.id(inhibitor_pos) {
            Some(id) => id,
            None => {
                let mut cell = Node::new(inhibitor_pos, Kind::InhibitoryRelay, vec![]);
                cell.inhibitory = true;
                cell.refractory_ticks = 0;
                cell.adaptation_rate = 0.05;
                self.lattice.add_node(cell)?
            }
        };
        let relay = &mut self.lattice.nodes[position];
        relay.neighbours.push(inhibitor);
        relay.forge_link(inhibitor, 0.35, false)?;
        let cell = &mut self.lattice.nodes[inhibitor];
        cell.neighbours.push(position);
        cell.forge_link(position, -0.15, true)?;
        self.association_relays.push(position);
        Ok(())
    }

    fn connect_memory_gate_input(&mut self, relay: Id) -> Result<()> {
        for gate in self.lattice.memory_gate.clone() {
            let node = &mut self.lattice.nodes[relay];
            node.neighbours.push(gate);
            node.forge_link(gate, 0.12, true)?;
        }
        Ok(())
    }

    fn connect_memory_motors(&mut self, position: Id, motors: &[Id]) -> Result<()> {
        for &motor in motors {
            let cell = &mut self.lattice.nodes[position];
            if cell.kind == Kind::InhibitoryMemory {
                cell.connect_motor(motor);
            } else {
                cell.neighbours.push(motor);
                cell.forge_link(motor, 0.12, true)?;
            }
            if self.memory_action_reset {
                let physical = &mut self.lattice.nodes[motor];
                physical.neighbours.push(position);
                physical.forge_link(position, -2.0, false)?;
            }
        }
        Ok(())
    }

    fn grow_interneuron(&mut self, sensor: Id, column: i32, motors: &[Id]) -> Result<()> {
        let mut cell = Node::new((-7, column), Kind::Interneuron, vec![]);
        cell.inhibitory = true;
        cell.refractory_ticks = 0;
        let position = self.lattice.add_node(cell)?;
        for &motor in motors {
            self.lattice.nodes[position].connect_motor(motor);
        }
        let node = &mut self.lattice.nodes[sensor];
        node.neighbours.push(position);
        node.forge_link(position, 1.1, false)?;
        self.lattice.register_actor_source(position)?;
        self.interneurons.push(position);
        Ok(())
    }

    fn grow_memory(&mut self, sensor: Id, column: i32, motors: &[Id]) -> Result<()> {
        let memory_pos = (-9, column);
        let mut cells = vec![(memory_pos, Kind::Memory)];
        if self.inhibitory_readout {
            cells.push(((-10, column), Kind::InhibitoryMemory));
        }
        let mut gate: Option<(Id, Id)> = if self.lattice.memory_gate.len() == 2 {
            Some((self.lattice.memory_gate[0], self.lattice.memory_gate[1]))
        } else {
            None
        };
        let mut first = true;
        for (pos, kind) in cells {
            let mut cell = Node::new(pos, kind, vec![]);
            cell.refractory_ticks = 0;
            cell.hold_ticks = self.sensory_memory;
            if kind == Kind::InhibitoryMemory {
                cell.inhibitory = true;
            }
            let position = self.lattice.add_node(cell)?;
            if first {
                first = false;
                if self.memory_release_local {
                    gate = Some(self.lattice.register_local_memory_gate(memory_pos)?);
                }
            }
            let node = &mut self.lattice.nodes[position];
            node.neighbours.push(position);
            node.links.push(Synapse::plain(position, 0.5, false));
            let sensor_node = &mut self.lattice.nodes[sensor];
            sensor_node.neighbours.push(position);
            sensor_node.forge_link(position, 1.1, false)?;
            self.connect_memory_motors(position, motors)?;
            if kind == Kind::InhibitoryMemory {
                self.lattice.register_actor_source(position)?;
            } else {
                self.lattice.register_reward_source(position)?;
                if !self.lattice.memory_gate.is_empty() {
                    self.connect_memory_gate_input(position)?;
                }
            }
            if let Some((keep, release)) = gate {
                let node = &mut self.lattice.nodes[release];
                node.neighbours.push(position);
                // Net inhibition through the release pathway, on the same tick as fixed clearing.
                node.forge_link(position, -2.0, false)?;
                if self.memory_keep_refresh {
                    let node = &mut self.lattice.nodes[keep];
                    node.neighbours.push(position);
                    node.forge_link(position, 0.7, false)?;
                }
            }
            self.memory_cells.push(position);
        }
        Ok(())
    }

    fn add_conjunction(&mut self, pair: (Id, Id)) -> Result<Id> {
        let mut cell = Node::new((-8, self.conjunction_cells.len() as i32), Kind::Conjunction, vec![]);
        cell.refractory_ticks = 0;
        cell.membrane_retention = 0.0;
        let position = self.lattice.add_node(cell)?;
        for controller in self.controllers.clone() {
            for &motor in &controller {
                let node = &mut self.lattice.nodes[position];
                node.neighbours.push(motor);
                node.forge_link(motor, 0.12, true)?;
                node.link_mut(motor).unwrap().prediction.activity_average = 1.0 / controller.len() as f64;
            }
        }
        for relay in [pair.0, pair.1] {
            let column = self.lattice.pos(relay).1;
            let sensor = self.lattice.id((0, column)).expect("parent sensor");
            let node = &mut self.lattice.nodes[sensor];
            node.neighbours.push(position);
            node.forge_link(position, 0.6, false)?;
        }
        self.lattice.register_reward_source(position)?;
        self.lattice.reward.as_mut().unwrap().consolidating_sources.insert(position);
        self.conjunction_growth.as_mut().unwrap().grown.insert(pair, position);
        self.conjunction_cells.push(position);
        Ok(position)
    }

    fn grow_conjunction(&mut self, error: f64) -> Result<()> {
        let active: Vec<Id> = self.last_decision_sources.iter().copied().filter(|s| self.association_relays.contains(s)).collect();
        let growth = self.conjunction_growth.as_mut().unwrap();
        if let Some(pair) = growth.observe(&self.lattice, &active, error, None, None) {
            self.add_conjunction(pair)?;
        }
        Ok(())
    }

    fn grow_from_shortfall(&mut self, shortfall: f64) -> Result<()> {
        let drive: Vec<(Id, f64)> = self.decision_drive.items();
        let values: HashMap<Id, f64> = drive.iter().copied().collect();
        let relative = if self.frustration_mode == "attention" {
            let mut strongest = drive[0].1;
            for &(_, v) in &drive[1..] {
                strongest = pmax(strongest, v);
            }
            if strongest == 0.0 {
                strongest = 1.0;
            }
            Some(drive.iter().map(|&(s, v)| (s, v / strongest)).collect::<HashMap<Id, f64>>())
        } else {
            None
        };
        let active: Vec<Id> = values.keys().copied().collect();
        let existing = &self.conjunction_growth.as_ref().unwrap().grown;
        let pair = self.frustration_growth.as_mut().unwrap().observe(&self.lattice, &active, shortfall, relative.as_ref(), Some(existing));
        if let Some(pair) = pair {
            let position = self.add_conjunction(pair)?;
            self.frustration_growth.as_mut().unwrap().grown.insert(pair, position);
        }
        Ok(())
    }

    // ----- public experience interface -------------------------------------

    fn suppress_motors(&self, motors: &[Id]) -> Currents {
        let mut currents = Currents::new();
        for &motor in motors {
            currents.set(motor, -1.0 - self.lattice.nodes[motor].potential);
        }
        for &source in &self.lattice.spikes {
            for link in &self.lattice.nodes[source].links {
                if let Some(current) = currents.get(link.target) {
                    currents.set(link.target, current - pmax(0.0, link.weight));
                }
            }
        }
        currents
    }

    /// Motor suppression used while sensing and idling (`_context_motor_gate`).
    pub fn research_motor_gate(&self) -> Currents {
        self.sensory_motor_gate()
    }

    fn sensory_motor_gate(&self) -> Currents {
        self.suppress_motors(&self.all_motors())
    }

    /// Present encoded sensory positions as a controller does (`MotorController._sense`).
    pub fn controller_sense(&mut self, menu: usize, stimulus: Vec<Id>, learn: bool) -> Result<()> {
        self.check_menu(menu)?;
        let sensory = self.continuous();
        let continuous = self.continuous_override.get(&menu).copied().unwrap_or(sensory);
        if !continuous {
            self.lattice.reset_activity();
        }
        if self.lattice.reward.as_ref().is_some_and(|reward| reward.tracks_consolidation_context()) {
            let pattern = stimulus.iter().map(|&id| self.lattice.pos(id)).collect();
            self.lattice.reward.as_mut().unwrap().observe_sensory_pattern(pattern);
        }
        if self.lattice.temporal_context.is_some() {
            let bias = self.shared_index.get(&[][..]).map(|id| &self.receptor_copies[id]);
            let pattern = stimulus.iter().filter(|id| !bias.is_some_and(|copies| copies.contains(id)))
                .map(|&id| self.lattice.pos(id)).collect();
            let tick = self.lattice.context_clock;
            self.lattice.temporal_context.as_mut().unwrap().observe(pattern, tick);
        }
        for stimulus in [stimulus, Vec::new()] {
            let currents = if sensory { self.sensory_motor_gate() } else { Currents::new() };
            self.lattice.tick(&stimulus, learn && sensory, &[], &currents)?;
        }
        Ok(())
    }

    pub fn sense(&mut self, features: &[String], menu: usize, learn: bool) -> Result<()> {
        let stimulus = self.encode(features, menu, learn)?;
        self.controller_sense(menu, stimulus, learn)
    }

    /// Encode explicit channel keys without the default feature expansion (fixed-encoder control).
    pub fn encode_keys(&mut self, keys: &[Vec<String>], menu: usize, grow: bool) -> Result<Vec<Id>> {
        self.check_menu(menu)?;
        let mut active: Vec<Id> = Vec::new();
        for key in keys {
            let index = (menu, key.clone());
            if !self.receptors.contains_key(&index) && grow {
                self.add_receptor(key.clone())?;
            }
            match self.receptors.get(&index) {
                Some(&receptor) => {
                    if !active.contains(&receptor) {
                        active.push(receptor);
                    }
                }
                None => return err(format!("no sensory channel for key {key:?}")),
            }
        }
        Ok(active.iter().flat_map(|r| self.receptor_copies[r].iter().copied()).collect())
    }

    pub fn sense_keys(&mut self, keys: &[Vec<String>], menu: usize, learn: bool) -> Result<()> {
        let stimulus = self.encode_keys(keys, menu, false)?;
        self.controller_sense(menu, stimulus, learn)
    }

    /// Decision-noise generator state, for matched probes that save and restore it.
    pub fn decision_state(&self) -> (Vec<u32>, usize) {
        self.rng.state()
    }

    pub fn set_decision_state(&mut self, words: &[u32], index: usize) -> Result<()> {
        self.rng.set_state(words, index)
    }

    pub fn choose(&mut self, features: &[String], menu: usize, learn: bool) -> Result<Option<usize>> {
        self.sense(features, menu, learn)?;
        self.motor_step(menu, learn)
    }

    pub fn advance(&mut self, ticks: i64, learn: bool) -> Result<()> {
        if ticks < 0 {
            return err("ticks must be a nonnegative integer");
        }
        let learning = learn && self.continuous();
        for _ in 0..ticks {
            let currents = self.sensory_motor_gate();
            self.lattice.tick(&[], learning, &[], &currents)?;
        }
        Ok(())
    }

    pub fn register_action_group(&mut self, size: usize) -> Result<usize> {
        if size == 0 {
            return err("an action group must contain at least one action");
        }
        let row = self.lattice.nodes.iter().filter(|n| n.alive).map(|n| n.pos.0).max().unwrap_or(0) + 1;
        let mut motors = Vec::new();
        for index in 0..size {
            let mut node = Node::new((row, index as i32), Kind::Plain, vec![]);
            node.threshold = 0.02;
            node.fixed_infrastructure = true;
            let id = self.lattice.add_node(node)?;
            self.motor_bias.insert(id, 0.0);
            motors.push(id);
        }
        self.controllers.push(motors.clone());
        let menu = self.controllers.len() - 1;
        for (key, receptor) in self.shared_receptors.clone() {
            for copy in self.receptor_copies[&receptor].clone() {
                let column = self.lattice.pos(copy).1;
                let relay = self.lattice.id((-1, column)).expect("credit relay");
                let node = &mut self.lattice.nodes[relay];
                if !node.kind.is_credit() {
                    return err("shared receptor has no credit relay");
                }
                node.neighbours.extend(motors.iter().copied());
                for &motor in &motors {
                    let jitter = self.initialization.choice(&INITIAL_JITTER);
                    let node = &mut self.lattice.nodes[relay];
                    node.forge_link(motor, 0.12 + jitter, true)?;
                    node.link_mut(motor).unwrap().prediction.activity_average = 1.0 / motors.len() as f64;
                }
            }
            self.receptors.insert((menu, key), receptor);
        }
        for position in self.interneurons.clone() {
            for &motor in &motors {
                self.lattice.nodes[position].connect_motor(motor);
            }
        }
        for position in self.memory_cells.clone() {
            self.connect_memory_motors(position, &motors)?;
        }
        for position in self.conjunction_cells.clone() {
            let node = &mut self.lattice.nodes[position];
            node.neighbours.extend(motors.iter().copied());
            for &motor in &motors {
                node.forge_link(motor, 0.12, true)?;
                node.link_mut(motor).unwrap().prediction.activity_average = 1.0 / motors.len() as f64;
            }
        }
        if self.lattice.developing {
            for &motor in &motors {
                self.lattice.register_motor(motor)?;
            }
        }
        Ok(menu)
    }

    pub fn readout_sources(&self) -> Vec<(Id, f64)> {
        let mut sources: Vec<(Id, f64)> = self.lattice.spikes.iter().map(|&id| (id, 1.0)).collect();
        if let (Some(decay), true) = (self.readout_decay, self.associative) {
            let clock = self.lattice.context_clock;
            for (id, tick) in self.lattice.last_spike.iter().enumerate() {
                let Some(tick) = tick else { continue };
                if self.lattice.spiked[id] {
                    continue;
                }
                let node = &self.lattice.nodes[id];
                if !(node.kind == Kind::Associative || node.kind.is_interneuron()) {
                    continue;
                }
                let factor = ppow(decay, (clock - tick) as f64);
                if factor >= 0.01 {
                    sources.push((id, factor));
                }
            }
        }
        sources.sort_by_key(|&(id, _)| self.lattice.nodes[id].pos);
        sources
    }

    pub fn exploration_scale(&self) -> f64 {
        if self.surprise_exploration == 0.0 || !self.lattice.developing {
            return 1.0;
        }
        let system = self.lattice.reward.as_ref().unwrap();
        let surprise = if self.surprise_volatility { system.volatility() } else { system.surprise_fast };
        1.0 + self.surprise_exploration * surprise
    }

    fn bootstrap(&mut self) -> Result<()> {
        let mut intrinsic = 0.0;
        let active: Vec<Id> = self.association_relays.iter().copied().filter(|&r| self.lattice.spiked[r]).collect();
        if self.novelty_gain != 0.0 && !active.is_empty() {
            let mut novelty: Option<f64> = None;
            for relay in &active {
                let value = 1.0 / (1.0 + *self.exposures.get(relay).unwrap_or(&0) as f64 / 5.0);
                novelty = Some(match novelty {
                    None => value,
                    Some(best) => pmax(best, value),
                });
            }
            intrinsic = self.novelty_gain * novelty.unwrap();
        }
        for relay in active {
            *self.exposures.entry(relay).or_insert(0) += 1;
        }
        let clock = self.lattice.context_clock;
        let spikes = self.lattice.spikes.clone();
        let edges = self.decision_edges.clone();
        let mut system = self.lattice.reward.take().unwrap();
        let result = system.bootstrap(&mut self.lattice, clock, &spikes, intrinsic, self.novelty_value, &edges);
        let shortfall = system.last_shortfall;
        let compared = system.last_compared;
        self.lattice.reward = Some(system);
        result?;
        if self.frustration_growth.is_some() {
            // Shortfall statistics learn only from an actual comparison of two decision states.
            if compared && !self.decision_drive.is_empty() {
                self.grow_from_shortfall(shortfall * self.frustration_gain)?;
            }
        } else if self.frustration_gain != 0.0 && !self.decision_edges.is_empty() && shortfall > 0.0 {
            // Repeated failure of an expected consequence marks the active combination as distinct.
            if self.conjunction_growth.is_some() {
                self.grow_conjunction(-shortfall)?;
            }
        }
        if self.frustration_gain != 0.0 {
            self.lattice.reward.as_mut().unwrap().last_shortfall = 0.0;
        }
        Ok(())
    }

    pub fn motor_step(&mut self, menu: usize, learn: bool) -> Result<Option<usize>> {
        self.check_menu(menu)?;
        if learn && self.reward_td {
            self.bootstrap()?;
        }
        let motors = self.controllers[menu].clone();
        let mut captured: Vec<(Id, Vec<f64>)> = Vec::new();
        if learn && self.frustration_growth.is_some() {
            for &source in &self.association_relays {
                if self.lattice.spiked[source] {
                    let weights = motors.iter().map(|&m| pmax(0.0, self.lattice.effective_weight(source, m))).collect();
                    captured.push((source, weights));
                }
            }
        }
        let action = self.cooperative_motor_step(menu, learn)?;
        if learn && self.frustration_gain != 0.0 {
            match action {
                None => {
                    self.decision_edges.clear();
                    self.decision_drive.clear();
                }
                Some(index) => {
                    let motor = motors[index];
                    self.decision_edges = self
                        .last_decision_sources
                        .iter()
                        .filter(|&&s| self.lattice.nodes[s].link_index(motor).is_some())
                        .map(|&s| (s, motor))
                        .collect();
                    if self.frustration_growth.is_some() {
                        self.decision_drive.clear();
                        for (source, weights) in captured {
                            self.decision_drive.insert(source, weights[index]);
                        }
                    }
                }
            }
        }
        Ok(action)
    }

    fn cooperative_motor_step(&mut self, menu: usize, learn: bool) -> Result<Option<usize>> {
        let motors = self.controllers[menu].clone();
        let slot: HashMap<Id, usize> = motors.iter().enumerate().map(|(i, &m)| (m, i)).collect();
        let n = motors.len();
        let mut sources: Vec<Id> = Vec::new();
        let mut drives = vec![0.0; n];
        let mut local_bias = vec![0.0; n];
        let mut lingering = vec![0.0; n];
        for (source, factor) in self.readout_sources() {
            let node = &self.lattice.nodes[source];
            if !node.kind.is_credit() {
                continue;
            }
            for index in 0..node.links.len() {
                let link = &node.links[index];
                let Some(&i) = slot.get(&link.target) else { continue };
                if sources.last() != Some(&source) {
                    sources.push(source);
                }
                let drive = factor * self.lattice.effective_weight_at(source, index);
                drives[i] += drive;
                if !self.lattice.spiked[source] {
                    lingering[i] += drive;
                }
                if self.local_homeostasis {
                    local_bias[i] += link.motor_inhibition;
                }
            }
        }
        self.last_decision_sources = sources.clone();
        let fold_max = |values: &[f64]| values[1..].iter().fold(values[0], |a, &b| pmax(a, b));
        let fold_min = |values: &[f64]| values[1..].iter().fold(values[0], |a, &b| pmin(a, b));
        let best = fold_max(&drives);
        self.last_tied = drives.iter().filter(|&&v| isclose(v, best, 1e-9)).count() > 1;
        let mut order: Vec<usize> = (0..n).collect();
        self.rng.shuffle(&mut order);
        // currents[i] is None where the Python mapping has no entry.
        let mut currents: Option<Vec<Option<f64>>> = None;
        if self.homeostatic {
            let scale = pmax(0.12, psum(drives.iter().copied()) / n as f64);
            let mut values = vec![None; n];
            for &i in &order {
                values[i] = Some(if self.local_homeostasis {
                    -scale * local_bias[i] / (sources.len().max(1) as f64)
                } else {
                    -scale * self.motor_bias[&motors[i]]
                });
            }
            currents = Some(values);
        }
        let raw: Vec<f64> = (0..n).map(|i| currents.as_ref().and_then(|c| c[i]).unwrap_or(0.0)).collect();
        let raw_best = order.iter().map(|&i| drives[i] + raw[i]).fold(None, |acc: Option<f64>, v| Some(acc.map_or(v, |a| pmax(a, v)))).unwrap();
        let raw_winners: Vec<usize> = order.iter().copied().filter(|&i| isclose(drives[i] + raw[i], raw_best, 1e-9)).collect();
        if learn && self.action_recency {
            let scale = pmax(0.12, fold_max(&drives) - fold_min(&drives));
            let mut values: Vec<Option<f64>> = currents.clone().unwrap_or_else(|| vec![None; n]);
            for &i in &order {
                let node = &mut self.lattice.nodes[motors[i]];
                node.action_recency *= self.action_recency_decay;
                values[i] = Some(values[i].unwrap_or(0.0) + self.action_recency_gain * scale * (1.0 - node.action_recency));
            }
            currents = Some(values);
        }
        if learn {
            let effective: Vec<f64> = (0..n).map(|i| drives[i] + currents.as_ref().and_then(|c| c[i]).unwrap_or(0.0)).collect();
            let spread = (fold_max(&effective) - fold_min(&effective)) * if self.broad_exploration { 0.5 } else { 0.22 };
            let floor = 0.32 / ppow(1.0 + self.decisions as f64 / 150.0, 0.65);
            let temperature = pmax(pmax(0.065, spread), floor) * self.exploration_scale();
            let mut values = vec![None; n];
            for &i in &order {
                let previous = currents.as_ref().and_then(|c| c[i]).unwrap_or(0.0);
                let noise = -((-(pmax(1e-15, self.rng.random()).ln())).ln());
                values[i] = Some(previous + temperature * noise);
            }
            currents = Some(values);
            self.decisions += 1;
        }
        if lingering.iter().any(|&v| v != 0.0) {
            let mut values = currents.unwrap_or_else(|| vec![None; n]);
            for i in 0..n {
                values[i] = Some(values[i].unwrap_or(0.0) + lingering[i]);
            }
            currents = Some(values);
        }
        let mut tick_currents = Currents::new();
        if let Some(values) = &currents {
            for (i, value) in values.iter().enumerate() {
                if let Some(value) = value {
                    tick_currents.set(motors[i], *value);
                }
            }
        }
        let inactive: Vec<Id> = self.controllers.iter().enumerate().filter(|(m, _)| *m != menu).flat_map(|(_, c)| c.iter().copied()).collect();
        if !inactive.is_empty() {
            for (target, value) in self.suppress_motors(&inactive).entries {
                tick_currents.set(target, value);
            }
        }
        let competition: Vec<Id> = order.iter().map(|&i| motors[i]).collect();
        self.lattice.tick(&[], learn && self.associative, &competition, &tick_currents)?;
        let winner = order.iter().copied().find(|&i| self.lattice.spiked[motors[i]]);
        self.last_exploratory = learn && winner.is_none_or(|w| !raw_winners.contains(&w));
        self.last_quiet = winner.is_none();
        self.expectation = match winner {
            None => 0.0,
            Some(w) => pmax(-1.0, pmin(1.0, (drives[w] / sources.len().max(1) as f64 - 0.12) / 0.12)),
        };
        if learn {
            if self.action_recency {
                if let Some(w) = winner {
                    let node = &mut self.lattice.nodes[motors[w]];
                    node.action_recency = pmin(1.0, node.action_recency + 1.0 - self.action_recency_decay);
                }
            }
            if self.homeostatic && !self.terminal_homeostasis {
                let size = n as f64;
                for (i, &motor) in motors.iter().enumerate() {
                    let change = 0.01 * ((Some(i) == winner) as i32 as f64 - 1.0 / size);
                    if self.local_homeostasis {
                        for &source in &sources {
                            let link = self.lattice.nodes[source].link_mut(motor).expect("motor contact");
                            link.motor_inhibition = pmax(-size, pmin(size, 0.995 * link.motor_inhibition + change));
                        }
                    } else {
                        let bias = self.motor_bias[&motor];
                        let retained = if self.leaky_homeostasis { 0.995 * bias } else { bias };
                        self.motor_bias.insert(motor, pmax(-size, pmin(size, retained + change)));
                    }
                }
            }
            if self.habituation {
                for &source in &sources {
                    self.lattice.nodes[source].hits += 1;
                }
            }
            let tagged = self.remember(menu, &sources, winner.map(|w| motors[w]));
            self.accumulate_eligibility(tagged);
        }
        Ok(winner)
    }

    fn remember(&mut self, menu: usize, sources: &[Id], action: Option<Id>) -> Vec<(Edge, f64)> {
        if self.reward_system {
            return Vec::new();
        }
        let mut tagged = Vec::new();
        if self.covariance {
            if let Some(action) = action {
                for &source in sources {
                    for &target in &self.controllers[menu] {
                        let Some(link) = self.lattice.nodes[source].link_mut(target) else { continue };
                        let state = &mut link.prediction;
                        let firing = (target == action) as i32 as f64;
                        tagged.push(((source, target), firing - state.activity_average));
                        state.activity_average += 0.02 * (firing - state.activity_average);
                    }
                }
                return tagged;
            }
        }
        // MotorController._remember_action on a cleared trace.
        if let Some(action) = action {
            for &source in sources {
                if let Some(link) = self.lattice.nodes[source].link(action) {
                    if link.plastic && link.weight > 0.0 {
                        tagged.push(((source, action), 1.0));
                    }
                }
            }
        }
        tagged
    }

    fn accumulate_eligibility(&mut self, tagged: Vec<(Edge, f64)>) {
        let mut next = OrdMap::new();
        for (edge, value) in self.eligibility.iter() {
            next.insert(edge, value * 0.82);
        }
        for (edge, value) in tagged {
            let retained = if self.accumulation { next.get(&edge).unwrap_or(0.0) } else { 0.0 };
            next.insert(edge, pmax(-1.5, pmin(1.5, retained + value)));
        }
        self.eligibility = next;
    }

    fn read_state(&self, key: StateKey) -> OutcomeState {
        match key {
            StateKey::Relay(source) => {
                let n = &self.lattice.nodes[source];
                OutcomeState {
                    intermediate_reward: n.intermediate_reward,
                    terminal_reward: n.terminal_reward,
                    curiosity_prediction: n.curiosity_prediction,
                    fast_error: n.fast_error,
                    slow_error: n.slow_error,
                    curiosity_observations: n.curiosity_observations,
                }
            }
            StateKey::Contact(source, target) => {
                let p = &self.lattice.nodes[source].link(target).unwrap().prediction;
                OutcomeState {
                    intermediate_reward: p.intermediate_reward,
                    terminal_reward: p.terminal_reward,
                    curiosity_prediction: p.curiosity_prediction,
                    fast_error: p.fast_error,
                    slow_error: p.slow_error,
                    curiosity_observations: p.curiosity_observations,
                }
            }
        }
    }

    fn write_state(&mut self, key: StateKey, s: OutcomeState) {
        match key {
            StateKey::Relay(source) => {
                let n = &mut self.lattice.nodes[source];
                n.intermediate_reward = s.intermediate_reward;
                n.terminal_reward = s.terminal_reward;
                n.curiosity_prediction = s.curiosity_prediction;
                n.fast_error = s.fast_error;
                n.slow_error = s.slow_error;
                n.curiosity_observations = s.curiosity_observations;
            }
            StateKey::Contact(source, target) => {
                let p = &mut self.lattice.nodes[source].link_mut(target).unwrap().prediction;
                p.intermediate_reward = s.intermediate_reward;
                p.terminal_reward = s.terminal_reward;
                p.curiosity_prediction = s.curiosity_prediction;
                p.fast_error = s.fast_error;
                p.slow_error = s.slow_error;
                p.curiosity_observations = s.curiosity_observations;
            }
        }
    }

    fn alternatives(&self, source: Id, target: Id) -> Vec<Id> {
        for controller in &self.controllers {
            if controller.contains(&target) {
                let node = &self.lattice.nodes[source];
                return controller.iter().copied().filter(|&o| o != target && node.link_index(o).is_some()).collect();
            }
        }
        Vec::new()
    }

    /// `CooperativeBrain._reward`: relay- or contact-centred reward credit.
    pub fn reward(&mut self, trace: &[(Edge, f64)], reward: f64, terminal: bool, curiosity: bool) -> Result<bool> {
        let use_curiosity = curiosity && terminal && self.curiosity != "none";
        if trace.is_empty() || (reward == 0.0 && !self.prediction_error && !use_curiosity) {
            return Ok(false);
        }
        let mut source_strengths: OrdMap<Id, f64> = OrdMap::new();
        if self.habituation || self.prediction_error || use_curiosity {
            for &((source, _), value) in trace {
                source_strengths.insert(source, pmax(source_strengths.get(&source).unwrap_or(0.0), value.abs()));
            }
        }
        let precision: HashMap<Id, f64> = if self.habituation {
            source_strengths.keys().into_iter().map(|s| (s, 1.0 / (self.lattice.nodes[s].hits.max(1) as f64).sqrt())).collect()
        } else {
            HashMap::new()
        };
        let action_credit = self.action_credit;
        let key_of = move |edge: Edge| if action_credit { StateKey::Contact(edge.0, edge.1) } else { StateKey::Relay(edge.0) };
        let mut strengths: OrdMap<StateKey, f64> = OrdMap::new();
        for &(edge, value) in trace {
            let key = key_of(edge);
            strengths.insert(key, pmax(strengths.get(&key).unwrap_or(0.0), value.abs()));
        }
        let keys = strengths.keys();
        let horizon = |s: &OutcomeState| if terminal { s.terminal_reward } else { s.intermediate_reward };
        let errors: Option<HashMap<StateKey, f64>> = if self.prediction_error {
            Some(keys.iter().map(|&k| (k, reward - horizon(&self.read_state(k)))).collect())
        } else {
            None
        };
        let mut bonuses: HashMap<StateKey, f64> = HashMap::new();
        if use_curiosity {
            let mut total = Vec::new();
            for &key in &keys {
                let strength = strengths.get(&key).unwrap();
                let mut s = self.read_state(key);
                let error = pmin(1.0, (reward - s.curiosity_prediction).abs());
                s.curiosity_prediction += 0.1 * pmin(1.0, strength) * (reward - s.curiosity_prediction);
                if s.curiosity_observations == 0 {
                    s.fast_error = error;
                    s.slow_error = error;
                } else {
                    s.fast_error += 0.2 * (error - s.fast_error);
                    s.slow_error += 0.02 * (error - s.slow_error);
                }
                s.curiosity_observations += 1;
                let signal = if self.curiosity == "novelty" {
                    1.0 / (s.curiosity_observations as f64).sqrt()
                } else {
                    pmax(0.0, s.slow_error - s.fast_error)
                };
                self.write_state(key, s);
                bonuses.insert(key, 0.08 * signal);
                total.push(0.08 * signal);
            }
            self.curiosity_total += psum(total.iter().copied()) / total.len() as f64;
            self.curiosity_outcomes += 1;
        }
        let aversive_now = self.aversive && (reward < 0.0 || self.symmetric);
        let mut totals: HashMap<Id, f64> = HashMap::new();
        let mut aversive_totals: HashMap<Id, f64> = HashMap::new();
        for &((source, target), value) in trace {
            *totals.entry(target).or_insert(0.0) += precision.get(&source).copied().unwrap_or(1.0) * pmax(1.0, value.abs());
            if aversive_now {
                let weight = if self.precision_aversive { precision[&source] } else { 1.0 };
                *aversive_totals.entry(target).or_insert(0.0) += weight * pmax(1.0, value);
            }
        }
        if let Some(errors) = &errors {
            for &key in &keys {
                let delta = errors[&key];
                let mut s = self.read_state(key);
                let change = 0.1 * pmin(1.0, strengths.get(&key).unwrap()) * delta;
                if terminal {
                    s.terminal_reward += change;
                } else {
                    s.intermediate_reward += change;
                }
                self.write_state(key, s);
            }
        }
        let mut updated = false;
        for &((source, target), value) in trace {
            let key = key_of((source, target));
            let mut delta = errors.as_ref().map_or(reward, |e| e[&key]);
            if self.aversive && reward < 0.0 {
                delta = pmin(0.0, delta);
            }
            delta += bonuses.get(&key).copied().unwrap_or(0.0);
            let mut change = 0.42 * delta * value * precision.get(&source).copied().unwrap_or(1.0) / pmax(1.0, totals[&target]);
            if aversive_now {
                let weight = if self.precision_aversive { precision[&source] } else { 1.0 };
                change += 0.42 * reward * value * weight / pmax(1.0, aversive_totals[&target]);
            }
            if self.value_plasticity {
                if !terminal {
                    continue;
                }
                let prediction = self.read_state(key).terminal_reward;
                let desired = pmax(0.012, pmin(LABILE_LIMIT, 0.12 + 0.12 * (prediction + bonuses.get(&key).copied().unwrap_or(0.0))));
                change = desired - self.lattice.nodes[source].link(target).unwrap().labile;
            }
            let modulation = self.lattice.learning_factor(source, target) * self.lattice.tag_factor(source, target);
            change *= modulation;
            if change == 0.0 {
                let link = self.lattice.nodes[source].link(target).unwrap();
                if self.value_plasticity && reward < 0.0 && link.stable > link.labile && modulation != 0.0 {
                    let contradiction = self.lattice.contradiction_factor(source, target, modulation);
                    if contradiction != 0.0 {
                        self.lattice.nodes[source].link_mut(target).unwrap().contradict(0.04 * contradiction);
                        self.dirty_insert((source, target));
                        updated = true;
                    }
                }
                continue;
            }
            {
                let link = self.lattice.nodes[source].link_mut(target).unwrap();
                link.labile = pmax(0.012, pmin(LABILE_LIMIT, link.labile + change));
            }
            let (stable, labile) = {
                let link = self.lattice.nodes[source].link(target).unwrap();
                (link.stable, link.labile)
            };
            if change < 0.0 && ((self.aversive && reward < 0.0) || stable > labile) {
                // More established contacts integrate contradictory experiences on a slower scale.
                let decay = if self.precision_aversive { 0.04 * precision[&source] } else { 0.04 };
                let contradiction = self.lattice.contradiction_factor(source, target, modulation);
                if contradiction != 0.0 {
                    self.lattice.nodes[source].link_mut(target).unwrap().contradict(decay * contradiction);
                }
            } else if change > 0.0 {
                let link = self.lattice.nodes[source].link_mut(target).unwrap();
                link.contradictions = (link.contradictions - 1).max(0);
                self.lattice.reinforce_context(source, target);
            }
            self.lattice.nodes[source].link_mut(target).unwrap().refresh_weight();
            self.dirty_insert((source, target));
            updated = true;
            let alternatives = if self.competitive { self.alternatives(source, target) } else { Vec::new() };
            if !alternatives.is_empty() {
                let alternative_change = -change / alternatives.len() as f64;
                for other in alternatives {
                    let factor = self.lattice.learning_factor(source, other) * self.lattice.tag_factor(source, other);
                    let adjusted = alternative_change * self.lattice.learning_factor(source, other) * self.lattice.tag_factor(source, other);
                    {
                        let alternative = self.lattice.nodes[source].link_mut(other).unwrap();
                        alternative.labile = pmax(0.012, pmin(LABILE_LIMIT, alternative.labile + adjusted));
                    }
                    let (stable, labile) = {
                        let alternative = self.lattice.nodes[source].link(other).unwrap();
                        (alternative.stable, alternative.labile)
                    };
                    if adjusted < 0.0 && stable > labile {
                        let contradiction = self.lattice.contradiction_factor(source, other, factor);
                        if contradiction != 0.0 {
                            self.lattice.nodes[source].link_mut(other).unwrap().contradict(0.04 * contradiction);
                        }
                    } else if adjusted > 0.0 {
                        let alternative = self.lattice.nodes[source].link_mut(other).unwrap();
                        alternative.contradictions = (alternative.contradictions - 1).max(0);
                    }
                    self.lattice.nodes[source].link_mut(other).unwrap().refresh_weight();
                    self.dirty_insert((source, other));
                }
            }
        }
        Ok(updated)
    }

    fn adapt_terminal_bias(&mut self, reward: f64) {
        let mut activity: HashMap<Id, f64> = HashMap::new();
        for ((_, target), value) in self.eligibility.iter() {
            let current = activity.get(&target).copied().unwrap_or(0.0);
            activity.insert(target, pmax(current, value));
        }
        let rate = if self.reward_homeostasis { 0.01 * pmin(1.0, reward.abs()) } else { 0.01 };
        for controller in self.controllers.clone() {
            let total = psum(controller.iter().map(|m| activity.get(m).copied().unwrap_or(0.0)));
            if total == 0.0 {
                continue;
            }
            let size = controller.len() as f64;
            for motor in controller {
                let share = activity.get(&motor).copied().unwrap_or(0.0) / total;
                let bias = self.motor_bias[&motor];
                let updated = if self.reward_homeostasis && reward > 0.0 {
                    bias - rate * share * pmax(0.0, bias)
                } else {
                    let change = rate * (share - 1.0 / size);
                    pmax(-size, pmin(size, bias + change))
                };
                self.motor_bias.insert(motor, updated);
            }
        }
    }

    pub fn feedback(&mut self, reward: f64, terminal: bool) -> Result<()> {
        if !reward.is_finite() {
            return err("reward must be finite");
        }
        if self.lattice.developing && self.lattice.reward.is_some() {
            let clock = self.lattice.context_clock;
            let mut system = self.lattice.reward.take().unwrap();
            let result = system.feedback(&mut self.lattice, reward, clock, terminal);
            let (learning, error, deferred) = (system.learning, system.last_prediction_error, system.last_deferred);
            self.lattice.reward = Some(system);
            self.reward_updates += result?;
            if deferred {
                // The decision chain continues; its comparison happens at the next decision.
                return Ok(());
            }
            if self.frustration_growth.is_some() {
                self.decision_drive.clear();
            }
            if self.conjunction_growth.is_some() && learning {
                self.grow_conjunction(error)?;
            }
            return Ok(());
        }
        let trace = self.eligibility.items();
        self.reward_updates += self.reward(&trace, reward, terminal, true)? as i64;
        if terminal {
            if self.terminal_homeostasis && reward != 0.0 {
                self.adapt_terminal_bias(reward);
            }
            self.eligibility.clear();
        }
        Ok(())
    }

    /// Reseed decision noise, as `brain.rng.seed(n)` does for matched frozen probes.
    pub fn seed_decisions(&mut self, seed: i128) {
        self.rng = PyRandom::new(seed);
    }

    /// Discard credit for an interrupted experience without inventing an outcome.
    pub fn cancel_pending_credit(&mut self) {
        self.eligibility.clear();
        if let Some(system) = self.lattice.reward.as_mut() {
            system.cancel_credit();
        }
        self.decision_edges.clear();
        self.decision_drive.clear();
    }

    pub fn reset_activity(&mut self) {
        self.lattice.reset_activity();
    }

    pub fn reset_action_recency(&mut self) {
        for motor in self.all_motors() {
            self.lattice.nodes[motor].action_recency = 0.0;
        }
    }

    pub fn start_episode(&mut self) {
        if self.recurrent_context {
            self.lattice.reset_activity();
        }
    }

    pub fn ablate_context(&mut self) {
        self.decision_drive.clear();
        self.reset_action_recency();
        self.lattice.reset_activity();
        self.lattice.reset_context();
    }

    pub fn ablate_associations(&mut self) -> Result<()> {
        if !self.associative {
            return err("association ablation requires associative recurrence");
        }
        let mut removed = Vec::new();
        for &position in &self.association_relays {
            let node = &mut self.lattice.nodes[position];
            let targets = std::mem::take(&mut node.association_targets);
            node.links.retain(|link| !targets.contains(&link.target));
            node.neighbours.retain(|t| !targets.contains(t));
            node.association_dirty.clear();
            removed.extend(targets.into_iter().map(|t| (position, t)));
        }
        if self.lattice.developing {
            self.lattice.discard_removed_contacts(&removed)?;
        }
        self.cancel_pending_credit();
        self.ablate_context();
        Ok(())
    }

    pub fn ablate_sequences(&mut self) -> Result<()> {
        let Some(mut prediction) = self.lattice.prediction.take() else {
            return err("sequence ablation requires prediction or replay circuitry");
        };
        let removed = prediction.ablate_sequences(&mut self.lattice);
        self.lattice.prediction = Some(prediction);
        self.lattice.discard_removed_contacts(&removed)
    }

    pub fn sleep(&mut self, compact: bool, min_idle_ticks: i64, max_weight: f64, max_channels: usize) -> Result<Option<SleepReport>> {
        if compact && self.associative {
            return err("sensory retirement is not supported with associative recurrent connections");
        }
        self.sleeps += 1;
        self.eligibility.clear();
        let mut dirty = self.take_dirty();
        dirty.sort_by_key(|&(s, t)| (self.lattice.pos(s), self.lattice.pos(t)));
        for (source, target) in dirty {
            self.consolidations += self.lattice.consolidate_reward_contact(source, target) as i64;
        }
        self.lattice.reset_activity();
        if self.associative {
            for position in self.association_relays.clone() {
                self.consolidations += self.lattice.nodes[position].consolidate_associations();
            }
            self.lattice.intrinsic_sleep();
        }
        if !compact {
            return Ok(None);
        }
        let motors: HashSet<Id> = self.all_motors().into_iter().collect();
        let mut incoming: HashMap<Id, HashSet<Id>> = HashMap::new();
        for (source, node) in self.lattice.nodes.iter().enumerate() {
            if !node.alive {
                continue;
            }
            for &target in node.neighbours.iter().chain(node.links.iter().map(|l| &l.target)) {
                incoming.entry(target).or_default().insert(source);
            }
        }
        let mut retired = 0;
        let mut removed: HashSet<Id> = HashSet::new();
        for (key, receptor) in self.shared_receptors.clone() {
            if retired >= max_channels {
                break;
            }
            if key.is_empty() {
                continue;
            }
            let copies = self.receptor_copies[&receptor].clone();
            let relays: Vec<Id> = copies.iter().map(|&c| self.lattice.id((-1, self.lattice.pos(c).1)).unwrap()).collect();
            let positions: HashSet<Id> = copies.iter().chain(relays.iter()).copied().collect();
            if positions.iter().any(|p| incoming.get(p).is_some_and(|s| s.iter().any(|x| !positions.contains(x)))) {
                continue;
            }
            if copies.iter().zip(&relays).any(|(&c, &r)| {
                let node = &self.lattice.nodes[c];
                node.neighbours != [r] || node.links.len() != 1 || node.links[0].target != r
            }) {
                continue;
            }
            let clock = self.lattice.context_clock;
            let unsafe_relay = relays.iter().any(|&r| {
                let node = &self.lattice.nodes[r];
                node.kind != Kind::Activity
                    || node.fixed_infrastructure
                    || clock - node.last_spike_tick < min_idle_ticks
                    || node.neighbours.iter().chain(node.links.iter().map(|l| &l.target)).any(|t| !motors.contains(t) && Some(*t) != node.self_recurrence)
                    || node.links.iter().any(|l| !l.plastic || pmax(pmax(l.weight.abs(), l.labile.abs()), l.stable.abs()) > max_weight)
            });
            if unsafe_relay {
                continue;
            }
            removed.extend(positions);
            self.shared_receptors.retain(|(k, _)| *k != key);
            self.shared_index.remove(&key);
            self.receptor_copies.remove(&receptor);
            for menu in 0..self.controllers.len() {
                self.receptors.remove(&(menu, key.clone()));
            }
            retired += 1;
        }
        if !removed.is_empty() {
            self.lattice.remove_nodes(&removed);
            let map = self.lattice.compact()?;
            self.remap_cells(&map);
        }
        let remaining = self.lattice.nodes.iter().filter(|n| n.alive).count();
        Ok(Some(SleepReport { retired_channels: retired, retired_nodes: removed.len(), remaining_nodes: remaining }))
    }

    /// Renumber brain-level cell references after the lattice released retired cells.
    fn remap_cells(&mut self, map: &[Option<Id>]) {
        let keep = |id: Id| map[id];
        let edge = |(s, t): Edge| Some((keep(s)?, keep(t)?));
        for controller in self.controllers.iter_mut() {
            *controller = controller.iter().map(|&id| keep(id).expect("motors are never retired")).collect();
        }
        self.receptors = self.receptors.drain().filter_map(|(k, id)| keep(id).map(|id| (k, id))).collect();
        self.shared_receptors = self.shared_receptors.drain(..).filter_map(|(k, id)| keep(id).map(|id| (k, id))).collect();
        self.shared_index = self.shared_index.drain().filter_map(|(k, id)| keep(id).map(|id| (k, id))).collect();
        self.receptor_copies = self.receptor_copies.drain()
            .filter_map(|(id, copies)| keep(id).map(|id| (id, copies.iter().filter_map(|&c| keep(c)).collect())))
            .collect();
        self.motor_bias = self.motor_bias.drain().filter_map(|(id, v)| keep(id).map(|id| (id, v))).collect();
        let mut eligibility = OrdMap::new();
        for (e, v) in self.eligibility.iter() {
            if let Some(e) = edge(e) {
                eligibility.insert(e, v);
            }
        }
        self.eligibility = eligibility;
        self.dirty = self.dirty.drain().filter_map(edge).collect();
        self.decision_edges = self.decision_edges.drain(..).filter_map(edge).collect();
        let mut drive = OrdMap::new();
        for (id, v) in self.decision_drive.iter() {
            if let Some(id) = keep(id) {
                drive.insert(id, v);
            }
        }
        self.decision_drive = drive;
        self.exposures = self.exposures.drain().filter_map(|(id, v)| keep(id).map(|id| (id, v))).collect();
        for list in [&mut self.association_relays, &mut self.interneurons, &mut self.memory_cells,
                     &mut self.conjunction_cells, &mut self.last_decision_sources] {
            *list = list.iter().filter_map(|&id| keep(id)).collect();
        }
    }

    pub fn network_size(&self) -> (usize, usize) {
        let alive = self.lattice.nodes.iter().filter(|n| n.alive);
        let (mut neurons, mut synapses) = (0, 0);
        for node in alive {
            neurons += 1;
            synapses += node.links.len();
        }
        (neurons, synapses)
    }
}
