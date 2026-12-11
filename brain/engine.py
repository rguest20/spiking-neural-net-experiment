"""Python interface to the Rust brain engine.

``RustSpikingBrain`` accepts the same construction options as the Python
reference ``SpikingBrain`` and exposes the same experience interface:
observations (``sense``/``choose``), available action groups, elapsed time
(``advance``) and outcomes (``feedback``). All neural state lives in Rust.

Read-only diagnostics (``snapshot``, ``network_size``, ``counters``) are
scientific instrumentation. The ``ablate_*``/``reset_*`` methods are explicit
research interventions and must not be used by ordinary environments.
"""

from math import isfinite
from numbers import Real

from .options import (CONTEXT_MODES, CREDIT_MODES, CURIOSITY_MODES, EXPLORATION_MODES, INTEGRATED_OPTIONS,
                      PLASTICITY_MODES, PREVIOUS_DEFAULTS, SYSTEMS)
from .research import DecisionNoise, Research

try:
    import spikebrain_engine as _native
except ImportError:  # pragma: no cover - exercised only without the built extension
    _native = None

_UNSET = object()


def available() -> bool:
    """Whether the compiled Rust engine is importable."""
    return _native is not None


def _real(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def resolve_options(menus, seed, *, relay_copies=1, recurrent_context=False, associative=False, systems=(),
                    reward_pairing_decay=0.5, reward_tag_capture=1.0, reward_reconsolidation=True,
                    dendritic_branches=1,
                    dendritic_competence_threshold=0.0,
                    dendritic_require_volatility=False,
                    synaptic_inertia=None, competence_gated_inertia=None, synaptic_asymmetry=None, synaptic_soft_bounds=False,
                    synaptic_error_release=False, temporal_context=None, uncertainty_pause=None,
                    context_gated_plasticity=None, event_uncertainty=None,
                    context_protected_contradiction=False,
                    failed_action_brake=None, failed_action_decay=None, failed_action_clear_on_reward=_UNSET,
                    ignore_terminal_flag=False,
                    endogenous_omission_threshold=0.0,
                    endogenous_peak_drop_threshold=0.0,
                    endogenous_consecutive_omissions=0,
                    endogenous_omissions_require_same_action=_UNSET,
                    failure_jitter_gain=None,
                    vte_lookahead=_UNSET, spiking_vte=False, vte_max_depth=_UNSET, vte_rollout_depth=_UNSET,
                    vte_value_gain=_UNSET, vte_change_gain=_UNSET,
                    forward_model_rate=0.15, vte_habit_attenuation=_UNSET,
                    vte_stall_uncertainty=False, tonic_motor_drive=False,
                    subgoal_dopamine_gain=0.0,
                    cue_triggered_replay=False, cue_replay_ticks=4, cue_replay_cooldown=16,
                    cue_replay_stabilization=0.002,
                    readout_decay=None, predictive_associations=True, inhibitory_readout=None,
                    bias_credit=True, reward_alarm_gain=0.0, surprise_exploration=0.0,
                    surprise_mode="volatility", reward_fast_gain=None, reward_fast_volatility=False,
                    conjunctions=None, reward_attention=None, conjunction_fast_consolidation=None,
                    sensory_memory=None, memory_action_reset=None, reward_td=False, td_discount=1.0,
                    novelty_gain=0.0, novelty_value=True, frustration_gain=0.0, frustration_decay=0.95,
                    frustration_mode="suppress", learned_memory_release=False, memory_keep_refresh=False,
                    memory_release_scope="global", local_gate_noise="bounded", plasticity="baseline",
                    curiosity="none", credit="relay", exploration="standard", context_mode="off",
                    action_recency_gain=1.0, action_recency_decay=0.9) -> dict:
    """Validate options exactly as ``SpikingBrain`` does and return the engine configuration."""
    if not menus or any(not menu or len(set(menu)) != len(menu) for menu in menus):
        raise ValueError("menus must be nonempty and contain distinct actions")
    if len(set(menus)) != len(menus):
        raise ValueError("menus must be distinct")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if isinstance(relay_copies, bool) or not isinstance(relay_copies, int) or relay_copies < 1:
        raise ValueError("relay_copies must be a positive integer")
    if not isinstance(recurrent_context, bool):
        raise ValueError("recurrent_context must be a boolean")
    if not isinstance(associative, bool):
        raise ValueError("associative must be a boolean")
    if (not isinstance(systems, tuple) or any(system not in SYSTEMS for system in systems)
            or len(set(systems)) != len(systems)):
        raise ValueError(f"systems must be a tuple of distinct names from {SYSTEMS}")
    associative = associative or bool(systems)
    vte_referee_default = associative and {"reward", "prediction"} <= set(systems)
    if not isinstance(learned_memory_release, bool):
        raise ValueError("learned_memory_release must be a boolean")
    if memory_release_scope not in ("global", "local"):
        raise ValueError("memory_release_scope must be 'global' or 'local'")
    if memory_release_scope == "local" and not learned_memory_release:
        raise ValueError("local release requires a learned release gate")
    if local_gate_noise not in ("bounded", "gumbel"):
        raise ValueError("local_gate_noise must be 'bounded' or 'gumbel'")
    if local_gate_noise != "bounded" and memory_release_scope != "local":
        raise ValueError("local_gate_noise requires local release")
    if not isinstance(memory_keep_refresh, bool) or (memory_keep_refresh and not learned_memory_release):
        raise ValueError("memory_keep_refresh requires a learned release gate")
    if learned_memory_release:
        if memory_action_reset is not None and memory_action_reset is not False:
            raise ValueError("learned release replaces fixed memory action reset")
        memory_action_reset = False
    integrated = {"inhibitory_readout": inhibitory_readout, "conjunctions": conjunctions,
                  "reward_attention": reward_attention, "reward_fast_gain": reward_fast_gain,
                  "conjunction_fast_consolidation": conjunction_fast_consolidation,
                  "sensory_memory": sensory_memory, "memory_action_reset": memory_action_reset}
    for name, value in integrated.items():
        if value is None:
            integrated[name] = INTEGRATED_OPTIONS[name] if "reward" in systems else PREVIOUS_DEFAULTS[name]
    inhibitory_readout = integrated["inhibitory_readout"]
    conjunctions = integrated["conjunctions"]
    reward_attention = integrated["reward_attention"]
    reward_fast_gain = integrated["reward_fast_gain"]
    conjunction_fast_consolidation = integrated["conjunction_fast_consolidation"]
    sensory_memory = integrated["sensory_memory"]
    memory_action_reset = integrated["memory_action_reset"]
    # Omitted stability options follow the same fallback. Promoted gates that an explicit
    # choice would make invalid (temporal context with asymmetric inertia, context-gated
    # plasticity without context) fall back to their previous, disabled values instead.
    defaults = INTEGRATED_OPTIONS if "reward" in systems else PREVIOUS_DEFAULTS
    if endogenous_omissions_require_same_action is _UNSET:
        endogenous_omissions_require_same_action = defaults["endogenous_omissions_require_same_action"]
    if synaptic_asymmetry is None:
        synaptic_asymmetry = defaults["synaptic_asymmetry"]
    gates = PREVIOUS_DEFAULTS if synaptic_asymmetry is True else defaults
    if temporal_context is None:
        temporal_context = gates["temporal_context"]
    if uncertainty_pause is None:
        uncertainty_pause = gates["uncertainty_pause"]
    if context_gated_plasticity is None:
        context_gated_plasticity = gates["context_gated_plasticity"] if temporal_context is True else False
    synaptic_inertia = defaults["synaptic_inertia"] if synaptic_inertia is None else synaptic_inertia
    if competence_gated_inertia is None:
        competence_gated_inertia = defaults["competence_gated_inertia"]
    event_uncertainty = defaults["event_uncertainty"] if event_uncertainty is None else event_uncertainty
    failed_action_brake = defaults["failed_action_brake"] if failed_action_brake is None else failed_action_brake
    if failed_action_decay is None:
        failed_action_decay = 0.985 if vte_referee_default else defaults["failed_action_decay"]
    failure_jitter_gain = defaults["failure_jitter_gain"] if failure_jitter_gain is None else failure_jitter_gain
    if failed_action_clear_on_reward is _UNSET:
        failed_action_clear_on_reward = vte_referee_default
    if not isinstance(ignore_terminal_flag, bool):
        raise ValueError("ignore_terminal_flag must be a boolean")
    if not _real(endogenous_omission_threshold) or endogenous_omission_threshold < 0.0:
        raise ValueError("endogenous_omission_threshold must be finite and nonnegative")
    if not _real(endogenous_peak_drop_threshold) or endogenous_peak_drop_threshold < 0.0:
        raise ValueError("endogenous_peak_drop_threshold must be finite and nonnegative")
    if (isinstance(endogenous_consecutive_omissions, bool)
            or not isinstance(endogenous_consecutive_omissions, int)
            or not 0 <= endogenous_consecutive_omissions <= 2**32 - 1):
        raise ValueError("endogenous_consecutive_omissions must be an unsigned 32-bit integer")
    if vte_lookahead is _UNSET:
        vte_lookahead = vte_referee_default
    if vte_max_depth is _UNSET:
        vte_max_depth = 6 if vte_referee_default else 1
    if vte_rollout_depth is _UNSET:
        vte_rollout_depth = 2 if vte_referee_default else 1
    if vte_value_gain is _UNSET:
        vte_value_gain = 1.0 if vte_referee_default else 0.0
    if vte_change_gain is _UNSET:
        vte_change_gain = 0.5 if vte_referee_default else 0.0
    if vte_habit_attenuation is _UNSET:
        vte_habit_attenuation = 0.7 if vte_referee_default and vte_lookahead else 0.0
    if reward_pairing_decay is not None and (not _real(reward_pairing_decay) or not 0 <= reward_pairing_decay <= 1):
        raise ValueError("reward_pairing_decay must be None or finite and in [0, 1]")
    if not _real(reward_tag_capture) or not 0 <= reward_tag_capture <= 1:
        raise ValueError("reward_tag_capture must be finite and in [0, 1]")
    if not isinstance(reward_reconsolidation, bool):
        raise ValueError("reward_reconsolidation must be a boolean")
    if (isinstance(dendritic_branches, bool) or not isinstance(dendritic_branches, int)
            or not 1 <= dendritic_branches <= 8):
        raise ValueError("dendritic_branches must be an integer in 1..=8")
    if dendritic_branches > 1 and "reward" not in systems:
        raise ValueError("multiple dendritic branches require the neural reward system")
    if not _real(dendritic_competence_threshold) or not 0.0 <= dendritic_competence_threshold <= 1.0:
        raise ValueError("dendritic_competence_threshold must be finite and in [0, 1]")
    if not isinstance(dendritic_require_volatility, bool):
        raise ValueError("dendritic_require_volatility must be a boolean")
    if not isinstance(tonic_motor_drive, bool):
        raise ValueError("tonic_motor_drive must be a boolean")
    if not _real(synaptic_inertia) or synaptic_inertia < 0:
        raise ValueError("synaptic_inertia must be finite and nonnegative")
    if synaptic_inertia and "reward" not in systems:
        raise ValueError("synaptic inertia requires the neural reward system")
    if not isinstance(competence_gated_inertia, bool):
        raise ValueError("competence_gated_inertia must be a boolean")
    if not isinstance(context_gated_plasticity, bool):
        raise ValueError("context_gated_plasticity must be a boolean")
    if context_gated_plasticity and not temporal_context:
        raise ValueError("context-gated plasticity requires temporal context")
    if not isinstance(context_protected_contradiction, bool):
        raise ValueError("context_protected_contradiction must be a boolean")
    if context_protected_contradiction and not temporal_context:
        raise ValueError("context-protected contradiction requires temporal context")
    if not _real(failed_action_brake) or failed_action_brake < 0:
        raise ValueError("failed_action_brake must be finite and nonnegative")
    if not _real(failed_action_decay) or not 0 <= failed_action_decay <= 1:
        raise ValueError("failed_action_decay must be finite and in [0, 1]")
    if not isinstance(failed_action_clear_on_reward, bool):
        raise ValueError("failed_action_clear_on_reward must be a boolean")
    if failed_action_clear_on_reward and "reward" not in systems:
        raise ValueError("positive-reward brake reset requires the neural reward system")
    if not _real(failure_jitter_gain) or not 0 <= failure_jitter_gain <= 1:
        raise ValueError("failure_jitter_gain must be finite and in [0, 1]")
    if (failed_action_brake > 0 or failure_jitter_gain > 0) and "reward" not in systems:
        raise ValueError("failed-action working memory requires the neural reward system")
    if not isinstance(vte_lookahead, bool):
        raise ValueError("vte_lookahead must be a boolean")
    if not isinstance(vte_stall_uncertainty, bool):
        raise ValueError("vte_stall_uncertainty must be a boolean")
    if not isinstance(endogenous_omissions_require_same_action, bool):
        raise ValueError("endogenous_omissions_require_same_action must be a boolean")
    if not isinstance(spiking_vte, bool):
        raise ValueError("spiking_vte must be a boolean")
    if spiking_vte and not vte_lookahead:
        raise ValueError("spiking_vte requires VTE lookahead")
    if isinstance(vte_max_depth, bool) or not isinstance(vte_max_depth, int) or not 1 <= vte_max_depth <= 12:
        raise ValueError("vte_max_depth must be an integer in 1..=12")
    if isinstance(vte_rollout_depth, bool) or not isinstance(vte_rollout_depth, int) or not 1 <= vte_rollout_depth <= 12:
        raise ValueError("vte_rollout_depth must be an integer in 1..=12")
    if not isinstance(cue_triggered_replay, bool):
        raise ValueError("cue_triggered_replay must be a boolean")
    if isinstance(cue_replay_ticks, bool) or not isinstance(cue_replay_ticks, int) or not 1 <= cue_replay_ticks <= 16:
        raise ValueError("cue_replay_ticks must be an integer in 1..=16")
    if isinstance(cue_replay_cooldown, bool) or not isinstance(cue_replay_cooldown, int) or cue_replay_cooldown < 1:
        raise ValueError("cue_replay_cooldown must be an integer >= 1")
    if not _real(cue_replay_stabilization) or cue_replay_stabilization < 0:
        raise ValueError("cue_replay_stabilization must be finite and nonnegative")
    if cue_triggered_replay and (not associative or "replay" not in systems):
        raise ValueError("cue-triggered replay requires associative mode and replay system")
    for name, value in (("vte_value_gain", vte_value_gain), ("vte_change_gain", vte_change_gain)):
        if not _real(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if not _real(forward_model_rate) or not 0 <= forward_model_rate <= 1:
        raise ValueError("forward_model_rate must be finite and in [0, 1]")
    if not _real(vte_habit_attenuation) or not 0 <= vte_habit_attenuation <= 1:
        raise ValueError("vte_habit_attenuation must be finite and in [0, 1]")
    if vte_habit_attenuation > 0 and not vte_lookahead:
        raise ValueError("vte_habit_attenuation requires VTE lookahead")
    if vte_lookahead and not {"reward", "prediction"} <= set(systems):
        raise ValueError("VTE lookahead requires the reward and prediction systems")
    if not _real(subgoal_dopamine_gain) or subgoal_dopamine_gain < 0:
        raise ValueError("subgoal_dopamine_gain must be finite and nonnegative")
    if subgoal_dopamine_gain > 0 and not ({"reward", "prediction"} <= set(systems) and reward_td is True):
        raise ValueError("subgoal dopamine requires the reward and prediction systems and temporal-difference learning")
    if subgoal_dopamine_gain > 0 and not vte_lookahead:
        raise ValueError("subgoal dopamine reads forward-model precision, which requires VTE lookahead")
    if not isinstance(event_uncertainty, bool):
        raise ValueError("event_uncertainty must be a boolean")
    if not isinstance(synaptic_asymmetry, bool):
        raise ValueError("synaptic_asymmetry must be a boolean")
    if synaptic_asymmetry and (not synaptic_inertia or "reward" not in systems):
        raise ValueError("synaptic asymmetry requires positive inertia and the neural reward system")
    if not isinstance(synaptic_soft_bounds, bool):
        raise ValueError("synaptic_soft_bounds must be a boolean")
    if synaptic_soft_bounds and not synaptic_asymmetry:
        raise ValueError("synaptic_soft_bounds requires synaptic_asymmetry")
    if not isinstance(synaptic_error_release, bool):
        raise ValueError("synaptic_error_release must be a boolean")
    if synaptic_error_release and not synaptic_asymmetry:
        raise ValueError("synaptic_error_release requires synaptic_asymmetry")
    for name, enabled in (("temporal_context", temporal_context), ("uncertainty_pause", uncertainty_pause)):
        if not isinstance(enabled, bool):
            raise ValueError(f"{name} must be a boolean")
        if enabled and ("reward" not in systems or synaptic_asymmetry):
            raise ValueError(f"{name} requires symmetric neural reward learning")
    if readout_decay is not None and (not _real(readout_decay) or not 0 < readout_decay < 1):
        raise ValueError("readout_decay must be None or finite and in (0, 1)")
    if readout_decay is not None and not (associative or systems):
        raise ValueError("slow readout currents require associative recurrence")
    if not isinstance(predictive_associations, bool):
        raise ValueError("predictive_associations must be a boolean")
    predictive_associations = predictive_associations and (associative or bool(systems))
    if not isinstance(inhibitory_readout, bool):
        raise ValueError("inhibitory_readout must be a boolean")
    if inhibitory_readout and "reward" not in systems:
        raise ValueError("inhibitory readout learns only through the neural reward system")
    if not isinstance(bias_credit, bool):
        raise ValueError("bias_credit must be a boolean")
    if not _real(reward_alarm_gain) or reward_alarm_gain < 0:
        raise ValueError("reward_alarm_gain must be finite and nonnegative")
    if not _real(surprise_exploration) or surprise_exploration < 0:
        raise ValueError("surprise_exploration must be finite and nonnegative")
    if surprise_exploration and "reward" not in systems:
        raise ValueError("surprise-scaled exploration needs neural prediction errors")
    if surprise_mode not in ("volatility", "absolute"):
        raise ValueError("surprise_mode must be 'volatility' or 'absolute'")
    if not _real(reward_fast_gain) or reward_fast_gain < 0:
        raise ValueError("reward_fast_gain must be finite and nonnegative")
    if not isinstance(reward_fast_volatility, bool):
        raise ValueError("reward_fast_volatility must be a boolean")
    if not isinstance(conjunctions, bool):
        raise ValueError("conjunctions must be a boolean")
    if conjunctions and "reward" not in systems:
        raise ValueError("conjunction growth is driven by neural prediction errors")
    if not isinstance(reward_attention, bool):
        raise ValueError("reward_attention must be a boolean")
    if not _real(conjunction_fast_consolidation) or not 0 <= conjunction_fast_consolidation <= 1:
        raise ValueError("conjunction_fast_consolidation must be finite and in [0, 1]")
    if isinstance(sensory_memory, bool) or not isinstance(sensory_memory, int) or sensory_memory < 0:
        raise ValueError("sensory_memory must be a nonnegative integer hold window")
    if not isinstance(memory_action_reset, bool):
        raise ValueError("memory_action_reset must be a boolean")
    if sensory_memory and "reward" not in systems:
        raise ValueError("sensory memory readout learns through the neural reward system")
    if learned_memory_release and not sensory_memory:
        raise ValueError("learned release requires sensory memory")
    if not isinstance(reward_td, bool):
        raise ValueError("reward_td must be a boolean")
    if reward_td and "reward" not in systems:
        raise ValueError("temporal-difference learning needs the neural reward system")
    if not _real(novelty_gain) or novelty_gain < 0:
        raise ValueError("novelty_gain must be finite and nonnegative")
    if novelty_gain and not reward_td:
        raise ValueError("novelty enters learning through the temporal-difference error")
    if not _real(td_discount) or not 0 <= td_discount <= 1:
        raise ValueError("td_discount must be finite and in [0, 1]")
    if not isinstance(novelty_value, bool):
        raise ValueError("novelty_value must be a boolean")
    if not _real(frustration_gain) or frustration_gain < 0:
        raise ValueError("frustration_gain must be finite and nonnegative")
    if frustration_gain and not reward_td:
        raise ValueError("frustration compares temporal-difference errors with expectations")
    if not _real(frustration_decay) or not 0 < frustration_decay < 1:
        raise ValueError("frustration_decay must be finite and in (0, 1)")
    if frustration_mode not in ("suppress", "growth", "attention"):
        raise ValueError("frustration_mode must be suppress, growth or attention")
    if frustration_gain and frustration_mode != "suppress" and not conjunctions:
        raise ValueError("frustration-driven growth requires conjunctions")
    if associative and recurrent_context:
        raise ValueError("associative recurrence and relay self-recurrence are separate experiments")
    # CooperativeBrain options
    if plasticity not in PLASTICITY_MODES:
        raise ValueError(f"unknown plasticity mode {plasticity!r}")
    if curiosity not in CURIOSITY_MODES:
        raise ValueError(f"unknown curiosity mode {curiosity!r}")
    if credit not in CREDIT_MODES or exploration not in EXPLORATION_MODES:
        raise ValueError("unknown credit or exploration mode")
    if isinstance(action_recency_gain, bool) or not isfinite(action_recency_gain) or action_recency_gain <= 0:
        raise ValueError("action recency gain must be finite and positive")
    if (isinstance(action_recency_decay, bool) or not isfinite(action_recency_decay)
            or not 0 < action_recency_decay < 1):
        raise ValueError("action recency decay must be finite and in (0, 1)")
    if plasticity == "covariance" and credit != "relay":
        raise ValueError("covariance eligibility requires relay-centered reward credit")
    if plasticity == "value" and credit != "action":
        raise ValueError("value plasticity requires action-conditioned reward credit")
    if context_mode not in CONTEXT_MODES:
        raise ValueError(f"unknown context mode {context_mode!r}")
    return {
        "seed": seed, "menus": [len(menu) for menu in menus],
        "plasticity": plasticity, "curiosity": curiosity, "credit": credit, "exploration": exploration,
        "context_mode": context_mode, "action_recency_gain": float(action_recency_gain),
        "action_recency_decay": float(action_recency_decay), "relay_copies": relay_copies,
        "recurrent_context": recurrent_context, "associative": associative, "systems": list(systems),
        "reward_pairing_decay": None if reward_pairing_decay is None else float(reward_pairing_decay),
        "reward_tag_capture": float(reward_tag_capture), "reward_reconsolidation": reward_reconsolidation,
        "dendritic_branches": dendritic_branches,
        "dendritic_competence_threshold": float(dendritic_competence_threshold),
        "dendritic_require_volatility": dendritic_require_volatility,
        "synaptic_inertia": float(synaptic_inertia),
        "competence_gated_inertia": competence_gated_inertia,
        "synaptic_asymmetry": synaptic_asymmetry,
        "synaptic_soft_bounds": synaptic_soft_bounds,
        "synaptic_error_release": synaptic_error_release,
        "temporal_context": temporal_context, "uncertainty_pause": uncertainty_pause,
        "context_gated_plasticity": context_gated_plasticity,
        "event_uncertainty": event_uncertainty,
        "context_protected_contradiction": context_protected_contradiction,
        "failed_action_brake": float(failed_action_brake),
        "failed_action_decay": float(failed_action_decay),
        "failed_action_clear_on_reward": failed_action_clear_on_reward,
        "ignore_terminal_flag": ignore_terminal_flag,
        "endogenous_omission_threshold": float(endogenous_omission_threshold),
        "endogenous_peak_drop_threshold": float(endogenous_peak_drop_threshold),
        "endogenous_consecutive_omissions": endogenous_consecutive_omissions,
        "endogenous_omissions_require_same_action": endogenous_omissions_require_same_action,
        "failure_jitter_gain": float(failure_jitter_gain),
        "vte_lookahead": vte_lookahead, "spiking_vte": spiking_vte,
        "vte_value_gain": float(vte_value_gain),
        "vte_max_depth": vte_max_depth,
        "vte_rollout_depth": vte_rollout_depth,
        "vte_change_gain": float(vte_change_gain), "forward_model_rate": float(forward_model_rate),
        "vte_habit_attenuation": float(vte_habit_attenuation),
        "vte_stall_uncertainty": vte_stall_uncertainty,
        "tonic_motor_drive": tonic_motor_drive,
        "subgoal_dopamine_gain": float(subgoal_dopamine_gain),
        "cue_triggered_replay": cue_triggered_replay,
        "cue_replay_ticks": cue_replay_ticks,
        "cue_replay_cooldown": cue_replay_cooldown,
        "cue_replay_stabilization": float(cue_replay_stabilization),
        "readout_decay": None if readout_decay is None else float(readout_decay),
        "predictive_associations": predictive_associations, "inhibitory_readout": inhibitory_readout,
        "bias_credit": bias_credit, "reward_alarm_gain": float(reward_alarm_gain),
        "surprise_exploration": float(surprise_exploration), "surprise_mode": surprise_mode,
        "reward_fast_gain": float(reward_fast_gain), "reward_fast_volatility": reward_fast_volatility,
        "conjunctions": conjunctions, "reward_attention": reward_attention,
        "conjunction_fast_consolidation": float(conjunction_fast_consolidation),
        "sensory_memory": sensory_memory, "memory_action_reset": memory_action_reset,
        "reward_td": reward_td, "td_discount": float(td_discount), "novelty_gain": float(novelty_gain),
        "novelty_value": novelty_value, "frustration_gain": float(frustration_gain),
        "frustration_decay": float(frustration_decay), "frustration_mode": frustration_mode,
        "learned_memory_release": learned_memory_release, "memory_keep_refresh": memory_keep_refresh,
        "memory_release_scope": memory_release_scope, "local_gate_noise": local_gate_noise,
    }


def _features(features) -> list[str]:
    values = list(features)
    if any(not isinstance(feature, str) for feature in values):
        raise TypeError("the Rust engine encodes string features only")
    return values


class RustSpikingBrain:
    """A ``SpikingBrain`` whose neural state and learning run in the Rust engine."""

    engine = "rust"

    def __init__(self, menus, seed, **options):
        if _native is None:
            raise ImportError("spikebrain_engine is not built; run `maturin develop --release` in engine/")
        menus = tuple(tuple(menu) for menu in menus)
        self._config = resolve_options(menus, seed, **options)
        self._native = _native.Engine(self._config)
        self._menus: list[tuple] = list(menus)
        self._menu_index = {menu: index for index, menu in enumerate(menus)}
        for name in ("relay_copies", "recurrent_context", "associative", "systems", "inhibitory_readout",
                     "sensory_memory", "memory_action_reset", "learned_memory_release", "memory_keep_refresh",
                     "memory_release_scope", "readout_decay", "bias_credit", "reward_td", "curiosity"):
            setattr(self, name, self._config[name] if name != "systems" else tuple(self._config[name]))
        self.context_mode = self._config["context_mode"]
        self.plasticity_mode = self._config["plasticity"]
        self.credit_mode = self._config["credit"]
        self.exploration_mode = self._config["exploration"]

    def config_toml(self) -> str:
        """Return the resolved construction options for reproducible experiment logs."""
        return self._native.config_toml()

    # ----- ordinary experience interface ---------------------------------

    @property
    def menus(self) -> tuple:
        return tuple(self._menus)

    def _menu(self, menu) -> int:
        try:
            return self._menu_index[tuple(menu)]
        except KeyError:
            raise KeyError(menu) from None

    def _channel_keys(self, features):
        """Sensory channel keys for an observation; None selects the growing shared encoder.

        Overriding this declares a fixed sensory-encoding control (for example
        hashed channels). Such brains present only preallocated channels and
        cannot use compact sensory retirement.
        """
        return None

    def sense(self, features, menu, *, learn: bool) -> None:
        """Present an observation without selecting an action."""
        keys = self._channel_keys(frozenset(features))
        if keys is None:
            self._native.sense(_features(features), self._menu(menu), bool(learn))
        else:
            self._native.sense_keys([list(key) for key in keys], self._menu(menu), bool(learn))

    def choose(self, features, menu, *, learn: bool):
        index = self._menu(menu)
        keys = self._channel_keys(frozenset(features))
        if keys is None:
            action = self._native.choose(_features(features), index, bool(learn))
        else:
            action = self._native.choose_keys([list(key) for key in keys], index, bool(learn))
        return None if action is None else self._menus[index][action]

    def motor_step(self, menu, *, learn: bool):
        index = self._menu(menu)
        action = self._native.motor_step(index, bool(learn))
        return None if action is None else self._menus[index][action]

    def advance(self, menu, ticks: int, *, learn: bool) -> None:
        """Advance unobserved time while suppressing motor activity."""
        if isinstance(ticks, bool) or not isinstance(ticks, int) or ticks < 0:
            raise ValueError("ticks must be a nonnegative integer")
        self._menu(menu)
        self._native.advance(ticks, bool(learn))

    def feedback(self, reward: float, *, terminal: bool) -> None:
        """Report an observed outcome.

        With temporal-difference learning, a non-terminal outcome is credited at
        the next decision (``reward + discount * V(next) - V(previous)``); a
        terminal outcome closes the decision chain.
        """
        self._native.feedback(float(reward), bool(terminal))

    def register_action_group(self, menu) -> None:
        """Add available effectors without replacing the existing lattice or its learned synapses."""
        menu = tuple(menu)
        if not menu or len(set(menu)) != len(menu):
            raise ValueError("an action group must contain distinct actions")
        if menu in self._menu_index:
            return
        self._menu_index[menu] = self._native.register_action_group(len(menu))
        self._menus.append(menu)

    def start_episode(self) -> None:
        """Start an episode and clear any transient failed-action brake."""
        self._native.start_episode()

    def cancel_pending_credit(self) -> None:
        """Discard credit for an interrupted experience without inventing an outcome.

        Clears reward-credit traces, including neural actor tags, and closes any
        open temporal-difference decision chain.
        """
        self._native.cancel_pending_credit()

    def sleep(self, *, compact: bool = False, min_idle_ticks: int = 1000, max_weight: float = 0.04,
              max_channels: int = 8):
        if not isinstance(compact, bool):
            raise ValueError("compact must be a boolean")
        if compact and type(self)._channel_keys is not RustSpikingBrain._channel_keys:
            raise ValueError("retirement requires the regrowing shared sensory encoder")
        for name, value in (("min_idle_ticks", min_idle_ticks), ("max_channels", max_channels)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not _real(max_weight) or not 0 <= max_weight <= 0.65:
            raise ValueError("max_weight must be finite and in [0, 0.65]")
        report = self._native.sleep(compact, min_idle_ticks, float(max_weight), max_channels)
        if report is None:
            return None
        retired, nodes, remaining = report
        return {"retired_channels": retired, "retired_nodes": nodes, "remaining_nodes": remaining}

    # ----- explicit research interventions --------------------------------

    @property
    def rng(self) -> DecisionNoise:
        """Decision noise for matched frozen probes: ``seed``, ``getstate`` and ``setstate``."""
        return DecisionNoise(self._native)

    @property
    def research(self) -> Research:
        """Instrumentation and explicit interventions; never part of the environment interface."""
        return Research(self)

    def reset_activity(self) -> None:
        """Clear transient neural activity without changing learned synapses."""
        self._native.reset_activity()

    def reset_action_recency(self) -> None:
        self._native.reset_action_recency()

    def ablate_context(self) -> None:
        """Remove transient and contextual activity without changing learned synapses."""
        self._native.ablate_context()

    def ablate_associations(self) -> None:
        """Lesion all recurrent associative contacts for an explicit experimental control."""
        self._native.ablate_associations()

    def ablate_sequences(self) -> None:
        """An explicit frozen-evaluation intervention, not an environment action."""
        self._native.ablate_sequences()

    # ----- read-only diagnostics -------------------------------------------

    def snapshot(self) -> dict:
        return self._native.snapshot()

    def network_size(self) -> tuple[int, int]:
        return self._native.network_size()

    def counters(self) -> dict:
        return self._native.counters()

    def spikes(self) -> list:
        return self._native.spikes()

    def last_motor_drive(self, menu) -> dict:
        """Drive each action's motor received on the last tick."""
        index = self._menu(menu)
        return dict(zip(self._menus[index], self._native.last_motor_drive(index)))

    def forward_prediction(self, menu) -> dict:
        """Read-only covert rollout: each action's predicted next activation per sensory channel key."""
        index = self._menu(menu)
        keys = {(-1, sensor[1]): key for key, sensor in self._native.r_brain()["shared_receptors"]}
        return {action: {keys.get(relay, relay): activation for relay, activation in relays}
                for action, relays in zip(self._menus[index], self._native.forward_prediction(index), strict=True)}

    def forward_precision(self) -> dict:
        """Read-only forward-model precision, 1 / (1 + 8 * squared-error EMA), per sensory channel key."""
        keys = {(-1, sensor[1]): key for key, sensor in self._native.r_brain()["shared_receptors"]}
        return {keys.get(relay, relay): precision for relay, precision in self._native.forward_precision()}

    def motor_positions(self, menu) -> list:
        return self._native.motors(self._menu(menu))

    def __getattr__(self, name):
        if name in ("decisions", "sleeps", "consolidations", "reward_updates", "curiosity_total",
                    "curiosity_outcomes", "last_tied", "last_quiet", "last_exploratory", "expectation"):
            return self._native.counters()[name]
        if name == "lattice":
            raise AttributeError("the Rust engine keeps neural state private; use snapshot() or "
                                 "brain.diagnostics for read-only instrumentation")
        raise AttributeError(name)
