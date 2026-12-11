"""Names and defaults of the brain's construction options."""

from copy import deepcopy
from pathlib import Path
import re
import tomllib

SYSTEMS = ("short-term", "reward", "replay", "prediction")
# Stability and failed-action options before the generalization tournament: no inertia,
# no temporal context or uncertainty pause, and no failed-action brake or jitter.
STABILITY_PREVIOUS = {
    "dendritic_branches": 1,
    "dendritic_competence_threshold": 0.0,
    "dendritic_require_volatility": False,
    "synaptic_inertia": 0.0,
    "synaptic_asymmetry": False,
    "competence_gated_inertia": True,
    "temporal_context": False,
    "uncertainty_pause": False,
    "context_gated_plasticity": False,
    "event_uncertainty": True,
    "failed_action_brake": 0.0,
    "failed_action_decay": 0.90,
    "failure_jitter_gain": 0.0,
    # Explicitly retain the historical non-VTE behaviour in frozen controls.
    "failed_action_clear_on_reward": False,
    "ignore_terminal_flag": False,
    "endogenous_omission_threshold": 0.0,
    "endogenous_peak_drop_threshold": 0.0,
    "endogenous_consecutive_omissions": 0,
    "vte_lookahead": False,
    "spiking_vte": False,
    "vte_max_depth": 1,
    "vte_rollout_depth": 1,
    "vte_value_gain": 0.0,
    "vte_change_gain": 0.0,
    "forward_model_rate": 0.15,
    "vte_habit_attenuation": 0.0,
    "vte_stall_uncertainty": False,
    "endogenous_omissions_require_same_action": False,
}
# The integrated stack before the tournament promotion (configs/integrated_previous.toml).
INTEGRATED_PREVIOUS_OPTIONS = {
    "inhibitory_readout": True,
    "conjunctions": True,
    "reward_attention": True,
    "reward_fast_gain": 10.0,
    "conjunction_fast_consolidation": 0.1,
    "sensory_memory": 12,
    "memory_action_reset": True,
    **STABILITY_PREVIOUS,
}
# biological_64: symmetric inertia 64, temporal context, uncertainty pause, competence gating
# and context-gated plasticity, with the failed-action brake explicitly off.
BIOLOGICAL_64_OPTIONS = {
    **STABILITY_PREVIOUS,
    "synaptic_inertia": 64.0,
    "temporal_context": True,
    "uncertainty_pause": True,
    "context_gated_plasticity": True,
}
FAILURE_BRAKE_OPTIONS = {
    "failed_action_brake": 3.5,
    "failed_action_decay": 0.90,
    "failure_jitter_gain": 0.35,
}
# SpikingBrain options that each earned their place in matched experiments
# (see EXPERIMENTS.md). These remain the reward-enabled foundation. The stability
# and brake settings are the 12-seed generalization tournament winner (bio64_brake_jitter,
# configs/integrated_default.toml). Eligible associative reward+prediction brains also
# receive VTE_REFEREE_OPTIONS in resolve_options. Named TOML presets pin their own
# settings. INTEGRATED_PREVIOUS_OPTIONS reproduces the integrated stack before that
# promotion; PREVIOUS_DEFAULTS switches it off to reproduce results from before integration.
INTEGRATED_OPTIONS = {
    **INTEGRATED_PREVIOUS_OPTIONS,
    **BIOLOGICAL_64_OPTIONS,
    **FAILURE_BRAKE_OPTIONS,
    "vte_stall_uncertainty": True,
    "endogenous_omissions_require_same_action": True,
}
VTE_REFEREE_OPTIONS = {
    "failed_action_decay": 0.985,
    "failed_action_clear_on_reward": True,
    "vte_lookahead": True,
    "vte_max_depth": 6,
    "vte_rollout_depth": 2,
    "vte_value_gain": 1.0,
    "vte_change_gain": 0.5,
    "forward_model_rate": 0.15,
    "vte_habit_attenuation": 0.7,
    "vte_stall_uncertainty": True,
    "endogenous_omissions_require_same_action": True,
}
PREVIOUS_DEFAULTS = {
    "inhibitory_readout": False,
    "conjunctions": False,
    "reward_attention": False,
    "reward_fast_gain": 0.0,
    "conjunction_fast_consolidation": 0.0,
    "sensory_memory": 0,
    "memory_action_reset": False,
    **STABILITY_PREVIOUS,
}
INTEGRATED_DEFAULT = {
    "associative": True,
    "systems": SYSTEMS,
    "predictive_associations": True,
    **INTEGRATED_OPTIONS,
    **VTE_REFEREE_OPTIONS,
    "ignore_terminal_flag": True,
    "endogenous_omission_threshold": 0.15,
    "endogenous_consecutive_omissions": 2,
    "reward_td": True,
    "td_discount": 1.0,
    "exploration": "local-homeostatic",
    "tonic_motor_drive": True,
    "spiking_vte": True,
    # #80 (content_dendritic_3): named presets only; the implicit constructor and
    # Rust Config::default() keep a single compartment.
    "dendritic_branches": 3,
    "dendritic_competence_threshold": 0.20,
    "dendritic_require_volatility": True,
}
CONTEXT_MODES = ("off", "tags", "transmission", "plasticity", "combined",
                 "tags-transmission", "tags-plasticity", "full")
PLASTICITY_MODES = ("baseline", "habituation", "prediction-error", "accumulation", "combined",
                    "aversive", "competitive", "aversive-competitive", "symmetric", "covariance",
                    "value", "precision-aversive")
CURIOSITY_MODES = ("none", "novelty", "progress")
CREDIT_MODES = ("relay", "action")
EXPLORATION_MODES = ("standard", "broad", "homeostatic", "terminal-homeostatic", "reward-homeostatic",
                     "leaky-homeostatic", "local-homeostatic", "action-recency")

_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _config_path(preset_or_path: str) -> Path:
    path = Path(preset_or_path)
    preset = _CONFIG_DIR / f"{path.name}.toml"
    if path.parent == Path(".") and not path.suffix and not path.is_file() and preset.is_file():
        return preset
    return path


def _apply_overrides(options: dict, overrides: dict | None) -> dict:
    resolved = deepcopy(options)
    for key, value in (overrides or {}).items():
        parts = key.split(".")
        if not all(re.fullmatch(r"[A-Za-z0-9_-]+", part) for part in parts):
            raise ValueError(f"invalid config key {key!r}")
        table = resolved
        for part in parts[:-1]:
            table = table.setdefault(part, {})
            if not isinstance(table, dict):
                raise ValueError(f"cannot set {key!r}: {part!r} is not a table")
        table[parts[-1]] = deepcopy(value)
    if isinstance(resolved.get("systems"), list):
        resolved["systems"] = tuple(resolved["systems"])
    if resolved.get("reward_pairing_decay") == "off":
        resolved["reward_pairing_decay"] = None
    return resolved


def load_config(preset_or_path: str, overrides: dict | None = None) -> dict:
    """Read a preset name or TOML path, then apply typed overrides (including dotted keys).

    Returns the supplied options; the brain constructor resolves omitted defaults.
    """
    config_path = _config_path(preset_or_path).resolve()
    with config_path.open("rb") as config_file:
        config = tomllib.load(config_file)
    # A TOML preset is an explicit frozen construction, so omissions keep the
    # engine-era neutral VTE defaults. The implicit associative full-stack
    # constructor default is promoted independently.
    frozen_vte_defaults = {
        "failed_action_clear_on_reward": False,
        "ignore_terminal_flag": False,
        "endogenous_omission_threshold": 0.0,
        "endogenous_peak_drop_threshold": 0.0,
        "endogenous_consecutive_omissions": 0,
        "endogenous_omissions_require_same_action": False,
        "vte_lookahead": False,
        "spiking_vte": False,
        "vte_max_depth": 1,
        "vte_rollout_depth": 1,
        "vte_value_gain": 0.0,
        "vte_change_gain": 0.0,
        "forward_model_rate": 0.15,
        "vte_habit_attenuation": 0.0,
    }
    if config_path.parent == _CONFIG_DIR.resolve():
        for key, value in frozen_vte_defaults.items():
            config.setdefault(key, value)
    return _apply_overrides(config, overrides)


def add_config_arguments(parser, conditions) -> None:
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--conditions", nargs="+", choices=tuple(conditions),
                           help="run one or more named conditions")
    selection.add_argument("--config", nargs="+", metavar="PATH_OR_PRESET",
                           help="run one or more TOML configs or presets")
    parser.add_argument("--override", nargs="+", action="append", metavar="KEY=VALUE",
                        help="override brain options after loading the selected condition or config")


def config_selections(parser, args, conditions, defaults, aliases) -> list[tuple[str, dict]]:
    """Resolve CLI selections to (condition label, brain options) before starting workers."""
    overrides = {}
    try:
        for group in args.override or ():
            for entry in group:
                key, sep, value = entry.partition("=")
                if not sep:
                    raise ValueError(f"expected KEY=VALUE, got {entry!r}")
                try:
                    parsed, = tomllib.loads(f"value = [{value}]")["value"]
                except ValueError as error:
                    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", value):
                        raise ValueError(f"invalid override {entry!r}") from error
                    parsed = value
                overrides[key] = parsed
        if args.config:
            selections = []
            for config in args.config:
                path = _config_path(config).resolve()
                label = next((name for name, preset in aliases.items()
                              if path == _CONFIG_DIR / f"{preset}.toml"),
                             path.stem if path.parent == _CONFIG_DIR.resolve() else str(path))
                selections.append((label, load_config(str(path), overrides)))
            if len({label for label, _ in selections}) != len(selections):
                raise ValueError("each --config selection must be distinct")
        else:
            selections = [
                (name, load_config(str(_CONFIG_DIR / f"{aliases[name]}.toml"), overrides)
                 if name in aliases else _apply_overrides(conditions[name], overrides))
                for name in args.conditions or defaults
            ]
        if any({"seed", "menus"} & options.keys() for _, options in selections):
            raise ValueError("experiments set the brain seed via --seeds and the menus via the environment")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return selections
