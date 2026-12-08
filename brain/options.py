"""Names and defaults of the brain's construction options."""

SYSTEMS = ("short-term", "reward", "replay", "prediction")
# SpikingBrain options that each earned their place in matched experiments
# (see EXPERIMENTS.md). They are the defaults whenever "reward" is enabled;
# PREVIOUS_DEFAULTS switches them all off to reproduce earlier results.
INTEGRATED_OPTIONS = {
    "inhibitory_readout": True,
    "conjunctions": True,
    "reward_attention": True,
    "reward_fast_gain": 10.0,
    "conjunction_fast_consolidation": 0.1,
    "sensory_memory": 12,
    "memory_action_reset": True,
}
PREVIOUS_DEFAULTS = {
    "inhibitory_readout": False,
    "conjunctions": False,
    "reward_attention": False,
    "reward_fast_gain": 0.0,
    "conjunction_fast_consolidation": 0.0,
    "sensory_memory": 0,
    "memory_action_reset": False,
}
CONTEXT_MODES = ("off", "tags", "transmission", "plasticity", "combined",
                 "tags-transmission", "tags-plasticity", "full")
PLASTICITY_MODES = ("baseline", "habituation", "prediction-error", "accumulation", "combined",
                    "aversive", "competitive", "aversive-competitive", "symmetric", "covariance",
                    "value", "precision-aversive")
CURIOSITY_MODES = ("none", "novelty", "progress")
CREDIT_MODES = ("relay", "action")
EXPLORATION_MODES = ("standard", "broad", "homeostatic", "terminal-homeostatic", "reward-homeostatic",
                     "leaky-homeostatic", "local-homeostatic", "action-recency",
                     "sensory-action-recency")
