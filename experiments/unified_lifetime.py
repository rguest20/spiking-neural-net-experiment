"""Train one brain through crossing, temporal context, and cooperative play."""

import argparse
from copy import deepcopy
from random import Random

from brain import SpikingBrain
from brain.lattice import CONTEXT_MODES
from brain.temporal_context import TemporalReservoir
from experiments import relational_games
from experiments.games import temporal_context as temporal
from experiments.games.playground import Config, MENUS, Rules, pair
from experiments.games.playground_report import balanced, game
from rule_crossing.neural import channels, play
from rule_crossing.simulator import Crossing, GATES


def run(seed: int, crossing_trials: int, temporal_trials: int, playground_rounds: int, *,
        isolated: bool = False, relational_trials: int = 0, refresh_trials: int = 0, relay_copies: int = 1,
        reservoir_cells: int = 48, context_mode: str = "off"):
    if min(crossing_trials, temporal_trials, playground_rounds) < 1:
        raise ValueError("all training budgets must be positive")
    if relational_trials < 0:
        raise ValueError("relational trials must be nonnegative")
    if refresh_trials < 0 or (refresh_trials and not relational_trials):
        raise ValueError("refresh trials must be nonnegative and require relational training")
    options = {"plasticity": "aversive", "exploration": "leaky-homeostatic", "context_mode": context_mode}
    crossing_brain = SpikingBrain((GATES,), seed + 1000, relay_copies=relay_copies, **options)
    temporal_brain = (SpikingBrain((temporal.MENU,), seed + 2000, relay_copies=relay_copies, **options)
                      if isolated else crossing_brain)
    temporal_brain.register_action_group(temporal.MENU)
    reservoir = TemporalReservoir.attach(temporal_brain, temporal.MENU, seed ^ 0x314159, cells=reservoir_cells)
    _, held_out = Crossing(1, "single", seed).parties()
    crossing_world = Crossing(1, "single", seed)

    def probe(*, cut=False):
        crossing_probe = deepcopy(crossing_brain)
        crossing_probe.rng.seed(seed + 5001)
        crossing_hits = 0
        for party in held_out:
            action = crossing_probe.choose(frozenset(channels(party, comparisons=False)), GATES, learn=False)
            crossing_hits += action is not None and crossing_world.attempt(party, action)
        temporal_probe = deepcopy(temporal_brain)
        if cut:
            reservoir.disconnect_recurrence(temporal_probe)
        temporal_score = temporal.summarize(temporal.evaluate(temporal_probe, reservoir, seed + 5000))
        return {"crossing": (crossing_hits, len(held_out)),
                "temporal": (temporal_score["correct"], temporal_score["trials"])}

    rng = Random(seed + 6000)
    scores = {"untrained": probe()}
    crossing_report = play(Crossing(1, "single", seed), seed, episodes=crossing_trials, hidden=64,
                           plastic_features=True, comparisons=False, brain=crossing_brain)
    scores["after_crossing"] = probe()
    temporal.train(temporal_brain, reservoir, rng, temporal_trials)
    scores["after_temporal"] = probe()
    config = Config(rounds=playground_rounds, sleep_every=0, plasticity=options["plasticity"],
                    exploration=options["exploration"])
    fresh_pair = pair(seed, plasticity=options["plasticity"], exploration=options["exploration"],
                      relay_copies=relay_copies, context_mode=context_mode)
    social_brain = fresh_pair[0] if isolated else temporal_brain
    for menu in MENUS:
        social_brain.register_action_group(menu)
    agents = social_brain, fresh_pair[1]
    rules = Rules.generate(seed + 7000)
    social_before = balanced(seed + 8000, agents, config, rules, season=False, probe_seed=seed + 8100)["hits"]
    random_social = balanced(seed + 8000, agents, config, rules, season=False, random_policy=True,
                             probe_seed=seed + 8100)["hits"]
    simulator = game(seed + 9000, config, rules=rules, agents=agents)
    simulator.run(reversal=False)
    scores["after_playground"] = probe()
    scores["reservoir_inputs_cut"] = probe(cut=True)
    social_after = balanced(seed + 8000, simulator.agents, config, rules, season=False,
                            probe_seed=seed + 8100)["hits"]
    result = {"scores": scores, "crossing_training": crossing_report, "social_before": social_before,
              "social_random": random_social, "social_after": social_after}
    if relational_trials:
        relational_brain = (SpikingBrain((GATES,), seed + 1000, relay_copies=relay_copies, **options)
                            if isolated else social_brain)
        result["matching"] = relational_games.run_paired(
            "matching", seed, relational_trials, 32, comparisons=False, brain=relational_brain)
        delayed_reservoir = TemporalReservoir.attach(
            relational_brain, GATES, seed ^ 0x314159, cells=reservoir_cells)
        result["delayed"] = relational_games.run_delayed(
            seed, relational_trials, 32, 2, brain=relational_brain, reservoir=delayed_reservoir)
        matching_world = Crossing(6, "relational-xor", seed)
        _, matching_held_out = relational_games.paired_pools(matching_world, "matching")
        result["matching_after_delayed"] = (
            relational_games.paired_score(relational_brain, matching_world, matching_held_out, "matching",
                                          probe_seed=seed + 5000),
            len(matching_held_out),
        )
        scores["after_relational"] = probe()
        result["social_after_relational"] = balanced(
            seed + 8000, simulator.agents, config, rules, season=False, probe_seed=seed + 8100)["hits"]
        if refresh_trials:
            play(Crossing(1, "single", seed), seed, episodes=refresh_trials, hidden=64,
                 plastic_features=True, comparisons=False, brain=crossing_brain)
            scores["after_refresh"] = probe()
            result["matching_after_refresh"] = (
                relational_games.paired_score(relational_brain, matching_world, matching_held_out, "matching",
                                              probe_seed=seed + 5000),
                len(matching_held_out),
            )
            result["social_after_refresh"] = balanced(
                seed + 8000, simulator.agents, config, rules, season=False, probe_seed=seed + 8100)["hits"]
    result["network_nodes"] = {
        "crossing": len(crossing_brain.lattice.nodes), "temporal": len(temporal_brain.lattice.nodes),
        "social": len(social_brain.lattice.nodes),
    }
    if relational_trials:
        result["network_nodes"]["relational"] = len(relational_brain.lattice.nodes)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 29, 47))
    parser.add_argument("--crossing-trials", type=int, default=1000)
    parser.add_argument("--temporal-trials", type=int, default=2000)
    parser.add_argument("--playground-rounds", type=int, default=200)
    parser.add_argument("--relational-trials", type=int, default=0,
                        help="also train matching and delayed matching after playground (default: disabled)")
    parser.add_argument("--refresh-trials", type=int, default=0,
                        help="additional crossing trials after relational training (default: disabled)")
    parser.add_argument("--relay-copies", type=int, default=1,
                        help="plastic relay copies per sensory channel (default: 1)")
    parser.add_argument("--reservoir-cells", type=int, default=48,
                        help="cells in each recurrent reservoir (default: 48)")
    parser.add_argument("--context-mode", choices=CONTEXT_MODES, default="off",
                        help="experimental activity tags and context modulation (default: off)")
    args = parser.parse_args()
    if min(args.crossing_trials, args.temporal_trials, args.playground_rounds) < 1:
        parser.error("all training budgets must be positive")
    if args.relational_trials < 0:
        parser.error("relational trials must be nonnegative")
    if args.refresh_trials < 0 or (args.refresh_trials and not args.relational_trials):
        parser.error("refresh trials must be nonnegative and require relational training")
    if args.relay_copies < 1:
        parser.error("relay copies must be positive")
    if args.reservoir_cells < 4:
        parser.error("each reservoir needs at least four cells")
    for seed in args.seeds:
        for isolated in (False, True):
            result = run(seed, args.crossing_trials, args.temporal_trials, args.playground_rounds,
                         isolated=isolated, relational_trials=args.relational_trials, refresh_trials=args.refresh_trials,
                         relay_copies=args.relay_copies, reservoir_cells=args.reservoir_cells,
                         context_mode=args.context_mode)
            print(f"\nseed {seed}: {'isolated controls' if isolated else 'one shared brain per agent'}", flush=True)
            print(f"  context: {args.context_mode}; relay copies: {args.relay_copies}; "
                  f"reservoir cells: {args.reservoir_cells}; "
                  f"final nodes: {result['network_nodes']}", flush=True)
            for phase, scores in result["scores"].items():
                print(f"  {phase}: crossing {scores['crossing'][0]}/{scores['crossing'][1]}, "
                      f"temporal {scores['temporal'][0]}/{scores['temporal'][1]}", flush=True)
            for phase in ("social_random", "social_before", "social_after"):
                print(f"  {phase}: {result[phase]}", flush=True)
            if args.relational_trials:
                for phase in ("matching", "delayed"):
                    print(f"  {phase}:", *result[phase], sep="\n", flush=True)
                print(f"  matching_after_delayed: {result['matching_after_delayed']}; "
                      f"social_after_relational: {result['social_after_relational']}", flush=True)
                if args.refresh_trials:
                    print(f"  matching_after_refresh: {result['matching_after_refresh']}; "
                          f"social_after_refresh: {result['social_after_refresh']}", flush=True)


if __name__ == "__main__":
    main()
