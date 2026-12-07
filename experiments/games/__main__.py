"""Run a seeded brain game and optionally watch individual decisions."""

import argparse

from brain.cooperative import CREDIT_MODES, CURIOSITY_MODES, EXPLORATION_MODES, PLASTICITY_MODES

from . import context_doors, distractors, dungeon, foraging, inspection, inspection_transfer, shells, signaling
from . import playground_report
from .playground import CONDITIONS, REWARD_SCHEMES, Config


GAMES = {
    "foraging": foraging.run,
    "foraging-shared": foraging.run_shared,
    "dungeon": dungeon.run,
    "dungeon-shared": dungeon.run_shared,
    "adaptive-dungeon": dungeon.run_adaptive,
    "adaptive-dungeon-shared": dungeon.run_adaptive_shared,
    "context-doors": context_doors.run,
    "context-doors-shared": context_doors.run_shared,
    "distractors": distractors.run,
    "distractors-shared": distractors.run_shared,
    "inspection": inspection.run,
    "inspection-shared": inspection.run_shared,
    "inspection-transfer": inspection_transfer.run,
    "inspection-transfer-shared": inspection_transfer.run_shared,
    "signaling": signaling.run,
    "signaling-shared": signaling.run_shared,
    "shells": shells.run,
    "shells-shared": shells.run_shared,
    "playground": playground_report.run_cli,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", choices=(*GAMES, "all"))
    parser.add_argument("--seeds", type=int, nargs="+", default=(17,))
    parser.add_argument("--trace", action="store_true", help="print a sample of observations and moves")
    options = parser.add_argument_group("playground options")
    options.add_argument("--rounds", type=int, default=1200, help="training turns per seed")
    options.add_argument("--warmup-rounds", type=int, default=0,
                         help="staged activities before free play, in 15-activity station blocks")
    options.add_argument("--basic-training", "--basic-training-rounds", dest="basic_training_rounds",
                         type=int, nargs="?", const=150, default=0,
                         help="fixed rounds per supported toy/difficulty and partner-introduction block (default 150)")
    options.add_argument("--depletion-turns", type=int, default=12, help="lobby turns until a depleted station recovers")
    options.add_argument("--signal-ticks", type=int, default=3, help="two-way channel ticks per task turn")
    options.add_argument("--protocol", choices=("conversation", "original"), default="conversation",
                         help="use multi-tick conversation or the brief's single, role-directed station signal")
    options.add_argument("--plasticity", choices=PLASTICITY_MODES, default="baseline",
                         help="select local credit-assignment and experimental plasticity mechanisms")
    options.add_argument("--rewards", choices=REWARD_SCHEMES, default="task-outcome",
                         help="choose the lobby entry and missed harvest reward scheme")
    options.add_argument("--spotlight", action="store_true",
                         help="privately highlight one ready station with a completion bonus")
    options.add_argument("--prisoners-choice", action="store_true",
                         help="add a competitive station with three-round cooperate/betray matches")
    options.add_argument("--prisoners-signal-ticks", type=int, default=1,
                         help="simultaneous exchanges before each prisoner choice (default 1)")
    options.add_argument("--prisoners-feedback", choices=("round", "match"), default="round",
                         help="credit individual points each round or the total once at match end")
    options.add_argument("--condition", choices=(*CONDITIONS, "controls"), default="normal")
    options.add_argument("--sleep-every", type=int, default=16, help="environment turns between sleeps (0 disables)")
    options.add_argument("--sleep-turns", type=int, default=2, help="duration of each sleep")
    options.add_argument("--sleep-offsets", type=int, nargs=2, default=(0, 8), metavar=("A", "B"))
    options.add_argument("--raw-traits", action="store_true", help="show the inspector two travelers' raw traits")
    options.add_argument("--intrinsic", action="store_true", help="enable reward prediction error bonus")
    options.add_argument("--curiosity", choices=CURIOSITY_MODES, default="none",
                         help="opt in to local novelty or learning-progress credit")
    options.add_argument("--credit", choices=CREDIT_MODES, default="relay",
                         help="opt in to action-conditioned local reward predictions")
    options.add_argument("--exploration", choices=EXPLORATION_MODES, default="standard",
                         help="opt in to broad exploration or an experimental motor homeostasis rule")
    architecture = options.add_mutually_exclusive_group()
    architecture.add_argument("--shared-brain", dest="shared_brain", action="store_true", default=True,
                              help="share sensory relays across action groups (default)")
    architecture.add_argument("--legacy-brain", dest="shared_brain", action="store_false",
                              help="use the original menu-isolated controller as a control")
    options.add_argument("--frozen", action="store_true", help="run without training; normal training already includes frozen probes")
    options.add_argument("--station-only", action="store_true", help="isolate each station with a new pair and no lobby")
    options.add_argument("--stranger-swap", action="store_true", help="also evaluate swaps and reunions")
    options.add_argument("--recovery-rounds", type=int, default=1200)
    options.add_argument("--rules-seed", type=int, default=910, help="shared world rules for dialect comparisons")
    options.add_argument("--different-rules", action="store_true", help="also evaluate swaps across different world rules")
    args = parser.parse_args()
    if args.game in {"playground", "all"}:
        try:
            config = Config(args.rounds, args.sleep_every, args.sleep_turns, tuple(args.sleep_offsets),
                            args.raw_traits, args.intrinsic, args.signal_ticks, args.protocol, args.plasticity,
                            args.rewards, args.spotlight, args.warmup_rounds, args.depletion_turns, args.curiosity,
                            args.credit, args.exploration, args.basic_training_rounds, args.prisoners_choice,
                            args.prisoners_signal_ticks, args.prisoners_feedback, args.shared_brain)
        except ValueError as error:
            parser.error(str(error))
        if args.stranger_swap and (
            len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds) or args.recovery_rounds < 1
        ):
            parser.error("stranger swaps require distinct seeds and a positive recovery budget")
        if args.stranger_swap and (args.frozen or args.station_only):
            parser.error("stranger swaps require normal playground training")
        if args.different_rules and not args.stranger_swap:
            parser.error("--different-rules requires --stranger-swap")
        if args.frozen and args.condition in {"stable", "controls"}:
            parser.error("--frozen requires a condition that does not pretrain a partner")
        if args.station_only and (args.frozen or args.condition == "stable"):
            parser.error("--station-only requires active practice and does not support stable partners")
        if args.warmup_rounds and (args.frozen or args.station_only):
            parser.error("--warmup-rounds requires free-play training")
        if args.basic_training_rounds and (args.frozen or args.station_only):
            parser.error("--basic-training requires free-play training")
    games = GAMES if args.game == "all" else {args.game: GAMES[args.game]}
    for name, play in games.items():
        if name == "playground":
            play(args, config)
            continue
        for seed in args.seeds:
            print(f"\n{name} · seed {seed}", flush=True)
            print("\n".join(play(seed, args.trace)), flush=True)


if __name__ == "__main__":
    main()
