"""Seeded controls and observational diagnostics for the playground."""

from collections import Counter, deque
from copy import deepcopy
from dataclasses import replace
from . import prisoners_choice

from .playground import ACTIVITIES, CONDITIONS, ENTRIES, SIGNALS, STATIONS, Channel, Playground, Rules, World, pair


RECOVERY_WINDOW = 200
MIN_STATION_SAMPLES = 12
FROZEN_ROUNDS = 200
PROBES_PER_STATE = 12


def game(seed, config, *, condition="normal", rules=None, agents=None, frozen=False, heldout=False):
    fresh = agents is None
    if agents is None:
        agents = pair(seed, plasticity=config.plasticity, curiosity=config.curiosity,
                      credit=config.credit, exploration=config.exploration, prisoners=config.prisoners_choice,
                      shared_brain=config.shared_brain)
    else:
        for brain in agents:
            brain.eligibility.clear()
            brain.reset_perception()
            brain.lattice.reset_activity()
    return Playground(
        World(seed, rules or Rules.generate(seed), raw_traits=config.raw_traits, heldout=heldout,
              rewards=config.rewards, spotlight=config.spotlight, depletion_turns=config.depletion_turns,
              prisoners=config.prisoners_choice),
        agents, Channel(condition, seed + 401),
        config=config, plastic=(not frozen, not frozen and condition != "stable"),
        watch=condition != "no-observation", random_policy=condition == "random",
        basic_training_pending=fresh and not frozen and bool(config.basic_training_rounds),
    )


def score(turns):
    lobby = [turn for turn in turns if turn.station == "lobby"]
    eligible = [turn for turn in lobby if not any(turn.asleep)]
    totals = {station: [turn for turn in turns if turn.station == station] for station in STATIONS}
    hits = {station: (sum(t.outcome.success for t in activity), len(activity))
            for station, activity in totals.items()}
    outcomes = Counter(turn.outcome.event for turn in turns)
    grove = Counter(turn.outcome.diagnostic or turn.outcome.event for turn in totals["grove"])
    coordinated = [turn for turn in eligible if turn.outcome.success]
    entries = [turn.outcome.event.removeprefix("entered:") for turn in coordinated]
    switches = [(first, turn) for first, second, turn in zip(entries, entries[1:], coordinated[1:])
                if first != second]
    spotlight = [(turn, turn.spotlight) for turn in eligible if turn.spotlight is not None]
    return {
        "rounds": len(turns), "lobby": len(lobby), "eligible": len(eligible), "entries": len(entries),
        "expected": sum(t.ready / t.entry_options ** 2 for t in eligible),
        "matched_depleted": outcomes["station_depleted"], "depleted": sum(t.depleted_attempts for t in lobby),
        "mismatches": outcomes["alone_failed"], "asleep_attempts": outcomes["partner_asleep"],
        "waited": sum(t.actions.count("wait") for t in lobby),
        "awake_signals": tuple(sum(frame.signals[i] in SIGNALS[:-1]
                                   for t in lobby if t.asleep[1 - i] for frame in t.conversation) for i in range(2)),
        "sleep_turns": tuple(sum(t.asleep[i] for t in turns) for i in range(2)),
        "awake_alone": tuple(sum(not t.asleep[i] and t.asleep[1 - i] for t in turns) for i in range(2)),
        "sleep_starts": tuple(sum(t.sleep_start[i] for t in turns) for i in range(2)),
        "overlap": sum(all(t.asleep) for t in turns),
        "witnessed": tuple(sum(bool(t.witnessed[i]) for t in turns) for i in range(2)),
        "station_witnessed": tuple(sum(bool(t.witnessed[i]) for t in turns if t.station in STATIONS)
                                   for i in range(2)),
        "interruptions": sum(t.interrupted is not None for t in turns),
        "switches": len(switches),
        "ready_switches": sum(f"{previous}:ready" in turn.observations[0] for previous, turn in switches),
        "recovered_entries": sum(t.recovered_entry for t in lobby),
        "spotlight_offers": len(spotlight),
        "spotlight_entries": sum(turn.outcome.event == f"entered:{offer.station}" for turn, offer in spotlight),
        "spotlight_informed": sum(turn.actions[offer.informed] == f"enter:{offer.station}" for turn, offer in spotlight),
        "spotlight_listener": sum(turn.actions[1 - offer.informed] == f"enter:{offer.station}" for turn, offer in spotlight),
        "spotlight_earned": sum(bool(turn.outcome.spotlight_bonus) for turn in turns),
        "reward": sum(t.outcome.reward for t in turns),
        "activity_reward": sum(t.outcome.reward for t in turns
                               if t.station in (*STATIONS, prisoners_choice.STATION)),
        "base_activity_reward": (
            sum(outcomes[event] for event in ("food_shared", "door_open", "sorted_ok"))
            - sum(outcomes[event] for event in ("sick", "door_locked", "sorted_wrong"))
        ),
        "hits": hits, "grove": grove,
        "silence": sum(frame.signals.count("silent") for t in turns for frame in t.conversation),
        "ties": sum(t.tie_breaks for t in turns), "quiet": sum(t.quiet for t in turns),
    }


def rates(result):
    return {station: rate(win, count) for station, (win, count) in result["hits"].items()} | {
        "lobby": rate(result["entries"], result["eligible"]),
    }


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def fraction(numerator, denominator):
    return f"{numerator}/{denominator}" if denominator else "0/0"


def performance(result):
    return " ".join(f"{station} {fraction(*result['hits'][station])}" for station in STATIONS)


def directional_summary(result):
    hits = result["hits"]
    above = {station: wins > count * chance for station, chance in
             (("grove", 2 / 3), ("vault", 1 / 3), ("bench", 1 / 2))
             for wins, count in (hits[station],)}
    return (f"same-pair above fixed-action chance: A->B grove {above['grove']}, "
            f"bench {above['bench']}; B->A vault {above['vault']}; "
            f"all three {all(above.values())} (grove baseline always ignore)")


def summary(label, turns):
    result = score(turns)
    spotlight = (f"; spotlight {result['spotlight_entries']}/{result['spotlight_offers']}, "
                 f"bonuses {result['spotlight_earned']}" if result["spotlight_offers"] else "")
    prisoners = (f"; {prisoners_summary(turns)}" if any(t.prisoners_round is not None for t in turns) else "")
    return (f"{label}: lobby {fraction(result['entries'], result['eligible'])} "
            f"(uniform expected {result['expected']:.1f}); {performance(result)}; "
            f"reward {result['reward']:+.2f} ({result['reward'] / max(1, len(turns)):+.3f}/turn, "
            f"activities {result['activity_reward']:+.2f}, base activities {result['base_activity_reward']:+d})"
            f"{spotlight}{prisoners}")


def prisoners_summary(turns, *, label="prisoners-choice"):
    rounds = [turn.prisoners_round for turn in turns if turn.prisoners_round is not None]
    completed = [result for result in rounds if result.completed_match]
    points = tuple(sum(result.points[player] for result in rounds) for player in range(2))
    means = tuple(f"{sum(result.totals[player] for result in completed) / len(completed):.2f}"
                  if completed else "n/a" for player in range(2))
    outcomes = Counter(result.actions for result in rounds)
    wins = tuple(sum(result.totals[player] > result.totals[1 - player] for result in completed)
                 for player in range(2))
    ties = sum(result.totals[0] == result.totals[1] for result in completed)
    return (f"{label}: {len(completed)} completed matches, {len(rounds)} played rounds; points A {points[0]}, "
            f"B {points[1]}; mean per completed 3-round match A {means[0]}, B {means[1]} (maximum 9 each); "
            f"wins A {wins[0]}, B {wins[1]}, ties {ties}; "
            f"both cooperate {outcomes['cooperate', 'cooperate']}, "
            f"both betray {outcomes['betray', 'betray']}, "
            f"A betrays/B cooperates {outcomes['betray', 'cooperate']}, "
            f"A cooperates/B betrays {outcomes['cooperate', 'betray']}, "
            f"no-action rounds {sum(None in result.actions for result in rounds)}")


class _FinalPulseChannel(Channel):
    """Frozen control that substitutes one listener's last delivered pulse."""

    def __init__(self, seed, ticks, recipient, replacement):
        super().__init__("normal", seed)
        self.ticks = ticks
        self.recipient = recipient
        self.replacement = replacement
        self.exchanges = 0

    def exchange(self, emissions, asleep):
        heard = list(super().exchange(emissions, asleep))
        self.exchanges += 1
        if self.exchanges % self.ticks == 0 and heard[self.recipient] is not None:
            heard[self.recipient] = self.replacement
        return tuple(heard)


def _prisoners_trials(seed, config, rules, agents, mode, *, random_policy=False, final_pulse=None):
    probe = game(seed, config, rules=rules, condition=mode, agents=deepcopy(agents), frozen=True, heldout=True)
    probe.random_policy = random_policy
    if final_pulse is not None:
        if mode != "normal":
            raise ValueError("final-pulse substitutions require the normal channel")
        recipient, replacement = final_pulse
        probe.channel = _FinalPulseChannel(seed + 401, config.prisoners_signal_ticks, recipient, replacement)
    turns = []
    for _ in range(12):
        for brain in probe.agents:
            brain.reset_perception()
        for _ in range(prisoners_choice.ROUNDS):
            turns.append(probe._activity(prisoners_choice.STATION, len(turns), (False, False), (False, False),
                                         persistent=False))
    return turns


def prisoners_probe(seed, config, rules, agents, mode, *, random_policy=False):
    return prisoners_summary(_prisoners_trials(seed, config, rules, agents, mode, random_policy=random_policy),
                             label=f"frozen prisoners-choice {mode}")


def prisoners_interventions(seed, config, rules, agents, *, random_policy=False):
    """Matched frozen rollouts; later choices may reflect changed earlier outcomes."""
    baseline = _prisoners_trials(seed, config, rules, agents, "normal", random_policy=random_policy)
    points = tuple(sum(turn.prisoners_round.points[player] for turn in baseline) for player in range(2))
    matches = sum(turn.prisoners_round.completed_match for turn in baseline)
    frames = [frame for turn in baseline for frame in turn.conversation]
    lines = []
    for recipient in range(2):
        for replacement in ("heard:0", "heard:1", "heard:2", "heard:3", None):
            altered = _prisoners_trials(seed, config, rules, agents, "normal", random_policy=random_policy,
                                       final_pulse=(recipient, replacement))
            changed = sum(turn.actions[recipient] != original.actions[recipient]
                          for turn, original in zip(altered, baseline, strict=True))
            first = sum(turn.actions[recipient] != original.actions[recipient]
                        for turn, original in zip(altered, baseline, strict=True) if turn.prisoners_round.number == 1)
            emitted = sum(frame.signals[recipient] != original.signals[recipient] for frame, original in
                          zip((frame for turn in altered for frame in turn.conversation), frames, strict=True))
            deltas = tuple((sum(turn.prisoners_round.points[player] for turn in altered) - points[player]) / matches
                           for player in range(2))
            label = replacement or "silence"
            lines.append(f"prisoners final-pulse to {'AB'[recipient]} -> {label}: "
                         f"rollout listener choices changed {changed}/{len(baseline)}; "
                         f"first-round choices changed {first}/{matches}; "
                         f"mean points/match delta A {deltas[0]:+.2f}, B {deltas[1]:+.2f}; "
                         f"rollout emitted pulses changed {emitted}/{len(frames)}")
    return lines


def details(turns, agents):
    result = score(turns)
    grove = result["grove"]
    metrics = (
        f"lobby turns {result['lobby']}; mismatch {result['mismatches']}; matched depleted "
        f"{result['matched_depleted']}; individual depleted attempts {result['depleted']}; "
        f"switches {result['switches']} ({result['ready_switches']} while prior station still ready); "
        f"first entries after recovery {result['recovered_entries']}",
        f"asleep turns {result['sleep_turns']}; starts {result['sleep_starts']}; overlap {result['overlap']}; "
        f"awake alone {result['awake_alone']}; solo signals {result['awake_signals']}; "
        f"solo entry attempts {result['asleep_attempts']}; waits {result['waited']}; "
        f"interrupted entries {result['interruptions']}",
        f"witnessed partner moves {result['witnessed']}; station moves {result['station_witnessed']}",
        "station visits and failures " + ", ".join(f"{station} {visits} visits, {visits - wins} failures"
                                                   for station, (wins, visits) in result["hits"].items()),
        f"grove safe meals {grove['food_shared']}; toxic meals {grove['sick']}; "
        f"missed safe {grove['safe_missed']}; avoided toxic {grove['toxic_avoided']}",
        f"explicit silence {result['silence']}; tied strongest drives {result['ties']}; "
        f"quiet {result['quiet']}; fixed directional leadership is not identifiable from these synchronous choices",
    )
    neural = tuple(
        f"{name}: {len(brain.lattice.nodes)} cells, "
        f"{sum(link.plastic for node in brain.lattice.nodes.values() for link in node.links.values())} live plastic synapses, "
        f"{len(set(brain.receptors.values())) - len({brain.receptors[menu, ()] for menu in brain.controllers})} "
        f"sensory pathways grown, 0 pruned synapses, "
        f"{brain.sleeps} learning sleeps, {brain.consolidations} consolidation updates, "
        f"{brain.reward_updates} direct and {brain.observed_updates} witnessed reward updates"
        + (f", local curiosity mean {brain.curiosity_total / brain.curiosity_outcomes:.4f} "
           f"over {brain.curiosity_outcomes} terminal outcomes" if brain.curiosity_outcomes else "")
        for name, brain in zip("AB", agents)
    )
    return [*metrics, *neural]


def _frozen_choice(brain, cue, menu, *, rng_state=None, random_policy=False):
    if rng_state is not None:
        brain.rng.setstate(rng_state)
    if random_policy:
        return brain.rng.choice(menu), False, False
    action = brain.choose(cue, menu, learn=False)
    return action, brain.last_tied, brain.last_quiet


def _probe_stream(brain, base, menu, stream, rng_state, random_policy):
    brain.reset_perception()
    for pulse in stream:
        brain.receive_signal(pulse.removeprefix("heard:") if pulse else None)
    return _frozen_choice(brain, brain.sensed(base), menu, rng_state=rng_state, random_policy=random_policy)[0]


def balanced(seed, agents, config, rules, *, season=True, mode="normal", random_policy=False, lexicon=False,
             probe_seed=None):
    """Parallel frozen probes with matched scenes and explicit token interventions."""
    world = World(seed, rules, raw_traits=config.raw_traits, heldout=True, rewards=config.rewards,
                  prisoners=config.prisoners_choice)
    world.reversed = season
    channel = Channel(mode, seed + 401)
    learners = deepcopy(agents)
    if probe_seed is not None:
        for index, learner in enumerate(learners):
            learner.rng.seed(probe_seed + index)
    probe = Playground(world, learners, channel, config=config, plastic=(False, False),
                       watch=False, random_policy=random_policy)
    hits, opportunities, emit_counts, responses, switched, tied, quiet, grove = (
        Counter() for _ in range(8)
    )
    order_trials, order_changes, reply_trials, reply_changes = (Counter() for _ in range(4))
    order_hits, reordered_hits = Counter(), Counter()
    for station, (informed, states, menu) in ACTIVITIES.items():
        receiver = 1 - informed
        for state in states:
            for _ in range(PROBES_PER_STATE):
                trial = world.trial(station, state)
                for brain in learners:
                    brain.reset_perception()
                bases = trial.cues()
                conversation, ties, quiet_outputs = probe._converse(bases, (False, False), informed=informed)
                starting_rngs = tuple(brain.rng.getstate() for brain in learners)
                chosen, tied_action, quiet_action = probe._choose(receiver, learners[receiver].sensed(bases[receiver]), menu)
                ending_rngs = tuple(brain.rng.getstate() for brain in learners)
                outcome = world.resolve(trial, chosen, persistent=False)
                hits[station] += outcome.success
                opportunities[station] += 1
                if station == "grove":
                    grove[outcome.diagnostic or outcome.event] += 1
                emit_counts[station, state, conversation[-1].signals[informed]] += 1
                tied[station] += ties + tied_action
                quiet[station] += quiet_outputs + quiet_action
                if lexicon:
                    incoming = tuple(frame.heard[receiver] for frame in conversation)
                    brain = learners[receiver]
                    start = starting_rngs[receiver]
                    actions, replacements = set(), (*(f"heard:{token}" for token in range(4)), None)
                    for token in (*range(4), None):
                        pulse = f"heard:{token}" if token is not None else None
                        action = _probe_stream(
                            brain, bases[receiver], menu, (*incoming[:-1], pulse), start, random_policy,
                        )
                        responses[station, token, action] += 1
                        actions.add(action)
                    switched[station] += len(actions) > 1
                    reordered = (*reversed(incoming[:-1]), incoming[-1])
                    if reordered != incoming:
                        alternate = _probe_stream(brain, bases[receiver], menu, reordered, start, random_policy)
                        order_trials[station] += 1
                        order_changes[station] += chosen != alternate
                        order_hits[station] += outcome.success
                        reordered_hits[station] += world.resolve(trial, alternate, persistent=False).success
                    if len(conversation) > 1:
                        for i, learner in enumerate(learners):
                            reply_trials[station, i] += 1
                            replies = {
                                _probe_stream(learner, bases[i], SIGNALS, (pulse,), starting_rngs[i], random_policy)
                                for pulse in replacements
                            }
                            reply_changes[station, i] += len(replies) > 1
                    for brain, rng_state in zip(learners, ending_rngs):
                        brain.rng.setstate(rng_state)
    result = {
        "hits": {station: (hits[station], opportunities[station]) for station in STATIONS},
        "switched": switched, "tied": tied, "quiet": quiet, "grove": grove,
        "emits": emit_counts, "responses": responses,
        "order_trials": order_trials, "order_changes": order_changes,
        "order_hits": order_hits, "reordered_hits": reordered_hits,
        "reply_trials": reply_trials, "reply_changes": reply_changes,
    }
    return result


def lexicon_lines(result):
    lines = []
    dominant = {}
    for station, (informed, states, menu) in ACTIVITIES.items():
        emits = []
        replies = []
        for state in states:
            counts = result["emits"]
            options = (*SIGNALS, None)
            maximum = max(counts[station, state, action] for action in options)
            leaders = [action or "quiet" for action in options if counts[station, state, action] == maximum]
            emits.append(f"{state}→{'/'.join(leaders)} {maximum}/{PROBES_PER_STATE}"
                         f" ({counts[station, state, 'silent']} silent)")
            if len(leaders) == 1 and leaders[0] in SIGNALS[:-1]:
                dominant.setdefault((informed, leaders[0]), {}).setdefault(station, []).append(state)
        for token in (*range(4), None):
            counts = result["responses"]
            options = (*menu, None)
            maximum = max(counts[station, token, action] for action in options)
            leaders = [action or "quiet" for action in options if counts[station, token, action] == maximum]
            name = "silence" if token is None else str(token)
            replies.append(f"{name}→{'/'.join(leaders)} {maximum}/{result['hits'][station][1]}")
        lines.append(f"lexicon {station} {'AB'[informed]}→{'AB'[1 - informed]} final pulse: "
                     f"{', '.join(emits)}; readout {', '.join(replies)}; "
                     f"token substitution changed action on {result['switched'][station]}/{result['hits'][station][1]}, "
                     f"ties {result['tied'][station]}, quiet {result['quiet'][station]}")
        reply = " ".join(f"{name} {result['reply_changes'][station, i]}/{result['reply_trials'][station, i]}"
                         for i, name in enumerate("AB"))
        lines.append(f"conversation {station}: first pulse substitution changed the reply {reply}; "
                     f"earlier pulse order changed the action "
                     f"{result['order_changes'][station]}/{result['order_trials'][station]}, "
                     f"correct on those probes {result['order_hits'][station]} intact, "
                     f"{result['reordered_hits'][station]} reordered")
    candidates = {}
    for (informed, token), meanings in dominant.items():
        selective = {station: states for station, states in meanings.items()
                     if len(states) < len(ACTIVITIES[station][1]) and result["switched"][station]}
        if len(selective) > 1:
            candidates[f"{'AB'[informed]} {token}"] = selective
    lines.append(f"candidate contextual meanings across stations: {candidates or 'none'}")
    return lines


def dominant_label(counts):
    if not counts:
        return "no samples"
    maximum = max(counts.values())
    leaders = [action or "quiet" for action, count in counts.items() if count == maximum]
    return f"{'/'.join(sorted(leaders))} {maximum}/{counts.total()}"


def lobby_intervention(seed, agents, turns, *, random_policy=False, limit=48, entries=ENTRIES):
    learners = deepcopy(agents)
    changes, total = [0, 0], 0
    listener_changes, listener_trials = 0, 0
    witness_changes, witnessed = [0, 0], [0, 0]
    emissions, replies = {}, {}
    for turn in [t for t in turns if t.station == "lobby" and not any(t.asleep)][:limit]:
        total += 1
        for i, brain in enumerate(learners):
            brain.rng.seed(seed + turn.number * 2 + i)
            base = frozenset(mark for mark in turn.observations[i] if not mark.startswith("heard:"))
            start = brain.rng.getstate()
            status = tuple(entry.removeprefix("enter:") for entry in entries
                           if f"{entry.removeprefix('enter:')}:ready" in base)
            emissions.setdefault((i, status), Counter())[turn.signals[i]] += 1
            decisions = set()
            for token in (*range(4), None):
                pulse = {f"heard:{token}"} if token is not None else set()
                action = _frozen_choice(brain, base | pulse, entries, rng_state=start,
                                        random_policy=random_policy)[0]
                replies.setdefault((i, token), Counter())[action] += 1
                decisions.add(action)
            changes[i] += len(decisions) > 1
            if turn.spotlight is not None and i != turn.spotlight.informed:
                listener_trials += 1
                listener_changes += len(decisions) > 1
            cue = turn.observations[i]
            masked = frozenset(mark for mark in cue if not mark.startswith("saw:"))
            if masked != cue:
                witnessed[i] += 1
                before = _frozen_choice(brain, cue, entries, rng_state=start, random_policy=random_policy)[0]
                after = _frozen_choice(brain, masked, entries, rng_state=start, random_policy=random_policy)[0]
                witness_changes[i] += before != after
    lines = []
    for i, name in enumerate("AB"):
        outputs = ", ".join(f"{'/'.join(status) or 'none ready'}→{dominant_label(counts)}"
                            f" ({counts['silent']} silent)"
                            for (agent, status), counts in emissions.items() if agent == i)
        responses = ", ".join(f"{'silence' if token is None else token}→{dominant_label(counts)}"
                              for (agent, token), counts in replies.items() if agent == i)
        lines.append(f"lobby lexicon {name}: ready sets {outputs or 'no samples'}; commitments {responses or 'no samples'}")
    if listener_trials:
        lines.append(f"spotlight listener commitment changed by token substitution: {listener_changes}/{listener_trials}")
    return [
        *lines,
        f"lobby token substitution changed commitment: A {changes[0]}/{total}, B {changes[1]}/{total}",
        "masking the witnessed move while keeping the shared outcome changed commitment: "
        f"A {witness_changes[0]}/{witnessed[0]}, B {witness_changes[1]}/{witnessed[1]}",
    ]


def trace_lines(turns):
    examples = set()
    lines = []
    for turn in turns:
        key = (turn.station, turn.outcome.event, turn.asleep, any(turn.sleep_start),
               turn.prisoners_round.number if turn.prisoners_round is not None else None)
        if key in examples:
            continue
        examples.add(key)
        lines.append(f"turn {turn.number} {turn.station} sleep starts {turn.sleep_start}, asleep {turn.asleep}")
        if turn.spotlight is not None:
            lines.append(f"  spotlight {turn.spotlight.station} visible to {'AB'[turn.spotlight.informed]}")
        for tick, exchange in enumerate(turn.conversation, 1):
            lines.append(f"  channel tick {tick}: A sent {exchange.signals[0]}, received {exchange.heard[0]}; "
                         f"B sent {exchange.signals[1]}, received {exchange.heard[1]}")
            for i, name in enumerate("AB"):
                lines.append(f"    {name} emission cue {sorted(exchange.observations[i])}")
        for i, name in enumerate("AB"):
            lines.append(f"  {name} task cue {sorted(turn.observations[i])} | act {turn.actions[i]} | "
                         f"witnessed {sorted(turn.witnessed[i])}, updated {turn.witnessed_credit[i]}")
        reward_label = "mean point reward" if turn.prisoners_round is not None else "reward"
        lines.append(f"  {turn.outcome.event} {reward_label} {turn.outcome.reward:+g}; delivered credit {turn.credit}")
        if turn.prisoners_round is not None:
            result = turn.prisoners_round
            lines.append(f"  prisoners round {result.number}/3: points {result.points}, "
                         f"match totals {result.totals}, completed {result.completed_match}")
    return lines


def frozen(seed, config, rules, agents, mode, *, random_policy=False):
    control = game(seed, replace(config, rounds=FROZEN_ROUNDS), rules=rules, condition=mode,
                   agents=deepcopy(agents), frozen=True, heldout=True)
    control.random_policy = random_policy
    return control.run(reversal=True)


def spotlight_probe(seed, config, rules, agents, mode, *, random_policy=False):
    """Probe frozen lobby alignment on matched offers with all stations ready."""
    sim = game(seed, config, rules=rules, condition=mode, agents=deepcopy(agents), frozen=True, heldout=True)
    sim.random_policy = random_policy
    turns = []
    awake = False, False
    for number in range(96):
        sim.world.leave_station()
        for brain in sim.agents:
            brain.reset_perception()
        turns.append(sim._lobby(number, awake, awake))
    result = score(turns)
    total = result["spotlight_offers"]
    interventions = lobby_intervention(seed, sim.agents, turns, random_policy=random_policy, limit=96,
                                       entries=config.entries)
    listener = next((line for line in interventions if line.startswith("spotlight listener")),
                    "spotlight listener commitment changed by token substitution: 0/0")
    return (f"fixed-ready spotlight {mode}: matched {result['spotlight_entries']}/{total}; "
            f"same-door commitments {result['entries']}/{total}; "
            f"informed chose target {result['spotlight_informed']}/{total}; "
            f"listener chose target {result['spotlight_listener']}/{total}; {listener}")


def run_condition(seed, config, condition, *, trace=False, reference=None, frozen_only=False):
    if condition == "stable" and reference is None:
        reference, _, _ = run_condition(seed, config, "normal")
    agents = (pair(seed, plasticity=config.plasticity, curiosity=config.curiosity,
                   credit=config.credit, exploration=config.exploration, prisoners=config.prisoners_choice,
                   shared_brain=config.shared_brain)[0],
              deepcopy(reference.agents[1])) if condition == "stable" else None
    simulator = game(seed, config, condition=condition, agents=agents, frozen=frozen_only)
    if frozen_only:
        simulator.world.heldout = True
    if config.warmup_rounds:
        simulator.warmup()
    elif config.basic_training_rounds and not frozen_only:
        simulator.basic_training()
    warmup_agents = deepcopy(simulator.agents) if simulator.warmup_history else None
    if config.rounds > 1:
        simulator.run(config.rounds // 2, reversal=True if frozen_only else False)
    pre_agents = deepcopy(simulator.agents)
    simulator.run(config.rounds - len(simulator.history), reversal=True)
    turns = simulator.history
    mode = condition if condition in {"shuffled", "disconnected", "no-observation"} else "normal"
    random_policy = simulator.random_policy
    first = turns[:200]
    last = turns[-200:]
    lines = ([summary("staged warmup", simulator.warmup_history)] if simulator.warmup_history else [])
    if config.basic_training_rounds and simulator.warmup_history:
        levels = dict.fromkeys(turn.practice_level for turn in simulator.warmup_history)
        lines = ["basic training (external fixed curriculum; no mastery gate):"] + [
            prisoners_summary([turn for turn in simulator.warmup_history if turn.practice_level == level],
                              label=level) if level == f"mutual:{prisoners_choice.STATION}" else
            f"{level}: {sum(turn.outcome.success for turn in simulator.warmup_history if turn.practice_level == level)}"
            f"/{sum(turn.station != 'warmup' for turn in simulator.warmup_history if turn.practice_level == level)}"
            for level in levels
        ]
    lines += [summary("first 200", first), summary("final 200", last), summary("all rounds", turns)]
    lines += details(turns, simulator.agents)
    if config.prisoners_choice:
        lines.append(prisoners_summary(turns))
        for channel_mode in dict.fromkeys((mode, "normal", "mute-a", "mute-b", "disconnected", "shuffled")):
            lines.append(prisoners_probe(seed + 60_000, config, simulator.world.rules, simulator.agents,
                                         channel_mode, random_policy=simulator.random_policy))
        if condition in {"normal", "mutual"}:
            lines += prisoners_interventions(seed + 60_000, config, simulator.world.rules, simulator.agents,
                                             random_policy=simulator.random_policy)
    if not frozen_only:
        lines += [summary("grove reversal, last pre-change", turns[max(0, len(turns)//2 - 200):len(turns)//2]),
                  summary("grove reversal, first post-change", turns[len(turns)//2:len(turns)//2 + 200]),
                  grove_recovery(turns)]
    rules = simulator.world.rules
    full = frozen(seed + 10_000, config, rules, simulator.agents, mode, random_policy=random_policy)
    result = balanced(seed + 20_000, simulator.agents, config, rules,
                      mode=mode, random_policy=random_policy, lexicon=True)
    lines += [summary("frozen free play", full), f"frozen balanced: {performance(result)}; grove {dict(result['grove'])}"]
    lines.append(directional_summary(result))
    if config.basic_training_rounds and not frozen_only:
        raw_probe = balanced(seed + 20_000, simulator.agents, replace(config, raw_traits=True), rules, mode=mode)
        lines.append(f"final raw-trait bench: {fraction(*raw_probe['hits']['bench'])}")
    if warmup_agents is not None:
        warmup_probe = balanced(seed + 20_000, warmup_agents, config, rules, season=False, mode=mode,
                                lexicon=condition in {"normal", "mutual"})
        lines.append(f"post-warmup frozen (old grove rule): {performance(warmup_probe)}; "
                     f"{directional_summary(warmup_probe)}")
        if config.basic_training_rounds:
            raw_probe = balanced(seed + 20_000, warmup_agents, replace(config, raw_traits=True), rules,
                                 season=False, mode=mode)
            lines.append(f"post-basic-training raw-trait bench: {fraction(*raw_probe['hits']['bench'])}")
        if condition in {"normal", "mutual"}:
            lines.extend(f"post-warmup {line}" for line in lexicon_lines(warmup_probe)
                         if line.startswith(("lexicon ", "candidate ")))
            for ablation in ("mute-a", "mute-b", "disconnected", "shuffled"):
                ablated = balanced(seed + 20_000, warmup_agents, config, rules, season=False, mode=ablation)
                lines.append(f"post-warmup {ablation} balanced (old grove rule): {performance(ablated)}")
    lines += lobby_intervention(seed, simulator.agents, full, random_policy=random_policy, entries=config.entries)
    lines += lexicon_lines(result)
    if config.spotlight:
        lines.append(spotlight_probe(seed + 50_000, config, rules, simulator.agents, mode,
                                     random_policy=random_policy))
    if condition in {"normal", "mutual", "disconnected"}:
        if not frozen_only:
            initial_agents = pair(seed, plasticity=config.plasticity, curiosity=config.curiosity,
                                  credit=config.credit, exploration=config.exploration,
                                  prisoners=config.prisoners_choice, shared_brain=config.shared_brain)
            initial = balanced(seed + 20_000, initial_agents, config, rules)
            lines.append(f"untrained frozen balanced: {performance(initial)}")
            if config.prisoners_choice:
                lines.append("untrained " + prisoners_probe(seed + 60_000, config, rules, initial_agents, mode))
            before = balanced(seed + 20_000, pre_agents, config, rules, season=False, lexicon=True)
            after = balanced(seed + 20_000, simulator.agents, config, rules, season=False)
            lines += [f"midpoint frozen: {performance(before)}; final with old grove rule: {performance(after)}"]
            if warmup_agents is not None and condition in {"normal", "mutual"}:
                for ablation in ("mute-a", "mute-b", "disconnected", "shuffled"):
                    ablated = balanced(seed + 20_000, simulator.agents, config, rules, season=False, mode=ablation)
                    lines.append(f"final {ablation} balanced (old grove rule): {performance(ablated)}")
            lines += [line.replace("lexicon grove", "midpoint lexicon grove") for line in lexicon_lines(before)
                      if line.startswith("lexicon grove")]
        for ablation in ("disconnected", "shuffled"):
            ablated = balanced(seed + 20_000, simulator.agents, config, rules, mode=ablation, lexicon=True)
            free = frozen(seed + 10_000, config, rules, simulator.agents, ablation)
            lines += [summary(f"frozen {ablation} free play", free),
                      f"frozen {ablation} balanced: {performance(ablated)}; grove {dict(ablated['grove'])}"]
            lines += [f"frozen {ablation} token intervention: " + " ".join(
                f"{station} {ablated['switched'][station]}/{ablated['hits'][station][1]}" for station in STATIONS
            )]
            if config.spotlight:
                lines.append(spotlight_probe(seed + 50_000, config, rules, simulator.agents, ablation))
        for ablation in ("mute-a", "mute-b"):
            ablated = balanced(seed + 20_000, simulator.agents, config, rules, mode=ablation)
            lines.append(f"frozen {ablation} balanced: {performance(ablated)}")
        no_moves = frozen(seed + 10_000, config, rules, simulator.agents, "no-observation")
        lines.append(summary("frozen without witnessing moves", no_moves))
    if trace:
        lines += trace_lines(turns)
    return simulator, result, lines


def recovery(turns, target):
    if not target or any(value is None for value in target.values()):
        return None
    window = deque(maxlen=RECOVERY_WINDOW)
    for turn in turns:
        window.append(turn)
        if len(window) < RECOVERY_WINDOW:
            continue
        stats = score(window)
        if (stats["eligible"] >= MIN_STATION_SAMPLES
                and all(count >= MIN_STATION_SAMPLES for _, count in stats["hits"].values())
                and stats["grove"]["food_shared"] > 0
                and all(rates(stats)[name] > threshold for name, threshold in target.items())):
            return turn.number + 1
    return None


def grove_recovery(turns):
    """A window must beat both abstention reward and a fixed ignore policy."""
    window = deque(maxlen=24)
    for turn in turns[len(turns) // 2:]:
        if turn.station != "grove":
            continue
        window.append(turn)
        if len(window) < window.maxlen:
            continue
        result = score(window)
        outcomes = result["grove"]
        safe = outcomes["food_shared"] + outcomes["safe_missed"]
        if (safe >= 4 and outcomes["food_shared"] > safe / 2
                and result["activity_reward"] > 0
                and result["hits"]["grove"][0] > window.maxlen - safe):
            return f"grove reversal criterion reached at turn {turn.number + 1}"
    return "grove reversal criterion not reached (24 grove visits, ≥4 safe, majority eaten, positive reward and above always-ignore accuracy)"


def swap(seeds, config, *, budget, rules_seed, different=False):
    """Return independent adaptation histories and untouched reference agents."""
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("stranger swaps require at least two distinct seeds")
    rules = []
    for i, seed in enumerate(seeds):
        if not different:
            rules.append(Rules.generate(rules_seed))
            continue
        adjacent = rules[-1:]
        if i == len(seeds) - 1:
            adjacent += rules[:1]
        world_seed = seed
        while Rules.generate(world_seed) in adjacent:
            world_seed += 1
        rules.append(Rules.generate(world_seed))
    references = [game(seed, config, rules=world_rules) for seed, world_rules in zip(seeds, rules)]
    for reference in references:
        if config.warmup_rounds:
            reference.warmup()
        reference.run()
    adapted = []
    benchmarks = []
    lines = []
    for i, (seed, reference) in enumerate(zip(seeds, references)):
        j = (i + 1) % len(seeds)
        heldout_seed = seed + 30_000
        familiar = frozen(heldout_seed, config, rules[i], reference.agents, "normal")
        known_station = balanced(heldout_seed, reference.agents, config, rules[i], lexicon=True)
        strangers = reference.agents[0], references[j].agents[1]
        unfamiliar = frozen(heldout_seed, config, rules[i], strangers, "normal")
        stranger_station = balanced(heldout_seed, strangers, config, rules[i], lexicon=True)
        trial = game(seed + 40_000, replace(config, rounds=budget), rules=rules[i], agents=deepcopy(strangers))
        trial.run(reversal=True)
        adapted.append(trial)
        adapted_station = balanced(heldout_seed, trial.agents, config, rules[i], lexicon=True)
        benchmarks.append(rates(score(familiar)))
        recovered = recovery(trial.history, dict.fromkeys((*STATIONS, "lobby"), 0.85))
        lines += [summary(f"A{seed}+B{seed} matched frozen", familiar),
                  summary(f"A{seed}+B{seeds[j]} stranger frozen", unfamiliar),
                  f"balanced matched {performance(known_station)}; strangers {performance(stranger_station)}",
                  f"matched {directional_summary(known_station)}",
                  summary(f"stranger final 200, recovery {recovered or 'not recovered'}", trial.history[-200:]),
                  summary("stranger after adaptation, frozen",
                          frozen(heldout_seed, config, rules[i], trial.agents, "normal")),
                  f"stranger adapted balanced {performance(adapted_station)}; {directional_summary(adapted_station)}"]
        for mode in ("mute-a", "mute-b", "disconnected", "shuffled"):
            ablated = balanced(heldout_seed, reference.agents, config, rules[i], mode=mode)
            lines.append(f"matched {mode} balanced: {performance(ablated)}")
            ablated = balanced(heldout_seed, trial.agents, config, rules[i], mode=mode)
            lines.append(f"stranger adapted {mode} balanced: {performance(ablated)}")
        for label, result in (("matched", known_station), ("stranger initial", stranger_station)):
            lines += [f"{label} {line}" for line in lexicon_lines(result) if line.startswith("lexicon ")]
        lines += [f"stranger adapted {line}" for line in lexicon_lines(adapted_station)]
    for i, seed in enumerate(seeds):
        reunited = adapted[i].agents[0], adapted[(i - 1) % len(seeds)].agents[1]
        immediate = frozen(seed + 30_000, config, rules[i], reunited, "normal")
        trial = game(seed + 50_000, replace(config, rounds=budget), rules=rules[i], agents=deepcopy(reunited))
        trial.run(reversal=True)
        target = {name: None if value is None else value - 1e-12 for name, value in benchmarks[i].items()}
        recovered = recovery(trial.history, target)
        status = recovered or "not recovered"
        if any(value is None for value in target.values()):
            status = "not recovered; original free play did not sample every station"
        reunited_station = balanced(seed + 30_000, reunited, config, rules[i], lexicon=True)
        lines += [summary(f"A{seed}+B{seed} reunion frozen", immediate),
                  f"reunion balanced {performance(reunited_station)}",
                  summary(f"reunion final 200, prior-performance recovery {status}",
                          trial.history[-200:]),
                  summary("reunion after adaptation, frozen",
                          frozen(seed + 30_000, config, rules[i], trial.agents, "normal"))]
        lines += [f"reunion {line}" for line in lexicon_lines(reunited_station) if line.startswith("lexicon ")]
    return references, adapted, lines


def individual_stations(seed, config, *, condition="normal", trace=False):
    lines = []
    for station in config.stations:
        simulator = game(seed, config, condition=condition)
        if station == prisoners_choice.STATION:
            practiced = idle = 0
            while practiced < config.rounds:
                turn = simulator._step(len(simulator.history), station=station)
                simulator.history.append(turn)
                if turn.prisoners_round is not None:
                    practiced += 1
                    idle = 0
                else:
                    idle += 1
                    if idle > config.sleep_every + config.sleep_turns:
                        raise ValueError("sleep schedule leaves no shared awake time for prisoner practice")
        else:
            for turn in range(config.rounds):
                simulator.world.reversed = turn >= config.rounds // 2
                simulator.history.append(simulator._activity(
                    station, turn, (False, False), (False, False), persistent=False,
                ))
                for i, offset in enumerate(config.sleep_offsets):
                    if config.sleep_every and turn > 0 and turn % config.sleep_every == offset:
                        if simulator.plastic[i] and not simulator.random_policy:
                            simulator.agents[i].sleep()
        if station == prisoners_choice.STATION:
            lines.append(prisoners_summary(simulator.history, label=f"isolated {station}"))
            if trace:
                lines += trace_lines(simulator.history)
            for mode in dict.fromkeys((condition, "normal", "mute-a", "mute-b", "disconnected", "shuffled")):
                lines.append(prisoners_probe(seed + 60_000, config, simulator.world.rules, simulator.agents, mode,
                                             random_policy=simulator.random_policy))
            if condition in {"normal", "mutual"}:
                lines += prisoners_interventions(seed + 60_000, config, simulator.world.rules, simulator.agents,
                                                 random_policy=simulator.random_policy)
            continue
        result = balanced(seed + 20_000, simulator.agents, config, simulator.world.rules,
                          mode=condition, random_policy=simulator.random_policy, lexicon=True)
        name = f"isolated {station}"
        lines += [summary(name, simulator.history),
                  f"{name} balanced holdout: {fraction(*result['hits'][station])}"]
        if station == "grove":
            lines.append(f"{name} held-out outcomes {dict(result['grove'])}")
        lines.extend(line for line in lexicon_lines(result)
                     if line.startswith((f"lexicon {station} ", f"conversation {station}:")))
        if condition in {"normal", "mutual"}:
            for mode in ("disconnected", "shuffled"):
                ablated = balanced(seed + 20_000, simulator.agents, config, simulator.world.rules, mode=mode)
                lines.append(f"{name} frozen {mode}: {fraction(*ablated['hits'][station])}")
    return lines


def run_cli(args, config):
    conditions = CONDITIONS if args.condition == "controls" else (args.condition,)
    aggregate = {}
    print(f"playground config {config}; seeds {args.seeds}", flush=True)
    for seed in args.seeds:
        reference = None
        for condition in conditions:
            print(f"\nplayground · seed {seed} · {condition}", flush=True)
            if args.condition == "controls" and condition == "mutual":
                print("Normal is already mutual adaptation; same run used as the matched control.", flush=True)
                continue
            if args.station_only:
                if condition != "stable":
                    print("\n".join(individual_stations(seed, config, condition=condition, trace=args.trace)), flush=True)
                else:
                    print("Stable partner control requires free play.", flush=True)
                continue
            simulator, probes, lines = run_condition(seed, config, condition, trace=args.trace,
                                                      reference=reference, frozen_only=args.frozen)
            if condition == "normal":
                reference = simulator
            bucket = aggregate.setdefault(condition, ([], Counter(), Counter()))
            bucket[0].extend(simulator.history)
            for station, (wins, count) in probes["hits"].items():
                bucket[1][station] += wins
                bucket[2][station] += count
            print("\n".join(lines), flush=True)
    if len(args.seeds) > 1:
        for condition, (turns, hits, counts) in aggregate.items():
            print(summary(f"aggregate {condition}", turns), flush=True)
            print(f"aggregate {condition} frozen balanced: "
                  + performance({"hits": {station: (hits[station], counts[station]) for station in STATIONS}}),
                  flush=True)
    if args.stranger_swap:
        for different in (False, True) if args.different_rules else (False,):
            print(f"\nstranger swap · {'different' if different else 'matched'} rules · "
                  f"matched rules seed {args.rules_seed} · adaptation budget {args.recovery_rounds}", flush=True)
            print("\n".join(swap(args.seeds, config, budget=args.recovery_rounds,
                                 rules_seed=args.rules_seed, different=different)[2]), flush=True)
