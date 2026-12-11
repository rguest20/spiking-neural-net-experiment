# Spikebrain

Spikebrain is an experimental spiking-neural architecture for studying
experience-driven learning, memory and adaptation. The reusable neural model
lives in `brain/`; environments and experimental controls live alongside it.
Encoders, action menus, reward schedules and evaluation remain external
infrastructure, not evidence of neural reasoning. For a plain-language
overview, see the [research overview](RESEARCH_OVERVIEW.md).

The former non-spiking pulse-routing and writable-memory experiments, their
separate task-specific memory, and `memory_benchmark` were removed from this
branch. Their old architecture and scores are historical only, not current
Spikebrain capabilities. The supervised, hand-wired picture-word studies and
`association_stress` were also removed; their scores are not evidence of
shared-brain learning.

## Rust engine

The brain runs in a Rust engine (`engine/`, Python module `spikebrain_engine`).
Environments, games and experiment runners stay in Python and build brains with
`brain.create_brain(menus, seed, **options)`, which returns a `RustSpikingBrain`.
They interact with it only through observations, action groups, elapsed time and
outcomes. The engine began as a bit-exact port of the former Python
implementation and runs 14-42x faster. It is now the reference implementation.
Historical write-ups call the shared brain `SpikingBrain`, the name of that
implementation.

The Rust source keeps brain orchestration, the spiking lattice, and cell and
synapse primitives at the root of [engine/src](engine/src/). `Brain` and
`Lattice` are each defined once in [brain](engine/src/brain/) and
[lattice](engine/src/lattice/); their `impl` blocks are split by concern
(config, sensory growth, motor competition, credit, lifecycle; context,
ticks, developing extensions). Separate
[math](engine/src/math/), [neuromodulation](engine/src/neuromodulation/),
[memory](engine/src/memory/), and [circuits](engine/src/circuits/) modules
operate on the shared data structures. The Python-only research bindings
remain separate from the ordinary experience interface.

`brain.research` holds read-only instrumentation (views of cells, contacts,
channels, gates, reward and prediction state; a per-tick propagation recorder)
and named scientific interventions (raw ticks, context resets, contact and
threshold edits, frozen gate assignment, channel preallocation, threshold
treatments). Environments never use it. Results that depend on an intervention
are controls, not evidence of an emergent capability. `brain.diagnostics`
holds snapshot and size helpers; `brain.options` holds option names.

```sh
python -m pip install 'maturin>=1.9.4,<2'
(cd engine && maturin develop --release)       # build and install the engine
python -m unittest discover -s tests           # Python tests
(cd engine && cargo test)                     # Rust mechanism tests
python -m experiments.engine_regression        # check against the engine's recorded traces
```

`experiments.engine_regression` replays a seeded workload and compares actions,
spikes and final neural state with `tests/data/engine_traces.json.gz`. Re-record
the traces (`--record`) only for an intended, documented behaviour change. The
[migration checklist](RUST_MIGRATION_CHECKLIST.md) records the migration and its
performance results.

### Experiment configs

The knowledge-stability, game-retention, dungeon-systems-trace and detour runners accept
`--config` with a [preset name](configs/) or a TOML path. `--override KEY=VALUE`
applies after the file or named `--conditions` settings, over the runner's
defaults. Save local experiment logs in `results/`. For example:

```sh
mkdir -p results
python -m experiments.dungeon_systems_trace --config dungeon_brake_3_5 \
  --override failed_action_brake=3.5 --seeds 29 --jobs 1 > results/trace.jsonl
```

`baseline` is the plain associative reward-only control, not the historical
game-retention `--conditions baseline` (which keeps all integrated systems).
`integrated_default` is the generalization-tournament winner: `biological_64`
plus the 3.5-strength failure brake and jitter (identical to `dungeon_brake_3_5`).
`integrated_previous` keeps the earlier full-stack preset. The Python constructor's
reward-enabled fallback (`INTEGRATED_OPTIONS`) is promoted to the same stack;
`INTEGRATED_PREVIOUS_OPTIONS` and `PREVIOUS_DEFAULTS` reproduce earlier brains. `biological_64` adds
symmetric inertia, temporal context and gating, and `dungeon_brake_3_5` adds the
3.5-strength failure brake and jitter. The latter is an alias for the existing
`d2-nogo-brake-3.5` condition in both game runners. `vte_lookahead` adds conjunctive
(feature × efference copy) forward synapses, per-feature predictability precision and a covert,
read-only lookahead before motor competition; `vte_brake` combines it with the failure brake (see
[EXPERIMENTS.md](EXPERIMENTS.md#action-conditioned-forward-synapses-and-covert-vte-lookahead)).
`vte_referee` adds lookahead to `integrated_default` with a reliability-gated,
mean-preserving habit/lookahead referee (see
[EXPERIMENTS.md](EXPERIMENTS.md#promoted-default-and-the-reliability-gated-vte-referee)).
The Python constructor now selects the `vte_referee` settings by default for
associative brains that include both reward and prediction systems. Explicitly
loaded named presets retain their own frozen settings, including
`integrated_default` for matched comparisons.
On the adaptive-theta experiment branch, this preset uses `vte_max_depth = 6`,
brake decay `0.985`, and `failed_action_clear_on_reward = true`. Sweeps stop
on low prediction precision, a stalled transition or a valued landmark, and
back up the discounted peak critic value. The greedy rollout is engineered
orchestration over learned synapses. Other presets keep depth one and the
legacy reward-reset behavior; `vte_max_depth` accepts integers 1 through 12.
Episode starts already clear failure brakes; the new reward-reset option
clears all transient brakes on positive feedback without resetting neural activity.
Since experiment #37, the named `vte_referee` and `integrated_default` presets also set
`reward_td = true` (`td_discount = 1.0`); the implicit Python constructor fallback still
leaves TD off, so historical runners are unchanged. `integrated_previous` is untouched
(see [EXPERIMENTS.md](EXPERIMENTS.md#37-promoting-td-bootstrapping-into-the-referee-preset)).
`vte_referee_td` (now identical to `vte_referee`) and the lookahead ablation
`td_brake_no_vte` are kept so #37 can be reproduced by name.
`subgoal_referee` is `vte_referee` plus `reward_td = true` and an opt-in, actor-only
`subgoal_dopamine_gain = 0.35` pulse for newly appeared, forward-predictable, rarely seen
relays after the brain's own action. It is experimental and not promoted: a matched
TD-only control scored better (see
[EXPERIMENTS.md](EXPERIMENTS.md#36-endogenous-controllable-subgoal-dopamine)).
`--config` accepts several presets, which run as separate conditions.
`experiments.sensorimotor_detour` also accepts `--config`, `--conditions` and
`--override`; without them it runs the legacy aversive baseline/recurrent pair.

Each trial's JSONL output starts with a `type: "metadata"` record containing the
exact `config_toml` used to build its brain, followed by the unchanged result
record(s). Seeds and action menus are runner inputs, not preset options. To
reopen a saved construction snapshot directly, use
`spikebrain_engine.Engine.from_toml(path, overrides=None)`. The dict constructor
and `brain.create_brain` are unchanged. Direct TOML construction fills omissions
from neutral Rust defaults; the experiment runners keep their own defaults,
such as TD learning in the dungeon.

### Generalization tournament

`experiments.generalization_tournament` scores candidate configs on matched
seeds across #18 sequential stability, the Red → Blue dungeon, delayed doors,
signaling and both seasonal-foraging games. It normalises eight metrics to
[0, 1] and ranks candidates by geometric mean, mean and worst metric:

```sh
python -m experiments.generalization_tournament --stage screen --jobs 10 --output results/screen.jsonl > screen.md
python -m experiments.generalization_tournament --stage confirm --finalists-from results/screen.jsonl --jobs 10 --output results/confirm.jsonl > confirm.md
```

`--presets` accepts grid names, preset names or TOML paths. Results and the
normalisation scale are in
[EXPERIMENTS.md](EXPERIMENTS.md#generalization-tournament-and-vte-habit-arbitration).

## Shared-brain experiment

### Local web demo

Run the interactive Rule Crossing demo locally with the installed Rust engine:

```sh
.venv/bin/python -m demo
```

Then open <http://127.0.0.1:8000>. Each round sends raw traveler traits to a
shared brain, receives its chosen gate, and returns only the environmental
outcome as reward. The held-out score is measured on a copied brain with
learning disabled; neural counters and action drive are read-only displays.
The hidden rule is selected by the environment and is not included in the
brain's observation. The spike-route panel records the cells that fired and
the active contacts that carried drive during the latest decision. This is a
demonstration interface, not a benchmark result.

`SpikingBrain` shares sensory receptors and relays across action groups on one
spiking lattice. Rule Crossing reuses one brain across its selected levels and
rules; relational games reuse one across selected games; the playground uses one
brain **per agent**. These are separate runs unless explicitly combined in the
lifetime experiment. Several former task-specific scaffold controllers have been removed:

```sh
python3 -m experiments.unified_brain --seeds 17 29 47 --trials 1000
python3 -m experiments.unified_brain --seeds 17 29 47 --trials 1000 --order vault-first
python3 -m experiments.unified_brain --seeds 17 29 47 --trials 1000 --plasticity aversive-competitive --trace
python3 -m experiments.unified_temporal --seeds 17 29 47 --trials 2000
python3 -m experiments.unified_lifetime --seeds 17 29 47 --relational-trials 1000
python3 -m experiments.unified_lifetime --seeds 17 29 47 --relational-trials 1000 --foraging --dungeon-episodes 256
python3 -m experiments.unified_lifetime --seeds 17 29 47 --relational-trials 1000 --relay-copies 2
python3 -m experiments.context_fixed_budget --seeds 17 29 47 --trials 512
python3 -m experiments.context_crosslink --seeds 17 29 47
python3 -m experiments.context_recurrent --seeds 17 29 47 --trials 512
python3 -m experiments.context_autapse --seeds 17 29 47 --trials 1024
python3 -m experiments.context_door_recurrence --seeds 17 29 47 --modes off full
python3 -m experiments.observation_transfer --seeds 17 29 47 59 61 67
python3 -m experiments.observed_lifetime --seeds 17 29 47
python3 -m experiments.fixed_sensory_budget --seeds 17 29 47 --trials 512
python3 -m experiments.fixed_lifetime --seeds 17 29 47 --modes off tags transmission plasticity combined full
python3 -m experiments.fixed_lifetime --seeds 17 29 47 --modes off full --recurrent-context
python3 -m experiments.games playground --seeds 17 29 --rounds 100 --sleep-every 0
python3 -m experiments.games foraging-shared --seeds 17 29 47
python3 -m experiments.games dungeon-shared --seeds 17 29 47
python3 -m experiments.games adaptive-dungeon-shared --seeds 17 29 47
python3 -m experiments.games inspection-shared --seeds 17 29 47
python3 -m experiments.games inspection-transfer-shared --seeds 17 29 47
python3 -m experiments.games signaling-shared --seeds 17 29 47
python3 -m experiments.games context-doors-shared --seeds 17 29 47
python3 -m experiments.games distractors-shared --seeds 17 29 47
python3 -m experiments.games shells-shared --seeds 17 29 47
python3 -m experiments.games.curiosity --seeds 17 29 47 --schedule balanced
python3 -m rule_crossing --level 4 5 6 --seeds 17 19 --trace
python3 -m experiments.relational_games --game matching delayed --seeds 17 29 --episodes 1000 --delay 2
```

The multi-environment experiment trains the same brain on Rule Crossing and the
playground vault, then probes retention; an isolated-brain control receives the
same task experience. The vault is directly observed in this experiment, not
solved through communication. The encoder, available action groups, and reward
are external experimental infrastructure. Ordinary `SpikingBrain` sensory
vocabulary grows organically; fixed-hashed sensory studies are explicit
fixed-size controls, not the default brain. Some mechanism studies still use
separate designed circuits. See
[protocol, results and remaining work](EXPERIMENTS.md#one-brain-across-environments).
Foraging, dungeon, inspection and its transfer test, signaling, delayed doors,
distractors, shell game and curiosity expose injectable shared-brain paths.
The new paths do not import the removed controllers' knowledge. In playground,
channel pulses, outcomes and witnessed actions are sensory observations;
witnessed actions receive no direct motor credit. Their retention is the
lattice's responsibility. The opt-in fixed-sensory experiments hash raw
features and pairs into a fixed receptor pool; collisions and limited evidence
prevent treating them as the default solution.
The `observed_lifetime` protocol now also defaults to a growing `SpikingBrain`
with recurrent sensory learning. Its earlier fixed-hash lifetime scores in
`GAMES.md` are historical and do not describe the current runnable protocol.
Experimental activity tags and local context modulation are opt-in. Learned relay
self-excitation is experimental and enabled in the playground. It supports a small temporal probe but is
not yet demonstrated to improve general shared-brain learning; see the
[fixed-budget protocol and limitations](EXPERIMENTS.md#experimental-activity-tags-and-local-context)
and [failure modes](FAILURE_MODES.md).

### Experimental associative recurrence

`create_brain(menus, seed, associative=True)` enables generic learned
cross-relay connections, local inhibitory plasticity, recurrent synaptic
scaling and internally scheduled intrinsic regulation and consolidation. Receptors and
connectivity grow inside the brain when it receives raw observations through
`sense()` or `choose()`; experiments do not preallocate its sensory vocabulary.
Observations and terminal feedback do not reset associative neural activity.
Regulation runs on the brain's own learning clock without clearing activity.
This is separate from `recurrent_context=True`, and neither the default brain
nor existing game defaults are changed. Sensory retirement with
`sleep(compact=True)` is not supported in this mode.

```sh
python3 -m experiments.associative_memory --seeds 17 29 47 --repeats 16
python3 -m experiments.associative_memory --seeds 17 29 47 --repeats 16 --game-trials 256
```

The first command probes association recall and interference; the second also
compares current detour performance. These are controlled experiments, not
claims of recovered working memory or planning. Associative mode encodes only
raw single features: it does not supply
precomputed feature-pair conjunctions. The older singleton/pair encoder remains
unchanged in other modes. See [mechanisms and limitations](EXPERIMENTS.md#experimental-associative-recurrence).

### Experimental developing neural systems

The remaining proposed mechanisms are available together or separately:

```python
brain = create_brain(
    menus, seed, systems=("short-term", "reward", "replay", "prediction"),
)
```

These options enable associative mode internally. With `"reward"`, the
integrated mechanisms (`INTEGRATED_OPTIONS`) are also on by default:
inhibitory readout, error-driven conjunction cells, reliability-weighted
credit, fast synaptic memory with consolidation, and sensory working memory
cleared by action, plus the promoted stability stack (symmetric synaptic
inertia 64 with competence gating, temporal context, uncertainty pause,
context-gated plasticity, and the 3.5 failed-action brake with jitter).
Pass `INTEGRATED_PREVIOUS_OPTIONS` from `brain.options` to reproduce the
brain before that promotion, or `PREVIOUS_DEFAULTS` to reproduce the
pre-integration brain; see
[integrated default](EXPERIMENTS.md#integrated-default) and
[selective working memory](EXPERIMENTS.md#selective-working-memory).
The systems add heterogeneous synaptic facilitation and depression,
spike-based reward prediction with elapsed-time neural eligibility, a fast
temporal population coupled to slower sensory plasticity, internally
initiated spontaneous replay and motor efference copies.

Opt-in temporal-difference learning (`reward_td=True`) lets value propagate
through multi-step tasks. Novelty curiosity (`novelty_gain`) and suppressing
contacts after TD shortfalls did not help in the initial dungeon
experiments. With `reward_td=True` and `frustration_gain=1.0`, the opt-in
`frustration_mode="growth"` routes shortfalls to sensory conjunction growth.
Five of six seeds learned the courtyard route with growth, versus two of
six with TD alone. All frozen blue-key starts failed.
[Dungeon experiments](EXPERIMENTS.md#follow-up-on-frustration-and-sensory-conjunctions)

Episode boundaries leave neural credit and activity to the learner. The
empty `systems=()` default preserves previous behavior.

With `"reward"` enabled, actor credit uses three local mechanisms:

- A short spike-timing window (`reward_pairing_decay=0.5`) decides which
  contacts a postsynaptic spike tags, while each tag still lasts about 100
  ticks.
- Tag capture (`reward_tag_capture=1.0`) consumes tags in proportion to
  `|reward|` when an outcome converts them into plasticity.
- Reconsolidation (`reward_reconsolidation=True`) lets a negative error
  revise a reactivated contact's consolidated component.

Together they made simple acquisition, relearning and lifetime retention
reliable.

Associative brains also gate recurrent association by sensory evidence
(`predictive_associations=True`). A contact strengthens only when its target
has recent input of its own, and weakens when it drives an unsupported target
during an observation. This made A→B→C partial-cue recall reliable and
reduced pattern completion between overlapping patterns. Opt-in slow
readout currents (`readout_decay=0.5`) let recently active relays keep
driving motor decisions for a few ticks.

The always-present observation channel also learns action priors
(`bias_credit=True`, actor credit only). Opt-in feedforward inhibitory
readout (`inhibitory_readout=True`) grows one interneuron per sensory channel
whose never-excitatory motor contacts learn evidence *against* actions. It
separates overlapping patterns presented at the decision; see
[overlapping patterns](EXPERIMENTS.md#overlapping-patterns-inhibitory-readout-and-bias-credit).
Opt-in `reward_alarm_gain` amplifies learning from unexpected punishment after
recent surprising failures. It was a mixed result. Opt-in `surprise_exploration` scales exploration noise
by recent unexpected prediction error; it did not help. See
[punishment strength](EXPERIMENTS.md#punishment-strength-and-adaptive-alarm).
Opt-in fast synaptic memory (`reward_fast_gain`) lets recent outcomes briefly
dominate consolidated readout weights. It made foraging profitable under
unannounced seasonal rule changes but costs stationary discrimination; see
[seasonal foraging](EXPERIMENTS.md#seasonal-foraging-fast-synaptic-memory).
Opt-in `conjunctions=True` grows coincidence-detecting cells for feature pairs
that keep arriving with consistent prediction errors. Seasonal clues (light,
flowering, day length) are available in that experiment; see
[seasonal clues](EXPERIMENTS.md#seasonal-clues-and-error-driven-conjunction-cells).
Combined with reliability-weighted credit (`reward_attention=True`) and
fast-to-slow consolidation in conjunction cells
(`conjunction_fast_consolidation=0.1`), the brain learns to use the clues. It
switches to the right food when a season returns, before any new outcome,
and a conjunction lesion removes this; see
[seasonal savings](EXPERIMENTS.md#seasonal-savings-reliability-weighted-credit-and-conjunction-consolidation). Pass
`reward_pairing_decay=None, reward_tag_capture=0.0,
reward_reconsolidation=False, predictive_associations=False,
bias_credit=False` to reproduce the earlier rules. See the
[credit-assignment investigation](EXPERIMENTS.md#simple-acquisition-credit-assignment-investigation)
[foraging reversal](EXPERIMENTS.md#foraging-reversal-and-reconsolidation)
and [pattern completion](EXPERIMENTS.md#16-action-report-pattern-completion-and-evidence-gated-association).

```sh
python3 -m experiments.learner_curriculum --seeds 17 29 47 --trials 128 --conditions baseline full full-previous-defaults full-legacy-credit full-no-reconsolidation full-no-predictive full-no-bias-credit full-inhibitory full-alarm no-short-term no-reward no-replay no-prediction
python3 -m experiments.simple_learning --seeds 17 29 47 59 61 67 --intervals 4 32 --conditions associative reward reward-legacy-credit reward-pairing-only reward-capture-only full full-legacy-credit
python3 -m experiments.neural_scaling --features 32 128 512 2048 --ticks 256
```

The curriculum provides increasingly demanding environments and quiet elapsed
time, not neural construction, resets or forced sleep. Frozen probes and
deliberate lesions are separate scientific controls. These are experimental
mechanisms, **not a demonstrated world model or planner**. See
[protocol, limitations and CPU/GPU measurements](EXPERIMENTS.md#experimental-developing-neural-systems).

## Recall an association through shared connections

> **Historical, removed experiments:** `experiments.associative_lattice` and
> `experiments.retention_benchmark` used a separate hand-wired `4 × 12` lattice
> and were removed with the Rust migration. The description and results below
> are archived, not reproducible commands or shared-brain results.

These were small, generic spiking-connection mechanism demonstrations, not
evidence of general reasoning. The former supervised picture-word and
association-stress experiments used separate task-specific wiring and have
been removed. Their measurements are archived in
[EXPERIMENTS.md](EXPERIMENTS.md), not reproducible commands or shared-brain
results.

The spiking experiments use a `4 × 12` lattice with horizontal, vertical, and diagonal neighbours. Nodes accumulate incoming pulses, leak charge each tick, fire at a threshold, and rest for two ticks after firing. Fixed inhibitory links subtract charge from neighbouring nodes. During training, adjacent excitatory nodes that fire together can form links. A short local eligibility trace also allows a recently active source node to link to a neighbour that fires a moment later. Under global decay, inactive plastic links weaken after every training tick. The retention experiment also compares active source decay, which weakens a link only when its source fires and its target does not.

Each stimulus is a hand-assigned pair of cells. Training presents `A+B` and `B+C` in separate trials, resetting node activity between presentations. The only training state that carries over is the connections and their weights. Recall starts with the same reset and runs with learning frozen. A pattern counts as active when both cells fire in the same tick. No learned excitatory link is strong enough to trigger a cell on its own.

| Probe | First three ticks |
| --- | --- |
| A before training | A, quiet, quiet |
| A after separate A, B, B, C presentations | A, quiet, quiet |
| A after training on A+B | A, B, quiet |
| A after training on A+B and B+C | A, B, C |
| C after training on A+B and B+C | C, B, A |
| D after training on A+B and B+C | D, quiet, quiet |
| A after removing the learned B→C links | A, B, quiet |

B sits next to both A and C in this layout, making the shared route possible. The probe shows that the route through B forms from the paired presentations and carries activation during recall. The trace includes every firing cell, including inhibition and partial patterns that the table leaves out.

## Learn actions from their outcomes

```sh
python3 -m experiments.sensorimotor_corridor
python3 -m experiments.sensorimotor_detour
python3 -m experiments.selective_memory
python3 -m experiments.memory_overwrite
python3 -m experiments.integrated_brain
python3 -m experiments.games.delayed_report
python3 -m experiments.games.temporal_order
python3 -m experiments.games.plastic_timescales
python3 -m experiments.scale_associations
```

A beacon provides direction and distance cues in the straight corridor. In the detour, the shared brain senses nearby exits and a brief cue at the start, and learns from terminal feedback without an external cue latch. [Corridor protocol](EXPERIMENTS.md#learn-a-sensorimotor-loop-from-delayed-reward) · [Detour results](EXPERIMENTS.md#take-a-detour-using-a-remembered-cue)

The detour, selective-memory, overwrite, integrated-sign and inspection-transfer
defaults, plus `observation_transfer`, use an organically growing
`SpikingBrain`. Their reusable functions can also accept a brain supplied by
the caller. Fixed-hashed brains belong to explicit fixed-size controls, not
these defaults. They present environment observations and scalar feedback;
they do not supply a task-specific memory or answer.

The selective-memory, late-cue overwrite and integrated-sign experiments
investigate adaptation and interference. Their historical scaffolded scores
are archived, not evidence about the current growing brain.

The current delayed-report runner uses `SpikingBrain` with recurrent context.
The former hand-wired `recurrent_readout` circuit was removed; its scores and
the old delayed-study chain are not reproducible from this branch.

Association-stress and supervised picture-word tasks used separate,
hand-wired mechanisms and are removed. Their old measurements are preserved
as historical context in [EXPERIMENTS.md](EXPERIMENTS.md), not runnable
benchmarks.

See [experiment protocols and historical results](EXPERIMENTS.md#shared-lattice-alternatives-to-historical-scaffolds).

## Consolidate experiences during sleep

```sh
python3 -m experiments.sleep_generalization
python3 -m experiments.sleep_relearning
python3 -m experiments.sleep_relearning --lifetime
python3 -m experiments.games.neural_sleep
```

The sleep generalization and relearning studies are explicit fixed-hashed
controls; they do not define the default brain's sensory budget.
Sleep still uses the shared labile/stable synapse consolidation
mechanism. The separate specialized `SleepLattice` circuit was removed.
`brain.sleep()` does not compact by default; opt-in lossy channel
retirement is experimental and has no established memory-saving or retention
benefit.
[Sleep protocols](EXPERIMENTS.md#consolidate-repeated-experiences-during-sleep)

The shared sleep mechanism consolidates labile and stable synaptic components
on the existing lattice; it does not invoke a separate replay network.
[Sleep protocols](GAMES.md#consolidate-synapses-during-neural-sleep)

## Give the brain a game

```sh
python3 -m experiments.games all --seeds 103 107 131 173
python3 -m experiments.games foraging --seeds 101 --trace
python3 -m experiments.games adaptive-dungeon --seeds 17 --trace
python3 -m experiments.games context-doors --seeds 17 --trace
python3 -m experiments.games distractors --seeds 17 --trace
python3 -m experiments.games inspection --seeds 17 --trace
python3 -m experiments.games inspection-transfer --seeds 17 --trace
python3 -m experiments.games.demonstrations all --seeds 1091 1093 1097 1103
python3 -m experiments.games.demonstrations dungeon-shared --seeds 17 29 47
python3 -m experiments.games.demonstrations foraging-shared --seeds 17 29 47
python3 -m experiments.games.demonstrations inspection-shared --seeds 17 29 47
python3 -m experiments.games.demonstrations three-gates-shared --seeds 17 29 47
```

The ordinary game names use shared-neural learners. Standalone games start fresh brains, whereas
the fixed-lifetime experiment explicitly reuses one across environments.
The games test changing food safety, dungeon navigation, partner signals and
partial cues. [Game mechanics, learning interfaces, and results](GAMES.md)

The demonstration runs present externally scheduled actions and outcomes as
sensory observations with zero self-practice. They do not assign direct motor
credit to witnessed actions. Their historic fixed-hash and direct-credit
scores are not current results and do not establish neural planning.
[Observation-only results](GAMES.md#learn-from-demonstrations-in-the-existing-games)

## Learn hidden sorting rules

```sh
python3 -m rule_crossing --level 4 5 6 --trace
python3 -m rule_crossing --level 4 --roster
```

Rule Crossing gives the spiking brain single-traveler rules and a pair progression. Levels 4, 5 and 6 require travelers to share both, at least one, or exactly one of two hidden traits. The brain receives raw trait spikes and the simulator returns gate feedback. [Simulator interface, levels, and results](rule_crossing/README.md)

With `--watch`, visible actions and outcomes are sensory observations while
the learner's motors remain silent; there is no direct motor credit for a
witnessed action. [Observation protocol and historical results](rule_crossing/README.md#learn-by-watching)

The [relational games](GAMES.md#relational-and-delayed-comparison-games) separately probe one-trait matching, two-trait matching, rule reversal, and delayed matching:

```sh
python3 -m experiments.relational_games --game matching delayed --seeds 17 29 --episodes 1000 --delay 2
```

This runner encodes raw observations and uses hidden relations only for
environment sampling, reward and scoring. It has no `--learner` or
`--comparison-cues` option. The old hand-wired delayed-study chain and its
commands are archived, not available in this branch.
