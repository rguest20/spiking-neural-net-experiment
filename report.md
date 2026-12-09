#### Promoted default and the reliability-gated VTE referee

**Default promotion.** `configs/integrated_default.toml` now holds the
tournament winner `bio64_brake_jitter`. That is `biological_64` with
`failed_action_brake = 3.5`, `failed_action_decay = 0.90` and
`failure_jitter_gain = 0.35`, the same content as `dungeon_brake_3_5.toml`.
The previous preset is kept as `configs/integrated_previous.toml`.

The promotion is at preset level only:
- `brain.options.INTEGRATED_OPTIONS` and `PREVIOUS_DEFAULTS` are unchanged.
- `brain.engine.resolve_options` applies those dictionaries as implicit
  fallbacks to every reward-enabled brain, including `associative=False`
  brains, where context-gated plasticity is invalid. Changing them would
  silently alter every historical runner and the regression fixtures.
- The new constant `brain.options.INTEGRATED_DEFAULT` documents the promoted
  preset. Runners opt in through `--config integrated_default`.
- `knowledge_stability --conditions full` now aliases `integrated_previous`,
  so it is unchanged.

**Referee mechanism.** This replaces the attenuation arbiter, a negative
result described above. `vte_habit_attenuation` keeps its name, its [0, 1]
range and its requirement for `vte_lookahead`, but its meaning changes:

- **Forward reliability:** For each candidate efference copy, reliability
  is experience × precision.
  - Experience is the mean of n/(n + 8) over the current features' visit
    counts n for that (feature, efference) pair.
  - Precision is the ŷ-weighted mean predictability precision of the
    conjunctive prediction.
  - The motor-only marginal fallback never counts.
  - The motors' mean gives `forward_reliability`. An untrained model, or a
    task without post-action observations (Signaling, non-felt foraging),
    gives 0.
- **Habit uncertainty:** 1 while the uncertainty pause is set, or while any
  active contact onto a candidate motor carries a failure brake; otherwise 0.
  Raw outcome shortfall no longer triggers it.
- **Arbitration weight:** α = clamp(a × reliability × uncertainty, 0, 1).
- **Arbitration:** When α > 0, a zero-sum current is injected:

  ```text
  referee_i = α·spread·(vte_i − mean vte) − α·(habit_i − mean habit)
  ```

  - `habit` is the unbraked habitual readout.
  - `spread = max(max habit − min habit, 0.12)`.
  - `vte_i` is the covert score `value_gain·V(ŝ′) + change_gain·Δs`.
  - Habit contrast is compressed by (1 − α) around its mean, and a VTE
    preference scaled to the habit range is added.
  - Mean drive is unchanged. The raw VTE bias is not also applied, and the
    synaptic brake still acts afterwards.
- **Inactive behaviour:** When α = 0, behaviour is bit-identical to the
  brake + jitter brain.

The reliability, uncertainty and α are computed from internal signals.
However, the combination rule is a fixed arbitration formula in code, not a
learned prefrontal or striatal circuit.

The preset is `configs/vte_referee.toml`: `integrated_default` plus
`vte_lookahead = true`, value gain 1.0, change gain 0.5,
`forward_model_rate = 0.15` and attenuation 0.70.

The tournament grid entry `bio64_vte_brake_arbiter` now runs with the
referee semantics. It no longer reproduces the table above.

**Tests.** Four Rust tests in `engine/tests/vte_lookahead.rs` cover the
referee:
- **Mean preservation:** Mean drive is preserved exactly, and spread is
  exactly (1 − α) × the original with the VTE gains set to 0.
- **Reliability gating:** An untrained forward model keeps α = 0 even while
  the brake triggers uncertainty. Trajectory, weights and clock are then
  bit-identical to the non-VTE brake + jitter brain.
- **Override:** A trained model overrides a 4.0 habit only when that habit's
  contact is braked. It does not win at attenuation 0, or at 0.7 with no
  brake. Every drive stays above 0.5.
- **Validation:** The option requires lookahead.

Other checks:
- `cargo test` passes 95 tests in both feature modes, and the 271 Python
  tests pass.
- `engine_regression` and the Seed-29 `dungeon_brake_3_5` hash
  (`84ce084b…`) are unchanged.

**Screen (6 seeds, 17–67).**

| Candidate | Seq speed | Seq retention | Dungeon RaR/BaB/RaB (/180) | Doors | Signaling | Foraging | Cued | mean | geo | min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vte_referee` | 0.942 | 0.967 | 176/120/26 | 0.781 | 1.000 | 25.0 | 49.0 | 0.798 | 0.754 | 0.289 |
| `integrated_default` | 0.942 | 0.967 | 163/119/10 | 0.781 | 1.000 | 25.0 | 49.0 | 0.771 | 0.665 | 0.111 |
| `vte_referee_off` (attenuation 0) | 0.909 | 0.965 | 118/103/11 | 0.781 | 1.000 | 26.7 | 49.0 | 0.743 | 0.647 | 0.122 |
| `biological_64` | 1.000 | 1.000 | 124/93/0 | 0.781 | 0.956 | 16.0 | 63.2 | 0.751 | 0.363 | 0 |
| `vte_lookahead` | 0.989 | 1.000 | 14/90/0 | 0.781 | 0.956 | 18.3 | 63.2 | 0.710 | 0.331 | 0 |

`integrated_default` reproduces the earlier `bio64_brake_jitter` screen
exactly. `vte_referee_off` is a matched ablation: the same lookahead, gains
and brake, with the raw, unarbitrated VTE bias. It is worse than both the
referee and plain brake + jitter on acquisition. That points to the referee,
not the extra lookahead, as the source of the gain.

**Confirm (12 seeds, 8,192 #18 trials).**

| Candidate | Seq speed | Seq retention | Dungeon RaR/BaB/RaB (/360) | Doors | Signaling | Foraging | Cued | mean | geo | min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vte_referee` | 0.938 | 0.985 | 350/250/58 | 0.717 | 0.999 | 38.3 | 50.3 | 0.803 | 0.761 | 0.322 |
| `integrated_default` | 0.938 | 0.985 | 340/239/10 | 0.717 | 0.999 | 38.3 | 50.3 | 0.767 | 0.608 | 0.056 |

Red after Blue per seed (/30) was:

| Seed | 17 | 29 | 47 | 59 | 61 | 67 | 71 | 79 | 83 | 89 | 97 | 101 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vte_referee` | 5 | 2 | 11 | 3 | 0 | 5 | 11 | 10 | 0 | 10 | 1 | 0 |
| `integrated_default` | 1 | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Recovery is non-zero on 10 of 12 seeds under the referee, against 2 of 12
without it. The other six metrics are bit-identical between the two arms:
- In #18 and Signaling, reliability stays at 0 or no brake fires.
- In Doors and foraging, behaviour is unchanged.

Acquisition also improves slightly.

**Hallway trace (`vte_referee`, frozen probe after Blue, Red lock,
hallway start holding the blue key).** Each row lists, in order:
- the turn;
- α, the forward reliability and the habit uncertainty;
- the mean drive (habit → final);
- the action with the highest habit drive, and the action chosen;
- the VTE change score of `unlock` and of `west`.

| Seed | Turn | α | reliability | uncertainty | mean drive | top habit → chosen | unlock Δs | west Δs |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| 29 | 1 | 0 | 0.69 | 0 | 1.596 → 1.596 | unlock 3.29 → unlock (locked) | 0.41 | 0.32 |
| 29 | 2 | 0.48 | 0.69 | 1 | 1.515 → 1.515 | unlock 3.09→2.02 → take (torch) | 0.38 | 0.33 |
| 29 | 3 | 0.48 | 0.69 | 1 | 2.090 → 2.090 | unlock 4.05→2.95 → unlock (locked) | 0.40 | 0.30 |
| 101 | 1 | 0 | 0.68 | 0 | 2.490 → 2.490 | take 5.21 → take (torch) | 0.49 | 0.34 |
| 101 | 2 | 0 | 0.72 | 0 | 2.520 → 2.520 | unlock 5.32 → unlock (locked) | 0.45 | 0.29 |
| 101 | 3 | 0.50 | 0.71 | 1 | 2.254 → 2.254 | unlock 4.86→3.68 → unlock (locked) | 0.40 | 0.29 |

What the trace shows:
- The referee engages as designed. It engages once the failed `unlock` has
  braked its contacts, keeps the mean drive exactly, and roughly halves the
  habit contrast. No motor goes quiet.
- It does not pick `west`, because the forward model still predicts the
  Blue-era outcome. Under Blue training, `unlock` while holding the blue key
  opened the door. After the switch, `unlock` keeps the largest predicted
  change (Δs 0.38–0.49) even though the door now stays locked.
- V(ŝ′) is nearly flat across actions (0.00–0.16), so value adds little
  preference.
- These two seeds are among the weakest recoveries (2 and 0 of 30). Most of
  the gain comes from seeds where compressed habits let the brake and jitter
  explore sooner.
- Precision does not help here. A stale but formerly deterministic
  transition keeps high precision until enough contradicting transitions
  are learned.

**Training statistics.** Over 1,024 Red and then 1,024 Blue episodes, seeds
29 and 101 had zero quiet episodes. The training win counts were:

| Seed | Red | Blue |
| --- | ---: | ---: |
| 29 | 637 | 595 |
| 101 | 608 | 544 |

However, α > 0 on 85–91% of training decisions, with a mean α of about 0.4.
A residual decaying brake is almost always present on some active contact,
so the binary uncertainty trigger is not selective. The referee therefore
acts mostly as a persistent blend of habit and lookahead, not as an
occasional conflict referee. The benefit comes from mean-preserving
compression, which avoids the earlier starvation, and from reliability
gating, not from selective timing.

Neural and external components:
- **Neural or synaptic:** the forward synapses, visit counts and precision;
  the habit drives; the brake.
- **External:** the arbitration formula and the binary trigger, which are
  fixed rules over internal signals. The tournament scores are evaluation
  only.

Limitations:
- The dungeon results use one 1,024-episode budget.
- Red after Blue is still at most 11 of 30 per seed, so retention is partial.
- The trigger rate makes "uncertainty gating" a misnomer in practice.
- The forward model is not revised fast enough after a rule switch.

Follow-ups are in POTENTIAL_EXPERIMENTS #24.

Reproduce:

```sh
python -m experiments.generalization_tournament --stage screen --seeds 17 29 47 59 61 67 --presets integrated_default biological_64 vte_lookahead vte_referee --jobs 8 --output referee_screen.jsonl
python -m experiments.generalization_tournament --stage confirm --presets integrated_default vte_referee --jobs 8 --output referee_confirm.jsonl
```
