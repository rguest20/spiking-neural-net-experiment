# Homeostatic Sleep-Time Topology: Experiment Postmortem

## Summary

The idea was to let the brain reorganize its lattice during sleep: connect nearby
cells in a 2D/3D grid, expand high-conflict regions into 4D/5D, and contract
regions after they became stable.

**Conclusion: this was a useful diagnostic experiment, but it is not a good
candidate for the brain's core architecture in its current form.** It added
compute and failure modes without a reliable improvement over the existing
brain. The topology work remains isolated on the `sleep-homeostatic-topology`
branch.

The final room-acquisition treatment scored **252/288** across four seeds,
below the `main` baseline of **288/288**. An earlier grid-wired treatment scored
**216/288**. Projection growth was implicated in several seed-specific misses.
One attempt at central winner-take-all improved the room score but damaged
sign-memory retention, so that mechanism was removed.

## What the idea was

The hypothesis was that a fixed-dimensional lattice may force unrelated
experiences to share the same routes. Sleep would use local prediction error and
reversals in synaptic updates as a complexity signal. Stable regions would stay
compact; conflicting regions would receive additional cells and dimensions so
their activity could separate.

This was intended as a general neural mechanism. The environment still supplied
observations, actions and rewards; it did not supply room labels or task rules to
the brain.

## What we tried

- Assigned existing cells 2D coordinates, or retained 3D coordinates when
  present.
- Added weak plastic contacts between coordinate neighbors. The initial grid
  weight was `0.005`.
- Tracked local prediction error and synaptic update-sign reversals. Sleep
  expanded regions after complexity crossed `0.40`, and contraction required
  three sleeps below `0.12`.
- Added 4D and 5D projection cells in regions of high conflict. The initial
  cells copied their parent's incoming and outgoing routes and connected to
  nearby cells.
- Compared the topology against the same frozen room, temporal-context and
  sign-memory probes used for the existing brain.
- Ablated grid contacts and projection growth separately. We also tested seeded
  afferent variation, fixed mutual inhibition, and a central winner-take-all
  rule for projection families.
- Fixed two contraction defects: averaging conflicting weights could cancel
  both associations, and removing a region while iterating could skip the next
  region.

The implementation uses Python's standard library only. The topology remains
opt-in, and `--topology-no-projection-growth` is available as a room-task
control.

## What worked and why

### Removing ungrounded grid contacts helped

Cells were placed by their creation-order indices. In the dynamic sensory bank,
that order did not describe meaningful physical or functional locality. The
grid therefore connected unrelated relays and action routes.

On seed 17, the original-room probe scored:

| Treatment | Correct |
| --- | ---: |
| No grid, no projection growth | 72/72 |
| No grid, projection growth enabled | 72/72 |
| Grid contacts enabled, projection growth disabled | 60/72 |

The grid created **6,048 links per agent**. Disabling it improved the original
four-seed room acquisition score from **216/288** to **264/288** with the
original copied projections. Grid weight now defaults to zero; the `0.005`
setting remains available for comparison.

### Projection growth caused some acquisition failures

With grid wiring disabled, seeds 47 and 59 scored 60/72 with projections and
72/72 when projection growth was disabled. That points to the copied projection
routes as another source of interference. The copies could receive the same
input as their parent while adding another outgoing route for reward credit.

### The contraction safeguards are correct code fixes

Contraction now keeps the stronger same-sign efficacy, refuses to merge
opposing plastic weights, and safely processes every region. These prevent
known data-loss and iteration bugs. They did not establish that topology
expansion is useful for learning.

## What did not work and why

### The original grid was not a meaningful spatial layout

Proximity in a dynamically assigned tuple index is arbitrary. Weak links are
still links: they let unrelated cells exchange activity and receive plastic
updates. The resulting cross-talk reduced acquisition reliability.

### Copied projection cells were too similar to their parents

Initially, a projection copied its parent's afferents and motor routes at 55%
strength. The parent and projection could fire together, making an expanded
region duplicate the old pathway instead of separating it. This also spreads
credit across more routes. Disabling growth restored two failing room seeds.

Seeded afferent variation and fixed mutual inhibition were tried to diversify
the copies. With no central winner-take-all, the final four-seed room score was
**252/288** (seeds 17, 29, 47, 59 scored **60, 48, 72, 72**). This was worse
than the earlier no-grid copied-route result of 264/288 and below `main`.

### Central winner-take-all traded one score for catastrophic forgetting

A lattice-wide tick-time rule that allowed only one member of a parent/projection
family to fire raised the room score to **276/288**. But the sign-memory
retention panel collapsed. Across three seeds, old/new sign probes in the timer
condition fell to **4/24** and **8/24**, compared with **24/24** on the no-WTA
control. Saturation and combined sleep conditions also dropped sharply.

The winner-take-all rule was removed. The no-WTA projection treatment retained
**24/24** old and new sign examples in timer, saturation and combined-sleep
controls. A room-score improvement that erases another established capability
is not an acceptable trade.

### Growth was expensive and rarely contracted

Room runs performed 750 sleep updates at the 12,000-trial budget. Agents
reached 5D and the eight-region ceiling, accumulated roughly 92–96 extra cells,
and recorded no contractions. They repeatedly hit the region-capacity limit.
The experiment therefore spent computation on growth without demonstrating
stable, compact representations or a reliable memory benefit.

We did not record a paired wall-clock benchmark against `main`, so this report
does not claim a precise runtime multiplier. In practice, the topology runs
were materially slower and more cumbersome to iterate on.

## Earlier signal and its limits

An earlier topology configuration scored **192/192** on the clean temporal
return probe, compared with **168/192** on `main`. Reset-state and recurrent
path-cut controls remained **96/192**, and the indistinguishable-history
negative control remained **64/192**. This was a narrow positive signal, but it
did not demonstrate broader abstraction or robust room separation. Later
projection changes altered the neural dynamics, and the temporal panel was not
rerun on the final local-inhibition-only version; treat this earlier result as
historical, not as a validated benefit of the final code.

## Lessons moving forward

1. **Coordinates need meaning.** A node's storage index is not evidence that
   its neighbor is functionally related. Future spatial organization should
   derive locality from the network's actual structure or be introduced as a
   clearly labeled control.
2. **More cells do not automatically add capacity.** A copied neuron that
   receives the same drive and output route can duplicate activity and dilute
   credit instead of separating memories.
3. **Evaluate all retained capabilities.** A room-task gain is not a net gain if
   it damages associative recall or sign memory.
4. **Do not add a central selector to rescue a local mechanism.** The tested
   winner-take-all rule improved one benchmark while causing severe interference
   elsewhere.
5. **Measure cost alongside accuracy.** Record wall time, active cells, links,
   sleep work, contractions, retention and transfer in the same run.
6. **Keep the simpler brain as the reference.** Any future topology work needs
   to beat the existing architecture on multiple tasks and seeds without
   sacrificing previously learned behavior.

## Decision

Keep this implementation, controls and notes on the isolated
`sleep-homeostatic-topology` branch. Do not make it the core brain architecture
or merge it into `main` on the current evidence. The experiment was worthwhile
because it exposed arbitrary grid cross-talk, duplicated credit routes and
dangerous global competition. It did not justify the ongoing compute and
complexity.

The current branch passes **176 software tests**. Cognitive results remain
mixed and are documented above; passing software tests is not evidence that
homeostatic topology improves learning.
