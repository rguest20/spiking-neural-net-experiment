"""Generate travelers and adjudicate their choices at two complementary gates."""

import random
from collections import defaultdict, deque
from itertools import product
from math import prod

from .types import Party, Traveler


VARIATIONS = {
    "hair": ("braided", "cropped", "swept", "tied", "tousled"),
    "eyes": ("almond", "hooded", "round", "square", "starry"),
    "feet": ("bare", "boots", "sandals", "skates", "slippers"),
    "clothes": ("coat", "overalls", "poncho", "tunic", "vest"),
}
GATES = ("sun", "moon")
PAIR_LEVELS = (4, 5, 6)
LEVELS = {
    1: ("single",),
    2: ("and", "or"),
    3: ("xor", "xnor"),
    4: ("relational-and",),
    5: ("relational-or",),
    6: ("relational-xor",),
}
ROSTER_SIZES = {1: 10, 2: 12, 3: 16, **dict.fromkeys(PAIR_LEVELS, 20)}
BENCHMARK_ROWS = {1: (64, 32), 2: (16, 8), 3: (16, 8), **dict.fromkeys(PAIR_LEVELS, (32, 16))}


class Crossing:
    """World rules never enter the brain's observation or feedback."""

    def __init__(self, level: int, rule: str, seed: int):
        if rule not in LEVELS.get(level, ()):
            raise ValueError(f"{rule!r} is not a rule for level {level}")
        self.level = level
        self.paired = level in PAIR_LEVELS
        self._rule = rule
        self._random = random.Random(seed)
        self._relevant = tuple(self._random.sample(tuple(VARIATIONS), 1 if level == 1 else 2))
        self._targets = () if self.paired else tuple(self._random.choice(VARIATIONS[trait]) for trait in self._relevant)
        self._sun_for_true = self._random.choice((True, False))

    def attempt(self, party: Party, gate: str) -> bool:
        if gate not in GATES:
            raise ValueError(f"unknown gate {gate!r}")
        return (gate == self._matching_gate()) == self._matches(party)

    def _matching_gate(self) -> str:
        return "sun" if self._sun_for_true else "moon"

    def _matches(self, party: Party) -> bool:
        return self._matches_row(self.case(party))

    def _matches_row(self, bits: tuple[bool, ...]) -> bool:
        if self._rule == "single":
            return bits[0]
        if self._rule == "and":
            return all(bits)
        if self._rule == "or":
            return any(bits)
        # In pair puzzles the row records differences. The rules operate on shared traits.
        if self._rule == "relational-and":
            return not any(bits)
        if self._rule == "relational-or":
            return not all(bits)
        different = bits[0] != bits[1]
        return not different if self._rule == "xnor" else different

    def case(self, party: Party) -> tuple[bool, ...]:
        """Return the hidden truth-table row, with a true pair bit for each difference."""
        first = dict(party[0])
        if self.paired:
            second = dict(party[1])
            return tuple(first[trait] != second[trait] for trait in self._relevant)
        return tuple(first[trait] == value for trait, value in zip(self._relevant, self._targets, strict=True))

    def describe_rule(self) -> str:
        if self.paired:
            clues = ", ".join(f"shared {trait}" for trait in self._relevant)
        else:
            clues = ", ".join(f"{trait}={value}" for trait, value in zip(self._relevant, self._targets, strict=True))
        return f"{self._rule} on {clues} sends a match to {self._matching_gate()}"

    @staticmethod
    def _travelers() -> list[Traveler]:
        return [tuple(zip(VARIATIONS, values, strict=True)) for values in product(*VARIATIONS.values())]

    @staticmethod
    def describe_party(party: Party) -> str:
        return " | ".join(", ".join(f"{trait} {value}" for trait, value in traveler) for traveler in party)

    def roster(self, count: int | None = None) -> tuple[str, list[Party]]:
        """Return a gate and distinct travelers that satisfy this puzzle's rule."""
        count = ROSTER_SIZES[self.level] if count is None else count
        if count < 1 or (self.paired and count % 2):
            raise ValueError("a roster needs a positive traveler count and complete pairs at Levels 4–6")
        travelers = self._travelers()
        if self.paired:
            parties = self._matching_pairs(travelers, count // 2)
        else:
            rows: dict[tuple[bool, ...], list[Party]] = defaultdict(list)
            for traveler in travelers:
                party = (traveler,)
                if self._matches(party):
                    rows[self.case(party)].append(party)
            eligible = sum(map(len, rows.values()))
            if count > eligible:
                raise ValueError(f"this rule has only {eligible} distinct matching travelers")
            groups = list(rows.values())
            self._random.shuffle(groups)
            for group in groups:
                self._random.shuffle(group)
            remaining = deque(groups)
            parties = []
            while len(parties) < count:
                group = remaining.popleft()
                parties.append(group.pop())
                if group:
                    remaining.append(group)
        self._random.shuffle(parties)
        return self._matching_gate(), parties

    def _matching_pairs(self, travelers: list[Traveler], count: int) -> list[Party]:
        self._random.shuffle(travelers)
        pairs = []
        matching_rows = tuple(row for row in product((False, True), repeat=2) if self._matches_row(row))
        first_row = self._random.randrange(len(matching_rows))
        while travelers and len(pairs) < count:
            first = travelers.pop()
            preferred = matching_rows[(first_row + len(pairs)) % len(matching_rows)]
            partner = next((i for i, second in enumerate(travelers) if self.case((first, second)) == preferred), None)
            if partner is None:
                partner = next((i for i, second in enumerate(travelers) if self._matches((first, second))), None)
            if partner is not None:
                pairs.append((first, travelers.pop(partner)))
        if len(pairs) < count:
            raise ValueError(f"this draw formed {len(pairs)} distinct matching pairs; request a smaller roster")
        return pairs

    def parties(self, *, pair_practice: int | None = None) -> tuple[list[Party], list[Party]]:
        """Sample balanced, disjoint practice and held-out parties."""
        practice, held_out = [], []
        counts = BENCHMARK_ROWS[self.level]
        if pair_practice is not None:
            # Matching both fields yields the smallest pool of unordered pairs.
            groups = prod(len(VARIATIONS[trait]) for trait in self._relevant)
            members = prod(len(variants) for trait, variants in VARIATIONS.items() if trait not in self._relevant)
            capacity = groups * members * (members + 1) // 2
            if not self.paired or pair_practice % 4 or not 4 * counts[0] <= pair_practice <= 4 * (capacity - counts[1]):
                raise ValueError("pair practice requires Levels 4–6 and a feasible multiple of four of at least 128")
        if self.paired:
            buckets = {row: self._pairs(row, sum(counts)) for row in product((False, True), repeat=2)}
        else:
            buckets = defaultdict(list)
            for traveler in self._travelers():
                party = (traveler,)
                buckets[self.case(party)].append(party)
        for parties in buckets.values():
            self._random.shuffle(parties)
            practice.extend(parties[:counts[0]])
            held_out.extend(parties[counts[0]:sum(counts)])
        self._random.shuffle(practice)
        self._random.shuffle(held_out)
        if pair_practice is not None and pair_practice > len(practice):
            excluded = {frozenset(party) for party in (*practice, *held_out)}
            extra_per_row = (pair_practice - len(practice)) // 4
            for row in product((False, True), repeat=2):
                practice.extend(self._pairs(row, extra_per_row, excluded=excluded))
            self._random.shuffle(practice)
        return practice, held_out

    def _random_traveler(self) -> Traveler:
        return tuple((trait, self._random.choice(variants)) for trait, variants in VARIATIONS.items())

    def _pairs(
        self, row: tuple[bool, ...], count: int, *, excluded: set[frozenset[Traveler]] | None = None,
    ) -> list[Party]:
        pairs = []
        used = set() if excluded is None else excluded.copy()
        while len(pairs) < count:
            first = self._random_traveler()
            left = dict(first)
            second = dict(self._random_traveler())
            for trait, differs in zip(self._relevant, row, strict=True):
                variants = tuple(value for value in VARIATIONS[trait] if value != left[trait])
                second[trait] = self._random.choice(variants) if differs else left[trait]
            party = first, tuple(second.items())
            unordered = frozenset(party)
            if unordered not in used:
                used.add(unordered)
                pairs.append(party)
        return pairs
