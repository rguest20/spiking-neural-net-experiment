"""An experimental sparse encoder with independent winner-take-all feature pools."""

import math
import random


class CompetitiveEncoder:
    """Adapt prototypes from unlabelled inputs, activating one cell per pool."""

    def __init__(self, width: int, *, pools: int = 4):
        if pools < 1 or width < pools or width % pools:
            raise ValueError("feature width must be a positive multiple of the pool count")
        self.pools = pools
        self.pool_size = width // pools
        self.prototypes: list[list[tuple[float, ...]]] = []

    @staticmethod
    def winner(sample: tuple[float, ...], pool: list[tuple[float, ...]]) -> int:
        return min(range(len(pool)), key=lambda index: math.dist(sample, pool[index]))

    def fit(self, samples: list[tuple[float, ...]], rng: random.Random, *, passes: int = 4):
        if not samples or passes < 1:
            raise ValueError("encoder fitting requires samples and a positive number of passes")
        order = samples.copy()
        self.prototypes = []
        for _ in range(self.pools):
            pool = rng.sample(samples, min(len(samples), self.pool_size))
            pool.extend(rng.choices(samples, k=self.pool_size - len(pool)))
            for lesson in range(passes):
                rng.shuffle(order)
                rate = 0.25 / (1 + lesson)
                for sample in order:
                    winner = self.winner(sample, pool)
                    pool[winner] = tuple(weight + rate * (value - weight)
                                         for weight, value in zip(pool[winner], sample, strict=True))
            self.prototypes.append(pool)

    def encode(self, sample: tuple[float, ...]) -> tuple[int, ...]:
        if not self.prototypes:
            raise ValueError("fit the competitive encoder before encoding samples")
        return tuple(index * self.pool_size + self.winner(sample, pool)
                     for index, pool in enumerate(self.prototypes))
