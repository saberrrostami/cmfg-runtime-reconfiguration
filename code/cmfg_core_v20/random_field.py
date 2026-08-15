"""Order-invariant indexed random field for common-random-number experiments."""
from __future__ import annotations
import hashlib
import math
from statistics import NormalDist
import numpy as np

class IndexedRandomField:
    def __init__(self, seed: int):
        self.seed = int(seed)

    def _digest(self, stream: str, *index: object) -> bytes:
        key = '|'.join([str(self.seed), stream, *map(str, index)]).encode('utf-8')
        return hashlib.sha256(key).digest()

    def uint64(self, stream: str, *index: object) -> int:
        return int.from_bytes(self._digest(stream, *index)[:8], 'big', signed=False)

    def uniform(self, stream: str, *index: object) -> float:
        # Open interval protects inverse-CDF normal generation.
        return (self.uint64(stream, *index) + 0.5) / (2**64)

    def uniform_range(self, low: float, high: float, stream: str, *index: object) -> float:
        return float(low) + (float(high) - float(low)) * self.uniform(stream, *index)

    def normal(self, mean: float, sd: float, stream: str, *index: object) -> float:
        if float(sd) == 0.0:
            return float(mean)
        u = min(1.0 - 1e-15, max(1e-15, self.uniform(stream, *index)))
        return float(mean) + float(sd) * NormalDist().inv_cdf(u)

    def randint(self, low: int, high_inclusive: int, stream: str, *index: object) -> int:
        if high_inclusive < low:
            raise ValueError((low, high_inclusive))
        span = high_inclusive - low + 1
        return int(low + self.uint64(stream, *index) % span)

    def bernoulli(self, probability: float, stream: str, *index: object) -> bool:
        return self.uniform(stream, *index) < min(1.0, max(0.0, float(probability)))

    def poisson(self, rate: float, stream: str, *index: object) -> int:
        rng = np.random.default_rng(self.uint64(stream, *index))
        return int(rng.poisson(max(0.0, float(rate))))

    def permutation(self, n: int, stream: str, *index: object) -> list[int]:
        return sorted(range(int(n)), key=lambda j: self.uint64(stream, *index, j))
