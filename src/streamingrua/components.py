"""Component-aware incremental weighted independent set solver."""
from functools import lru_cache
from .stream import Stream

class ComponentStream(Stream):
    def _reset(self):
        edges, p = self.edges.copy(), self.p.tolist()

        @lru_cache(self.cache)
        def solve(mask):
            if not mask:
                return 0., 0
            remaining = mask
            isolated = 0
            components = []
            while remaining:
                seed = remaining & -remaining
                remaining ^= seed
                if not edges[seed.bit_length()-1] & mask:
                    isolated |= seed
                    continue
                component = seed
                frontier = seed
                while frontier:
                    bit = frontier & -frontier
                    frontier ^= bit
                    neighbors = edges[bit.bit_length()-1] & remaining
                    remaining ^= neighbors
                    component |= neighbors
                    frontier |= neighbors
                components.append(component)
            if isolated or len(components) > 1:
                value = sum(p[j] for j in range(len(p)) if isolated >> j & 1)
                chosen = isolated
                for component in components:
                    v, s = solve(component)
                    value += v
                    chosen |= s
                return value, chosen
            m, degree, i = mask, -1, 0
            while m:
                j = (m & -m).bit_length()-1
                k = (edges[j] & mask).bit_count()
                if k > degree:
                    degree, i = k, j
                m &= m-1
            rest = mask ^ (1 << i)
            v, s = solve(rest & ~edges[i])
            u, h = solve(rest)
            return (v+p[i], s | (1 << i)) if v+p[i] >= u else (u, h)

        self.solve = solve
