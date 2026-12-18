"""Week 1-a 1D systolic chain of N weight-stationary PEs.
PE i holds w[i]. x[i] is injected directly into PE i. Partial sums chain
PE i-1 -> PE i with a one-tick hop; PE 0's psum_in is always 0. The finished
dot product leaves PE N-1.
Schedule: element i of vector m enters PE i at tick m + i.
"""

from pe import ProcessingElement


class SystolicRow:
    """A chain of N weight-stationary PEs computing dot products."""

    def __init__(self, n_pes):
        self.n_pes = n_pes
        self.pes = [ProcessingElement() for _ in range(n_pes)]
        self.cycle = 0
        self.trace = []     # one dict per tick, for print_trace()

    # ------------------------------------------------------------------

    def load_weights(self, weights):
        """Load one weight per PE, in order. len(weights) must equal n_pes."""
        if len(weights) != self.n_pes:
            raise ValueError(
                f"expected {self.n_pes} weights, got {len(weights)}")
        for pe, w in zip(self.pes, weights):
            pe.load_weight(w)

    def step(self, act_inputs):
        """Advance the array by exactly one tick.
        Returns the psum PE N-1 has just latched (read AFTER commit).
        """
        if len(act_inputs) != self.n_pes:
            raise ValueError(
                f"expected {self.n_pes} activations, got {len(act_inputs)}")

        # 1. Snapshot: every psum_in comes from the OLD registers.
        psum_in = [0] + [pe.psum_out for pe in self.pes[:-1]]

        # 2. Compute: every PE works out its next state from old values only.
        next_state = [pe.compute(a, p)
                      for pe, a, p in zip(self.pes, act_inputs, psum_in)]

        # 3. Commit: only now does any register change (the clock edge).
        for pe, (act_out, psum_out) in zip(self.pes, next_state):
            pe.commit(act_out, psum_out)

        # 4. Record and return.
        out = self.pes[-1].psum_out
        self.trace.append({
            "cycle": self.cycle,
            "act_in": list(act_inputs),
            "psum_in": psum_in,
            "psum_out": [pe.psum_out for pe in self.pes],
            "out": out,
        })
        self.cycle += 1
        return out

    def run(self, activation_vectors):
        """Stream M vectors through, vector m starting at tick m.
        Returns (results, total_cycles) with total_cycles = N + M - 1.
        Starts from clean registers so each run is self-contained.
        """
        n, m = self.n_pes, len(activation_vectors)
        for v in activation_vectors:
            if len(v) != n:
                raise ValueError(f"each vector must have {n} elements")
        self.reset()
        total_cycles = n + m - 1
        results = []
        for c in range(total_cycles):
            # In tick c, PE i gets element i of vector c - i (if it exists).
            act_inputs = [activation_vectors[c - i][i] if 0 <= c - i < m else 0
                          for i in range(n)]
            out = self.step(act_inputs)
            # Vector j leaves PE N-1 at the end of tick j + N - 1.
            if c >= n - 1:
                results.append(out)
        return results, total_cycles

    def run_single(self, activations):
        """Convenience wrapper: one dot product. Returns (result, cycles)."""
        results, cycles = self.run([activations])
        return results[0], cycles

    # ------------------------------------------------------------------

    def reset(self):
        for pe in self.pes:
            pe.reset()
        self.cycle = 0
        self.trace = []

    def print_trace(self, show_psum_in=False):
        """Pretty-print the tick-by-tick table with aligned columns."""
        if not self.trace:
            print("(empty trace)")
            return
        # Column width fits the widest value, including a minus sign.
        values = [v for r in self.trace
                  for v in r["act_in"] + r["psum_in"] + r["psum_out"] + [r["out"]]]
        w = max(4, max(len(str(v)) for v in values) + 1)
        def cells(xs):
            return "".join(f"{x:{w}d}" for x in xs) + " "
        groups = ["act_in"] + (["psum_in"] if show_psum_in else []) + ["psum_out"]
        gw = w * self.n_pes + 1
        header = "cyc |" + "|".join(f" {g:<{gw - 1}}" for g in groups) + "| out"
        rule = "----+" + "+".join("-" * gw for _ in groups) + "+" + "-" * (w + 1)
        print(header)
        print(rule)
        for r in self.trace:
            row = "|".join(cells(r[g]) for g in groups)
            print(f"{r['cycle']:3d} |{row}| {r['out']:{w}d}")

if __name__ == "__main__":
    row = SystolicRow(4)
    row.load_weights([1, 2, 3, 4])
    result, cycles = row.run_single([5, 6, 7, 8])
    row.print_trace()
    print(f"\nresult = {result} (expected 70), cycles = {cycles} (expected 4)")
