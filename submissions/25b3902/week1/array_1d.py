"""Week 1 - a 1D systolic chain (1 x N).

PE i holds w[i]. x[i] is injected straight into PE i from outside.
Partial sums chain left to right: PE i's psum_in is PE (i-1)'s psum_out
from the PREVIOUS cycle, and PE 0 always gets 0. The dot product comes
out of the last PE.

Since the psum moves one PE per cycle, x[i] has to go into PE i at cycle i
(the stagger). For vector m it's cycle m + i.
"""

from pe import ProcessingElement


class SystolicRow:
    """A chain of N weight-stationary PEs computing dot products."""

    def __init__(self, n_pes):
        self.n_pes = n_pes
        self.pes = [ProcessingElement() for _ in range(n_pes)]
        self.cycle = 0
        self.trace = []     # one dict per cycle, for print_trace()

    # ------------------------------------------------------------------

    def load_weights(self, weights):
        """Load one weight per PE, in order. Wrong length -> ValueError."""
        if len(weights) != self.n_pes:
            raise ValueError(
                f"need {self.n_pes} weights, got {len(weights)}")
        for pe, w in zip(self.pes, weights):
            pe.load_weight(w)

    def step(self, act_inputs):
        """Advance the whole array by exactly one cycle.

        act_inputs[i] is the activation presented to PE i this cycle.
        Returns the psum PE N-1 has just latched (i.e. what leaves the array).
        """
        if len(act_inputs) != self.n_pes:
            raise ValueError(
                f"need {self.n_pes} activations, got {len(act_inputs)}")

        # 1) snapshot: read every psum_in from the OLD state, before anything changes
        psum_in = [0] + [pe.psum_out for pe in self.pes[:-1]]

        # 2) compute: every PE works out its next outputs using only old values
        next_state = [pe.compute(act_inputs[i], psum_in[i])
                      for i, pe in enumerate(self.pes)]

        # 3) commit: only now does any register change (this is the clock edge)
        for pe, (act_out, psum_out) in zip(self.pes, next_state):
            pe.commit(act_out, psum_out)

        # 4) record + return. read the last PE AFTER commit, otherwise
        #    the output shows up one cycle late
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
        """Stream M vectors through, vector m starting at cycle m (pipelined).

        Returns (results, total_cycles), total_cycles = N + M - 1.
        """
        n = self.n_pes
        m_count = len(activation_vectors)
        for v in activation_vectors:
            if len(v) != n:
                raise ValueError(f"each vector needs {n} elements, got {len(v)}")

        total_cycles = n + m_count - 1
        outputs = []

        # loop over CYCLES, not vectors - one step() per cycle
        for c in range(total_cycles):
            # on cycle c, PE i gets element i of vector (c - i), if that vector exists
            acts = []
            for i in range(n):
                m = c - i
                acts.append(activation_vectors[m][i] if 0 <= m < m_count else 0)
            outputs.append(self.step(acts))

        # vector m's result leaves at the end of cycle m + N - 1,
        # so the first N-1 outputs are just fill zeros
        results = outputs[n - 1:]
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

    def print_trace(self):
        """Print the cycle-by-cycle table so the wavefront shows up as a diagonal."""
        w = 5                               # column width, room for minus signs
        block = w * self.n_pes
        print(f"cyc | {'act_in':<{block}} | {'psum_out':<{block}} | {'out':>{w}}")
        print(f"----+-{'-' * block}-+-{'-' * block}-+-{'-' * w}")
        for rec in self.trace:
            acts = "".join(f"{a:{w}d}" for a in rec["act_in"])
            psums = "".join(f"{p:{w}d}" for p in rec["psum_out"])
            print(f"{rec['cycle']:3d} | {acts} | {psums} | {rec['out']:{w}d}")


if __name__ == "__main__":
    row = SystolicRow(4)
    row.load_weights([1, 2, 3, 4])
    result, cycles = row.run_single([5, 6, 7, 8])
    row.print_trace()
    print(f"\nresult = {result} (expected 70), cycles = {cycles} (expected 4)")
