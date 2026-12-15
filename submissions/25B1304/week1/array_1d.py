"""Week 1 — a 1D systolic chain.

N processing elements chained together, computing a dot product.

STRUCTURE (read this carefully — it is the thing the worksheet makes you
internalise, and it is exactly one column of the 2D array you build in
Week 2):

    PE i permanently holds weight w[i].

    Activations are injected into each PE directly — x[i] goes to PE i.
    (In the 2D array these arrive from the neighbouring column; in 1D we
    inject them from outside.)

    Partial sums CHAIN along the array: PE i's psum_in is PE (i-1)'s
    psum_out from the previous cycle. PE 0's psum_in is always 0.

    The completed dot product emerges from PE N-1.

THE STAGGER: because the partial sum takes one cycle per hop, x[i] must be
injected into PE i at cycle i, not all at once at cycle 0. The partial sum
wavefront travels down the chain and has to meet each activation exactly
when it arrives. Inject everything at cycle 0 and you will get a wrong
answer; inject with the wrong stagger and you will get a different wrong
answer. Work the timing out on paper first.

Expected result for N=4, weights [1,2,3,4], activations [5,6,7,8]:
the value 70 emerges at the end of cycle 3, i.e. after 4 cycles.
"""

from pe import ProcessingElement


class SystolicRow:
    """A chain of N weight-stationary PEs computing dot products."""

    def __init__(self, n_pes):
        self.n_pes = n_pes
        self.pes = [ProcessingElement() for _ in range(n_pes)]
        self.cycle = 0
        self.trace = []     # one entry per cycle, for print_trace()

    # ------------------------------------------------------------------

    def load_weights(self, weights):
        """Load one weight per PE. len(weights) must equal n_pes."""
        weight_count = len(weights)
        if weight_count != self.n_pes:
            raise ValueError(f"expected {self.n_pes} weights, got {weight_count}")

        for i in range(self.n_pes):
            self.pes[i].load_weight(weights[i])

    def step(self, act_inputs):
        """Advance the array by exactly one cycle.

        Args:
            act_inputs: list of length n_pes. act_inputs[i] is the activation
                presented to PE i on this cycle. Use 0 where no activation is
                arriving.

        Returns:
            int: the partial sum leaving PE n_pes-1 at the END of this cycle,
                i.e. the value it has just latched.

        Implementation order matters. You must:
            1. collect psum_in for every PE from the CURRENT (old) state
            2. call compute() on every PE
            3. only then call commit() on every PE

        If you compute and commit PE by PE in a single loop, data will skip
        cells and your cycle counts will be silently too low. Your dot
        product will still come out right, which is exactly what makes this
        bug so dangerous.
        """

        act_outputs = []
        psum_outputs = []
        computed_pes = set()
        for i, pe in enumerate(self.pes):
            psum_in = 0
            act_in = act_inputs[i]
            if (i != 0):
                psum_in = self.pes[i-1].psum_out
            assert pe not in computed_pes, f"PE {i} repeated in cycle {self.cycle}"
            computed_pes.add(pe)
            act_out, psum_out = pe.compute(act_in, psum_in)
            act_outputs.append(act_out)
            psum_outputs.append(psum_out)
        for i in range(self.n_pes):
            self.pes[i].commit(act_outputs[i], psum_outputs[i])

        self.trace.append((self.cycle, act_outputs, psum_outputs))
        self.cycle += 1
        return self.pes[-1].psum_out

    def run(self, activation_vectors):
        """Run one or more dot products through the array.

        Args:
            activation_vectors: list of vectors, each of length n_pes.
                Vector m is injected starting at cycle m — consecutive dot
                products are pipelined one cycle apart.

        Returns:
            tuple[list[int], int]: (results, total_cycles)

        For a single vector on an N-PE array this should take N cycles.
        For M vectors it should take N + M - 1 — think about why before you
        check.
        """

        self.reset()
        results = []
        M = len(activation_vectors)
        N = self.n_pes
        act_inputs = []
        for i in range(M + N - 1):
            act_inputs = []
            for j in range(N):
                if (i - j < 0 or i - j >= M):
                    tmp_act = 0
                else:
                    tmp_act = activation_vectors[i - j][j]
                act_inputs.append(tmp_act)
            result = self.step(act_inputs)
            if (i >= N - 1):
                results.append(result)
        return results, self.cycle
                    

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

    def print_trace(self, *, diagram=False):
        """Print the cycle trace as a table or an ASCII diagram of the row."""
        if not self.trace:
            return

        value_width = max(
            len(str(value))
            for _, activations, partial_sums in self.trace
            for value in (*activations, *partial_sums)
        )
        if diagram:
            self._print_trace_diagram(value_width)
            return

        cycle_width = max(len("cyc"), len(str(self.trace[-1][0])))
        value_gap = "  "
        values_width = self.n_pes * value_width + (self.n_pes - 1) * len(value_gap)
        pe_row_width = max(len("psum_out"), values_width)
        output_width = max(len("out"), value_width)

        print(
            f"{'cyc':>{cycle_width}}  |  {'act_in':<{pe_row_width}}  |  "
            f"{'psum_out':<{pe_row_width}}  |  {'out':>{output_width}}"
        )
        widths = (cycle_width, pe_row_width, pe_row_width, output_width)
        print("--+--".join("-" * width for width in widths))

        for cycle, activations, partial_sums in self.trace:
            inputs = value_gap.join(f"{value:>{value_width}}" for value in activations)
            sums = value_gap.join(f"{value:>{value_width}}" for value in partial_sums)
            print(
                f"{cycle:>{cycle_width}}  |  {inputs:<{pe_row_width}}  |  "
                f"{sums:<{pe_row_width}}  |  {partial_sums[-1]:>{output_width}}"
            )

    def _print_trace_diagram(self, value_width):
        """Show activations above the PEs and their latched sums inside."""
        pe_labels = [f"PE{index}" for index in range(self.n_pes)]
        cell_width = max(len(pe_labels[-1]), len("psum=") + value_width) + 2
        box_width = cell_width + 2
        arrow = "-->"
        gap = " " * len(arrow)
        left_edge = f"0 {arrow}"
        indent = " " * len(left_edge)

        border = gap.join("+" + "-" * cell_width + "+" for _ in pe_labels)
        pe_row = gap.join(f"|{label.center(cell_width)}|" for label in pe_labels)
        input_arrows = gap.join("v".center(box_width) for _ in pe_labels)

        print("Partial sums latch at cycle end. Adjacent PEs read them on the next cycle.")
        print()
        for cycle, activations, partial_sums in self.trace:
            inputs = gap.join(f"act={value}".center(box_width) for value in activations)
            sum_labels = [f"psum={value}" for value in partial_sums]
            sums = arrow.join(f"|{label.center(cell_width)}|" for label in sum_labels)

            print(
                f"Cycle {cycle}",
                indent + inputs.rstrip(),
                indent + input_arrows.rstrip(),
                indent + border,
                indent + pe_row,
                f"{left_edge}{sums}{arrow} out={partial_sums[-1]}",
                indent + border,
                sep="\n",
                end="\n\n",
            )


if __name__ == "__main__":
    row = SystolicRow(4)
    row.load_weights([1, 2, 3, 4])
    result, cycles = row.run_single([5, 6, 7, 8])
    row.print_trace()
    print(f"\nresult = {result} (expected 70), cycles = {cycles} (expected 4)")
