"""Week 2 — the 2D weight-stationary systolic array.

Read week2/README.md §2a (the timing contract) before you start. The
golden cycle counts are generated from that contract, so an implementation
that disagrees with it by one cycle will not match them, however sensible
it looks.

TWO PATHS, AND YOU NEED BOTH
----------------------------
`step()` is cycle-accurate: it advances the array one clock and updates
every PE. It is how you understand and debug the hardware, and it is far
too slow for a 1024x1024 GEMM.

`run_gemm()` uses the closed-form cycle count per tile. It is what you run
the Week 2 experiments with.

A test checks the two agree on small cases. That test is the point: the
fast model is only trustworthy because the slow model validates it. Keep
them in step as you add features — when you add double-buffering, make the
cycle-accurate path do it too, or you'll be measuring a model you never
verified.
"""

import math

import numpy as np

from stats import Stats, BYTES_ACT, BYTES_PSUM


class PE2D:
    """Weight-stationary PE. Same as Week 1, now with a left and a top
    neighbour. Both outputs are still registered."""

    __slots__ = ("weight", "act_out", "psum_out")

    def __init__(self, weight=0):
        self.weight = weight
        self.act_out = 0
        self.psum_out = 0

    def compute(self, act_in, psum_in):
        """Pure. Returns (act_out, psum_out). Do not touch self."""
        # TODO
        raise NotImplementedError

    def commit(self, act_out, psum_out):
        # TODO
        raise NotImplementedError


class SystolicArray:
    """An R x C weight-stationary array.

    Wiring:
        act  flows LEFT  -> RIGHT across columns
        psum flows TOP   -> BOTTOM down columns
        weights sit still

    PE[r][c] takes its activation from PE[r][c-1] (or the left edge when
    c == 0) and its partial sum from PE[r-1][c] (or zero when r == 0).
    Both arrive via registers, so both are one cycle old.
    """

    def __init__(self, rows, cols, double_buffer_weights=False):
        self.rows = rows
        self.cols = cols
        self.double_buffer_weights = double_buffer_weights
        self.pes = [[PE2D() for _ in range(cols)] for _ in range(rows)]
        self.cycle = 0
        self.stats = Stats()

    # ------------------------------------------------------------------
    # cycle-accurate path
    # ------------------------------------------------------------------

    def load_tile(self, weight_tile):
        """Load an (r_valid, c_valid) weight tile, zero-padding to the full
        array. Returns the cycle cost: `self.rows`, per the contract.

        Zero-padding matters. A partial tile leaves real zeros in the unused
        PEs, so they multiply by zero and contribute nothing — which is
        exactly the waste you're about to measure.
        """
        # TODO
        raise NotImplementedError

    def step(self, act_left):
        """Advance exactly one cycle.

        Args:
            act_left: length-`rows` list. act_left[r] is the activation
                entering row r at column 0 this cycle.

        Returns:
            list[int] of length `cols`: the psum leaving the bottom of each
            column at the end of this cycle.

        Golden rule, same as Week 1 and twice as easy to break in 2D:
        gather every PE's inputs from the OLD state, compute all of them,
        and only then commit. Two dimensions means two ways for data to
        teleport — rightward along a row and downward along a column.
        """
        # TODO
        raise NotImplementedError

    def reset_registers(self):
        for row in self.pes:
            for pe in row:
                pe.act_out = 0
                pe.psum_out = 0

    def run_tile_accurate(self, a_tile, b_tile):
        """One tile pass, stepped cycle by cycle.

        Returns (result, stream_cycles).

        The schedule is the contract:
            activation A[m][r] enters row r at cycle  m + r
            output[m][c] leaves column c at the end of cycle  m + c + R - 1
            stream_cycles = M + R + C - 2

        Derive those three lines on paper for a 3x3 array before you code
        them. The 2D stagger is where Week 2 is actually won or lost.
        """
        # TODO
        raise NotImplementedError

    # ------------------------------------------------------------------
    # closed-form path
    # ------------------------------------------------------------------

    @staticmethod
    def tile_stream_cycles(m_rows, rows, cols):
        """Streaming cycles for one tile pass. Fill and drain included."""
        # TODO
        raise NotImplementedError

    def run_gemm(self, m, k, n, a=None, b=None, compute_result=True):
        """Tiled GEMM over an R x C array.

        Returns (result_or_None, stats).

        Tile order is normative: k_tile outer, n_tile inner. Tiles run
        strictly one after another — each pays its own weight load, fill and
        drain, with no overlap. (Adding that overlap is what the
        double_buffer_weights flag is for, and it is the last experiment in
        §7.)

        Per tile you must accumulate, into self.stats:
            weight_load_cycles  += rows
            compute_cycles      += tile_stream_cycles(m, rows, cols)
            total_cycles        += both of the above
            pe_cycles_available += rows * cols * tile_cycles
            useful_macs         += m * r_valid * c_valid
            filter_bytes        += r_valid * c_valid * BYTES_ACT
            ifmap_bytes         += m * r_valid * BYTES_ACT
            ofmap_write_bytes   += m * c_valid * BYTES_PSUM
            ofmap_read_bytes    += m * c_valid * BYTES_PSUM  (k_tile > 0)

        where r_valid = min(rows, k - k_tile*rows) and likewise c_valid.
        Those two are where the edge waste lives: a K of 100 on a 32-row
        array gives r_valid = 4 on the last tile, and the other 28 rows burn
        the full tile doing nothing.

        When compute_result is True, also return the actual product so the
        tests can check it against np.matmul. Accumulate across k_tiles into
        the output columns that tile owns.
        """
        # TODO
        raise NotImplementedError
