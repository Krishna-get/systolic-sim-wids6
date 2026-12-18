"""Week 1 - the processing element (PE)."""

class ProcessingElement:
    """One weight-stationary MAC unit."""

    def __init__(self, weight=0):
        self.weight = weight
        self.act_out = 0    # registered output, visible to the next PE
        self.psum_out = 0   # registered output, visible to the next PE

    def load_weight(self, w):
        """Weight-stationary: set once, held for the whole tile (free in week 1)."""
        self.weight = w

    def compute(self, act_in, psum_in):
        """Return (act_out, psum_out) this PE WOULD latch this cycle.

        Pure function: only reads the args and self.weight, never assigns
        to self. If this wrote to self.psum_out, the next PE could read the
        new value in the same cycle and data would skip cells.
        """
        act_out = act_in                          # activation passes straight through
        psum_out = psum_in + self.weight * act_in  # the MAC
        return act_out, psum_out

    def commit(self, act_out, psum_out):
        """Clock edge: latch what compute() returned into the output registers."""
        self.act_out = act_out
        self.psum_out = psum_out

    def reset(self):
        """Clear the output registers. Keeps the weight - it's stationary."""
        self.act_out = 0
        self.psum_out = 0

    def __repr__(self):
        return (f"PE(w={self.weight}, act_out={self.act_out}, "
                f"psum_out={self.psum_out})")
