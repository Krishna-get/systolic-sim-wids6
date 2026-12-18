"""Week 1-the processing element.
A single weight-stationary multiply-accumulate (MAC) unit.
"""
class ProcessingElement:
    """One weight-stationary MAC unit.
    Each tick:  psum_out = psum_in + weight * act_in,  act_out = act_in.
    Both outputs are registered: compute() only says what WOULD be latched,
    commit() latches it. A neighbour therefore sees the new value one tick
    later, never in the same tick.
    """

    def __init__(self, weight=0):
        self.weight = weight
        self.act_out = 0    # registered output, visible to the next PE
        self.psum_out = 0   # registered output, visible to the next PE

    def load_weight(self, w):
        """Weight-stationary: set once, held for the whole tile (free in Week 1)."""
        self.weight = w

    def compute(self, act_in, psum_in):
        """Return (act_out, psum_out) this PE WOULD latch this tick.
        Pure: reads only its arguments and self.weight, assigns nothing to self.
        """
        return act_in, psum_in + self.weight * act_in

    def commit(self, act_out, psum_out):
        """Latch the values returned by compute() (the clock edge)."""
        self.act_out = act_out
        self.psum_out = psum_out

    def reset(self):
        """Clear the output registers. Keeps the weight — it's stationary."""
        self.act_out = 0
        self.psum_out = 0

    def __repr__(self):
        return (f"PE(w={self.weight}, act_out={self.act_out}, "
                f"psum_out={self.psum_out})")
