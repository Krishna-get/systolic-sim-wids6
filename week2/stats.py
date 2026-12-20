"""Week 2 — the counters.

Every number your Week 3 and Week 4 conclusions rest on comes out of this
class. Build it properly now: if the counters get bolted on later they'll
be inconsistent between dataflows and you'll have to redo the experiments.

Byte widths are fixed by the timing contract (week2/README.md §2a):
activations and weights are INT8, partial sums are INT32. Count BYTES, not
accesses — an INT32 psum write costs 4× an INT8 activation read, and if you
count accesses you'll draw the wrong conclusion about output-stationary in
Week 3.
"""

from dataclasses import dataclass, field

BYTES_ACT = 1     # INT8 activations and weights
BYTES_PSUM = 4    # INT32 accumulators


@dataclass
class Stats:
    # --- timing ---
    total_cycles: int = 0           # weight_load_cycles + compute_cycles
    compute_cycles: int = 0         # streaming cycles, summed over tiles
    weight_load_cycles: int = 0     # R per tile, naive

    # --- work ---
    useful_macs: int = 0            # multiplies that touched real data
    pe_cycles_available: int = 0    # rows * cols * total_cycles

    # --- traffic, in bytes ---
    ifmap_bytes: int = 0
    filter_bytes: int = 0
    ofmap_write_bytes: int = 0
    ofmap_read_bytes: int = 0       # accumulator read-back, k_tile > 0 only

    # --- bookkeeping ---
    tiles: int = 0
    per_tile: list = field(default_factory=list)

    @property
    def utilization(self):
        """useful_macs / pe_cycles_available.

        Expect to be shocked. Naive mappings of real layers land at 20-40%,
        and that number is the entire justification for the field of
        accelerator mapping research.
        """
        # TODO
        raise NotImplementedError

    @property
    def total_bytes(self):
        """All four traffic counters summed."""
        # TODO
        raise NotImplementedError

    def as_dict(self):
        """Flat dict for writing results CSVs. Round utilization to 6 dp so
        your numbers are comparable with other people's."""
        return {
            "total_cycles": self.total_cycles,
            "compute_cycles": self.compute_cycles,
            "weight_load_cycles": self.weight_load_cycles,
            "useful_macs": self.useful_macs,
            "pe_cycles_available": self.pe_cycles_available,
            "utilization": round(self.utilization, 6),
            "ifmap_bytes": self.ifmap_bytes,
            "filter_bytes": self.filter_bytes,
            "ofmap_write_bytes": self.ofmap_write_bytes,
            "ofmap_read_bytes": self.ofmap_read_bytes,
            "total_bytes": self.total_bytes,
            "tiles": self.tiles,
        }
