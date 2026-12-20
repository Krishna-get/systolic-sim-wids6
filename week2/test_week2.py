"""Week 2 — 2D array tests.

    pytest week2/test_week2.py -v --impl submissions/<your-roll>/week2

The tests fall into three groups:

  * structure and timing — checks the array obeys the contract in §2a
  * correctness          — the GEMM result must equal np.matmul
  * goldens              — your cycle counts must match the reference

The golden tests are the correctness gate. A simulator that returns the
right product with the wrong timing passes the middle group and fails
these, which is exactly what they're for.
"""

import json
import os

import numpy as np
import pytest

from stats import Stats, BYTES_ACT, BYTES_PSUM
from array_2d import PE2D, SystolicArray

GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "..", "reference", "expected_outputs",
                      "week2_golden.json")


def golden_cases():
    with open(GOLDEN) as f:
        return json.load(f)["cases"]


# ----------------------------------------------------------------------
# the PE
# ----------------------------------------------------------------------

def test_pe_compute_is_pure():
    pe = PE2D(3)
    before = (pe.act_out, pe.psum_out)
    pe.compute(4, 10)
    assert (pe.act_out, pe.psum_out) == before, \
        "compute() mutated the PE; it must be pure"


def test_pe_mac_and_passthrough():
    pe = PE2D(3)
    act_out, psum_out = pe.compute(act_in=4, psum_in=10)
    assert (act_out, psum_out) == (4, 22)


# ----------------------------------------------------------------------
# weight loading
# ----------------------------------------------------------------------

def test_load_tile_costs_rows_cycles():
    arr = SystolicArray(8, 4)
    assert arr.load_tile(np.ones((8, 4), dtype=int)) == 8


def test_load_tile_zero_pads_partial_tile():
    arr = SystolicArray(4, 4)
    arr.load_tile(np.ones((2, 3), dtype=int))
    weights = [[arr.pes[r][c].weight for c in range(4)] for r in range(4)]
    assert weights == [[1, 1, 1, 0],
                       [1, 1, 1, 0],
                       [0, 0, 0, 0],
                       [0, 0, 0, 0]]


def test_load_tile_rejects_oversized():
    arr = SystolicArray(4, 4)
    with pytest.raises(Exception):
        arr.load_tile(np.ones((5, 4), dtype=int))


# ----------------------------------------------------------------------
# one cycle — the two ways data can teleport
# ----------------------------------------------------------------------

def test_activation_does_not_cross_columns_in_one_cycle():
    """After one cycle only column 0 has seen the activation."""
    arr = SystolicArray(2, 3)
    arr.load_tile(np.ones((2, 3), dtype=int))
    arr.step([5, 0])
    acts = [[arr.pes[r][c].act_out for c in range(3)] for r in range(2)]
    assert acts == [[5, 0, 0], [0, 0, 0]], \
        "activation moved more than one column in a cycle"


def test_psum_does_not_cross_rows_in_one_cycle():
    """Feed row 0 only. Rows 1 and 2 multiply by zero, so they must stay
    at zero — they cannot have received row 0's brand-new partial sum.

    A forward-order implementation gives [[5,0],[5,0],[5,0]] here, because
    row 0's output reached the bottom of the array in a single cycle.
    """
    arr = SystolicArray(3, 2)
    arr.load_tile(np.ones((3, 2), dtype=int))
    arr.step([5, 0, 0])
    psums = [[arr.pes[r][c].psum_out for c in range(2)] for r in range(3)]
    assert psums == [[5, 0], [0, 0], [0, 0]], \
        "partial sum moved more than one row in a cycle"


def test_each_row_gets_its_own_activation():
    """Column 0 of every row is fed directly from the left edge, so all
    three rows compute on the same cycle. (Contrast with the test above:
    this is correct behaviour, not teleporting.)"""
    arr = SystolicArray(3, 2)
    arr.load_tile(np.ones((3, 2), dtype=int))
    arr.step([5, 6, 7])
    assert [arr.pes[r][0].psum_out for r in range(3)] == [5, 6, 7]


def test_step_returns_bottom_row():
    arr = SystolicArray(2, 2)
    arr.load_tile(np.ones((2, 2), dtype=int))
    out = arr.step([1, 1])
    assert out == [arr.pes[1][0].psum_out, arr.pes[1][1].psum_out]


def test_step_rejects_wrong_width():
    arr = SystolicArray(4, 4)
    with pytest.raises(Exception):
        arr.step([1, 2, 3])


# ----------------------------------------------------------------------
# cycle-accurate tile pass
# ----------------------------------------------------------------------

@pytest.mark.parametrize("r,c,m,k,n", [
    (2, 2, 3, 2, 2), (3, 3, 4, 3, 3), (4, 2, 5, 4, 2), (2, 4, 1, 2, 4),
    (4, 4, 8, 4, 4), (3, 5, 6, 3, 5), (5, 3, 2, 5, 3), (1, 1, 4, 1, 1),
])
def test_tile_accurate_matches_numpy(r, c, m, k, n):
    rng = np.random.default_rng(r * 97 + c * 31 + m)
    a = rng.integers(-4, 5, size=(m, k))
    b = rng.integers(-4, 5, size=(k, n))
    arr = SystolicArray(r, c)
    out, cycles = arr.run_tile_accurate(a, b)
    assert np.array_equal(np.asarray(out), a @ b)
    assert cycles == m + r + c - 2, "stream cycle count violates the contract"


def test_tile_stream_cycles_formula():
    assert SystolicArray.tile_stream_cycles(8, 4, 4) == 14
    assert SystolicArray.tile_stream_cycles(1, 1, 1) == 1
    assert SystolicArray.tile_stream_cycles(1024, 32, 32) == 1086


# ----------------------------------------------------------------------
# the two timing paths must agree
# ----------------------------------------------------------------------

@pytest.mark.parametrize("r,c,m", [(2, 2, 3), (4, 4, 8), (3, 5, 6), (5, 3, 2)])
def test_accurate_and_closed_form_agree(r, c, m):
    """The fast model is only trustworthy because the slow one checks it."""
    rng = np.random.default_rng(r * 13 + c * 7 + m)
    a = rng.integers(-3, 4, size=(m, r))
    b = rng.integers(-3, 4, size=(r, c))

    _, accurate = SystolicArray(r, c).run_tile_accurate(a, b)
    _, st = SystolicArray(r, c).run_gemm(m, r, c, a, b)

    assert accurate + r == st.total_cycles, \
        "cycle-accurate stepping disagrees with the closed form"


# ----------------------------------------------------------------------
# tiled GEMM correctness
# ----------------------------------------------------------------------

@pytest.mark.parametrize("r,c,m,k,n", [
    (2, 2, 4, 4, 4),      # exact fit
    (2, 2, 5, 5, 5),      # ragged in both
    (4, 4, 6, 10, 7),
    (3, 3, 8, 7, 5),
    (32, 32, 16, 100, 33),  # the brutal edge case from the README
    (8, 8, 1, 8, 8),      # single row of A
])
def test_run_gemm_matches_numpy(r, c, m, k, n):
    rng = np.random.default_rng(m * 1009 + k * 17 + n)
    a = rng.integers(-4, 5, size=(m, k))
    b = rng.integers(-4, 5, size=(k, n))
    result, _st = SystolicArray(r, c).run_gemm(m, k, n, a, b)
    assert np.array_equal(np.asarray(result), a @ b)


def test_tile_count():
    _, st = SystolicArray(32, 32).run_gemm(16, 100, 33, compute_result=False)
    assert st.tiles == 4 * 2      # ceil(100/32) * ceil(33/32)


# ----------------------------------------------------------------------
# counters
# ----------------------------------------------------------------------

def test_useful_macs_equals_the_arithmetic():
    m, k, n = 16, 100, 33
    _, st = SystolicArray(32, 32).run_gemm(m, k, n, compute_result=False)
    assert st.useful_macs == m * k * n, \
        "useful_macs must count the real arithmetic, padding excluded"


def test_utilization_is_a_fraction():
    _, st = SystolicArray(32, 32).run_gemm(16, 100, 33, compute_result=False)
    assert 0.0 < st.utilization < 1.0


def test_total_cycles_is_the_sum_of_its_parts():
    _, st = SystolicArray(8, 8).run_gemm(32, 40, 20, compute_result=False)
    assert st.total_cycles == st.compute_cycles + st.weight_load_cycles


def test_edge_waste_hurts():
    """K=33 on a 32-row array costs a whole extra tile for one useful row."""
    _, exact = SystolicArray(32, 32).run_gemm(256, 32, 32,
                                              compute_result=False)
    _, ragged = SystolicArray(32, 32).run_gemm(256, 33, 32,
                                               compute_result=False)
    assert ragged.tiles == 2 * exact.tiles
    assert ragged.utilization < exact.utilization * 0.6, \
        "one extra row of K should roughly halve utilization"


def test_accumulator_readback_only_after_first_k_tile():
    _, one = SystolicArray(32, 32).run_gemm(64, 32, 32, compute_result=False)
    assert one.ofmap_read_bytes == 0, "a single k-tile reads nothing back"
    _, two = SystolicArray(32, 32).run_gemm(64, 64, 32, compute_result=False)
    assert two.ofmap_read_bytes == 64 * 32 * BYTES_PSUM


def test_psums_are_wider_than_activations():
    assert BYTES_PSUM == 4 and BYTES_ACT == 1


def test_double_buffering_saves_weight_load_cycles():
    naive = SystolicArray(16, 16)
    _, a = naive.run_gemm(64, 128, 128, compute_result=False)
    buffered = SystolicArray(16, 16, double_buffer_weights=True)
    _, b = buffered.run_gemm(64, 128, 128, compute_result=False)
    assert b.total_cycles < a.total_cycles
    assert a.total_cycles - b.total_cycles == (a.tiles - 1) * 16


# ----------------------------------------------------------------------
# goldens — the correctness gate
# ----------------------------------------------------------------------

def test_golden_file_exists():
    assert os.path.isfile(GOLDEN), \
        "reference/expected_outputs/week2_golden.json is missing"


@pytest.mark.parametrize("case", golden_cases(),
                         ids=lambda c: c["name"])
def test_matches_golden(case):
    arr = SystolicArray(case["rows"], case["cols"],
                        double_buffer_weights=case.get("double_buffer", False))
    _, st = arr.run_gemm(case["m"], case["k"], case["n"],
                         compute_result=False)
    got = st.as_dict()
    for key, expected in case["stats"].items():
        assert got[key] == pytest.approx(expected), (
            f"{case['name']}: {key} is {got[key]}, golden says {expected}")
