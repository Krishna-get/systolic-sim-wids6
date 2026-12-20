"""Week 2 — im2col tests.

    pytest week2/test_im2col.py -v --impl submissions/<your-roll>/week2
"""

import pytest

from im2col import conv_output_size, im2col, im2col_expansion


# ----------------------------------------------------------------------
# output size
# ----------------------------------------------------------------------

@pytest.mark.parametrize("size,kernel,stride,padding,expected", [
    (224, 7, 2, 3, 112),      # ResNet conv1
    (56, 3, 1, 1, 56),        # same-padding 3x3
    (56, 3, 2, 1, 28),        # strided downsample
    (7, 3, 1, 1, 7),
    (7, 1, 1, 0, 7),          # 1x1 keeps the spatial extent
    (56, 1, 2, 0, 28),        # 1x1 stride 2, the residual downsample
    (224, 16, 16, 0, 14),     # ViT patch embedding
    (5, 5, 1, 0, 1),          # kernel exactly fills the input
])
def test_conv_output_size(size, kernel, stride, padding, expected):
    assert conv_output_size(size, kernel, stride, padding) == expected


def test_conv_output_size_floors():
    """A partial window at the edge is not computed."""
    assert conv_output_size(10, 3, 3, 0) == 3     # not 3.67


# ----------------------------------------------------------------------
# dimensions
# ----------------------------------------------------------------------

def test_im2col_1x1_is_identity_on_dims():
    m, k, n = im2col((7, 7, 512), (1, 1, 512, 512), stride=1, padding=0)
    assert (m, k, n) == (49, 512, 512)


def test_im2col_3x3_same_padding():
    m, k, n = im2col((56, 56, 64), (3, 3, 64, 64), stride=1, padding=1)
    assert m == 56 * 56
    assert k == 3 * 3 * 64
    assert n == 64


def test_im2col_resnet_conv1():
    m, k, n = im2col((224, 224, 3), (7, 7, 3, 64), stride=2, padding=3)
    assert (m, k, n) == (112 * 112, 7 * 7 * 3, 64)


def test_im2col_vit_patch_embed():
    m, k, n = im2col((224, 224, 3), (16, 16, 3, 768), stride=16, padding=0)
    assert (m, k, n) == (14 * 14, 16 * 16 * 3, 768)


def test_im2col_strided_downsample():
    m, k, n = im2col((56, 56, 64), (1, 1, 64, 128), stride=2, padding=0)
    assert (m, k, n) == (28 * 28, 64, 128)


def test_im2col_rejects_channel_mismatch():
    with pytest.raises(ValueError):
        im2col((56, 56, 64), (3, 3, 32, 64), stride=1, padding=1)


def test_im2col_rejects_oversized_kernel():
    with pytest.raises(ValueError):
        im2col((5, 5, 3), (7, 7, 3, 16), stride=1, padding=0)


# ----------------------------------------------------------------------
# expansion
# ----------------------------------------------------------------------

def test_expansion_1x1_is_one():
    """A 1x1 convolution duplicates nothing."""
    assert im2col_expansion((7, 7, 512), (1, 1, 512, 512), 1, 0) == \
        pytest.approx(1.0)


def test_expansion_3x3_is_about_nine():
    """Same-padded 3x3: each element lands in ~9 rows."""
    e = im2col_expansion((56, 56, 64), (3, 3, 64, 64), 1, 1)
    assert e == pytest.approx(9.0, rel=0.01)


def test_expansion_falls_with_stride():
    """Stride 2 computes a quarter as many positions, so duplicates less."""
    e1 = im2col_expansion((56, 56, 64), (3, 3, 64, 64), 1, 1)
    e2 = im2col_expansion((56, 56, 64), (3, 3, 64, 64), 2, 1)
    assert e2 < e1
