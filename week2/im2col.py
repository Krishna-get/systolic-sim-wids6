"""Week 2 — lowering convolution to a matrix multiply.

A conv layer isn't obviously a GEMM. im2col makes it one: for every output
position, flatten the K x K x C_in patch it reads into a row. Stack those
rows and you have a matrix; flatten the filters and you have the other one.

You do NOT need to build the actual matrices. You're counting cycles, not
computing feature maps, so all your array needs is the resulting (M, K, N).
Returning dimensions only is what keeps the Week 3 sweeps fast.
"""


def conv_output_size(size, kernel, stride, padding):
    """Output extent along one spatial axis.

    The standard formula. Integer division floors, which is correct —
    a partial window at the edge is simply not computed.
    """
    # TODO
    raise NotImplementedError


def im2col(input_shape, kernel_shape, stride=1, padding=0):
    """Return the (M, K, N) GEMM dimensions this conv layer lowers to.

    Args:
        input_shape:  (H, W, C_in)
        kernel_shape: (KH, KW, C_in, C_out)
        stride:  int
        padding: int, applied symmetrically on both sides of both axes

    Returns:
        tuple[int, int, int]: (M, K, N) where
            M = H_out * W_out      one row per output position
            K = KH * KW * C_in     the reduction dimension
            N = C_out              one column per filter

    Raise ValueError if the kernel's C_in disagrees with the input's, or if
    the kernel doesn't fit in the padded input.

    Sanity check: a 1x1 conv with stride 1 and no padding on a 7x7x512
    input with 512 filters gives (49, 512, 512). A 1x1 kernel duplicates
    nothing, which is why the transformer topologies in
    reference/topologies/ encode their GEMMs as 1x1 convs.
    """
    # TODO
    raise NotImplementedError


def im2col_expansion(input_shape, kernel_shape, stride=1, padding=0):
    """Average number of times im2col duplicates each input element.

    (M * K) / (H * W * C_in).

    For a 3x3 stride-1 conv this is close to 9 — im2col blows the input up
    ninefold. Real accelerators never materialise that; they generate
    addresses on the fly. You're choosing not to model it, which is fine,
    but it is a real cost and it belongs in your write-up's limitations.
    """
    # TODO
    raise NotImplementedError
