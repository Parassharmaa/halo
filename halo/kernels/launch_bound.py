"""Where a fused kernel stops paying: a micro-batch of few tokens leaves the GPU waiting on kernel launches, where one
Triton or autograd-function launch from Python costs more host time than the eager kernels it replaces."""

# Tokens per micro-batch below which a fused path runs slower than eager on one H200: under it the step waits on the
# host's launches, not on the GPU.
FUSED_MIN_ROWS = 2048


def is_launch_bound(rows: int) -> bool:
    """True where a fused path would run slower than the eager one it replaces: ``rows`` tokens per micro-batch."""
    return rows < FUSED_MIN_ROWS
