"""Full scalar reductions with bounded temporary storage for a single activation."""

import torch


def small_views(tensor, limit=131072):
    """Split even a noncontiguous tensor without flattening its storage."""
    if tensor.numel() <= limit:
        yield tensor
        return
    axis = max(range(tensor.ndim), key=tensor.size)
    for part in tensor.chunk(2, dim=axis):
        yield from small_views(part, limit)


def float_statistics(tensor):
    """Return mean, RMS, finite extrema and the number of nonfinite elements."""
    device = "cpu" if tensor.device.type == "mps" else tensor.device
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    low = totals.new_tensor(float("inf"))
    high = -low
    for view in small_views(tensor.detach()):
        x = view.to(device=device, dtype=torch.float64)
        finite = torch.isfinite(x)
        totals += torch.stack((x.sum(), x.square().sum(), (~finite).sum()))
        low = torch.minimum(low, x.masked_fill(~finite, float("inf")).amin())
        high = torch.maximum(high, x.masked_fill(~finite, -float("inf")).amax())
    mean, mean_square = totals[:2] / tensor.numel()
    return torch.stack((mean, mean_square.sqrt(), low, high, totals[2]))


def integer_extrema(tensor):
    """Preserve all integer bits, including unsigned 64-bit values."""
    unsigned64 = tensor.dtype == getattr(torch, "uint64", None)
    sign = torch.iinfo(torch.int64).min
    low = high = None
    for view in small_views(tensor.detach()):
        # Some devices lack unsigned reductions. Flipping the sign bit maps
        # unsigned order to signed order without losing precision.
        values = view.view(torch.int64).bitwise_xor(sign) if unsigned64 else view.to(torch.int64)
        a, b = torch.aminmax(values)
        low = a if low is None else torch.minimum(a, low)
        high = b if high is None else torch.maximum(b, high)
    result = torch.stack((low, high))
    return result.bitwise_xor(sign).view(tensor.dtype) if unsigned64 else result
