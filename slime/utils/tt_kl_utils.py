import torch
import torch.distributed as dist


def distributed_masked_mean_or_none(
    sum_delta: torch.Tensor,
    sum_mask: torch.Tensor,
    *,
    process_group=None,
) -> torch.Tensor | None:
    """Return the masked mean after optional distributed SUM aggregation."""
    stats = sum_delta.detach().new_tensor(
        [float(sum_delta.detach().float().item()), float(sum_mask.detach().float().item())],
        dtype=torch.float32,
    )
    if (
        process_group is not None
        and dist.is_available()
        and dist.is_initialized()
        and dist.get_world_size(group=process_group) > 1
    ):
        dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=process_group)

    if stats[1].item() <= 0:
        return None
    return stats[0] / stats[1]
