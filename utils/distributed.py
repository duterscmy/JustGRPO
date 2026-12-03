import builtins
import contextlib
import json
import os
import time

import torch
from accelerate import Accelerator
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

# Global accelerator instance
_ACCELERATOR = None


def init():
    """Initialize the global Accelerator with extended timeout."""
    global _ACCELERATOR
    _ACCELERATOR = Accelerator()
    setup_for_distributed(_ACCELERATOR.process_index == 0)


def get_accelerator():
    """Return the global Accelerator instance."""
    return _ACCELERATOR


def get_rank():
    """Return the global process rank."""
    return _ACCELERATOR.process_index


def get_local_rank():
    """Return the local process rank (within the node)."""
    return _ACCELERATOR.local_process_index


def get_world_size():
    """Return the total number of processes."""
    return _ACCELERATOR.num_processes


def barrier():
    """Synchronize all processes."""
    _ACCELERATOR.wait_for_everyone()


def setup_for_distributed(is_master):
    """
    Monkeypatch builtins.print so that only the master process prints by default.
    Non-master processes can still print with print(..., force=True).
    """
    builtin_print = builtins.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    builtins.print = print


# Per-rank record of rollout-group statistics, one JSON line per group.
# print() is silenced on every rank but 0, so the training log only shows the
# groups that rank 0 sampled; with the rank-sharded data order that can be a
# fixed subset of the questions.  The trainer calls set_group_log() at the
# start of every optimizer step and reward functions call log_group() for each
# group they score.  Logging never interrupts training.
_GROUP_LOG = {"path": None, "step": None}


def set_group_log(output_dir, step):
    """Point this rank's group log at <output_dir> and mark the start of a step.

    A step that is repeated after a resume writes a second marker; readers
    keep only the records after the last marker of each step.
    """
    try:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, f"group_stats.rank{get_rank():03d}.jsonl")
        with open(path, "a") as handle:
            handle.write(json.dumps({"step_start": int(step), "time": time.time()}) + "\n")
        _GROUP_LOG["path"] = path
        _GROUP_LOG["step"] = int(step)
    except Exception:
        _GROUP_LOG["path"] = None


def log_group(record):
    """Append one rollout group's statistics to this rank's group log."""
    path = _GROUP_LOG["path"]
    if path is None:
        return
    try:
        line = {"step": _GROUP_LOG["step"], "time": time.time()}
        line.update(record)
        with open(path, "a") as handle:
            handle.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass


@contextlib.contextmanager
def ddp_sync(module, sync):
    """
    Context manager to enable/disable gradient synchronization for DDP/FSDP.
    Used during gradient accumulation: sync=False skips gradient sync until the final step.
    """
    if sync or not isinstance(module, (DDP, FSDP)):
        yield
    else:
        with module.no_sync():
            yield
