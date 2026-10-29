"""Release consumed rollout buffers and preserve AMP replay during evaluation.

The original Runner overwrites every rollout field before the next PPO update.
Environment state, policy, optimizer, world model, and sensor history stay put.
"""
from contextlib import contextmanager
import gc
import hashlib
import time


@contextmanager
def evaluation_memory(runner, enabled=False, verify_roundtrip=False, offload_amp_replay=True):
    record = {"enabled": enabled, "discarded_rollout_bytes": 0, "offloaded_replay_bytes": 0,
              "retained_replay_bytes": 0, "offload_amp_replay": offload_amp_replay}
    if not enabled or not str(runner.device).startswith("cuda"):
        yield record
        return
    import torch
    torch.cuda.synchronize(runner.device)
    rng = torch.cuda.get_rng_state(runner.device)
    record["before_torch_allocated_bytes"] = torch.cuda.memory_allocated(runner.device)
    disposable, replay = [], []
    record["replay_roundtrip_digests"] = {}
    started = time.perf_counter()
    try:
        for key in runner.buffer.tensor_dict:
            value = runner.buffer.tensor_dict[key]
            disposable.append((key, value.shape, value.dtype, value.device))
            record["discarded_rollout_bytes"] += value.numel()*value.element_size()
            runner.buffer.tensor_dict[key] = torch.empty(0, dtype=value.dtype)
            del value
        for key in ("states", "next_states"):
            value = getattr(runner.amp_storage, key)
            device = value.device
            cpu_value = value.cpu()
            digest = (hashlib.sha256(memoryview(cpu_value.contiguous().numpy())).hexdigest()
                      if verify_roundtrip else None)
            # Retaining the original GPU tensors avoids the CPU->GPU replay
            # restore that failed in the 13200-update run. Keep strong references
            # and verify their bytes as well as identity after evaluation.
            replay.append((key, device, digest, None if offload_amp_replay else value))
            if offload_amp_replay:
                record["offloaded_replay_bytes"] += value.numel()*value.element_size()
                setattr(runner.amp_storage, key, cpu_value)
            else:
                record["retained_replay_bytes"] += value.numel()*value.element_size()
            del value, cpu_value
        gc.collect()
        torch.cuda.empty_cache()
        record["release_seconds"] = time.perf_counter()-started
        record["during_torch_allocated_bytes"] = torch.cuda.memory_allocated(runner.device)
        yield record
    finally:
        started = time.perf_counter()
        equal = True
        identity_equal = True
        for key, device, digest, original in replay:
            current = getattr(runner.amp_storage, key)
            if offload_amp_replay:
                restored = current.to(device)
                setattr(runner.amp_storage, key, restored)
            else:
                restored = current
                identity_equal = identity_equal and current is original
            if verify_roundtrip:
                restored_digest = hashlib.sha256(memoryview(restored.cpu().contiguous().numpy())).hexdigest()
                record["replay_roundtrip_digests"][key] = {"before": digest, "after": restored_digest}
                equal = (digest == restored_digest) and equal
            del current, restored
        for key, shape, dtype, device in disposable:
            runner.buffer.tensor_dict[key] = torch.zeros(shape, dtype=dtype, device=device)
        torch.cuda.synchronize(runner.device)
        record["restore_seconds"] = time.perf_counter()-started
        record["rng_unchanged"] = bool(torch.equal(rng, torch.cuda.get_rng_state(runner.device)))
        record["replay_roundtrip_verified"] = verify_roundtrip
        record["replay_roundtrip_equal"] = equal if verify_roundtrip else None
        record["retained_replay_identity_equal"] = identity_equal if not offload_amp_replay else None
        if not identity_equal:
            raise RuntimeError("Evaluation replaced retained AMP replay tensors")
        if not equal:
            raise RuntimeError("Evaluation memory transfer changed AMP replay contents")
        if not record["rng_unchanged"]:
            raise RuntimeError("Evaluation memory transfer unexpectedly changed the training RNG")
