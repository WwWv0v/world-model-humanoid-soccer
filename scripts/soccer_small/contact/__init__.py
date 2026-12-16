"""Optional contact-aware continuation experiments for the T1 soccer task."""


def validate(config, group, device):
    """The published contact protocol has fixed topology, sampling and warmup."""
    wm = config["world_model"]
    ct = config.get("continuation") or {}
    if group != "world_model" or device != "cuda:0" or config.get("training_scenario") != "author_full":
        raise ValueError("Contact continuation requires world_model, author_full and cuda:0")
    if not ct.get("shared_warmup_sha256") or ct.get("prepare_only") or ct.get("in_process_warmup"):
        raise ValueError("Prepare the shared warmup with the original assistant first")
    if config["num_envs"] != 4096 or wm["contact_variant"] not in ("A", "B", "C", "D", "E"):
        raise ValueError("Expected 4096 training environments and variant A-E")
    for key, value in dict(
        hidden=256,
        policy_batch=32,
        horizon=4,
        batch_size=128,
        auxiliary_enabled=True,
        isolate_auxiliary_sampling=True,
    ).items():
        if wm.get(key) != value:
            raise ValueError(f"Contact continuation requires world_model.{key}={value}")
