"""Small SDK gravity/contact check, separate from policy training or benchmarks."""
from __future__ import annotations

import math
import time

from .common import write_json


def run(device, output):
    from isaacgym import gymapi
    gym = gymapi.acquire_gym()
    params = gymapi.SimParams()
    params.dt = .005
    params.substeps = 1
    params.up_axis = gymapi.UP_AXIS_Z
    params.gravity = gymapi.Vec3(0., 0., -9.81)
    params.physx.use_gpu = device.startswith("cuda")
    # CPU readback lets us test the native GPU physics independently from
    # PyTorch's CUDA build. This does NOT verify GPU tensor interop/training.
    params.use_gpu_pipeline = False
    started = time.perf_counter()
    simulator = gym.create_sim(0, -1, gymapi.SIM_PHYSX, params)
    if simulator is None:
        raise RuntimeError("Isaac Gym could not create the requested native simulator")
    try:
        ground = gymapi.PlaneParams()
        ground.normal = gymapi.Vec3(0., 0., 1.)
        gym.add_ground(simulator, ground)
        env = gym.create_env(simulator, gymapi.Vec3(-1., -1., 0.), gymapi.Vec3(1., 1., 2.), 1)
        asset = gym.create_sphere(simulator, .1, gymapi.AssetOptions())
        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(0., 0., 1.)
        actor = gym.create_actor(env, asset, pose, "test_ball", 0, 0)
        gym.prepare_sim(simulator)
        for _ in range(160):
            gym.simulate(simulator)
            gym.fetch_results(simulator, True)
        states = gym.get_actor_rigid_body_states(env, actor, gymapi.STATE_ALL)
        height = float(states["pose"]["p"]["z"][0])
        actual = gym.get_sim_params(simulator)
        result = {"requested_device": device, "reported_gpu_physics": bool(actual.physx.use_gpu),
                  "gpu_tensor_pipeline_tested": False, "initial_height_m": 1., "final_height_m": height,
                  "steps": 160, "elapsed_seconds": time.perf_counter()-started,
                  "passed": math.isfinite(height) and .07 < height < .14,
                  "training_started": False}
        if device.startswith("cuda") and not actual.physx.use_gpu:
            result["passed"] = False
            result["error"] = "The simulator fell back to CPU physics"
        write_json(output, result)
        if not result["passed"]:
            raise RuntimeError("Native physics smoke test failed: " + str(result))
        return result
    finally:
        gym.destroy_sim(simulator)
