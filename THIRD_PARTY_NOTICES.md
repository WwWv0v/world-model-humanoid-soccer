# Third-party sources and scope

## Humanoid Kick / T1 soccer

*Learning Vision-Driven Reactive Soccer Skills for Humanoid Robots*, Yushi Wang et al.

- Paper: https://arxiv.org/abs/2511.03996
- Project: https://humanoid-kick.github.io/
- Code and published policy: https://doi.org/10.5281/zenodo.21620490
- Experimental arrays: https://doi.org/10.5061/dryad.jwstqjqps
- Code archive SHA256: `1bf05d6df207a1024448e04add19c1714bff93787900a8e73254721dfd96e9d7`
- Published policy SHA256: `fed54f8af5976c49b39f381ff3325b621922932fa33153e594befab3c928d3db`

`prepare` restores the unmodified archive into ignored `third_party/soccer_small/code` and verifies its files. Its BSD-3-Clause license is retained at `artifacts/soccer_small/LICENSE.humanoid_kick.txt` and in the restored archive. Copyright holders include ETH Zurich, NVIDIA, Tsinghua University and ByteDance. Task adapters and derived policies retain this notice; the new root license does not replace third-party terms. Robot resources and author weights are obtained from the pinned archive, not independently relicensed here. The original paper, dataset archive and project videos are not bundled.

## SuperMimic inspiration

Reference: https://github.com/Motphys/Uni-SuperMimic (Apache-2.0), upstream commit `ceafbc863c52b3d613d0e19976794c5a31b9b402`. This repository does not vendor its code or motion/model assets. It implements a separate differentiable dynamics auxiliary for soccer PPO/AMP, not the official or full SuperMimic implementation.

## NVIDIA Isaac Gym Preview 4

Proprietary SDK, separately obtained from https://developer.nvidia.com/isaac-gym . The SDK, bindings and bundled assets are not redistributed here or in release assets. Users obtain and use it under NVIDIA's terms; set `ISAAC_GYM_ROOT` when installing.

## Other dependencies

PyTorch, NumPy, Pinocchio, Viser, trimesh, yourdfpy and other dependencies are separately installed under upstream licenses. Environment directories and downloaded source trees are excluded.
