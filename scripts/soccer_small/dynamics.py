"""Physical T1 state and differentiable, delayed object-centric observations.

Actor inputs are always the published 58D observation. Privileged state is used
only to fit/roll out the dynamics and to evaluate the frozen critic.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import torch
import torch.nn.functional as F

STATE_DIM = 73
CONTEXT_DIM = 47


def quaternion_matrix(q):
    q = F.normalize(q, dim=-1, eps=1e-6)
    x, y, z, w = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1).reshape(*q.shape[:-1], 3, 3)


def rotate(matrix, vector):
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


def axis_rotation(axis, angle):
    axis = torch.as_tensor(axis, device=angle.device, dtype=angle.dtype)
    x, y, z = axis.unbind()
    zero = x * 0
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
    outer = axis[:, None] * axis[None, :]
    identity = torch.eye(3, device=angle.device, dtype=angle.dtype)
    c, s = torch.cos(angle)[..., None, None], torch.sin(angle)[..., None, None]
    return c * identity + (1 - c) * outer + s * skew


class Kinematics:
    def __init__(self, urdf, joint_names):
        self.joints = []
        root = ET.parse(str(urdf)).getroot()
        for joint in root.findall("joint"):
            origin = joint.find("origin")
            xyz = [float(x) for x in origin.get("xyz", "0 0 0").split()] if origin is not None else [0., 0., 0.]
            rpy = [float(x) for x in origin.get("rpy", "0 0 0").split()] if origin is not None else [0., 0., 0.]
            axis = joint.find("axis")
            axis = [float(x) for x in axis.get("xyz", "1 0 0").split()] if axis is not None else [1., 0., 0.]
            index = joint_names.index(joint.get("name")) if joint.get("type") != "fixed" else None
            self.joints.append((joint.find("parent").get("link"), joint.find("child").get("link"), xyz, rpy, axis, index))

    def forward(self, state):
        position, rotation = state[..., :3], quaternion_matrix(state[..., 3:7])
        transforms = {"Trunk": (position, rotation)}
        pending = list(self.joints)
        while pending:
            remaining = []
            for parent, child, xyz, rpy, axis, index in pending:
                if parent not in transforms:
                    remaining.append((parent, child, xyz, rpy, axis, index))
                    continue
                p, r = transforms[parent]
                p = p + rotate(r, state.new_tensor(xyz).expand_as(p))
                for unit_axis, angle in zip(([0., 0., 1.], [0., 1., 0.], [1., 0., 0.]), reversed(rpy)):
                    r = r @ axis_rotation(unit_axis, state.new_tensor(angle))
                if index is not None:
                    r = r @ axis_rotation(axis, state[..., 13 + index])
                transforms[child] = p, r
            if len(remaining) == len(pending):
                raise RuntimeError("T1 URDF has an unresolved kinematic chain")
            pending = remaining
        return transforms


def snapshot(env):
    robot = env.root_states[:, 0].clone()
    ball = env.root_states[:, 1].clone()
    robot[:, :3] -= env.env_origins
    ball[:, :3] -= env.env_origins
    return torch.cat((robot, env.dof_pos, env.dof_vel, ball, env.last_dof_targets,
                      env.trial_speed[:, None], env.kick_seen.float()[:, None]), -1)


def context(env):
    return torch.cat((env.default_dof_pos, env.dof_stiffness, env.dof_damping,
                      env.delay_steps[:, None], env.ball_delay_steps[:, None]), -1)


def state_scale(device):
    return torch.tensor([7.]*3 + [1.]*4 + [3.]*3 + [5.]*3 + [3.]*15 + [20.]*15
                        + [7.]*3 + [1.]*4 + [5.]*3 + [20.]*3 + [3.]*15 + [1., 1.], device=device)


def context_scale(device):
    return torch.tensor([3.]*15 + [200.]*15 + [10.]*15 + [10., 20.], device=device)


class Sensors:
    def __init__(self, cfg, kin):
        self.cfg, self.kin = cfg, kin

    def clean(self, state, action, ctx, visible, base_mass):
        r = quaternion_matrix(state[:, 3:7])
        rt = r.transpose(-1, -2)
        yaw = torch.atan2(r[:, 1, 0], r[:, 0, 0])
        c, s = torch.cos(yaw), torch.sin(yaw)
        ball_delta = state[:, 43:45] - state[:, :2]
        goal_delta = state.new_tensor([7., 0.]) - state[:, :2]
        relative_ball = torch.stack((c*ball_delta[:, 0]+s*ball_delta[:, 1], -s*ball_delta[:, 0]+c*ball_delta[:, 1]), -1)
        relative_goal = torch.stack((c*goal_delta[:, 0]+s*goal_delta[:, 1], -s*goal_delta[:, 0]+c*goal_delta[:, 1]), -1)
        norm = self.cfg["normalization"]
        clean_obs = torch.cat((-r[:, 2, :] * norm["gravity"],
                               rotate(rt, state[:, 10:13]) * norm["ang_vel"],
                               relative_ball, visible[:, None], relative_goal, c[:, None], s[:, None],
                               (state[:, 13:28] - ctx[:, :15]) * norm["dof_pos"],
                               state[:, 28:43] * norm["dof_vel"], action), -1)
        critic = torch.cat((clean_obs, base_mass, rotate(rt, state[:, 7:10]) * norm["lin_vel"],
                            state[:, 2:3], torch.zeros_like(state[:, :2]), state[:, 50:52]), -1)
        return clean_obs, critic, relative_ball, yaw

    def next(self, state, action, ctx, queue, phase, base_mass, generator):
        """Same sensor order, update rate, FOV, dropout, and latency as upstream.

        Geometry/detection decisions are discrete; sampled noise is exogenous.
        No ball truth is placed into the actor input outside the sensor queue.
        """
        transforms = self.kin.forward(state)
        hp, hr = transforms["H2"]
        camera = hp + rotate(hr, state.new_tensor(self.cfg["asset"]["camera_pos"]).expand_as(hp))
        optical = quaternion_matrix(state.new_tensor([[0.5, 0.5, 0.5, 0.5]]))
        camera_ball = rotate((hr @ optical).transpose(-1, -2), state[:, 43:46] - camera)
        fov = self.cfg["asset"]["camera_fov"]
        condition = ((camera_ball[:, 2] > 0)
                     & (torch.atan2(camera_ball[:, 0], camera_ball[:, 2]).abs() < math.radians(fov[0]/2))
                     & (torch.atan2(camera_ball[:, 1], camera_ball[:, 2]).abs() < math.radians(fov[1]/2)))
        _, _, relative, _ = self.clean(state, action, ctx, torch.zeros_like(phase), base_mass)
        distance = torch.linalg.vector_norm(relative, dim=-1)
        random = lambda shape: torch.rand(shape, device=state.device, generator=generator)
        normal = lambda shape: torch.randn(shape, device=state.device, generator=generator)
        in_view = (condition & (random(phase.shape) < 2.475 - .225 * distance.clamp(min=7)))
        in_view = in_view | (~condition & (relative[:, 0] > -2) & (random(phase.shape) < .01))
        detection = in_view.float().detach()
        measurement = torch.cat((detection[:, None] * (relative + (.149 + .124*distance)[:, None] * normal(relative.shape)),
                                 detection[:, None]), -1)
        newest = torch.where((phase.long() % 2 == 0)[:, None], measurement, queue[:, 0])
        queue = torch.cat((newest[:, None], queue[:, :-1]), 1)
        delay = ctx[:, 46].long()
        if (delay < 0).any() or (delay >= queue.shape[1]).any():
            raise RuntimeError("Invalid observation delay")
        delayed = queue[torch.arange(len(state), device=state.device), delay]
        obs, critic, _, yaw = self.clean(state, action, ctx, detection, base_mass)

        def noisy(x, name):
            params = self.cfg["noise"].get(name)
            if params is None:
                return x
            lo, hi = params["range"]
            noise = lo + hi * normal(x.shape) if params["distribution"] == "gaussian" else lo + (hi-lo)*random(x.shape)
            return x + noise if params["operation"] == "additive" else x * noise

        yaw = noisy(yaw, "base_yaw")
        obs = torch.cat((noisy(obs[:, :3], "gravity"), noisy(obs[:, 3:6], "ang_vel"), delayed,
                         noisy(obs[:, 9:11], "goal_pos"), torch.cos(yaw)[:, None], torch.sin(yaw)[:, None],
                         noisy(state[:, 13:28] - ctx[:, :15], "dof_pos") * self.cfg["normalization"]["dof_pos"],
                         noisy(state[:, 28:43], "dof_vel") * self.cfg["normalization"]["dof_vel"], action), -1)
        return obs, critic, queue


def auxiliary_reward(state, next_state, action, previous_action, cfg):
    """Published dense progress and action penalties, used only as an auxiliary.

    PPO retains every original task, AMP, stability, and symmetry term. Hard
    contact/goal rewards are not replaced by fabricated differentiable contacts.
    """
    dt = cfg["sim"]["dt"] * cfg["control"]["decimation"]
    scales = cfg["rewards"]["scales"]
    goal = state.new_tensor([7., 0.])
    goal_progress = (torch.linalg.vector_norm(state[:, 43:45] - goal, dim=-1)
                     - torch.linalg.vector_norm(next_state[:, 43:45] - goal, dim=-1))
    # Same ball position on both sides, as in upstream _reward_ball_distance.
    approach = (torch.linalg.vector_norm(next_state[:, 43:45] - state[:, :2], dim=-1)
                - torch.linalg.vector_norm(next_state[:, 43:45] - next_state[:, :2], dim=-1))
    task = scales["goal_distance"] * goal_progress + scales["ball_distance"] * approach
    delta = (action - previous_action).square()
    stability = scales["survival"] + scales["action_rate"] * delta[:, 2:].sum(-1) + scales["head_action_rate"] * delta[:, :2].sum(-1)
    weights = cfg["algorithm"]["advantage_coef"]
    return dt * (weights[0] * task + weights[1] * stability)
