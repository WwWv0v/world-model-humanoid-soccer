"""Focused rolling-ball scenario on the unchanged published T1/PhysX model."""
from __future__ import annotations

import math

import torch

from .common import UPSTREAM
from .hooks import instrument_environment


def make_environment_class(base_class, experiment, evaluation_speed=None):
    from isaacgym import gymtorch
    import envs.t1 as upstream_module
    namespace = dict(vars(upstream_module))
    source = instrument_environment((UPSTREAM / "envs/t1.py").read_text())
    exec(compile(source, str(UPSTREAM / "envs/t1.py"), "exec"), namespace)
    instrumented_step = namespace["T1"].step

    class RollingT1(base_class):
        def _create_envs(self):
            super()._create_envs()
            if experiment.get("rolling_velocity_control", "legacy_clamp") == "free_motion":
                # ball_friction in the author YAML controls an external drag
                # force, not sphere/ground contact friction. Disable both for
                # the paper's constant-speed, pre-contact ball trajectory.
                for handle, ball in zip(self.envs, self.ball_handles):
                    properties = self.gym.get_actor_rigid_shape_properties(handle, ball)
                    for shape in properties:
                        shape.friction = 0.
                        shape.rolling_friction = 0.
                        shape.torsion_friction = 0.
                    self.gym.set_actor_rigid_shape_properties(handle, ball, properties)

        def __init__(self, cfg):
            super().__init__(cfg)
            n = self.num_envs
            self.scenario_rng = torch.Generator(device=self.device).manual_seed(cfg["basic"]["seed"] + 17)
            self.trial_speed = torch.zeros(n, device=self.device)
            self.kick_seen = torch.zeros(n, dtype=torch.bool, device=self.device)
            self.kick_time = torch.full((n,), float("nan"), device=self.device)
            self.goal_crossed = torch.zeros(n, dtype=torch.bool, device=self.device)
            self.latest_event = None
            self.substep_index = 0
            self.evaluation_speed = evaluation_speed

        def _reset_dofs(self, env_ids, init_state):
            # The focused scenario resets all trial actors together below.
            # Do not call the upstream indexed setter: its multiplied index
            # tensor is a temporary passed to unwrap_tensor and may be freed
            # before the native call (an SDK-documented lifetime hazard).
            pass

        def _reset_root_states(self, env_ids, robot_reset_env_ids, init_state):
            # Upstream _reset_idx still handles observation/delay bookkeeping.
            # Apply one complete stationary reset, once per setter/step.
            n = len(env_ids)
            if self.evaluation_speed is None:
                choices = torch.tensor(experiment["speeds_m_s"], device=self.device)
                indices = torch.randint(len(choices), (n,), device=self.device, generator=self.scenario_rng)
                speeds = choices[indices]
            else:
                speeds = torch.full((n,), self.evaluation_speed, device=self.device)
            self.trial_speed[env_ids] = speeds
            self.root_states[env_ids, 0] = self.base_init_state
            self.root_states[env_ids, 0, :2] = torch.tensor(experiment["robot_xy"], device=self.device)
            yaw = experiment["robot_yaw_rad"] / 2
            self.root_states[env_ids, 0, 3:7] = torch.tensor([0., 0., math.sin(yaw), math.cos(yaw)], device=self.device)
            self.root_states[env_ids, 0, :3] += self.env_origins[env_ids]
            self.root_states[env_ids, 0, 7:13] = 0
            self.root_states[env_ids, 1] = 0
            self.root_states[env_ids, 1, :2] = torch.tensor(experiment["ball_xy"], device=self.device)
            self.root_states[env_ids, 1, :3] += self.env_origins[env_ids]
            self.root_states[env_ids, 1, 2] = .11
            self.root_states[env_ids, 1, 6] = 1
            self.root_states[env_ids, 1, 7:9] = speeds[:, None] * torch.tensor(experiment["rolling_direction_xy"], device=self.device)
            if experiment.get("rolling_velocity_control", "legacy_clamp") == "free_motion":
                self.root_states[env_ids, 1, 10] = -self.root_states[env_ids, 1, 8] / .1
                self.root_states[env_ids, 1, 11] = self.root_states[env_ids, 1, 7] / .1
            self.dof_pos[env_ids] = self.default_dof_pos[env_ids]
            self.dof_vel[env_ids] = 0
            ids = (self.gym.get_actor_count(self.envs[0]) * env_ids).to(torch.int32)
            self._dof_reset_actor_ids = ids
            self.gym.set_dof_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self.dof_state), gymtorch.unwrap_tensor(ids), n)
            self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states))
            self.gym.refresh_rigid_body_state_tensor(self.sim)
            self.base_pos[env_ids] = self.root_states[env_ids, 0, :3] - self.env_origins[env_ids]
            self.ball_pos[env_ids] = self.root_states[env_ids, 1, :3] - self.env_origins[env_ids]
            self.last_base_pos[env_ids] = self.base_pos[env_ids, :2]
            self.last_ball_pos[env_ids] = self.ball_pos[env_ids, :2]
            self.projected_gravity[env_ids] = torch.tensor([0., 0., -1.], device=self.device)
            self.base_lin_vel[env_ids] = 0
            self.base_ang_vel[env_ids] = 0
            self.base_yaw[env_ids] = experiment["robot_yaw_rad"]
            delta = self.ball_pos[env_ids, :2] - self.base_pos[env_ids, :2]
            goal = torch.tensor([7., 0.], device=self.device) - self.base_pos[env_ids, :2]
            c, s = math.cos(2*yaw), math.sin(2*yaw)
            for destination, value in ((self.relative_ball_pos, delta), (self.relative_goal_pos, goal)):
                destination[env_ids] = torch.stack((c*value[:, 0]+s*value[:, 1], -s*value[:, 0]+c*value[:, 1]), -1)
            self.kick_seen[env_ids] = False
            self.kick_time[env_ids] = float("nan")
            self.goal_crossed[env_ids] = False
            self.goal_cnt[env_ids] = 0
            self.actions[env_ids] = 0
            self.last_actions[env_ids] = 0
            self.last_dof_vel[env_ids] = 0
            self.buffer_count[env_ids] = 0
            self.buffer_idx[env_ids] = 0

        def _experiment_before_substep(self):
            if experiment.get("rolling_velocity_control", "legacy_clamp") == "free_motion":
                return
            # Maintain the specified velocity only before the first observed
            # kick. Indexed setters avoid rewinding other actors' root states.
            ids = (~self.kick_seen).nonzero(as_tuple=False).flatten()
            if not len(ids):
                return
            if self.substep_index:
                self.gym.refresh_actor_root_state_tensor(self.sim)
            self.root_states[ids, 1, 7:9] = self.trial_speed[ids, None] * torch.tensor(
                experiment["rolling_direction_xy"], device=self.device)
            actor_ids = (self.gym.get_actor_count(self.envs[0]) * ids + 1).to(torch.int32)
            self._ball_set_actor_ids = actor_ids
            self.gym.set_actor_root_state_tensor_indexed(
                self.sim, gymtorch.unwrap_tensor(self.root_states), gymtorch.unwrap_tensor(actor_ids), len(ids))

        def _experiment_after_substep(self):
            self.substep_index += 1
            self.gym.refresh_net_contact_force_tensor(self.sim)
            self.gym.refresh_rigid_body_state_tensor(self.sim)
            ball = self.body_states[:, self.ball_indice, :3]
            feet = self.body_states[:, self.feet_indices, :3]
            distance = torch.linalg.vector_norm(feet - ball[:, None], dim=-1).min(-1).values
            impulse = torch.linalg.vector_norm(self.contact_forces[:, self.ball_indice, :2], dim=-1) * self.cfg["sim"]["dt"]
            hit = (~self.kick_seen & (distance <= experiment["kick_foot_distance_m"])
                   & (impulse >= experiment["kick_horizontal_impulse_ns"]))
            self.kick_time[hit] = self.episode_length_buf[hit] * self.dt + self.substep_index * self.cfg["sim"]["dt"]
            self.kick_seen |= hit

        def _check_termination(self):
            super()._check_termination()
            self.goal_crossed |= (self.ball_pos[:, 0] > 7) & (self.ball_pos[:, 1].abs() < 1.3)
            self.latest_event = {"done": self.reset_buf.clone(), "kick": self.kick_seen.clone(),
                                 "kick_time": self.kick_time.clone(), "goal": self.extras["success"].bool().clone(),
                                 "goal_crossed": self.goal_crossed.clone(), "fall": self.extras["fall"].bool().clone(),
                                 "timeout": (self.time_out_buf & ~self.extras["success"].bool()).clone(),
                                 "speed": self.trial_speed.clone()}

        def step(self, actions):
            self.substep_index = 0
            return instrumented_step(self, actions)

        # Disable exogenous disturbances, random ball impulses/teleports. The
        # upstream sensor noise, delay, PPO reward, and dynamics are retained.
        def _kick_robots(self):
            pass

        def _push_robots(self):
            pass

        def _kick_balls(self):
            pass

        def _reset_balls(self):
            pass

    return RollingT1


def scenario_config(upstream_cfg, experiment, seed, num_envs, device):
    import copy
    cfg = copy.deepcopy(upstream_cfg)
    cfg["basic"].update(task="T1", seed=seed, device=device, headless=True,
                        max_iterations=experiment["updates"], checkpoint=str(UPSTREAM / "logs/model.pth"))
    if experiment.get("initialization", "published") == "scratch":
        cfg["basic"]["checkpoint"] = None
    cfg["env"]["num_envs"] = num_envs
    cfg["runner"].update(use_wandb=False, save_interval=experiment["save_interval"])
    cfg["viewer"]["record_video"] = False
    if device == "cpu":
        # One CPU subscene is sufficient for the local compatibility probes;
        # the GPU profile retains the original four subscenes.
        cfg["sim"]["physx"]["num_subscenes"] = 1
    # Flat trimesh: upstream _check_termination requires Terrain's mesh bounds,
    # so switching to its plane path would break the published implementation.
    cfg["terrain"].update(type="trimesh", num_terrains=1, terrain_proportions=[1., 0., 0., 0.])
    cfg["motion"]["reference_state_init"] = False
    cfg["rewards"]["episode_length_s"] = experiment["episode_seconds"]
    # Hold physical parameters at nominal values so the first experiment tests
    # learning on one dynamics system. Stochastic sensor settings are retained.
    randomization = cfg["randomization"]
    if experiment.get("evaluation_physics", "legacy_nominal") == "legacy_nominal":
        for key in ("dof_offset", "dof_stiffness", "dof_damping", "base_com", "base_mass", "other_com", "other_mass"):
            original = randomization[key]
            value = 1. if original["operation"] == "scaling" else 0.
            randomization[key] = {"operation": original["operation"], "distribution": "uniform", "range": [value, value]}
        for key, value in (("friction", .5), ("compliance", .5), ("restitution", 0.),
                           ("ball_mass", .425), ("ball_restitution", .5)):
            randomization[key] = {"operation": "additive", "distribution": "uniform", "range": [value, value]}
    randomization["ball_friction"] = {"operation": "additive", "distribution": "uniform", "range": [0., 0.]}
    randomization["reset_ball_prob"] = 0.
    randomization["kick_ball_prob"] = 0.
    return cfg


def author_training_config(upstream_cfg, experiment, device):
    """Keep the published training distribution, rewards, AMP and randomization."""
    import copy
    cfg = copy.deepcopy(upstream_cfg)
    cfg["basic"].update(task="T1", seed=experiment["seed"], device=device, headless=True,
                        max_iterations=experiment["updates"], checkpoint=None)
    cfg["env"]["num_envs"] = experiment["num_envs"]
    cfg["runner"].update(use_wandb=False, save_interval=experiment["save_interval"])
    cfg["viewer"]["record_video"] = False
    if device == "cpu":
        cfg["sim"]["physx"]["num_subscenes"] = 1
    return cfg


def make_author_training_class(base_class):
    from isaacgym import gymtorch
    class AuthorT1(base_class):
        def __init__(self, cfg):
            super().__init__(cfg)
            # No imposed rolling velocity in the original training task.
            self.trial_speed = torch.zeros(self.num_envs, device=self.device)
            self.kick_seen = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self.model_transition_valid = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

        def _reset_dofs(self, env_ids, init_state):
            from utils.utils import apply_randomization
            self.dof_pos[env_ids] = apply_randomization(self.default_dof_pos[env_ids], self.cfg["randomization"].get("init_dof_pos"))
            self.dof_vel[env_ids] = 0.
            if self.cfg["motion"]["reference_state_init"]:
                self.dof_pos[env_ids, 2:] = init_state["dof_pos"]
                self.dof_vel[env_ids, 2:] = init_state["dof_vel"]
            self._dof_reset_actor_ids = (self.gym.get_actor_count(self.envs[0]) * env_ids).to(torch.int32)
            self.gym.set_dof_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self.dof_state),
                gymtorch.unwrap_tensor(self._dof_reset_actor_ids), len(env_ids))

        def step(self, action):
            self.model_transition_valid[:] = True
            return super().step(action)

        def _kick_robots(self):
            if self.common_step_counter % math.ceil(self.cfg["randomization"]["kick_interval_s"] / self.dt) == 0:
                self.model_transition_valid[:] = False
            super()._kick_robots()

        def _push_robots(self):
            super()._push_robots()
            forced = (self.pushing_forces[:, self.base_indice].abs().sum(-1)
                      + self.pushing_torques[:, self.base_indice].abs().sum(-1)) > 0
            self.model_transition_valid &= ~forced

        def _kick_balls(self):
            velocity = self.root_states[:, 1, 7:9].clone()
            super()._kick_balls()
            self.model_transition_valid &= (velocity == self.root_states[:, 1, 7:9]).all(-1)

        def _reset_balls(self):
            super()._reset_balls()
            self.model_transition_valid &= ~self.ball_reset_buf

    return AuthorT1
