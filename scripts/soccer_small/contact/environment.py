"""Collect the same substep impact proxy as the evaluator, for training only."""

import torch
from ..hooks import instrument_environment
from ..common import UPSTREAM


def make_training(base):
    import envs.t1 as upstream

    ns = dict(vars(upstream))
    code = instrument_environment((UPSTREAM / "envs/t1.py").read_text())
    exec(compile(code, str(UPSTREAM / "envs/t1.py"), "exec"), ns)
    inner = ns["T1"].step

    class Capture(base):
        def _experiment_before_substep(self):
            pass

        def _experiment_after_substep(self):
            self.gym.refresh_net_contact_force_tensor(self.sim)
            self.gym.refresh_rigid_body_state_tensor(self.sim)
            bp = self.body_states[:, self.ball_indice, :3]
            fp = self.body_states[:, self.feet_indices, :3]
            near = (fp - bp[:, None]).square().sum(-1).amin(-1) <= 0.3**2
            impulse = self.contact_forces[:, self.ball_indice, :2].norm(dim=-1) * self.cfg["sim"]["dt"]
            self.hit_now |= near & (impulse >= 0.005)

        def step(self, action):
            self.model_transition_valid.fill_(True)
            self.hit_now = torch.zeros_like(self.model_transition_valid)
            return inner(self, action)

    return Capture
