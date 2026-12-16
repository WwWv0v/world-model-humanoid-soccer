"""Ball-specific head with an analytic short drift and a smooth foot-proximity gate."""

from scripts.soccer_small.world_model import WorldModel
from scripts.soccer_small.dynamics import quaternion_matrix
import torch
from torch import nn


class ContactModel(WorldModel):
    def __init__(self, base):
        super().__init__(256)
        self.load_state_dict(base.state_dict())
        self.impulse = nn.Sequential(
            nn.Linear(32, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 3)
        )
        nn.init.zeros_(self.impulse[-1].weight)
        nn.init.zeros_(self.impulse[-1].bias)
        self.register_buffer("sides", torch.tensor([1.0, -1.0]).view(1, 1, 2))
        self.register_buffer("dt_probe", torch.tensor([0.0, 0.005]).view(1, 2, 1, 1))

    def feet(self, x):
        # Vectorized reverse chain T1 trunk -> waist -> two leg chains. Reference point near forefoot.
        q = x[:, 15:28]
        dq = x[:, 30:43]
        angles = q[:, None, :] + self.dt_probe[:, :, :, 0] * dq[:, None, :]
        h = angles[:, :, 1:].reshape(-1, 2, 2, 6)
        w = angles[:, :, :1, None].expand(-1, -1, 2, 1)
        joint = torch.cat((w, h), dim=-1)
        c = joint.cos().unbind(-1)
        s = joint.sin().unbind(-1)
        a = 0.070
        b = 0.0
        d = -0.020
        b, d = c[6] * b - s[6] * d + self.sides * 0.00025, s[6] * b + c[6] * d - 0.012
        a, d = c[5] * a + s[5] * d, -s[5] * a + c[5] * d - 0.280
        a, d = c[4] * a + s[4] * d - 0.014, -s[4] * a + c[4] * d - 0.134
        a, b = c[3] * a - s[3] * b, s[3] * a + c[3] * b
        d = d - 0.081854
        b, d = c[2] * b - s[2] * d, s[2] * b + c[2] * d - 0.020
        a, d = c[1] * a + s[1] * d, -s[1] * a + c[1] * d
        b = b + self.sides * 0.106
        a, b = c[0] * a - s[0] * b + 0.0625, s[0] * a + c[0] * b
        r = quaternion_matrix(x[:, 3:7])
        off = torch.stack((a, b, d - 0.1155), -1).reshape(-1, 4, 3) @ r.transpose(1, 2)
        cur = off[:, :2]
        vel = (
            (off[:, 2:] - cur) / 0.005
            + torch.cross(x[:, None, 10:13].expand_as(cur), cur, dim=-1)
            + x[:, None, 7:10]
        )
        return x[:, None, :3] + cur, vel

    def delta(self, x, a, ctx):
        base = super().delta(x, a, ctx)
        pos, vel = self.feet(x)
        rel = x[:, None, 43:46] - pos
        vrel = vel - x[:, None, 50:53]
        dist = rel.norm(dim=-1)
        feat = torch.cat(
            [
                rel.clamp(-0.6, 0.6) * 5,
                vrel * 0.2,
                dist[:, :, None].clamp(max=0.6) * 4,
                x[:, None, 50:53].expand(-1, 2, -1) * 0.25,
                x[:, 16:28].reshape(-1, 2, 6),
                x[:, 31:43].reshape(-1, 2, 6) * 0.05,
                a[:, 3:].reshape(-1, 2, 6),
                x[:, None, 7:10].expand(-1, 2, -1) * 0.33,
                x[:, None, 45:46].expand(-1, 2, -1),
            ],
            -1,
        )
        gate = torch.sigmoid((0.22 - dist) * 48)
        dv = (self.impulse(feat) * gate[:, :, None]).sum(1)
        # Predict a velocity increment near the foot. Free flight retains the slow residual.
        vdelta = base[:, 50:53] * 0.15 + dv
        xy = 0.02 * (x[:, 50:52] + 0.5 * 5 * vdelta[:, :2]) / 7.0
        return torch.cat((base[:, :43], xy, base[:, 45:50], vdelta, base[:, 53:]), 1)
