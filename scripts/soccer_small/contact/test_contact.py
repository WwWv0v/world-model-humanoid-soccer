"""CPU checks for retrospective sampling, rollout gradients and training isolation."""

import unittest

import torch
from ...contact_ablation import configure
from ..common import ROOT, UPSTREAM, load_config
from ..dynamics import CONTEXT_DIM, STATE_DIM
from . import validate
from .assistant import SequenceAssistant
from .shot import lengths, lookback, priority_batch, shot_quality
from .sequence import fit_loss, sample_pairs


class TestContact(unittest.TestCase):
    def setUp(self):
        self.base = load_config(ROOT / "configs/train_4070.json")
        self.settings = {"shared_warmup_sha256": "test"}

    def test_protocol(self):
        for arm in ("prepare", "on", "off"):
            cfg = configure(self.base, self.settings, arm)
            self.assertNotIn("contact_variant", cfg["world_model"])
            self.assertEqual(cfg["world_model"]["auxiliary_enabled"], arm != "off")
        for arm in "ABCDE":
            cfg = configure(self.base, self.settings, arm)
            self.assertEqual(cfg["world_model"]["contact_variant"], arm)
        self.assertNotIn("contact_variant", self.base["world_model"])
        cfg["world_model"]["policy_batch"] = 16
        with self.assertRaises(ValueError):
            validate(cfg, "world_model", "cuda:0")
        with self.assertRaises(ValueError):
            configure(self.base, {}, "D")

    def test_selection(self):
        valid = torch.ones(3, 24, dtype=torch.bool)
        hit = torch.zeros_like(valid)
        hit[:, 10] = True
        hit[0, 11] = True
        valid[1, 9] = False
        p = lookback(valid, hit, torch.tensor([True, True, False]))
        self.assertEqual(set(map(tuple, p[0].tolist())), {(0, i) for i in (7, 8, 9)})
        self.assertEqual(set(map(tuple, p[1].tolist())), {(0, i) for i in range(2, 7)})
        b = dict(obs=torch.ones(32) * -1)
        counts = priority_batch(b, [dict(obs=torch.arange(3) + t) for t in range(24)], p, torch.Generator())
        self.assertEqual(counts, [3, 5])
        self.assertTrue((b["obs"][:16] == -1).all())
        self.assertEqual(int((b["obs"] == -1).sum()), 24)

    def test_quality_and_horizon(self):
        x = torch.zeros(7, STATE_DIM)
        x[:, 43] = 3.0
        x[:, 50] = torch.tensor([3.0, 3.0, -3.0, 0.0, 2.0, 2.0, 8.0])
        x[:, 51] = torch.tensor([0.0, 2.0, 0.0, 0.0, -0.9, 0.9, 0.0])
        x.requires_grad_(True)
        s = shot_quality(x)
        self.assertTrue(s[0] > s[1] and s[0] > s[2] and s[0] > s[3] and s[4] == s[5] and s[6] < 1.001)
        g = torch.autograd.grad(s.sum(), x)[0]
        self.assertTrue(torch.isfinite(g).all() and g[4, 51] > 0 and g[5, 51] < 0)
        gap = torch.tensor([0.25, 0.35, 0.8, 0.85, 2.0])
        self.assertEqual(lengths(gap, True).tolist(), [16, 8, 8, 4, 4])
        self.assertEqual(lengths(gap, False).tolist(), [4] * 5)

    def test_fit_and_rng(self):
        cfg = configure(self.base, self.settings, "D")
        assistant = SequenceAssistant(cfg["world_model"], {}, None, "cpu", 42)
        rng = torch.get_rng_state()
        assistant.activate()
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(int((~assistant.slotmask).sum()), 410)
        idx = torch.zeros(128, 2, dtype=torch.long)
        strikes = torch.ones(1, 2, dtype=torch.long)
        self.assertEqual(int(sample_pairs(idx, strikes, assistant.seqrng)[:, 0].sum()), 32)
        self.assertTrue(torch.equal(sample_pairs(idx, strikes[:0], assistant.seqrng), idx))
        x = torch.zeros(4, 9, STATE_DIM)
        x[:, :, 6] = x[:, :, 49] = 1
        feet, _ = assistant.model.feet(x[:, 0])
        x[:, :, 43:46] = feet[:, 0, None] + 0.03
        x[:, 1:, 50] = 2
        loss = fit_loss(assistant.model, x, torch.zeros(4, 8, 15), torch.zeros(4, 8, CONTEXT_DIM))
        loss.backward()
        grad = assistant.model.impulse[-1].weight.grad
        self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)

    @unittest.skipUnless((UPSTREAM / "logs/model.pth").is_file(), "requires prepared T1 assets")
    def test_actor_update_and_kl_rollback(self):
        from ..test_experiment import fixture, published_policy

        cfg, state, ctx, sensor = fixture(32)
        cfg["noise"] = {}
        policy = published_policy(cfg)
        wm = configure(self.base, self.settings, "D")["world_model"]
        a = SequenceAssistant(wm, cfg, sensor, "cpu", 42)
        a.activate()
        a.pick_counts = [0, 0]
        state[:, 43:46] = a.model.feet(state)[0][:, 0] + 0.05
        phase = torch.zeros(32, dtype=torch.long)
        mass = torch.zeros(32, 4)
        obs, _, queue = sensor.next(
            state, torch.zeros(32, 15), ctx, torch.zeros(32, 20, 3), phase, mass, a.generator
        )
        a.starts.add(
            dict(
                state=state,
                context=ctx,
                obs=obs,
                history=obs[:, None].expand(-1, 50, -1),
                queue=queue,
                phase=phase,
                base_mass=mass,
            )
        )

        def params(module):
            return torch.nn.utils.parameters_to_vector(module.parameters()).detach().clone()

        fixed = [params(module) for module in (a.model, policy.critics)]
        original = params(policy.actor)
        result = a.assist(policy)
        self.assertEqual(result["wm/auxiliary_accepted"], 1)
        self.assertLessEqual(result["wm/auxiliary_kl"], 0.002)
        self.assertEqual(result["shot/near"], 32)
        self.assertFalse(torch.equal(original, params(policy.actor)))
        saved = params(policy)
        wm.update(max_auxiliary_kl=1e-30, policy_learning_rate=1.0)
        self.assertEqual(a.assist(policy)["wm/auxiliary_accepted"], 0)
        self.assertTrue(torch.equal(saved, params(policy)))
        for module, before in zip((a.model, policy.critics), fixed):
            self.assertTrue(torch.equal(params(module), before))
            self.assertTrue(all(p.requires_grad for p in module.parameters()))


if __name__ == "__main__":
    unittest.main()
