"""CPU checks of bookkeeping, dynamics gradients, and pinned instrumentation.

These deliberately do not stand in for running the actual Isaac Gym task.
"""
from __future__ import annotations

import ast
import copy
from contextlib import ExitStack
import importlib.util
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from .common import UPSTREAM, load_config, summarize_trials, wilson, write_json
from .hooks import instrument_runner, instrument_environment
from .dynamics import STATE_DIM, CONTEXT_DIM, Kinematics, Sensors
from .world_model import Ring, WorldModel, ModelAssistant


def fixture(n=8):
    cfg = yaml.safe_load((UPSTREAM / "envs/T1.yaml").read_text())
    joints = [j.get("name") for j in ET.parse(str(UPSTREAM / "resources/T1.urdf")).getroot().findall("joint")
              if j.get("type") != "fixed"]
    state = torch.zeros(n, STATE_DIM)
    state[:, 2], state[:, 6], state[:, 49] = .72, 1., 1.
    state[:, 43:46] = torch.tensor([3., -1.5, .11])
    state[:, 71] = .3
    ctx = torch.zeros(n, CONTEXT_DIM)
    ctx[:, 15:30], ctx[:, 30:45], ctx[:, 46] = 100., 5., 6.
    kin = Kinematics(UPSTREAM / "resources/T1.urdf", joints)
    sensor = Sensors(cfg, kin)
    return cfg, state, ctx, sensor


def published_policy(cfg):
    spec = importlib.util.spec_from_file_location("test_soccer_model", UPSTREAM / "utils/model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    policy = module.ActorCritic(cfg)
    weights = torch.load(str(UPSTREAM / "logs/model.pth"), map_location="cpu", weights_only=True)
    policy.load_state_dict(weights["model"], strict=True)
    return policy


class TestProtocol(unittest.TestCase):
    def test_direct_comparison_selects_best_own_model_and_rejects_bad_trial_ids(self):
        from .paired_compare import build_report
        speeds = [0.,.3,.5]
        plan = {"evaluation_config":{"trials_per_speed":4,"speeds_m_s":speeds,"evaluation_envs":2},
            "models":[{"id":key,"label":key,"checkpoint":key+".pth","sha256":key,
                       "global_update":iteration} for key,iteration in [("author",None),("ours_17400",17400),("ours_19886",19886)]],
            "selection_rule":"mean goal rate", "gpu":"test gpu", "protocol_sha256":"test", "code_sha256":{}}
        goals = {"author":[1,1,1,1],"ours_17400":[1,1,1,0],"ours_19886":[1,0,1,0]}
        with tempfile.TemporaryDirectory() as d:
            output = Path(d)
            for model in plan["models"]:
                summary = []
                for si,speed in enumerate(speeds):
                    trials = [{"trial_id":"{}:{}".format(si,i),"speed_m_s":speed,"kick":True,
                               "kick_time_s":2.,"goal":bool(goal),"goal_crossed":bool(goal),
                               "fall":False,"timeout":False} for i,goal in enumerate(goals[model["id"]])]
                    write_json(output/"evaluations"/model["id"]/("speed_"+str(speed))/"trials.json",trials)
                    summary.extend(summarize_trials(trials))
                write_json(output/"evaluations"/model["id"]/"result.json",{
                    "checkpoint_sha256":model["sha256"],"summary":summary})
            report = build_report(plan,output)
            self.assertEqual(report["ranking"],["author","ours_17400","ours_19886"])
            self.assertEqual(report["best_ours"],"ours_17400")
            self.assertEqual(report["scores"]["ours_17400"]["mean_goal_rate"],.75)
            self.assertEqual(report["total_trials"],36)
            bad = output/"evaluations/ours_17400/speed_0.0/trials.json"
            import json
            trials = json.loads(bad.read_text());trials[1]["trial_id"] = trials[0]["trial_id"]
            write_json(bad,trials)
            with self.assertRaisesRegex(RuntimeError,"duplicated trial IDs"):
                build_report(plan,output)

    def test_gpu_comparison_preserves_pairing_and_batch_clusters(self):
        from .paired_compare import paired_statistics
        a = np.ones((3, 8))
        b = np.zeros((3, 8))
        result = paired_statistics(a, b, 4)
        self.assertEqual(result["mean_goal_difference"], 1.)
        self.assertEqual(result["ci95"], [1.,1.])
        self.assertEqual(result["a_only_goals"], 24)
        self.assertEqual(result["b_only_goals"], 0)
        identical = paired_statistics(a, a, 4)
        self.assertEqual(identical["ci95"], [0.,0.])
        with self.assertRaisesRegex(ValueError, "complete batched trial layout"):
            paired_statistics(a, b[:, :4], 4)

    def test_extension_uses_cumulative_checkpoint_budget_and_preserves_training_parameters(self):
        from .extend_training import extension_config
        cfg = load_config(Path(__file__).resolve().parents[2] / "configs/soccer_author_resume_13200_4096.json")
        before = copy.deepcopy(cfg)
        metadata = {"iteration": 6701, "cumulative_iteration": 19901,
            "elapsed_seconds": 29012.5, "cumulative_training_seconds": 86402.5,
            "physical_transitions": 658735104, "cumulative_physical_transitions": 1956347904}
        result = extension_config(cfg, metadata, Path("model_006701.pth"), "example", 90000.)
        self.assertEqual(result["max_training_seconds"], 3597.5)
        self.assertEqual(result["continuation"]["source_iteration"], 19901)
        self.assertEqual(result["continuation"]["source_physical_transitions"], 1956347904)
        self.assertEqual(result["world_model"], before["world_model"])
        self.assertEqual(result["author_benchmark"], before["author_benchmark"])
        self.assertEqual(result["num_envs"], 4096)
        self.assertEqual(cfg, before)
        with self.assertRaisesRegex(ValueError, "already exhausted"):
            extension_config(cfg, metadata, Path("model.pth"), "example", 86400.)

    def test_retained_amp_replay_survives_evaluation_and_detects_changes(self):
        from .memory import evaluation_memory
        def runner():
            return SimpleNamespace(device="cuda:0",
                buffer=SimpleNamespace(tensor_dict={"rollout": torch.ones(3, 4)}),
                amp_storage=SimpleNamespace(states=torch.arange(12.).reshape(3, 4),
                                            next_states=torch.arange(12., 24.).reshape(3, 4)))
        # Mock only CUDA accounting to exercise the control flow on CPU. The
        # separate 4070 test verifies the actual device memory behavior.
        with ExitStack() as stack:
            for name in ("synchronize", "empty_cache"):
                stack.enter_context(patch("torch.cuda." + name))
            stack.enter_context(patch("torch.cuda.memory_allocated", return_value=0))
            stack.enter_context(patch("torch.cuda.get_rng_state", return_value=torch.tensor([1], dtype=torch.uint8)))
            r = runner()
            states, next_states = r.amp_storage.states, r.amp_storage.next_states
            with evaluation_memory(r, True, True, offload_amp_replay=False) as evidence:
                self.assertEqual(r.buffer.tensor_dict["rollout"].numel(), 0)
                self.assertIs(r.amp_storage.states, states)
                self.assertIs(r.amp_storage.next_states, next_states)
            self.assertTrue(evidence["replay_roundtrip_equal"])
            self.assertTrue(evidence["retained_replay_identity_equal"])
            self.assertTrue(evidence["rng_unchanged"])
            self.assertEqual(evidence["offloaded_replay_bytes"], 0)
            self.assertEqual(evidence["retained_replay_bytes"], 96)
            self.assertTrue(torch.equal(r.buffer.tensor_dict["rollout"], torch.zeros(3, 4)))
            with self.assertRaisesRegex(RuntimeError, "changed AMP replay contents"):
                with evaluation_memory(r, True, True, offload_amp_replay=False):
                    r.amp_storage.states[0, 0] += 1
            r = runner()
            with self.assertRaisesRegex(RuntimeError, "replaced retained AMP replay"):
                with evaluation_memory(r, True, True, offload_amp_replay=False):
                    r.amp_storage.states = r.amp_storage.states.clone()
            r = runner()
            with self.assertRaisesRegex(ValueError, "evaluator failed"):
                with evaluation_memory(r, True, True, offload_amp_replay=False):
                    raise ValueError("evaluator failed")
            self.assertEqual(r.buffer.tensor_dict["rollout"].shape, (3, 4))

    def test_nested_continuation_restores_by_cumulative_iteration(self):
        from .continuation import restore_runner
        from .common import sha256
        model, discriminator = torch.nn.Linear(2, 1), torch.nn.Linear(2, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=.00008)
        disc_optimizer = torch.optim.RMSprop(discriminator.parameters(), lr=.0001)
        payload = {"model": model.state_dict(), "discriminator": discriminator.state_dict(),
            "optimizer": optimizer.state_dict(), "discriminator_optimizer": disc_optimizer.state_dict(),
            "amp_normalizer": {"mean": torch.zeros(2), "var": torch.ones(2), "count": 12},
            "experiment": {"iteration": 2200, "cumulative_iteration": 13200,
                           "configuration": {"num_envs": 4096}}}
        with tempfile.TemporaryDirectory() as d:
            checkpoint = Path(d) / "nested.pth"
            torch.save(payload, str(checkpoint))
            r = SimpleNamespace(model=model, discriminator=discriminator,
                optimizer=optimizer, discriminator_optimizer=disc_optimizer,
                amp_normalizer=SimpleNamespace(mean=torch.zeros(2), var=torch.ones(2), count=0),
                env=SimpleNamespace(num_envs=4096))
            settings = {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
                        "source_iteration": 13200}
            restore_runner(r, settings)
            self.assertEqual(r.learning_rate, .00008)
            self.assertEqual(r.amp_normalizer.count, 12)
            with self.assertRaisesRegex(ValueError, "iteration mismatch"):
                restore_runner(r, {**settings, "source_iteration": 2200})

    def test_author_continuation_keeps_target_confirmations_and_global_accounting(self):
        from .benchmark import AuthorMonitor, author_rows
        cfg = load_config()
        cfg["author_benchmark"] = {"required_confirmations": 2}
        cfg["continuation"] = {"report_global_steps": True}
        with tempfile.TemporaryDirectory() as d:
            experiment = SimpleNamespace(config=cfg, output=Path(d), evaluation_seconds=0.,
                started=time.perf_counter(), training_elapsed=lambda: 900., steps=19660800,
                source_iteration=11000, source_training_seconds=47851.,
                source_physical_transitions=1081344000, runner=SimpleNamespace(device="cpu"))
            monitor = AuthorMonitor(experiment)
            with patch("scripts.soccer_small.benchmark.evaluate_checkpoint", return_value={"summary": author_rows(cfg)}), \
                    patch("scripts.soccer_small.continuation.write_evaluation_scalars") as write:
                monitor.after_checkpoint(Path("model_000200.pth"), 200)
                self.assertFalse(monitor.confirmed)
                self.assertEqual(monitor.points[-1]["update"], 11200)
                self.assertEqual(monitor.points[-1]["cumulative_training_seconds"], 48751.)
                self.assertEqual(monitor.points[-1]["cumulative_physical_transitions"], 1101004800)
                write.assert_called_once_with(experiment.output, author_rows(cfg), 11200)
                monitor.after_checkpoint(Path("model_000400.pth"), 400)
                self.assertTrue(monitor.confirmed)

    def test_single_continuation_warmup_collects_data_without_learning(self):
        from .continuation import in_process_warmup, digest_tree
        class Policy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Linear(1, 1)
            def act(self, obs, history):
                mean = self.layer(obs)
                return torch.distributions.Normal(mean, torch.ones_like(mean)), None
        obs = torch.ones(2, 1)
        infos = {"stacked_obs": obs[:, None], "amp_obs": obs, "last_amp_obs": obs}
        replay = SimpleNamespace(num_samples=0)
        def insert(before, after):
            replay.num_samples += len(before)
        replay.insert = insert
        runner = SimpleNamespace(model=Policy(), discriminator=torch.nn.Linear(1, 1),
            env=SimpleNamespace(step=lambda action: (obs, None, None, infos)),
            amp_storage=replay, device="cpu")
        initial = digest_tree(runner.model.state_dict())
        with tempfile.TemporaryDirectory() as d:
            e = SimpleNamespace(runner=runner, assistant=SimpleNamespace(model=torch.nn.Linear(1, 1)),
                config={"continuation": {"warmup_control_steps": 3}}, steps=0,
                output=Path(d), launch_started=time.perf_counter(), before_step=lambda obs, history: None)
            e.after_step = lambda action, done: setattr(e, "steps", e.steps + len(action))
            in_process_warmup(e, obs, infos)
            evidence = __import__("json").loads((Path(d)/"warmup.json").read_text())
            self.assertEqual(evidence["warmup_physical_transitions"], 6)
            self.assertTrue(evidence["weights_unchanged"])
            self.assertEqual(replay.num_samples, 6)
            self.assertEqual(e.steps, 0)
            self.assertEqual(initial, digest_tree(runner.model.state_dict()))

    def test_partial_world_model_replay_restores_with_future_insert_capacity(self):
        ring = Ring(8, "cpu")
        ring.add({"x": torch.arange(3.)[:, None]})
        restored = Ring(8, "cpu")
        restored.load_state_dict(ring.state_dict())
        restored.add({"x": torch.arange(3., 7.)[:, None]})
        self.assertEqual(restored.size, 7)
        self.assertEqual(restored.data["x"].shape, (8, 1))
        self.assertTrue(torch.equal(restored.data["x"][:7, 0], torch.arange(7.)))

    def test_disabled_auxiliary_still_fits_world_model_without_changing_actor(self):
        cfg, state, ctx, sensor = fixture(8)
        settings = load_config()["world_model"]
        settings.update(hidden=32, batch_size=8, policy_batch=8, minimum_holdout=8,
                        warmup_iterations=0, auxiliary_enabled=False)
        assistant = ModelAssistant(settings, cfg, sensor, "cpu", 42)
        policy = published_policy(cfg)
        with torch.no_grad():
            assistant.model.net[-1].bias.fill_(.005)
        transitions = {"state": state, "action": torch.zeros(8, 15), "context": ctx,
                       "next_state": state + .01 * assistant.model.state_scale}
        assistant.replay.add(transitions)
        assistant.holdout.add(transitions)
        assistant.starts.add({"state": state})
        weights = copy.deepcopy(assistant.model.state_dict())
        actor = copy.deepcopy(policy.state_dict())
        with patch.object(assistant, "assist", side_effect=AssertionError("auxiliary called")):
            stats = assistant.update(100, policy)
        self.assertEqual(stats["wm/auxiliary_eligible"], 1)
        self.assertEqual(stats["wm/auxiliary_accepted"], 0)
        self.assertEqual(assistant.accepted_updates, 0)
        self.assertTrue(all(torch.equal(actor[k], v) for k, v in policy.state_dict().items()))
        self.assertTrue(any(not torch.equal(weights[k], v) for k, v in assistant.model.state_dict().items()))
        restored = ModelAssistant(settings, cfg, sensor, "cpu", 100)
        restored.load_state_dict(copy.deepcopy(assistant.state_dict()))
        from .continuation import digest_tree
        self.assertEqual(digest_tree(restored.state_dict()), digest_tree(assistant.state_dict()))
        enabled_settings = {**settings, "auxiliary_enabled": True, "isolate_auxiliary_sampling": True}
        enabled = ModelAssistant(enabled_settings, cfg, sensor, "cpu", 42)
        enabled.load_state_dict(copy.deepcopy(assistant.state_dict()))
        def consume_auxiliary_rng(_policy):
            torch.rand(500, generator=enabled.generator)
            return {}
        with patch.object(enabled, "assist", side_effect=consume_auxiliary_rng):
            enabled.update(101, policy)
        restored.update(101, policy)
        self.assertTrue(torch.equal(enabled.generator.get_state(), restored.generator.get_state()))
        self.assertEqual(digest_tree(enabled.model.state_dict()), digest_tree(restored.model.state_dict()))

    def test_every_rollout_field_is_overwritten_before_the_next_ppo_update(self):
        tree = ast.parse((UPSTREAM / "utils/runner.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Runner")
        init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        train = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "train")
        iteration = next(n for n in train.body if isinstance(n, ast.For))
        rollout = next(n for n in iteration.body if isinstance(n, ast.For))
        def fields(node, method):
            return {n.args[0].value for n in ast.walk(node) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute) and n.func.attr == method
                    and ast.dump(n.func.value) == ast.dump(ast.parse("self.buffer", mode="eval").body)}
        self.assertEqual(fields(init, "add_buffer"), fields(rollout, "update_data"))
        # No rollout field is read during collection, before its replacement.
        reads = [n for n in ast.walk(rollout) if isinstance(n, ast.Subscript)
                 and ast.dump(n.value) == ast.dump(ast.parse("self.buffer", mode="eval").body)]
        self.assertEqual(reads, [])

    def test_episode_returns_and_lengths_cross_update_boundaries(self):
        from .metrics import EpisodeStatistics
        stats = EpisodeStatistics()
        def info(values, falls):
            return {"reward": torch.tensor(values), "fall_rate": torch.tensor(falls), "success_rate": torch.zeros(2)}
        self.assertIsNone(stats.record(torch.tensor([False, False]), info([1., 2.], [0., 0.]), False))
        first = stats.record(torch.tensor([True, False]), info([3., 4.], [1., 0.]), True)
        self.assertEqual(first["train/episode_return"], 4.)
        self.assertEqual(first["train/mean_step_reward"], 2.5)
        second = stats.record(torch.tensor([False, True]), info([5., 6.], [0., 1.]), True)
        self.assertEqual(second["train/episode_return"], 12.)
        self.assertEqual(second["train/episode_length_steps"], 3.)

    def test_reconstruction_preserves_failed_empirical_audit(self):
        from .benchmark import freeze_public_protocol, require_alignment, alignment_report, author_rows
        cfg = load_config(Path(__file__).resolve().parents[2] / "configs/soccer_author_reconstruction.json")
        with tempfile.TemporaryDirectory() as d:
            empirical_path, frozen_path = Path(d)/"empirical.json", Path(d)/"frozen.json"
            cfg["author_benchmark"]["alignment_report"] = str(frozen_path)
            rows = copy.deepcopy(author_rows(cfg))
            rows[1]["goal_rate"] -= .15
            write_json(empirical_path, alignment_report(cfg, [{"summary": rows}]))
            frozen = freeze_public_protocol(cfg, empirical_path)
            self.assertFalse(frozen["passed"])
            self.assertFalse(frozen["empirical_author_reference_reproduced"])
            write_json(frozen_path, frozen)
            require_alignment(cfg)
            cfg["author_benchmark"]["comparison_scope"] = "strict_empirical_replication"
            with self.assertRaisesRegex(RuntimeError, "not been reproduced"):
                require_alignment(cfg)

    def test_reconstruction_requires_assumptions_and_unchanged_measurement(self):
        from .benchmark import freeze_public_protocol, require_alignment, alignment_report, author_rows
        cfg = load_config(Path(__file__).resolve().parents[2] / "configs/soccer_author_reconstruction.json")
        with tempfile.TemporaryDirectory() as d:
            empirical_path, frozen_path = Path(d)/"empirical.json", Path(d)/"frozen.json"
            cfg["author_benchmark"]["alignment_report"] = str(frozen_path)
            write_json(empirical_path, alignment_report(cfg, [{"summary": author_rows(cfg)}]))
            frozen = freeze_public_protocol(cfg, empirical_path)
            write_json(frozen_path, {**frozen, "assumptions": []})
            with self.assertRaisesRegex(RuntimeError, "explicit assumptions"):
                require_alignment(cfg)
            write_json(frozen_path, frozen)
            cfg["robot_yaw_rad"] = .1
            with self.assertRaisesRegex(RuntimeError, "protocol changed"):
                require_alignment(cfg)
            cfg["robot_yaw_rad"] = 0.
            write_json(empirical_path, {"passed": True})
            with self.assertRaisesRegex(RuntimeError, "empirical report changed"):
                require_alignment(cfg)

    def test_evaluator_allows_only_its_training_parent_on_gpu(self):
        from .cli import guard_gpu
        result = SimpleNamespace(returncode=0, stdout="1234, python, 1024\n")
        with patch("scripts.soccer_small.cli.os.getppid", return_value=1234), patch("scripts.soccer_small.cli.subprocess.run", return_value=result):
            guard_gpu(1234)
            result.stdout += "5678, unrelated_training, 1024\n"
            with self.assertRaisesRegex(RuntimeError, "Another GPU"):
                guard_gpu(1234)
            with self.assertRaisesRegex(RuntimeError, "direct training parent"):
                guard_gpu(5678)

    def test_changed_protocol_invalidates_reference_gate(self):
        from .benchmark import require_alignment
        cfg = load_config()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"report.json"
            write_json(p, {"passed": True, "protocol_sha256": "obsolete"})
            cfg["author_benchmark"] = {"alignment_report": str(p)}
            with self.assertRaisesRegex(RuntimeError, "protocol changed"):
                require_alignment(cfg)

    def test_author_targets_need_repeated_confirmation(self):
        from .benchmark import AuthorMonitor, author_rows
        cfg = load_config()
        cfg["author_benchmark"] = {"required_confirmations": 2}
        with tempfile.TemporaryDirectory() as d:
            experiment = SimpleNamespace(config=cfg, output=Path(d), evaluation_seconds=0.,
                started=time.perf_counter(), training_elapsed=lambda: 50., steps=1000,
                runner=SimpleNamespace(device="cpu"))
            monitor = AuthorMonitor(experiment)
            with patch("scripts.soccer_small.benchmark.evaluate_checkpoint", return_value={"summary": author_rows(cfg)}):
                monitor.after_checkpoint(Path("model_001000.pth"), 1000)
                self.assertFalse(monitor.confirmed)
                monitor.after_checkpoint(Path("model_002000.pth"), 2000)
                self.assertTrue(monitor.confirmed)
            self.assertGreater(experiment.evaluation_seconds, 0.)

    def test_reference_alignment_rejects_both_easier_and_harder_protocols(self):
        from .benchmark import alignment_report, author_rows
        cfg = load_config()
        rows = [{**row, "mean_kick_time_s": row["mean_kick_time_s"]} for row in author_rows(cfg)]
        self.assertTrue(alignment_report(cfg, [{"summary": rows}])["passed"])
        rows[1]["goal_rate"] -= .15
        self.assertFalse(alignment_report(cfg, [{"summary": rows}])["passed"])
        rows[1]["goal_rate"] += .30
        self.assertFalse(alignment_report(cfg, [{"summary": rows}])["passed"])

    def test_scratch_benchmark_cannot_run_with_failed_reference(self):
        from .benchmark import require_alignment
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"report.json"
            write_json(p, {"passed": False})
            with self.assertRaisesRegex(RuntimeError, "not been reproduced"):
                require_alignment({"author_benchmark": {"alignment_report": str(p)}})

    def test_goal_target_does_not_hide_kick_time_failure(self):
        from .benchmark import target_status, author_rows
        cfg = load_config()
        rows = copy.deepcopy(author_rows(cfg))
        status = target_status(cfg, {"summary": rows})
        self.assertTrue(status["all_metrics_reached"])
        rows[0]["mean_kick_time_s"] *= 2
        status = target_status(cfg, {"summary": rows})
        self.assertTrue(status["goal_rates_reached"])
        self.assertFalse(status["all_metrics_reached"])

    def test_paper_evaluation_keeps_published_physics_ranges(self):
        from .environment import scenario_config
        original = yaml.safe_load((UPSTREAM / "envs/T1.yaml").read_text())
        cfg = load_config()
        cfg["evaluation_physics"] = "published_randomization"
        actual = scenario_config(original, cfg, 42, 256, "cuda:0")
        for key in ("dof_offset", "dof_stiffness", "dof_damping", "base_com", "base_mass",
                    "other_com", "other_mass", "friction", "compliance", "restitution", "ball_mass", "ball_restitution"):
            self.assertEqual(actual["randomization"][key], original["randomization"][key])
        self.assertEqual(actual["randomization"]["ball_friction"]["range"], [0.,0.])
        self.assertEqual(actual["terrain"]["terrain_proportions"], [1.,0.,0.,0.])

    def test_author_scratch_keeps_training_distribution(self):
        from .environment import author_training_config
        original = yaml.safe_load((UPSTREAM / "envs/T1.yaml").read_text())
        untouched = copy.deepcopy(original)
        experiment = load_config()
        experiment.update(initialization="scratch", training_scenario="author_full")
        actual = author_training_config(original, experiment, "cpu")
        self.assertIsNone(actual["basic"]["checkpoint"])
        for key in ("randomization", "terrain", "motion", "rewards", "noise", "algorithm"):
            self.assertEqual(actual[key], untouched[key])
        self.assertEqual(original, untouched)

    def test_author_full_rejects_pretrained_initialization(self):
        cfg = load_config()
        cfg.update(initialization="published", training_scenario="author_full")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"cfg.json"
            write_json(p, cfg)
            with self.assertRaisesRegex(ValueError, "scratch"):
                load_config(p)

    def test_config_rejects_invalid_budget(self):
        cfg = load_config()
        cfg["num_envs"] = 3
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cfg.json"
            write_json(p, cfg)
            with self.assertRaises(ValueError):
                load_config(p)

    def test_metrics_do_not_turn_failures_into_zero_time(self):
        rows = [{"speed_m_s": .3, "kick": True, "goal": True, "kick_time_s": 2.,
                 "goal_crossed": True, "fall": False, "timeout": False},
                {"speed_m_s": .3, "kick": False, "goal": False, "kick_time_s": None,
                 "goal_crossed": False, "fall": True, "timeout": False}]
        row = summarize_trials(rows)[0]
        self.assertEqual(row["goal_rate"], .5)
        self.assertEqual(row["mean_kick_time_s"], 2.)
        self.assertEqual(row["kick_time_count"], 1)
        self.assertTrue(row["goal_ci95"][0] < .5 < row["goal_ci95"][1])
        self.assertEqual(wilson(0, 0), None)

    def test_ring_wraps_and_does_not_alias_simulator_state(self):
        ring = Ring(4, "cpu")
        source = torch.arange(6.)[:, None]
        ring.add({"x": source[:3]})
        source[:3] = -1
        self.assertEqual(set(ring.data["x"][:3, 0].tolist()), {0., 1., 2.})
        ring.add({"x": torch.tensor([[3.], [4.], [5.]])})
        self.assertEqual(set(ring.data["x"][:, 0].tolist()), {2., 3., 4., 5.})
        self.assertEqual(ring.size, 4)

    def test_report_refuses_mismatched_protocol(self):
        from .report import compare
        cfg = load_config()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            write_json(p / "eval_ppo/result.json", {"status": "complete", "configuration": cfg, "summary": []})
            altered = copy.deepcopy(cfg)
            altered["evaluation_seed"] += 1
            write_json(p / "eval_world_model/result.json", {"status": "complete", "configuration": altered, "summary": []})
            with self.assertRaises(ValueError):
                compare(p)

    def test_ppo_update_body_is_unchanged(self):
        original = ast.parse((UPSTREAM / "utils/runner.py").read_text())
        patched = ast.parse(instrument_runner((UPSTREAM / "utils/runner.py").read_text()))

        class StripHooks(ast.NodeTransformer):
            @staticmethod
            def is_hook(value, name=None):
                return (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                        and isinstance(value.func.value, ast.Attribute)
                        and isinstance(value.func.value.value, ast.Name)
                        and value.func.value.value.id == "self" and value.func.value.attr == "experiment"
                        and (name is None or value.func.attr == name))

            def visit_Expr(self, node):
                if self.is_hook(node.value):
                    return None
                return self.generic_visit(node)

            def visit_Assign(self, node):
                if self.is_hook(node.value, "prepare_training"):
                    return None
                return self.generic_visit(node)

            def visit_If(self, node):
                if self.is_hook(node.test, "should_stop"):
                    return None
                return self.generic_visit(node)

        self.assertEqual(ast.dump(original), ast.dump(StripHooks().visit(patched)))
        compile(instrument_environment((UPSTREAM / "envs/t1.py").read_text()), "T1-instrumented", "exec")


class TestDifferentiableModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_world_model_initialization_preserves_ppo_rng(self):
        cfg, _, _, sensor = fixture()
        settings = load_config()["world_model"]
        before = torch.get_rng_state().clone()
        ModelAssistant(settings, cfg, sensor, "cpu", 42)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_sensor_delay_does_not_leak_ball_truth(self):
        cfg, state, ctx, sensor = fixture()
        cfg["noise"] = {}
        queue = torch.arange(20*3.).reshape(1, 20, 3).expand(len(state), -1, -1).clone()
        action, mass = torch.zeros(len(state), 15), torch.zeros(len(state), 4)
        phase = torch.zeros(len(state), dtype=torch.long)
        a, _, _ = sensor.next(state, action, ctx, queue, phase, mass, torch.Generator().manual_seed(5))
        changed = state.clone()
        changed[:, 43:45] = torch.tensor([-5., 2.])
        b, _, _ = sensor.next(changed, action, ctx, queue, phase, mass, torch.Generator().manual_seed(5))
        self.assertTrue(torch.equal(a[:, 6:9], b[:, 6:9]))
        self.assertTrue(torch.equal(a[:, 6:9], queue[:, 5]))
        self.assertEqual(a.shape, (len(state), 58))

    def test_reset_transitions_do_not_enter_model_replay(self):
        cfg, state, ctx, sensor = fixture()
        assistant = ModelAssistant(load_config()["world_model"], cfg, sensor, "cpu", 42)
        before = {"state": state, "context": ctx, "obs": torch.zeros(len(state), 58),
                  "history": torch.zeros(len(state), 50, 58), "queue": torch.zeros(len(state), 20, 3),
                  "phase": torch.zeros(len(state), dtype=torch.long), "base_mass": torch.zeros(len(state), 4)}
        done = torch.ones(len(state), dtype=torch.bool)
        assistant.collect(before, torch.zeros(len(state), 15), state + 100, done)
        self.assertEqual(assistant.replay.size + assistant.holdout.size, 0)
        done[:] = False
        assistant.collect(before, torch.zeros(len(state), 15), state, done)
        self.assertEqual(assistant.replay.size + assistant.holdout.size, len(state))

    def test_world_model_fits_held_out_action_effect(self):
        _, state, ctx, _ = fixture(128)
        generator = torch.Generator().manual_seed(1)
        model = WorldModel(32)
        optimizer = torch.optim.Adam(model.parameters(), lr=.01)
        action = torch.randn(128, 15, generator=generator)
        target = torch.zeros_like(state)
        target[:, 13:28] = action * .02
        for _ in range(50):
            loss = (model.delta(state, action, ctx)-target).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        unseen = torch.randn(128, 15, generator=generator)
        expected = torch.zeros_like(state)
        expected[:, 13:28] = unseen * .02
        error = (model.delta(state, unseen, ctx)-expected).square().mean()
        self.assertLess(float(error.detach()), float(expected.square().mean())*.8)
        action = unseen.requires_grad_()
        derivative = torch.autograd.grad(model.step(state, action, ctx)[:, 13:28].sum(), action)[0]
        self.assertTrue(torch.isfinite(derivative).all())
        self.assertGreater(float(derivative.abs().sum()), 0.)

    def test_published_actor_receives_finite_model_gradients(self):
        cfg, state, ctx, sensor = fixture(8)
        cfg["noise"] = {}
        policy = published_policy(cfg)
        settings = load_config()["world_model"]
        settings.update(hidden=32, policy_batch=8, horizon=4)
        assistant = ModelAssistant(settings, cfg, sensor, "cpu", 42)
        action = torch.zeros(8, 15)
        obs, _critic, queue = sensor.next(state, action, ctx, torch.zeros(8, 20, 3),
                                          torch.zeros(8, dtype=torch.long), torch.zeros(8, 4), assistant.generator)
        assistant.starts.add({"state": state, "context": ctx, "obs": obs, "history": obs[:, None].expand(-1, 50, -1),
                              "queue": queue, "phase": torch.zeros(8, dtype=torch.long), "base_mass": torch.zeros(8, 4)})
        before = {k: p.clone() for k, p in policy.critics.state_dict().items()}
        result = assistant.assist(policy)
        self.assertTrue(np.isfinite(result["wm/auxiliary_grad_norm"]))
        self.assertLessEqual(result["wm/auxiliary_kl"], settings["max_auxiliary_kl"])
        for key, value in policy.critics.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))

    def test_kinematics_matches_published_mujoco_model(self):
        # Independent FK check only; no replacement physics/training backend.
        import mujoco
        cfg, state, ctx, sensor = fixture(1)
        model = mujoco.MjModel.from_xml_path(str(UPSTREAM / "resources/T1.xml"))
        data = mujoco.MjData(model)
        state[:, 13:28] = torch.linspace(-.1, .1, 15)
        data.qpos[:3] = state[0, :3].numpy()
        data.qpos[3:7] = [1., 0., 0., 0.]
        data.qpos[7:22] = state[0, 13:28].numpy()
        mujoco.mj_forward(model, data)
        transforms = sensor.kin.forward(state)
        for name in ("H2", "left_foot_link", "right_foot_link"):
            index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            np.testing.assert_allclose(transforms[name][0][0].numpy(), data.xpos[index], atol=1e-6)
            np.testing.assert_allclose(transforms[name][1][0].numpy(), data.xmat[index].reshape(3, 3), atol=1e-6)

    def test_original_ppo_and_model_hooks_complete_two_updates(self):
        """Exercise the actual train function on synthetic transitions, not physics."""
        cfg, state, ctx, sensor = fixture(8)
        cfg["noise"] = {}
        cfg["basic"]["max_iterations"] = 2
        cfg["runner"]["save_interval"] = 1
        cfg["algorithm"]["num_learning_epochs"] = 1
        cfg["algorithm"]["num_mini_batches"] = 2
        rng = torch.Generator().manual_seed(4)

        def load_module(name, path):
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

        models = load_module("smoke_models", UPSTREAM / "utils/model.py")
        buffers = load_module("smoke_buffers", UPSTREAM / "utils/buffer.py")
        utilities = load_module("smoke_utils", UPSTREAM / "utils/utils.py")

        class SyntheticEnv:
            num_envs, num_actions, num_obs, num_critic_obs, num_stack = 8, 15, 58, 70, 50

            def __init__(self):
                self.state, self.ctx = state.clone(), ctx.clone()
                self.phase = torch.zeros(8, dtype=torch.long)
                self.queue = torch.zeros(8, 20, 3)
                self.mass = torch.zeros(8, 4)
                self.action = torch.zeros(8, 15)
                self.history = torch.zeros(8, 50, 58)
                self.tick = 0

            def observe(self):
                self.obs, critic, self.queue = sensor.next(self.state, self.action, self.ctx, self.queue, self.phase, self.mass, rng)
                self.history = torch.cat((self.obs[:, None], self.history[:, :-1]), 1)
                amp = self.state[:, :1].expand(-1, 41) + self.tick*.001
                return self.obs, {"critic_obs": critic, "privileged_obs": torch.zeros(8, 14),
                                  "stacked_obs": self.history, "amp_obs": amp, "last_amp_obs": amp-.001,
                                  "success": torch.zeros(8), "fall": torch.zeros(8), "rew_terms": {},
                                  "time_outs": torch.zeros(8, dtype=torch.bool)}

            def reset(self):
                return self.observe()

            def step(self, action):
                self.tick += 1
                self.phase += 1
                self.action = action.clamp(-1, 1)
                self.state[:, 13:28] += self.action*.001
                self.state[:, 56:71] = self.action
                obs, infos = self.observe()
                reward = torch.stack((self.action[:, 0]*.01, 1.-self.action.square().mean(-1)*.01), -1)
                return obs, reward, torch.full((8,), self.tick % 11 == 0), infos

            def mirror_obs(self, obs):
                return obs

            def mirror_act(self, action):
                return action

        settings = load_config()["world_model"]
        settings.update(hidden=32, batch_size=16, policy_batch=8, updates_per_iteration=1, minimum_holdout=16)
        assistant = ModelAssistant(settings, cfg, sensor, "cpu", 42)
        env = SyntheticEnv()
        policy = published_policy(cfg)

        class Callbacks:
            def prepare_training(self, obs, infos):
                return obs, infos

            def begin_iteration(self, it):
                pass

            def before_step(self, obs, history):
                self.before = {"state": env.state.clone(), "context": env.ctx.clone(), "obs": obs.clone(),
                               "history": history.clone(), "queue": env.queue.clone(), "phase": env.phase.clone(), "base_mass": env.mass.clone()}

            def after_step(self, action, done):
                assistant.collect(self.before, action.clamp(-1, 1), env.state.clone(), done)

            def end_iteration(self, it, stats):
                stats.update(assistant.update(it, policy))
                self.statistics = stats

            def should_stop(self):
                return False

        class NullRecorder:
            def __init__(self, _cfg):
                self.saved = []

            def record_episode_statistics(self, *args):
                pass

            def record_statistics(self, *args):
                pass

            def save(self, supplied, iteration):
                self.saved.append(iteration)

        discriminator = models.Discriminator(82)
        runner = SimpleNamespace(cfg=cfg, env=env, model=policy, discriminator=discriminator,
                                 experiment=Callbacks(), rank=0, world_size=1, device="cpu", learning_rate=.001,
                                 optimizer=torch.optim.Adam(policy.parameters(), lr=.001),
                                 discriminator_optimizer=torch.optim.RMSprop(discriminator.parameters(), lr=.0001),
                                 amp_storage=buffers.ReplayBuffer(41, 1024, "cpu"),
                                 amp_normalizer=models.Normalizer(41, "cpu"))

        class ExpertSampler:
            def feed_forward_generator(self, count, batch_size):
                for _ in range(count):
                    yield torch.randn(batch_size, 41)*.01, torch.randn(batch_size, 41)*.01

        runner.motion_sampler = ExpertSampler()
        runner.buffer = buffers.ExperienceBuffer(24, 8, "cpu")
        for name, shape in {"actions": (15,), "obses": (58,), "critic_obses": (70,),
                            "privileged_obses": (14,), "stacked_obses": (50, 58), "mirrored_obses": (58,),
                            "mirrored_stacked_obses": (50, 58), "rewards": (2,)}.items():
            runner.buffer.add_buffer(name, shape)
        for name in ("dones", "time_outs"):
            runner.buffer.add_buffer(name, (), dtype=bool)
        module = ast.parse(instrument_runner((UPSTREAM / "utils/runner.py").read_text()))
        train_node = next(n for c in module.body if isinstance(c, ast.ClassDef) and c.name == "Runner"
                          for n in c.body if isinstance(n, ast.FunctionDef) and n.name == "train")
        namespace = {"torch": torch, "F": torch.nn.functional, "Recorder": NullRecorder,
                     "discount_values": utilities.discount_values, "surrogate_loss": utilities.surrogate_loss}
        exec(compile(ast.Module(body=[train_node], type_ignores=[]), "synthetic-train-smoke", "exec"), namespace)
        namespace["train"](runner)
        self.assertEqual(runner.recorder.saved, [1, 2])
        self.assertGreater(assistant.replay.size, 0)
        self.assertIn("wm/train_loss", runner.experiment.statistics)
        self.assertTrue(all(torch.isfinite(p).all() for p in policy.parameters()))


if __name__ == "__main__":
    unittest.main()
