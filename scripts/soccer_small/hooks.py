"""Small, hash-pinned instrumentation; the original PPO update body is unchanged."""
from __future__ import annotations


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise RuntimeError("Upstream instrumentation anchor is no longer unique: " + before[:70])
    return source.replace(before, after, 1)


def instrument_runner(source):
    source = replace_once(source,
        '        obs, infos = self.env.reset()\n        critic_obs = infos["critic_obs"]\n',
        '        obs, infos = self.env.reset()\n'
        '        obs, infos = self.experiment.prepare_training(obs, infos)\n'
        '        critic_obs = infos["critic_obs"]\n')
    source = replace_once(source,
        '        for it in range(self.cfg["basic"]["max_iterations"]):\n',
        '        for it in range(self.cfg["basic"]["max_iterations"]):\n'
        '            self.experiment.begin_iteration(it)\n')
    source = replace_once(source,
        '                act = dist.sample()\n                obs, rew, done, infos = self.env.step(act)\n',
        '                act = dist.sample()\n'
        '                self.experiment.before_step(obs, stacked_obs)\n'
        '                obs, rew, done, infos = self.env.step(act)\n'
        '                self.experiment.after_step(act, done)\n')
    source = replace_once(source,
        '            if self.rank == 0:\n                self.recorder.record_statistics(statistics, it)\n',
        '            self.experiment.end_iteration(it, statistics)\n'
        '            if self.rank == 0:\n                self.recorder.record_statistics(statistics, it)\n')
    source = replace_once(source,
        '                print("epoch: {}/{}".format(it + 1, self.cfg["basic"]["max_iterations"]))\n',
        '                print("epoch: {}/{}".format(it + 1, self.cfg["basic"]["max_iterations"]))\n'
        '            if self.experiment.should_stop():\n                break\n')
    return source


def instrument_environment(source):
    source = replace_once(source,
        '            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(dof_torques))\n',
        '            self._experiment_before_substep()\n'
        '            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(dof_torques))\n')
    source = replace_once(source,
        '            self.gym.refresh_dof_force_tensor(self.sim)\n',
        '            self.gym.refresh_dof_force_tensor(self.sim)\n'
        '            self._experiment_after_substep()\n')
    return source
