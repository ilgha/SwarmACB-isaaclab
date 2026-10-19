#!/usr/bin/env python3
"""Simulator-free tests for full recurrent OC3 and mission-normalized learning."""

from __future__ import annotations

import copy
import importlib
import math
from pathlib import Path
import unittest

import torch
import yaml

import validate_oc3 as legacy
from _oc3_config import resolve
from train_oc3 import parser, validate_transfer


NET, MULTI, BASE = legacy.NET, legacy.MULTI, legacy.base
NORMALIZATION = importlib.import_module("swarmacb_oc2_validation.mission_value_normalization")
LEARNING = {
    "value_normalization": "popart", "popart_beta": 0.01, "popart_min_scale": 1.0,
    "gradient_clipping": "separate", "gradient_diagnostics_interval": 1,
}


class RecurrentOC3Tests(legacy.OC3Tests):
    reactive = False

    def test_motor_contract_and_shared_identity_across_tasks(self):
        first, second = self.trainer(), self.trainer()
        library = NET.SharedOptionLibrary(first.actor)
        a_controller = NET.MissionOptionController(first.actor, library)
        NET.MissionOptionController(second.actor, library)
        self.assertEqual(library.architecture, "recurrent")
        for name in NET.RECURRENT_LIBRARY_MODULES:
            self.assertIs(getattr(first.actor, name), getattr(second.actor, name))
        self.assertEqual({key.split('.')[0] for key in a_controller.private_state_dict()},
                         {"option_value_heads", "termination_heads"})
        obs = torch.randn(3, 5, 24)
        state = tuple(torch.randn_like(s) for s in first.actor.initial_state(3, "cpu"))
        a, b = first.actor.forward_sequence(obs, state), second.actor.forward_sequence(obs, state)
        for index in (3, 4, 5):
            torch.testing.assert_close(a[index], b[index], rtol=0, atol=0)
        for expected, actual in zip(a[6], b[6]):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        self.assertGreater((a[1] - b[1]).abs().max().item(), 0)
        # Unlike mini, wheels really depend on the recurrent state.
        empty = first.actor.forward_sequence(obs)
        self.assertGreater((a[3] - empty[3]).abs().max().item(), 1e-7)

    def normalized_learner(self, library=None, frozen=False):
        trainer = self.trainer()
        library = library or NET.SharedOptionLibrary(trainer.actor)
        return MULTI.MissionLearner(trainer, library.state_dict(), frozen, LEARNING)

    def test_popart_preserves_raw_values_policy_and_termination(self):
        learner = self.normalized_learner()
        actor = learner.trainer.actor
        obs = torch.randn(3, 5, 24)
        before = actor.forward_sequence(obs)
        critic_inputs = torch.randn(3, learner.trainer.team_critic.value_head.weight.shape[1])
        before_critics = [head(critic_inputs).detach() for head, _ in learner.normalizer.heads[-3:]]
        for targets in (torch.linspace(-200, 700, 31), torch.linspace(1500, 2500, 31)):
            learner.normalizer.update(targets)
            after = actor.forward_sequence(obs)
            for index in range(6):
                torch.testing.assert_close(before[index], after[index], rtol=2e-4, atol=8e-5)
            for expected, (head, _) in zip(before_critics, learner.normalizer.heads[-3:]):
                torch.testing.assert_close(head(critic_inputs), expected, rtol=2e-4, atol=8e-5)

    def test_popart_statistics_and_nonfinite_guards(self):
        normalizer = self.normalized_learner().normalizer
        normalizer.update(torch.tensor([10.0, 14.0]))
        self.assertAlmostEqual(normalizer.mean, 12.0)
        self.assertAlmostEqual(normalizer.scale, 2.0)
        normalizer.update(torch.tensor([0.0, 0.0]))
        self.assertAlmostEqual(normalizer.mean, 11.88)
        expected_var = 0.99 * 4 + 0.01 * 0.99 * 12**2
        self.assertAlmostEqual(normalizer.variance, expected_var)
        before = normalizer.state_dict()
        for bad in (torch.tensor([]), torch.tensor([float('nan')]), torch.tensor([float('inf')])):
            with self.assertRaises(FloatingPointError):
                normalizer.update(bad)
            self.assertEqual(normalizer.state_dict(), before)
        sparse = self.normalized_learner().normalizer
        sparse.update(torch.zeros(30))
        self.assertEqual(sparse.scale, 1.0)

    def test_normalized_losses_and_termination_sign(self):
        learner = self.normalized_learner()
        t = learner.trainer
        t.cfg.termination_penalty = 0.03
        learner.collect(6, 0)
        learner.normalizer.update(torch.linspace(-100, 100, 50))
        t.reference_actor.load_state_dict(t.actor.state_dict())
        batch = next(t.buffer.get_sequence_batches(t.cfg.sequence_length, t.cfg.mini_batch_size))
        normalized = t._compute_sequence_losses(batch, t.current_eps, t.reference_actor)
        t.value_normalizer = None
        raw = t._compute_sequence_losses(batch, t.current_eps, t.reference_actor)
        t.value_normalizer = learner.normalizer
        torch.testing.assert_close(normalized['termination_loss'], raw['termination_loss'] / learner.normalizer.scale)
        torch.testing.assert_close(normalized['intra_option_loss'], raw['intra_option_loss'])
        new = torch.tensor([1.0, 10.0], requires_grad=True)
        old, target, mask = torch.tensor([0.0, 8.0]), torch.tensor([5.0, -10.0]), torch.ones(2)
        n = learner.normalizer
        expected = BASE.TRAINING.trust_region_value_loss(n.normalize(new), n.normalize(old), n.normalize(target), 0.2, mask)
        torch.testing.assert_close(t._value_loss(new, old, target, 0.2, mask), expected)
        for key in ('value_loss', 'local_option_value_loss', 'action_baseline_loss',
                    'joint_option_value_loss', 'option_baseline_loss'):
            self.assertTrue(torch.isfinite(normalized[key]))

    def test_popart_rescales_adam_moments_without_replacing_parameters(self):
        learner = self.normalized_learner()
        head, optimizer = learner.normalizer.heads[0]
        head(torch.randn(4, head.weight.shape[1])).square().mean().backward()
        optimizer.step()
        parameter = head.weight
        moment = optimizer.state[parameter]['exp_avg'].clone()
        second = optimizer.state[parameter]['exp_avg_sq'].clone()
        learner.normalizer.update(torch.tensor([-10.0, 10.0]))
        self.assertIs(parameter, head.weight)
        torch.testing.assert_close(optimizer.state[parameter]['exp_avg'], moment / 10)
        torch.testing.assert_close(optimizer.state[parameter]['exp_avg_sq'], second / 100)

    def test_popart_two_missions_diagnostics_and_resume(self):
        library = NET.SharedOptionLibrary(self.trainer().actor)
        learners = [self.normalized_learner(library), self.normalized_learner(library)]
        optimizer = torch.optim.Adam(library.parameters(), lr=3e-4)
        for _ in range(2):
            metrics = self.round(learners, library, optimizer)
        for item in metrics:
            self.assertTrue(all(math.isfinite(v) for v in item.values()))
            self.assertGreater(item['shared_gradient/wheel_policy'], 0)
            self.assertGreater(item['shared_gradient/local_option_value'], 0)
            self.assertGreater(item['selection_events'], 0)
            self.assertEqual(sum(item[f'option_samples/{i}'] for i in range(6)), item['decision_samples'])
        saved = learners[0].snapshot()
        restored = self.normalized_learner(library)
        restored.restore(saved)
        self.assertEqual(restored.normalizer.state_dict(), learners[0].normalizer.state_dict())
        for name in ('actor', 'team_critic', 'action_critic', 'option_critic'):
            for key, expected in getattr(learners[0].trainer, name).state_dict().items():
                torch.testing.assert_close(getattr(restored.trainer, name).state_dict()[key], expected, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            restored.normalizer.load_state_dict({**saved['value_normalizer'], 'scale': 10000.0})

    def test_popart_export_loads_with_existing_playback(self):
        library = NET.SharedOptionLibrary(self.trainer().actor)
        learner = self.normalized_learner(library)
        self.round([learner], library, torch.optim.Adam(library.parameters(), lr=3e-4))
        learner.normalizer.update(torch.linspace(-100, 200, 31))
        path = Path(self.temp.name) / 'export.pt'
        learner.export_actor(path, 'XOR')
        checkpoint = torch.load(path, weights_only=False)
        self.assertFalse(any('popart_' in key for key in checkpoint['actor']))
        loaded = BASE.NETWORKS.LearnedOptionActor.from_checkpoint(checkpoint, 'cpu')
        obs = torch.randn(3, 4, 24)
        state = tuple(torch.randn_like(s) for s in loaded.initial_state(3, 'cpu'))
        for index in range(6):
            torch.testing.assert_close(loaded.forward_sequence(obs, state)[index],
                                       learner.trainer.actor.forward_sequence(obs, state)[index], atol=2e-5, rtol=2e-4)

    def test_frozen_recurrent_library_with_popart(self):
        library = NET.SharedOptionLibrary(self.trainer().actor).freeze()
        learner = self.normalized_learner(library, frozen=True)
        before = copy.deepcopy(learner.library.state_dict())
        self.round([learner], library, None)
        for key, value in before.items():
            torch.testing.assert_close(learner.library.state_dict()[key], value, rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in learner.library.parameters()))
        self.assertEqual(learner.normalizer.updates, 1)

    def test_gradient_cosines_handle_opposition_and_absence(self):
        result = NET.gradient_alignment([
            {'x': torch.tensor([1.0, 0.0]), 'y': None},
            {'x': torch.tensor([-1.0, 0.0]), 'y': None},
            {'x': None, 'y': None},
        ])
        self.assertEqual(result['cosine/0/1'], -1.0)
        self.assertEqual(result['norm/2'], 0)
        self.assertNotIn('cosine/0/2', result)

    def test_recurrent_campaign_configs_and_transfer_contract(self):
        config_path = legacy.ROOT / 'configs/OC3_recurrent_cyclamen.yaml'
        for args_list, count in (([], 5), (['--exclude', 'DirGate'], 4),
                                 (['--missions', 'Foraging', 'XOR'], 2)):
            config, specs, manifest, fingerprint, _, _ = resolve(config_path, parser().parse_args(args_list))
            self.assertEqual(len(specs), count)
            self.assertTrue(all(not s['trainer']['reactive_intra_options'] for s in specs))
            self.assertTrue(all(s['learning']['value_normalization'] == 'popart' for s in specs))
            self.assertEqual(manifest['num_envs'], 2)
            self.assertEqual(config['rollout_steps'] * manifest['num_envs'] * 20, 20000)
        data = {'schema': 1, 'kind': 'oc3_library', 'observation_contract': NET.OBSERVATION_CONTRACT,
                'training_missions': ['XOR'], 'library_architecture': 'recurrent'}
        validate_transfer(data, ['DirGate'], NET.OBSERVATION_CONTRACT, 'recurrent')
        with self.assertRaisesRegex(ValueError, 'architecture'):
            validate_transfer(data, ['DirGate'], NET.OBSERVATION_CONTRACT, 'reactive')
        # Use absolute base paths in temporary configs; only the ablation changes.
        source = yaml.safe_load(config_path.read_text())
        source['oc3']['missions'] = {k: str(config_path.parent / v) for k, v in source['oc3']['missions'].items()}
        source['oc3']['learning']['value_normalization'] = 'none'
        path = Path(self.temp.name) / 'ablation.yaml'
        path.write_text(yaml.safe_dump(source))
        changed = resolve(path, parser().parse_args(['--missions', 'Foraging', 'XOR']))
        self.assertNotEqual(fingerprint, changed[3])
        source['oc3']['learning']['popart_min_scale'] = 0
        path.write_text(yaml.safe_dump(source))
        with self.assertRaisesRegex(ValueError, 'PopArt'):
            resolve(path, parser().parse_args([]))


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
