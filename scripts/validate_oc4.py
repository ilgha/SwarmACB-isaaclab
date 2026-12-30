#!/usr/bin/env python3
"""CPU checks for OC4 cycle boundaries, option isolation, transfer and inference."""

from pathlib import Path
import tempfile
import unittest

import torch

from _oc3_config import resolve
from train_oc3 import parser, validate_transfer
from validate_oc3_recurrent import BASE, NET, MULTI, LEARNING


class OC4Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        directory = tempfile.TemporaryDirectory(prefix="oc4_test_")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.created = 0

    def learner(self, state=None, frozen=False, fixed=0, ppo=False):
        self.created += 1
        cfg = BASE.TRAINING.LearnedOptionCriticConfig(
            num_options=6, hidden_dim=32, option_hidden_dim=32,
            num_layers=1, option_num_layers=1, memory_size=16, option_memory_size=16,
            critic_hidden_dim=32, critic_num_heads=4, decision_period=1,
            horizon=6, sequence_length=4, mini_batch_size=32, num_epochs=1,
            option_epsilon_schedule="linear", total_timesteps=96, fused_optimizer=False,
            matmul_precision="highest", target_kl=0, log_dir=str(self.root / str(self.created)),
        )
        if ppo:
            cfg.enable_ppo_selector()
        trainer = BASE.TRAINING.LearnedOptionCriticTrainer(
            BASE.AutoResetEnv(2), cfg, private_manager=True, fixed_option_steps=fixed,
        )
        self.addCleanup(trainer.writer.close)
        if state is None:
            state = NET.SharedOptionLibrary(trainer.actor).state_dict()
        return MULTI.MissionLearner(trainer, state, frozen, LEARNING, {
            "warmup_rounds": 1, "joint_rounds": 1, "archive_rounds": 2, "fixed_option_steps": fixed,
        })

    def run_round(self, learner, optimizer=None):
        rollout = learner.collect(6, learner.version)
        self.assertEqual(bool(rollout["metrics"]["library_frozen"]), optimizer is None)
        learner.start_epoch()
        for _ in range(rollout["batches"]):
            packet = learner.gradients(learner.version)
            if optimizer is None:
                self.assertTrue(all(g is None for g in packet["gradients"].values()))
            else:
                optimizer.step()
            learner.commit(True, learner.library.state_dict() if optimizer else None, learner.version + 1)
        return learner.finish()

    def test_manager_cannot_modify_motors_or_masks(self):
        first = self.learner()
        second = self.learner(first.library.state_dict())
        obs = torch.randn(3, 5, 24)
        a = first.trainer.actor.forward_sequence(obs)
        b = second.trainer.actor.forward_sequence(obs)
        for i in (3, 4, 5):
            torch.testing.assert_close(a[i], b[i], rtol=0, atol=0)
        self.assertFalse(torch.equal(a[1], b[1]))
        self.assertFalse(torch.equal(a[2], b[2]))
        (a[1].sum() + a[2].sum()).backward()
        self.assertTrue(all(p.grad is None for p in first.library.parameters()))
        self.assertTrue(any(p.grad is not None for p in first.private_parameters))

    def test_reset_after_joint_and_resume(self):
        learner = self.learner()
        trainer = learner.trainer
        optimizer = torch.optim.Adam(learner.library.parameters(), lr=3e-4)
        original = MULTI.cpu_tree(learner.library.state_dict())
        first = self.run_round(learner)
        torch.testing.assert_close(original, learner.library.state_dict(), rtol=0, atol=0)
        second = self.run_round(learner, optimizer)
        self.assertGreater(second["shared_gradient/wheel_policy"], 0)
        self.assertEqual(second["shared_gradient/termination"], 0)
        self.assertEqual(second["shared_gradient/local_option_value"], 0)
        joint = MULTI.cpu_tree(learner.library.state_dict())
        self.assertTrue(any(not torch.equal(joint[k], v) for k, v in original.items()))
        saved = learner.snapshot()
        restored = self.learner(joint)
        restored.restore(saved)
        for candidate in (learner, restored):
            t = candidate.trainer
            old = (t.actor.manager_lstm, t.option_critic, candidate.normalizer, t.actor_optimizer)
            third = self.run_round(candidate)
            self.assertEqual((third["cycle"], third["warmup"]), (2, 1))
            self.assertEqual(third["rollout_epsilon"], first["rollout_epsilon"])
            self.assertEqual(t.global_step, 72)
            for before, after in zip(old, (t.actor.manager_lstm, t.option_critic, candidate.normalizer, t.actor_optimizer)):
                self.assertIsNot(before, after)
            torch.testing.assert_close(joint, candidate.library.state_dict(), rtol=0, atol=0)
        self.run_round(learner, optimizer)
        self.assertFalse(torch.equal(original["log_std"], trainer.actor.log_std))

    def test_transfer_never_resets_and_export_roundtrip(self):
        learner = self.learner(frozen=True)
        initial = MULTI.cpu_tree(learner.library.state_dict())
        actor = learner.trainer.actor
        original_manager = MULTI.cpu_tree(learner.controller.private_state_dict())
        for _ in range(3):
            self.run_round(learner)
        self.assertIs(actor, learner.trainer.actor)
        torch.testing.assert_close(initial, learner.library.state_dict(), rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(original_manager[k], v)
                            for k, v in learner.controller.private_state_dict().items()))
        self.roundtrip(learner, "transfer")

    def roundtrip(self, learner, stage):
        path = self.root / "export.pt"
        learner.export_actor(path, "Homing")
        data = torch.load(path, map_location="cpu", weights_only=False)
        self.assertEqual(data["oc4_stage"], stage)
        actor = BASE.NETWORKS.LearnedOptionActor.from_checkpoint(data, "cpu")
        self.assertEqual(data["learned_option_critic_version"], 8 if learner.trainer.actor.ppo_selector else 7)
        self.assertEqual(actor.ppo_selector, learner.trainer.actor.ppo_selector)
        obs = torch.randn(3, 7, 24)
        torch.testing.assert_close(actor.forward_sequence(obs), learner.trainer.actor.forward_sequence(obs),
                                   atol=1e-5, rtol=1e-5)

    def test_ppo_clips_only_real_decisions(self):
        learner = self.learner(ppo=True, fixed=3)
        trainer = learner.trainer
        learner.collect(6, 0)
        b = trainer.buffer
        decisions = b.option_masks[:b.ptr].bool()
        raw = (b.returns[:b.ptr].unsqueeze(-1) - b.option_baselines[:b.ptr])[decisions]
        torch.testing.assert_close(b.option_advantages[:b.ptr][decisions], trainer._normalize(raw))
        self.assertFalse(b.option_advantages[:b.ptr][~decisions].any())
        learner.start_epoch()
        batch = next(learner.batches)
        mask = batch["option_masks"].bool() & batch["loss_mask"].bool()
        self.assertTrue(mask.any() and (~mask).any())
        self.assertLess(trainer._compute_sequence_losses(
            batch, 0.2, trainer.reference_actor,
        )["behavior_option_logp_error"].item(), 1e-5)
        # Set the importance ratio to 2 on positive advantages, then to
        # 0.5 on negative ones. Padding and holds must not affect the mean.
        original_logp = batch["old_option_log_probs"]
        for ratio, advantage, expected in ((2., 1., -1.2), (0.5, -1., 0.8)):
            batch["old_option_log_probs"] = original_logp - torch.tensor(ratio).log()
            batch["option_advantages"].fill_(1000.)
            batch["option_advantages"][mask] = advantage
            loss = trainer._compute_sequence_losses(batch, 0.2, trainer.reference_actor)
            self.assertAlmostEqual(loss["selector_loss"].item(), expected, places=5)
        batch["option_masks"].zero_()
        loss = trainer._compute_sequence_losses(batch, 0.2, trainer.reference_actor)
        for name in ("selector_loss", "option_entropy", "option_approx_kl"):
            self.assertEqual(loss[name].item(), 0.)

    def test_frozen_wheels_do_not_disable_selector_kl_guard(self):
        learner = self.learner(ppo=True, frozen=True)
        learner.trainer.cfg.target_kl = 0.01
        learner.collect(6, 0)
        learner.start_epoch()
        self.assertFalse(learner.gradients(0)["stop_actor"])
        learner.commit(True, None, 1)
        # Replay the same rollout after a deliberately large manager update.
        with torch.no_grad():
            learner.trainer.actor.selector_heads[0].bias.add_(10.)
        learner.start_epoch()
        self.assertTrue(learner.gradients(1)["stop_actor"])
        self.assertEqual(learner.totals["action_approx_kl"], 0.)
        learner.commit(False, None, 1)
        self.assertEqual(learner.finish()["actor_updates"], 1)

    def test_ppo_transfer_frozen_and_joint_reset(self):
        source = self.learner()
        original = MULTI.cpu_tree(source.library.state_dict())
        frozen = self.learner(original, frozen=True, ppo=True)
        actor = frozen.trainer.actor
        self.assertFalse(len(actor.option_value_heads))
        logits = torch.randn(4, 6)
        torch.testing.assert_close(actor.option_dist(logits).probs, logits.softmax(-1))
        before = MULTI.cpu_tree(actor.selector_heads.state_dict())
        metrics = self.run_round(frozen)
        self.assertNotIn("local_option_value_loss", metrics)
        self.assertTrue(any(not torch.equal(p, before[k]) for k, p in actor.selector_heads.state_dict().items()))
        torch.testing.assert_close(original, frozen.library.state_dict(), rtol=0, atol=0)
        self.roundtrip(frozen, "transfer")
        learner = self.learner(ppo=True)
        manager = learner.trainer.actor.selector_heads
        self.run_round(learner)
        joint = self.run_round(learner, torch.optim.Adam(learner.library.parameters(), lr=3e-4))
        self.assertEqual(joint["shared_gradient/selector"], 0.)
        self.assertGreater(joint["shared_gradient/wheel_policy"], 0.)
        self.run_round(learner)
        self.assertIsNot(learner.trainer.actor.selector_heads, manager)
        self.roundtrip(learner, "meta_training")

    def test_fixed_clock_and_replay(self):
        learner = self.learner(fixed=3)
        actor = learner.trainer.actor
        obs = torch.randn(2, 7, 24)
        sequence = actor.forward_sequence(obs)
        expected = torch.tensor([1., 0., 0., 1., 0., 0., 1.])
        torch.testing.assert_close(sequence[2][0, :, 0].sigmoid(), expected)
        state = None
        for index, frame in enumerate(obs.unbind(1)):
            outputs = actor.step(frame, state)
            torch.testing.assert_close(outputs[2], sequence[2][:, index])
            state = outputs[-1]
        torch.testing.assert_close(state, sequence[-1])
        self.run_round(learner)
        self.run_round(learner, torch.optim.Adam(learner.library.parameters(), lr=3e-4))
        self.roundtrip(learner, "meta_training")

    def test_protocol(self):
        def campaign(*cli):
            args = parser(oc4=True).parse_args(cli)
            return resolve(args.config, args)
        _, specs, manifest, fingerprint, *_ = campaign("--exclude", "Homing")
        names = [s["name"] for s in specs]
        self.assertEqual(len(names), 4)
        self.assertNotIn("Homing", names)
        self.assertEqual(manifest["meta"]["warmup_rounds"], 200)
        _, ppo_specs, _, ppo_id, ppo_dir, _ = campaign("--exclude", "Homing", "--option-selector", "ppo")
        self.assertNotEqual(fingerprint, ppo_id)
        self.assertIn("_ppo_", ppo_dir.name)
        self.assertNotIn("ppo_selector", specs[0]["trainer"])
        for spec in ppo_specs:
            self.assertTrue(spec["trainer"]["ppo_selector"])
            self.assertEqual(spec["trainer"]["selector_coef"], 1.)
            self.assertEqual(spec["trainer"]["local_option_value_coef"], 0.)
            self.assertEqual(spec["trainer"]["option_epsilon_start"], 0.)
            self.assertEqual(spec["trainer"]["option_epsilon_final"], 0.)
        self.assertNotEqual(fingerprint, campaign("--exclude", "Homing", "--fixed-option-steps", "10")[3])
        for flags in (("--missions", "XOR"), ("--steps-per-mission", "40000"),
                      ("--warmup-rounds", "0"), ("--fixed-option-steps", "-1")):
            with self.assertRaises(ValueError):
                campaign(*flags)
        data = {"schema": 1, "kind": "oc4_library", "training_missions": names,
                "observation_contract": NET.OBSERVATION_CONTRACT}
        validate_transfer(data, ["Homing"], NET.OBSERVATION_CONTRACT, family="oc4")
        with self.assertRaisesRegex(ValueError, "already used"):
            validate_transfer(data, ["XOR"], NET.OBSERVATION_CONTRACT, family="oc4")
        with self.assertRaises(ValueError):
            validate_transfer(data, ["Homing"], NET.OBSERVATION_CONTRACT)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
