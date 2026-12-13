import itertools
import io
import json
import os
import copy
import sys
import tempfile
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import torch
from torch import nn

import train
import after_target
import supervise
from structured_policy import FORMAT as STRUCTURED_FORMAT
from structured_policy import StructuredPolicy, _dense_aggregate, _dense_lookup


class PolicyTests(unittest.TestCase):
    @staticmethod
    def structured_example():
        return {
            "observation": {
                "global": [0.1, 0.2, 0, 0, 1, 1, 0.3],
                "phase": "development",
                "players": [
                    {"features": [0.1, 0.5, 0.2, 0.0, 0]},
                    {"features": [0.2, 0.4, 0.3, 0.1, 0]},
                ],
                "hand": [[1, 2], [3, 0]],
                "animals": [
                    {"owner": 0, "features": [0.2] * 12, "traits": [1, 3]},
                    {"owner": 1, "features": [0.4] * 12, "traits": [4]},
                ],
                "pairs": [[0, 1, 7]],
            },
            "actions": [
                {"kind_id": 0, "trait_id": 2, "card_index": 0, "amount": 0,
                 "property": 0, "first_animal": 0, "second_animal": -1,
                 "features": [0.0] * train.FEATURES},
                {"kind_id": 4, "trait_id": 0, "card_index": -1, "amount": 0.2,
                 "property": 0, "first_animal": 1, "second_animal": -1,
                 "features": [1.0] * train.FEATURES},
            ],
        }

    def test_structured_policy_masks_padding_and_trains_value_head(self):
        torch.manual_seed(11)
        model = StructuredPolicy()
        first = self.structured_example()
        second = self.structured_example()
        second["actions"] = second["actions"][:1]
        logits, mask, state = model.score_batch([first, second], "cpu")
        self.assertEqual(tuple(logits.shape), (2, 2))
        self.assertEqual(mask.tolist(), [[True, True], [True, False]])
        self.assertTrue(torch.isneginf(logits[1, 1]))
        value = model.value_head(state).sum()
        value.backward()
        self.assertTrue(all(parameter.grad is None or torch.isfinite(parameter.grad).all()
                            for parameter in model.parameters()))

    def test_structured_policy_is_equivariant_to_animal_order(self):
        torch.manual_seed(12)
        model = StructuredPolicy().eval()
        example = self.structured_example()
        permuted = self.structured_example()
        permuted["observation"]["animals"].reverse()
        permuted["observation"]["pairs"] = [[1, 0, 7]]
        permuted["actions"][0]["first_animal"] = 1
        permuted["actions"][1]["first_animal"] = 0
        with torch.inference_mode():
            original = model.score_observation(example["observation"], example["actions"])
            reordered = model.score_observation(permuted["observation"], permuted["actions"])
        torch.testing.assert_close(original, reordered, atol=1e-6, rtol=1e-6)

    def test_structured_policy_rejects_invalid_action_references(self):
        example = self.structured_example()
        example["actions"][0]["first_animal"] = 99
        with self.assertRaisesRegex(ValueError, "first_animal"):
            StructuredPolicy().score_observation(example["observation"], example["actions"])

    def test_dense_graph_operations_preserve_duplicate_index_gradients(self):
        torch.manual_seed(15)
        indices = torch.tensor([[1, 1, 2, 0], [0, 0, 1, 1]])
        source = torch.randn(2, 3, 5)
        first = source.clone().requires_grad_()
        second = source.clone().requires_grad_()
        expected = first.gather(1, indices.unsqueeze(-1).expand(-1, -1, 5))
        actual = _dense_lookup(second, indices)
        weights = torch.randn_like(actual)
        (expected * weights).sum().backward()
        (actual * weights).sum().backward()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(first.grad, second.grad)
        messages = torch.randn(2, 4, 5)
        expected_sum = torch.zeros(2, 3, 5).scatter_add(
            1, indices.unsqueeze(-1).expand(-1, -1, 5), messages
        )
        torch.testing.assert_close(_dense_aggregate(messages, indices, 3), expected_sum)

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML test not requested")
    def test_directml_update_matches_cpu(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count()) if
                   torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        torch.manual_seed(16)
        cpu = StructuredPolicy()
        gpu = StructuredPolicy().to(device)
        checkpoint_path = os.environ.get("EVOLUTION_TEST_CHECKPOINT")
        checkpoint = train.load_checkpoint(cpu, checkpoint_path) if checkpoint_path else None
        gpu.load_state_dict(cpu.state_dict())
        first = self.structured_example()
        second = self.structured_example()
        second["actions"] = second["actions"][:1]
        second["observation"]["pairs"] = []
        pending = [(first, 1, 1.0, 0), (second, 0, -1.0, -1)]
        cpu_optimizer = torch.optim.Adam(cpu.parameters(), lr=0.0007)
        gpu_optimizer = torch.optim.Adam(gpu.parameters(), lr=0.0007)
        if checkpoint:
            cpu_optimizer.load_state_dict(copy.deepcopy(checkpoint["optimizer_state"]))
            gpu_optimizer.load_state_dict(copy.deepcopy(checkpoint["optimizer_state"]))
        inference = train.BatchedStructuredInference(gpu, device, 1)
        try:
            inference(first)
        finally:
            inference.close()
        gpu_loss = train.update(gpu, gpu_optimizer, pending, device, 0.3)
        cpu_loss = train.update(cpu, cpu_optimizer, pending, "cpu", 0.3)
        self.assertAlmostEqual(cpu_loss, gpu_loss, places=3)
        for (name, left), (_, right) in zip(cpu.named_parameters(), gpu.named_parameters()):
            if left.grad is not None:
                torch.testing.assert_close(left.grad, right.grad.cpu(), rtol=0.02, atol=0.001,
                                           msg=lambda message: f"{name} gradient: {message}")
            # The common logit bias has mathematically zero gradient; Adam amplifies rounding.
            tolerance = 0.0008 if name == "action_head.2.bias" else 0.0002
            torch.testing.assert_close(left, right.detach().cpu(), rtol=0.005, atol=tolerance,
                                       msg=lambda message: f"{name}: {message}")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "optimizer.pt"
            torch.save(train.optimizer_state_for_checkpoint(gpu_optimizer), path)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            for entry in saved["state"].values():
                for value in entry.values():
                    if torch.is_tensor(value):
                        self.assertEqual(value.device.type, "cpu")
                        self.assertTrue(torch.isfinite(value).all())

    def test_structured_checkpoint_round_trips_and_rejects_mlp(self):
        torch.manual_seed(13)
        source = StructuredPolicy()
        example = self.structured_example()
        expected = source.score_observation(example["observation"], example["actions"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "structured.pt"
            torch.save({"format": STRUCTURED_FORMAT, "state_dict": source.state_dict()}, path)
            restored = StructuredPolicy()
            train.load_checkpoint(restored, path)
            actual = restored.score_observation(example["observation"], example["actions"])
            with self.assertRaisesRegex(ValueError, "incompatible checkpoint"):
                train.load_checkpoint(train.Policy(), path)
        torch.testing.assert_close(expected, actual)

    def test_batched_structured_inference_matches_individual_calls(self):
        torch.manual_seed(14)
        model = StructuredPolicy().eval()
        examples = [self.structured_example(), self.structured_example()]
        examples[1]["actions"].pop()
        inference = train.BatchedStructuredInference(model, "cpu", 2)
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(inference, examples))
            for example, actual in zip(examples, results):
                expected = model.score_observation(
                    example["observation"], example["actions"]
                )
                torch.testing.assert_close(actual, expected)
        finally:
            inference.close()

    def test_v1_migration_preserves_logits(self):
        torch.manual_seed(7)
        old = nn.Sequential(nn.Linear(177, 64), nn.Tanh(), nn.Linear(64, 1))
        checkpoint = {
            "format": "evolution-actions-v1",
            "features": 177,
            "state_dict": {f"net.{key}": value for key, value in old.state_dict().items()},
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.pt"
            torch.save(checkpoint, path)
            new = train.Policy()
            train.load_checkpoint(new, path)
        old_input = torch.randn(4, 177)
        new_input = torch.cat((old_input, torch.randn(4, train.FEATURES - 177)), dim=1)
        torch.testing.assert_close(old(old_input).squeeze(-1), new(new_input))

    def test_v2_migration_preserves_logits(self):
        torch.manual_seed(8)
        old = nn.Sequential(nn.Linear(180, 64), nn.Tanh(), nn.Linear(64, 1))
        checkpoint = {
            "format": "evolution-actions-v2",
            "features": 180,
            "state_dict": {f"net.{key}": value for key, value in old.state_dict().items()},
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.pt"
            torch.save(checkpoint, path)
            new = train.Policy()
            train.load_checkpoint(new, path)
        old_input = torch.randn(4, 180)
        new_input = torch.cat((old_input, torch.randn(4, train.FEATURES - 180)), dim=1)
        torch.testing.assert_close(old(old_input).squeeze(-1), new(new_input))

    def test_parallel_inference_matches_individual_calls(self):
        model = train.Policy()
        inputs = [torch.randn(3, train.FEATURES), torch.randn(5, train.FEATURES)]
        inference = train.BatchedInference(model, "cpu", 2)
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(inference, inputs))
            for candidates, actual in zip(inputs, results):
                torch.testing.assert_close(actual, model(candidates))
        finally:
            inference.close()

    def test_v3_checkpoint_without_feature_metadata_can_resume(self):
        source = train.Policy()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old-v3.pt"
            torch.save({"format": train.FORMAT, "state_dict": source.state_dict()}, path)
            restored = train.Policy()
            train.load_checkpoint(restored, path)
        candidates = torch.randn(4, train.FEATURES)
        torch.testing.assert_close(source(candidates), restored(candidates))

    def test_supervised_update_respects_variable_action_counts(self):
        model = train.Policy()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        pending = [
            ([[0.0] * train.FEATURES, [1.0] * train.FEATURES], 0, 1.0, 1),
            ([[0.5] * train.FEATURES], 0, -1.0, -1),
        ]
        loss = train.update(model, optimizer, pending, "cpu", 2.0)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertTrue(all(torch.isfinite(parameter).all() for parameter in model.parameters()))

    def test_teacher_update_increases_preferred_action_probability(self):
        torch.manual_seed(9)
        model = train.Policy()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        candidates = [[0.0] * train.FEATURES, [1.0] * train.FEATURES]
        inputs = torch.tensor(candidates)
        before = model(inputs).softmax(dim=0)[1].item()
        for _ in range(5):
            train.update(model, optimizer, [(candidates, 0, 0.0, 1)], "cpu", 2.0)
        after = model(inputs).softmax(dim=0)[1].item()
        self.assertGreater(after, before)

    def test_value_baseline_learns_from_outcomes(self):
        torch.manual_seed(10)
        model = train.Policy()
        critic = train.Value()
        optimizer = torch.optim.Adam(itertools.chain(model.parameters(), critic.parameters()), lr=0.001)
        state = [[0.0] * train.FEATURES]
        before = critic(torch.tensor(state)).item()
        for _ in range(5):
            train.update(model, optimizer, [(state, 0, 1.0, -1)], "cpu", 0.0, critic=critic)
        self.assertGreater(critic(torch.tensor(state)).item(), before)

    def test_round_returns_credit_only_future_rounds(self):
        state = [[0.0] * train.FEATURES]
        trajectory = [(state, 0, 0, -1), (state, 0, 1, -1),
                      (state, 0, 0, -1), (state, 0, 1, -1)]
        results = train.round_returns(trajectory, [(2, [10, 0], [True, False]),
                                                   (4, [0, 5], [False, True])], [1.0, -1.0], 0.4)
        self.assertAlmostEqual(results[0][4], 1.0)
        self.assertAlmostEqual(results[1][4], -1.0)
        self.assertAlmostEqual(results[2][4], 0.8)
        self.assertAlmostEqual(results[3][4], -0.8)

    def test_round_rewards_are_bounded_and_require_events(self):
        state = [[0.0] * train.FEATURES]
        trajectory = [(state, 0, 0, -1), (state, 0, 1, -1)]
        events = [(2, [10, 0], [True, False])] * 100
        results = train.round_returns(trajectory, events, [1.0, -1.0], 0.4)
        self.assertAlmostEqual(results[0][4], 1.4)
        self.assertAlmostEqual(results[1][4], -1.4)
        with self.assertRaises(ValueError):
            train.round_returns(trajectory, [], [1.0, -1.0], 0.4)

    def test_round_win_bonus_handles_losses_ties_and_tiebreaks(self):
        state = [[0.0] * train.FEATURES]
        trajectory = [(state, 0, 0, -1), (state, 0, 1, -1),
                      (state, 0, 0, -1), (state, 0, 1, -1)]
        events = [(2, [4, 4], [True, False]), (4, [2, 2], [True, True]),
                  (4, [1, 3], [False, True])]
        results = train.round_returns(trajectory, events, [1.0, -1.0], 0.0, 0.3)
        self.assertAlmostEqual(results[0][4], 1.1)
        self.assertAlmostEqual(results[1][4], -0.9)
        self.assertAlmostEqual(results[2][4], 1.0)
        self.assertAlmostEqual(results[3][4], -0.9)

    def test_round_returns_support_three_and_four_players(self):
        state = [[0.0] * train.FEATURES]
        for player_count in (3, 4):
            trajectory = [(state, 0, player, -1) for player in range(player_count)]
            winners = [True] + [False] * (player_count - 1)
            events = [(player_count, list(range(1, player_count + 1)), winners)]
            terminal = [1.0] + [-1.0] * (player_count - 1)
            results = train.round_returns(trajectory, events, terminal, 0.0, 0.1)
            self.assertEqual(len(results), player_count)
            self.assertAlmostEqual(results[0][4], 1.1)
            self.assertTrue(all(results[player][4] == terminal[player]
                                for player in range(1, player_count)))

    def test_terminal_rewards_match_player_count(self):
        for player_count in (2, 3, 4):
            with self.subTest(player_count=player_count):
                winners = [True] + [False] * (player_count - 1)
                self.assertEqual(train.winner_rewards(winners), [1.0] + [-1.0] * (player_count - 1))
                self.assertEqual(train.winner_rewards([True] * player_count), [0.0] * player_count)
        with self.assertRaises(ValueError):
            train.winner_rewards([])
        with self.assertRaises(ValueError):
            train.winner_rewards([False, False, False])

    def test_baseline_only_uses_both_seats(self):
        with mock.patch.object(train, "collect_games", return_value=[([], [1.0, -1.0], {})]):
            results = list(train.collect_batch(train.Policy(), 4, 4, 0, False, Path("."), False, True))
        self.assertEqual(sorted(result[3] for result in results), [0, 0, 1, 1])

    def test_fixed_opponent_actions_are_not_learned(self):
        options = [{"features": [0.0] * train.FEATURES, "kind": "animal"},
                   {"features": [1.0] * train.FEATURES, "kind": "trait"}]
        messages = [{"type": "decision", "player": player, "phase": "development", "actions": options}
                    for player in (0, 1)]
        messages.append({"type": "result", "winners": [True, False]})
        class FakeProcess:
            def __init__(self):
                self.stdout = io.StringIO("".join(json.dumps(message) + "\n" for message in messages))
                self.stdin = io.StringIO()
            def wait(self):
                return 0
            def poll(self):
                return 0
        class FixedPolicy:
            def __init__(self, logits):
                self.logits = torch.tensor(logits, dtype=torch.float32)
            def __call__(self, candidates):
                return self.logits
        for seat in (0, 1):
            with self.subTest(seat=seat), mock.patch.object(train.subprocess, "Popen", return_value=FakeProcess()):
                result = list(train.games(FixedPolicy([100, -100]), 1, -1, Path("."), True,
                                          opponent_policy=FixedPolicy([-100, 100]), learner=seat))
            trajectory, rewards, _ = result[0]
            self.assertEqual([(entry[1], entry[2]) for entry in trajectory], [(0, seat)])
            self.assertEqual(rewards, [1.0, -1.0])

    def test_simulator_failure_reports_stderr_and_game_context(self):
        launch = train.subprocess.Popen

        def fail(_command, **kwargs):
            return launch([sys.executable, "-c",
                           "import sys; print('simulator: game did not finish', file=sys.stderr); sys.exit(1)"],
                          **kwargs)

        with mock.patch.object(train.subprocess, "Popen", side_effect=fail):
            with self.assertRaisesRegex(
                    RuntimeError, r"exited 1 after 0/4 games.*3 players.*simulator: game did not finish"):
                list(train.games(None, 4, 1, Path("."), True, player_count=3))

    def test_league_mixes_opponents_and_seats(self):
        snapshots = [object(), object()]
        with mock.patch.object(train, "collect_games", side_effect=lambda *args: [([], [1.0, -1.0], Counter())]) as collect:
            results = list(train.collect_batch(train.Policy(), 8, 8, 0, False, Path("."), False,
                                               league=snapshots))
        counts = sum((result[2] for result in results), Counter())
        self.assertEqual(counts["opponent:baseline"], 2)
        self.assertEqual(counts["opponent:self"], 2)
        self.assertEqual(counts["opponent:snapshot"], 4)
        self.assertEqual((counts["learner:0"], counts["learner:1"]), (2, 2))
        self.assertEqual({call.args[7] for call in collect.call_args_list if call.args[7]}, set(snapshots))

    def test_league_keeps_old_and_recent_snapshots(self):
        paths = list(range(100))
        selected = train.select_league_paths(paths)
        self.assertEqual(len(selected), 8)
        self.assertEqual((selected[0], selected[-1]), (0, 99))
        self.assertEqual(len(set(selected)), 8)

    def test_transition_requires_confirmed_checkpoint_and_selects_history(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            log = root / "training.log"
            log.write_text("epoch 1: 90 wins\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                after_target.confirmed_target(log)
            paths = [root / f"model-epoch-{number:03d}.pt" for number in range(1, 13)]
            for path in paths:
                path.touch()
            for encoding in ("utf-8", "utf-16"):
                log.write_text(f"target achieved: {paths[9]}\n", encoding=encoding)
                target = after_target.confirmed_target(log)
                self.assertEqual(target, paths[9])
            self.assertEqual(after_target.previous_snapshots(target), [paths[0], paths[3], paths[6], paths[9]])

    def test_transition_starts_league_only_after_confirmed_target(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint = root / "model-epoch-001.pt"
            checkpoint.touch()
            log = root / "training.log"
            args = ["after_target.py", "--process-id", "123", "--training-log", str(log),
                    "--simulator-dir", str(root), "--output", str(root / "league.pt")]
            log.write_text("epoch 1: 90 wins\n", encoding="utf-8")
            with mock.patch("sys.argv", args), mock.patch.object(after_target.subprocess, "run") as run:
                with self.assertRaises(RuntimeError):
                    after_target.main()
                self.assertEqual(run.call_count, 1)
            log.write_text(f"target achieved: {checkpoint}\n", encoding="utf-16")
            with mock.patch("sys.argv", args), mock.patch.object(after_target.subprocess, "run") as run:
                with self.assertRaises(RuntimeError):
                    after_target.main()
                self.assertEqual(run.call_count, 2)
                command = run.call_args.args[0]
                self.assertIn("--league-snapshots", command)
                self.assertIn("--continuous", command)
                self.assertIn(str(checkpoint), command)
                self.assertIn("xpu", command)

    def test_training_waits_for_confirmed_target_and_saves_epochs(self):
        state = [[0.0] * train.FEATURES]
        batch = [([(state, 0, 0, -1, 1.0)], [1.0, -1.0], {}, -1)]
        counts = {}
        evaluations = [
            (0, 0, 2, counts),
            (2, 0, 0, counts), (1, 0, 1, counts),
            (2, 0, 0, counts), (2, 0, 0, counts),
        ]
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "policy.pt"
            args = ["train.py", "--simulator-dir", folder, "--output", str(output),
                    "--device", "cpu", "--games", "1", "--batch", "1",
                    "--evaluate", "2", "--until-win-rate", "1", "--confirmation-games", "2",
                    "--actor-critic"]
            with mock.patch("sys.argv", args), mock.patch.object(
                    train, "collect_batch", return_value=batch), mock.patch.object(
                    train, "evaluate", side_effect=evaluations) as evaluate:
                train.main()
            self.assertEqual(evaluate.call_count, 5)
            for number in (1, 2):
                checkpoint = torch.load(
                    Path(folder) / f"policy-epoch-{number:03d}.pt", weights_only=True
                )
                self.assertIn("optimizer_state", checkpoint)
                self.assertIn("value_state", checkpoint)
                self.assertEqual(checkpoint["features"], train.FEATURES)

    def test_fixed_target_used_for_training_screen_and_fresh_confirmation(self):
        state = [[0.] * train.FEATURES]
        batch = [([(state, 0, 0, -1, 1.)], [1., -1.], {}, -1)]
        results = [(0, 0, 2), (2, 0, 0), (3, 1, 0), (2, 0, 0), (4, 0, 0)]
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "opponent.pt"
            train.save_checkpoint({"format": train.FORMAT, "state_dict": train.Policy().state_dict()}, target)
            args = ["train.py", "--target-opponent", str(target), "--evaluate", "2",
                    "--confirmation-games", "4", "--until-win-rate", "0.9", "--device", "cpu",
                    "--simulator-dir", folder, "--games", "1", "--batch", "1",
                    "--output", str(Path(folder) / "candidate.pt")]
            with mock.patch("sys.argv", args), mock.patch.object(
                    train, "collect_batch", return_value=batch) as collect, mock.patch.object(
                    train, "evaluate", side_effect=AssertionError("heuristic used for target")), mock.patch.object(
                    train, "evaluate_opponent", side_effect=results) as duels:
                train.main()
            self.assertEqual([call.args[2] for call in duels.call_args_list], [2, 2, 4, 2, 4])
            self.assertEqual(collect.call_count, 2)
            opponent = duels.call_args.args[1]
            self.assertTrue(all(call.args[-1] is opponent for call in collect.call_args_list))
            self.assertTrue(all(call.args[1] is opponent for call in duels.call_args_list))

    def test_restart_resumes_last_complete_epoch_without_overwriting_history(self):
        state = [[0.0] * train.FEATURES]
        batch = [([(state, 0, 0, -1, 1.0)], [1.0, -1.0], {}, -1)]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "policy.pt"
            latest = root / "policy-epoch-009.pt"
            partial = root / "policy-epoch-010.pt"
            train.save_checkpoint({"format": train.FORMAT, "features": train.FEATURES,
                                   "state_dict": train.Policy().state_dict(), "batch_number": 17}, latest)
            partial.write_bytes(b"incomplete")
            args = ["train.py", "--simulator-dir", folder, "--output", str(output),
                    "--resume-run", "--continuous", "--device", "cpu", "--games", "1",
                    "--batch", "1", "--evaluate", "2"]
            with mock.patch("sys.argv", args), mock.patch.object(
                    train, "collect_batch", return_value=batch) as collect, mock.patch.object(
                    train, "evaluate", side_effect=[(0, 0, 2, {}), RuntimeError("stop after save")]):
                with self.assertRaisesRegex(RuntimeError, "stop after save"):
                    train.main()
            self.assertEqual(collect.call_args.args[3], 17)
            checkpoint = torch.load(root / "policy-epoch-011.pt", weights_only=True)
            self.assertEqual((checkpoint["epoch"], checkpoint["batch_number"]), (11, 18))
            self.assertEqual(partial.read_bytes(), b"incomplete")
            self.assertTrue(latest.exists())

    def test_checkpoint_is_not_published_when_save_fails(self):
        def truncated_write(_checkpoint, path):
            path.write_bytes(b"incomplete")
            raise OSError("disk full")

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "policy-epoch-001.pt"
            with mock.patch.object(train.torch, "save", side_effect=truncated_write):
                with self.assertRaisesRegex(OSError, "disk full"):
                    train.save_checkpoint({}, output)
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_supervisor_restarts_after_failures_and_stops_on_invalid_arguments(self):
        child = mock.MagicMock()
        child.__enter__.return_value.wait.side_effect = [1, 1, 2]
        log = io.BytesIO()
        command = ["trainer"]
        with mock.patch.object(supervise.subprocess, "Popen", return_value=child) as launch, \
                mock.patch.object(supervise.time, "sleep") as sleep:
            self.assertEqual(supervise.supervise(command, log), 2)
        self.assertEqual(launch.call_count, 3)
        self.assertEqual(sleep.call_args_list, [mock.call(15), mock.call(30)])
        self.assertIn(b"trainer exited (status 1)", log.getvalue())


if __name__ == "__main__":
    unittest.main()
