import copy
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import warnings
from collections import Counter

import torch

import train
from gpu_game import new_games
from gpu_legacy_features import GpuLegacyPolicy
from gpu_optimizer import GpuAdam
from gpu_observation import ObservationLimits
from gpu_policy_selection import PerGamePolicies, choose_action, policy_inputs
from gpu_rollout import Decision, decision_loss
from gpu_training import _update_row_limit, collect_target, evaluate_target, update_target
from structured_policy import StructuredPolicy
from test_gpu_match import small_final_game
from train import Policy, load_checkpoint


def small_games(players, count, device):
    if players != 2:
        raise ValueError("fixture requires two players")
    state, catalog = small_final_game()
    state["first_player"][:] = 0
    state["active_player"][:] = 0
    return ({key: torch.cat([value] * count, dim=0).to(device)
             for key, value in state.items()}, catalog.to(device))


class GpuTrainingTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_mixed_league_without_initial_checkpoint_uses_first_saved_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            target, output = root / "opponent.pt", root / "mixed.pt"
            torch.save({"format": train.FORMAT, "features": train.FEATURES,
                        "state_dict": Policy().state_dict()}, target)
            argv = ["train.py", "--output", str(output), "--architecture", "structured",
                    "--target-opponent", str(target), "--continuous", "--players", "2", "3", "4",
                    "--games", "64", "--batch", "64", "--evaluate", "12", "--device", "directml",
                    "--directml-device-name", os.environ["EVOLUTION_TEST_DIRECTML_NAME"]]
            opponents = []

            def collect(model, opponent, *args):
                if len(opponents) == 2:
                    raise StopIteration
                opponents.append(opponent)
                return [object()], None

            with mock.patch.object(sys, "argv", argv), \
                    mock.patch("gpu_training.collect_target", side_effect=collect), \
                    mock.patch("gpu_training.update_target", return_value=0.25), \
                    mock.patch("gpu_training.evaluate_target",
                               return_value=(4, 0, 8, Counter())):
                with self.assertRaises(StopIteration):
                    train.main()
            self.assertIsInstance(opponents[0], GpuLegacyPolicy)
            self.assertIsInstance(opponents[1], StructuredPolicy)
            self.assertTrue((root / "mixed-epoch-001.pt").exists())

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_mixed_gpu_league_rotates_modes_opponents_and_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, target, output = root / "initial.pt", root / "opponent.pt", root / "mixed.pt"
            torch.save({"format": train.STRUCTURED_FORMAT,
                        "state_dict": StructuredPolicy().state_dict()}, source)
            torch.save({"format": train.FORMAT, "features": train.FEATURES,
                        "state_dict": Policy().state_dict()}, target)
            argv = ["train.py", "--output", str(output), "--architecture", "structured",
                    "--resume", str(source), "--target-opponent", str(target),
                    "--continuous", "--players", "2", "3", "4",
                    "--games", "64", "--batch", "64", "--evaluate", "12", "--device", "directml",
                    "--directml-device-name", os.environ["EVOLUTION_TEST_DIRECTML_NAME"]]
            collected = []

            def collect(model, opponent, count, seats, device, round_weight, round_win_weight, players):
                if len(collected) == 6:
                    raise StopIteration
                collected.append((players, opponent, seats.cpu().tolist()))
                return [object()], None

            with mock.patch.object(sys, "argv", argv), \
                    mock.patch("gpu_training.collect_target", side_effect=collect), \
                    mock.patch("gpu_training.update_target", return_value=0.25), \
                    mock.patch("gpu_training.evaluate_target",
                               return_value=(4, 0, 8, Counter())) as evaluate:
                with self.assertRaises(StopIteration):
                    train.main()

            self.assertEqual([item[0] for item in collected], [2, 3, 4, 2, 3, 4])
            self.assertEqual([isinstance(item[1], GpuLegacyPolicy) for item in collected],
                             [True, False, True, False, True, False])
            for players, _, seats in collected:
                counts = Counter(seats)
                self.assertEqual(set(counts), set(range(players)))
                self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
            self.assertNotEqual(Counter(collected[1][2]), Counter(collected[4][2]))
            self.assertEqual([call.args[5] for call in evaluate.call_args_list],
                             [2, 3, 4, 2, 3, 4, 2, 3, 4])
            saved = torch.load(root / "mixed-epoch-006.pt", map_location="cpu", weights_only=True)
            self.assertEqual(saved["player_counts"], [2, 3, 4])
            self.assertEqual(saved["batch_number"], 6)
            self.assertIn(str(source.resolve()), saved["league_snapshots"])
            resumed = []

            def resume_collect(model, opponent, count, seats, device, round_weight,
                               round_win_weight, players):
                if resumed:
                    raise StopIteration
                resumed.append((players, opponent, seats.cpu().tolist()))
                return [object()], None

            resume_argv = argv.copy()
            position = resume_argv.index("--resume")
            del resume_argv[position:position + 2]
            resume_argv.append("--resume-run")
            with mock.patch.object(sys, "argv", resume_argv), \
                    mock.patch("gpu_training.collect_target", side_effect=resume_collect), \
                    mock.patch("gpu_training.update_target", return_value=0.25), \
                    mock.patch("gpu_training.evaluate_target",
                               return_value=(4, 0, 8, Counter())):
                with self.assertRaises(StopIteration):
                    train.main()
            self.assertEqual(resumed[0][0], 2)
            self.assertIsInstance(resumed[0][1], GpuLegacyPolicy)
            resumed_checkpoint = torch.load(root / "mixed-epoch-007.pt",
                                            map_location="cpu", weights_only=True)
            self.assertEqual(resumed_checkpoint["batch_number"], 7)
            self.assertEqual(resumed_checkpoint["player_counts"], [2, 3, 4])
            mismatch = argv.copy()
            position = mismatch.index("--players")
            mismatch[position + 1:position + 4] = ["2"]
            mismatch.append("--resume-run")
            with mock.patch.object(sys, "argv", mismatch):
                with self.assertRaisesRegex(ValueError, "checkpoint player counts"):
                    train.main()
            unbalanced = argv.copy()
            unbalanced[unbalanced.index("--evaluate") + 1] = "8"
            with mock.patch.object(sys, "argv", unbalanced):
                with self.assertRaises(SystemExit):
                    train.main()

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_one_gpu_model_updates_on_all_player_counts(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        model = StructuredPolicy().to(device)
        optimizer = GpuAdam(model.parameters())
        for players in (2, 3, 4):
            state, _ = new_games(players, 3, device)
            limits = ObservationLimits(1, 8, 1)
            with torch.no_grad():
                _, available, _, choice = choose_action(
                    state, model, "development", limits=limits)
            self.assertTrue(available.all().item())
            decision = Decision(state, "development", available, choice,
                                torch.ones(3, dtype=torch.float32, device=device), limits)
            loss = update_target(model, optimizer, [decision])
            self.assertTrue(torch.isfinite(torch.tensor(loss, device=device)).item())

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_league_snapshot_plays_and_stays_frozen_during_gpu_update(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        learner, opponent = StructuredPolicy().to(device), StructuredPolicy().eval().to(device)
        original = {key: value.detach().clone() for key, value in opponent.state_dict().items()}
        with mock.patch("gpu_training.new_games", side_effect=small_games):
            decisions, winners = collect_target(
                learner, opponent, 2, torch.tensor([0, 1], device=device),
                device, 0.4, 0.1)
            self.assertTrue(winners.any(dim=-1).all().item())
            self.assertTrue(decisions)
            loss = update_target(learner, GpuAdam(learner.parameters()), decisions)
        self.assertTrue(torch.isfinite(torch.tensor(loss, device=device)).item())
        self.assertTrue(all(parameter.grad is None for parameter in opponent.parameters()))
        for key, value in opponent.state_dict().items():
            self.assertTrue((value == original[key]).all().item(), key)

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_structured_league_opponent_chooses_valid_actions_on_gpu(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        learner, opponent = StructuredPolicy().to(device), StructuredPolicy().eval().to(device)
        state, _ = new_games(2, 64, device)
        state["active_player"] = torch.arange(64, device=device).remainder(2).float()
        seats = torch.zeros(64, dtype=torch.long, device=device)
        policies = PerGamePolicies(learner, opponent, seats)
        with torch.no_grad():
            _, valid, logits, choices = choose_action(
                state, policies, "development", sample=True,
                limits=ObservationLimits(1, 8, 1))
        self.assertTrue(valid.all().item())
        self.assertTrue(torch.isfinite(logits.gather(1, choices.unsqueeze(-1))).all().item())
        self.assertTrue(all(parameter.grad is None for parameter in opponent.parameters()))

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_gpu_league_alternates_snapshots_and_keeps_fixed_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "initial.pt"
            target = root / "opponent.pt"
            output = root / "result.pt"
            torch.save({"format": train.STRUCTURED_FORMAT,
                        "state_dict": StructuredPolicy().state_dict()}, source)
            torch.save({"format": train.FORMAT, "features": train.FEATURES,
                        "state_dict": Policy().state_dict()}, target)
            argv = ["train.py", "--output", str(output), "--architecture", "structured",
                    "--resume", str(source), "--target-opponent", str(target),
                    "--continuous", "--league-snapshots", str(source), "--games", "64",
                    "--batch", "64", "--evaluate", "8", "--device", "directml",
                    "--directml-device-name", os.environ["EVOLUTION_TEST_DIRECTML_NAME"]]
            collected = []

            def collect(model, opponent, count, seats, device, *rest):
                if len(collected) == 2:
                    raise StopIteration
                collected.append((opponent, count, seats.cpu().tolist(), device))
                return [object()], None

            with mock.patch.object(sys, "argv", argv), \
                    mock.patch("gpu_training.collect_target", side_effect=collect), \
                    mock.patch("gpu_training.update_target", return_value=0.25), \
                    mock.patch("gpu_training.evaluate_target",
                               return_value=(4, 0, 4, Counter())) as evaluate:
                with self.assertRaises(StopIteration):
                    train.main()
            self.assertIsInstance(collected[0][0], GpuLegacyPolicy)
            self.assertIsInstance(collected[1][0], StructuredPolicy)
            for opponent, count, seats, device in collected:
                self.assertEqual(count, 64)
                self.assertEqual(seats.count(0), 32)
                self.assertEqual(seats.count(1), 32)
                if isinstance(opponent, StructuredPolicy):
                    self.assertTrue(all(parameter.device == device for parameter in opponent.parameters()))
            self.assertEqual(evaluate.call_count, 3)
            self.assertTrue(all(call.args[1] is collected[0][0] for call in evaluate.call_args_list))
            saved_path = root / "result-epoch-002.pt"
            self.assertTrue(saved_path.is_file())
            saved = torch.load(saved_path, map_location="cpu", weights_only=True)
            self.assertEqual(saved["batch_number"], 2)
            self.assertEqual(saved["league_snapshots"], [str(source.resolve()),
                                                         str((root / "result-epoch-001.pt").resolve())])
            self.assertEqual(train.gpu_league_opponent(3, [source, output]), output)

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_gpu_target_checkpoint_state_is_copied_to_cpu_only_at_save(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        model = StructuredPolicy().to(device)
        checkpoint_state = train.model_state_for_checkpoint(model)
        self.assertTrue(checkpoint_state)
        self.assertTrue(all(value.device.type == "cpu" for value in checkpoint_state.values()))
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(checkpoint_state[key], value.cpu()), key)

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_update_batch_budget_matches_gpu_candidate_shapes(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        state, _ = new_games(4, 2, device)
        state["defense_target"] = torch.zeros_like(state["defense_target"])
        state["defense_attacker"] = torch.ones_like(state["defense_attacker"])
        for phase, limits in (("development", ObservationLimits(64, 32, 16)),
                              ("feeding", ObservationLimits(64, 8, 16)),
                              ("defense", ObservationLimits(16, 8, 8))):
            with self.subTest(phase=phase):
                _, candidates, _, _, _, _ = policy_inputs(state, phase, limits)
                decision = Decision(
                    state, phase, torch.ones(2, dtype=torch.bool, device=device),
                    torch.zeros(2, dtype=torch.long, device=device),
                    torch.zeros(2, dtype=torch.float32, device=device), limits)
                rows, actions = _update_row_limit(decision), candidates[-1].shape[1]
                self.assertLessEqual(rows, 256)
                self.assertLessEqual(rows * actions, 262144)
                if rows < 256:
                    self.assertGreater((rows + 1) * actions, 262144)

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_large_update_batch_matches_gpu_reference_gradients(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        torch.manual_seed(236)
        reference = StructuredPolicy().to(device)
        batched = StructuredPolicy().to(device)
        batched.load_state_dict(reference.state_dict())
        state, _ = new_games(2, 16, device)
        limits = ObservationLimits(1, 8, 1)
        with torch.no_grad():
            _, available, _, choice = choose_action(
                state, reference, "development", limits=limits)
        self.assertTrue(available.all().item())
        decisions = [
            Decision(state, "development", torch.ones(16, dtype=torch.bool, device=device),
                     choice, torch.full((16,), reward, dtype=torch.float32, device=device), limits)
            for reward in (0.6, -0.3, 0.2, -0.1)]
        reference_loss = sum(decision_loss(reference, item, check_legal=False) / 64
                             for item in decisions)
        reference_loss.backward()
        with mock.patch("gpu_training.decision_loss", wraps=decision_loss) as compute:
            loss = update_target(batched, GpuAdam(batched.parameters()), decisions)
        self.assertEqual(compute.call_count, 1)
        self.assertEqual(compute.call_args.args[1].mask.shape, (64,))
        self.assertAlmostEqual(loss, reference_loss.item(), places=4)
        for (left_name, left), (right_name, right) in zip(
                reference.named_parameters(), batched.named_parameters()):
            self.assertEqual(left_name, right_name)
            self.assertEqual(left.grad is None, right.grad is None)
            if left.grad is not None:
                difference = (left.grad - right.grad).abs()
                self.assertTrue((difference <= 0.0002 + 0.02 * left.grad.abs()).all().item(),
                                left_name)

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_large_batch_collection_update_and_evaluation_on_directml(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])

        def final_games(players, count, requested_device):
            state, catalog = new_games(players, count, requested_device)
            for field in ("animal_mask", "animal_cards", "food", "light_food", "sleeping",
                          "poisoned", "predator_used", "trait_ids", "trait_cards",
                          "fat_stored", "trait_last_round", "trait_last_turn"):
                state[field] = state[field][:, :, :2]
                if state[field].ndim == 4:
                    state[field] = state[field][:, :, :, :2]
            for field in ("pair_first", "pair_second", "pair_cards", "pair_trait",
                          "pair_last_turn", "pair_mask"):
                state[field] = state[field][:, :4]
            for field in ("hands", "hand_mask", "hand_traits"):
                state[field] = state[field][:, :, :2]
            for field in ("discard", "discard_mask"):
                state[field] = state[field][:, :, :8]
            state["deck_count"] = torch.zeros_like(state["deck_count"])
            state["final_round"] = torch.ones_like(state["final_round"])
            return state, catalog

        torch.manual_seed(237)
        for players in (2, 3, 4):
            with self.subTest(players=players):
                model = StructuredPolicy().to(device)
                opponent_model = Policy().eval().to(device)
                opponent = GpuLegacyPolicy(opponent_model)
                original = [parameter.detach().clone() for parameter in model.parameters()]
                frozen = [parameter.detach().clone() for parameter in opponent_model.parameters()]
                optimizer = GpuAdam(model.parameters(), lr=0.0007)
                roles = torch.arange(64, dtype=torch.long, device=device) % players
                with mock.patch("gpu_training.new_games", side_effect=final_games):
                    decisions, winners = collect_target(
                        model, opponent, 64, roles, device, 0.4, 0.1, players)
                    self.assertTrue(winners.any(dim=-1).all().item())
                    self.assertTrue(decisions)
                    self.assertTrue(all(0 < item.mask.numel() <= 64 for item in decisions))
                    self.assertTrue(any(item.mask.numel() < 64 for item in decisions))
                    loss = update_target(model, optimizer, decisions)
                    evaluated = evaluate_target(model, opponent, 64, 64, device, players)
                self.assertEqual(sum(evaluated[:3]), 64)
                self.assertTrue(torch.isfinite(torch.tensor(
                    loss, dtype=torch.float32, device=device)).item())
                changed = torch.stack([(parameter.detach() != before).any()
                                       for parameter, before in zip(model.parameters(), original)])
                self.assertTrue(changed.any().item())
                for parameter, before in zip(opponent_model.parameters(), frozen):
                    self.assertEqual(parameter.device, device)
                    self.assertTrue((parameter.detach() == before).all().item())
                    self.assertIsNone(parameter.grad)
                for state in optimizer.state.values():
                    for value in state.values():
                        if torch.is_tensor(value):
                            self.assertEqual(value.device, device)

    def test_multiplayer_target_collection_and_evaluation(self):
        torch.manual_seed(225)
        model = StructuredPolicy()
        opponent = GpuLegacyPolicy(Policy().eval())
        for players in (3, 4):
            with self.subTest(players=players):
                def games(player_count, count, device):
                    return new_games(player_count, count, "cpu")

                roles = torch.tensor([0, players - 1])
                with mock.patch("gpu_training.new_games", side_effect=games), \
                        mock.patch("gpu_training.play_games") as play:
                    state, _ = new_games(players, 2, "cpu")
                    winners = torch.zeros(2, players, dtype=torch.bool)
                    winners[0, 0] = True
                    winners[1, players - 1] = True
                    play.return_value = (state, winners)
                    decisions, result = collect_target(
                        model, opponent, 2, roles, "cpu", 0., 0., players)
                self.assertEqual(decisions, [])
                self.assertTrue(result.any(dim=-1).all().item())
                configured = play.call_args.args[2]
                self.assertTrue(torch.equal(configured.learner_seat, roles))

                def play_winning_learners(current, catalog, policies, max_steps, **kwargs):
                    seats = policies.learner_seat
                    wins = torch.zeros(seats.shape[0], players, dtype=torch.bool)
                    wins[torch.arange(seats.shape[0]), seats] = True
                    return current, wins

                with mock.patch("gpu_training.new_games", side_effect=games), \
                        mock.patch("gpu_training.play_games", side_effect=play_winning_learners):
                    evaluated = evaluate_target(model, opponent, players * 2, 3, "cpu", players)
                self.assertEqual(evaluated[:3], (players * 2, 0, 0))

    def test_collection_batches_both_learner_seats(self):
        torch.manual_seed(226)
        device = torch.device("cpu")
        model = StructuredPolicy().to(device)
        opponent_model = Policy().eval().to(device)
        opponent = GpuLegacyPolicy(opponent_model)
        roles = torch.tensor([0, 1], device=device)
        with mock.patch("gpu_training.new_games", side_effect=small_games):
            decisions, winners = collect_target(model, opponent, 2, roles, device, 0.4, 0.1)
        self.assertTrue(winners.any(dim=-1).all().item())
        seats = {seat for decision in decisions if decision.phase == "development"
                 for seat in decision.state["active_player"].tolist()}
        self.assertEqual(seats, {0, 1})
        self.assertTrue(all(0 < decision.mask.numel() <= 2 for decision in decisions))

    def test_batched_update_preserves_loss_and_gradients(self):
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count())
                       if torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for device in devices:
            with self.subTest(device=str(device)):
                torch.manual_seed(230)
                reference = StructuredPolicy().to(device)
                batched = copy.deepcopy(reference)
                state, _ = small_final_game(two_cards=True)
                state["active_player"][:] = 0
                state = {key: value.to(device) for key, value in state.items()}
                with torch.no_grad():
                    _, valid, _, choice = choose_action(state, reference, "development")
                self.assertTrue(valid.cpu().item())
                decisions = [
                    Decision(state, "development", torch.tensor([enabled], device=device),
                             choice, torch.tensor([reward], device=device))
                    for enabled, reward in ((True, 0.6), (False, 0.2), (True, -0.3))
                ]
                feeding = {key: value.clone() for key, value in state.items()}
                feeding["stage"][:] = 1
                feeding["phase"][:] = 1
                feeding["animal_mask"][0, 0, 0] = True
                feeding["food_supply"][:] = 3
                with torch.no_grad():
                    _, valid, _, feeding_choice = choose_action(feeding, reference, "feeding")
                self.assertTrue(valid.cpu().item())
                decisions.append(Decision(feeding, "feeding", torch.tensor([True], device=device),
                                          feeding_choice, torch.tensor([0.4], device=device)))
                reference_loss = sum(decision_loss(reference, item) / 3
                                     for item in (decisions[0], decisions[2], decisions[3]))
                reference_loss.backward()
                loss = update_target(batched, GpuAdam(batched.parameters()), decisions)
                self.assertAlmostEqual(loss, reference_loss.item(), places=4)
                for (left_name, left), (right_name, right) in zip(
                        reference.named_parameters(), batched.named_parameters()):
                    self.assertEqual(left_name, right_name)
                    self.assertEqual(left.grad is None, right.grad is None)
                    if left.grad is not None:
                        torch.testing.assert_close(left.grad.cpu(), right.grad.cpu(),
                                                   rtol=0.02, atol=0.0002, msg=left_name)

    def test_collection_update_and_evaluation_without_real_checkpoint(self):
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count())
                       if torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for device in devices:
            with self.subTest(device=str(device)):
                torch.manual_seed(227)
                model = StructuredPolicy().to(device)
                opponent_model = Policy().eval().to(device)
                opponent = GpuLegacyPolicy(opponent_model)
                opponent_before = {key: value.cpu().clone() for key, value in opponent_model.state_dict().items()}
                initial = {key: value.cpu().clone() for key, value in model.state_dict().items()}
                decisions = []
                with mock.patch("gpu_training.new_games", side_effect=small_games):
                    for seat in (0, 1):
                        recorded, winners = collect_target(model, opponent, 1, seat, device, 0.4, 0.1)
                        self.assertTrue(winners.cpu().any().item())
                        decisions.extend(recorded)
                    loss = update_target(model, GpuAdam(model.parameters(), lr=0.0007), decisions)
                    self.assertTrue(torch.isfinite(torch.tensor(loss)).item())
                    wins, ties, losses, _ = evaluate_target(model, opponent, 4, 2, device)
                self.assertEqual(wins + ties + losses, 4)
                self.assertTrue(any(not torch.equal(value.cpu(), initial[key])
                                    for key, value in model.state_dict().items()))
                for key, value in opponent_model.state_dict().items():
                    torch.testing.assert_close(value.cpu(), opponent_before[key])
                self.assertTrue(all(parameter.grad is None for parameter in opponent_model.parameters()))

    def test_nonfinite_loss_does_not_update_weights(self):
        model = StructuredPolicy()
        state, _ = small_final_game()
        with torch.no_grad():
            _, valid, _, choice = choose_action(state, model, "development")
        self.assertTrue(valid.item())
        decision = Decision(state, "development", torch.tensor([True]), choice, torch.tensor([float("nan")]))
        optimizer = GpuAdam(model.parameters())
        before = {key: value.clone() for key, value in model.state_dict().items()}
        with self.assertRaisesRegex(RuntimeError, "nonfinite"):
            update_target(model, optimizer, [decision])
        self.assertFalse(optimizer.state)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key])

    def test_nonfinite_optimizer_state_is_rejected(self):
        model = StructuredPolicy()
        state, _ = small_final_game()
        with torch.no_grad():
            _, valid, _, choice = choose_action(state, model, "development")
        self.assertTrue(valid.item())
        decision = Decision(state, "development", torch.tensor([True]), choice, torch.tensor([0.6]))
        optimizer = GpuAdam(model.parameters())
        step = optimizer.step

        def poison_state():
            step()
            next(iter(optimizer.state.values()))["exp_avg_sq"].fill_(float("inf"))

        with mock.patch.object(optimizer, "step", side_effect=poison_state):
            with self.assertRaisesRegex(RuntimeError, "nonfinite GPU parameter or optimizer state"):
                update_target(model, optimizer, [decision])

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_checkpoint_update_matches_cpu_without_cpu_fallback(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        torch.manual_seed(228)
        cpu = StructuredPolicy()
        checkpoint_path = os.environ.get("EVOLUTION_TEST_CHECKPOINT")
        checkpoint = load_checkpoint(cpu, checkpoint_path) if checkpoint_path else None
        gpu = StructuredPolicy().to(device)
        gpu.load_state_dict(cpu.state_dict())
        cpu_optimizer = torch.optim.Adam(cpu.parameters(), lr=0.0007, foreach=False)
        gpu_optimizer = GpuAdam(gpu.parameters(), lr=0.0007)
        if checkpoint:
            cpu_optimizer.load_state_dict(copy.deepcopy(checkpoint["optimizer_state"]))
            gpu_optimizer.load_state_dict(copy.deepcopy(checkpoint["optimizer_state"]))
        state, _ = small_final_game(two_cards=True)
        state["active_player"][:] = 0
        with torch.no_grad():
            _, valid, _, choice = choose_action(state, cpu, "development")
        self.assertTrue(valid.item())
        cpu_decision = Decision(state, "development", torch.tensor([True]), choice, torch.tensor([0.6]))
        gpu_decision = Decision({key: value.to(device) for key, value in state.items()},
                                "development", cpu_decision.mask.to(device),
                                cpu_decision.choice.to(device), cpu_decision.returns.to(device))
        cpu_loss = update_target(cpu, cpu_optimizer, [cpu_decision])
        gpu_loss = update_target(gpu, gpu_optimizer, [gpu_decision])
        self.assertAlmostEqual(cpu_loss, gpu_loss, places=3)
        for (name, left), (_, right) in zip(cpu.named_parameters(), gpu.named_parameters()):
            # The shared logit bias has a theoretically zero gradient; Adam amplifies rounding.
            atol = 0.0014 if name == "action_head.2.bias" else 0.0008
            torch.testing.assert_close(left, right.detach().cpu(), rtol=0.005, atol=atol,
                                       msg=lambda message: f"{name}: {message}")

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_main_uses_gpu_target_backend(self):
        torch.manual_seed(229)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "initial.pt"
            target = root / "opponent.pt"
            output = root / "result.pt"
            model = StructuredPolicy()
            torch.save({"format": train.STRUCTURED_FORMAT, "state_dict": model.state_dict()}, source)
            torch.save({"format": train.FORMAT, "features": train.FEATURES,
                        "state_dict": Policy().state_dict()}, target)
            original = source.read_bytes()
            argv = ["train.py", "--output", str(output), "--architecture", "structured",
                    "--resume", str(source), "--target-opponent", str(target),
                    "--until-win-rate", "0.5", "--games", "2", "--batch", "2",
                    "--evaluate", "2", "--confirmation-games", "2", "--device", "directml",
                    "--directml-device-name", os.environ["EVOLUTION_TEST_DIRECTML_NAME"]]
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch("train.create_policy", wraps=train.create_policy) as create_policy, \
                    mock.patch("gpu_training.new_games", side_effect=small_games), \
                    mock.patch("gpu_training.evaluate_target", return_value=(2, 0, 0, Counter())) as evaluate, \
                    mock.patch("train.collect_batch", side_effect=AssertionError("CPU simulator was used")):
                train.main()
            self.assertEqual(evaluate.call_count, 3)
            self.assertEqual(create_policy.call_count, 1)
            result = root / "result-epoch-001.pt"
            self.assertTrue(result.is_file())
            self.assertEqual(source.read_bytes(), original)
            saved = torch.load(result, map_location="cpu", weights_only=True)
            self.assertTrue(saved["optimizer_state"]["state"])
            self.assertEqual(saved["target_opponent_sha256"], train.hashlib.sha256(target.read_bytes()).hexdigest())
            with warnings.catch_warnings(), mock.patch.object(sys, "argv", argv), \
                    mock.patch("gpu_training.evaluate_target", side_effect=lambda *args: warnings.warn(
                        "The operator 'test' is not currently supported on the DML backend and will fall back "
                        "to run on the CPU.", UserWarning)):
                with self.assertRaisesRegex(UserWarning, "fall back"):
                    train.main()


if __name__ == "__main__":
    unittest.main()
