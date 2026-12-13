import os
import json
import subprocess
import unittest
from unittest import mock

import torch

from gpu_game import complete_round, new_games
from gpu_decision_step import decision_step
from gpu_match import play_games
import test_gpu_policy_selection as fixtures


class SimplePolicy:
    def _encode(self, tensors):
        kind, mask = tensors[12], tensors[-1]
        preferred = (kind == 0) | (kind == 4)
        logits = preferred.float().masked_fill(~mask, -torch.inf)
        return logits, mask, None


def small_final_game(two_cards=False):
    state, catalog = new_games(2, 1, "cpu")
    for field in ("animal_mask", "animal_cards", "food", "light_food", "sleeping",
                  "poisoned", "predator_used", "trait_ids", "trait_cards", "fat_stored",
                  "trait_last_round", "trait_last_turn"):
        state[field] = state[field][:, :, :2]
        if state[field].ndim == 4:
            state[field] = state[field][:, :, :, :2]
    for field in ("pair_first", "pair_second", "pair_cards", "pair_trait",
                  "pair_last_turn", "pair_mask"):
        state[field] = state[field][:, :2]
    for field in ("hands", "hand_mask", "hand_traits", "discard", "discard_mask"):
        state[field] = state[field][:, :, :2]
    if not two_cards:
        state["hand_mask"][:, :, 1] = False
        state["hands"][:, :, 1] = 0
        state["hand_traits"][:, :, 1] = 0
    state["deck_count"][:] = 0
    state["final_round"][:] = True
    return state, catalog


class GpuMatchTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_mixed_phases_keep_snapshot_limits_on_directml(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        state, catalog = new_games(2, 2, device)
        capacity = state["animal_mask"].shape[-1]
        index = torch.arange(2 * capacity, dtype=torch.float32, device=device)
        counts = torch.tensor([7, 1], dtype=torch.float32, device=device)
        state["animal_mask"] = (index < counts.unsqueeze(-1)).reshape(2, 2, capacity)
        state["stage"] = torch.tensor([0, 1], dtype=torch.float32, device=device)
        calls = []

        def transition(state, model, phase, enabled, dice, roll, sample=False, limits=None,
                       pair_limit=None):
            calls.append((phase, enabled, limits))
            result = dict(state)
            if phase == "development":
                self.assertIsNotNone(dice)
                self.assertIsNone(roll)
                result["stage"] = torch.where(enabled, torch.ones_like(state["stage"]),
                                               state["stage"])
            elif phase == "feeding":
                self.assertIsNone(dice)
                self.assertIsNone(roll)
                result["game_finished"] = state["game_finished"] | enabled
            else:
                self.fail("no defense phase was present")
            return result, {}, enabled, torch.zeros_like(enabled), None, None

        with mock.patch("gpu_match.decision_step", side_effect=transition):
            result, _ = play_games(state, catalog, None, 2)
        self.assertTrue(result["game_finished"].all().item())
        self.assertEqual([phase for phase, _, _ in calls],
                         ["development", "feeding", "feeding"])
        self.assertEqual([enabled.cpu().tolist() for _, enabled, _ in calls],
                         [[True, False], [False, True], [True, False]])
        self.assertEqual([limits.animals for _, _, limits in calls], [8, 1, 8])

    @unittest.skipUnless(os.environ.get("EVOLUTION_ROUND_ORACLE"), "round oracle not configured")
    def test_human_auto_pass_preserves_hungry_players_turn(self):
        output = subprocess.run([os.environ["EVOLUTION_ROUND_ORACLE"], "--human-advance"],
                                check=True, capture_output=True, text=True)
        state = json.loads(output.stdout)
        self.assertEqual(state, {"phase": "transfer", "active": 0, "turn": 12,
                                 "passes": 1, "finished": False, "predatorAlive": True})

    @unittest.skipUnless(os.environ.get("EVOLUTION_ROUND_ORACLE"), "round oracle not configured")
    def test_combat_games_match_cpp(self):
        self.assert_combat_games_match_cpp(
            ("--combat-matches", "--human-combat-matches"), 5, 10)

    @unittest.skipUnless(os.environ.get("EVOLUTION_ROUND_ORACLE"), "round oracle not configured")
    def test_poison_games_match_cpp(self):
        self.assert_combat_games_match_cpp(("--poison-matches",), 14, None)

    @unittest.skipUnless(os.environ.get("EVOLUTION_ROUND_ORACLE"), "round oracle not configured")
    def test_tail_games_match_cpp(self):
        self.assert_combat_games_match_cpp(("--tail-matches",), 10, 12)

    @unittest.skipUnless(os.environ.get("EVOLUTION_ROUND_ORACLE"), "round oracle not configured")
    def test_piracy_games_match_cpp(self):
        output = subprocess.run([os.environ["EVOLUTION_ROUND_ORACLE"], "--piracy-matches"],
                                check=True, capture_output=True, text=True)
        examples = [json.loads(line) for line in output.stdout.splitlines()]
        self.assertEqual(len(examples), 10)
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count())
                       if torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        initial, catalog = small_final_game(two_cards=True)
        initial["hands"][0, 0] = torch.tensor([1., 3.])
        initial["hands"][0, 1] = torch.tensor([2., 4.])
        catalog[1] = torch.tensor([1., 0.])
        catalog[2] = torch.tensor([1., 0.])
        catalog[3] = torch.tensor([9., 0.])
        catalog[4] = torch.tensor([2., 0.])
        initial["hand_traits"][0, 0] = catalog[torch.tensor([1, 3])]
        initial["hand_traits"][0, 1] = catalog[torch.tensor([2, 4])]
        initial["first_player"][:] = 1
        initial["active_player"][:] = 1
        batch = len(examples)
        for device in devices:
            state = {key: torch.cat([value] * batch, dim=0).to(device)
                     for key, value in initial.items()}
            dice = torch.tensor([[e["die"], 1] for e in examples], dtype=torch.float32, device=device)
            roll = torch.ones(batch, dtype=torch.float32, device=device)
            enabled = torch.ones(batch, dtype=torch.bool, device=device)
            for phase, kind in (("development", 0), ("development", 0), ("development", 1),
                                ("development", 1), ("feeding", 4), ("feeding", 9),
                                ("feeding", 8)):
                state, action, success, error, _, _ = decision_step(
                    state, fixtures.PreferKind(kind), phase, enabled, dice, roll)
                self.assertTrue(success.cpu().all().item())
                self.assertFalse(error.cpu().any().item())
                self.assertTrue((action["kind"].cpu() == kind).all().item())
            result, _ = play_games(state, catalog.to(device), SimplePolicy(), 30)
            self.assertEqual(result["scores"].cpu().tolist(), [e["scores"] for e in examples])
            self.assertEqual(result["feeding_turn"].cpu().tolist(), [e["turn"] for e in examples])
            cards, board = result["animal_cards"].cpu(), result["animal_mask"].cpu()
            discards, discard_mask = result["discard"].cpu(), result["discard_mask"].cpu()
            for row, example in enumerate(examples):
                self.assertEqual([cards[row, p][board[row, p]].tolist() for p in (0, 1)],
                                 example["cards"])
                self.assertEqual([discards[row, p][discard_mask[row, p]].tolist() for p in (0, 1)],
                                 example["discards"])

    @unittest.skipUnless(os.environ.get("EVOLUTION_ROUND_ORACLE"), "round oracle not configured")
    def test_mimic_games_match_cpp(self):
        output = subprocess.run([os.environ["EVOLUTION_ROUND_ORACLE"], "--mimic-matches"],
                                check=True, capture_output=True, text=True)
        examples = [json.loads(line) for line in output.stdout.splitlines()]
        self.assertEqual(len(examples), 10)
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count())
                       if torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        initial, catalog = small_final_game(two_cards=True)
        for field in ("hands", "hand_mask", "hand_traits", "discard", "discard_mask"):
            initial[field] = torch.cat((initial[field], torch.zeros_like(initial[field][:, :, :1])),
                                       dim=2)
        initial["hands"][0, 0] = torch.tensor([1., 3., 0.])
        initial["hands"][0, 1] = torch.tensor([2., 5., 4.])
        initial["hand_mask"][0, 1, 2] = True
        catalog[1] = torch.tensor([1., 0.])
        catalog[2] = torch.tensor([1., 0.])
        catalog[3] = torch.tensor([18., 0.])
        catalog[4] = torch.tensor([6., 0.])
        catalog[5] = torch.tensor([1., 0.])
        initial["hand_traits"][0, 0] = catalog[torch.tensor([1, 3, 0])]
        initial["hand_traits"][0, 1] = catalog[torch.tensor([2, 5, 4])]
        initial["first_player"][:] = 0
        initial["active_player"][:] = 0
        batch = len(examples)
        for device in devices:
            state = {key: torch.cat([value] * batch, dim=0).to(device)
                     for key, value in initial.items()}
            dice = torch.tensor([[e["die"], 1] for e in examples], dtype=torch.float32, device=device)
            roll = torch.ones(batch, dtype=torch.float32, device=device)
            enabled = torch.ones(batch, dtype=torch.bool, device=device)
            actions = (("development", 0), ("development", 0), ("development", 1),
                       ("development", 0), ("development", 1), ("feeding", 5),
                       ("defense", 11))
            for phase, kind in actions:
                state, action, success, error, _, _ = decision_step(
                    state, fixtures.PreferKind(kind), phase, enabled, dice, roll)
                self.assertTrue(success.cpu().all().item())
                self.assertFalse(error.cpu().any().item())
                self.assertTrue((action["kind"].cpu() == kind).all().item())
            result, _ = play_games(state, catalog.to(device), SimplePolicy(), 30)
            self.assertEqual(result["scores"].cpu().tolist(), [e["scores"] for e in examples])
            self.assertEqual(result["feeding_turn"].cpu().tolist(), [e["turn"] for e in examples])
            cards, board = result["animal_cards"].cpu(), result["animal_mask"].cpu()
            discards, discard_mask = result["discard"].cpu(), result["discard_mask"].cpu()
            for row, example in enumerate(examples):
                self.assertEqual([cards[row, p][board[row, p]].tolist() for p in (0, 1)],
                                 example["cards"])
                self.assertEqual([discards[row, p][discard_mask[row, p]].tolist() for p in (0, 1)],
                                 example["discards"])

    @unittest.skipUnless(os.environ.get("EVOLUTION_ROUND_ORACLE"), "round oracle not configured")
    def test_multi_round_games_match_cpp(self):
        output = subprocess.run([os.environ["EVOLUTION_ROUND_ORACLE"], "--multi-round-matches"],
                                check=True, capture_output=True, text=True)
        examples = [json.loads(line) for line in output.stdout.splitlines()]
        self.assertEqual(len(examples), 10)
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count())
                       if torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        initial, catalog = small_final_game(two_cards=True)
        initial["hands"].zero_()
        initial["hand_traits"].zero_()
        initial["hand_mask"].zero_()
        initial["hands"][0, 0, 0] = 1
        initial["hands"][0, 1, 0] = 2
        initial["hand_mask"][:, :, 0] = True
        for card in (1, 2, 3, 4):
            catalog[card] = torch.tensor([1., 0.])
        initial["hand_traits"][0, 0, 0] = catalog[1]
        initial["hand_traits"][0, 1, 0] = catalog[2]
        initial["deck"][0, :2] = torch.tensor([3., 4.])
        initial["deck_count"][:] = 2
        initial["first_player"][:] = 0
        initial["active_player"][:] = 0
        initial["final_round"][:] = False
        batch = len(examples)
        for device in devices:
            state = {key: torch.cat([value] * batch, dim=0).to(device)
                     for key, value in initial.items()}
            first = torch.tensor([e["rolls"][0] for e in examples], dtype=torch.float32, device=device)
            second = torch.tensor([e["rolls"][1] for e in examples], dtype=torch.float32, device=device)
            dice = torch.stack((first, torch.ones_like(first)), dim=-1)
            roll = torch.ones(batch, dtype=torch.float32, device=device)
            for _ in range(30):
                if (state["stage"] == 2).all().cpu().item():
                    break
                for phase, stage in (("development", 0), ("feeding", 1)):
                    enabled = state["stage"] == stage
                    if enabled.any().cpu().item():
                        state, _, _, error, _, _ = decision_step(
                            state, SimplePolicy(), phase, enabled, dice, roll)
                        self.assertFalse(error.cpu().any().item())
            self.assertTrue((state["stage"] == 2).all().cpu().item())
            state, _, success, error = complete_round(
                state, catalog.to(device), torch.ones(batch, dtype=torch.bool, device=device))
            self.assertTrue(success.cpu().all().item())
            self.assertFalse(error.cpu().any().item())
            self.assertEqual(state["scores"].cpu().tolist(), [e["firstScores"] for e in examples])
            hands, hand_mask = state["hands"].cpu(), state["hand_mask"].cpu()
            for row, example in enumerate(examples):
                self.assertEqual([hands[row, p][hand_mask[row, p]].tolist() for p in (0, 1)],
                                 example["firstHands"])

            def fixed_roll(low, high, size, device):
                if len(size) == 2:
                    return torch.stack((second, torch.ones_like(second)), dim=-1)
                return torch.ones(size, dtype=torch.float32, device=device)

            with mock.patch("gpu_match.torch.randint", side_effect=fixed_roll):
                result, _ = play_games(state, catalog.to(device), SimplePolicy(), 30)
            self.assertEqual(result["scores"].cpu().tolist(), [e["scores"] for e in examples])
            self.assertEqual(result["feeding_turn"].cpu().tolist(), [e["turn"] for e in examples])
            cards, board = result["animal_cards"].cpu(), result["animal_mask"].cpu()
            discards, discard_mask = result["discard"].cpu(), result["discard_mask"].cpu()
            for row, example in enumerate(examples):
                self.assertEqual([cards[row, p][board[row, p]].tolist() for p in (0, 1)],
                                 example["cards"])
                self.assertEqual([discards[row, p][discard_mask[row, p]].tolist() for p in (0, 1)],
                                 example["discards"])

    @unittest.skipUnless(os.environ.get("EVOLUTION_ROUND_ORACLE"), "round oracle not configured")
    def test_pair_games_match_cpp_on_both_seats(self):
        self.assert_pair_games_match_cpp("--pair-matches", 3)

    @unittest.skipUnless(os.environ.get("EVOLUTION_ROUND_ORACLE"), "round oracle not configured")
    def test_interaction_games_match_cpp_on_both_seats(self):
        self.assert_pair_games_match_cpp("--interaction-matches", 11)

    @unittest.skipUnless(os.environ.get("EVOLUTION_ROUND_ORACLE"), "round oracle not configured")
    def test_symbiosis_games_match_cpp_on_both_seats(self):
        self.assert_pair_games_match_cpp("--symbiosis-matches", 8)

    def assert_pair_games_match_cpp(self, mode, pair_trait):
        output = subprocess.run([os.environ["EVOLUTION_ROUND_ORACLE"], mode],
                                check=True, capture_output=True, text=True)
        examples = [json.loads(line) for line in output.stdout.splitlines()]
        self.assertEqual(len(examples), 10)
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count())
                       if torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        initial, catalog = small_final_game(two_cards=True)
        for field in ("hands", "hand_mask", "hand_traits", "discard", "discard_mask"):
            initial[field] = torch.cat((initial[field], torch.zeros_like(initial[field][:, :, :1])),
                                       dim=2)
        catalog[1] = torch.tensor([1., 0.])
        catalog[2] = torch.tensor([1., 0.])
        catalog[3] = torch.tensor([1., 0.])
        catalog[5] = torch.tensor([float(pair_trait), 0.])
        batch = len(examples)
        initial = {key: torch.cat([value] * batch, dim=0) for key, value in initial.items()}
        initial["hands"].zero_()
        initial["hand_mask"].zero_()
        initial["hand_traits"].zero_()
        for row, example in enumerate(examples):
            owner = example["owner"]
            initial["hands"][row, owner] = torch.tensor([1., 3., 5.])
            initial["hands"][row, 1 - owner, 0] = 2
            initial["hand_mask"][row, owner] = True
            initial["hand_mask"][row, 1 - owner, 0] = True
            initial["hand_traits"][row, owner] = catalog[torch.tensor([1, 3, 5])]
            initial["hand_traits"][row, 1 - owner, 0] = catalog[2]
            initial["first_player"][row] = owner
            initial["active_player"][row] = owner
        for device in devices:
            state = {key: value.to(device) for key, value in initial.items()}
            dice = torch.tensor([[e["die"], 1] for e in examples], dtype=torch.float32, device=device)
            roll = torch.ones(batch, dtype=torch.float32, device=device)
            enabled = torch.ones(batch, dtype=torch.bool, device=device)
            for kind in (0, 0, 0, 2):
                state, action, success, error, _, _ = decision_step(
                    state, fixtures.PreferKind(kind), "development", enabled, dice, roll)
                self.assertTrue(success.cpu().all().item())
                self.assertFalse(error.cpu().any().item())
                self.assertTrue((action["kind"].cpu() == kind).all().item())
            result, _ = play_games(state, catalog.to(device), SimplePolicy(), 30)
            self.assertEqual(result["scores"].cpu().tolist(), [e["scores"] for e in examples])
            self.assertEqual(result["feeding_turn"].cpu().tolist(), [e["turn"] for e in examples])
            cards, board = result["animal_cards"].cpu(), result["animal_mask"].cpu()
            discards, discard_mask = result["discard"].cpu(), result["discard_mask"].cpu()
            for row, example in enumerate(examples):
                self.assertEqual([cards[row, p][board[row, p]].tolist() for p in (0, 1)],
                                 example["cards"])
                self.assertEqual([discards[row, p][discard_mask[row, p]].tolist() for p in (0, 1)],
                                 example["discards"])

    def assert_combat_games_match_cpp(self, modes, target_trait, defense_kind):
        examples = []
        for mode in modes:
            output = subprocess.run([os.environ["EVOLUTION_ROUND_ORACLE"], mode],
                                    check=True, capture_output=True, text=True)
            games = [json.loads(line) for line in output.stdout.splitlines()]
            self.assertEqual(len(games), 10)
            examples.extend(games)
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count())
                       if torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        initial, catalog = small_final_game(two_cards=True)
        initial["hands"][0, 0] = torch.tensor([1., 3.])
        initial["hands"][0, 1] = torch.tensor([2., 4.])
        catalog[1] = torch.tensor([1., 0.])
        catalog[2] = torch.tensor([1., 0.])
        catalog[3] = torch.tensor([18., 0.])
        catalog[4] = torch.tensor([float(target_trait), 0.])
        initial["hand_traits"][0, 0] = catalog[torch.tensor([1, 3])]
        initial["hand_traits"][0, 1] = catalog[torch.tensor([2, 4])]
        initial["first_player"][:] = 0
        initial["active_player"][:] = 0
        for device in devices:
            batch = len(examples)
            state = {name: torch.cat([value] * batch, dim=0).to(device)
                     for name, value in initial.items()}
            dice = torch.tensor([[e["die"], 1] for e in examples], dtype=torch.float32, device=device)
            rolls = torch.tensor([6 if e["escaped"] else 1 for e in examples],
                                 dtype=torch.float32, device=device)
            enabled = torch.ones(batch, dtype=torch.bool, device=device)

            def choose(phase, kind):
                nonlocal state
                state, action, success, error, _, _ = decision_step(
                    state, fixtures.PreferKind(kind), phase, enabled, dice, rolls)
                self.assertTrue(success.cpu().all().item())
                self.assertFalse(error.cpu().any().item())
                self.assertTrue((action["kind"].cpu() == kind).all().item())

            for kind in (0, 0, 1, 1):
                choose("development", kind)
            choose("feeding", 5)
            if defense_kind is not None:
                choose("defense", defense_kind)
            result, _ = play_games(state, catalog.to(device), SimplePolicy(), 30)
            self.assertEqual(result["scores"].cpu().tolist(), [e["scores"] for e in examples])
            self.assertEqual(result["feeding_turn"].cpu().tolist(), [e["turn"] for e in examples])
            cards = result["animal_cards"].cpu()
            board = result["animal_mask"].cpu()
            discards = result["discard"].cpu()
            discard_mask = result["discard_mask"].cpu()
            for row, example in enumerate(examples):
                self.assertEqual([cards[row, p][board[row, p]].tolist() for p in (0, 1)],
                                 example["cards"])
                self.assertEqual([discards[row, p][discard_mask[row, p]].tolist() for p in (0, 1)],
                                 example["discards"])

    @unittest.skipUnless(os.environ.get("EVOLUTION_ROUND_ORACLE"), "round oracle not configured")
    def test_complete_games_match_cpp(self):
        output = subprocess.run([os.environ["EVOLUTION_ROUND_ORACLE"], "--simple-matches"],
                                check=True, capture_output=True, text=True)
        examples = [json.loads(line) for line in output.stdout.splitlines()]
        self.assertEqual(len(examples), 10)
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count())
                       if torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        initial, catalog = small_final_game()
        initial["hands"][0, 0, 0] = 1
        initial["hands"][0, 1, 0] = 2
        initial["hand_traits"][0, 0, 0] = catalog[1]
        initial["hand_traits"][0, 1, 0] = catalog[2]
        initial["first_player"][:] = 0
        initial["active_player"][:] = 0
        batch = len(examples)
        for device in devices:
            state = {name: torch.cat([value] * batch, dim=0).to(device)
                     for name, value in initial.items()}
            die = torch.tensor([e["die"] for e in examples], dtype=torch.float32, device=device)

            def fixed_roll(low, high, size, device):
                if len(size) == 2:
                    return torch.stack((die, torch.ones_like(die)), dim=-1)
                return torch.ones(size, dtype=torch.float32, device=device)

            with mock.patch("gpu_match.torch.randint", side_effect=fixed_roll):
                result, winners = play_games(state, catalog.to(device), SimplePolicy(), 30)
            self.assertTrue(result["game_finished"].cpu().all().item())
            self.assertTrue(winners.cpu().all().item())
            self.assertEqual(result["scores"].cpu().tolist(), [e["scores"] for e in examples])
            self.assertEqual(result["feeding_turn"].cpu().tolist(), [e["turn"] for e in examples])
            self.assertEqual(result["discard_mask"].sum(dim=-1).cpu().tolist(),
                             [e["discards"] for e in examples])
            self.assertEqual(result["animal_cards"][:, :, 0].cpu().tolist(),
                             [[p[0] for p in e["cards"]] for e in examples])

    def test_complete_match(self):
        state, catalog = small_final_game()
        state, winners = play_games(state, catalog, SimplePolicy(), 30)
        self.assertTrue(state["game_finished"].item())
        self.assertEqual(state["stage"].item(), 3)
        self.assertEqual(winners.tolist(), [[True, True]])
        self.assertEqual(state["scores"].tolist(), [[2., 2.]])

    def test_step_limit_is_explicit(self):
        state, catalog = small_final_game()
        with self.assertRaisesRegex(RuntimeError, "did not finish"):
            play_games(state, catalog, SimplePolicy(), 1)

    def test_multiple_rounds(self):
        state, catalog = small_final_game(two_cards=True)
        state["final_round"][:] = False
        state, winners = play_games(state, catalog, SimplePolicy(), 60)
        self.assertTrue(state["game_finished"].item())
        self.assertEqual(state["round"].item(), 2)
        self.assertTrue(winners.any().item())

    def test_batch_with_different_game_lengths(self):
        state, catalog = small_final_game()
        state = {name: torch.cat((value, value.clone()), dim=0) for name, value in state.items()}
        state["final_round"][1] = False
        state, winners = play_games(state, catalog, SimplePolicy(), 60)
        self.assertEqual(state["round"].tolist(), [1., 2.])
        self.assertEqual(state["game_finished"].tolist(), [True, True])
        self.assertTrue(winners.any(dim=-1).all().item())

    def test_batch_preserves_winner_of_already_finished_game(self):
        state, catalog = small_final_game()
        state = {name: torch.cat((value, value.clone()), dim=0) for name, value in state.items()}
        state["game_finished"][0] = True
        state["stage"][0] = 3
        state["scores"][0] = torch.tensor([3., 3.])
        state["discard_mask"][0, 0, 0] = True
        result, winners = play_games(state, catalog, SimplePolicy(), 30)
        self.assertEqual(result["game_finished"].tolist(), [True, True])
        self.assertEqual(winners.tolist(), [[True, False], [True, True]])

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_complete_match_on_directml(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        state, catalog = small_final_game()
        state = {name: value.to(device) for name, value in state.items()}
        state, winners = play_games(state, catalog.to(device), SimplePolicy(), 30)
        self.assertTrue(state["game_finished"].cpu().item())
        self.assertEqual(winners.cpu().tolist(), [[True, True]])

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_complete_multiplayer_round_on_directml(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        for players in (3, 4):
            with self.subTest(players=players):
                state, catalog = new_games(players, 2, device)
                state["first_player"] = torch.tensor([0., players - 1.], device=device)
                state["active_player"] = state["first_player"]
                slot = torch.arange(state["hands"].shape[-1], device=device)
                state["hand_mask"] = state["hand_mask"] & (slot == 0)
                state["hands"] = torch.where(state["hand_mask"], state["hands"], 0)
                state["hand_traits"] = torch.where(
                    state["hand_mask"].unsqueeze(-1), state["hand_traits"], 0)
                state["deck_count"] = torch.zeros_like(state["deck_count"])
                state["final_round"] = torch.ones_like(state["final_round"])

                result, winners = play_games(state, catalog, SimplePolicy(), 50)

                self.assertTrue(result["game_finished"].all().item())
                self.assertFalse(result["hand_mask"].any().item())
                original = state["hands"][..., 0]
                surviving = result["animal_cards"][..., 0] == original
                discarded = result["discard"][..., 0] == original
                self.assertTrue((surviving ^ discarded).all().item())
                self.assertTrue(torch.equal(winners.cpu(), surviving.cpu()))


if __name__ == "__main__":
    unittest.main()
