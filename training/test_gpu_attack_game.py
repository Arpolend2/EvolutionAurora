import os
import unittest

import torch

from gpu_attack_game import attack_step, defense_step
from gpu_game import new_games
from gpu_finish_attack import finish_tail


class GpuAttackGameTests(unittest.TestCase):
    def setUp(self):
        self.state, _ = new_games(2, 1, "cpu")
        self.state["stage"] = torch.tensor([1.])
        self.state["phase"] = torch.tensor([1.])
        self.state["active_player"] = torch.tensor([0.])
        self.state["animal_mask"][0, :, 0] = True
        self.state["animal_cards"][0, :, 0] = torch.tensor([1., 2.])
        self.state["trait_ids"][0, 0, 0, 0] = 18
        self.state["trait_cards"][0, 0, 0, 0] = 3
        self.target = self.state["animal_mask"].shape[-1]

    def attack(self):
        return attack_step(self.state, torch.tensor([0.]), torch.tensor([float(self.target)]),
                           torch.tensor([True]), torch.tensor([True]))

    def test_unprotected_target_is_eaten_automatically(self):
        result, waiting, eaten, error = self.attack()
        self.assertFalse(error.item())
        self.assertFalse(waiting.item())
        self.assertTrue(eaten.item())
        self.assertFalse(result["animal_mask"][0, 1, 0].item())
        self.assertEqual(result["food"][0, 0, 0].item(), 2)
        self.assertTrue(result["action_done"].item())
        self.assertEqual(result["stage"].item(), 1)

    def test_fast_target_requests_defense(self):
        self.state["trait_ids"][0, 1, 0, 0] = 5
        self.state["trait_cards"][0, 1, 0, 0] = 4
        result, waiting, eaten, error = self.attack()
        self.assertFalse(error.item())
        self.assertTrue(waiting.item())
        self.assertFalse(eaten.item())
        self.assertTrue(result["animal_mask"][0, 1, 0].item())
        self.assertEqual(result["stage"].item(), 4)
        self.assertEqual(result["phase"].item(), 2)
        self.assertEqual(result["defense_target"].item(), self.target)

    def defend(self, state, kind, choice_kind=-1, choice_index=-1, roll=1):
        value = lambda x: torch.tensor([float(x)])
        return defense_step(state, value(kind), value(choice_kind), value(choice_index),
                            value(roll), torch.tensor([True]), torch.tensor([True]))

    def test_fast_escape_and_failed_roll(self):
        self.state["trait_ids"][0, 1, 0, 0] = 5
        self.state["trait_cards"][0, 1, 0, 0] = 4
        pending, _, _, _ = self.attack()
        escaped, waiting, finished, error = self.defend(pending, 10, roll=6)
        self.assertFalse(error.item())
        self.assertFalse(waiting.item())
        self.assertTrue(finished.item())
        self.assertTrue(escaped["animal_mask"][0, 1, 0].item())
        self.assertEqual(escaped["defense_attacker"].item(), -1)
        self.assertEqual(escaped["stage"].item(), 1)
        eaten, waiting, finished, error = self.defend(pending, 10, roll=1)
        self.assertFalse(error.item())
        self.assertFalse(waiting.item())
        self.assertTrue(finished.item())
        self.assertFalse(eaten["animal_mask"][0, 1, 0].item())
        rejected, waiting, finished, error = self.defend(pending, 10, roll=0)
        self.assertTrue(error.item())
        self.assertFalse(waiting.item())
        self.assertFalse(finished.item())
        for name in pending:
            if name != "error":
                torch.testing.assert_close(rejected[name], pending[name])

    def test_mimic_redirects_and_tail_saves_animal(self):
        self.state["trait_ids"][0, 1, 0, 0] = 6
        self.state["trait_cards"][0, 1, 0, 0] = 4
        self.state["animal_mask"][0, 1, 1] = True
        self.state["animal_cards"][0, 1, 1] = 5
        pending, waiting, _, _ = self.attack()
        self.assertTrue(waiting.item())
        result, waiting, finished, error = self.defend(pending, 11, choice_index=self.target + 1)
        self.assertFalse(error.item())
        self.assertFalse(waiting.item())
        self.assertTrue(finished.item())
        self.assertTrue(result["animal_mask"][0, 1, 0].item())
        self.assertFalse(result["animal_mask"][0, 1, 1].item())
        self.assertEqual(result["trait_last_round"][0, 1, 0, 0].item(), 1)

        self.state["animal_mask"][0, 1, 1] = False
        self.state["trait_ids"][0, 1, 0, 0] = 10
        pending, waiting, _, _ = self.attack()
        self.assertTrue(waiting.item())
        result, waiting, finished, error = self.defend(pending, 12, choice_kind=2, choice_index=0)
        self.assertFalse(error.item())
        self.assertFalse(waiting.item())
        self.assertTrue(finished.item())
        self.assertTrue(result["animal_mask"][0, 1, 0].item())
        self.assertEqual(result["food"][0, 0, 0].item(), 1)
        self.assertEqual(result["trait_ids"][0, 1, 0, 0].item(), 0)

    def test_discard_overflow_rolls_back_attack(self):
        self.state["discard_mask"][0, 1] = True
        result, waiting, eaten, error = self.attack()
        self.assertTrue(error.item())
        self.assertFalse(waiting.item())
        self.assertFalse(eaten.item())
        for name in self.state:
            if name != "error":
                torch.testing.assert_close(result[name], self.state[name])

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_unprotected_attack_on_directml(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        board_fields = ("animal_mask", "animal_cards", "food", "light_food", "sleeping",
                        "poisoned", "predator_used", "trait_ids", "trait_cards", "fat_stored",
                        "trait_last_round", "trait_last_turn")
        for field in board_fields:
            self.state[field] = self.state[field][:, :, :2]
            if self.state[field].ndim == 4:
                self.state[field] = self.state[field][:, :, :, :2]
        for field in ("pair_first", "pair_second", "pair_cards", "pair_trait",
                      "pair_last_turn", "pair_mask"):
            self.state[field] = self.state[field][:, :2]
        self.state["discard"] = self.state["discard"][:, :, :4]
        self.state["discard_mask"] = self.state["discard_mask"][:, :, :4]
        state = {name: value.to(device) for name, value in self.state.items()}
        result, waiting, eaten, error = attack_step(
            state, torch.tensor([0.], device=device), torch.tensor([2.], device=device),
            torch.tensor([True], device=device), torch.tensor([True], device=device))
        self.assertFalse(error.cpu().item())
        self.assertFalse(waiting.cpu().item())
        self.assertTrue(eaten.cpu().item())
        self.assertEqual(result["food"][0, 0, 0].cpu().item(), 2)


@unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
class GpuAttackDirectMLTests(unittest.TestCase):
    def test_tail_packs_trait_fields_and_pair_fields_together(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        state, _ = new_games(2, 2, device)
        for name in ("animal_mask", "animal_cards", "food", "light_food", "sleeping",
                     "poisoned", "predator_used", "trait_ids", "trait_cards",
                     "fat_stored", "trait_last_round", "trait_last_turn"):
            state[name] = state[name][:, :, :2]
            if state[name].ndim == 4:
                state[name] = state[name][:, :, :, :3]
        for name in ("pair_first", "pair_second", "pair_cards", "pair_trait",
                     "pair_last_turn", "pair_mask"):
            state[name] = state[name][:, :4]
        for name in ("discard", "discard_mask"):
            state[name] = state[name][:, :, :8]
        tensor = lambda values: torch.tensor(values, dtype=torch.float32, device=device)
        board = torch.arange(4, dtype=torch.float32, device=device).reshape(1, 2, 2, 1)
        slot = torch.arange(3, dtype=torch.float32, device=device)
        target, attacking = board == 2, (board == 0) & (slot == 0)
        state["animal_mask"] = torch.ones_like(state["animal_mask"])
        state["animal_cards"] = (board.squeeze(-1) + 1).expand(2, -1, -1)
        state["trait_ids"] = torch.where(
            target, tensor([10, 19, 2]),
            torch.where(attacking, torch.full_like(board, 18), torch.zeros_like(board))
        ).expand(2, -1, -1, -1)
        state["trait_cards"] = torch.where(
            target, tensor([50, 51, 52]),
            torch.where(attacking, torch.full_like(board, 30), torch.zeros_like(board))
        ).expand(2, -1, -1, -1)
        state["fat_stored"] = (target & (slot == 1)).expand(2, -1, -1, -1)
        state["trait_last_round"] = torch.where(target, slot + 8, -2.).expand(2, -1, -1, -1)
        state["trait_last_turn"] = torch.where(target, slot + 12, -1.).expand(2, -1, -1, -1)
        state["pair_first"] = tensor([[2, 0, 0, 0]] * 2)
        state["pair_second"] = tensor([[3, 1, 0, 0]] * 2)
        state["pair_cards"] = tensor([[99, 100, 0, 0]] * 2)
        state["pair_trait"] = tensor([[3, 11, 0, 0]] * 2)
        state["pair_mask"] = (torch.arange(4, device=device) < 2).unsqueeze(0).expand(2, -1)
        state["defense_attacker"] = tensor([0, 0])
        state["defense_target"] = tensor([2, 2])
        result, success, error = finish_tail(
            state, tensor([2, 3]), tensor([0, 0]), torch.ones(2, dtype=torch.bool, device=device),
            pair_limit=2)
        self.assertTrue(success.all().item())
        self.assertFalse(error.any().item())
        for name, values in (
                ("trait_ids", [[19, 2, 0], [10, 19, 2]]),
                ("trait_cards", [[51, 52, 0], [50, 51, 52]]),
                ("trait_last_round", [[9, 10, 0], [8, 9, 10]]),
                ("trait_last_turn", [[13, 14, 0], [12, 13, 14]])):
            self.assertTrue((result[name][:, 1, 0] == tensor(values)).all().item(), name)
        expected_fat = tensor([[1, 0, 0], [0, 1, 0]]).bool()
        self.assertTrue((result["fat_stored"][:, 1, 0] == expected_fat).all().item())
        self.assertTrue((result["pair_cards"] == tensor([[99, 100, 0, 0],
                                                        [100, 0, 0, 0]])).all().item())
        self.assertTrue((result["pair_first"] == tensor([[2, 0, 0, 0],
                                                        [0, 0, 0, 0]])).all().item())
        self.assertTrue((result["pair_second"] == tensor([[3, 1, 0, 0],
                                                         [1, 0, 0, 0]])).all().item())
        self.assertTrue((result["discard"][:, 1, 0] == tensor([50, 99])).all().item())
        self.assertTrue((result["food"][:, 0, 0] == 1).all().item())
        self.assertTrue(result["animal_mask"].all().item())


if __name__ == "__main__":
    unittest.main()
