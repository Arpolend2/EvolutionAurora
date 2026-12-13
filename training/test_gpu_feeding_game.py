import os
import unittest

import torch

from gpu_feeding_game import feeding_step
from gpu_game import new_games


class GpuFeedingGameTests(unittest.TestCase):
    def setUp(self):
        self.state, _ = new_games(2, 1, "cpu")
        self.state["stage"] = torch.tensor([1.])
        self.state["active_player"] = torch.tensor([0.])
        self.state["round"] = torch.tensor([1.])
        self.state["feeding_turn"] = torch.tensor([1.])
        self.state["food_supply"] = torch.tensor([4.])
        self.state["animal_mask"][0, 0, 0] = True
        self.state["animal_mask"][0, 1, 0] = True

    def act(self, kind, first=0, second=0, trait=0, amount=0, light=False, legal=True):
        value = lambda x: torch.tensor([x], dtype=torch.float32)
        return feeding_step(self.state, value(kind), value(first), value(second), value(trait),
                            value(amount), torch.tensor([light]), torch.tensor([legal]),
                            torch.tensor([True]))

    def test_feed_and_invalid_action(self):
        state, success, error = self.act(4)
        self.assertTrue(success.item())
        self.assertFalse(error.item())
        self.assertEqual(state["food"][0, 0, 0].item(), 1)
        self.assertEqual(state["food_supply"].item(), 3)
        self.assertTrue(state["action_done"].item())
        self.assertTrue(state["turn_changed"].item())
        rejected, success, error = self.act(4, legal=False)
        self.assertFalse(success.item())
        self.assertTrue(error.item())
        for key in self.state:
            if key != "error":
                torch.testing.assert_close(rejected[key], self.state[key])

    def test_disabled_batch_row_is_unchanged(self):
        state = {name: torch.cat((value, value.clone()), dim=0)
                 for name, value in self.state.items()}
        vals = torch.tensor([4., 4.])
        zeros = torch.zeros(2)
        result, success, error = feeding_step(
            state, vals, zeros, zeros, zeros, zeros, torch.zeros(2, dtype=torch.bool),
            torch.ones(2, dtype=torch.bool), torch.tensor([True, False]))
        self.assertEqual(success.tolist(), [True, False])
        self.assertFalse(error.any().item())
        for name in state:
            torch.testing.assert_close(result[name][1], state[name][1])

    def test_mixed_actions_and_disabled_rows(self):
        state = {name: torch.cat([value] * 6, dim=0) for name, value in self.state.items()}
        state["trait_ids"][1, 0, 0, 0] = 12
        state["trait_ids"][2, 0, 0, 0] = 19
        state["fat_stored"][2, 0, 0, 0] = True
        state["trait_ids"][3, 0, 0, 0] = 9
        state["trait_ids"][3, 1, 0, 0] = 2
        state["food"][3, 1, 0] = 1
        target = state["animal_mask"].shape[-1]
        kinds = torch.tensor([4., 6., 7., 8., 4., 4.])
        first = torch.zeros(6)
        second = torch.tensor([0., 0., 0., float(target), 0., 0.])
        trait = torch.tensor([0., 12., 0., 0., 0., 0.])
        amount = torch.tensor([0., 0., 1., 0., 0., 0.])
        legal = torch.tensor([True, True, True, True, True, False])
        enabled = torch.tensor([True, True, True, True, False, True])
        devices = ["cpu"]
        if os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"):
            import torch_directml
            name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
            matches = [i for i in range(torch_directml.device_count())
                       if torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for device in devices:
            batch = {name: value.to(device) for name, value in state.items()}
            result, success, error = feeding_step(
                batch, *(value.to(device) for value in (kinds, first, second, trait, amount)),
                torch.zeros(6, dtype=torch.bool, device=device), legal.to(device), enabled.to(device))
            self.assertEqual(success.cpu().tolist(), [True, True, True, True, False, False])
            self.assertEqual(error.cpu().tolist(), [False, False, False, False, False, True])
            self.assertEqual(result["food"][:, 0, 0].cpu().tolist(), [1., 0., 1., 1., 0., 0.])
            self.assertEqual(result["food"][3, 1, 0].cpu().item(), 0)
            self.assertEqual(result["food_supply"].cpu().tolist(), [3., 3., 4., 4., 4., 4.])
            self.assertEqual(result["trait_last_turn"][1, 0, 0, 0].cpu().item(), 1)
            self.assertFalse(result["fat_stored"][2, 0, 0, 0].cpu().item())
            for name in state:
                if name != "error":
                    torch.testing.assert_close(result[name][4].cpu(), state[name][4])
                    torch.testing.assert_close(result[name][5].cpu(), state[name][5])

    def test_stomp_fat_and_piracy(self):
        self.state["trait_ids"][0, 0, 0, 0] = 12
        state, success, error = self.act(6, trait=12)
        self.assertTrue(success.item())
        self.assertFalse(error.item())
        self.assertEqual(state["food_supply"].item(), 3)
        self.assertEqual(state["trait_last_turn"][0, 0, 0, 0].item(), 1)

        self.state["trait_ids"][0, 0, 0, 0] = 19
        self.state["fat_stored"][0, 0, 0, 0] = True
        state, success, error = self.act(7, amount=1)
        self.assertTrue(success.item())
        self.assertFalse(error.item())
        self.assertEqual(state["food"][0, 0, 0].item(), 1)
        self.assertFalse(state["fat_stored"][0, 0, 0, 0].item())
        self.assertTrue(state["action_done"].item())

        self.state["trait_ids"][0, 0, 0, 0] = 9
        self.state["fat_stored"][0, 0, 0, 0] = False
        self.state["trait_ids"][0, 1, 0, 0] = 2
        self.state["food"][0, 1, 0] = 1
        target = self.state["animal_mask"].shape[-1]
        state, success, error = self.act(8, second=target)
        self.assertTrue(success.item())
        self.assertFalse(error.item())
        self.assertEqual(state["food"][0, 0, 0].item(), 1)
        self.assertEqual(state["food"][0, 1, 0].item(), 0)
        self.assertEqual(state["trait_last_round"][0, 0, 0, 0].item(), 1)

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_feed_on_directml(self):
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
        state = {name: value.to(device) for name, value in self.state.items()}
        vals = lambda x: torch.tensor([x], dtype=torch.float32, device=device)
        result, success, error = feeding_step(
            state, vals(4), vals(0), vals(0), vals(0), vals(0),
            torch.tensor([False], device=device), torch.tensor([True], device=device),
            torch.tensor([True], device=device))
        self.assertTrue(success.cpu().item())
        self.assertFalse(error.cpu().item())
        self.assertEqual(result["food"][0, 0, 0].cpu().item(), 1)
        self.assertEqual(result["food_supply"].cpu().item(), 3)


if __name__ == "__main__":
    unittest.main()
