import os
import unittest

import torch

from gpu_feeding_turns import pass_feeding
from gpu_game import complete_round, development_step, new_games
from gpu_observation import build_observation, to_board_index, to_observation_index


class GpuGameTests(unittest.TestCase):
    def test_passing_resets_on_change_and_starts_next_round(self):
        state, catalog = new_games(2, 1, "cpu")
        state["first_player"] = torch.tensor([0.])
        state["active_player"] = torch.tensor([0.])
        state["stage"] = torch.tensor([1.])
        state["phase"] = torch.tensor([1.])
        state["feeding_turn"] = torch.tensor([1.])
        state["turn_changed"] = torch.tensor([True])
        allowed = torch.tensor([True])
        for expected in (0, 1, 2):
            state, success, error = pass_feeding(state, allowed, allowed)
            self.assertTrue(success.item())
            self.assertFalse(error.item())
            self.assertEqual(state["consecutive_passes"].item(), expected)
        self.assertEqual(state["stage"].item(), 2)
        self.assertEqual(state["feeding_turn"].item(), 3)
        old_count = state["deck_count"].item()
        state, winners, success, error = complete_round(state, catalog, allowed)
        self.assertTrue(success.item())
        self.assertFalse(error.item())
        self.assertFalse(winners.any().item())
        self.assertEqual(state["stage"].item(), 0)
        self.assertEqual(state["round"].item(), 2)
        self.assertEqual(state["active_player"].item(), 1)
        self.assertEqual(state["deck_count"].item(), old_count - 2)

    def test_final_round_ends_without_deal(self):
        state, catalog = new_games(2, 1, "cpu")
        state["stage"] = torch.tensor([2.])
        state["final_round"] = torch.tensor([True])
        count = state["deck_count"].clone()
        state, winners, success, error = complete_round(state, catalog, torch.tensor([True]))
        self.assertTrue(success.item())
        self.assertFalse(error.item())
        self.assertEqual(winners.tolist(), [[True, True]])
        self.assertTrue(state["game_finished"].item())
        self.assertEqual(state["stage"].item(), 3)
        self.assertEqual(state["round"].item(), 1)
        torch.testing.assert_close(state["deck_count"], count)

    def test_board_indices_follow_observer_rotation(self):
        state, _ = new_games(2, 1, "cpu")
        state["animal_mask"][0, 0, :2] = True
        state["animal_mask"][0, 1, 0] = True
        capacity = state["animal_mask"].shape[-1]
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count())
                       if torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for device in devices:
            device_state = {key: value.to(device) for key, value in state.items()}
            observation, _, board_map = build_observation(
                device_state, torch.tensor([1.], device=device), return_board_map=True)
            mask = observation[9]
            self.assertEqual(board_map[0, :3].cpu().tolist(), [capacity, 0, 1])
            for observed, board in enumerate((capacity, 0, 1, -1)):
                actual = to_board_index(torch.tensor([observed], device=device), board_map, mask)
                self.assertEqual(actual.cpu().item(), board)
                self.assertEqual(to_observation_index(actual, board_map, mask).cpu().item(),
                                 observed if board != -1 else -1)

    def test_initial_deal_and_development_transition(self):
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
                state, catalog = new_games(2, 1, device)
                state["first_player"] = torch.zeros_like(state["first_player"])
                state["active_player"] = torch.zeros_like(state["active_player"])
                self.assertEqual(state["hand_mask"].sum().cpu().item(), 12)
                self.assertEqual(state["deck_count"].cpu().item(), state["deck"].shape[1] - 12)
                original_card = state["hands"][0, 0, 0].cpu().item()
                card_traits = state["hand_traits"][0, 0, 0].cpu()
                torch.testing.assert_close(card_traits, catalog[int(original_card)].cpu())

                def apply(current, kind, legal=True, dice=(3, 5)):
                    val = lambda x: torch.tensor([x], dtype=torch.float32, device=device)
                    return development_step(current, val(kind), val(0), val(0), val(0), val(0),
                                            torch.tensor([legal], device=device),
                                            torch.tensor([True], device=device),
                                            torch.tensor([dice], dtype=torch.float32, device=device))

                state, active, error = apply(state, 0)
                self.assertTrue(active.cpu().item())
                self.assertFalse(error.cpu().item())
                self.assertEqual(state["animal_cards"][0, 0, 0].cpu().item(), original_card)
                self.assertEqual(state["hand_mask"][0, 0].sum().cpu().item(), 5)
                self.assertEqual(state["active_player"].cpu().item(), 1)
                state, _, _ = apply(state, 3)
                self.assertEqual(state["active_player"].cpu().item(), 0)
                before = state
                rejected, active, error = apply(state, 3, dice=(0, 5))
                self.assertTrue(error.cpu().item())
                self.assertFalse(active.cpu().item())
                for key in state:
                    if key != "error":
                        torch.testing.assert_close(rejected[key].cpu(), before[key].cpu())
                state, active, error = apply(state, 3)
                self.assertTrue(active.cpu().item())
                self.assertFalse(error.cpu().item())
                self.assertEqual(state["stage"].cpu().item(), 1)
                self.assertEqual(state["food_supply"].cpu().item(), 5)
                self.assertEqual(state["feeding_turn"].cpu().item(), 1)
                self.assertEqual(state["active_player"].cpu().item(), 0)
                rejected, active, error = apply(state, 3)
                self.assertTrue(error.cpu().item())
                self.assertFalse(active.cpu().item())
                self.assertEqual(rejected["stage"].cpu().item(), 1)


if __name__ == "__main__":
    unittest.main()
