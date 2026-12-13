import os
import unittest
from unittest import mock

import torch

from gpu_decision_step import decision_step
from gpu_attack_game import attack_step
from gpu_policy_selection import choose_action
import test_gpu_policy_selection as fixtures


class GpuDecisionStepTests(unittest.TestCase):
    def test_mixed_feed_and_pass_keep_attack_rows_disabled(self):
        fixture = fixtures.GpuPolicySelectionTests()
        fixture.setUp()
        state = {name: torch.cat((value, value.clone()), dim=0) for name, value in fixture.state.items()}
        state["stage"][:] = 1
        state["phase"][:] = 1
        state["food_supply"][:] = 3
        state["action_done"][1] = True
        feed = choose_action(state, fixtures.PreferKind(4), "feeding")
        passing = choose_action(state, fixtures.PreferKind(9), "feeding")
        rows = torch.tensor([True, False])
        actions = {key: torch.where(rows, feed[0][key], passing[0][key]) for key in feed[0]}
        selected = (actions, rows | ~rows, feed[2], feed[3])
        with mock.patch("gpu_decision_step.choose_action", return_value=selected), \
                mock.patch("gpu_decision_step.attack_step", wraps=attack_step) as attack:
            result, _, success, error, _, _ = decision_step(
                state, fixtures.PreferKind(4), "feeding", torch.tensor([True, True]),
                torch.tensor([[2., 3.], [2., 3.]]), torch.tensor([1., 1.]))
        self.assertEqual(attack.call_count, 0)
        self.assertEqual(success.tolist(), [True, True])
        self.assertFalse(error.any().item())
        self.assertEqual(result["food"][0, 1, 0].item(), 1)
        self.assertEqual(result["consecutive_passes"][1].item(), state["consecutive_passes"][1].item() + 1)
        self.assertEqual(result["feeding_turn"][1].item(), state["feeding_turn"][1].item() + 1)

    def test_mixed_feed_pass_attack_and_disabled(self):
        fixture = fixtures.GpuPolicySelectionTests()
        fixture.setUp()
        state = {name: torch.cat([value] * 4, dim=0) for name, value in fixture.state.items()}
        state["stage"][:] = 1
        state["phase"][:] = 1
        state["food_supply"][:] = 3
        state["action_done"][1] = True
        state["trait_ids"][2, 1, 0, 0] = 18
        state["trait_cards"][2, 1, 0, 0] = 3
        selected = [choose_action(state, fixtures.PreferKind(kind), "feeding")
                    for kind in (4, 9, 5, 4)]
        actions = {key: torch.stack([selected[row][0][key][row] for row in range(4)])
                   for key in selected[0][0]}
        self.assertEqual(actions["kind"].tolist(), [4, 9, 5, 4])
        chosen = (actions, torch.ones(4, dtype=torch.bool), selected[0][2], selected[0][3])
        with mock.patch("gpu_decision_step.choose_action", return_value=chosen):
            result, _, success, error, _, _ = decision_step(
                state, fixtures.PreferKind(4), "feeding", torch.tensor([True, True, True, False]),
                torch.tensor([[2., 3.]] * 4), torch.ones(4))
        self.assertEqual(success.tolist(), [True, True, True, False])
        self.assertFalse(error.any().item())
        self.assertEqual(result["food"][0, 1, 0].item(), 1)
        self.assertEqual(result["consecutive_passes"][1].item(), 1)
        self.assertFalse(result["animal_mask"][2, 0, 0].item())
        for name in state:
            torch.testing.assert_close(result[name][3], state[name][3])

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_feeding_decision_on_directml(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        fixture = fixtures.GpuPolicySelectionTests()
        fixture.setUp()
        fixture.state["stage"] = torch.tensor([1.])
        fixture.state["phase"] = torch.tensor([1.])
        fixture.state["food_supply"] = torch.tensor([3.])
        state = {name: value.to(device) for name, value in fixture.state.items()}
        state, action, success, error, _, _ = decision_step(
            state, fixtures.PreferKind(4), "feeding", torch.tensor([True], device=device),
            torch.tensor([[2., 3.]], device=device), torch.tensor([1.], device=device))
        self.assertTrue(success.cpu().item())
        self.assertFalse(error.cpu().item())
        self.assertEqual(action["kind"].cpu().item(), 4)
        self.assertEqual(state["food"][0, 1, 0].cpu().item(), 1)

    def test_attack_and_defense_decisions(self):
        fixture = fixtures.GpuPolicySelectionTests()
        fixture.setUp()
        state = fixture.state
        state["stage"] = torch.tensor([1.])
        state["phase"] = torch.tensor([1.])
        state["trait_ids"][0, 1, 0, 0] = 18
        state["trait_cards"][0, 1, 0, 0] = 3
        state["trait_ids"][0, 0, 0, 0] = 5
        state["trait_cards"][0, 0, 0, 0] = 4
        args = (torch.tensor([True]), torch.tensor([[2., 3.]]), torch.tensor([6.]))
        state, action, success, error, _, _ = decision_step(
            state, fixtures.PreferKind(5), "feeding", *args)
        self.assertTrue(success.item())
        self.assertFalse(error.item())
        self.assertEqual(action["kind"].item(), 5)
        self.assertEqual(state["phase"].item(), 2)
        state, action, success, error, _, _ = decision_step(
            state, fixtures.PreferKind(10), "defense", *args)
        self.assertTrue(success.item())
        self.assertFalse(error.item())
        self.assertEqual(action["kind"].item(), 10)
        self.assertEqual(state["stage"].item(), 1)
        self.assertTrue(state["animal_mask"][0, 0, 0].item())
        self.assertEqual(state["defense_attacker"].item(), -1)

    def test_development_and_feeding_decisions(self):
        fixture = fixtures.GpuPolicySelectionTests()
        fixture.setUp()
        state = fixture.state
        state["animal_mask"][:] = False
        state["animal_cards"][:] = 0
        state["first_player"] = torch.tensor([1.])
        state["active_player"] = torch.tensor([1.])
        state["hand_mask"][0, 0, 0] = True
        dice = torch.tensor([[3., 1.]])
        roll = torch.tensor([2.])
        enabled = torch.tensor([True])

        def step(current, phase, kind):
            result, action, success, error, _, _ = decision_step(
                current, fixtures.PreferKind(kind), phase, enabled, dice, roll)
            self.assertTrue(success.item())
            self.assertFalse(error.item())
            self.assertEqual(action["kind"].item(), kind)
            return result

        state = step(state, "development", 0)
        self.assertEqual(state["active_player"].item(), 0)
        state = step(state, "development", 3)
        self.assertEqual(state["stage"].item(), 1)
        self.assertEqual(state["food_supply"].item(), 5)
        state = step(state, "feeding", 4)
        self.assertEqual(state["food"][0, 1, 0].item(), 1)
        for _ in range(3):
            state = step(state, "feeding", 9)
        self.assertEqual(state["stage"].item(), 2)


if __name__ == "__main__":
    unittest.main()
