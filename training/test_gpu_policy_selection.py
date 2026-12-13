import os
import unittest
from unittest import mock

import torch

from gpu_game import new_games
from gpu_legacy_features import GpuLegacyPolicy
from gpu_observation import observation_extents, observation_limits
from gpu_policy_selection import PerGamePolicies, choose_action, policy_inputs
from structured_policy import StructuredPolicy
from train import Policy


class PreferKind:
    def __init__(self, kind):
        self.kind = kind

    def _encode(self, tensors):
        kind, mask = tensors[12], tensors[-1]
        logits = torch.where(kind == self.kind, torch.ones_like(kind), torch.zeros_like(kind)).float()
        return logits.masked_fill(~mask, -torch.inf), mask, None


class CountingPreferKind(PreferKind):
    def __init__(self, kind):
        super().__init__(kind)
        self.rows_scored = 0

    def _encode(self, tensors):
        self.rows_scored += tensors[0].shape[0]
        return super()._encode(tensors)


@unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
class ActivePolicyRowsDirectMLTests(unittest.TestCase):
    def test_only_active_multiplayer_rows_are_scored(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        for players in (3, 4):
            with self.subTest(players=players):
                state, _ = new_games(players, 4, device)
                state["active_player"] = torch.tensor([players - 1., 0., 1., 1.], device=device)
                learner, opponent = CountingPreferKind(0), CountingPreferKind(3)
                seats = torch.tensor([players - 1, 0, 0, 0], device=device)
                policies = PerGamePolicies(learner, opponent, seats)
                limits = observation_limits(state, (1, 6, 1))
                enabled = torch.tensor([True, False, True, False], device=device)

                _, reference, scores, choices = choose_action(
                    state, policies, "development", limits=limits)
                learner.rows_scored = opponent.rows_scored = 0
                _, available, active_scores, active_choices = choose_action(
                    state, policies, "development", limits=limits, enabled=enabled)

                self.assertEqual((learner.rows_scored, opponent.rows_scored), (1, 1))
                self.assertTrue((available == (reference & enabled)).all().item())
                self.assertTrue(((active_scores == scores) | ~enabled.unsqueeze(-1)).all().item())
                self.assertTrue(((active_choices == choices) | ~enabled).all().item())
                self.assertTrue(((active_scores == -torch.inf) | enabled.unsqueeze(-1)).all().item())


class GpuPolicySelectionTests(unittest.TestCase):
    def setUp(self):
        self.state, _ = new_games(2, 1, "cpu")
        for field in ("animal_mask", "animal_cards", "food", "light_food", "sleeping",
                      "poisoned", "predator_used", "trait_ids", "trait_cards", "fat_stored",
                      "trait_last_round", "trait_last_turn"):
            self.state[field] = self.state[field][:, :, :2]
            if self.state[field].ndim == 4:
                self.state[field] = self.state[field][:, :, :, :2]
        for field in ("pair_first", "pair_second", "pair_cards", "pair_trait",
                      "pair_last_turn", "pair_mask"):
            self.state[field] = self.state[field][:, :2]
        for field in ("hands", "hand_mask", "hand_traits"):
            self.state[field] = self.state[field][:, :, :2]
        self.state["animal_mask"][0, :, 0] = True
        self.state["active_player"] = torch.tensor([1.])
        self.state["hand_mask"][:] = False
        self.state["hand_mask"][0, 1, 0] = True
        self.state["hand_traits"][0, 1, 0] = torch.tensor([1., 0.])

    def test_development_indices_translate_to_original_board(self):
        action, valid, _, _ = choose_action(self.state, PreferKind(1), "development")
        self.assertTrue(valid.item())
        self.assertEqual(action["kind"].item(), 1)
        self.assertEqual(action["card"].item(), 0)
        self.assertEqual(action["first"].item(), 2)
        self.assertEqual(action["second"].item(), -1)

    def test_feeding_attack_and_defense_viewers(self):
        self.state["phase"] = torch.tensor([1.])
        self.state["trait_ids"][0, 1, 0, 0] = 18
        action, valid, _, _ = choose_action(self.state, PreferKind(5), "feeding")
        self.assertTrue(valid.item())
        self.assertEqual(action["kind"].item(), 5)
        self.assertEqual(action["first"].item(), 2)
        self.assertEqual(action["second"].item(), 0)
        self.state["phase"] = torch.tensor([2.])
        self.state["defense_attacker"] = torch.tensor([2.])
        self.state["defense_target"] = torch.tensor([0.])
        self.state["trait_ids"][0, 0, 0, 0] = 5
        action, valid, _, _ = choose_action(self.state, PreferKind(10), "defense")
        self.assertTrue(valid.item())
        self.assertEqual(action["kind"].item(), 10)
        self.assertEqual(action["first"].item(), 0)
        self.assertEqual(action["second"].item(), 2)
        self.assertEqual(action["choice_index"].item(), -1)

    def test_policy_inputs_do_not_expose_opponent_hand_or_deck(self):
        state = {name: torch.cat((value, value.clone()), dim=0) for name, value in self.state.items()}
        state["active_player"] = torch.tensor([0., 1.])
        state["hand_mask"][:] = True
        state["defense_target"] = torch.tensor([0., 2.])
        state["defense_attacker"] = torch.tensor([2., 0.])
        changed = {key: value.clone() for key, value in state.items()}
        changed["hands"][0, 1] = torch.tensor([31., 32.])
        changed["hands"][1, 0] = torch.tensor([33., 34.])
        changed["hand_traits"][0, 1] = torch.tensor([[2., 18.], [3., 19.]])
        changed["hand_traits"][1, 0] = torch.tensor([[5., 0.], [7., 0.]])
        changed["deck"] = changed["deck"].flip(dims=(1,))
        for phase in ("development", "feeding", "defense"):
            first = policy_inputs(state, phase)
            second = policy_inputs(changed, phase)
            for left, right in zip(first[0] + first[1], second[0] + second[1]):
                torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_real_policy_returns_a_legal_sample(self):
        torch.manual_seed(114)
        model = StructuredPolicy().eval()
        with torch.no_grad():
            action, valid, logits, index = choose_action(self.state, model, "development", sample=True)
        self.assertTrue(valid.item())
        self.assertTrue(torch.isfinite(logits[0, index.item()]).item())
        self.assertIn(action["kind"].item(), (0, 1, 3))

    def test_seat_policies_follow_the_active_player(self):
        state = {name: torch.cat((value, value.clone()), dim=0) for name, value in self.state.items()}
        state["active_player"] = torch.tensor([0., 1.])
        state["hand_mask"][0, 0, 0] = True
        state["hand_traits"][0, 0, 0] = torch.tensor([1., 0.])
        first, second = CountingPreferKind(0), CountingPreferKind(1)
        action, valid, _, _ = choose_action(state, (first, second), "development")
        self.assertEqual(valid.tolist(), [True, True])
        self.assertEqual(action["kind"].tolist(), [0, 1])
        self.assertEqual(action["first"][1].item(), 2)
        self.assertEqual(first.rows_scored, 1)
        self.assertEqual(second.rows_scored, 1)

    def test_per_game_policies_select_learner_or_opponent(self):
        state = {name: torch.cat((value, value.clone()), dim=0) for name, value in self.state.items()}
        state["active_player"] = torch.tensor([0., 1.])
        state["stage"][:] = 1
        state["phase"][:] = 1
        state["food_supply"][:] = 3
        state["action_done"][1] = True
        learner, opponent = CountingPreferKind(4), CountingPreferKind(9)
        policies = PerGamePolicies(learner, opponent, torch.tensor([0, 0]))
        action, valid, _, _ = choose_action(state, policies, "feeding")
        self.assertEqual(valid.tolist(), [True, True])
        self.assertEqual(action["kind"].tolist(), [4, 9])
        self.assertEqual(learner.rows_scored, 1)
        self.assertEqual(opponent.rows_scored, 1)

    def test_compact_inputs_preserve_legal_logits_and_defense_slots(self):
        state, _ = new_games(4, 1, "cpu")
        for field in ("animal_mask", "food", "light_food", "sleeping", "poisoned",
                      "predator_used", "trait_ids", "fat_stored", "trait_last_round",
                      "trait_last_turn"):
            state[field] = state[field][:, :, :4]
            if state[field].ndim == 4:
                state[field] = state[field][:, :, :, :4]
        for field in ("hand_mask", "hand_traits"):
            state[field] = state[field][:, :, :12]
        for field in ("pair_first", "pair_second", "pair_trait", "pair_mask"):
            state[field] = state[field][:, :8]
        state["active_player"][:] = 2
        state["hand_mask"][:] = False
        state["hand_mask"][0, 2, 4] = True
        state["hand_traits"][0, 2, 4] = torch.tensor([2., 19.])
        state["animal_mask"][0, 2, :2] = True
        state["animal_mask"][0, 3, 0] = True
        state["trait_ids"][0, 2, 0, :2] = torch.tensor([10., 18.])
        state["pair_first"][0, 2] = 8
        state["pair_second"][0, 2] = 9
        state["pair_trait"][0, 2] = 3
        state["pair_mask"][0, 2] = True
        state["food_supply"][:] = 3
        state["defense_target"][:] = 8
        state["defense_attacker"][:] = 12

        model = StructuredPolicy().eval()
        opponent = GpuLegacyPolicy(Policy().eval())
        extents = [extent.item() for extent in observation_extents(state)]
        limits = observation_limits(state, extents)
        with torch.no_grad():
            for phase, phase_id in (("development", 0), ("feeding", 1), ("defense", 2)):
                with self.subTest(phase=phase):
                    state["phase"][:] = phase_id
                    full = policy_inputs(state, phase)
                    compact = policy_inputs(state, phase, limits)
                    full_mask, compact_mask = full[1][-1], compact[1][-1]
                    self.assertLess(compact_mask.numel(), full_mask.numel())
                    self.assertTrue(compact_mask.any())
                    for left, right in zip(full[1][:-1], compact[1][:-1]):
                        torch.testing.assert_close(left[full_mask], right[compact_mask])
                    for policy in (model, opponent):
                        full_action, _, full_logits, _ = choose_action(state, policy, phase)
                        action, _, logits, _ = choose_action(state, policy, phase, limits=limits)
                        torch.testing.assert_close(full_logits[full_mask], logits[compact_mask])
                        torch.testing.assert_close(full_action, action)
                    if phase == "defense":
                        kinds, slots = compact[-1]
                        self.assertEqual(slots[(kinds == 3) & compact_mask].tolist(), [2])

    def test_per_game_policies_support_three_and_four_players(self):
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count())
                       if torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for device in devices:
            for players in (3, 4):
                with self.subTest(device=str(device), players=players):
                    torch.manual_seed(117)
                    model = StructuredPolicy().eval().to(device)
                    opponent = GpuLegacyPolicy(Policy().eval().to(device))
                    state, _ = new_games(players, players, device)
                    roles = torch.arange(players, dtype=torch.long, device=device)
                    policies = PerGamePolicies(model, opponent, roles)
                    action, valid, _, _ = choose_action(state, policies, "development", sample=True)
                    self.assertTrue(valid.cpu().all().item())
                    self.assertEqual(action["kind"].shape, (players,))
                    self.assertTrue(torch.isfinite(action["kind"].cpu()).all().item())

    def test_only_selected_seat_samples(self):
        state = {name: torch.cat((value, value.clone()), dim=0) for name, value in self.state.items()}
        state["active_player"] = torch.tensor([0., 1.])
        state["hand_mask"][0, 0, 0] = True
        state["hand_traits"][0, 0, 0] = torch.tensor([1., 0.])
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
            model = PreferKind(0)
            _, _, logits, _ = choose_action(device_state, model, "development")
            noise = torch.full_like(logits.cpu(), 0.5)
            for row in (0, 1):
                candidate = (logits.cpu()[row] == 0).nonzero()[0].item()
                noise[row, candidate] = 0.999
            with mock.patch("gpu_policy_selection.torch.rand", return_value=noise.to(device)):
                action, valid, _, _ = choose_action(
                    device_state, model, "development", sample=(True, False))
            self.assertEqual(valid.cpu().tolist(), [True, True])
            self.assertEqual(action["kind"].cpu().tolist(), [1, 0])
        with self.assertRaisesRegex(ValueError, "one boolean per player"):
            choose_action(state, PreferKind(0), "development", sample=(True,))

    def test_graph_and_legacy_seats_can_share_a_batch(self):
        state = {name: torch.cat((value, value.clone()), dim=0) for name, value in self.state.items()}
        state["active_player"] = torch.tensor([0., 1.])
        state["hand_mask"][0, 0, 0] = True
        torch.manual_seed(174)
        models = (StructuredPolicy().eval(), GpuLegacyPolicy(Policy().eval()))
        with torch.no_grad():
            action, valid, logits, index = choose_action(state, models, "development")
        self.assertEqual(valid.tolist(), [True, True])
        self.assertTrue(torch.isfinite(logits[torch.arange(2), index]).all().item())
        self.assertEqual(action["kind"].shape, (2,))

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_directml_inference_matches_gradient_path(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        torch.manual_seed(116)
        cpu_model = StructuredPolicy().eval()
        model = StructuredPolicy().eval().to(device)
        model.load_state_dict(cpu_model.state_dict())
        state = {key: value.clone() for key, value in self.state.items()}
        state["animal_mask"][0, 0, 1] = True
        state["pair_first"][0, 0] = 0
        state["pair_second"][0, 0] = 1
        state["pair_trait"][0, 0] = 3
        state["pair_mask"][0, 0] = True
        state = {key: value.to(device) for key, value in state.items()}
        observation, candidates, *_ = policy_inputs(state, "development")
        self.assertTrue(observation[-1].any().cpu().item())
        with torch.no_grad():
            fast, fast_mask, encoded_fast = model._encode(observation + candidates)
        dense, dense_mask, encoded_dense = model._encode(observation + candidates)
        mask = fast_mask.cpu()
        torch.testing.assert_close(fast.cpu()[mask], dense.detach().cpu()[mask],
                                   rtol=0.002, atol=0.002)
        torch.testing.assert_close(encoded_fast.cpu(), encoded_dense.detach().cpu(), rtol=0.002, atol=0.002)
        cpu_state = {key: value.cpu() for key, value in state.items()}
        cpu_observation, cpu_candidates, *_ = policy_inputs(cpu_state, "development")
        cpu_logits, cpu_mask, cpu_encoded = cpu_model._encode(
            cpu_observation + cpu_candidates)
        torch.testing.assert_close(fast.cpu()[mask], cpu_logits[cpu_mask],
                                   rtol=0.01, atol=0.01)
        torch.testing.assert_close(encoded_fast.cpu(), cpu_encoded,
                                   rtol=0.01, atol=0.01)
        (dense[dense_mask].sum() + encoded_dense.sum()).backward()
        (cpu_logits[cpu_mask].sum() + cpu_encoded.sum()).backward()
        for (name, directml_parameter), (cpu_name, cpu_parameter) in zip(
                model.named_parameters(), cpu_model.named_parameters()):
            self.assertEqual(name, cpu_name)
            self.assertEqual(directml_parameter.grad is None, cpu_parameter.grad is None)
            if directml_parameter.grad is not None:
                torch.testing.assert_close(directml_parameter.grad.cpu(), cpu_parameter.grad,
                                           rtol=0.03, atol=0.003, msg=name)

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_real_policy_on_directml(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        torch.manual_seed(115)
        model = StructuredPolicy().eval().to(device)
        state = {name: value.to(device) for name, value in self.state.items()}
        with torch.no_grad():
            action, valid, logits, index = choose_action(state, model, "development", sample=True)
        self.assertTrue(valid.cpu().item())
        self.assertTrue(torch.isfinite(logits.cpu()[0, index.cpu().item()]).item())
        self.assertIn(action["kind"].cpu().item(), (0, 1, 3))

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_defense_selection_on_directml(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        self.state["phase"] = torch.tensor([2.])
        self.state["defense_attacker"] = torch.tensor([2.])
        self.state["defense_target"] = torch.tensor([0.])
        self.state["trait_ids"][0, 0, 0, 0] = 5
        state = {name: value.to(device) for name, value in self.state.items()}
        action, valid, _, _ = choose_action(state, PreferKind(10), "defense")
        self.assertTrue(valid.cpu().item())
        self.assertEqual(action["kind"].cpu().item(), 10)
        self.assertEqual(action["choice_index"].cpu().item(), -1)


if __name__ == "__main__":
    unittest.main()
