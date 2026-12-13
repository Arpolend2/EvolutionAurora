import os
import unittest
from unittest import mock

import torch

from gpu_observation import ObservationLimits
from gpu_optimizer import GpuAdam
from gpu_match import play_games
from gpu_game import new_games
from gpu_policy_selection import choose_action, policy_inputs
from gpu_rollout import Decision, GpuRollout, POLICY_STATE_FIELDS, decision_loss
from gpu_training import update_target
from structured_policy import StructuredPolicy
from test_gpu_match import SimplePolicy, small_final_game
from train import round_returns, winner_rewards


class GpuRolloutTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_sparse_multiplayer_history_preserves_round_feedback_on_directml(self):
        import torch_directml

        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        for players in (3, 4):
            with self.subTest(players=players):
                state, _ = new_games(players, 64, device)
                row = torch.arange(64, device=device)
                seat = row % players
                enabled = row % 5 != 0
                recorder = GpuRollout(seat)
                viewers = [
                    torch.where(row % 3 == 0, seat, (seat + 1) % players),
                    torch.where(row % 4 == 0, seat, (seat + 1) % players),
                    torch.where(row % 2 == 0, seat, (seat + 1) % players),
                ]
                player_ids = torch.arange(players, device=device)
                scores = [((row.unsqueeze(-1) + player_ids) % players + 1).float(),
                          ((2 * row.unsqueeze(-1) + player_ids + 1) % players + 1).float()]
                for index, phase in enumerate(("development", "feeding", "defense")):
                    current = dict(state)
                    if phase == "defense":
                        current["defense_target"] = (viewers[index] *
                                                     state["animal_mask"].shape[-1]).float()
                    else:
                        current["active_player"] = viewers[index].float()
                    recorder.decision(current, phase, enabled, row + index * 100, trait_extent=0)
                    if index < 2:
                        recorder.round(dict(state, scores=scores[index]), torch.ones_like(enabled))
                winner = torch.where(row % 2 == 0, seat, (seat + 1) % players)
                winners = player_ids == winner.unsqueeze(-1)
                actual = recorder.returns(winners, 0.4, 0.1)
                terminal = torch.where(winner == seat, 1., -1.)
                feedback = []
                for points in scores:
                    mine = points.gather(1, seat.unsqueeze(-1)).squeeze(-1)
                    total = points.sum(dim=-1)
                    relative = (mine - (total - mine) / (players - 1)) / total
                    won = mine == points.max(dim=-1).values
                    feedback.append(0.4 * relative + 0.1 * won.float())
                expected_returns = [terminal + (feedback[0] + feedback[1]) / 2,
                                    terminal + feedback[1] / 2, terminal]
                self.assertEqual(len(actual), 3)
                for index, decision in enumerate(actual):
                    mask = enabled & (viewers[index] == seat)
                    selected = mask.nonzero(as_tuple=True)[0]
                    self.assertTrue(torch.equal(decision.choice, (row + index * 100)[selected]))
                    self.assertTrue(torch.allclose(decision.returns, expected_returns[index][selected]))
                    self.assertEqual(decision.state["animal_mask"].shape[0], selected.numel())

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_long_sparse_history_without_playing_games_on_directml(self):
        import torch_directml

        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        for players in (3, 4):
            with self.subTest(players=players):
                state, _ = new_games(players, 64, device)
                row = torch.arange(64, device=device)
                seat = row % players
                state["active_player"] = seat.float()
                state["feeding_turn"] = torch.zeros_like(state["feeding_turn"])
                state["hand_mask"] = torch.zeros_like(state["hand_mask"])
                limits = ObservationLimits(1, 1, 1)
                _, candidates, *_ = policy_inputs(state, "development", limits)
                self.assertTrue(candidates[-1].any(dim=-1).all().item())
                choice = candidates[-1].float().argmax(dim=-1)
                recorder = GpuRollout(seat)
                for step in range(420):
                    current = dict(state, feeding_turn=state["feeding_turn"] + step)
                    recorder.decision(current, "development",
                                      (row < 16) if step % 2 == 0 else (row >= 60),
                                      choice, limits, trait_extent=0)

                winners = torch.arange(players, device=device) == seat.unsqueeze(-1)
                decisions = recorder.returns(winners)
                self.assertEqual(len(decisions), 420)
                self.assertEqual(sum(event[1]["trait_ids"].numel() for event in recorder.events),
                                 210 * (16 + 4) * players * state["trait_ids"].shape[-2])
                self.assertEqual(decisions[0].state["feeding_turn"].cpu().tolist(), [0.] * 16)
                self.assertEqual(decisions[-1].state["feeding_turn"].cpu().tolist(), [419.] * 4)
                model = StructuredPolicy().to(device)
                loss = update_target(model, GpuAdam(model.parameters()), [decisions[0], decisions[-1]])
                self.assertTrue(torch.isfinite(torch.tensor(loss, device=device)).item())

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_recorded_policy_state_replays_all_phases_on_directml(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        for players in (2, 3, 4):
            state, _ = new_games(players, 64, device)
            capacity = state["animal_mask"].shape[-1]
            animal = torch.arange(capacity, device=device)
            state["animal_mask"] = (animal < 2).expand_as(state["animal_mask"])
            slot = torch.arange(state["trait_ids"].shape[-1], device=device)
            present = state["animal_mask"].unsqueeze(-1) & (slot < 3)
            state["trait_ids"] = torch.where(present, torch.where(slot == 0, 10., slot + 17.), 0)
            target = (players - 1) * capacity
            state["defense_target"] = torch.full_like(state["defense_target"], target)
            state["defense_attacker"] = torch.zeros_like(state["defense_attacker"])
            pair = torch.arange(state["pair_mask"].shape[-1], device=device) == 0
            state["pair_mask"] = pair.expand_as(state["pair_mask"])
            for name, value in (("pair_first", target), ("pair_second", target + 1),
                                ("pair_trait", 3)):
                state[name] = torch.where(pair, torch.full_like(state[name], value), 0)
            row_ids = torch.arange(64, device=device)
            learner_rows = (row_ids == 3) | (row_ids == 15) | (row_ids == 54)
            opponent = torch.full_like(row_ids, 1)
            viewer = torch.where(learner_rows, 0, opponent)
            state["active_player"] = viewer.float()
            state["defense_target"] = torch.where(learner_rows, target, 0).float()
            state["defense_attacker"] = torch.where(learner_rows, 0, target).float()
            learner = torch.where(learner_rows, viewer, 0)
            enabled = row_ids != 15
            choice = row_ids.long()
            selected = torch.tensor([3, 54], device=device)
            for phase in ("development", "feeding", "defense"):
                with self.subTest(players=players, phase=phase):
                    if phase == "defense":
                        learner = torch.where(learner_rows, players - 1, opponent)
                    recorder = GpuRollout(learner)
                    recorder.decision(state, phase, torch.zeros_like(enabled), choice, trait_extent=3)
                    self.assertEqual(recorder.events, [])
                    recorder.decision(state, phase, enabled, choice, trait_extent=3)
                    replay_state = recorder.events[-1][1]
                    self.assertEqual(set(replay_state), set(POLICY_STATE_FIELDS))
                    self.assertNotIn("trait_cards", replay_state)
                    self.assertEqual(replay_state["trait_ids"].shape[0], 2)
                    self.assertEqual(replay_state["trait_ids"].shape[-1], 4)
                    self.assertTrue(replay_state["trait_ids"].is_contiguous())
                    winning_seat = torch.where(row_ids == 3, learner, (learner + 1) % players)
                    winners = torch.arange(players, device=device) == winning_seat.unsqueeze(-1)
                    decision, = recorder.returns(winners)
                    self.assertEqual(decision.choice.cpu().tolist(), [3, 54])
                    self.assertEqual(decision.returns.cpu().tolist(), [1., -1.])
                    expected = policy_inputs(
                        {name: value.index_select(0, selected) for name, value in state.items()}, phase)
                    actual = policy_inputs(replay_state, phase, None, recorder.events[-1][-1])
                    for expected_group, actual_group in zip(expected[:2], actual[:2]):
                        for left, right in zip(expected_group, actual_group):
                            self.assertTrue((left == right).all().item())
                    if phase == "defense":
                        for left, right in zip(expected[-1], actual[-1]):
                            self.assertTrue((left == right).all().item())
                        kind, _, _, _, _, _, legal = actual[1]
                        self.assertTrue(((kind == 12) & (actual[-1][0] == 3) & legal).any().item())

    def test_round_feedback_matches_existing_trainer(self):
        state, _ = small_final_game()
        state = {key: torch.cat((value, value.clone()), dim=0) for key, value in state.items()}
        state["active_player"] = torch.tensor([0., 0.])
        defense = dict(state)
        defense["active_player"] = torch.tensor([1., 1.])
        defense["defense_target"] = torch.tensor([0., 0.])
        recorder = GpuRollout(0)
        both = torch.tensor([True, True])
        first = torch.tensor([True, False])
        recorder.decision(state, "development", both, torch.tensor([4, 5]))

        def finish(scores, counts, enabled):
            current = dict(state)
            current["scores"] = torch.tensor(scores, dtype=torch.float32)
            current["discard_mask"] = torch.arange(2).view(1, 1, -1) < torch.tensor(counts).unsqueeze(-1)
            recorder.round(current, enabled)

        finish([[5, 2], [0, 0]], [[0, 0], [1, 1]], both)
        recorder.decision(defense, "defense", both, torch.tensor([6, 7]))
        finish([[2, 4], [3, 3]], [[0, 0], [2, 1]], both)
        recorder.decision(state, "feeding", first, torch.tensor([8, 9]))
        finish([[1, 3], [0, 0]], [[0, 0], [0, 0]], first)
        winners = torch.tensor([[True, False], [False, True]])
        decisions = recorder.returns(winners, round_weight=0.7, round_win_weight=0.3)
        self.assertEqual([decision.choice.tolist() for decision in decisions],
                         [[4, 5], [6, 7], [8]])
        events = [
            [(1, [5, 2], [True, False]), (2, [2, 4], [False, True]),
             (3, [1, 3], [False, True])],
            [(1, [0, 0], [True, True]), (2, [3, 3], [True, False])],
        ]
        for row in (0, 1):
            selected = [decision for decision in decisions if decision.mask.numel() > row]
            trajectory = [(None, 0, 0, -1)] * len(selected)
            expected = round_returns(trajectory, events[row], winner_rewards(winners[row].tolist()),
                                     0.7, 0.3)
            torch.testing.assert_close(torch.stack([decision.returns[row] for decision in selected]),
                                       torch.tensor([item[-1] for item in expected]))

    def test_actual_match_records_replayable_decisions(self):
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count())
                       if torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for device in devices:
            state, catalog = small_final_game()
            state["first_player"][:] = 0
            state["active_player"][:] = 0
            state = {key: value.to(device) for key, value in state.items()}
            recorder = GpuRollout(0)
            graph = StructuredPolicy().eval().to(device)
            result, winners = play_games(state, catalog.to(device), SimplePolicy(), 30,
                                         recorder=recorder)
            self.assertTrue(result["game_finished"].cpu().item())
            decisions = recorder.returns(winners, round_weight=0.7, round_win_weight=0.3)
            phases = set()
            for decision in decisions:
                if decision.mask.cpu().item():
                    phases.add(decision.phase)
                    _, valid, _, choice = choose_action(
                        decision.state, SimplePolicy(), decision.phase, limits=decision.limits)
                    self.assertTrue(valid.cpu().item())
                    self.assertEqual(choice.cpu().item(), decision.choice.cpu().item())
                    observation, candidates, *_ = policy_inputs(
                        decision.state, decision.phase, decision.limits)
                    with torch.no_grad():
                        logits, mask, encoded = graph._encode(observation + candidates)
                        value = graph.value_head(encoded)
                    self.assertTrue(mask.cpu()[0, choice.cpu().item()].item())
                    self.assertTrue(torch.isfinite(logits.cpu()[0, choice.cpu().item()]).item())
                    self.assertTrue(torch.isfinite(value.cpu()).all().item())
                    self.assertEqual(decision.returns.cpu().item(), 0.)
                    with torch.no_grad():
                        loss = decision_loss(graph, decision).cpu()
                    distribution = torch.distributions.Categorical(logits=logits.cpu()[0])
                    predicted = value.cpu().item()
                    expected = (-distribution.log_prob(choice.cpu()[0]) * -predicted -
                                0.01 * distribution.entropy() + 0.5 * predicted ** 2)
                    torch.testing.assert_close(loss, expected, rtol=1e-5, atol=1e-5)
            self.assertEqual(phases, {"development", "feeding"})

    def test_loss_handles_inactive_rows_without_legal_actions(self):
        class Policy:
            def _encode(self, _):
                mask = torch.tensor([[True, True], [False, False]])
                logits = torch.tensor([[0.2, 0.7], [-torch.inf, -torch.inf]])
                return logits, mask, torch.tensor([[0.3], [0.]])

            def value_head(self, encoded):
                return encoded

        decision = Decision({}, "feeding", torch.tensor([True, False]),
                            torch.tensor([1, 0]), torch.tensor([1., 0.]))
        with mock.patch("gpu_rollout.policy_inputs", return_value=((), ())):
            loss = decision_loss(Policy(), decision)
            self.assertTrue(torch.isfinite(loss).item())
            illegal = Decision({}, "feeding", torch.tensor([True, False]),
                               torch.tensor([3, 0]), torch.tensor([1., 0.]))
            with self.assertRaisesRegex(ValueError, "not a legal"):
                decision_loss(Policy(), illegal)

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_loss_gradients_match_cpu_without_updating_weights(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        torch.manual_seed(301)
        cpu_model = StructuredPolicy().eval()
        gpu_model = StructuredPolicy().eval()
        gpu_model.load_state_dict(cpu_model.state_dict())
        gpu_model = gpu_model.to(device)
        state, _ = small_final_game(two_cards=True)
        state["active_player"][:] = 0
        with torch.no_grad():
            _, valid, _, choice = choose_action(state, cpu_model, "development")
        self.assertTrue(valid.item())
        cpu_decision = Decision(state, "development", torch.tensor([True]), choice, torch.tensor([0.6]))
        gpu_decision = Decision({key: value.to(device) for key, value in state.items()},
                                "development", cpu_decision.mask.to(device),
                                cpu_decision.choice.to(device), cpu_decision.returns.to(device))
        cpu_loss = decision_loss(cpu_model, cpu_decision)
        gpu_loss = decision_loss(gpu_model, gpu_decision)
        cpu_loss.backward()
        gpu_loss.backward()
        torch.testing.assert_close(gpu_loss.cpu(), cpu_loss, rtol=2e-3, atol=2e-3)
        for (cpu_name, cpu_parameter), (gpu_name, gpu_parameter) in zip(
                cpu_model.named_parameters(), gpu_model.named_parameters()):
            self.assertEqual(cpu_name, gpu_name)
            self.assertEqual(cpu_parameter.grad is None, gpu_parameter.grad is None)
            if cpu_parameter.grad is not None:
                torch.testing.assert_close(gpu_parameter.grad.cpu(), cpu_parameter.grad,
                                           rtol=3e-2, atol=3e-3, msg=cpu_name)

    def test_missing_round_feedback_fails_explicitly(self):
        with self.assertRaisesRegex(ValueError, "round feedback is missing"):
            GpuRollout(0).returns(torch.tensor([[True, False]]), round_weight=1)

    def test_recording_cannot_start_after_first_round(self):
        state, catalog = small_final_game()
        state["round"][:] = 2
        with self.assertRaisesRegex(ValueError, "first round"):
            play_games(state, catalog, SimplePolicy(), 30, recorder=GpuRollout(0))

    def test_inconsistent_batch_is_rejected(self):
        state, _ = small_final_game()
        recorder = GpuRollout(0)
        recorder.decision(state, "development", torch.tensor([True]), torch.tensor([0]))
        with self.assertRaisesRegex(ValueError, "match the trajectory"):
            recorder.returns(torch.tensor([[True, False], [False, True]]))

    def test_round_feedback_for_second_seat(self):
        state, _ = small_final_game()
        state = {key: torch.cat((value, value.clone()), dim=0) for key, value in state.items()}
        state["active_player"] = torch.tensor([1., 1.])
        state["scores"] = torch.tensor([[7., 2.], [4., 4.]])
        state["discard_mask"][1, 1, 0] = True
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
            enabled = torch.tensor([True, True]).to(device)
            recorder = GpuRollout(1)
            recorder.decision(device_state, "feeding", enabled, torch.tensor([0, 0]).to(device))
            recorder.round(device_state, enabled)
            winners = torch.tensor([[False, True], [True, False]])
            actual = recorder.returns(winners.to(device), 0.7, 0.3)[0].returns.cpu()
            expected = []
            for row, scores in enumerate(([7, 2], [4, 4])):
                round_winners = ([True, False] if row == 0 else [False, True])
                value = round_returns([(None, 0, 1, -1)], [(1, scores, round_winners)],
                                      winner_rewards(winners[row].tolist()), 0.7, 0.3)
                expected.append(value[0][-1])
            torch.testing.assert_close(actual, torch.tensor(expected))


if __name__ == "__main__":
    unittest.main()
