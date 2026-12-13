import json
import os
import random
import subprocess
import unittest
from pathlib import Path

import torch

from gpu_game import new_games
from gpu_observation import (build_observation, observation_extents, to_board_index,
                             to_observation_index)
from simulator_process import simulator_launch
from structured_policy import _collate


class PackedObservationTests(unittest.TestCase):
    def test_sparse_board_keeps_fields_and_pair_endpoints_aligned_after_rotation(self):
        state, _ = new_games(3, 1, "cpu")
        capacity = state["animal_mask"].shape[-1]
        state["animal_mask"][0, 0, 4] = True
        state["animal_mask"][0, 2, [1, 3]] = True
        state["pair_first"][0, 0] = 2 * capacity + 1
        state["pair_second"][0, 0] = 2 * capacity + 3
        state["pair_trait"][0, 0] = 8
        state["pair_mask"][0, 0] = True
        state["food"][0, 2, 1] = 2
        state["light_food"][0, 2, 1] = 1
        state["sleeping"][0, 2, 1] = True
        state["poisoned"][0, 2, 1] = True
        state["predator_used"][0, 2, 1] = True
        state["trait_ids"][0, 2, 1, :3] = torch.tensor([19., 9., 12.])
        state["fat_stored"][0, 2, 1, 0] = True
        state["trait_last_round"][0, 2, 1, 1] = state["round"][0]
        state["trait_last_turn"][0, 2, 1, 2] = state["feeding_turn"][0]
        state["hand_traits"][0, 2, 0] = torch.tensor([8., 19.])
        viewer = torch.tensor([2.])
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count()) if
                       torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for device in devices:
            with self.subTest(device=str(device)):
                observation, traits, board_map = build_observation(
                    {key: value.to(device) for key, value in state.items()},
                    viewer.to(device), return_board_map=True)
                self.assertEqual(board_map[0, :3].cpu().tolist(),
                                 [2 * capacity + 1, 2 * capacity + 3, 4])
                self.assertEqual(observation[8][0, :3].cpu().tolist(), [0, 0, 1])
                self.assertEqual(observation[10][0, 0].cpu().tolist(), [0, 1, 8])
                self.assertTrue(observation[11][0, 0].cpu().item())
                self.assertEqual(traits[0, 0, :3].cpu().tolist(), [19., 9., 12.])
                self.assertEqual(observation[4][0, 0].cpu().tolist(), [8, 19])
                torch.testing.assert_close(observation[6][0, 0].cpu(), torch.tensor(
                    [0.4, 0.2, 0.2, 1., 1., 1., 0.3, 0.2, 1., 1., 0., 1.]))

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_extents_report_occupied_prefix_lengths_on_directml(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count()) if
                   torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        state, _ = new_games(2, 2, device)
        # DirectML silently ignores in-place slice writes into boolean tensors.
        row = torch.arange(2, device=device).view(2, 1, 1) == 0
        player = torch.arange(2, device=device).view(1, 2, 1) == 1
        slot = torch.arange(state["animal_mask"].shape[-1], device=device).view(1, 1, -1)
        state["animal_mask"] = row & player & (slot < 3)
        card = torch.arange(state["hand_mask"].shape[-1], device=device).view(1, 1, -1)
        state["hand_mask"] = row & player & (card == 9)
        pair = torch.arange(state["pair_mask"].shape[-1], device=device).view(1, -1)
        state["pair_mask"] = row.view(2, 1) & (pair == 1)
        extents = torch.stack(observation_extents(state), dim=-1).cpu().tolist()
        self.assertEqual(extents, [[3., 10., 2.], [0., 0., 0.]])


@unittest.skipUnless(os.environ.get("EVOLUTION_SIMULATOR_EXE"), "native simulator not configured")
class GpuObservationTests(unittest.TestCase):
    def test_observations_match_native_games_without_hidden_hands(self):
        executable = Path(os.environ["EVOLUTION_SIMULATOR_EXE"]).resolve()
        rng = random.Random(88331)
        examples = {2: [], 3: [], 4: []}
        for players in examples:
            command, env = simulator_launch(executable, 0, 5, players)
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, encoding="utf-8", env=env)
            try:
                for line in process.stdout:
                    message = json.loads(line)
                    if message["type"] != "decision":
                        continue
                    if len(examples[players]) < 100:
                        examples[players].append(message)
                    choice = rng.randrange(len(message["actions"]))
                    process.stdin.write(f"{choice}\n")
                    process.stdin.flush()
                self.assertEqual(process.wait(), 0, process.stderr.read())
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                process.stdin.close()
                process.stdout.close()
                process.stderr.close()
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count()) if
                       torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for players, batch_data in examples.items():
            self.assertGreater(len(batch_data), 10)
            for start in range(0, len(batch_data), 16):
                group = batch_data[start:start + 16]
                state, viewer = self._reconstruct(group, players)
                expected = _collate(group, "cpu")[:12]
                for device in devices:
                    gpu_state = {key: value.to(device) for key, value in state.items()}
                    gpu_viewer = viewer.to(device)
                    actual, _, board_map = build_observation(
                        gpu_state, gpu_viewer, return_board_map=True)
                    for index, (got, want) in enumerate(zip(actual, expected)):
                        got = got.cpu()
                        if index in (4, 5, 6, 7, 8, 9, 10, 11):
                            got = got[:, :want.shape[1]]
                        torch.testing.assert_close(got, want, rtol=0, atol=1e-6)
                    animal_mask = actual[9]
                    last = animal_mask.float().sum(dim=-1) - 1
                    board = to_board_index(last, board_map, animal_mask)
                    reverse = to_observation_index(board, board_map, animal_mask)
                    torch.testing.assert_close(reverse.cpu(), last.cpu(), rtol=0, atol=0)
                    board_map = board_map.cpu()
                    capacity = state["animal_mask"].shape[-1]
                    for row, example in enumerate(group):
                        counts = [0] * players
                        for col, animal in enumerate(example["observation"]["animals"]):
                            owner = (int(viewer[row]) + animal["owner"]) % players
                            self.assertEqual(int(board_map[row, col]), owner * capacity + counts[owner])
                            counts[owner] += 1
                    hidden = gpu_state["hand_traits"].clone()
                    player_indices = torch.arange(players, device=device).unsqueeze(0)
                    other = player_indices != gpu_viewer.unsqueeze(-1)
                    gpu_state["hand_traits"] = torch.where(
                        other[:, :, None, None], torch.full_like(hidden, 20), hidden)
                    changed = build_observation(gpu_state, gpu_viewer)
                    for before, after in zip(actual, changed):
                        torch.testing.assert_close(before.cpu(), after.cpu(), rtol=0, atol=0)

    @staticmethod
    def _reconstruct(group, players):
        batch = len(group)
        max_animals = max(1, max((sum(a["owner"] == p for a in e["observation"]["animals"])
                                  for e in group for p in range(players)), default=0))
        max_traits = max(1, max((len(a["traits"]) for e in group
                                 for a in e["observation"]["animals"]), default=0))
        max_hand = max(1, max(round(p["features"][1] * 10) for e in group
                              for p in e["observation"]["players"]))
        max_discard = max(1, max(round(p["features"][3] * 42) for e in group
                                 for p in e["observation"]["players"]))
        max_pairs = max(1, max(len(e["observation"]["pairs"]) for e in group))
        shape = (batch, players, max_animals)
        state = {
            "animal_mask": torch.zeros(shape, dtype=torch.bool),
            "food": torch.zeros(shape), "light_food": torch.zeros(shape),
            "sleeping": torch.zeros(shape, dtype=torch.bool),
            "poisoned": torch.zeros(shape, dtype=torch.bool),
            "predator_used": torch.zeros(shape, dtype=torch.bool),
            "trait_ids": torch.zeros(*shape, max_traits),
            "fat_stored": torch.zeros(*shape, max_traits, dtype=torch.bool),
            "trait_last_round": torch.full((*shape, max_traits), -100.),
            "trait_last_turn": torch.full((*shape, max_traits), -100.),
            "hand_mask": torch.zeros(batch, players, max_hand, dtype=torch.bool),
            "hand_traits": torch.zeros(batch, players, max_hand, 2),
            "discard_mask": torch.zeros(batch, players, max_discard, dtype=torch.bool),
            "scores": torch.zeros(batch, players),
            "passed": torch.zeros(batch, players, dtype=torch.bool),
            "pair_first": torch.zeros(batch, max_pairs), "pair_second": torch.zeros(batch, max_pairs),
            "pair_trait": torch.zeros(batch, max_pairs),
            "pair_mask": torch.zeros(batch, max_pairs, dtype=torch.bool),
            "round": torch.zeros(batch), "food_supply": torch.zeros(batch),
            "final_round": torch.zeros(batch, dtype=torch.bool),
            "action_done": torch.zeros(batch, dtype=torch.bool),
            "active_player": torch.zeros(batch), "first_player": torch.zeros(batch),
            "feeding_turn": torch.zeros(batch), "phase": torch.zeros(batch),
        }
        viewer = torch.tensor([i % players for i in range(batch)], dtype=torch.float32)
        for row, example in enumerate(group):
            obs = example["observation"]
            v = int(viewer[row])
            g = obs["global"]
            round_number = round(g[0] * 10)
            feeding_turn = round(g[6] * 20)
            state["round"][row] = round_number
            state["food_supply"][row] = g[1] * 10
            state["final_round"][row] = g[2]
            state["action_done"][row] = g[3]
            state["active_player"][row] = v if g[4] else (v + 1) % players
            state["first_player"][row] = v if g[5] else (v + 1) % players
            state["feeding_turn"][row] = feeding_turn
            state["phase"][row] = {"development": 0, "feeding": 1, "defense": 2}[obs["phase"]]
            for relative, player in enumerate(obs["players"]):
                actual = (v + relative) % players
                features = player["features"]
                state["scores"][row, actual] = features[0] * 30
                state["hand_mask"][row, actual, :round(features[1] * 10)] = True
                state["discard_mask"][row, actual, :round(features[3] * 42)] = True
                state["passed"][row, actual] = features[4]
            for col, card in enumerate(obs["hand"]):
                state["hand_traits"][row, v, col] = torch.tensor(card)
            counts = [0] * players
            indices = []
            for animal in obs["animals"]:
                owner = (v + animal["owner"]) % players
                slot = counts[owner]
                counts[owner] += 1
                indices.append(owner * max_animals + slot)
                features = animal["features"]
                state["animal_mask"][row, owner, slot] = True
                state["food"][row, owner, slot] = features[0] * 5
                state["light_food"][row, owner, slot] = features[2] * 5
                state["sleeping"][row, owner, slot] = features[3]
                state["poisoned"][row, owner, slot] = features[4]
                state["predator_used"][row, owner, slot] = features[5]
                stored = round(features[7] * 5)
                for t, trait in enumerate(animal["traits"]):
                    state["trait_ids"][row, owner, slot, t] = trait
                    if trait == 19 and stored:
                        state["fat_stored"][row, owner, slot, t] = True
                        stored -= 1
                    if trait == 9 and features[8]:
                        state["trait_last_round"][row, owner, slot, t] = round_number
                    if trait == 12 and features[9]:
                        state["trait_last_turn"][row, owner, slot, t] = feeding_turn
                    if trait == 13 and features[10]:
                        state["trait_last_round"][row, owner, slot, t] = round_number - 1
            for col, (first, second, trait) in enumerate(obs["pairs"]):
                state["pair_first"][row, col] = indices[first]
                state["pair_second"][row, col] = indices[second]
                state["pair_trait"][row, col] = trait
                state["pair_mask"][row, col] = True
        return state, viewer


if __name__ == "__main__":
    unittest.main()
