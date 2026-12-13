import json
import os
import random
import subprocess
import unittest
from pathlib import Path

import torch

from gpu_legacy_features import _lookup, legacy_features
from gpu_observation import build_observation
from gpu_policy_actions import development_policy_actions, feeding_policy_actions
from simulator_process import simulator_launch
from structured_policy import _collate
import test_gpu_observation


@unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
class GpuLegacyLookupTests(unittest.TestCase):
    def test_multiplayer_lookup_matches_dense_selection(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        batch = torch.arange(64, dtype=torch.float32, device=device).view(-1, 1)
        candidates = torch.arange(129, dtype=torch.float32, device=device).view(1, -1)
        for rows, width in ((3, 5), (4, 5), (84, 2), (64, 37)):
            with self.subTest(rows=rows, width=width):
                row = torch.arange(rows, dtype=torch.float32, device=device)
                col = torch.arange(width, dtype=torch.float32, device=device)
                table = (batch * 4096 + row).unsqueeze(-1) + col / 64
                index = ((batch + candidates * 13).remainder(rows + 2) - 1).long()
                expected = torch.bmm((index.unsqueeze(-1) == row).float(), table)
                self.assertTrue((_lookup(table, index) == expected).all().item())


@unittest.skipUnless(os.environ.get("EVOLUTION_SIMULATOR_EXE"), "native simulator not configured")
class GpuLegacyFeaturesTests(unittest.TestCase):
    def test_features_match_native_decisions(self):
        executable = Path(os.environ["EVOLUTION_SIMULATOR_EXE"]).resolve()
        rng = random.Random(33781)
        examples = {(players, phase): [] for players in (2, 3, 4)
                    for phase in ("development", "feeding", "defense")}
        seen = {key: 0 for key in examples}
        for players in (2, 3, 4):
            command, env = simulator_launch(executable, 0, 5, players)
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, encoding="utf-8", env=env)
            try:
                for line in process.stdout:
                    message = json.loads(line)
                    if message["type"] != "decision":
                        continue
                    key = (players, message["phase"])
                    if key in examples:
                        seen[key] += 1
                        if len(examples[key]) < 40:
                            examples[key].append(message)
                        else:
                            replacement = rng.randrange(seen[key])
                            if replacement < len(examples[key]):
                                examples[key][replacement] = message
                    process.stdin.write(f"{rng.randrange(len(message['actions']))}\n")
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
            matches = [i for i in range(torch_directml.device_count())
                       if torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for (players, phase), data in examples.items():
            if phase == "defense" and not data:
                continue
            if phase != "defense":
                self.assertGreater(len(data), 5)
            for start in range(0, len(data), 8):
                group = data[start:start + 8]
                state, viewer = test_gpu_observation.GpuObservationTests._reconstruct(group, players)
                for device in devices:
                    device_state = {key: value.to(device) for key, value in state.items()}
                    observation, slots, board_map = build_observation(
                        device_state, viewer.to(device), return_board_map=True)
                    if phase == "development":
                        actions = development_policy_actions(observation)
                    elif phase == "feeding":
                        actions = feeding_policy_actions(observation, slots)
                    else:
                        actions = _collate(group, device)[12:]
                    actual = legacy_features(observation, actions, slots, board_map,
                                             state["animal_mask"].shape[-1]).cpu()
                    actions = tuple(value.cpu() for value in actions)
                    for row, example in enumerate(group):
                        lookup = {}
                        for col in actions[-1][row].nonzero().flatten().tolist():
                            key = tuple(int(actions[field][row, col]) for field in range(5))
                            key += (int(actions[5][row, col, 1]),
                                    round(float(actions[5][row, col, 0]) * 5))
                            lookup[key] = actual[row, col]
                        for action in example["actions"]:
                            key = (action["kind_id"], action["trait_id"], action["card_index"],
                                   action["first_animal"], action["second_animal"], action["property"],
                                   round(action["amount"] * 5))
                            torch.testing.assert_close(
                                lookup[key], torch.tensor(action["features"]), rtol=0, atol=1e-6,
                                msg=lambda message: f"{phase} {key}: {message}")


if __name__ == "__main__":
    unittest.main()
