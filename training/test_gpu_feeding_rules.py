import json
import os
import random
import subprocess
import unittest
from pathlib import Path

import torch

from gpu_feeding_rules import feeding_actions
from simulator_process import simulator_launch


@unittest.skipUnless(os.environ.get("EVOLUTION_SIMULATOR_EXE"), "native simulator not configured")
class GpuFeedingRulesTests(unittest.TestCase):
    def test_feeding_actions_match_actual_games(self):
        executable = Path(os.environ["EVOLUTION_SIMULATOR_EXE"]).resolve()
        rng = random.Random(1729)
        examples = []
        for players, seat in ((2, -1), (3, 0), (4, 0)):
            command, env = simulator_launch(executable, seat, 8, players)
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                       bufsize=1, env=env)
            try:
                for line in process.stdout:
                    message = json.loads(line)
                    if message["type"] != "decision":
                        continue
                    actions = message["actions"]
                    if message["phase"] == "feeding":
                        examples.append(message)
                    weights = [0.05 if item["kind"].endswith("pass") else 1.0 for item in actions]
                    choice = rng.choices(range(len(actions)), weights)[0]
                    process.stdin.write(f"{choice}\n")
                    process.stdin.flush()
                status = process.wait()
                self.assertEqual(status, 0, process.stderr.read())
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                process.stdin.close()
                process.stdout.close()
                process.stderr.close()
        self.assertGreater(len(examples), 100)
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count()) if
                       torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for start in range(0, len(examples), 16):
            batch = examples[start:start + 16]
            n = len(batch)
            animals = max(1, max(len(e["observation"]["animals"]) for e in batch))
            pairs = max(1, max(len(e["observation"]["pairs"]) for e in batch))
            slots = max(1, max((len(animal["traits"]) for e in batch
                                for animal in e["observation"]["animals"]), default=0))
            features = torch.zeros(n, animals, 12)
            traits = torch.zeros(n, animals, slots)
            owners = torch.zeros(n, animals)
            animal_mask = torch.zeros(n, animals, dtype=torch.bool)
            first = torch.zeros(n, pairs)
            second = torch.zeros(n, pairs)
            pair_trait = torch.zeros(n, pairs)
            pair_mask = torch.zeros(n, pairs, dtype=torch.bool)
            supply = torch.zeros(n)
            action_done = torch.zeros(n, dtype=torch.bool)
            final_round = torch.zeros(n, dtype=torch.bool)
            expected = (torch.zeros(n, animals, dtype=torch.bool),
                        torch.zeros(n, animals, animals, dtype=torch.bool),
                        torch.zeros(n, animals, 2, dtype=torch.bool),
                        torch.zeros(n, animals, 5, dtype=torch.bool),
                        torch.zeros(n, animals, animals, 2, dtype=torch.bool),
                        torch.zeros(n, dtype=torch.bool))
            for row, example in enumerate(batch):
                obs = example["observation"]
                supply[row] = obs["global"][1] * 10
                final_round[row] = obs["global"][2]
                action_done[row] = obs["global"][3]
                for col, animal in enumerate(obs["animals"]):
                    features[row, col] = torch.tensor(animal["features"])
                    owners[row, col] = animal["owner"]
                    animal_mask[row, col] = True
                    for index, trait in enumerate(animal["traits"]):
                        traits[row, col, index] = trait
                for col, (a, b, trait) in enumerate(obs["pairs"]):
                    first[row, col] = a
                    second[row, col] = b
                    pair_trait[row, col] = trait
                    pair_mask[row, col] = True
                for action in example["actions"]:
                    a = action["first_animal"]
                    b = action["second_animal"]
                    kind = action["kind"]
                    if kind == "feed":
                        expected[0][row, a] = True
                    elif kind == "attack":
                        expected[1][row, a, b] = True
                    elif kind == "activate":
                        expected[2][row, a, {12: 0, 13: 1}[action["trait_id"]]] = True
                    elif kind == "fat":
                        expected[3][row, a, round(action["amount"] * 5) - 1] = True
                    elif kind == "steal":
                        expected[4][row, a, b, round(action["amount"] * 5)] = True
                    elif kind == "feeding_pass":
                        expected[5][row] = True
                    else:
                        self.fail(f"unexpected feeding action {kind}")
            inputs = (features, traits, owners, animal_mask, first, second, pair_trait,
                      pair_mask, supply, action_done, final_round)
            for device in devices:
                actual = feeding_actions(*(value.to(device) for value in inputs))
                for label, got, want in zip(("feed", "attack", "activate", "fat", "steal", "pass"),
                                            actual, expected):
                    with self.subTest(batch=start, device=str(device), action=label):
                        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
