import json
import os
import random
import subprocess
import unittest
from pathlib import Path

import torch

from gpu_development_rules import development_actions
from simulator_process import simulator_launch


@unittest.skipUnless(os.environ.get("EVOLUTION_SIMULATOR_EXE"), "native simulator not configured")
class GpuDevelopmentRulesTests(unittest.TestCase):
    def test_development_actions_match_actual_games(self):
        executable = Path(os.environ["EVOLUTION_SIMULATOR_EXE"]).resolve()
        rng = random.Random(101)
        examples = []
        for players, seat in ((2, -1), (3, 0), (4, 0)):
            command, env = simulator_launch(executable, seat, 4, players)
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                       bufsize=1, env=env)
            try:
                for line in process.stdout:
                    message = json.loads(line)
                    if message["type"] != "decision":
                        continue
                    actions = message["actions"]
                    if message["phase"] == "development":
                        examples.append(message)
                    weights = [0.05 if item["kind"].endswith("pass") else 1.0
                               for item in actions]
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
        self.assertGreater(len(examples), 50)
        self.assertTrue(any(action["kind"] == "pair" for example in examples
                            for action in example["actions"]))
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
            cards = max(1, max(len(e["observation"]["hand"]) for e in batch))
            animals = max(1, max(len(e["observation"]["animals"]) for e in batch))
            pairs = max(1, max(len(e["observation"]["pairs"]) for e in batch))
            slots = max(1, max((len(animal["traits"]) for e in batch
                                for animal in e["observation"]["animals"]), default=0))
            hand = torch.zeros(n, cards, 2)
            hand_mask = torch.zeros(n, cards, dtype=torch.bool)
            traits = torch.zeros(n, animals, slots)
            owners = torch.zeros(n, animals)
            animal_mask = torch.zeros(n, animals, dtype=torch.bool)
            first = torch.zeros(n, pairs)
            second = torch.zeros(n, pairs)
            pair_mask = torch.zeros(n, pairs, dtype=torch.bool)
            want_animal = torch.zeros_like(hand_mask)
            want_traits = torch.zeros(n, cards, 2, animals, dtype=torch.bool)
            want_pairs = torch.zeros(n, cards, 2, animals, animals, dtype=torch.bool)
            for row, example in enumerate(batch):
                obs = example["observation"]
                for col, card in enumerate(obs["hand"]):
                    hand[row, col] = torch.tensor(card)
                    hand_mask[row, col] = True
                for col, animal in enumerate(obs["animals"]):
                    owners[row, col] = animal["owner"]
                    animal_mask[row, col] = True
                    for index, trait in enumerate(animal["traits"]):
                        traits[row, col, index] = trait
                for col, pair in enumerate(obs["pairs"]):
                    first[row, col], second[row, col] = pair[:2]
                    pair_mask[row, col] = True
                self.assertEqual(sum(a["kind"] == "development_pass"
                                     for a in example["actions"]), 1)
                for action in example["actions"]:
                    card = action["card_index"]
                    if action["kind"] == "animal":
                        want_animal[row, card] = True
                    elif action["kind"] == "trait":
                        want_traits[row, card, action["property"], action["first_animal"]] = True
                    elif action["kind"] == "pair":
                        want_pairs[row, card, action["property"], action["first_animal"],
                                   action["second_animal"]] = True
                    else:
                        self.assertEqual(action["kind"], "development_pass")
            inputs = (hand, hand_mask, traits, owners, animal_mask, first, second, pair_mask)
            for device in devices:
                actual = development_actions(*(value.to(device) for value in inputs))
                for got, want in zip(actual, (want_animal, want_traits, want_pairs)):
                    torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
