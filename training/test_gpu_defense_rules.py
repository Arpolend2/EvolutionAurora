import json
import os
import subprocess
import unittest

import torch

from gpu_defense_rules import defense_actions


@unittest.skipUnless(os.environ.get("EVOLUTION_DEFENSE_ORACLE"), "defense oracle not configured")
class GpuDefenseRulesTests(unittest.TestCase):
    def test_defense_actions_match_cpp_engine(self):
        output = subprocess.run([os.environ["EVOLUTION_DEFENSE_ORACLE"]], check=True,
                                capture_output=True, text=True)
        examples = [json.loads(line) for line in output.stdout.splitlines()]
        self.assertEqual(len(examples), 1000)
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count()) if
                       torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for start in range(0, len(examples), 32):
            batch = examples[start:start + 32]
            n = len(batch)
            animals = max(len(e["animals"]) for e in batch)
            pairs = max(1, max(len(e["pairs"]) for e in batch))
            slots = max(1, max(len(a["traits"]) for e in batch for a in e["animals"]))
            traits = torch.zeros(n, animals, slots)
            owners = torch.zeros(n, animals)
            mask = torch.zeros(n, animals, dtype=torch.bool)
            fed = torch.zeros(n, animals, dtype=torch.bool)
            first = torch.zeros(n, pairs)
            second = torch.zeros(n, pairs)
            pair_trait = torch.zeros(n, pairs)
            pair_mask = torch.zeros(n, pairs, dtype=torch.bool)
            attacker = torch.zeros(n)
            target = torch.zeros(n)
            fast_used = torch.zeros(n, dtype=torch.bool)
            redirected = torch.zeros(n, dtype=torch.bool)
            mimic_used = torch.zeros(n, dtype=torch.bool)
            expected = (torch.zeros(n, dtype=torch.bool),
                        torch.zeros(n, animals, dtype=torch.bool),
                        torch.zeros(n, slots, dtype=torch.bool),
                        torch.zeros(n, pairs, dtype=torch.bool),
                        torch.zeros(n, dtype=torch.bool))
            for row, example in enumerate(batch):
                attacker[row] = example["attacker"]
                target[row] = example["target"]
                fast_used[row] = example["fast_used"]
                redirected[row] = example["redirected"]
                mimic_used[row] = example["mimic_used"]
                expected[0][row] = example["fast"]
                expected[4][row] = example["accept"]
                for col, animal in enumerate(example["animals"]):
                    owners[row, col] = animal["owner"]
                    mask[row, col] = True
                    fed[row, col] = animal["fed"]
                    expected[1][row, col] = example["mimic"][col]
                    for index, trait in enumerate(animal["traits"]):
                        traits[row, col, index] = trait
                for col, (a, b, trait) in enumerate(example["pairs"]):
                    first[row, col] = a
                    second[row, col] = b
                    pair_trait[row, col] = trait
                    pair_mask[row, col] = True
                    expected[3][row, col] = example["tail_pairs"][col]
                for col, value in enumerate(example["tail_traits"]):
                    expected[2][row, col] = value
            inputs = (traits, owners, mask, fed, first, second, pair_trait, pair_mask,
                      attacker, target, fast_used, redirected, mimic_used)
            for device in devices:
                actual = defense_actions(*(value.to(device) for value in inputs))
                for label, got, want in zip(("fast", "mimic", "trait", "pair", "accept"),
                                            actual, expected):
                    with self.subTest(batch=start, device=str(device), action=label):
                        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
