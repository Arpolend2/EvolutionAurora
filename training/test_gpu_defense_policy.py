import json
import os
import subprocess
import unittest

import torch

from gpu_policy_actions import defense_policy_actions


@unittest.skipUnless(os.environ.get("EVOLUTION_DEFENSE_ORACLE"), "defense oracle not configured")
class GpuDefensePolicyTests(unittest.TestCase):
    def test_defense_candidates_match_cpp(self):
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
            batch_data = examples[start:start + 32]
            n = len(batch_data)
            animals = max(len(e["animals"]) for e in batch_data)
            slots = max(1, max(len(a["traits"]) for e in batch_data for a in e["animals"]))
            pairs = max(1, max(len(e["pairs"]) for e in batch_data))
            traits = torch.zeros(n, animals, slots)
            features = torch.zeros(n, animals, 12)
            owners = torch.zeros(n, animals)
            mask = torch.zeros(n, animals, dtype=torch.bool)
            edges = torch.zeros(n, pairs, 3)
            edge_mask = torch.zeros(n, pairs, dtype=torch.bool)
            scalar = lambda key: torch.tensor([e[key] for e in batch_data])
            expected = []
            for row, example in enumerate(batch_data):
                for col, animal in enumerate(example["animals"]):
                    owners[row, col] = animal["owner"]
                    mask[row, col] = True
                    features[row, col, 11] = animal["fed"]
                    traits[row, col, :len(animal["traits"])] = torch.tensor(animal["traits"])
                for col, edge in enumerate(example["pairs"]):
                    edges[row, col] = torch.tensor(edge)
                    edge_mask[row, col] = True
                first, attacker = example["target"], example["attacker"]
                actions = []
                if example["fast"]:
                    actions.append((10, 5, first, attacker, 0, -1))
                for col, legal in enumerate(example["mimic"]):
                    if legal:
                        actions.append((11, 6, first, col, 1, col))
                target_traits = example["animals"][first]["traits"]
                for col, legal in enumerate(example["tail_traits"]):
                    if legal:
                        actions.append((12, target_traits[col], first, attacker, 2, col))
                for col, legal in enumerate(example["tail_pairs"]):
                    if legal:
                        actions.append((12, example["pairs"][col][2], first, attacker, 3, col))
                if example["accept"]:
                    actions.append((13, 0, first, attacker, 0, -1))
                expected.append(sorted(actions))
            for device in devices:
                observation = (None, None, None, None, None, None, features.to(device), None,
                               owners.to(device), mask.to(device), edges.to(device), edge_mask.to(device))
                actions, selector = defense_policy_actions(
                    observation, traits.to(device), scalar("attacker").to(device),
                    scalar("target").to(device), scalar("fast_used").to(device),
                    scalar("redirected").to(device), scalar("mimic_used").to(device))
                actions = tuple(value.cpu() for value in actions)
                selector = tuple(value.cpu() for value in selector)
                for row in range(n):
                    actual = []
                    for col in actions[-1][row].nonzero().flatten().tolist():
                        actual.append((int(actions[0][row, col]), int(actions[1][row, col]),
                                       int(actions[3][row, col]), int(actions[4][row, col]),
                                       int(selector[0][row, col]), int(selector[1][row, col])))
                    self.assertEqual(sorted(actual), expected[row])


if __name__ == "__main__":
    unittest.main()
