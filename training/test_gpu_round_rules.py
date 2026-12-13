import json
import os
import subprocess
import unittest

import torch

from gpu_round_rules import finish_round, next_round
from gpu_development_rules import advance_development


@unittest.skipUnless(os.environ.get("EVOLUTION_ROUND_ORACLE"), "round oracle not configured")
class GpuRoundRulesTests(unittest.TestCase):
    def test_next_round_matches_cpp_engine(self):
        executable = os.environ["EVOLUTION_ROUND_ORACLE"]
        output = subprocess.run([executable, "--next-round"], check=True, capture_output=True, text=True)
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
        for player_count in (2, 3, 4):
            batch = [entry for entry in examples if len(entry["before"]["players"]) == player_count]

            def encode(key):
                n = len(batch)
                states = [entry[key] for entry in batch]
                scalar = lambda field, dtype: torch.tensor([s[field] for s in states], dtype=dtype)
                passed = torch.zeros(n, player_count, dtype=torch.bool)
                food = torch.zeros(n, player_count, 3)
                light = torch.zeros_like(food)
                predator = torch.zeros(n, player_count, 3, dtype=torch.bool)
                poisoned = torch.zeros_like(predator)
                sleeping = torch.zeros_like(predator)
                for row, state in enumerate(states):
                    for player, data in enumerate(state["players"]):
                        passed[row, player] = data["passed"]
                        for animal, values in enumerate(data["animals"]):
                            food[row, player, animal] = values[0]
                            light[row, player, animal] = values[1]
                            predator[row, player, animal] = values[2]
                            poisoned[row, player, animal] = values[3]
                            sleeping[row, player, animal] = values[4]
                return (scalar("round", torch.float32), scalar("first", torch.float32),
                        scalar("active", torch.float32), scalar("deck", torch.float32),
                        scalar("final", torch.bool), scalar("finished", torch.bool),
                        passed, food, light, predator, poisoned, sleeping,
                        scalar("passes", torch.float32), scalar("done", torch.bool),
                        scalar("changed", torch.bool), scalar("supply", torch.float32))

            inputs = encode("before")
            output = encode("after")
            expected = output[:3] + (output[4],) + output[6:]
            for device in devices:
                actual = next_round(*(value.to(device) for value in inputs))
                for got, want in zip(actual, expected):
                    torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)

    def test_development_turns_match_cpp_engine(self):
        executable = os.environ["EVOLUTION_ROUND_ORACLE"]
        output = subprocess.run([executable, "--turns"], check=True, capture_output=True, text=True)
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
        for count in (2, 3, 4):
            batch = [entry for entry in examples if len(entry["hands"]) == count]
            inputs = (torch.tensor([entry["hands"] for entry in batch], dtype=torch.float32),
                      torch.tensor([entry["passed"] for entry in batch], dtype=torch.bool),
                      torch.tensor([entry["active"] for entry in batch], dtype=torch.float32),
                      torch.tensor([entry["first"] for entry in batch], dtype=torch.float32))
            expected = (torch.tensor([entry["result_passed"] for entry in batch], dtype=torch.bool),
                        torch.tensor([entry["result_finished"] for entry in batch], dtype=torch.bool),
                        torch.tensor([entry["result_active"] for entry in batch], dtype=torch.float32))
            for device in devices:
                actual = advance_development(*(value.to(device) for value in inputs))
                for got, want in zip(actual, expected):
                    torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)

    def test_round_outcomes_match_cpp_engine(self):
        executable = os.environ["EVOLUTION_ROUND_ORACLE"]
        output = subprocess.run([executable], check=True, capture_output=True, text=True)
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
        for player_count in (2, 3, 4):
            batch = [entry for entry in examples if entry["players"] == player_count]
            n = len(batch)
            animals = max(1, max(len(entry["animals"]) for entry in batch))
            pairs = max(1, max(len(entry["pairs"]) for entry in batch))
            slots = max(1, max((len(animal["traits"]) for entry in batch
                                for animal in entry["animals"]), default=0))
            food = torch.zeros(n, animals)
            sleeping = torch.zeros(n, animals, dtype=torch.bool)
            poisoned = torch.zeros(n, animals, dtype=torch.bool)
            traits = torch.zeros(n, animals, slots)
            owners = torch.zeros(n, animals)
            animal_mask = torch.zeros(n, animals, dtype=torch.bool)
            first = torch.zeros(n, pairs)
            second = torch.zeros(n, pairs)
            pair_mask = torch.zeros(n, pairs, dtype=torch.bool)
            expected_survivors = torch.zeros_like(animal_mask)
            expected_pairs = torch.zeros_like(pair_mask)
            expected_scores = torch.zeros(n, player_count)
            expected_discarded = torch.zeros(n, player_count)
            for row, entry in enumerate(batch):
                for col, animal in enumerate(entry["animals"]):
                    food[row, col] = animal["food"]
                    sleeping[row, col] = animal["sleeping"]
                    poisoned[row, col] = animal["poisoned"]
                    owners[row, col] = animal["owner"]
                    animal_mask[row, col] = True
                    for index, trait in enumerate(animal["traits"]):
                        traits[row, col, index] = trait
                    expected_survivors[row, col] = entry["survivors"][col]
                for col, (a, b) in enumerate(entry["pairs"]):
                    first[row, col] = a
                    second[row, col] = b
                    pair_mask[row, col] = True
                    expected_pairs[row, col] = entry["remaining_pairs"][col]
                expected_scores[row] = torch.tensor(entry["scores"])
                expected_discarded[row] = torch.tensor(entry["discarded"])
            inputs = (food, sleeping, poisoned, traits, owners, animal_mask,
                      first, second, pair_mask)
            expected = (expected_survivors, expected_pairs, expected_scores, expected_discarded)
            for device in devices:
                with self.subTest(players=player_count, device=str(device)):
                    results = finish_round(*(value.to(device) for value in inputs), player_count)
                    for label, actual, want in zip(
                            ("survivors", "pairs", "scores", "discarded"), results, expected):
                        with self.subTest(result=label):
                            torch.testing.assert_close(actual.cpu(), want.to(actual.dtype),
                                                       rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
