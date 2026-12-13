import json
import os
import subprocess
import unittest

import torch

from gpu_food_step import steal_food
from gpu_feeding_step import steal_and_resolve


class GpuPiracyTests(unittest.TestCase):
    def test_piracy_matches_cpp(self):
        executable = os.environ.get("EVOLUTION_ROUND_ORACLE")
        if not executable:
            self.skipTest("EVOLUTION_ROUND_ORACLE is not set")
        output = subprocess.run([executable, "--piracy"], check=True, capture_output=True, text=True)
        examples = [json.loads(line) for line in output.stdout.splitlines()]
        self.assertEqual(len(examples), 1000)
        batch = len(examples)
        animal_field = lambda group, name, dtype: torch.tensor(
            [[animal[name] for animal in example[group]] for example in examples], dtype=dtype)
        scalar = lambda name, dtype: torch.tensor([e[name] for e in examples], dtype=dtype)
        food = animal_field("before", "food", torch.float32)
        light_food = animal_field("before", "light", torch.float32)
        sleeping = animal_field("before", "sleeping", torch.bool)
        traits = animal_field("before", "traits", torch.float32)
        fat = animal_field("before", "stored", torch.bool)
        last_round = animal_field("before", "rounds", torch.float32)
        pair_first = scalar("pairFirst", torch.float32).unsqueeze(-1)
        pair_second = scalar("pairSecond", torch.float32).unsqueeze(-1)
        success = scalar("success", torch.bool)
        arguments = (food, light_food, sleeping, torch.ones_like(sleeping),
                     torch.tensor([[0., 1.]]).expand(batch, -1), traits, fat, last_round,
                     pair_first, pair_second, torch.full_like(pair_first, 8), pair_first >= 0,
                     scalar("pirate", torch.float32), scalar("target", torch.float32),
                     scalar("active", torch.float32), torch.full((batch,), 4.),
                     scalar("tokenLight", torch.bool), scalar("changed", torch.bool),
                     torch.ones(batch, dtype=torch.bool))
        expected = (animal_field("after", "food", torch.float32),
                    animal_field("after", "light", torch.float32),
                    animal_field("after", "stored", torch.bool),
                    animal_field("after", "rounds", torch.float32),
                    scalar("changedAfter", torch.bool), success, success)
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count()) if
                       torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for device in devices:
            actual = steal_food(*(value.to(device) for value in arguments))
            for got, want in zip(actual, expected):
                torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
            gpu = tuple(value.to(device) for value in arguments)
            composed = steal_and_resolve(
                *gpu[:12], torch.full_like(gpu[8], -1), *gpu[12:17],
                torch.full((batch,), 3., dtype=torch.float32, device=device), gpu[17],
                torch.zeros(batch, device=device), gpu[18], player_count=2)
            composed_expected = expected[:4] + (torch.full_like(pair_first, -1), torch.full((batch,), 3.),
                                                expected[4], success, torch.zeros(batch, dtype=torch.bool))
            for index, (got, want) in enumerate(zip(composed, composed_expected)):
                with self.subTest(device=str(device), field=index):
                    torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
