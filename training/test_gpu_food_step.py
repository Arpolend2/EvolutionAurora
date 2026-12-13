import json
import os
import subprocess
import unittest

import torch

from gpu_food_step import feed_from_supply, give_food, use_fat


class GpuFoodStepTests(unittest.TestCase):
    def test_delivery_matches_cpp(self):
        executable = os.environ.get("EVOLUTION_ROUND_ORACLE")
        if not executable:
            self.skipTest("EVOLUTION_ROUND_ORACLE is not set")
        result = subprocess.run([executable, "--food"], check=True, capture_output=True, text=True)
        examples = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(examples), 1000)
        batch = len(examples)
        food = torch.zeros(batch, 2)
        light_food = torch.zeros_like(food)
        sleeping = torch.zeros(batch, 2, dtype=torch.bool)
        traits = torch.zeros(batch, 2, 5)
        fat = torch.zeros(batch, 2, 5, dtype=torch.bool)
        expected_food = torch.zeros_like(food)
        expected_light = torch.zeros_like(food)
        expected_fat = torch.zeros_like(fat)
        used_food = torch.zeros_like(food)
        used_fat = torch.zeros_like(fat)
        fed_food = torch.zeros_like(food)
        fed_light = torch.zeros_like(food)
        fed_fat = torch.zeros_like(fat)
        for row, example in enumerate(examples):
            self.assertEqual(example["events"], int(example["success"]))
            for animal, (before, after) in enumerate(zip(example["before"], example["after"])):
                food[row, animal] = before["food"]
                light_food[row, animal] = before["light"]
                sleeping[row, animal] = before["sleeping"]
                n = len(before["traits"])
                traits[row, animal, :n] = torch.tensor(before["traits"])
                fat[row, animal, :n] = torch.tensor(before["stored"])
                expected_food[row, animal] = after["food"]
                expected_light[row, animal] = after["light"]
                expected_fat[row, animal, :n] = torch.tensor(after["stored"])
                used_food[row, animal] = example["fatAfter"][animal]["food"]
                used_fat[row, animal, :n] = torch.tensor(example["fatAfter"][animal]["stored"])
                fed_food[row, animal] = example["feedAfter"][animal]["food"]
                fed_light[row, animal] = example["feedAfter"][animal]["light"]
                fed_fat[row, animal, :n] = torch.tensor(example["feedAfter"][animal]["stored"])
        pair_first = torch.tensor([[example["pairFirst"]] for example in examples], dtype=torch.float32)
        pair_second = torch.tensor([[example["pairSecond"]] for example in examples], dtype=torch.float32)
        pair_mask = pair_first >= 0
        pair_trait = torch.full_like(pair_first, 8)
        target = torch.tensor([example["target"] for example in examples], dtype=torch.float32)
        light = torch.tensor([example["light"] for example in examples], dtype=torch.bool)
        expected = (expected_food, expected_light, expected_fat,
                    torch.tensor([example["success"] for example in examples]))
        arguments = (food, light_food, sleeping, torch.ones_like(sleeping), traits, fat,
                     pair_first, pair_second, pair_trait, pair_mask, target, light)
        owners = torch.tensor([[0., 1.]]).expand(batch, -1)
        fat_arguments = (food, sleeping, torch.ones_like(sleeping), owners, traits, fat, target,
                         torch.tensor([e["fatActive"] for e in examples], dtype=torch.float32),
                         torch.tensor([e["fatAmount"] for e in examples], dtype=torch.float32),
                         torch.tensor([e["fatDone"] for e in examples]),
                         torch.tensor([e["fatChanged"] for e in examples]),
                         torch.ones(batch, dtype=torch.bool))
        fat_expected = (used_food, used_fat,
                        torch.tensor([e["fatDoneAfter"] for e in examples]),
                        torch.tensor([e["fatChangedAfter"] for e in examples]),
                        torch.tensor([e["fatSuccess"] for e in examples]))
        feed_arguments = (food, light_food, sleeping, torch.ones_like(sleeping), owners, traits,
                          fat, pair_first, pair_second, pair_trait, pair_mask, target,
                          fat_arguments[7],
                          torch.tensor([e["supply"] for e in examples], dtype=torch.float32),
                          fat_arguments[9], fat_arguments[10], fat_arguments[11])
        feed_expected = (fed_food, fed_light, fed_fat,
                         torch.tensor([e["feedSupplyAfter"] for e in examples], dtype=torch.float32),
                         torch.tensor([e["feedDoneAfter"] for e in examples]),
                         torch.tensor([e["feedChangedAfter"] for e in examples]),
                         torch.tensor([e["feedSupplyAfter"] < e["supply"] for e in examples]))
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count()) if
                       torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for device in devices:
            actual = give_food(*(value.to(device) for value in arguments))
            for got, want in zip(actual, expected):
                torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
            actual = use_fat(*(value.to(device) for value in fat_arguments))
            for got, want in zip(actual, fat_expected):
                torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
            actual = feed_from_supply(*(value.to(device) for value in feed_arguments))
            for got, want in zip(actual, feed_expected):
                torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
