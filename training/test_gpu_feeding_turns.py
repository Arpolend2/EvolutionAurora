import json
import os
import subprocess
import unittest

import torch

from gpu_feeding_turns import begin_feeding, food_from_dice


class GpuFeedingTurnTests(unittest.TestCase):
    def test_feeding_start_and_roll_match_cpp(self):
        executable = os.environ.get("EVOLUTION_ROUND_ORACLE")
        if not executable:
            self.skipTest("EVOLUTION_ROUND_ORACLE is not set")
        output = subprocess.run([executable, "--feeding-start"], check=True,
                                capture_output=True, text=True)
        examples = [json.loads(line) for line in output.stdout.splitlines()]
        self.assertEqual(len(examples), 1000)
        self.assertTrue(all(e["rollPhase"] for e in examples))
        scalar = lambda name, dtype: torch.tensor([e[name] for e in examples], dtype=dtype)
        arguments = (scalar("first", torch.float32), scalar("turn", torch.float32),
                     scalar("supply", torch.float32), scalar("passes", torch.float32),
                     scalar("done", torch.bool), scalar("changed", torch.bool))
        expected = (scalar("activeAfter", torch.float32), scalar("turnAfter", torch.float32),
                    scalar("supplyAfter", torch.float32), scalar("passesAfter", torch.float32),
                    scalar("doneAfter", torch.bool), scalar("changedAfter", torch.bool))
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count()) if
                       torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for device in devices:
            actual = begin_feeding(*(value.to(device) for value in arguments))
            for got, want in zip(actual, expected):
                torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
            for players in (2, 3, 4):
                subset = [e for e in examples if e["players"] == players]
                rolls = [list(map(int, e["roll"].split(" + "))) for e in subset]
                dice = torch.tensor([[roll[0], roll[1] if players != 2 else 0]
                                     for roll in rolls], dtype=torch.float32, device=device)
                total, invalid = food_from_dice(dice, players)
                torch.testing.assert_close(total.cpu(), torch.tensor(
                    [e["rolledSupply"] for e in subset], dtype=torch.float32), rtol=0, atol=0)
                self.assertFalse(bool(invalid.cpu().any()))
                _, invalid = food_from_dice(torch.tensor(
                    [[0., 1.], [7., 1.], [1.5, 1.]], device=device), players)
                self.assertTrue(bool(invalid.cpu().all()))


if __name__ == "__main__":
    unittest.main()
