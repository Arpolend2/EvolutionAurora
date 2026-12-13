import json
import os
import subprocess
import unittest

import torch

from gpu_defense_step import fast_defense, mimic_defense


@unittest.skipUnless(os.environ.get("EVOLUTION_DEFENSE_ORACLE"), "defense oracle not configured")
class GpuDefenseStepTests(unittest.TestCase):
    def test_mimic_redirect_matches_cpp(self):
        output = subprocess.run([os.environ["EVOLUTION_DEFENSE_ORACLE"], "--mimic-step"],
                                check=True, capture_output=True, text=True)
        examples = [json.loads(line) for line in output.stdout.splitlines()]
        self.assertEqual(len(examples), 1000)
        n = len(examples)
        scalar = lambda key, dtype: torch.tensor([e[key] for e in examples], dtype=dtype)
        traits = torch.zeros(n, 3, 1)
        traits[:, 1, 0] = 6
        traits[:, 2, 0] = 10
        last = torch.zeros_like(traits)
        last[:, 1, 0] = scalar("last", torch.float32)
        args = (traits, last, torch.ones(n, 3, dtype=torch.bool), scalar("target", torch.float32),
                scalar("choice", torch.float32), scalar("fast", torch.bool),
                scalar("redirected", torch.bool), torch.full((n,), 3.),
                scalar("legal", torch.bool))
        after_last = last.clone()
        after_last[:, 1, 0] = scalar("afterLast", torch.float32)
        expected = (after_last, scalar("afterTarget", torch.float32), scalar("afterFast", torch.bool),
                    scalar("afterRedirected", torch.bool), scalar("success", torch.bool))
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count()) if
                       torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for device in devices:
            actual = mimic_defense(*(value.to(device) for value in args))
            for got, want in zip(actual, expected):
                torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)

    def test_speed_roll_matches_cpp(self):
        output = subprocess.run([os.environ["EVOLUTION_DEFENSE_ORACLE"], "--fast-step"],
                                check=True, capture_output=True, text=True)
        examples = [json.loads(line) for line in output.stdout.splitlines()]
        self.assertEqual(len(examples), 1000)
        self.assertTrue(all(e["success"] and 1 <= e["roll"] <= 6 for e in examples))
        scalar = lambda key, dtype: torch.tensor([e[key] for e in examples], dtype=dtype)
        args = (scalar("attacker", torch.float32), scalar("target", torch.float32),
                scalar("original", torch.float32), scalar("fast", torch.bool),
                scalar("originalFast", torch.bool), scalar("redirected", torch.bool),
                scalar("done", torch.bool), scalar("changed", torch.bool),
                scalar("roll", torch.float32), torch.ones(len(examples), dtype=torch.bool))
        expected = (scalar("afterAttacker", torch.float32), scalar("afterTarget", torch.float32),
                    scalar("afterFast", torch.bool), scalar("afterOriginalFast", torch.bool),
                    scalar("afterDone", torch.bool), scalar("afterChanged", torch.bool),
                    torch.tensor([e["afterAttacker"] == -1 for e in examples]),
                    torch.tensor([e["afterAttacker"] != -1 for e in examples]),
                    torch.zeros(len(examples), dtype=torch.bool))
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count()) if
                       torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for device in devices:
            actual = fast_defense(*(value.to(device) for value in args))
            for got, want in zip(actual, expected):
                torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
