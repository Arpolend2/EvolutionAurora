import json
import os
import subprocess
import unittest

import torch

from gpu_attack_step import start_attack


@unittest.skipUnless(os.environ.get("EVOLUTION_DEFENSE_ORACLE"), "defense oracle not configured")
class GpuAttackStepTests(unittest.TestCase):
    def test_attack_start_matches_cpp(self):
        output = subprocess.run([os.environ["EVOLUTION_DEFENSE_ORACLE"], "--attack-step"],
                                check=True, capture_output=True, text=True)
        examples = [json.loads(line) for line in output.stdout.splitlines()]
        self.assertEqual(len(examples), 1000)
        n = len(examples)
        scalar = lambda key, dtype: torch.tensor([e[key] for e in examples], dtype=dtype)
        traits = torch.zeros(n, 2, 1)
        traits[:, 0, 0] = scalar("predator", torch.float32) * 18
        traits[:, 1, 0] = 5
        used = torch.zeros(n, 2, dtype=torch.bool)
        used[:, 0] = scalar("used", torch.bool)
        legal = torch.tensor([e["from"] == 0 and e["to"] == 1 and e["predator"] and
                              not e["used"] and not e["sleeping"] and e["food"] < 2 and
                              not e["done"] for e in examples])
        torch.testing.assert_close(legal, scalar("success", torch.bool))
        invalid = torch.full((n,), -1.)
        args = (used, torch.ones(n, 2, dtype=torch.bool), traits,
                torch.tensor([[0., 1.]]).expand(n, -1), torch.zeros(n),
                scalar("from", torch.float32), scalar("to", torch.float32),
                invalid, invalid, invalid, scalar("fast", torch.bool),
                scalar("originalFast", torch.bool), scalar("redirected", torch.bool), legal)
        expected_used = used.clone()
        expected_used[:, 0] = scalar("afterUsed", torch.bool)
        expected = (expected_used, scalar("afterAttacker", torch.float32),
                    scalar("afterTarget", torch.float32), scalar("afterOriginal", torch.float32),
                    scalar("afterFast", torch.bool), scalar("afterOriginalFast", torch.bool),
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
            actual = start_attack(*(value.to(device) for value in args))
            for got, want in zip(actual, expected):
                torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
