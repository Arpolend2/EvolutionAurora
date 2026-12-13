import json
import os
import subprocess
import unittest

import torch

from gpu_activate_step import activate_trait


class GpuActivateStepTests(unittest.TestCase):
    def test_activation_matches_cpp(self):
        executable = os.environ.get("EVOLUTION_ROUND_ORACLE")
        if not executable:
            self.skipTest("EVOLUTION_ROUND_ORACLE is not set")
        output = subprocess.run([executable, "--activate"], check=True, capture_output=True, text=True)
        examples = [json.loads(line) for line in output.stdout.splitlines()]
        self.assertEqual(len(examples), 1000)
        batch = len(examples)
        sleeping = torch.tensor([[a["sleeping"] for a in e["before"]] for e in examples])
        traits = torch.tensor([[a["traits"] for a in e["before"]] for e in examples], dtype=torch.float32)
        turns = torch.tensor([[a["turns"] for a in e["before"]] for e in examples], dtype=torch.float32)
        rounds = torch.tensor([[a["rounds"] for a in e["before"]] for e in examples], dtype=torch.float32)
        scalar = lambda name, dtype: torch.tensor([e[name] for e in examples], dtype=dtype)
        arguments = (sleeping, torch.ones_like(sleeping),
                     torch.tensor([[0., 1.]]).expand(batch, -1), traits, turns, rounds,
                     scalar("target", torch.float32), scalar("slot", torch.float32),
                     scalar("active", torch.float32), torch.full((batch,), 5.),
                     torch.full((batch,), 4.), scalar("final", torch.bool),
                     scalar("supply", torch.float32), scalar("changed", torch.bool),
                     torch.ones(batch, dtype=torch.bool))
        expected = (
            torch.tensor([[a["sleeping"] for a in e["after"]] for e in examples]),
            torch.tensor([[a["turns"] for a in e["after"]] for e in examples], dtype=torch.float32),
            torch.tensor([[a["rounds"] for a in e["after"]] for e in examples], dtype=torch.float32),
            scalar("supplyAfter", torch.float32), scalar("changedAfter", torch.bool),
            scalar("success", torch.bool),
        )
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count()) if
                       torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for device in devices:
            actual = activate_trait(*(value.to(device) for value in arguments))
            for got, want in zip(actual, expected):
                torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
