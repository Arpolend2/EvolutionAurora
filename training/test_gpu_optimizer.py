import copy
import os
import unittest

import torch

from gpu_optimizer import GpuAdam


class GpuOptimizerTests(unittest.TestCase):
    def test_adam_matches_torch_and_resumes_state(self):
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count())
                       if torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for device in devices:
            with self.subTest(device=str(device)):
                torch.manual_seed(715)
                initial = torch.randn(4, 5)
                gradients = [torch.randn_like(initial) for _ in range(8)]
                reference = torch.nn.Parameter(initial.clone())
                original = torch.optim.Adam([reference], lr=0.0007, foreach=False)
                for gradient in gradients[:4]:
                    reference.grad = gradient.clone()
                    original.step()
                restored = torch.nn.Parameter(reference.detach().to(device))
                candidate = GpuAdam([restored], lr=0.0007)
                candidate.load_state_dict(copy.deepcopy(original.state_dict()))
                for gradient in gradients[4:]:
                    reference.grad = gradient.clone()
                    restored.grad = gradient.to(device)
                    original.step()
                    candidate.step()
                torch.testing.assert_close(restored.detach().cpu(), reference.detach(),
                                           rtol=2e-5, atol=2e-6)
                actual = candidate.state[restored]
                expected = original.state[reference]
                self.assertEqual(actual["step"], int(expected["step"].item()))
                torch.testing.assert_close(actual["exp_avg"].cpu(), expected["exp_avg"],
                                           rtol=2e-5, atol=2e-6)
                torch.testing.assert_close(actual["exp_avg_sq"].cpu(), expected["exp_avg_sq"],
                                           rtol=2e-5, atol=2e-6)
                round_trip = torch.optim.Adam([torch.nn.Parameter(restored.detach().cpu())])
                round_trip.load_state_dict(copy.deepcopy(candidate.state_dict()))
                self.assertEqual(int(next(iter(round_trip.state.values()))["step"].item()), 8)


if __name__ == "__main__":
    unittest.main()
