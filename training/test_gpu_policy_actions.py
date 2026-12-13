import copy
import json
import os
import random
import subprocess
import unittest
from pathlib import Path

import torch

from gpu_observation import build_observation
from gpu_policy_actions import development_policy_actions, feeding_policy_actions
from simulator_process import simulator_launch
from structured_policy import StructuredPolicy, _collate
import test_gpu_observation


@unittest.skipUnless(os.environ.get("EVOLUTION_SIMULATOR_EXE"), "native simulator not configured")
class GpuPolicyActionTests(unittest.TestCase):
    def test_candidates_and_logits_match_native_games(self):
        executable = Path(os.environ["EVOLUTION_SIMULATOR_EXE"]).resolve()
        rng = random.Random(33174)
        examples = {(players, phase): [] for players in (2, 3, 4)
                    for phase in ("development", "feeding")}
        for players in (2, 3, 4):
            command, env = simulator_launch(executable, 0, 4, players)
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, encoding="utf-8", env=env)
            try:
                for line in process.stdout:
                    message = json.loads(line)
                    if message["type"] != "decision":
                        continue
                    key = (players, message["phase"])
                    if key in examples and len(examples[key]) < 48:
                        examples[key].append(message)
                    choice = rng.randrange(len(message["actions"]))
                    process.stdin.write(f"{choice}\n")
                    process.stdin.flush()
                self.assertEqual(process.wait(), 0, process.stderr.read())
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                process.stdin.close()
                process.stdout.close()
                process.stderr.close()
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count()) if
                       torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        torch.manual_seed(1657)
        reference = StructuredPolicy().eval()
        for (players, phase), data in examples.items():
            self.assertGreater(len(data), 10)
            for start in range(0, len(data), 8):
                group = data[start:start + 8]
                state, viewer = test_gpu_observation.GpuObservationTests._reconstruct(group, players)
                expected_input = _collate(group, "cpu")
                with torch.no_grad():
                    expected_logits = reference._encode(expected_input)[0]
                for device in devices:
                    model = copy.deepcopy(reference).to(device)
                    gpu_state = {key: value.to(device) for key, value in state.items()}
                    with torch.no_grad():
                        observation, trait_slots = build_observation(
                            gpu_state, viewer.to(device), return_trait_slots=True)
                        candidates = (development_policy_actions(observation) if phase == "development"
                                      else feeding_policy_actions(observation, trait_slots))
                        actual_logits = model._encode(observation + candidates)[0].cpu()
                    candidate_cpu = tuple(value.cpu() for value in candidates)
                    for row, example in enumerate(group):
                        actual = {}
                        for index in candidate_cpu[-1][row].nonzero().flatten().tolist():
                            key = tuple(int(candidate_cpu[field][row, index]) for field in range(5))
                            key += (int(candidate_cpu[5][row, index, 1]),
                                    round(float(candidate_cpu[5][row, index, 0]) * 5))
                            self.assertNotIn(key, actual)
                            actual[key] = actual_logits[row, index]
                        native = {}
                        for index, action in enumerate(example["actions"]):
                            key = (action["kind_id"], action["trait_id"], action["card_index"],
                                   action["first_animal"], action["second_animal"], action["property"],
                                   round(action["amount"] * 5))
                            self.assertNotIn(key, native)
                            native[key] = expected_logits[row, index]
                        self.assertEqual(actual.keys(), native.keys())
                        for key in native:
                            torch.testing.assert_close(actual[key], native[key], rtol=2e-4, atol=2e-5)


if __name__ == "__main__":
    unittest.main()
