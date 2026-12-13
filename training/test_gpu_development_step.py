import json
import os
import subprocess
import unittest

import torch

from gpu_development_step import apply_development
from gpu_development_rules import state_development_actions


class GpuDevelopmentStepTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("EVOLUTION_ROUND_ORACLE"), "development oracle not configured")
    def test_actions_match_cpp_engine(self):
        output = subprocess.run([os.environ["EVOLUTION_ROUND_ORACLE"], "--development"],
                                check=True, capture_output=True, text=True)
        examples = [json.loads(line) for line in output.stdout.splitlines()]
        self.assertEqual(len(examples), 1000)
        self.assertEqual({entry["kind"] for entry in examples}, {0, 1, 2, 3})
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count()) if
                       torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))

        def encode(batch, key):
            n = len(batch)
            hands = torch.zeros(n, 2, 4)
            hand_traits = torch.zeros(n, 2, 4, 2)
            hand_mask = torch.zeros(n, 2, 4, dtype=torch.bool)
            animal_cards = torch.zeros(n, 2, 3)
            animal_mask = torch.zeros(n, 2, 3, dtype=torch.bool)
            trait_ids = torch.zeros(n, 2, 3, 2)
            trait_cards = torch.zeros(n, 2, 3, 2)
            first = torch.zeros(n, 2)
            second = torch.zeros(n, 2)
            pair_traits = torch.zeros(n, 2)
            pair_cards = torch.zeros(n, 2)
            pair_mask = torch.zeros(n, 2, dtype=torch.bool)
            for row, example in enumerate(batch):
                state = example[key]
                for player in range(2):
                    for slot, (card, primary, secondary) in enumerate(state["hands"][player]):
                        hands[row, player, slot] = card
                        hand_traits[row, player, slot] = torch.tensor([primary, secondary])
                        hand_mask[row, player, slot] = True
                    for slot, animal in enumerate(state["boards"][player]):
                        animal_cards[row, player, slot] = animal["card"]
                        animal_mask[row, player, slot] = True
                        for item, (card, trait) in enumerate(animal["traits"]):
                            trait_cards[row, player, slot, item] = card
                            trait_ids[row, player, slot, item] = trait
                for slot, (a, b, trait, card) in enumerate(state["pairs"]):
                    first[row, slot] = a
                    second[row, slot] = b
                    pair_traits[row, slot] = trait
                    pair_cards[row, slot] = card
                    pair_mask[row, slot] = True
            return (hands, hand_traits, hand_mask, animal_cards, animal_mask, trait_ids,
                    trait_cards, first, second, pair_traits, pair_cards, pair_mask)

        for start in range(0, len(examples), 32):
            batch = examples[start:start + 32]
            before = encode(batch, "before")
            after = encode(batch, "after")
            actions = (torch.zeros(len(batch)),) + tuple(
                torch.tensor([entry[field] for entry in batch])
                for field in ("kind", "card", "first", "second", "property")
            ) + (torch.ones(len(batch), dtype=torch.bool),)
            for device in devices:
                options = state_development_actions(
                    before[1].to(device), before[2].to(device), before[5].to(device),
                    before[4].to(device), before[7].to(device), before[8].to(device),
                    before[11].to(device), actions[0].to(device)
                )
                options = [value.cpu() for value in options]
                for row, entry in enumerate(batch):
                    kind = entry["kind"]
                    if kind == 0:
                        self.assertTrue(options[0][row, entry["card"]])
                    elif kind == 1:
                        self.assertTrue(options[1][row, entry["card"], entry["property"],
                                                   entry["first"]])
                    elif kind == 2:
                        self.assertTrue(options[2][row, entry["card"], entry["property"],
                                                   entry["first"], entry["second"]])
                actual = apply_development(*(value.to(device) for value in before + actions))
                for got, want in zip(actual[:-1], after):
                    torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
                self.assertFalse(actual[-1].cpu().any())

    def test_actions_and_capacity_errors(self):
        batch, players, hand_slots, animal_slots, trait_slots, pair_slots = 6, 2, 4, 3, 2, 2
        hands = torch.zeros(batch, players, hand_slots)
        hands[:, 0, :3] = torch.tensor([11, 12, 13])
        hand_mask = hands != 0
        hand_traits = torch.zeros(batch, players, hand_slots, 2)
        hand_traits[:, 0, :3] = torch.tensor([[2, 18], [4, 19], [8, 0]])
        cards = torch.zeros(batch, players, animal_slots)
        cards[:, 0, :2] = torch.tensor([20, 21])
        cards[:, 1, 0] = 22
        animal_mask = cards != 0
        traits = torch.zeros(batch, players, animal_slots, trait_slots)
        trait_cards = torch.zeros_like(traits)
        traits[:, 1, 0, 0] = 2
        trait_cards[:, 1, 0, 0] = 23
        pair_first = torch.zeros(batch, pair_slots)
        pair_second = torch.zeros_like(pair_first)
        pair_traits = torch.zeros_like(pair_first)
        pair_cards = torch.zeros_like(pair_first)
        pair_mask = torch.zeros(batch, pair_slots, dtype=torch.bool)
        active = torch.zeros(batch)
        kind = torch.tensor([0, 1, 2, 3, 0, 1])
        choice = torch.tensor([1, 1, 2, 0, 0, 0])
        first = torch.tensor([0, 3, 0, 0, 0, 3])
        second = torch.tensor([0, 0, 1, 0, 0, 0])
        prop = torch.zeros(batch)
        legal = torch.ones(batch, dtype=torch.bool)
        cards[4, 0, 2] = 24
        animal_mask[4, 0, 2] = True
        traits[5, 1, 0, 1] = 7
        trait_cards[5, 1, 0, 1] = 25
        inputs = (hands, hand_traits, hand_mask, cards, animal_mask, traits, trait_cards,
                  pair_first, pair_second, pair_traits, pair_cards, pair_mask,
                  active, kind, choice, first, second, prop, legal)
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count()) if
                       torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for device in devices:
            result = [value.cpu() for value in apply_development(
                *(value.to(device) for value in inputs)
            )]
            with self.subTest(device=str(device)):
                self.assertEqual(result[-1].tolist(), [False, False, False, False, True, True])
                self.assertEqual(result[0][0, 0].tolist(), [11, 13, 0, 0])
                self.assertEqual(result[0][1, 0].tolist(), [11, 13, 0, 0])
                self.assertEqual(result[0][2, 0].tolist(), [11, 12, 0, 0])
                self.assertEqual(result[3][0, 0].tolist(), [20, 21, 12])
                self.assertEqual(result[5][1, 1, 0].tolist(), [2, 4])
                self.assertEqual(result[6][1, 1, 0].tolist(), [23, 12])
                self.assertEqual(result[7][2, 0].item(), 0)
                self.assertEqual(result[8][2, 0].item(), 1)
                self.assertEqual(result[9][2, 0].item(), 8)
                self.assertEqual(result[10][2, 0].item(), 13)
                self.assertTrue(result[11][2, 0].item())
                for index in range(12):
                    torch.testing.assert_close(result[index][3], inputs[index][3], rtol=0, atol=0)
                    torch.testing.assert_close(result[index][4], inputs[index][4], rtol=0, atol=0)
                    torch.testing.assert_close(result[index][5], inputs[index][5], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
