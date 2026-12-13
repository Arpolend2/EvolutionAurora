import json
import os
import subprocess
import unittest

import torch

from gpu_compaction import compact_dead


@unittest.skipUnless(os.environ.get("EVOLUTION_DEFENSE_ORACLE"), "defense oracle not configured")
class GpuEatenBoardTests(unittest.TestCase):
    def test_eaten_board_and_discard_order_match_cpp(self):
        output = subprocess.run([os.environ["EVOLUTION_DEFENSE_ORACLE"], "--eaten-board"],
                                check=True, capture_output=True, text=True)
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
        for players in (2, 3, 4):
            batch_data = [e for e in examples if e["players"] == players]
            batch, capacity, pair_capacity, discard_capacity = len(batch_data), 3, players * 2, 12
            shape = (batch, players, capacity)
            mask = torch.zeros(shape, dtype=torch.bool)
            alive = torch.zeros_like(mask)
            cards = torch.zeros(shape)
            ids = torch.zeros_like(cards)
            poisoned = torch.zeros(shape, dtype=torch.bool)
            trait_cards = torch.zeros(*shape, 5)
            pair_first = torch.zeros(batch, pair_capacity)
            pair_second = torch.zeros_like(pair_first)
            pair_cards = torch.zeros_like(pair_first)
            pair_mask = torch.zeros(batch, pair_capacity, dtype=torch.bool)
            discard = torch.zeros(batch, players, discard_capacity)
            discard_mask = torch.zeros_like(discard, dtype=torch.bool)
            expected_cards = torch.zeros_like(cards)
            expected_ids = torch.zeros_like(cards)
            expected_poisoned = torch.zeros_like(poisoned)
            expected_mask = torch.zeros_like(mask)
            expected_first = torch.zeros_like(pair_first)
            expected_second = torch.zeros_like(pair_second)
            expected_pairs = torch.zeros_like(pair_mask)
            expected_pair_cards = torch.zeros_like(pair_cards)
            expected_discard = torch.zeros_like(discard)
            expected_discard_mask = torch.zeros_like(discard_mask)
            for row, example in enumerate(batch_data):
                counts, new_counts = [0] * players, [0] * players
                old_indices, new_indices = {}, {}
                target_poison = False
                for animal in example["animals"]:
                    owner, slot = animal["owner"], counts[animal["owner"]]
                    counts[owner] += 1
                    old_indices[animal["id"]] = owner * capacity + slot
                    ids[row, owner, slot] = animal["id"]
                    cards[row, owner, slot] = animal["card"]
                    poisoned[row, owner, slot] = animal["poisoned"]
                    mask[row, owner, slot] = True
                    alive[row, owner, slot] = animal["id"] != example["target"]
                    count_traits = len(animal["traitCards"])
                    trait_cards[row, owner, slot, :count_traits] = torch.tensor(animal["traitCards"])
                    if animal["id"] == example["target"]:
                        target_poison = 14 in animal["traits"]
                attacker_index = old_indices[example["attacker"]]
                poisoned[row, attacker_index // capacity, attacker_index % capacity] |= target_poison
                for owner, animal_id, card, poison, _, _, _ in example["afterAnimals"]:
                    slot = new_counts[owner]
                    new_counts[owner] += 1
                    new_indices[animal_id] = owner * capacity + slot
                    expected_ids[row, owner, slot] = animal_id
                    expected_cards[row, owner, slot] = card
                    expected_poisoned[row, owner, slot] = poison
                    expected_mask[row, owner, slot] = True
                for index, (first, second, card, _, _) in enumerate(example["pairs"]):
                    pair_first[row, index] = old_indices[first]
                    pair_second[row, index] = old_indices[second]
                    pair_cards[row, index] = card
                    pair_mask[row, index] = True
                for index, (first, second, card, _, _) in enumerate(example["afterPairs"]):
                    expected_first[row, index] = new_indices[first]
                    expected_second[row, index] = new_indices[second]
                    expected_pair_cards[row, index] = card
                    expected_pairs[row, index] = True
                for owner, values in enumerate(example["discards"]):
                    expected_discard[row, owner, :len(values)] = torch.tensor(values)
                    expected_discard_mask[row, owner, :len(values)] = True
            for device in devices:
                args = (mask, alive, (cards, ids, poisoned), trait_cards,
                        pair_first, pair_second, pair_mask, (pair_cards,), discard, discard_mask)
                args = tuple(tuple(v.to(device) for v in x) if isinstance(x, tuple) else x.to(device)
                             for x in args)
                result = compact_dead(*args, pairs_before_animals=False)
                checks = ((result[0], expected_mask), (result[1][0], expected_cards),
                          (result[1][1], expected_ids), (result[1][2], expected_poisoned),
                          (result[2][0], expected_first), (result[2][1], expected_second),
                          (result[2][2], expected_pairs), (result[2][3], expected_pair_cards),
                          (result[3], expected_discard), (result[4], expected_discard_mask),
                          (result[5], torch.zeros(batch, dtype=torch.bool)))
                for got, want in checks:
                    torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
