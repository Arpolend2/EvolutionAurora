import json
import os
import subprocess
import unittest
import warnings

import torch

from gpu_compaction import _pack_many, compact_dead


class GpuCompactionTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_discard_matches_dense_selector_on_directml(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        torch.manual_seed(614)
        batch, players, animals, traits, pairs, capacity = 12, 3, 5, 3, 4, 16
        shape = (batch, players, animals)
        mask = torch.rand(shape, device=device) > 0.2
        survivors = mask & (torch.rand(shape, device=device) > 0.5)
        cards = torch.arange(1, batch * players * animals + 1, dtype=torch.float32,
                             device=device).reshape(shape)
        trait_cards = torch.where(
            torch.rand((*shape, traits), device=device) > 0.4,
            torch.full((*shape, traits), 300., dtype=torch.float32, device=device), 0)
        first = torch.randint(players * animals, (batch, pairs), device=device).float()
        second = torch.randint(players * animals, (batch, pairs), device=device).float()
        pair_mask = torch.rand((batch, pairs), device=device) > 0.3
        pair_cards = torch.arange(1, batch * pairs + 1, dtype=torch.float32,
                                  device=device).reshape(batch, pairs)
        indices = torch.arange(players * animals, dtype=torch.float32, device=device)
        alive = survivors.reshape(batch, -1)
        first_alive = ((first.unsqueeze(-1) == indices) & alive.unsqueeze(1)).any(dim=-1)
        second_alive = ((second.unsqueeze(-1) == indices) & alive.unsqueeze(1)).any(dim=-1)
        removed = pair_mask & ~(first_alive & second_alive)
        player = torch.arange(players, dtype=torch.float32, device=device).view(1, players, 1)
        pair_removed = (torch.floor(first / animals).unsqueeze(1) == player) & removed.unsqueeze(1)
        pair_values = pair_cards.unsqueeze(1).expand(-1, players, -1)
        dead = mask & ~survivors
        animal_values = torch.cat((cards.unsqueeze(-1), trait_cards), dim=-1).reshape(batch, players, -1)
        animal_removed = torch.cat((dead.unsqueeze(-1),
                                    dead.unsqueeze(-1) & (trait_cards != 0)), dim=-1).reshape(
                                        batch, players, -1)
        slot = torch.arange(capacity, dtype=torch.float32, device=device).view(1, 1, -1)
        counts = torch.randint(0, capacity + 1, (batch, players, 1), device=device).float()
        discard_mask = slot < counts
        discard = torch.where(discard_mask, torch.full_like(discard_mask, 777, dtype=torch.float32), 0)
        args = (mask, survivors, (cards,), trait_cards, first, second, pair_mask,
                (pair_cards,), discard, discard_mask)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*fall back.*")
            for pairs_before in (True, False):
                values = torch.cat((pair_values, animal_values) if pairs_before else
                                   (animal_values, pair_values), dim=-1)
                keep = torch.cat((pair_removed, animal_removed) if pairs_before else
                                 (animal_removed, pair_removed), dim=-1)
                destinations = counts + keep.to(torch.float32).cumsum(dim=-1) - 1
                take = ((slot.unsqueeze(-1) == destinations.unsqueeze(2)) &
                        keep.unsqueeze(2)).to(torch.float32)
                appended = torch.matmul(take, values.unsqueeze(-1)).squeeze(-1)
                added = take.sum(dim=-1) > 0
                overflow = (counts.squeeze(-1) + keep.to(torch.float32).sum(dim=-1) >
                            capacity).any(dim=-1)
                expected = torch.where(overflow[:, None, None], discard,
                                       torch.where(added, appended, discard))
                expected_mask = torch.where(overflow[:, None, None], discard_mask, discard_mask | added)
                result = compact_dead(*args, pairs_before_animals=pairs_before)
                self.assertTrue((result[3] == expected).all().item())
                self.assertTrue((result[4] == expected_mask).all().item())
                self.assertTrue((result[5] == overflow).all().item())

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_large_multiplayer_discard_order_on_directml(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        batch, capacity = 64, 84
        for players in (3, 4):
            with self.subTest(players=players), warnings.catch_warnings():
                warnings.filterwarnings("error", message=".*fall back.*")
                animal = torch.arange(capacity, dtype=torch.float32, device=device).view(1, 1, -1)
                player = torch.arange(players, dtype=torch.float32, device=device).view(1, -1, 1)
                trait = torch.arange(capacity, dtype=torch.float32, device=device).view(1, 1, 1, -1)
                shape = (batch, players, capacity)
                mask = (animal < 2).expand(shape)
                survivors = (animal == 1).expand(shape)
                cards = torch.where(mask, player * 10 + animal + 1, 0)
                trait_cards = torch.where(
                    (animal.unsqueeze(-1) == 0) & (trait < 2),
                    2000 + player.unsqueeze(-1) * 10 + trait, 0).expand(
                        batch, players, capacity, capacity)
                pair_index = torch.arange(capacity, dtype=torch.float32, device=device).view(1, -1)
                pair_mask = (pair_index == 0).expand(batch, -1)
                pair_first = torch.zeros(batch, capacity, dtype=torch.float32, device=device)
                pair_second = torch.ones_like(pair_first)
                pair_cards = torch.where(pair_mask, torch.full_like(pair_first, 1000), 0)
                slot = torch.arange(capacity, dtype=torch.float32, device=device).view(1, 1, -1)
                discard_mask = (slot == 0).expand(shape)
                discard = torch.where(
                    discard_mask, torch.full(shape, 9000., dtype=torch.float32, device=device), 0)
                args = (mask, survivors, (cards,), trait_cards, pair_first, pair_second,
                        pair_mask, (pair_cards,), discard, discard_mask)
                for pairs_before in (True, False):
                    result = compact_dead(*args, pairs_before_animals=pairs_before)
                    is_first = player == 0
                    shift = is_first.to(torch.float32) if pairs_before else torch.zeros_like(player)
                    expected = torch.zeros_like(player + slot)
                    expected = torch.where(slot == 0, torch.full_like(expected, 9000), expected)
                    expected = torch.where(slot == 1 + shift, player * 10 + 1, expected)
                    expected = torch.where(slot == 2 + shift, 2000 + player * 10, expected)
                    expected = torch.where(slot == 3 + shift, 2001 + player * 10, expected)
                    pair_slot = 1 if pairs_before else 4
                    expected = torch.where((slot == pair_slot) & is_first,
                                           torch.full_like(expected, 1000), expected)
                    self.assertFalse(result[5].any().item())
                    self.assertTrue((result[3] == expected).all().item())
                    self.assertTrue((result[4] == (slot < 4 + is_first.to(torch.float32))).all().item())

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_large_pack_many_preserves_order_and_dtypes_on_directml(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        batch, players, capacity = 64, 4, 84
        slot = torch.arange(capacity, dtype=torch.float32, device=device).view(1, 1, -1)
        player = torch.arange(players, dtype=torch.float32, device=device).view(1, -1, 1)
        game = torch.arange(batch, dtype=torch.float32, device=device).view(-1, 1, 1)
        offset = game * 10000 + player * 1000
        mode = (game + player).remainder(3)
        keep = (mode == 0) | ((mode == 1) & (slot.remainder(3) != 0))
        trait = torch.arange(capacity, dtype=torch.float32, device=device).view(1, 1, 1, -1)
        source_slot = torch.where(mode == 0, slot, slot + 1 + torch.floor(slot / 2))
        valid = (mode == 0) | ((mode == 1) & (slot < 56))

        def attack_fields(index):
            board = offset + index
            traits = (board * 100).unsqueeze(-1) + trait
            return (board, board + 1, board + 2, board + 3,
                    board.remainder(2) == 0, board.remainder(3) == 0, board.remainder(4) == 0,
                    traits, traits + 1, traits.remainder(2) == 0, traits - 2, traits - 1)

        fields = attack_fields(slot)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*fall back.*")
            for actual, expected, original in zip(
                    _pack_many(fields, keep), attack_fields(source_slot), fields):
                self.assertEqual(actual.dtype, original.dtype)
                self.assertEqual(actual.device, device)
                mask = valid.unsqueeze(-1) if expected.ndim == 4 else valid
                self.assertTrue((actual == torch.where(mask, expected, 0)).all().item())

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_pack_aligned_fields_on_directml(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        base = torch.arange(16, dtype=torch.float32, device=device).reshape(2, 2, 4)
        keep = base.remainder(3) != 1
        fields = (base + 1, (base + 100).to(torch.int32), base.remainder(2) == 0,
                  torch.stack((base + 1, base + 101), dim=-1))
        indices = torch.tensor([[[0, 2, 3, -1], [5, 6, -1, -1]],
                                [[8, 9, 11, -1], [12, 14, 15, -1]]],
                               dtype=torch.float32, device=device)
        occupied = indices >= 0
        expected = (torch.where(occupied, indices + 1, 0),
                    torch.where(occupied, indices + 100, 0).to(torch.int32),
                    occupied & (indices.remainder(2) == 0),
                    torch.stack((torch.where(occupied, indices + 1, 0),
                                 torch.where(occupied, indices + 101, 0)), dim=-1))
        for actual, wanted, original in zip(_pack_many(fields, keep), expected, fields):
            self.assertEqual(actual.device, device)
            self.assertEqual(actual.dtype, original.dtype)
            self.assertTrue((actual == wanted).all().item())

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_compaction_preserves_overflow_and_pair_order_on_directml(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        cards = torch.arange(1, 13, dtype=torch.float32, device=device).reshape(2, 2, 3)
        mask = torch.ones_like(cards, dtype=torch.bool)
        survivors = (cards == 2) | (cards == 3) | (cards == 4)
        flags = cards.remainder(2) == 0
        traits = (cards + 20).unsqueeze(-1)
        first = torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.float32, device=device)
        second = torch.tensor([[3, 3, 5], [3, 3, 5]], dtype=torch.float32, device=device)
        pair_mask = torch.ones_like(first, dtype=torch.bool)
        pair_cards = torch.tensor([[101, 102, 103], [101, 102, 103]],
                                  dtype=torch.float32, device=device)
        row = torch.arange(2, dtype=torch.float32, device=device).view(2, 1, 1)
        discard = torch.where(row == 1, torch.full((2, 2, 4), 999., dtype=torch.float32,
                                                  device=device),
                              torch.zeros((2, 2, 4), dtype=torch.float32, device=device))
        discard_mask = (row == 1).expand_as(discard)
        result = compact_dead(mask, survivors, (cards, flags, traits), traits,
                              first, second, pair_mask, (pair_cards,), discard, discard_mask)
        expected_cards = torch.tensor([[[2, 3, 0], [4, 0, 0]],
                                       [[7, 8, 9], [10, 11, 12]]],
                                      dtype=torch.float32, device=device)
        expected_discard = torch.tensor([[[101, 103, 1, 21], [5, 25, 6, 26]],
                                         [[999, 999, 999, 999], [999, 999, 999, 999]]],
                                        dtype=torch.float32, device=device)
        self.assertEqual(result[5].cpu().tolist(), [False, True])
        self.assertTrue((result[1][0] == expected_cards).all().item())
        self.assertTrue((result[1][1] == ((expected_cards != 0) &
                                       (expected_cards.remainder(2) == 0))).all().item())
        expected_traits = torch.where(expected_cards != 0, expected_cards + 20, 0).unsqueeze(-1)
        self.assertTrue((result[1][2] == expected_traits).all().item())
        self.assertTrue((result[3] == expected_discard).all().item())
        self.assertTrue(result[4].all().item())
        for actual, wanted in zip(result[2], (
                torch.tensor([[0, 0, 0], [0, 1, 2]], dtype=torch.float32, device=device),
                torch.tensor([[3, 0, 0], [3, 3, 5]], dtype=torch.float32, device=device),
                torch.tensor([[1, 0, 0], [1, 1, 1]], dtype=torch.float32, device=device).bool(),
                torch.tensor([[102, 0, 0], [101, 102, 103]], dtype=torch.float32, device=device))):
            self.assertTrue((actual == wanted).all().item())

    def test_round_deaths_match_cpp(self):
        executable = os.environ.get("EVOLUTION_ROUND_ORACLE")
        if not executable:
            self.skipTest("EVOLUTION_ROUND_ORACLE is not set")
        output = subprocess.run([executable], check=True, capture_output=True, text=True)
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
            batch, capacity, pair_capacity, discard_capacity = len(batch_data), 4, 7, 70
            mask = torch.zeros(batch, players, capacity, dtype=torch.bool)
            alive = torch.zeros_like(mask)
            cards = torch.zeros(batch, players, capacity)
            traits = torch.zeros(batch, players, capacity, 6)
            trait_cards = torch.zeros_like(traits)
            pair_first = torch.zeros(batch, pair_capacity)
            pair_second = torch.zeros_like(pair_first)
            pair_mask = torch.zeros(batch, pair_capacity, dtype=torch.bool)
            pair_cards = torch.zeros_like(pair_first)
            discard = torch.zeros(batch, players, discard_capacity)
            discard_mask = torch.zeros_like(discard, dtype=torch.bool)
            expected_cards = torch.zeros_like(cards)
            expected_traits = torch.zeros_like(traits)
            expected_trait_cards = torch.zeros_like(trait_cards)
            expected_mask = torch.zeros_like(mask)
            expected_first = torch.zeros_like(pair_first)
            expected_second = torch.zeros_like(pair_second)
            expected_pairs = torch.zeros_like(pair_mask)
            expected_pair_cards = torch.zeros_like(pair_cards)
            expected_discard = torch.zeros_like(discard)
            expected_discard_mask = torch.zeros_like(discard_mask)
            for row, example in enumerate(batch_data):
                counts = [0] * players
                alive_counts = [0] * players
                flat_slots, new_slots = [], []
                for index, animal in enumerate(example["animals"]):
                    owner = animal["owner"]
                    pos = counts[owner]
                    counts[owner] += 1
                    flat_slots.append(owner * capacity + pos)
                    mask[row, owner, pos] = True
                    alive[row, owner, pos] = example["survivors"][index]
                    cards[row, owner, pos] = animal["card"]
                    n = len(animal["traits"])
                    traits[row, owner, pos, :n] = torch.tensor(animal["traits"])
                    trait_cards[row, owner, pos, :n] = torch.tensor(animal["trait_cards"])
                    if example["survivors"][index]:
                        new_pos = alive_counts[owner]
                        alive_counts[owner] += 1
                        new_slots.append(owner * capacity + new_pos)
                        expected_mask[row, owner, new_pos] = True
                        expected_cards[row, owner, new_pos] = animal["card"]
                        expected_traits[row, owner, new_pos] = traits[row, owner, pos]
                        expected_trait_cards[row, owner, new_pos] = trait_cards[row, owner, pos]
                    else:
                        new_slots.append(-1)
                out_pair = 0
                for index, (first, second) in enumerate(example["pairs"]):
                    pair_first[row, index] = flat_slots[first]
                    pair_second[row, index] = flat_slots[second]
                    pair_cards[row, index] = example["pair_cards"][index]
                    pair_mask[row, index] = True
                    if example["remaining_pairs"][index]:
                        expected_first[row, out_pair] = new_slots[first]
                        expected_second[row, out_pair] = new_slots[second]
                        expected_pair_cards[row, out_pair] = example["pair_cards"][index]
                        expected_pairs[row, out_pair] = True
                        out_pair += 1
                for player, values in enumerate(example["discarded_cards"]):
                    expected_discard[row, player, :len(values)] = torch.tensor(values)
                    expected_discard_mask[row, player, :len(values)] = True
            for device in devices:
                args = (mask, alive, (cards, traits, trait_cards), trait_cards,
                        pair_first, pair_second, pair_mask, (pair_cards,), discard, discard_mask)
                args = tuple(tuple(v.to(device) for v in x) if isinstance(x, tuple) else x.to(device)
                             for x in args)
                result = compact_dead(*args)
                checks = ((result[0], expected_mask), (result[1][0], expected_cards),
                          (result[1][1], expected_traits), (result[1][2], expected_trait_cards),
                          (result[2][0], expected_first), (result[2][1], expected_second),
                          (result[2][2], expected_pairs), (result[2][3], expected_pair_cards),
                          (result[3], expected_discard), (result[4], expected_discard_mask),
                          (result[5], torch.zeros(batch, dtype=torch.bool)))
                for actual, expected in checks:
                    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
                existing = torch.zeros_like(discard)
                existing[:, :, 0] = 900000.
                existing_mask = torch.zeros_like(discard_mask)
                existing_mask[:, :, 0] = True
                with_prior = compact_dead(*args[:8], existing.to(device), existing_mask.to(device))
                shifted = torch.zeros_like(expected_discard)
                shifted[:, :, 0] = 900000.
                shifted[:, :, 1:] = expected_discard[:, :, :-1]
                shifted_mask = torch.zeros_like(expected_discard_mask)
                shifted_mask[:, :, 0] = True
                shifted_mask[:, :, 1:] = expected_discard_mask[:, :, :-1]
                torch.testing.assert_close(with_prior[3].cpu(), shifted, rtol=0, atol=0)
                torch.testing.assert_close(with_prior[4].cpu(), shifted_mask, rtol=0, atol=0)
                overflow_row = next(i for i, example in enumerate(batch_data)
                                    if sum(example["discarded"]) > 0)
                one = lambda value: value[overflow_row:overflow_row + 1].to(device)
                full_discard = torch.full((1, players, 1), 900000., device=device)
                full_mask = torch.ones((1, players, 1), dtype=torch.bool, device=device)
                overflow = compact_dead(one(mask), one(alive),
                                        (one(cards), one(traits), one(trait_cards)),
                                        one(trait_cards), one(pair_first), one(pair_second),
                                        one(pair_mask), (one(pair_cards),), full_discard, full_mask)
                self.assertTrue(bool(overflow[5].cpu().item()))
                unchanged = ((overflow[0], one(mask)), (overflow[1][0], one(cards)),
                             (overflow[1][1], one(traits)), (overflow[1][2], one(trait_cards)),
                             (overflow[2][0], one(pair_first)), (overflow[2][1], one(pair_second)),
                             (overflow[2][2], one(pair_mask)), (overflow[2][3], one(pair_cards)),
                             (overflow[3], full_discard), (overflow[4], full_mask))
                for actual, expected in unchanged:
                    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
