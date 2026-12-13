import json
import os
import subprocess
import unittest
from unittest import mock
import warnings

import torch

from gpu_feeding_step import feed_and_resolve
from gpu_food_step import food_receivers
from gpu_pair_rules import pair_options, process_pair_effects, resolve_first_pair


class GpuPairRulesTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_large_pair_options_on_directml(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        batch, animals, pairs, event_capacity = 64, 336, 84, 87
        food = torch.zeros((batch, animals), dtype=torch.float32, device=device)
        sleeping = torch.zeros_like(food, dtype=torch.bool)
        animal_mask = torch.ones_like(sleeping)
        owners = torch.zeros_like(food)
        traits = torch.zeros((batch, animals, 1), dtype=torch.float32, device=device)
        fat = torch.zeros_like(traits, dtype=torch.bool)
        first = torch.zeros((batch, pairs), dtype=torch.float32, device=device)
        second = torch.ones_like(first)
        pair_trait = torch.full_like(first, 3)
        pair_mask = torch.ones_like(first, dtype=torch.bool)
        last = torch.full_like(first, -1)
        event_ids = torch.arange(event_capacity, dtype=torch.float32, device=device)
        events = event_ids.remainder(4).unsqueeze(0).expand(batch, -1)
        event_mask = torch.ones_like(events, dtype=torch.bool)
        event_supply = torch.zeros_like(event_mask)
        supply = torch.ones(batch, dtype=torch.float32, device=device)
        turn = torch.ones_like(supply)
        active = torch.zeros_like(supply)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*fall back.*")
            options, partner = pair_options(
                food, sleeping, animal_mask, owners, traits, fat, first, second, pair_trait,
                pair_mask, last, events, event_mask, event_supply, supply, turn, active, 4)
        self.assertTrue((options == (event_ids < 2).view(1, -1, 1)).all().item())
        self.assertTrue((partner == torch.where(events.unsqueeze(-1) == 0,
                                                torch.ones_like(partner),
                                                torch.zeros_like(partner))).all().item())

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_pair_options_match_dense_source_selection_on_directml(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        torch.manual_seed(715)
        batch, animals, pairs, event_capacity = 32, 8, 6, 9
        food = (torch.rand(batch, animals, device=device) > 0.6).float()
        sleeping = torch.rand(batch, animals, device=device) > 0.9
        mask = torch.rand(batch, animals, device=device) > 0.1
        owners = torch.arange(animals, dtype=torch.float32, device=device).unsqueeze(0).expand(
            batch, -1).remainder(4)
        traits = torch.zeros((batch, animals, 2), dtype=torch.float32, device=device)
        fat = torch.zeros_like(traits, dtype=torch.bool)
        first = torch.randint(-1, animals + 1, (batch, pairs), device=device).float()
        second = torch.randint(-1, animals + 1, (batch, pairs), device=device).float()
        pair_trait = torch.where(torch.rand((batch, pairs), device=device) > 0.5,
                                 torch.full_like(first, 3), torch.full_like(first, 11))
        pair_mask = torch.rand((batch, pairs), device=device) > 0.2
        last = torch.where(torch.rand((batch, pairs), device=device) > 0.8,
                           torch.ones_like(first), torch.zeros_like(first))
        events = torch.randint(-1, animals + 1, (batch, event_capacity), device=device).float()
        event_mask = torch.rand((batch, event_capacity), device=device) > 0.2
        event_supply = torch.rand((batch, event_capacity), device=device) > 0.5
        supply = torch.randint(0, 3, (batch,), device=device).float()
        turn = torch.ones(batch, dtype=torch.float32, device=device)
        active = torch.randint(0, 4, (batch,), device=device).float()
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*fall back.*")
            args = (food, sleeping, mask, owners, traits, fat, first, second, pair_trait,
                    pair_mask, last, events, event_mask, event_supply, supply, turn, active)
            actual, partner = pair_options(*args, player_count=4)
            indices = torch.arange(animals, dtype=torch.float32, device=device)
            source = events.unsqueeze(-1)
            expected_partner = torch.where(source == first.unsqueeze(1), second.unsqueeze(1),
                                           first.unsqueeze(1))
            partner_index = expected_partner.unsqueeze(-1) == indices
            receive = food_receivers(food, sleeping, mask, traits, fat, first, second,
                                     pair_trait, pair_mask)
            can_receive = (partner_index & receive[:, None, None, :]).any(dim=-1)
            partner_owner = (partner_index.to(torch.float32) * owners[:, None, None, :]).sum(dim=-1)
            eligible = (event_mask.unsqueeze(-1) & pair_mask.unsqueeze(1) &
                        ((source == first.unsqueeze(1)) | (source == second.unsqueeze(1))) &
                        (last != turn.unsqueeze(-1)).unsqueeze(1) & can_receive &
                        ((pair_trait != 11).unsqueeze(1) |
                         (event_supply.unsqueeze(-1) & (supply > 0)[:, None, None])))
            event_source = source.unsqueeze(-1) == indices
            seen = ((eligible.unsqueeze(-1) & event_source).to(torch.float32).cumsum(dim=1) *
                    event_source.to(torch.float32)).sum(dim=-1)
            eligible = eligible & (seen == 1)
            distance = partner_owner - active[:, None, None]
            distance = torch.where(distance < 0, distance + 4, distance)
            best = torch.where(eligible, distance, torch.full_like(distance, 4))
            best = best.flatten(start_dim=1).min(dim=1).values
            expected = eligible & (distance == best[:, None, None])
            self.assertTrue((partner == expected_partner).all().item())
            self.assertTrue((actual == expected).all().item())

    @unittest.skipUnless(os.environ.get("EVOLUTION_TEST_DIRECTML_NAME"), "DirectML not configured")
    def test_occupied_prefix_resolves_and_rolls_back_on_directml(self):
        import torch_directml
        name = os.environ["EVOLUTION_TEST_DIRECTML_NAME"]
        matches = [i for i in range(torch_directml.device_count())
                   if torch_directml.device_name(i).strip("\0") == name]
        self.assertEqual(len(matches), 1)
        device = torch_directml.device(matches[0])
        tensor = lambda values: torch.tensor(values, dtype=torch.float32, device=device)
        food = tensor([[1, 0, 0], [1, 0, 0]])
        light = torch.zeros_like(food)
        sleeping = torch.zeros_like(food, dtype=torch.bool)
        animals = torch.ones_like(sleeping)
        owners = tensor([[0, 1, 1], [0, 1, 1]])
        traits = torch.zeros((2, 3, 1), dtype=torch.float32, device=device)
        fat = torch.zeros_like(traits, dtype=torch.bool)
        first = tensor([[0, 1, -1, -1], [0, 1, -1, -1]])
        second = tensor([[1, 2, -1, -1], [1, 2, -1, -1]])
        pair_traits = tensor([[3, 3, 0, 0], [11, 3, 0, 0]])
        last = torch.full_like(first, -1)
        supply, turn, active = tensor([3, 1]), tensor([5, 5]), tensor([0, 0])

        def run(limit, event_capacity=3):
            ids = torch.arange(event_capacity, dtype=torch.float32, device=device)
            event_mask = (ids == 0).unsqueeze(0).expand(2, -1)
            events = torch.where(event_mask, torch.zeros_like(event_mask, dtype=torch.float32),
                                  torch.full_like(event_mask, -1, dtype=torch.float32))
            pair_ids = torch.arange(4, dtype=torch.float32, device=device)
            pairs = (pair_ids < limit).unsqueeze(0).expand(2, -1)
            return process_pair_effects(
                food, light, sleeping, animals, owners, traits, fat,
                first, second, pair_traits, pairs, last, events, event_mask, event_mask,
                supply, turn, active, 2, pair_limit=limit)

        for limit in (0, 1, 2):
            with self.subTest(limit=limit):
                if limit <= 1:
                    with mock.patch.object(torch.Tensor, "item",
                                           side_effect=AssertionError("unexpected host sync")):
                        result = run(limit)
                else:
                    result = run(limit)
                expected_food = tensor([[1, int(limit >= 1), int(limit >= 2)]] * 2)
                expected_last = torch.where(
                    torch.arange(4, dtype=torch.float32, device=device) < limit,
                    torch.full_like(last, 5), last)
                self.assertTrue((result[0] == expected_food).all().item())
                self.assertTrue((result[3] == expected_last).all().item())
                self.assertTrue((result[4] == -1).all().item())
                self.assertFalse(result[5].any().item())
                self.assertFalse(result[6].any().item())
                self.assertTrue((result[7] == tensor([3, int(limit == 0)])).all().item())
                self.assertFalse(result[8].any().item())

        overflow = run(2, event_capacity=2)
        self.assertTrue(overflow[8].all().item())
        for actual, original in zip((overflow[0], overflow[1], overflow[2],
                                     overflow[3], overflow[7]), (food, light, fat, last, supply)):
            self.assertTrue((actual == original).all().item())
        self.assertTrue(overflow[5][:, 0].all().item())
        self.assertFalse(overflow[5][:, 1].any().item())

    def test_pair_options_match_cpp(self):
        executable = os.environ.get("EVOLUTION_ROUND_ORACLE")
        if not executable:
            self.skipTest("EVOLUTION_ROUND_ORACLE is not set")
        output = subprocess.run([executable, "--pairs"], check=True, capture_output=True, text=True)
        examples = [json.loads(line) for line in output.stdout.splitlines()]
        self.assertEqual(len(examples), 1000)
        batch, capacity = len(examples), 11
        food = torch.zeros(batch, 4)
        sleeping = torch.zeros(batch, 4, dtype=torch.bool)
        traits = torch.zeros(batch, 4, 1)
        fat = torch.zeros(batch, 4, 1, dtype=torch.bool)
        pair_first = torch.full((batch, capacity), -1.)
        pair_second = pair_first.clone()
        pair_trait = torch.zeros_like(pair_first)
        pair_mask = torch.zeros_like(pair_first, dtype=torch.bool)
        pair_last = torch.full_like(pair_first, -1.)
        events = torch.full_like(pair_first, -1.)
        event_mask = torch.zeros_like(pair_mask)
        event_supply = torch.zeros_like(pair_mask)
        expected = torch.zeros(batch, capacity, capacity, dtype=torch.bool)
        expected_food = torch.zeros_like(food)
        expected_light = torch.zeros_like(food)
        expected_fat = torch.zeros_like(fat)
        expected_last = torch.full_like(pair_first, -1.)
        expected_events = torch.full_like(events, -1.)
        expected_event_mask = torch.zeros_like(event_mask)
        expected_event_supply = torch.zeros_like(event_supply)
        chain_food = torch.zeros_like(food)
        chain_light = torch.zeros_like(food)
        chain_fat = torch.zeros_like(fat)
        chain_last = torch.full_like(pair_first, -1.)
        fed_food = torch.zeros_like(food)
        fed_light = torch.zeros_like(food)
        fed_fat = torch.zeros_like(fat)
        fed_last = torch.full_like(pair_first, -1.)
        for row, example in enumerate(examples):
            for index, animal in enumerate(example["animals"]):
                food[row, index] = animal["food"]
                sleeping[row, index] = animal["sleeping"]
                if animal["traits"]:
                    traits[row, index, 0] = animal["traits"][0]
                    fat[row, index, 0] = animal["stored"][0]
            for index, pair in enumerate(example["pairs"]):
                pair_first[row, index], pair_second[row, index] = pair[:2]
                pair_trait[row, index], pair_last[row, index] = pair[2:]
                pair_mask[row, index] = True
            for index, event in enumerate(example["events"]):
                events[row, index], event_supply[row, index] = event
                event_mask[row, index] = True
            for event_index, pair_index in example["options"]:
                expected[row, event_index, pair_index] = True
            for index, animal in enumerate(example["afterAnimals"]):
                expected_food[row, index] = animal[0]
                expected_light[row, index] = animal[1]
                expected_fat[row, index, 0] = animal[2]
            for index, last in enumerate(example["afterPairs"]):
                expected_last[row, index] = last
            for index, event in enumerate(example["afterEvents"]):
                expected_events[row, index], expected_event_supply[row, index] = event
                expected_event_mask[row, index] = True
            self.assertEqual(example["chainEvents"], 0)
            for index, animal in enumerate(example["chainAnimals"]):
                chain_food[row, index], chain_light[row, index] = animal[:2]
                chain_fat[row, index, 0] = animal[2]
            for index, last in enumerate(example["chainPairs"]):
                chain_last[row, index] = last
            for index, animal in enumerate(example["feedAnimals"]):
                fed_food[row, index], fed_light[row, index] = animal[:2]
                fed_fat[row, index, 0] = animal[2]
            for index, last in enumerate(example["feedPairs"]):
                fed_last[row, index] = last
        arguments = (food, sleeping, torch.ones_like(sleeping),
                     torch.tensor([[0., 1., 2., 3.]]).expand(batch, -1), traits, fat,
                     pair_first, pair_second, pair_trait, pair_mask, pair_last,
                     events, event_mask, event_supply,
                     torch.tensor([e["supply"] for e in examples], dtype=torch.float32),
                     torch.full((batch,), 5.),
                     torch.tensor([e["active"] for e in examples], dtype=torch.float32))
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count()) if
                       torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for device in devices:
            gpu = tuple(value.to(device) for value in arguments)
            actual, partners = pair_options(*gpu, player_count=4)
            mismatch = (actual.cpu() != expected).nonzero()
            if mismatch.numel():
                row = int(mismatch[0, 0])
                self.fail(f"{device}: row {row}: {examples[row]}, "
                          f"actual={actual[row].cpu().nonzero().tolist()}")
            resolved = resolve_first_pair(
                gpu[0], torch.zeros_like(gpu[0]), gpu[1], gpu[2], gpu[4], gpu[5],
                *gpu[6:14], gpu[14], gpu[15], actual, partners)
            resolution_expected = (expected_food, expected_light, expected_fat, expected_last,
                                   expected_events, expected_event_mask, expected_event_supply,
                                   torch.tensor([e["afterSupply"] for e in examples], dtype=torch.float32),
                                   torch.tensor([e["resolved"] for e in examples]),
                                   torch.zeros(batch, dtype=torch.bool))
            for got, want in zip(resolved, resolution_expected):
                torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
            chained = process_pair_effects(gpu[0], torch.zeros_like(gpu[0]), *gpu[1:],
                                           player_count=4)
            chain_expected = (chain_food, chain_light, chain_fat, chain_last,
                              torch.full_like(events, -1), torch.zeros_like(event_mask),
                              torch.zeros_like(event_supply),
                              torch.tensor([e["chainSupply"] for e in examples], dtype=torch.float32),
                              torch.zeros(batch, dtype=torch.bool))
            for got, want in zip(chained, chain_expected):
                torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
            feed = feed_and_resolve(
                gpu[0], torch.zeros_like(gpu[0]), *gpu[1:11],
                torch.tensor([e["feedTarget"] for e in examples], dtype=torch.float32, device=device),
                gpu[16], gpu[14],
                torch.tensor([e["feedDone"] for e in examples], dtype=torch.bool, device=device),
                torch.tensor([e["feedChanged"] for e in examples], dtype=torch.bool, device=device),
                gpu[15], torch.ones(batch, dtype=torch.bool, device=device), player_count=4)
            feed_expected = (fed_food, fed_light, fed_fat, fed_last,
                             torch.tensor([e["feedSupply"] for e in examples], dtype=torch.float32),
                             torch.tensor([e["feedDoneAfter"] for e in examples]),
                             torch.tensor([e["feedChangedAfter"] for e in examples]),
                             torch.tensor([e["feedSupply"] < e["supply"] for e in examples]),
                             torch.zeros(batch, dtype=torch.bool))
            for got, want in zip(feed, feed_expected):
                torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
            row = next(i for i, example in enumerate(examples)
                       if len(example["events"]) == 5 and example["options"])
            full = tuple(value[row:row + 1] for value in gpu)
            overflow_options = actual[row:row + 1, :5]
            overflow_partners = partners[row:row + 1, :5]
            overflow = resolve_first_pair(
                full[0], torch.zeros_like(full[0]), full[1], full[2], full[4], full[5],
                *full[6:11], full[11][:, :5], full[12][:, :5], full[13][:, :5],
                full[14], full[15], overflow_options, overflow_partners)
            unchanged = (full[0], torch.zeros_like(full[0]), full[5], full[10],
                         full[11][:, :5], full[12][:, :5], full[13][:, :5], full[14])
            for got, want in zip(overflow[:8], unchanged):
                torch.testing.assert_close(got.cpu(), want.cpu(), rtol=0, atol=0)
            self.assertFalse(bool(overflow[8].cpu().item()))
            self.assertTrue(bool(overflow[9].cpu().item()))
            failed_chain = process_pair_effects(
                full[0], torch.zeros_like(full[0]), *full[1:11],
                full[11][:, :5], full[12][:, :5], full[13][:, :5],
                *full[14:], player_count=4)
            for got, want in zip(failed_chain[:8], unchanged):
                torch.testing.assert_close(got.cpu(), want.cpu(), rtol=0, atol=0)
            self.assertTrue(bool(failed_chain[8].cpu().item()))


if __name__ == "__main__":
    unittest.main()
