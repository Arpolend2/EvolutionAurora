import json
import os
import random
import subprocess
import unittest

import torch

from gpu_deck_rules import create_deck, deal_after_round, deal_initial


@unittest.skipUnless(os.environ.get("EVOLUTION_ROUND_ORACLE"), "round oracle not configured")
class GpuDeckRulesTests(unittest.TestCase):
    def test_create_and_initial_deal_match_cpp_catalog(self):
        executable = os.environ["EVOLUTION_ROUND_ORACLE"]
        output = subprocess.run([executable, "--catalog"], check=True, capture_output=True, text=True)
        examples = [json.loads(line) for line in output.stdout.splitlines()]
        self.assertEqual(len(examples), 3)
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count()) if
                       torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for example in examples:
            players = example["players"]
            expected = torch.zeros(len(example["cards"]) + 1, 2)
            for card, primary, secondary in example["cards"]:
                expected[card] = torch.tensor([primary, secondary])
            for device in devices:
                deck, catalog = create_deck(players, 16, device)
                torch.testing.assert_close(catalog.cpu(), expected, rtol=0, atol=0)
                for row in deck.cpu():
                    self.assertEqual(sorted(row.tolist()), list(range(1, len(expected))))
                hands, remaining = deal_initial(deck, players)
                expected_hands = deck.cpu()[:, -players * 6:].flip(dims=(1,)).reshape(16, players, 6)
                torch.testing.assert_close(hands.cpu(), expected_hands, rtol=0, atol=0)
                self.assertEqual(remaining.cpu().tolist(), [deck.shape[1] - players * 6] * 16)

    def test_dealing_matches_cpp_engine(self):
        executable = os.environ["EVOLUTION_ROUND_ORACLE"]
        output = subprocess.run([executable, "--deal"], check=True, capture_output=True, text=True)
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
        for player_count in (2, 3, 4):
            batch = [entry for entry in examples if len(entry["hands"]) == player_count]
            n = len(batch)
            capacity = max(1, max(len(hand) for entry in batch for hand in entry["result_hands"]))
            deck_size = max(1, max(len(entry["deck"]) for entry in batch))
            deck = torch.zeros(n, deck_size)
            deck_count = torch.zeros(n)
            hands = torch.zeros(n, player_count, capacity)
            hand_mask = torch.zeros(n, player_count, capacity, dtype=torch.bool)
            survivors = torch.zeros(n, player_count)
            first = torch.zeros(n)
            expected_hands = torch.zeros_like(hands)
            expected_masks = torch.zeros_like(hand_mask)
            expected_counts = torch.zeros(n)
            for row, entry in enumerate(batch):
                deck_count[row] = len(entry["deck"])
                if entry["deck"]:
                    deck[row, :len(entry["deck"])] = torch.tensor(entry["deck"])
                first[row] = entry["first"]
                survivors[row] = torch.tensor(entry["survivors"])
                expected_counts[row] = entry["remaining"]
                for player in range(player_count):
                    for index, card in enumerate(entry["hands"][player]):
                        hands[row, player, index] = card
                        hand_mask[row, player, index] = True
                    for index, card in enumerate(entry["result_hands"][player]):
                        expected_hands[row, player, index] = card
                        expected_masks[row, player, index] = True
            inputs = (deck, deck_count, hands, hand_mask, survivors, first)
            for device in devices:
                actual = deal_after_round(*(value.to(device) for value in inputs))
                for got, want in zip(actual, (expected_hands, expected_masks, expected_counts,
                                              torch.zeros(n, dtype=torch.bool))):
                    torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)

    def test_hand_capacity_overflow_is_reported(self):
        deck = torch.tensor([[10.0]])
        hands = torch.tensor([[[2.0], [3.0]]])
        mask = torch.ones_like(hands, dtype=torch.bool)
        result = deal_after_round(deck, torch.tensor([1.0]), hands, mask,
                                  torch.tensor([[1.0, 0.0]]), torch.tensor([0.0]))
        self.assertTrue(result[3].item())
        self.assertEqual(result[2].item(), 1)
        torch.testing.assert_close(result[0], hands)

    def test_dealing_with_full_hands_matches_round_robin(self):
        rng = random.Random(1837)
        devices = ["cpu"]
        name = os.environ.get("EVOLUTION_TEST_DIRECTML_NAME")
        if name:
            import torch_directml
            matches = [i for i in range(torch_directml.device_count())
                       if torch_directml.device_name(i).strip("\0") == name]
            self.assertEqual(len(matches), 1)
            devices.append(torch_directml.device(matches[0]))
        for players in (2, 3, 4):
            for capacity in range(1, 7):
                examples = []
                for _ in range(40):
                    count = [rng.randrange(capacity + 1) for _ in range(players)]
                    survivors = [rng.randrange(capacity + 1) for _ in range(players)]
                    first = rng.randrange(players)
                    deck_count = rng.randrange(9)
                    requested = [6 if survivors[p] == 0 and count[p] == 0
                                 else survivors[p] + 1 for p in range(players)]
                    remaining = deck_count
                    hands = [[100 * (p + 1) + i for i in range(count[p])]
                             for p in range(players)]
                    expected = [hand.copy() for hand in hands]
                    overflow = False
                    for _ in range(capacity + 1):
                        for offset in range(players):
                            player = (first + offset) % players
                            if requested[player] and remaining:
                                if len(expected[player]) == capacity:
                                    overflow = True
                                else:
                                    expected[player].append(remaining)
                                    remaining -= 1
                                    requested[player] -= 1
                    examples.append((hands, survivors, first, deck_count,
                                     expected, remaining, overflow))
                batch = len(examples)
                deck = torch.arange(1., 9.).expand(batch, -1)
                counts = torch.tensor([e[3] for e in examples], dtype=torch.float32)
                hands = torch.zeros(batch, players, capacity)
                mask = torch.zeros_like(hands, dtype=torch.bool)
                for row, (original, _, _, _, _, _, _) in enumerate(examples):
                    for player, cards in enumerate(original):
                        hands[row, player, :len(cards)] = torch.tensor(cards, dtype=torch.float32)
                        mask[row, player, :len(cards)] = True
                survivors = torch.tensor([e[1] for e in examples], dtype=torch.float32)
                first = torch.tensor([e[2] for e in examples], dtype=torch.float32)
                for device in devices:
                    result = deal_after_round(*(value.to(device) for value in
                                                (deck, counts, hands, mask, survivors, first)))
                    actual, actual_mask, remaining, overflow = (value.cpu() for value in result)
                    for row, (_, _, _, _, expected, count, had_overflow) in enumerate(examples):
                        self.assertEqual([actual[row, p][actual_mask[row, p]].tolist()
                                          for p in range(players)], expected)
                        self.assertEqual(remaining[row].item(), count)
                        self.assertEqual(overflow[row].item(), had_overflow)


if __name__ == "__main__":
    unittest.main()
