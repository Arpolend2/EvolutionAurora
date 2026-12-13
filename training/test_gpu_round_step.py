import json
import os
import subprocess
import unittest

import torch

from gpu_round_step import finish_round_state


@unittest.skipUnless(os.environ.get("EVOLUTION_ROUND_ORACLE"), "round oracle not configured")
class GpuRoundStepTests(unittest.TestCase):
    def test_round_transition_matches_cpp(self):
        output = subprocess.run([os.environ["EVOLUTION_ROUND_ORACLE"], "--full-round"],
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
            n, animals, traits, pairs, hands, deck, discards = len(batch_data), 4, 6, 7, 24, 20, 64
            shape = (n, players, animals)
            state = {
                "animal_mask": torch.zeros(shape, dtype=torch.bool), "animal_cards": torch.zeros(shape),
                "food": torch.zeros(shape), "light_food": torch.zeros(shape),
                "sleeping": torch.zeros(shape, dtype=torch.bool), "poisoned": torch.zeros(shape, dtype=torch.bool),
                "predator_used": torch.zeros(shape, dtype=torch.bool),
                "trait_ids": torch.zeros(*shape, traits), "trait_cards": torch.zeros(*shape, traits),
                "fat_stored": torch.zeros(*shape, traits, dtype=torch.bool),
                "trait_last_round": torch.zeros(*shape, traits), "trait_last_turn": torch.zeros(*shape, traits),
                "pair_first": torch.zeros(n, pairs), "pair_second": torch.zeros(n, pairs),
                "pair_cards": torch.zeros(n, pairs), "pair_trait": torch.zeros(n, pairs),
                "pair_last_turn": torch.zeros(n, pairs), "pair_mask": torch.zeros(n, pairs, dtype=torch.bool),
                "discard": torch.zeros(n, players, discards),
                "discard_mask": torch.zeros(n, players, discards, dtype=torch.bool),
                "hands": torch.zeros(n, players, hands), "hand_traits": torch.zeros(n, players, hands, 2),
                "hand_mask": torch.zeros(n, players, hands, dtype=torch.bool),
                "deck": torch.zeros(n, deck), "deck_count": torch.zeros(n),
                "first_player": torch.zeros(n), "final_round": torch.zeros(n, dtype=torch.bool),
                "scores": torch.zeros(n, players), "passed": torch.ones(n, players, dtype=torch.bool),
                "game_finished": torch.zeros(n, dtype=torch.bool),
            }
            expected_hands = torch.zeros_like(state["hands"])
            expected_mask = torch.zeros_like(state["hand_mask"])
            expected_discard = torch.zeros_like(state["discard"])
            expected_discard_mask = torch.zeros_like(state["discard_mask"])
            expected_cards = torch.zeros_like(state["animal_cards"])
            expected_animal_mask = torch.zeros_like(state["animal_mask"])
            expected_score = torch.zeros_like(state["scores"])
            expected_deck = torch.zeros_like(state["deck_count"])
            expected_finished = torch.zeros_like(state["game_finished"])
            expected_winners = torch.zeros(n, players, dtype=torch.bool)
            max_id = 0
            for row, example in enumerate(batch_data):
                counts, flat_slots = [0] * players, []
                for animal in example["animals"]:
                    owner, slot = animal["owner"], counts[animal["owner"]]
                    counts[owner] += 1
                    flat_slots.append(owner * animals + slot)
                    state["animal_mask"][row, owner, slot] = True
                    state["animal_cards"][row, owner, slot] = animal["card"]
                    state["food"][row, owner, slot] = animal["food"]
                    state["sleeping"][row, owner, slot] = animal["sleeping"]
                    state["poisoned"][row, owner, slot] = animal["poisoned"]
                    count = len(animal["traits"])
                    state["trait_ids"][row, owner, slot, :count] = torch.tensor(animal["traits"])
                    state["trait_cards"][row, owner, slot, :count] = torch.tensor(animal["trait_cards"])
                for index, (first, second) in enumerate(example["pairs"]):
                    state["pair_first"][row, index] = flat_slots[first]
                    state["pair_second"][row, index] = flat_slots[second]
                    state["pair_cards"][row, index] = example["pair_cards"][index]
                    state["pair_mask"][row, index] = True
                for owner in range(players):
                    initial = example["initial_hands"][owner]
                    after = example["hands_after"][owner]
                    discarded = example["discarded_cards"][owner]
                    board = example["board_cards"][owner]
                    state["hands"][row, owner, :len(initial)] = torch.tensor(initial)
                    state["hand_mask"][row, owner, :len(initial)] = True
                    state["hand_traits"][row, owner, :len(initial), 0] = 2
                    expected_hands[row, owner, :len(after)] = torch.tensor(after)
                    expected_mask[row, owner, :len(after)] = True
                    expected_discard[row, owner, :len(discarded)] = torch.tensor(discarded)
                    expected_discard_mask[row, owner, :len(discarded)] = True
                    expected_cards[row, owner, :len(board)] = torch.tensor(board)
                    expected_animal_mask[row, owner, :len(board)] = True
                    expected_score[row, owner] = example["scores"][owner]
                    max_id = max([max_id] + initial + after)
                initial_deck = example["initial_deck"]
                state["deck"][row, :len(initial_deck)] = torch.tensor(initial_deck)
                state["deck_count"][row] = len(initial_deck)
                state["first_player"][row] = example["first_player"]
                state["final_round"][row] = example["final_round"]
                expected_deck[row] = example["deck_count_after"]
                expected_finished[row] = example["finished"]
                keys = [(example["scores"][p], len(example["discarded_cards"][p]))
                        for p in range(players)]
                best = max(keys)
                expected_winners[row] = torch.tensor([key == best for key in keys])
            catalog = torch.zeros(max_id + 1, 2)
            catalog[1:, 0] = 2
            for device in devices:
                gpu = {key: value.to(device) for key, value in state.items()}
                actual, winners, success, error = finish_round_state(
                    gpu, catalog.to(device), torch.ones(n, dtype=torch.bool, device=device))
                checks = ((actual["animal_cards"], expected_cards), (actual["animal_mask"], expected_animal_mask),
                          (actual["discard"], expected_discard), (actual["discard_mask"], expected_discard_mask),
                          (actual["hands"], expected_hands), (actual["hand_mask"], expected_mask),
                          (actual["scores"], expected_score), (actual["deck_count"], expected_deck),
                          (actual["game_finished"], expected_finished), (winners, expected_winners),
                          (actual["passed"], torch.zeros_like(state["passed"])))
                for got, want in checks:
                    torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
                torch.testing.assert_close(actual["hand_traits"][:, :, :, 0].cpu(),
                                           expected_mask.float() * 2, rtol=0, atol=0)
                self.assertTrue(bool(success.cpu().all()))
                self.assertFalse(bool(error.cpu().any()))


if __name__ == "__main__":
    unittest.main()
