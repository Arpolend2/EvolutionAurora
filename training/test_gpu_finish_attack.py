import json
import os
import subprocess
import unittest

import torch

from gpu_finish_attack import finish_eaten, finish_tail


@unittest.skipUnless(os.environ.get("EVOLUTION_DEFENSE_ORACLE"), "defense oracle not configured")
class GpuFinishAttackTests(unittest.TestCase):
    def test_eaten_attack_matches_cpp(self):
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
            n, capacity, pair_capacity, discard_capacity = len(batch_data), 3, players * 2, 12
            shape = (n, players, capacity)
            z = lambda: torch.zeros(shape)
            state = {
                "animal_mask": torch.zeros(shape, dtype=torch.bool), "animal_cards": z(),
                "food": z(), "light_food": z(), "sleeping": torch.zeros(shape, dtype=torch.bool),
                "poisoned": torch.zeros(shape, dtype=torch.bool),
                "predator_used": torch.zeros(shape, dtype=torch.bool),
                "trait_ids": torch.zeros(*shape, 5), "trait_cards": torch.zeros(*shape, 5),
                "fat_stored": torch.zeros(*shape, 5, dtype=torch.bool),
                "trait_last_round": torch.zeros(*shape, 5), "trait_last_turn": torch.zeros(*shape, 5),
                "pair_first": torch.zeros(n, pair_capacity), "pair_second": torch.zeros(n, pair_capacity),
                "pair_cards": torch.zeros(n, pair_capacity), "pair_trait": torch.zeros(n, pair_capacity),
                "pair_last_turn": torch.zeros(n, pair_capacity),
                "pair_mask": torch.zeros(n, pair_capacity, dtype=torch.bool),
                "discard": torch.zeros(n, players, discard_capacity),
                "discard_mask": torch.zeros(n, players, discard_capacity, dtype=torch.bool),
                "food_supply": torch.zeros(n), "feeding_turn": torch.full((n,), 4.),
                "action_done": torch.zeros(n, dtype=torch.bool),
                "turn_changed": torch.zeros(n, dtype=torch.bool),
                "defense_attacker": torch.zeros(n), "defense_target": torch.zeros(n),
            }
            expected = {key: torch.zeros_like(value) for key, value in state.items()}
            for row, example in enumerate(batch_data):
                counts, new_counts = [0] * players, [0] * players
                old_indices, new_indices, original_animals = {}, {}, {}
                for animal in example["animals"]:
                    owner, slot = animal["owner"], counts[animal["owner"]]
                    counts[owner] += 1
                    old_indices[animal["id"]] = owner * capacity + slot
                    original_animals[animal["id"]] = animal
                    state["animal_mask"][row, owner, slot] = True
                    state["animal_cards"][row, owner, slot] = animal["card"]
                    state["food"][row, owner, slot] = animal["food"]
                    state["poisoned"][row, owner, slot] = animal["poisoned"]
                    count_traits = len(animal["traits"])
                    state["trait_ids"][row, owner, slot, :count_traits] = torch.tensor(animal["traits"])
                    state["trait_cards"][row, owner, slot, :count_traits] = torch.tensor(animal["traitCards"])
                    state["fat_stored"][row, owner, slot, :count_traits] = torch.tensor(animal["stored"])
                    state["trait_last_round"][row, owner, slot, :count_traits] = -2
                    state["trait_last_turn"][row, owner, slot, :count_traits] = -1
                for owner, animal_id, card, poison, food, light, stored in example["afterAnimals"]:
                    slot = new_counts[owner]
                    new_counts[owner] += 1
                    new_indices[animal_id] = owner * capacity + slot
                    expected["animal_mask"][row, owner, slot] = True
                    expected["animal_cards"][row, owner, slot] = card
                    expected["poisoned"][row, owner, slot] = poison
                    expected["food"][row, owner, slot] = food
                    expected["light_food"][row, owner, slot] = light
                    animal = original_animals[animal_id]
                    count_traits = len(animal["traits"])
                    expected["trait_ids"][row, owner, slot, :count_traits] = torch.tensor(animal["traits"])
                    expected["trait_cards"][row, owner, slot, :count_traits] = torch.tensor(animal["traitCards"])
                    expected["fat_stored"][row, owner, slot, :count_traits] = torch.tensor(stored)
                    expected["trait_last_round"][row, owner, slot, :count_traits] = -2
                    expected["trait_last_turn"][row, owner, slot, :count_traits] = -1
                for index, (first, second, card, last, trait) in enumerate(example["pairs"]):
                    state["pair_first"][row, index] = old_indices[first]
                    state["pair_second"][row, index] = old_indices[second]
                    state["pair_cards"][row, index] = card
                    state["pair_trait"][row, index] = trait
                    state["pair_last_turn"][row, index] = last
                    state["pair_mask"][row, index] = True
                for index, (first, second, card, last, trait) in enumerate(example["afterPairs"]):
                    expected["pair_first"][row, index] = new_indices[first]
                    expected["pair_second"][row, index] = new_indices[second]
                    expected["pair_cards"][row, index] = card
                    expected["pair_last_turn"][row, index] = last
                    expected["pair_trait"][row, index] = trait
                    expected["pair_mask"][row, index] = True
                for owner, values in enumerate(example["discards"]):
                    expected["discard"][row, owner, :len(values)] = torch.tensor(values)
                    expected["discard_mask"][row, owner, :len(values)] = True
                state["defense_attacker"][row] = old_indices[example["attacker"]]
                state["defense_target"][row] = old_indices[example["target"]]
                state["food_supply"][row] = example["supply"]
                state["action_done"][row] = example["done"]
                state["turn_changed"][row] = example["changed"]
                expected["food_supply"][row] = example["afterSupply"]
                expected["action_done"][row] = example["afterDone"]
                expected["turn_changed"][row] = example["afterChanged"]
                self.assertEqual(example["afterEvents"], 0)
            expected_tail = {key: value.clone() for key, value in state.items()}
            tail_allowed = torch.tensor([e["tail"]["available"] for e in batch_data], dtype=torch.bool)
            choice_kind = torch.tensor([e["tail"].get("kind", 0) for e in batch_data], dtype=torch.float32)
            choice_index = torch.tensor([e["tail"].get("slot", 0) for e in batch_data], dtype=torch.float32)
            for row, example in enumerate(batch_data):
                tail = example["tail"]
                if not tail["available"]:
                    continue
                counts, indices, traits_by_card = [0] * players, {}, {}
                for animal in example["animals"]:
                    owner, slot = animal["owner"], counts[animal["owner"]]
                    counts[owner] += 1
                    indices[animal["id"]] = owner * capacity + slot
                    for card, trait in zip(animal["traitCards"], animal["traits"]):
                        traits_by_card[card] = trait
                for key in ("trait_ids", "trait_cards", "fat_stored",
                            "trait_last_round", "trait_last_turn"):
                    expected_tail[key][row].zero_()
                for animal in tail["animals"]:
                    flat = indices[animal["id"]]
                    owner, slot = flat // capacity, flat % capacity
                    expected_tail["food"][row, owner, slot] = animal["food"]
                    expected_tail["light_food"][row, owner, slot] = animal["light"]
                    for pos, card in enumerate(animal["traitCards"]):
                        expected_tail["trait_ids"][row, owner, slot, pos] = traits_by_card[card]
                        expected_tail["trait_cards"][row, owner, slot, pos] = card
                        expected_tail["fat_stored"][row, owner, slot, pos] = animal["stored"][pos]
                        expected_tail["trait_last_round"][row, owner, slot, pos] = -2
                        expected_tail["trait_last_turn"][row, owner, slot, pos] = -1
                pair_by_card = {card: (first, second, trait) for first, second, card, _, trait
                                in example["pairs"]}
                for key in ("pair_first", "pair_second", "pair_cards", "pair_trait",
                            "pair_last_turn", "pair_mask"):
                    expected_tail[key][row].zero_()
                for pos, (card, last) in enumerate(tail["pairs"]):
                    first, second, trait = pair_by_card[card]
                    expected_tail["pair_first"][row, pos] = indices[first]
                    expected_tail["pair_second"][row, pos] = indices[second]
                    expected_tail["pair_cards"][row, pos] = card
                    expected_tail["pair_trait"][row, pos] = trait
                    expected_tail["pair_last_turn"][row, pos] = last
                    expected_tail["pair_mask"][row, pos] = True
                for owner, values in enumerate(tail["discards"]):
                    expected_tail["discard"][row, owner, :len(values)] = torch.tensor(values)
                    expected_tail["discard_mask"][row, owner, :len(values)] = True
                expected_tail["food_supply"][row] = tail["supply"]
                expected_tail["action_done"][row] = tail["done"]
                expected_tail["turn_changed"][row] = tail["changed"]
                expected_tail["defense_attacker"][row] = -1
                expected_tail["defense_target"][row] = -1
            for device in devices:
                gpu = {key: value.to(device) for key, value in state.items()}
                actual, success, error = finish_eaten(gpu, torch.ones(n, dtype=torch.bool, device=device))
                for key in ("animal_mask", "animal_cards", "food", "light_food", "poisoned",
                            "trait_ids", "trait_cards", "fat_stored", "trait_last_round", "trait_last_turn",
                            "pair_first", "pair_second", "pair_cards", "pair_trait", "pair_last_turn", "pair_mask",
                            "discard", "discard_mask", "food_supply", "action_done", "turn_changed"):
                    with self.subTest(players=players, device=str(device), field=key):
                        torch.testing.assert_close(actual[key].cpu(), expected[key], rtol=0, atol=0)
                self.assertTrue(bool(success.cpu().all()))
                self.assertFalse(bool(error.cpu().any()))
                self.assertTrue(bool((actual["defense_attacker"].cpu() == -1).all()))
                self.assertTrue(bool((actual["defense_target"].cpu() == -1).all()))
                row = next(i for i, example in enumerate(batch_data)
                           if sum(len(d) for d in example["discards"]) > 0)
                one = {key: value[row:row + 1] for key, value in gpu.items()}
                one["discard"] = torch.full((1, players, 1), 900000., device=device)
                one["discard_mask"] = torch.ones((1, players, 1), dtype=torch.bool, device=device)
                unchanged, applied, overflow = finish_eaten(
                    one, torch.ones(1, dtype=torch.bool, device=device))
                self.assertFalse(bool(applied.cpu().item()))
                self.assertTrue(bool(overflow.cpu().item()))
                for key in one:
                    torch.testing.assert_close(unchanged[key].cpu(), one[key].cpu(), rtol=0, atol=0)
                tail_state, tail_success, tail_error = finish_tail(
                    gpu, choice_kind.to(device), choice_index.to(device), tail_allowed.to(device))
                for key in expected_tail:
                    with self.subTest(players=players, device=str(device), tail_field=key):
                        torch.testing.assert_close(tail_state[key].cpu(), expected_tail[key], rtol=0, atol=0)
                torch.testing.assert_close(tail_success.cpu(), tail_allowed, rtol=0, atol=0)
                self.assertFalse(bool(tail_error.cpu().any()))


if __name__ == "__main__":
    unittest.main()
