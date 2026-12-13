import json
import os
import random
import subprocess
import unittest
from collections import Counter
from pathlib import Path

from simulator_process import simulator_launch


FEATURES = 237


class SimulatorTests(unittest.TestCase):
    def run_games(self, baseline, count, validate=False, invalid=False, players=2):
        location = Path(os.environ.get("EVOLUTION_SIMULATOR_EXE") or
                        os.environ["EVOLUTION_SIMULATOR_DIR"]).resolve()
        flags = ("EVOLUTION_VALIDATE_ACTIONS", "EVOLUTION_DEVELOPMENT_TEACHER",
                 "EVOLUTION_ROUND_RESULTS", "EVOLUTION_TEST_INFORMATION") if validate else ()
        command, env = simulator_launch(location, baseline, count, players, flags)
        process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1, env=env,
        )
        rng = random.Random(1729)
        phases = Counter()
        kinds = Counter()
        completed = 0
        rounds = 0
        last_round_winners = None
        try:
            for line in process.stdout:
                message = json.loads(line)
                if message["type"] == "decision":
                    self.assertIn(message["player"], range(players))
                    if players > 2:
                        self.assertEqual(message["player"], baseline)
                    elif baseline >= 0:
                        self.assertNotEqual(message["player"], baseline)
                    self.assertIn(message["phase"], ("development", "feeding", "defense"))
                    options = message["actions"]
                    self.assertTrue(options)
                    if validate and message["phase"] == "development":
                        self.assertIn(message["teacher"], range(len(options)))
                    for option in options:
                        self.assertEqual(len(option["features"]), FEATURES)
                        self.assertTrue(all(isinstance(x, (int, float)) for x in option["features"]))
                        self.assertIn(option["kind_id"], range(14))
                        self.assertIn(option["trait_id"], range(21))
                        self.assertGreaterEqual(option["card_index"], -1)
                        self.assertGreaterEqual(option["first_animal"], -1)
                        self.assertGreaterEqual(option["second_animal"], -1)
                    observation = message["observation"]
                    self.assertEqual(len(observation["global"]), 7)
                    self.assertEqual(observation["phase"], message["phase"])
                    self.assertEqual(len(observation["players"]), players)
                    self.assertEqual(len(observation["players"][0]["features"]), 5)
                    self.assertTrue(all(len(animal["features"]) == 12
                                        for animal in observation["animals"]))
                    self.assertTrue(all(
                        0 <= edge[0] < len(observation["animals"]) and
                        0 <= edge[1] < len(observation["animals"]) and 1 <= edge[2] <= 20
                        for edge in observation["pairs"]
                    ))
                    phases[message["phase"]] += 1
                    weights = [0.05 if option["kind"] in ("development_pass", "feeding_pass")
                               else 1.0 for option in options]
                    choice = -1 if invalid else rng.choices(range(len(options)), weights)[0]
                    kinds[options[choice]["kind"]] += 1
                    process.stdin.write(f"{choice}\n")
                    process.stdin.flush()
                elif message["type"] == "round_result":
                    self.assertTrue(validate)
                    rounds += 1
                    self.assertEqual(message["round"], rounds)
                    self.assertEqual(len(message["scores"]), players)
                    self.assertTrue(all(isinstance(score, int) and score >= 0
                                        for score in message["scores"]))
                    self.assertEqual(len(message["winners"]), players)
                    self.assertTrue(all(isinstance(w, bool) for w in message["winners"]))
                    self.assertTrue(any(message["winners"]))
                    last_round_winners = message["winners"]
                elif message["type"] == "result":
                    self.assertEqual(len(message["winners"]), players)
                    self.assertTrue(any(message["winners"]))
                    if validate:
                        self.assertGreater(rounds, 0)
                        self.assertEqual(last_round_winners, message["winners"])
                        rounds = 0
                    completed += 1
                else:
                    self.fail(f"unexpected message: {message}")
            status = process.wait()
            if invalid:
                self.assertNotEqual(status, 0)
                self.assertEqual(completed, 0)
            else:
                self.assertEqual(status, 0)
                self.assertEqual(completed, count)
                self.assertGreater(phases["development"], 0)
                self.assertGreater(phases["feeding"], 0)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()
            process.stdin.close()
            process.stdout.close()
        return phases, kinds

    def test_self_play_and_candidate_validation(self):
        phases, kinds = self.run_games(-1, 8, validate=True)
        print(f"self-play coverage: phases={dict(phases)}, actions={dict(kinds)}")

    def test_baseline_both_seats(self):
        for baseline in (0, 1):
            with self.subTest(baseline=baseline):
                self.run_games(baseline, 4)

    def test_three_and_four_player_games(self):
        for players in (3, 4):
            for policy_seat in range(players):
                with self.subTest(players=players, policy_seat=policy_seat):
                    self.run_games(policy_seat, 2, validate=True, players=players)

    def test_invalid_action_is_rejected(self):
        self.run_games(-1, 1, invalid=True)


if __name__ == "__main__":
    unittest.main()
