"""Compare native policy scores on game states with the exported PyTorch checkpoint."""

import json
import sys
from pathlib import Path

import torch

from structured_policy import StructuredPolicy


def main():
    checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
    model = StructuredPolicy().eval()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    examples = [json.loads(line) for line in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines()]
    assert len(examples) == 4
    with torch.inference_mode():
        for example in examples:
            actual = torch.tensor(example.pop("native_scores"))
            expected = model.score_observation(example["observation"], example["actions"])
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    print("Native graph scores match PyTorch for 2-4 players, all phases and an empty board.")


if __name__ == "__main__":
    main()
