"""CPU checks for utils.generate_parallel with a tiny random mask predictor.

Run from the repository root:  python tests/test_generate_parallel.py
(also collected by pytest).  No GPU and no model weights are needed.
"""

import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.generate import generate  # noqa: E402
from utils.generate_parallel import generate_parallel  # noqa: E402

VOCAB = 40
MASK_ID = VOCAB  # one extra embedding row; never predicted


class TinyMaskPredictor(torch.nn.Module):
    """Logits depend on the whole sequence, so they change as masks are revealed."""

    def __init__(self, seed, sharpness, max_len=128, width=32):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.token = torch.nn.Parameter(torch.randn(VOCAB + 1, width, generator=generator))
        self.position = torch.nn.Parameter(torch.randn(max_len, width, generator=generator))
        self.out = torch.nn.Parameter(torch.randn(width, VOCAB, generator=generator))
        self.sharpness = sharpness
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        hidden = self.token[x] + self.position[: x.shape[1]]
        hidden = torch.tanh(hidden + hidden.mean(dim=1, keepdim=True))
        return SimpleNamespace(logits=hidden @ self.out * self.sharpness)


def make_prompt(seed, length=7, batch=1):
    generator = torch.Generator().manual_seed(1000 + seed)
    return torch.randint(0, VOCAB, (1, length), generator=generator).repeat(batch, 1)


def test_threshold_above_one_is_the_standard_decoder():
    for seed in range(8):
        for sharpness in (0.3, 1.0, 3.0):
            model = TinyMaskPredictor(seed, sharpness)
            prompt = make_prompt(seed)
            expected = generate(model, prompt, steps=32, gen_length=32, block_length=8,
                                temperature=0., mask_id=MASK_ID)
            got, stats = generate_parallel(model, prompt, gen_length=32, block_length=8, temperature=0.,
                                           threshold=1.5, mask_id=MASK_ID, return_stats=True)
            assert torch.equal(expected, got), (seed, sharpness)
            assert stats["nfe"] == 32 and stats["nfe_per_block"] == [8, 8, 8, 8]


def test_threshold_zero_takes_one_pass_per_block():
    model = TinyMaskPredictor(0, 1.0)
    prompt = make_prompt(0)
    out, stats = generate_parallel(model, prompt, gen_length=32, block_length=8, temperature=0.,
                                   threshold=0.0, mask_id=MASK_ID, return_stats=True)
    assert stats["nfe"] == 4 and stats["nfe_per_block"] == [1, 1, 1, 1]
    assert not (out == MASK_ID).any()
    assert torch.equal(out[:, : prompt.shape[1]], prompt)


def test_intermediate_threshold():
    seen_partial = False
    for threshold in (0.0, 0.3, 0.6, 0.9, 1.5):
        total = 0
        for seed in range(8):
            model = TinyMaskPredictor(seed, 3.0)
            prompt = make_prompt(seed)
            out, stats = generate_parallel(model, prompt, gen_length=32, block_length=8, temperature=0.,
                                           threshold=threshold, mask_id=MASK_ID, return_stats=True)
            assert not (out == MASK_ID).any()
            assert (out < VOCAB).all()
            assert torch.equal(out[:, : prompt.shape[1]], prompt)
            assert stats["nfe"] == model.calls
            assert all(1 <= n <= 8 for n in stats["nfe_per_block"])
            total += stats["nfe"]
        if threshold == 0.0:
            assert total == 4 * 8
        if threshold > 1.0:
            assert total == 32 * 8
        print(f"    threshold {threshold}: {total / 8:.1f} forward passes per sequence of 32 tokens")
        if 4 * 8 < total < 32 * 8:
            seen_partial = True
    assert seen_partial, "no threshold gave a pass count strictly between the two extremes"


def test_each_pass_reveals_the_most_confident_position_and_all_above_threshold():
    threshold = 0.6
    model = TinyMaskPredictor(3, 3.0)
    prompt = make_prompt(3)
    start, end = prompt.shape[1], prompt.shape[1] + 8
    x = torch.full((1, prompt.shape[1] + 8), MASK_ID, dtype=torch.long)
    x[:, : prompt.shape[1]] = prompt
    # Replay the first block by hand.
    while (x[:, start:end] == MASK_ID).any():
        logits = model(x).logits[:, start:end]
        probabilities = torch.softmax(logits.double(), dim=-1)
        confidence, token = probabilities.max(dim=-1)
        masked = x[:, start:end] == MASK_ID
        confidence = torch.where(masked, confidence, torch.full_like(confidence, -1.0))
        reveal = masked & (confidence >= threshold)
        reveal[0, confidence[0].argmax()] = True
        x[:, start:end] = torch.where(reveal, token, x[:, start:end])
    out = generate_parallel(TinyMaskPredictor(3, 3.0), prompt, gen_length=8, block_length=8, temperature=0.,
                            threshold=threshold, mask_id=MASK_ID)
    assert torch.equal(out, x)


def test_identical_rows_in_a_batch_decode_identically():
    model = TinyMaskPredictor(5, 3.0)
    single = generate_parallel(model, make_prompt(5), gen_length=16, block_length=8, temperature=0.,
                               threshold=0.6, mask_id=MASK_ID)
    batch = generate_parallel(model, make_prompt(5, batch=3), gen_length=16, block_length=8, temperature=0.,
                              threshold=0.6, mask_id=MASK_ID)
    assert torch.equal(batch, single.repeat(3, 1))


def test_sampling_temperature_fills_every_mask():
    torch.manual_seed(0)
    model = TinyMaskPredictor(6, 1.0)
    out, stats = generate_parallel(model, make_prompt(6, batch=2), gen_length=16, block_length=8, temperature=0.6,
                                   threshold=0.9, mask_id=MASK_ID, return_stats=True)
    assert not (out == MASK_ID).any() and (out < VOCAB).all()
    assert all(1 <= n <= 8 for n in stats["nfe_per_block"])


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed")
