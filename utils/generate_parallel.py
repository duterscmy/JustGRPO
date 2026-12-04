"""Confidence-threshold parallel decoding for LLaDA (no KV cache).

The standard evaluation decoder (``utils.generate.generate``) reveals a fixed
number of tokens per step: one token per forward pass when ``steps ==
gen_length``.  Here the number is adaptive.  Blocks are still decoded left to
right, but inside a block every forward pass reveals

* all still-masked positions whose confidence (the probability of the
  predicted token) is at least ``threshold``, and
* always the single most confident masked position, so each pass makes
  progress.

A block therefore needs between 1 and ``block_length`` forward passes.  This
is the confidence-aware parallel decoding of Fast-dLLM (reference code:
NVlabs/Fast-dLLM, ``v1/llada/generate.py``), without its caches.

With ``threshold > 1`` nothing but the most confident position is revealed,
which is the standard decoder at one token per step.  The two then agree
token for token, except that confidences are compared in float64 here and in
the model's dtype there, so positions whose confidences are equal in bfloat16
can be revealed in a different order.
"""

import torch
import torch.nn.functional as F

from utils.generate import add_gumbel_noise


@torch.no_grad()
def generate_parallel(model, prompt, steps=None, gen_length=128, block_length=128, temperature=0.,
                      threshold=0.9, mask_id=126336, return_stats=False):
    '''
    Args:
        model: Mask predictor.
        prompt: A tensor of shape (B, L); all rows must be identical.
        steps: Ignored (accepted so the call matches utils.generate.generate).
        gen_length: Generated answer length.
        block_length: Block length; gen_length must be a multiple of it.
        temperature: Categorical distribution sampling temperature (0 = greedy).
        threshold: Reveal every masked position of the current block whose
            confidence is >= threshold (plus the most confident one).
        mask_id: The token id of [MASK] is 126336.
        return_stats: Also return {"nfe": forward passes, "nfe_per_block": [...]}.
    '''
    assert prompt.shape[0] == 1 or (prompt[0] == prompt).all(), \
        "generate_parallel() requires all prompts in the batch to be identical."
    assert gen_length % block_length == 0

    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(prompt.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    nfe_per_block = []
    for num_block in range(gen_length // block_length):
        start = prompt.shape[1] + num_block * block_length
        end = start + block_length
        passes = 0
        while True:
            masked = (x[:, start:end] == mask_id)  # b, block
            if not masked.any():
                break

            logits = model(x).logits[:, start:end]
            passes += 1

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)  # b, block

            p = F.softmax(logits.to(torch.float64), dim=-1)
            confidence = torch.squeeze(torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
            confidence = torch.where(masked, confidence, torch.full_like(confidence, -float("inf")))

            transfer = masked & (confidence >= threshold)
            most_confident = torch.argmax(confidence, dim=1, keepdim=True)
            transfer = transfer | torch.zeros_like(transfer).scatter_(1, most_confident, True)
            # A row whose block is already complete has nothing to reveal.
            transfer = transfer & masked

            x[:, start:end] = torch.where(transfer, x0, x[:, start:end])
        nfe_per_block.append(passes)

    if return_stats:
        return x, {"nfe": sum(nfe_per_block), "nfe_per_block": nfe_per_block}
    return x
