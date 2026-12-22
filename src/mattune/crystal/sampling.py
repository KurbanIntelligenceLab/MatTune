from __future__ import annotations

import numpy as np
import torch

def pad_batch(seqs: list[list[int]], pad: int) -> np.ndarray:
    L = max(len(s) for s in seqs)
    a = np.full((len(seqs), L), pad, dtype=np.int64)
    for i, s in enumerate(seqs):
        a[i, :len(s)] = s
    return a


@torch.no_grad()
def sample(model, V, gm, cfg, device, n, *, max_len: int, rng) -> tuple[list[list[int]], dict]:
    model.eval()
    gen_seed = int(rng.integers(0, 2 ** 63 - 1))
    torch.manual_seed(gen_seed)
    ids = torch.full((n, 1), V.index["<BOS>"], dtype=torch.long, device=device)
    done = torch.zeros(n, dtype=torch.bool, device=device)
    eos = V.index["<EOS>"]
    for _ in range(max_len - 1):
        logits = model(ids)[:, -1, :]
        padded = np.pad(ids.cpu().numpy(), ((0, 0), (0, 1)))
        mask = torch.from_numpy(gm.masks_for(padded)[:, -1, :]).to(device)
        mask[done] = False
        mask[done, eos] = True
        q = torch.softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)
        if not torch.isfinite(q).all():
            raise FloatingPointError("Non-finite token probabilities")
        nxt = torch.multinomial(q, 1).squeeze(-1)
        nxt = torch.where(done, torch.full_like(nxt, eos), nxt)
        ids = torch.cat([ids, nxt.unsqueeze(-1)], dim=1)
        done = done | (nxt == eos)
        if bool(done.all()):
            break

    return ids.cpu().tolist(), {"degenerate_row_rate": 0.0}
