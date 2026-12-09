"""GPU preflight: tokenization, sampling vs teacher-forcing consistency, and throughput.
Usage: python smoke_checks.py [modes...]   (default: belief action)"""
import json
import random
import sys
import time

import torch

import leduc as L
import opponents as O
from policy import LMPolicy


def main():
    out = {"gpu": torch.cuda.get_device_name()}
    modes = sys.argv[1:] or ["belief", "action"]
    for mode in modes:
        lm = LMPolicy(mode)
        rng = random.Random(0)
        keys = [rng.choice(L.KEYS) for _ in range(256)]
        profs = [rng.choice([O.X, O.Y, "rock"]) for _ in keys]
        out[f"{mode}_prompt_tokens"] = sum(len(lm.prompt_ids(k, p)) for k, p in zip(keys, profs)) / len(keys)
        torch.cuda.synchronize()
        t = time.time()
        r = lm.sample(keys, profs)
        torch.cuda.synchronize()
        out[f"{mode}_sample256_s"] = time.time() - t
        lm.model.eval()
        with torch.no_grad():
            diffs_a, diffs_d = [], []
            for i in range(0, 256, 32):
                s = lm.score(keys[i:i + 32], profs[i:i + 32],
                             r["digits"][i:i + 32] if r["digits"] else None, r["action"][i:i + 32])
                diffs_a += (s["action_logp"].float().cpu() - torch.tensor(r["action_logp"][i:i + 32])).abs().tolist()
                if mode != "action":
                    diffs_d += (s["digit_logp"].float().cpu() - torch.tensor(r["digit_logp"][i:i + 32])).abs().flatten().tolist()
        out[f"{mode}_action_logp_absdiff_mean"] = sum(diffs_a) / len(diffs_a)
        out[f"{mode}_action_logp_absdiff_max"] = max(diffs_a)
        if diffs_d:
            out[f"{mode}_digit_logp_absdiff_mean"] = sum(diffs_d) / len(diffs_d)
            out[f"{mode}_digit_logp_absdiff_max"] = max(diffs_d)
            out["example_digits"] = r["digits"][:8]
        out[f"{mode}_example_actions"] = [L.action_word(k, a) for k, a in zip(keys[:8], r["action"][:8])]
        lm.model.train()
        torch.cuda.synchronize()
        t = time.time()
        for i in range(0, 128, 32):
            s = lm.score(keys[i:i + 32], profs[i:i + 32], r["digits"][i:i + 32] if r["digits"] else None,
                         r["action"][i:i + 32])
            s["action_logp"].sum().backward()
        torch.cuda.synchronize()
        out[f"{mode}_fwd_bwd_128_s"] = time.time() - t
        out[f"{mode}_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
        print(json.dumps(out), flush=True)
        del lm
        torch.cuda.empty_cache()
    for mode in modes:
        assert out[f"{mode}_action_logp_absdiff_mean"] < 0.05, out
        if mode != "action":
            assert out[f"{mode}_digit_logp_absdiff_mean"] < 0.05, out
    print("SMOKE_CHECKS_OK", flush=True)


if __name__ == "__main__":
    main()
