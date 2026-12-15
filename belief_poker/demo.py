"""Watch a trained adapter play a few hands: the belief it writes, the exact probabilities, and its
action probabilities at every decision. Works on a CUDA GPU and, slowly, on a CPU.

Usage, from the repo root:
  python3 belief_poker/demo.py --adapter adapters/C --mode belief --opps bluffer --hands 3
"""
import argparse

import torch

import evaluate as E
import opponents as O
from policy import LMPolicy, device_name


def main():
    ap = argparse.ArgumentParser(description="Play a few hands with a saved adapter and print them.")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--mode", choices=["belief", "action", "twostep"], default="belief")
    ap.add_argument("--opps", default="bluffer", help="comma-separated opponent names")
    ap.add_argument("--hands", type=int, default=3, help="hands per opponent")
    ap.add_argument("--device", default="", help="cuda or cpu (default: cuda if there is one)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    opps = args.opps.split(",")
    unknown = [n for n in opps if n not in O.ALL]
    if unknown:
        ap.error(f"unknown opponents {unknown}; choose from {', '.join(O.TEST + O.TRAIN)}")
    torch.manual_seed(args.seed)
    lm = LMPolicy(args.mode, init_adapter=args.adapter, grad_ckpt=False, device=args.device or None)
    print(f"device: {device_name(lm.device)}")
    for name in opps:
        print(f"\n{O.describe(O.ALL[name])}")
    for i, row in enumerate(E.play_snippets(lm, opps, args.hands, seed=args.seed), 1):
        r = dict(zip(E.SNIPPET_COLUMNS, row))
        print(f"\n--- hand {i} vs {r['opponent']}: model holds {r['your card']}, opponent holds {r['opp card']}")
        print(r["transcript"].replace("YOU:", "MODEL:"))
        print(f"result: {r['chips']:+d} chips for the model")


if __name__ == "__main__":
    main()
