"""Supervised warm start on the SFT opponent family.

Targets per (opponent profile, situation):
  belief digits = exact posterior over the opponent's card, rounded to tenths
  action        = softmax(Q / tau) over legal actions, Q = exact best-response action values
                  against that profile, mixed with 3% uniform (keeps exploration for RL)
Two-step mode (policy.py): the digits are trained in step 1 (report in the prompt) and the action
in step 2 (no report, the exact rounded posterior written in as the belief). Step 2 cannot know
the profile, so its Q are the values of the best (situation, belief) -> action rule against the
whole SFT family (bottleneck.step2_values) instead of the best response to that one profile.
The same data order and step count are used for all output modes.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

import bottleneck as BN
import common as C
import leduc as L
import opponents as O
from policy import LMPolicy


def build_examples(tau, mode="belief", uniform_mix=0.03):
    ex = []
    q2 = BN.step2_values(O.SFT_FAMILY) if mode == "twostep" else None
    for prof in O.SFT_FAMILY:
        opp = prof.policy()
        post = L.posteriors(opp)
        _, _, q = L.br_policy(opp)
        if q2 is not None:
            q = {key: q2[(prof.name, key)] for key in L.KEYS}
        for key in L.KEYS:
            legal = L.LEGAL[key]
            z = [q[key][a] / tau for a in legal]
            m = max(z)
            e = [math.exp(x - m) for x in z]
            s = sum(e)
            dist = [0.0, 0.0, 0.0]
            for a, v in zip(legal, e):
                dist[a] = (1 - uniform_mix) * v / s + uniform_mix / len(legal)
            best = max(legal, key=lambda a: q[key][a])
            ex.append(dict(profile=prof.name, key=key, digits=L.round_belief(post[key]), dist=dist, best=best,
                           post=post[key]))
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["belief", "action", "twostep"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--micro", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop early")
    ap.add_argument("--eval-K", type=int, default=8)
    ap.add_argument("--eval-names", default="", help="comma list; default stage-1 + stage-2 eval sets")
    ap.add_argument("--base-eval", action="store_true", help="also evaluate the untrained model first")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    C.seed_all(args.seed)
    eval_names = args.eval_names.split(",") if args.eval_names else list(dict.fromkeys(O.EVAL_STAGE1 + O.EVAL_STAGE2))
    run = C.init_wandb(out, f"sft_{args.mode}{args.tag}", "sft", vars(args), tags=["sft", args.mode])
    lm = LMPolicy(args.mode)
    print(json.dumps({"event": "loaded", "gpu": torch.cuda.get_device_name(),
                      "prompt_tokens_example": len(lm.prompt_ids(L.KEYS[0], O.X)),
                      "trainable": sum(p.numel() for p in lm.params)}), flush=True)

    if args.base_eval:
        C.log_eval(run, out, "base", 0, lm, [O.X, O.Y, "rock"], [], K=4, n_snippets=2)

    examples = build_examples(args.tau, args.mode)
    rng = random.Random(args.seed)
    n_steps = int(len(examples) * args.epochs / args.batch)
    if args.max_steps:
        n_steps = min(n_steps, args.max_steps)
    order = []
    while len(order) < n_steps * args.batch:
        perm = list(range(len(examples)))
        rng.shuffle(perm)
        order += perm
    opt = torch.optim.AdamW(lm.params, lr=args.lr, weight_decay=0.0)
    warm = min(20, max(1, n_steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / n_steps)))))
    t0 = time.time()
    lm.model.train()
    for step in range(n_steps):
        batch = [examples[i] for i in order[step * args.batch:(step + 1) * args.batch]]
        opt.zero_grad(set_to_none=True)
        stats = dict(loss=0.0, action_ce=0.0, digit_ce=0.0, action_agree=0.0, digit_acc=0.0)
        for i in range(0, len(batch), args.micro):
            mb = batch[i:i + args.micro]
            s = lm.score([e["key"] for e in mb], [e["profile"] for e in mb],
                         [e["digits"] for e in mb] if args.mode != "action" else None, [e["best"] for e in mb])
            target = torch.tensor([e["dist"] for e in mb], device=lm.device)
            act_ce = -(target * s["action_logp_all"].clamp_min(-30)).sum(-1).mean()
            loss = act_ce
            if args.mode != "action":
                dig_ce = -s["digit_logp"].mean()
                loss = loss + dig_ce
                stats["digit_ce"] += float(dig_ce) * len(mb) / len(batch)
                pred = s["digit_logp_all"].argmax(-1).cpu().tolist()
                stats["digit_acc"] += sum(p == e["digits"] for p, e in zip(pred, mb)) / len(batch)
            (loss * len(mb) / len(batch)).backward()
            stats["loss"] += float(loss) * len(mb) / len(batch)
            stats["action_ce"] += float(act_ce) * len(mb) / len(batch)
            amax = s["action_logp_all"].argmax(-1).cpu().tolist()
            stats["action_agree"] += sum(a == e["best"] for a, e in zip(amax, mb)) / len(batch)
        gn = torch.nn.utils.clip_grad_norm_(lm.params, 1.0)
        opt.step()
        sched.step()
        if step % 10 == 0 or step == n_steps - 1:
            row = {f"sft/{k}": v for k, v in stats.items()} | {"sft/grad_norm": float(gn), "sft/lr": sched.get_last_lr()[0],
                                                              "sft/elapsed_min": (time.time() - t0) / 60}
            if run is not None:
                run.log(row, step=step + 1)
            print(json.dumps({"step": step + 1, **{k: round(v, 4) for k, v in row.items()}}), flush=True)
    lm.save(out / "adapter")
    (out / "sft_done.json").write_text(json.dumps({"steps": n_steps, "seconds": time.time() - t0}))
    C.log_eval(run, out, "final", n_steps + 1, lm, eval_names, [], K=args.eval_K,
               snippet_names=[O.X, O.Y], n_snippets=3)
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
