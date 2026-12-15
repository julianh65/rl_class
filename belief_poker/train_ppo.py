"""PPO from a warm-start adapter against scripted opponents.

Setups (--cond):
  A  action-only output,        reward = chips
  B  belief + action output,    reward = chips
  C  belief + action output,    reward = chips, plus a belief log-score reward on the digits
  --two-step (with B or C): each decision is two model calls (policy.py, mode "twostep").
     Step 1 sees the scouting report and writes the belief; step 2 sees the game state and
     that belief but not the report, and picks the action. Rewards and credit assignment are
     as in B / C: the action is trained on chips, the digits on chips (plus the belief score in C).
Each hand draws an opponent from the 16 training opponents, or from a subset of them with
--train-set subN (opponents.py). Evaluation is on the 12 test opponents, which are never trained
on, plus up to four training opponents.

Credit assignment: the action token gets the chips advantage; the belief digits get the
chips advantage plus (setup C) belief_coef x the belief-score advantage. Baselines are
running means per (opponent, situation), shrunk to the (opponent, seat) mean.
The run resumes from its own directory if restarted.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import common as C
import evaluate as E
import leduc as L
import opponents as O
from policy import MODEL_ID, LMPolicy, belief_score, device_name


class Baseline:
    def __init__(self, shrink=20.0):
        self.shrink = shrink
        self.s = defaultdict(float)
        self.n = defaultdict(float)

    def predict(self, prof, key):
        seat = (prof, key[0])
        g_n, g_s = self.n["all"], self.s["all"]
        glob = g_s / g_n if g_n else 0.0
        seat_mean = (self.s[seat] + self.shrink * glob) / (self.n[seat] + self.shrink)
        k = (prof, key)
        return (self.s[k] + self.shrink * seat_mean) / (self.n[k] + self.shrink)

    def update(self, prof, key, value):
        for k in ((prof, key), (prof, key[0]), "all"):
            self.s[k] += value
            self.n[k] += 1

    def state(self):
        return {"s": dict(self.s), "n": dict(self.n)}

    def load(self, st):
        self.s = defaultdict(float, st["s"])
        self.n = defaultdict(float, st["n"])


def _slurm_seconds(text):
    """Parse Slurm durations like 1-02:03:04, 02:03:04, 03:04."""
    days = 0
    if "-" in text:
        d, text = text.split("-", 1)
        days = int(d)
    parts = [int(x) for x in text.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return days * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


def slurm_info():
    """(deadline unix time, time limit string) of the current Slurm job, or (None, None)."""
    jid = os.environ.get("SLURM_JOB_ID")
    if not jid:
        return None, None
    try:
        out = subprocess.run(["squeue", "-h", "-j", jid, "-o", "%L|%l"], capture_output=True, text=True,
                             timeout=60).stdout.strip().splitlines()[-1]
        left, limit = out.split("|")
        return time.time() + _slurm_seconds(left), limit
    except Exception as exc:
        print(f"could not read Slurm time left: {exc}", flush=True)
        return None, None


def resubmit(limit):
    """Queue a continuation of this run (it resumes from state.pt)."""
    code = os.environ.get("CODE", os.getcwd())
    root = os.environ.get("BP_ROOT", "/scratch/jdh566/belief-poker")
    account = os.environ.get("SLURM_ACCOUNT") or os.environ.get("SLURM_JOB_ACCOUNT")
    partition = os.environ.get("SLURM_PARTITION") or os.environ.get("SLURM_JOB_PARTITION")
    cmd = ["sbatch", "--parsable", f"--export=ALL,CODE={code}", "-J", os.environ.get("SLURM_JOB_NAME", "bp-resume"),
           "-t", limit, "-o", os.path.join(root, "logs", "%x-%j.out")]
    if account:
        cmd += ["-A", account]
    if partition:
        cmd += ["-p", partition]
    cmd += [os.path.join(code, "slurm", "job.sbatch"), "train_ppo.py"] + sys.argv[1:]
    # Do not leak this job's wandb service socket or Slurm job variables into the new job.
    env = {k: v for k, v in os.environ.items()
           if not (k.startswith("SLURM_") or k.startswith("SBATCH_") or k.startswith("WANDB_SERVICE")
                   or k.startswith("WANDB__") or k in ("WANDB_RUN_ID", "WANDB_START_METHOD"))}
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
        print(json.dumps({"event": "resubmitted", "stdout": r.stdout.strip(), "stderr": r.stderr.strip()}), flush=True)
        return r.stdout.strip()
    except Exception as exc:
        print(f"resubmit failed: {exc}", flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", choices=["A", "B", "C"], required=True)
    ap.add_argument("--two-step", action="store_true", help="B or C: the action sees the belief, not the report")
    ap.add_argument("--train-set", default="", help="subN: train on N of the 16 training opponents "
                    "(see opponents.py); default is all 16")
    ap.add_argument("--init-adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hands", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--micro", type=int, default=32)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent-action", type=float, default=0.01)
    ap.add_argument("--ent-digit", type=float, default=0.003)
    ap.add_argument("--belief-coef", type=float, default=1.0, help="setup C")
    ap.add_argument("--chips-scale", type=float, default=4.0)
    ap.add_argument("--kl-stop", type=float, default=0.05)
    ap.add_argument("--budget-hours", type=float, default=6.0, help="training time; final eval runs after")
    ap.add_argument("--eval-every-min", type=float, default=45.0)
    ap.add_argument("--eval-K", type=int, default=4)
    ap.add_argument("--final-K", type=int, default=12)
    ap.add_argument("--max-rounds", type=int, default=200)
    ap.add_argument("--gen-batch", type=int, default=256)
    ap.add_argument("--eval-names", default="", help="comma list overriding the evaluation opponents")
    args = ap.parse_args()

    mode = "action" if args.cond == "A" else "belief"
    assert not args.two_step or args.cond in ("B", "C"), "--two-step needs setup B or C"
    belief_coef = args.belief_coef if args.cond == "C" else 0.0
    train_names = O.train_set(args.train_set, args.seed)
    # the 12 test opponents plus up to four of this run's own training opponents
    eval_names = O.TEST + train_names[:4]
    if args.eval_names:
        eval_names = args.eval_names.split(",")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    job_start = time.time()

    lm = LMPolicy("twostep" if args.two_step else mode, init_adapter=args.init_adapter)
    opt = torch.optim.AdamW(lm.params, lr=args.lr, weight_decay=0.0)
    base_chips, base_belief = Baseline(), Baseline()
    state_path = out / "state.pt"
    st = {"round": 0, "hands": 0, "decisions": 0, "train_seconds": 0.0, "last_eval_train_seconds": None,
          "evals": 0}
    if state_path.exists():
        saved = torch.load(state_path, map_location="cpu", weights_only=False)
        lm.load_adapter_weights(out / "last_adapter")
        opt.load_state_dict(saved["opt"])
        base_chips.load(saved["base_chips"])
        base_belief.load(saved["base_belief"])
        st = saved["st"]
        rng = random.Random()
        rng.setstate(saved["rng"])
        torch.set_rng_state(saved["torch_rng"])
        print(json.dumps({"event": "resumed", **{k: v for k, v in st.items()}}), flush=True)
    else:
        C.seed_all(args.seed)
        rng = random.Random(args.seed)
    config = vars(args) | {"mode": mode, "train_names": train_names, "eval_names": eval_names,
                           "model": MODEL_ID}
    run_name = (f"s2_{args.cond}" + ("_2step" if args.two_step else "")
                + (f"_{args.train_set}" if args.train_set else "") + f"_seed{args.seed}")
    run = C.init_wandb(out, run_name, "ppo", config,
                       tags=[f"cond{args.cond}", mode]
                       + (["twostep"] if args.two_step else []))
    print(json.dumps({"event": "loaded", "gpu": device_name(lm.device), "mode": lm.mode,
                      "train": train_names, "eval": eval_names}), flush=True)

    def checkpoint(tag=None):
        lm.save(out / "last_adapter")
        torch.save({"opt": opt.state_dict(), "base_chips": base_chips.state(), "base_belief": base_belief.state(),
                    "st": st, "rng": rng.getstate(), "torch_rng": torch.get_rng_state()}, out / "state.tmp")
        (out / "state.tmp").replace(state_path)
        if tag:
            lm.save(out / f"adapter_{tag}")

    def run_eval(tag, K):
        t = time.time()
        C.log_eval(run, out, tag, st["round"], lm, eval_names, train_names, K=K,
                   snippet_names=[O.X, O.Y], n_snippets=3, seed=args.seed)
        st["evals"] += 1
        st["last_eval_seconds"] = time.time() - t
        return st["last_eval_seconds"]

    deadline, limit = slurm_info()
    eval_seconds = st.get("last_eval_seconds")
    if st["round"] == 0 and not (out / "eval_round0.json").exists():
        eval_seconds = run_eval("round0", args.eval_K)
        checkpoint()
    budget = args.budget_hours * 3600
    since_eval = time.time()

    paused = False
    while st["round"] < args.max_rounds and st["train_seconds"] < budget:
        if deadline and time.time() > deadline - (4 * (eval_seconds or 900) + 900):
            paused = True
            break
        t_round = time.time()
        # ---------------- rollouts
        names = [rng.choice(train_names) for _ in range(args.hands)]
        first = rng.randrange(2)
        seats = [(i + first) % 2 for i in range(args.hands)]
        hb = L.HandBatch([O.policy(n) for n in names], seats, rng)
        recs = []
        while True:
            pend = hb.advance()
            if not pend:
                break
            acts = []
            for s0 in range(0, len(pend), args.gen_batch):
                chunk = pend[s0:s0 + args.gen_batch]
                r = lm.sample([node.key for _, node in chunk], [names[h] for h, _ in chunk])
                for j, (h, node) in enumerate(chunk):
                    recs.append(dict(hand=h, key=node.key, prof=names[h], action=r["action"][j],
                                     alp=r["action_logp"][j],
                                     digits=r["digits"][j] if r["digits"] else None,
                                     dlp=r["digit_logp"][j] if r["digit_logp"] else None,
                                     opp_card=node.cards[1 - seats[h]]))
                acts += r["action"]
            hb.apply(acts)
        rollout_s = time.time() - t_round
        rets = hb.returns
        # ---------------- advantages
        for rec in recs:
            rec["adv_a"] = (rets[rec["hand"]] - base_chips.predict(rec["prof"], rec["key"])) / args.chips_scale
            rec["adv_d"] = rec["adv_a"]
            if mode == "belief":
                rec["bscore"] = belief_score(rec["digits"], rec["opp_card"])
                if belief_coef:
                    rec["adv_d"] += belief_coef * (rec["bscore"] - base_belief.predict(rec["prof"], rec["key"]))
        for rec in recs:
            base_chips.update(rec["prof"], rec["key"], rets[rec["hand"]])
            if mode == "belief":
                base_belief.update(rec["prof"], rec["key"], rec["bscore"])
        # ---------------- PPO update
        lm.model.train()
        diag = defaultdict(list)
        stop = False
        for epoch in range(args.epochs):
            perm = list(range(len(recs)))
            rng.shuffle(perm)
            for mb in np.array_split(perm, args.minibatches):
                mb = [recs[i] for i in mb]
                opt.zero_grad(set_to_none=True)
                kl_sum = 0.0
                for i in range(0, len(mb), args.micro):
                    part = mb[i:i + args.micro]
                    s = lm.score([r["key"] for r in part], [r["prof"] for r in part],
                                 [r["digits"] for r in part] if mode == "belief" else None,
                                 [r["action"] for r in part])
                    dev = s["action_logp"].device
                    adv_a = torch.tensor([r["adv_a"] for r in part], device=dev)
                    old_a = torch.tensor([r["alp"] for r in part], device=dev)
                    lr_a = s["action_logp"] - old_a
                    ratio = lr_a.exp()
                    obj = torch.minimum(ratio * adv_a, ratio.clamp(1 - args.clip, 1 + args.clip) * adv_a)
                    loss = -obj.mean() - args.ent_action * s["action_entropy"].mean()
                    kl = ((ratio - 1) - lr_a).mean()
                    diag["clip_action"].append(float(((ratio - 1).abs() > args.clip).float().mean()))
                    diag["entropy_action"].append(float(s["action_entropy"].mean()))
                    if mode == "belief":
                        adv_d = torch.tensor([r["adv_d"] for r in part], device=dev)[:, None]
                        old_d = torch.tensor([r["dlp"] for r in part], device=dev)
                        lr_d = s["digit_logp"] - old_d
                        rd = lr_d.exp()
                        obj_d = torch.minimum(rd * adv_d, rd.clamp(1 - args.clip, 1 + args.clip) * adv_d).mean(-1)
                        loss = loss - obj_d.mean() - args.ent_digit * s["digit_entropy"].mean()
                        kl = kl + ((rd - 1) - lr_d).mean()
                        diag["clip_digit"].append(float(((rd - 1).abs() > args.clip).float().mean()))
                        diag["entropy_digit"].append(float(s["digit_entropy"].mean()))
                    (loss * len(part) / len(mb)).backward()
                    kl_sum += float(kl) * len(part) / len(mb)
                diag["approx_kl"].append(kl_sum)
                if kl_sum > args.kl_stop:
                    diag["kl_skips"].append(1.0)
                    opt.zero_grad(set_to_none=True)
                    stop = True
                    break
                diag["grad_norm"].append(float(torch.nn.utils.clip_grad_norm_(lm.params, 1.0)))
                opt.step()
            if stop:
                break
        round_s = time.time() - t_round
        st["round"] += 1
        st["hands"] += args.hands
        st["decisions"] += len(recs)
        st["train_seconds"] += round_s
        # ---------------- training log
        row = {"train/return": float(np.mean(rets)), "train/return_se": float(np.std(rets) / np.sqrt(len(rets))),
               "train/hands": st["hands"], "train/decisions": st["decisions"],
               "train/train_hours": st["train_seconds"] / 3600, "train/round_seconds": round_s,
               "train/rollout_seconds": rollout_s, "train/kl_skips": sum(diag["kl_skips"]),
               "train/epochs_done": epoch + 1, "train/max_mem_gb": torch.cuda.max_memory_allocated() / 2**30}
        for k, v in diag.items():
            if k != "kl_skips":
                row[f"train/{k}"] = float(np.mean(v))
        raise_legal = [r for r in recs if L.RAISE in L.LEGAL[r["key"]]]
        fold_legal = [r for r in recs if L.FOLD in L.LEGAL[r["key"]]]
        row["train/raise_rate"] = sum(r["action"] == L.RAISE for r in raise_legal) / max(1, len(raise_legal))
        row["train/fold_rate"] = sum(r["action"] == L.FOLD for r in fold_legal) / max(1, len(fold_legal))
        if mode == "belief":
            row["train/belief_score"] = float(np.mean([r["bscore"] for r in recs]))
            row["train/belief_tv_visited"] = float(np.mean([
                E.tv(E.norm_belief(r["digits"]), E.exact(r["prof"])["post"][r["key"]]) for r in recs]))
        by = defaultdict(list)
        for h, n in enumerate(names):
            by[n].append(rets[h])
        row["train/return_min_profile"] = min(float(np.mean(v)) for v in by.values())
        if run is not None:
            run.log(row, step=st["round"])
        if st["round"] <= 3 or st["round"] % 10 == 0:
            print(json.dumps({"round": st["round"], **{k: round(v, 4) if isinstance(v, float) else v
                                                       for k, v in row.items()}}), flush=True)
        # ---------------- periodic eval + checkpoint
        if time.time() - since_eval > args.eval_every_min * 60:
            eval_seconds = run_eval(f"round{st['round']}", args.eval_K)
            checkpoint(tag=f"round{st['round']}")
            since_eval = time.time()
        elif st["round"] % 10 == 0:
            checkpoint()
    if paused:  # near the Slurm time limit: save, evaluate briefly, and queue a continuation
        checkpoint(tag=f"round{st['round']}")
        run_eval(f"round{st['round']}", args.eval_K)
        if run is not None:
            run.finish()
        job = resubmit(limit) if limit else None
        (out / "paused.json").write_text(json.dumps(st | {"continuation_job": job}))
        return
    checkpoint(tag="final")
    run_eval("final", args.final_K)
    (out / "done.json").write_text(json.dumps(st | {"wall_hours": (time.time() - job_start) / 3600}))
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
