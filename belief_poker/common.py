"""Shared helpers: run directories, wandb, logging of evaluations."""
import json
import os
import random
import time
import uuid
from pathlib import Path

import evaluate as E


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_wandb(out, name, group, config, tags=()):
    if os.environ.get("WANDB_MODE", "").lower() == "disabled":
        return None
    import wandb
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    id_file = out / "wandb_id.txt"
    run_id = id_file.read_text().strip() if id_file.exists() else uuid.uuid4().hex[:10]
    id_file.write_text(run_id)
    kw = dict(project=os.environ.get("WANDB_PROJECT", "belief-poker"), name=name, group=group,
              config=config, tags=list(tags), id=run_id, resume="allow", dir=str(out))
    if os.environ.get("WANDB_ENTITY"):
        kw["entity"] = os.environ["WANDB_ENTITY"]
    try:
        return wandb.init(settings=wandb.Settings(init_timeout=180), **kw)
    except Exception as exc:  # network trouble: keep training, sync later with `wandb sync`
        print(f"wandb online init failed ({exc}); falling back to offline mode", flush=True)
        return wandb.init(mode="offline", **kw)


def log_eval(run, out, tag, step, lm, eval_names, train_names, K, interventions=True, snippet_names=None,
             n_snippets=3, seed=0):
    """Run a full evaluation, log it to wandb, and write eval_<tag>.json."""
    t0 = time.time()
    metrics, extras = E.evaluate(lm, eval_names, K=K, interventions=interventions)
    flat = E.summarize(metrics, train_names)
    featured = E.featured_rows(extras, [n for n in eval_names if n in ("honest_caller", "bluffer")] or eval_names[:2])
    snippet_names = snippet_names or eval_names[:2]
    snippets = E.play_snippets(lm, snippet_names, n_snippets, seed=seed + step)
    seconds = time.time() - t0
    flat["eval/seconds"] = seconds
    if run is not None:
        import wandb
        run.log({(k if k.startswith("eval/") else f"eval/{k}"): v for k, v in flat.items()} | {
            f"tables/featured_{tag}": wandb.Table(columns=E.FEATURED_COLUMNS, data=featured),
            f"tables/snippets_{tag}": wandb.Table(columns=E.SNIPPET_COLUMNS, data=snippets),
            "tables/featured_latest": wandb.Table(columns=E.FEATURED_COLUMNS, data=featured),
            "tables/snippets_latest": wandb.Table(columns=E.SNIPPET_COLUMNS, data=snippets),
        }, step=step)
    E.dump(Path(out) / f"eval_{tag}.json", metrics, step,
           {"K": K, "seconds": seconds, "featured": featured, "snippets": snippets,
            "train_names": train_names, "summary": flat})
    print(json.dumps({"eval": tag, "step": step, "seconds": round(seconds),
                      **{k: round(v, 4) for k, v in flat.items() if k.startswith("mean_") and isinstance(v, float)
                         and any(s in k for s in ("chips", "frac_of_br", "belief_tv", "sensitivity", "oracle_gain"))}}),
          flush=True)
    return metrics, flat
