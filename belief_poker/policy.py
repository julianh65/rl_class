"""Language-model policy with a fixed response template.

Belief mode response:  "Belief: J=<d1> Q=<d2> K=<d3>\nAction: <word>"
Action mode response:  "Action: <word>"
Two-step mode: two calls per decision in the belief format. Step 1 sees the scouting report
and writes the digits; step 2 sees no report (prompts.NO_REPORT), gets those digits as written
text and picks the action. The report can then reach the action only through the digits.
sample() and score() keep the one-call interface: digits come from step 1, the action from step 2.

Only the three digits (restricted to '0'..'9') and the action word (restricted to the
legal words) are sampled. The policy is exactly the product of those restricted
softmaxes, so log-probabilities used by PPO and SFT are exact.

All sequences in a batch share the same response layout, so with left padding every
sampled token sits at the same offset from the end of the sequence.
"""
import math
import os

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

import leduc as L
import prompts as P

MODEL_ID = os.environ.get("BP_MODEL", "Qwen/Qwen3-4B-Instruct-2507")


def default_device():
    """CUDA if there is one, else the CPU. (Apple's MPS is not used: it returned NaN probabilities
    for left-padded batches with the pinned torch version.)"""
    return "cuda" if torch.cuda.is_available() else "cpu"


def device_name(device):
    return torch.cuda.get_device_name() if str(device).startswith("cuda") else str(device)


class LMPolicy:
    def __init__(self, mode, init_adapter=None, lora_r=16, lora_alpha=32, device=None,
                 grad_ckpt=True, model_id=MODEL_ID):
        assert mode in ("belief", "action", "twostep")
        device = device or default_device()
        self.mode, self.device = mode, device
        self.fmt = "belief" if mode == "twostep" else mode  # response format of each model call
        tok = AutoTokenizer.from_pretrained(model_id)
        tok.padding_side = "left"
        self.tok = tok
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16,
                                                     attn_implementation="sdpa").to(device)
        model.config.use_cache = False
        if init_adapter:
            model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
        else:
            model = get_peft_model(model, LoraConfig(
                r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        if grad_ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model = model
        self.params = [p for p in model.parameters() if p.requires_grad]

        enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
        self.digit_ids = []
        for d in range(10):
            ids = enc(str(d))
            assert len(ids) == 1, f"digit {d} is not one token: {ids}"
            self.digit_ids.append(ids[0])
        self.word_ids = {}
        for w in P.ACTION_WORDS:
            ids = enc(" " + w)
            assert len(ids) == 1, f"' {w}' is not one token: {ids}"
            self.word_ids[w] = ids[0]
        self.prefix_ids = enc(P.RESPONSE_PREFIX[self.fmt])
        self.segment_ids = [enc(s) for s in P.SEGMENTS[self.fmt]]
        # Response layout after the prompt (which already ends with the prefix):
        # belief: d1 S1 d2 S2 d3 S3 act ; action: act
        if self.fmt == "belief":
            lens = [len(s) for s in self.segment_ids]
            self.digit_offsets = [0, 1 + lens[0], 2 + lens[0] + lens[1]]
            self.action_offset = 3 + sum(lens)
        else:
            self.digit_offsets = []
            self.action_offset = 0
        self.response_len = self.action_offset + 1
        self._prompt_cache = {}
        self._check_tokenization()

    # ------------------------------------------------------------ text -> ids
    def prompt_ids(self, key, profile):
        k = (key, profile)
        if k not in self._prompt_cache:
            text = self.tok.apply_chat_template(
                [{"role": "user", "content": P.user_message(key, profile, self.fmt)}],
                tokenize=False, add_generation_prompt=True)
            self._prompt_cache[k] = self.tok.encode(text, add_special_tokens=False) + self.prefix_ids
        return self._prompt_cache[k]

    def response_ids(self, key, digits, action):
        word = self.word_ids[L.action_word(key, action)]
        if self.fmt == "action":
            return [word]
        ids = []
        for d, seg in zip(digits, self.segment_ids):
            ids += [self.digit_ids[d]] + seg
        return ids + [word]

    def _check_tokenization(self):
        """The piecewise ids must equal the canonical tokenization of the full text."""
        for key, digits, action in [((1, 1, None, (2,), ()), [1, 2, 7], L.CALL),
                                    ((0, 2, 0, (1, 1), ()), [0, 0, 9], L.RAISE),
                                    ((0, 0, None, (), ()), [3, 3, 3], L.CALL)]:
            text = P.response_text(key, self.fmt, digits, action)
            canonical = self.tok.encode(text, add_special_tokens=False)
            piecewise = self.prefix_ids + self.response_ids(key, digits, action)
            assert canonical == piecewise, (text, canonical, piecewise)

    def action_token_table(self, keys):
        """[B,3] token ids for actions fold/check-call/bet-raise and a legality mask."""
        ids, mask = [], []
        for key in keys:
            row, m = [], []
            for a in (L.FOLD, L.CALL, L.RAISE):
                legal = a in L.LEGAL[key]
                row.append(self.word_ids[L.action_word(key, a)] if legal else self.pad)
                m.append(legal)
            ids.append(row)
            mask.append(m)
        return (torch.tensor(ids, device=self.device), torch.tensor(mask, device=self.device))

    # ------------------------------------------------------------ batching helpers
    def _pad(self, seqs):
        n = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), n), self.pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, n - len(s):] = torch.tensor(s)
            mask[i, n - len(s):] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
        return ids, mask, pos

    @staticmethod
    def _restricted(logits, ids, mask=None):
        sub = logits.float().gather(-1, ids)
        if mask is not None:
            sub = sub.masked_fill(~mask, -1e9)
        return sub.log_softmax(-1)

    # ------------------------------------------------------------ sampling
    def sample(self, keys, profiles, forced_digits=None, temperature=1.0):
        """Sample responses for a batch of (key, profile); see sample_single for the fields.
        Two-step: step 1 (skipped when the digits are forced) writes the digits with the report
        in the prompt, step 2 picks the action from the digits without it."""
        if self.mode != "twostep":
            return self.sample_single(keys, profiles, forced_digits, temperature)
        if forced_digits is None:
            r1 = self.sample_single(keys, profiles, None, temperature)
            digits, digit_logp = r1["digits"], r1["digit_logp"]
        else:
            digits, digit_logp = [list(d) for d in forced_digits], [[0.0] * 3 for _ in keys]
        r2 = self.sample_single(keys, [P.NO_REPORT] * len(keys), digits, temperature)
        return {**r2, "digits": digits, "digit_logp": digit_logp}

    @torch.no_grad()
    def sample_single(self, keys, profiles, forced_digits=None, temperature=1.0):
        """Sample one call's responses for a batch of (key, profile).

        forced_digits: optional list of 3-digit lists; then only the action is sampled
        and the returned action_probs are exact given those digits.
        Returns dict with digits [B,3] (or None), digit_logp [B,3], action [B],
        action_logp [B], action_probs [B,3] (fold, check/call, bet/raise).
        """
        self.model.eval()
        B = len(keys)
        prompts = [self.prompt_ids(k, p) for k, p in zip(keys, profiles)]
        act_ids, act_mask = self.action_token_table(keys)
        digits = digit_logp = None
        if self.fmt == "belief" and forced_digits is not None:
            seqs = [pr + self.response_ids(k, d, L.CALL)[:-1] for pr, k, d in zip(prompts, keys, forced_digits)]
            ids, mask, pos = self._pad(seqs)
            logits = self.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                                use_cache=False, logits_to_keep=1).logits[:, -1]
            digits = torch.tensor(forced_digits, device=self.device)
            digit_logp = torch.zeros((B, 3), device=self.device)
        else:
            ids, mask, pos = self._pad(prompts)
            out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                             use_cache=True, logits_to_keep=1)
            logits, past, next_pos = out.logits[:, -1], out.past_key_values, pos[:, -1] + 1
            if self.fmt == "belief":
                digit_tensor = torch.tensor(self.digit_ids, device=self.device)
                ds, lps = [], []
                for j in range(3):
                    lp = self._restricted(logits / temperature, digit_tensor.expand(B, -1))
                    d = torch.multinomial(lp.exp(), 1).squeeze(1)
                    ds.append(d)
                    lps.append(lp.gather(1, d[:, None]).squeeze(1))
                    seg = torch.tensor(self.segment_ids[j], device=self.device).expand(B, -1)
                    chunk = torch.cat([digit_tensor[d][:, None], seg], 1)
                    mask = torch.cat([mask, torch.ones_like(chunk)], 1)
                    cpos = next_pos[:, None] + torch.arange(chunk.shape[1], device=self.device)
                    out = self.model(input_ids=chunk, attention_mask=mask, position_ids=cpos,
                                     past_key_values=past, use_cache=True, logits_to_keep=1)
                    logits, past = out.logits[:, -1], out.past_key_values
                    next_pos = next_pos + chunk.shape[1]
                digits = torch.stack(ds, 1)
                digit_logp = torch.stack(lps, 1)
            del past
        alp = self._restricted(logits / temperature, act_ids, act_mask)
        action = torch.multinomial(alp.exp(), 1).squeeze(1)
        return {
            "digits": None if digits is None else digits.cpu().tolist(),
            "digit_logp": None if digit_logp is None else digit_logp.float().cpu().tolist(),
            "action": action.cpu().tolist(),
            "action_logp": alp.gather(1, action[:, None]).squeeze(1).float().cpu().tolist(),
            "action_probs": alp.exp().float().cpu().tolist(),
        }

    def sample_many(self, keys, profiles, batch=256, **kw):
        out = None
        for i in range(0, len(keys), batch):
            r = self.sample(keys[i:i + batch], profiles[i:i + batch],
                            **{k: (v[i:i + batch] if isinstance(v, list) else v) for k, v in kw.items()})
            if out is None:
                out = {k: (list(v) if v is not None else None) for k, v in r.items()}
            else:
                for k, v in r.items():
                    if v is not None:
                        out[k].extend(v)
        return out

    # ------------------------------------------------------------ teacher forcing
    def score(self, keys, profiles, digits, actions):
        """Exact restricted log-probs and entropies of given responses (with grad).
        Two-step: the digit terms come from step 1 (report in the prompt), the action terms
        from step 2 (no report, the digits written in)."""
        if self.mode != "twostep":
            return self.score_single(keys, profiles, digits, actions)
        s1 = self.score_single(keys, profiles, digits, actions)
        s2 = self.score_single(keys, [P.NO_REPORT] * len(keys), digits, actions)
        return {k: v for k, v in s2.items() if k.startswith("action")} | {
            k: v for k, v in s1.items() if k.startswith("digit")}

    def score_single(self, keys, profiles, digits, actions):
        """One call's exact restricted log-probs and entropies (with grad)."""
        B = len(keys)
        seqs = [self.prompt_ids(k, p) + self.response_ids(k, d if d is not None else [0, 0, 0], a)
                for k, p, d, a in zip(keys, profiles, digits if digits is not None else [None] * B, actions)]
        ids, mask, pos = self._pad(seqs)
        R = self.response_len
        logits = self.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                            use_cache=False, logits_to_keep=R + 1).logits
        # kept index o predicts the response token at offset o
        act_ids, act_mask = self.action_token_table(keys)
        alp_all = self._restricted(logits[:, self.action_offset], act_ids, act_mask)
        a = torch.tensor(actions, device=self.device)
        res = {
            "action_logp": alp_all.gather(1, a[:, None]).squeeze(1),
            "action_logp_all": alp_all,
            "action_entropy": -(alp_all.exp() * alp_all).sum(-1),
        }
        if self.fmt == "belief":
            dt = torch.tensor(self.digit_ids, device=self.device).expand(B, -1)
            dlp = torch.stack([self._restricted(logits[:, o], dt) for o in self.digit_offsets], 1)  # [B,3,10]
            d = torch.tensor(digits, device=self.device)
            res["digit_logp"] = dlp.gather(2, d[:, :, None]).squeeze(2)
            res["digit_logp_all"] = dlp
            res["digit_entropy"] = -(dlp.exp() * dlp).sum(-1).mean(-1)
        return res

    # ------------------------------------------------------------ persistence
    def save(self, path):
        self.model.save_pretrained(path)

    def load_adapter_weights(self, path):
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(self.model, load_file(os.path.join(path, "adapter_model.safetensors")))


def belief_score(digits, true_card):
    """Log score of a stated belief (smoothed) at the opponent's actual card."""
    return math.log(L.belief_from_digits(digits)[true_card])
