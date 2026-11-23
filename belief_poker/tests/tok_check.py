"""CPU-only tokenizer check (login node OK): single-token digits/actions and piecewise ==
canonical tokenization of the response template, plus prompt lengths."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from transformers import AutoTokenizer  # noqa: E402

import leduc as L  # noqa: E402
import opponents as O  # noqa: E402
import prompts as P  # noqa: E402
from policy import MODEL_ID  # noqa: E402

tok = AutoTokenizer.from_pretrained(MODEL_ID)
enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
for d in range(10):
    assert len(enc(str(d))) == 1, d
for w in P.ACTION_WORDS:
    assert len(enc(" " + w)) == 1, (w, enc(" " + w))
for mode in ("belief", "action"):
    pre = enc(P.RESPONSE_PREFIX[mode])
    segs = [enc(s) for s in P.SEGMENTS[mode]]
    for key in L.KEYS[::7]:
        for a in L.LEGAL[key]:
            digits = [3, 0, 7]
            text = P.response_text(key, mode, digits, a)
            ids = list(pre)
            if mode == "belief":
                for dd, sg in zip(digits, segs):
                    ids += enc(str(dd)) + sg
            ids += enc(" " + L.action_word(key, a))
            assert ids == enc(text), (mode, text, ids, enc(text))
    lens = []
    for key in L.KEYS:
        text = tok.apply_chat_template([{"role": "user", "content": P.user_message(key, O.X, mode)}],
                                       tokenize=False, add_generation_prompt=True)
        lens.append(len(enc(text)) + len(pre))
    print(mode, "prompt tokens min/mean/max", min(lens), sum(lens) / len(lens), max(lens))
print(repr(text[-200:]))
print("TOK_CHECK_OK")
