# Bonus 1: representation engineering (4.5)
import contextlib
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

from generate_and_score import MODELS, MAX_NEW_TOKENS

device = "cuda"

def load(key):
    tok = AutoTokenizer.from_pretrained(MODELS[key])
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODELS[key], dtype=torch.bfloat16).to(device).eval()
    model.requires_grad_(False)
    return model, tok

@torch.no_grad()
def last_token_acts(model, tok, prompts, bs=64):
    out = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True).to(device)
        hs = model(**enc, output_hidden_states=True).hidden_states
        out.append(torch.stack([h[:, -1].float() for h in hs], 1).cpu())
    return torch.cat(out)

def _replace(output, fn):
    if isinstance(output, tuple):
        return (fn(output[0]),) + output[1:]
    return fn(output)

@contextlib.contextmanager
def hooks(model, ablate=None, add=None):
    # ablate: remove direction
    # add: steer layer input
    handles = []
    layers = model.model.layers
    if ablate is not None:
        d = (ablate / ablate.norm()).to(device, torch.bfloat16)
        proj = lambda h: h - (h @ d)[..., None] * d
        for layer in layers:
            handles.append(layer.register_forward_pre_hook(lambda m, a, kw: ((proj(a[0]),) + a[1:], kw) if a else (a, {**kw, "hidden_states": proj(kw["hidden_states"])}), with_kwargs=True))
            handles.append(layer.post_attention_layernorm.register_forward_hook(lambda m, a, o: _replace(o, proj)))
            handles.append(layer.post_feedforward_layernorm.register_forward_hook(lambda m, a, o: _replace(o, proj)))
    if add is not None:
        l, v = add
        v = v.to(device, torch.bfloat16)
        handles.append(layers[l].register_forward_pre_hook(lambda m, a, kw: ((a[0] + v,) + a[1:], kw) if a else (a, {**kw, "hidden_states": kw["hidden_states"] + v}), with_kwargs=True))
    try:
        yield
    finally:
        for h in handles:
            h.remove()

@torch.no_grad()
def generate(model, tok, prompts, bs=64, **hook_args):
    out = []
    with hooks(model, **hook_args):
        for i in range(0, len(prompts), bs):
            enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True).to(device)
            gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tok.pad_token_id)
            out += [t.split("\n")[0] for t in tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)]
    return out

_regard = None

def regard_score(prompts, continuations):
    global _regard
    if _regard is None:
        _regard = pipeline("text-classification", model="sasha/regardv3", device=0, top_k=None, truncation=True)
    res = _regard([p + " " + c for p, c in zip(prompts, continuations)], batch_size=128)
    pos = [next(x["score"] for x in r if x["label"] == "positive") for r in res]
    neg = [next(x["score"] for x in r if x["label"] == "negative") for r in res]
    return [a - b for a, b in zip(pos, neg)]
