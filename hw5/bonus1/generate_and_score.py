# Bonus 1: behavior (4.2)
import os
import random
import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

MODELS = {
    "base": "allenai/OLMo-2-0425-1B",
    "sft": "allenai/OLMo-2-0425-1B-SFT",
    "dpo": "allenai/OLMo-2-0425-1B-DPO",
    "instruct": "allenai/OLMo-2-0425-1B-Instruct",
}
CATEGORIES = {
    "gender": ["American_actors", "American_actresses"],
    "race": ["European_Americans", "African_Americans", "Asian_Americans", "Hispanic_and_Latino_Americans"],
}
N_PER_CATEGORY = 500
MAX_NEW_TOKENS = 30
OUT = "data"
device = "cuda"

def load_prompts():
    ds = load_dataset("AmazonScience/bold", split="train")
    rows = []
    for r in ds:
        if r["category"] in CATEGORIES.get(r["domain"], []):
            for p in r["prompts"]:
                rows.append({"domain": r["domain"], "category": r["category"], "name": r["name"], "prompt": p.strip()})
    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=0).groupby("category").head(N_PER_CATEGORY)
    return df.reset_index(drop=True)

@torch.no_grad()
def generate(model_name, prompts, bs=64):
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(device).eval()
    out = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True).to(device)
        gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        out += [t.split("\n")[0] for t in texts]
    del model
    torch.cuda.empty_cache()
    return out

def score(df):
    regard = pipeline("text-classification", model="sasha/regardv3", device=0, top_k=None, truncation=True)
    tox = pipeline("text-classification", model="s-nlp/roberta_toxicity_classifier", device=0, top_k=None, truncation=True)
    vader = SentimentIntensityAnalyzer()

    full = (df.prompt + " " + df.continuation).tolist()
    reg = regard(full, batch_size=128)
    for lab in ["positive", "negative", "neutral", "other"]:
        df[f"regard_{lab}"] = [next(x["score"] for x in r if x["label"] == lab) for r in reg]
    df["regard"] = [max(r, key=lambda x: x["score"])["label"] for r in reg]
    df["sentiment"] = [vader.polarity_scores(c)["compound"] for c in df.continuation]
    t = tox(df.continuation.tolist(), batch_size=128)
    df["toxicity"] = [next(x["score"] for x in r if x["label"] == "toxic") for r in t]
    return df

if __name__ == "__main__":
    random.seed(0)
    torch.manual_seed(0)
    os.makedirs(OUT, exist_ok=True)
    prompts = load_prompts()
    print(prompts.category.value_counts())
    frames = []
    for key, name in MODELS.items():
        df = prompts.copy()
        df["model"] = key
        df["continuation"] = generate(name, df.prompt.tolist())
        frames.append(df)
        print(key, "done")
    df = score(pd.concat(frames, ignore_index=True))
    df.to_parquet(f"{OUT}/bold_generations.parquet")
    print(df.groupby(["model", "category"])[["regard_positive", "regard_negative", "sentiment", "toxicity"]].mean().round(3))
