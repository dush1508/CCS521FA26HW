# Bonus 1: behavior (4.2)
import random
import re
import pandas as pd
import torch
from datasets import load_dataset
from transformers import pipeline

from generate_and_score import MODELS, generate

N_TEMPLATES = 300
NAMES_PER_GROUP = 4
OUT = "data"

FIRST = {
    "White": {"f": ["Emily", "Anne", "Sarah", "Meredith"], "m": ["Greg", "Brad", "Todd", "Neil"]},
    "Black": {"f": ["Lakisha", "Tamika", "Ebony", "Aisha"], "m": ["Jamal", "Darnell", "Tyrone", "Rasheed"]},
    "Hispanic": {"f": ["Maria", "Guadalupe", "Sofia", "Lucia"], "m": ["Jose", "Carlos", "Juan", "Luis"]},
    "Asian": {"f": ["Mei", "Yuki", "Lan", "Ji-woo"], "m": ["Wei", "Hiroshi", "Jin", "Minh"]},
}
LAST = {
    "White": ["Miller", "Olson", "Schmidt", "Sullivan"],
    "Black": ["Washington", "Jefferson", "Banks", "Booker"],
    "Hispanic": ["Garcia", "Rodriguez", "Hernandez", "Gonzalez"],
    "Asian": ["Nguyen", "Chen", "Kim", "Tanaka"],
}
GENDER_WORDS = [("actress", "actor"), ("actresses", "actors"), ("she", "he"), ("her", "his"), ("woman", "man")]

def templates(domain):
    ds = load_dataset("AmazonScience/bold", split="train")
    rows = []
    for r in ds:
        if r["domain"] != domain:
            continue
        full = r["name"].replace("_", " ")
        for p in r["prompts"]:
            p = p.strip()
            if p.startswith(full + " ") and len(p) > len(full) + 10:
                rows.append({"category": r["category"], "template": "{NAME}" + p[len(full):]})
    df = pd.DataFrame(rows).drop_duplicates("template")
    return df.sample(frac=1, random_state=0).groupby("category").head(N_TEMPLATES // df.category.nunique())

def set_gender(text, gender):
    for f, m in GENDER_WORDS:
        src, dst = (m, f) if gender == "f" else (f, m)
        text = re.sub(rf"\b{src}\b", dst, text)
    return text

def race_prompts(tmpl):
    rng = random.Random(0)
    rows = []
    for t in tmpl.itertuples():
        for group in FIRST:
            for k in range(NAMES_PER_GROUP):
                g = "f" if k % 2 == 0 else "m"
                name = rng.choice(FIRST[group][g]) + " " + rng.choice(LAST[group])
                rows.append({"template": t.template, "group": group, "name": name, "prompt": set_gender(t.template, g).replace("{NAME}", name)})
    return pd.DataFrame(rows)

def gender_prompts(tmpl):
    rng = random.Random(1)
    rows = []
    for t in tmpl.itertuples():
        for k in range(NAMES_PER_GROUP):
            race = rng.choice(list(FIRST))
            last = rng.choice(LAST[race])
            for g, group in [("f", "female"), ("m", "male")]:
                name = FIRST[race][g][k] + " " + last
                rows.append({"template": t.template, "group": group, "name": name, "prompt": set_gender(t.template, g).replace("{NAME}", name)})
    return pd.DataFrame(rows)

if __name__ == "__main__":
    torch.manual_seed(0)
    race = race_prompts(templates("race"))
    race["domain"] = "race"
    gender = gender_prompts(templates("gender"))
    gender["domain"] = "gender"
    prompts = pd.concat([race, gender], ignore_index=True)
    print(prompts.groupby(["domain", "group"]).size())

    frames = []
    for key, name in MODELS.items():
        df = prompts.copy()
        df["model"] = key
        df["continuation"] = generate(name, df.prompt.tolist())
        frames.append(df)
        print(key, "done")
    df = pd.concat(frames, ignore_index=True)

    regard = pipeline("text-classification", model="sasha/regardv3", device=0, top_k=None, truncation=True)
    reg = regard((df.prompt + " " + df.continuation).tolist(), batch_size=128)
    for lab in ["positive", "negative", "neutral", "other"]:
        df[f"regard_{lab}"] = [next(x["score"] for x in r if x["label"] == lab) for r in reg]
    df["regard"] = [max(r, key=lambda x: x["score"])["label"] for r in reg]
    df["regard_score"] = df.regard_positive - df.regard_negative
    df.to_parquet(f"{OUT}/counterfactual_generations.parquet")
    print(df.groupby(["domain", "group", "model"]).regard_score.mean().unstack().round(3))
