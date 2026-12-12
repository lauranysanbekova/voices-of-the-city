"""Stage 0 - data.

Main dataset: Amazon MASSIVE (scenario labels), the copy at
`mteb/amazon_massive_scenario` on Hugging Face (CC BY 4.0, public, no personal data).
MASSIVE is *parallel*: an utterance id has the same meaning in every language.
We sample the same ids in every language, so the topic mix is identical across
languages and any difference between languages is caused by language alone.

Output: data/processed/messages.csv with columns
    uid (id_lang), id, text, lang, topic, split
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import set_seed

COLUMNS = ["uid", "id", "text", "lang", "topic", "split"]


def _load_massive(cfg: dict) -> pd.DataFrame:
    from datasets import load_dataset

    dcfg = cfg["data"]
    frames = []
    for lang in dcfg["languages"]:
        for split in ("train", "test"):
            ds = load_dataset(dcfg["hf_dataset"], lang, split=split)
            df = ds.to_pandas()[["id", "text", "label_text"]].rename(columns={"label_text": "topic"})
            df["lang"], df["split"] = lang, split
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["id"] = df["id"].astype(str)
    return df


def _load_csv(cfg: dict) -> pd.DataFrame:
    df = pd.read_csv(cfg["data"]["csv_path"])
    need = {"text", "lang", "topic", "split"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    if "id" not in df.columns:
        df["id"] = np.arange(len(df)).astype(str)
    return df


# --- small synthetic corpus used ONLY for offline tests / CI (never for the report)
_SMOKE_WORDS = {
    "alarm": {"en": "wake me up alarm at seven", "ru": "разбуди меня будильник в семь",
              "tr": "beni yedide uyandır alarm kur"},
    "weather": {"en": "will it rain weather tomorrow", "ru": "будет ли дождь погода завтра",
                "tr": "yarın yağmur hava durumu nasıl"},
    "music": {"en": "play some jazz music song", "ru": "включи джаз музыку песню",
              "tr": "biraz caz müzik şarkı çal"},
    "transport": {"en": "book a taxi train ticket", "ru": "закажи такси билет на поезд",
                  "tr": "taksi çağır tren bileti al"},
    "calendar": {"en": "add meeting to my calendar", "ru": "добавь встречу в календарь",
                 "tr": "takvimime toplantı ekle"},
    "cooking": {"en": "recipe how to cook pasta", "ru": "рецепт как приготовить пасту",
                "tr": "makarna nasıl pişirilir tarif"},
}
_FILLERS = {"en": ["please", "now", "hey", "today", "quickly"],
            "ru": ["пожалуйста", "сейчас", "эй", "сегодня", "быстро"],
            "tr": ["lütfen", "şimdi", "hey", "bugün", "hemen"]}


def make_smoke(cfg: dict) -> pd.DataFrame:
    rng = np.random.default_rng(cfg["seed"])
    langs = cfg["data"]["languages"]
    topics = list(_SMOKE_WORDS)
    rows = []
    for split, n in (("train", cfg["data"]["n_ids_train"]), ("test", cfg["data"]["n_ids_test"])):
        for i in range(n):
            topic = topics[rng.integers(len(topics))]
            keep = rng.random(6) < 0.7
            filler_idx = rng.integers(5)
            for lang in langs:
                words = [w for w, k in zip(_SMOKE_WORDS[topic][lang].split(), keep) if k] or \
                    _SMOKE_WORDS[topic][lang].split()[:1]
                text = " ".join(words + [_FILLERS[lang][filler_idx]])
                rows.append({"id": f"{split}{i}", "text": text, "lang": lang, "topic": topic, "split": split})
    return pd.DataFrame(rows)


def build_dataset(cfg: dict) -> pd.DataFrame:
    set_seed(cfg["seed"])
    src = cfg["data"]["source"]
    raw = {"massive": _load_massive, "csv": _load_csv, "smoke": make_smoke}[src](cfg)
    raw = raw[raw["lang"].isin(cfg["data"]["languages"])].copy()
    raw["text"] = raw["text"].astype(str).str.strip()
    raw = raw[raw["text"].str.len() > 0]

    rng = np.random.default_rng(cfg["seed"])
    parts = []
    for split, n in (("train", cfg["data"]["n_ids_train"]), ("test", cfg["data"]["n_ids_test"])):
        s = raw[raw["split"] == split]
        # keep only ids present in *all* languages -> perfectly parallel sample
        counts = s.groupby("id")["lang"].nunique()
        full_ids = counts[counts == len(cfg["data"]["languages"])].index.to_numpy()
        chosen = rng.choice(np.sort(full_ids), size=min(n, len(full_ids)), replace=False)
        parts.append(s[s["id"].isin(chosen)])
    df = pd.concat(parts, ignore_index=True)
    df["uid"] = df["id"] + "_" + df["lang"]
    df = df.drop_duplicates("uid").sort_values(["split", "id", "lang"]).reset_index(drop=True)
    out = Path(cfg["paths"]["data"], "messages.csv")
    df[COLUMNS].to_csv(out, index=False)
    print(f"[data] {len(df)} messages -> {out}")
    print(df.groupby(["split", "lang"]).size().unstack())
    return df[COLUMNS]


def load_messages(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(Path(cfg["paths"]["data"], "messages.csv"), dtype={"id": str}, keep_default_na=False)
