"""โหลดชุดข้อมูล CrisisBench (humanitarian, event-aware) ภาษาอังกฤษ + ไทย"""
from __future__ import annotations

import pandas as pd

from .config import DATA_DIR
from .preprocess import map_severity, strip_event_prefix

SPLITS = ("train", "dev", "test")
LANGS = ("en", "th")


def split_path(lang: str, split: str):
    return (
        DATA_DIR
        / f"event_aware_{lang}"
        / f"crisis_consolidated_humanitarian_filtered_lang_{lang}_w_event_info_{split}.tsv"
    )


def load_split(lang: str, split: str) -> pd.DataFrame:
    """คืน DataFrame ที่มีคอลัมน์ text (ตัดชื่อเหตุการณ์นำหน้าแล้ว), class_label, severity, lang"""
    df = pd.read_csv(split_path(lang, split), sep="\t")
    df["text_with_event"] = df["text"]
    df["text"] = df["text"].map(strip_event_prefix)
    df["severity"] = df["class_label"].map(map_severity)
    df["lang"] = lang
    return df


def load_all() -> dict[tuple[str, str], pd.DataFrame]:
    return {(lang, split): load_split(lang, split) for lang in LANGS for split in SPLITS}


def combined(data: dict, split: str) -> pd.DataFrame:
    return pd.concat([data[(lang, split)] for lang in LANGS], ignore_index=True)


def drop_overlap(train: pd.DataFrame, *others: pd.DataFrame) -> pd.DataFrame:
    """ตัดข้อความใน train ที่ซ้ำกับ dev/test ออก (กันข้อมูลรั่ว)"""
    seen = set()
    for df in others:
        seen.update(df["text"].str.strip().str.lower())
    mask = ~train["text"].str.strip().str.lower().isin(seen)
    return train[mask].reset_index(drop=True)
