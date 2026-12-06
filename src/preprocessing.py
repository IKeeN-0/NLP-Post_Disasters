"""Text preprocessing, severity label mapping, and dataset loading utilities."""

from pathlib import Path
import re
import pandas as pd

from src.config import DATASET_DIR

SEVERITY_MAP: dict[str, str] = {
    "injured_or_dead_people": "Critical",
    "missing_and_found_people": "Critical",
    "requests_or_needs": "Critical",
    "infrastructure_and_utilities_damage": "High",
    "displaced_and_evacuations": "High",
    "response_efforts": "High",
    "caution_and_advice": "Medium",
    "donation_and_volunteering": "Medium",
    "affected_individual": "Medium",
    "not_humanitarian": "Low",
    "sympathy_and_support": "Low",
}


def map_severity(label: str) -> str:
    """Map a CrisisBench class_label to a 4-tier severity level."""
    if label is None or pd.isna(label) or label not in SEVERITY_MAP:
        raise ValueError(f"Unknown or null class_label: {label!r}")
    return SEVERITY_MAP[label]


def clean_text(text: str) -> str:
    """Normalize bilingual EN/TH post text while preserving Thai diacritics and hashtag words."""
    if text is None or pd.isna(text):
        return ""
    cleaned = str(text).lower()
    cleaned = re.sub(r"http\S+|www\S+|https\S+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\@[\w\u0E00-\u0E7F]+", "", cleaned)
    cleaned = cleaned.replace("#", "")
    cleaned = re.sub(r"[^\w\s\u0E00-\u0E7F]", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


_HAS_THAI_RE = re.compile(r"[฀-๿]")
_LATIN_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def thai_english_tokenizer(text: str) -> list[str]:
    """Bilingual tokenizer: PyThaiNLP (newmm) for Thai, regex for Latin words.

    TfidfVectorizer's default token_pattern treats Thai vowel/tone marks as
    separators, so "ช่วยด้วย ติดอยู่" became ['วยด', 'วย', 'ดอย']. Must be a module-level
    function so joblib can pickle the fitted vectorizer.
    """
    if not _HAS_THAI_RE.search(text):
        return [t for t in _LATIN_TOKEN_RE.findall(text) if len(t) > 1]
    from pythainlp.tokenize import word_tokenize

    tokens: list[str] = []
    for tok in word_tokenize(text, engine="newmm", keep_whitespace=False):
        tok = tok.strip()
        if not tok:
            continue
        if _HAS_THAI_RE.search(tok):
            tokens.append(tok)
        else:
            tokens.extend(t for t in _LATIN_TOKEN_RE.findall(tok) if len(t) > 1)
    return tokens


def strip_event_prefix(text) -> str:
    """Remove the event name that event_aware_* files prepend to every post.

    e.g. "None Staff at our feeding centre..." / "earthquake Buildings collapsed...".
    Real users never type this token; training on it inflates test scores and makes
    the model lean on a feature that is absent at inference time.
    """
    if text is None or (not isinstance(text, str) and pd.isna(text)):
        return ""
    parts = str(text).split(maxsplit=1)
    return parts[1] if len(parts) == 2 else ""


def resolve_dataset_dir() -> Path:
    """Locate the CrisisBench data directory."""
    candidates = [
        DATASET_DIR,
        Path("Dataset") / "crisis_datasets_benchmarks_v1.0" / "data",
        Path("crisis_datasets_benchmarks_v1.0") / "data",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not locate CrisisBench data directory (expected at '{DATASET_DIR}')."
    )


def load_dataset_splits(apply_preprocessing: bool = True) -> dict[str, pd.DataFrame]:
    """Load EN/TH train, dev, and test splits, deduplicating train/dev ID overlap."""
    data_dir = resolve_dataset_dir()
    en_dir = data_dir / "event_aware_en"
    th_dir = data_dir / "event_aware_th"

    splits = {
        "train_en": pd.read_csv(
            en_dir / "crisis_consolidated_humanitarian_filtered_lang_en_w_event_info_train.tsv",
            sep="\t",
        ),
        "dev_en": pd.read_csv(
            en_dir / "crisis_consolidated_humanitarian_filtered_lang_en_w_event_info_dev.tsv",
            sep="\t",
        ),
        "test_en": pd.read_csv(
            en_dir / "crisis_consolidated_humanitarian_filtered_lang_en_w_event_info_test.tsv",
            sep="\t",
        ),
        "train_th": pd.read_csv(
            th_dir / "crisis_consolidated_humanitarian_filtered_lang_th_w_event_info_train.tsv",
            sep="\t",
        ),
        "dev_th": pd.read_csv(
            th_dir / "crisis_consolidated_humanitarian_filtered_lang_th_w_event_info_dev.tsv",
            sep="\t",
        ),
        "test_th": pd.read_csv(
            th_dir / "crisis_consolidated_humanitarian_filtered_lang_th_w_event_info_test.tsv",
            sep="\t",
        ),
    }

    for df in splits.values():
        df["text"] = df["text"].apply(strip_event_prefix)

    splits["dev_en"] = splits["dev_en"][~splits["dev_en"]["id"].isin(splits["train_en"]["id"])].copy()
    splits["dev_th"] = splits["dev_th"][~splits["dev_th"]["id"].isin(splits["train_th"]["id"])].copy()

    # After removing the prefix, the same post can appear in train and dev/test
    # (retweets / cross-event duplicates). Drop those rows from train to avoid leakage.
    for lang in ("en", "th"):
        held_out = set(splits[f"dev_{lang}"]["text"].str.strip()) | set(splits[f"test_{lang}"]["text"].str.strip())
        train = splits[f"train_{lang}"]
        splits[f"train_{lang}"] = train[~train["text"].str.strip().isin(held_out)].copy()

    splits["train"] = pd.concat([splits["train_en"], splits["train_th"]], ignore_index=True)
    splits["dev"] = pd.concat([splits["dev_en"], splits["dev_th"]], ignore_index=True)
    splits["test"] = pd.concat([splits["test_en"], splits["test_th"]], ignore_index=True)

    if apply_preprocessing:
        for df in splits.values():
            df["severity"] = df["class_label"].apply(map_severity)
            df["cleaned_text"] = df["text"].apply(clean_text)

    return splits
