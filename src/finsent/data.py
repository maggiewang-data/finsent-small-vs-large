"""Load and split the Financial PhraseBank (Malo et al., 2014).

The corpus is ~4,800 sentences from English financial news, each labeled
positive / neutral / negative by 5-8 annotators. It ships in four versions by
annotator agreement: 50%, 66%, 75% and 100% ("AllAgree").

We default to 66Agree. AllAgree is too easy (strong models score ~97%), so it
cannot separate models; 50Agree has many labels the annotators themselves
disagreed on, so "errors" there are partly label noise.
"""
from __future__ import annotations

import io
import random
import zipfile
from dataclasses import dataclass
from pathlib import Path

LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}

AGREEMENT_FILES = {
    "50": "Sentences_50Agree.txt",
    "66": "Sentences_66Agree.txt",
    "75": "Sentences_75Agree.txt",
    "all": "Sentences_AllAgree.txt",
}

HF_REPO = "takala/financial_phrasebank"
HF_ZIP = "data/FinancialPhraseBank-v1.0.zip"


@dataclass(frozen=True)
class Example:
    text: str
    label: int  # index into LABELS


def parse_phrasebank_lines(raw: str) -> list[Example]:
    """Each line is `sentence@label`. The sentence itself may contain '@',
    so split on the LAST '@' only."""
    examples: list[Example] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or "@" not in line:
            continue
        text, label = line.rsplit("@", 1)
        label = label.strip().lower()
        if label not in LABEL2ID:
            continue
        examples.append(Example(text=text.strip(), label=LABEL2ID[label]))
    return examples


def dedupe(examples: list[Example]) -> list[Example]:
    """The corpus repeats a few sentences. A duplicate in both train and test
    would leak the answer, so keep the first copy of each sentence."""
    seen: set[str] = set()
    out: list[Example] = []
    for ex in examples:
        key = ex.text.lower()
        if key not in seen:
            seen.add(key)
            out.append(ex)
    return out


def load_phrasebank(agreement: str = "66", cache_dir: str | Path = "data") -> list[Example]:
    """Download the official zip from the Hugging Face Hub once, then read
    the chosen agreement file. (Raw file download, not the `datasets` loading
    script, which newer `datasets` versions no longer run.)"""
    from huggingface_hub import hf_hub_download

    if agreement not in AGREEMENT_FILES:
        raise ValueError(f"agreement must be one of {list(AGREEMENT_FILES)}")
    path = hf_hub_download(HF_REPO, HF_ZIP, repo_type="dataset", cache_dir=str(cache_dir))
    with zipfile.ZipFile(path) as zf:
        name = next(n for n in zf.namelist() if n.endswith(AGREEMENT_FILES[agreement]))
        raw = io.TextIOWrapper(zf.open(name), encoding="latin-1").read()
    return dedupe(parse_phrasebank_lines(raw))


def stratified_split(
    examples: list[Example], train: float = 0.7, val: float = 0.15, seed: int = 13
) -> tuple[list[Example], list[Example], list[Example]]:
    """Split each class separately so train/val/test keep the same label mix.
    The seed makes the split identical on every run and every machine."""
    rng = random.Random(seed)
    by_label: dict[int, list[Example]] = {}
    for ex in examples:
        by_label.setdefault(ex.label, []).append(ex)
    tr, va, te = [], [], []
    for label in sorted(by_label):
        group = by_label[label][:]
        rng.shuffle(group)
        n_tr = round(len(group) * train)
        n_va = round(len(group) * val)
        tr += group[:n_tr]
        va += group[n_tr : n_tr + n_va]
        te += group[n_tr + n_va :]
    for part in (tr, va, te):
        rng.shuffle(part)
    return tr, va, te


def subsample(examples: list[Example], fraction: float, seed: int = 13) -> list[Example]:
    """Stratified subsample of the TRAINING set for the learning curve."""
    if fraction >= 1.0:
        return list(examples)
    part, _, _ = stratified_split(examples, train=fraction, val=0.0, seed=seed)
    return part
