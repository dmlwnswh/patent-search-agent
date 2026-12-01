"""Shared defaults for live BM25 and Pi tool retrieval."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = ROOT / 'data/corpus/patents.jsonl'
BM25_CONFIG = {'k1': 1.2, 'b': 0.75, 'tokenizer': 'mixed'}


def corpus_path():
    path = Path(os.environ.get('PATENT_CORPUS', str(DEFAULT_CORPUS)))
    return path if path.is_absolute() else ROOT / path
