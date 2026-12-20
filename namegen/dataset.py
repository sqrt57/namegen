import random
from collections import namedtuple
from functools import cache
from pathlib import Path

import pandas as pd
import torch

from namegen.tokenizer import CharTokenizer

__all__ = [
    'Batch',
    'Dataset',
    'make_batch',
    'split_names',
    'uk_towns_and_counties',
    'uk_towns_and_counties_split',
]

def uk_towns_and_counties_list(data_path: str) -> list[str]:
    df = pd.read_csv(Path(data_path) / 'raw' / 'uk-towns.csv', skipinitialspace=True)
    lst = pd.concat([df['Town'], df['County']]).str.lower().drop_duplicates().to_list()
    for sep in ['/', '(', ')']:
        result = []
        for s in lst:
            result.extend(s.split(sep))
        lst = result
    return sorted(list(set([s.strip() for s in result if s.strip() != ''])))


Batch = namedtuple("Batch", "features labels")
Dataset = namedtuple("Dataset", "train test tokenizer")

def make_batch(strings: list[str], tokenizer: CharTokenizer) -> Batch:
    max_len = max((len(s) for s in strings), default=0)
    features = []
    labels = []
    for s in strings:
        line = torch.tensor(tokenizer.str_to_indices(s), dtype=torch.int64)
        features_line = torch.zeros(max_len + 1, dtype=torch.int64)
        labels_line = torch.zeros(max_len + 1, dtype=torch.int64)
        features_line[1:1+len(line)] = line
        labels_line[:len(line)] = line
        labels_line[len(line)+1:] = -1
        features.append(features_line)
        labels.append(labels_line)
    if not features:
        return Batch(torch.zeros(0, max_len + 1, dtype=torch.int64),
                     torch.zeros(0, max_len + 1, dtype=torch.int64))
    return Batch(torch.stack(features), torch.stack(labels))


class InfiniteDataLoader:
    def __init__(self, data: Batch, batch_size: int, device='cpu'):
        self.features = data.features.to(device=device)
        self.labels = data.labels.to(device=device)
        self.batch_size = batch_size
        self.ones = torch.ones(data.features.shape[0], device=device)

    def next(self) -> Batch:
        ix = torch.multinomial(self.ones, self.batch_size)
        return Batch(self.features[ix], self.labels[ix])


def split_names(
    names: list[str],
    train_frac: float = 0.9,
    seed: int | None = None,
) -> tuple[list[str], list[str]]:
    if seed is None:
        seed = random.randrange(2**32)
    rng = random.Random(seed)
    shuffled = list(names)
    rng.shuffle(shuffled)
    n_train = round(len(shuffled) * train_frac)
    return shuffled[:n_train], shuffled[n_train:]


@cache
def uk_towns_and_counties(data_path: str) -> tuple[Batch, CharTokenizer]:
    towns_and_counties = uk_towns_and_counties_list(data_path)
    tokenizer = CharTokenizer(towns_and_counties)
    return make_batch(towns_and_counties, tokenizer), tokenizer


def uk_towns_and_counties_split(
    data_path: str,
    train_frac: float = 0.9,
    seed: int | None = None,
) -> Dataset:
    names = uk_towns_and_counties_list(data_path)
    train_names, test_names = split_names(names, train_frac, seed)
    tokenizer = CharTokenizer(train_names)
    return Dataset(make_batch(train_names, tokenizer), make_batch(test_names, tokenizer), tokenizer)
