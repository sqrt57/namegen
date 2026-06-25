from collections import namedtuple
from functools import cache
from pathlib import Path

import pandas as pd
import torch

from namegen.tokenizer import CharTokenizer

__all__ = [
    'Batch',
    'make_dataset',
    'uk_towns_and_counties',
]

def read_uk_towns(data_path):
    return pd.read_csv(Path(data_path) / 'raw' / 'uk-towns.csv', skipinitialspace=True)

def uk_towns_and_counties_list(data_path: str) -> list[str]:
    df = read_uk_towns(data_path)
    lst = pd.concat([df['Town'], df['County']]).str.lower().drop_duplicates().to_list()
    for sep in ['/', '(', ')']:
        result = []
        for s in lst:
            result.extend(s.split(sep))
        lst = result
    return sorted(list(set([s.strip() for s in result if s.strip() != ''])))


Batch = namedtuple("Batch", "features labels")

def make_dataset(strings: list[str], tokenizer: CharTokenizer) -> Batch:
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


@cache
def uk_towns_and_counties(data_path: str) -> tuple[Batch, CharTokenizer]:
    towns_and_counties = uk_towns_and_counties_list(data_path)
    tokenizer = CharTokenizer(towns_and_counties)
    return make_dataset(towns_and_counties, tokenizer), tokenizer
