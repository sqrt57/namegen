# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %%
import sys

sys.path.append("..")

# %%
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
from torch import nn
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity, record_function

from namegen.dataset import uk_towns_and_counties_split, InfiniteDataLoader
from namegen.modeling.model import BigramsModel, OneLayerBigramModel, EmbeddingMLP, RNN, LSTM
from namegen.modeling.train import train_bigram_model, Trainer, Hyper, Result
from namegen.modeling.predict import generate, calculate_loss


# %%
device = torch.accelerator.current_accelerator().type
# device = "cpu"
print(f"Using {device} device")

# %%
split = uk_towns_and_counties_split('../data', seed=0)
dataset, tokenizer = split.train, split.tokenizer

# %%
optimizer = torch.optim.AdamW
seed = 489044167
hyper = [
    Hyper(name='baseline', context_size=1, batch_size=32, nsteps=3000, lr=1e-3, optimizer=optimizer, seed=seed,
         model=OneLayerBigramModel),
    Hyper(name='MLP', context_size=3, batch_size=32, nsteps=3000, lr=1e-3, optimizer=optimizer, seed=seed,
         model=EmbeddingMLP, model_kwargs={ 'nembedding': 2, 'nhidden': 50 }),
    Hyper(name='MLP big', context_size=8, batch_size=32, nsteps=3000, lr=1e-3, optimizer=optimizer, seed=seed,
         model=EmbeddingMLP, model_kwargs={ 'nembedding': 8, 'nhidden': 400 }),
    Hyper(name='RNN', context_size=3, batch_size=128, nsteps=3000, lr=1e-3, optimizer=optimizer, seed=seed,
         model=RNN, model_kwargs={ 'nembedding': 2, 'nstate': 50 }),
    Hyper(name='RNN big', context_size=8, batch_size=128, nsteps=3000, lr=1e-3, optimizer=optimizer, seed=seed,
         model=RNN, model_kwargs={ 'nembedding': 8, 'nstate': 400 }),
    Hyper(name='LSTM', context_size=3, batch_size=128, nsteps=3000, lr=1e-3, optimizer=optimizer, seed=seed,
         model=LSTM, model_kwargs={ 'nembedding': 2, 'nstate': 50 }),
    Hyper(name='LSTM big', context_size=8, batch_size=128, nsteps=3000, lr=1e-3, optimizer=optimizer, seed=seed,
         model=LSTM, model_kwargs={ 'nembedding': 8, 'nstate': 400 }),
]

# %%
trainer = Trainer(split, device=device)

# %%
results = []
for h in hyper:
    results.append(trainer.run_scenario(h))

# %%
for r in results:
    npars = sum(p.numel() for p in r.model.parameters())
    print(f"model={r.hyper.model.__name__} {npars=}")

# %%
fig, ax1 = plt.subplots(1, 1, figsize=(5,  4))

for result in results:
    ax1.plot(result.steps, result.train_metrics['loss'], label=result.hyper.name)
ax1.set_xlabel("Steps")
ax1.set_title("Train accuracy")
ax1.grid(True)
ax1.legend()

plt.plot()

# %%
for r in results:
    print(f"{r.hyper.name}: train={calculate_loss(dataset, r.model):.4f} test={r.test_loss:.4f}")

# %%
seed = 649431853

df = pd.DataFrame()

for r in results:
    torch.random.manual_seed(seed)
    df[r.hyper.name] = generate(dataset, tokenizer, r.model)

df

# %%
model = results[-1].model

df = pd.DataFrame()
for T in [0.1, 0.5, 0.9, 1.0, 1.1, 1.2, 1.5]:
    name = f"{T:.2}"
    torch.random.manual_seed(seed)
    df[name] = generate(dataset, tokenizer, model, T=T)

df

# %%
model = results[-2].model
results[-2].hyper.name

# %%
for name, p in model.named_parameters():
    print(name, p.shape)

# %%
model.emb.weight.shape

# %%
x = model.emb.weight[:,0].tolist()
y = model.emb.weight[:,1].tolist()
plt.scatter(x, y)

for i in range(tokenizer.dict_size()):
    plt.annotate(tokenizer.alphabet[i], (x[i], y[i]))

# %%
