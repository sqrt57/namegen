import torch
from torch import nn
import torch.nn.functional as F

from namegen.dataset import Batch
from namegen.tokenizer import CharTokenizer

def generate(data: Batch, tokenizer: CharTokenizer, model: nn.Module, N=20, T=1, max_len=100):
    model.eval()
    context_size: int = model.context_size()
    x = torch.zeros(N, 1, dtype=torch.int64)
    for i in range(max_len):
        x_win = x[:, -context_size:] if x.shape[1] >= context_size else x
        logits = model(x_win)
        logits = logits[:, -1, :]
        probabilities = F.softmax(logits / T, dim=1)
        next = torch.multinomial(probabilities, 1)
        x = torch.cat((x, next), dim=1)
        if (x[:,1:] == 0).any(dim=1).all(dim=0).item():
            break
    result = []
    for n in range(N):
        row = x[n, 1:].tolist()
        if 0 in row:
            row = row[:row.index(0)]
        word = tokenizer.indices_to_str(row)
        result.append(word)
    return result


def calculate_loss(data: Batch, model: nn.Module):
    model.eval()
    with torch.no_grad():
        loss_fn = nn.CrossEntropyLoss(ignore_index=-1)
        pred = model(data.features)
        return loss_fn(pred.flatten(0, 1), data.labels.flatten(0, 1))
