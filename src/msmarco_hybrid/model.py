from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


class BiEncoder(nn.Module):
    def __init__(self, model_name: str, shared_weights: bool = True) -> None:
        super().__init__()
        self.query_encoder = AutoModel.from_pretrained(model_name)
        if shared_weights:
            self.doc_encoder = self.query_encoder
        else:
            self.doc_encoder = AutoModel.from_pretrained(model_name)

    def encode_queries(self, **inputs: torch.Tensor) -> torch.Tensor:
        outputs = self.query_encoder(**inputs)
        attention_mask = inputs["attention_mask"]
        emb = _mean_pool(outputs.last_hidden_state, attention_mask)
        return nn.functional.normalize(emb, p=2, dim=-1)

    def encode_docs(self, **inputs: torch.Tensor) -> torch.Tensor:
        outputs = self.doc_encoder(**inputs)
        attention_mask = inputs["attention_mask"]
        emb = _mean_pool(outputs.last_hidden_state, attention_mask)
        return nn.functional.normalize(emb, p=2, dim=-1)
