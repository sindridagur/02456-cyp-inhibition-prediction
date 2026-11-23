"""Pretrained Chem-BERTa-2 model with a readout head from models/readouts.py."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from models.readouts import build_readout


class Encodings(Dataset):
    def __init__(self, id, mask, y):
        self.id, self.mask = (
            torch.tensor(id, dtype=torch.long),
            torch.tensor(mask, dtype=torch.long),
        )
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.id)

    def __getitem__(self, i):
        return {"ids": self.id[i], "mask": self.mask[i], "y": self.y[i]}


class ChemBertaDualModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg.checkpoint_mtr,
        )
        self.encoders = nn.ModuleList([
            AutoModel.from_pretrained(cfg.checkpoint_mtr),
            AutoModel.from_pretrained(cfg.checkpoint_mlm),
        ]).to(device)

        self.encoders.requires_grad_(not cfg.freeze_encoder)
        dim = sum(e.config.hidden_size for e in self.encoders)
        self.readout = build_readout(
            readout, dim, n_targets
        ).to(device)

    @property
    def device(self):
        return self.encoders[0].device

    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_encoder:
            self.encoders.eval()
        return self

    def fit_preprocessing(self, train):
        pass

    def loader(self, frame, targets, batch_size, shuffle=False):
        tokenizer_output = self.tokenizer(frame.SMILES.tolist(), padding=True)
        ids = tokenizer_output["input_ids"]
        masks = tokenizer_output["attention_mask"]
        y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)
        return DataLoader(
            Encodings(ids, masks, y), batch_size=batch_size, shuffle=shuffle
        )

    def param_groups(self):
        groups = [
            {"params": list(self.readout.parameters()), "lr": self.cfg.readout_lr}
        ]
        if not self.cfg.freeze_encoder:
            groups.append(
                {"params": list(self.encoders.parameters()), "lr": self.cfg.encoder_lr}
            )
        return groups
    
    def set_epoch(self, epoch):
        if self.cfg.freeze_encoder:
            return
        if epoch <= self.cfg.no_warmup_epochs:
            self.encoders.requires_grad_(False)
        else: 
            self.encoders.requires_grad_(True)

    def pool(self, last_hidden_state, masks):
        if self.cfg.pooling == "masked_mean":
            m = masks.unsqueeze(-1).to(last_hidden_state.dtype)
            return (m * last_hidden_state).sum(dim=1) / m.sum(dim=1)
        if self.cfg.pooling == "first_token":
            return last_hidden_state[:, 0, :]
        raise ValueError(
            f"cfg.pooling has to be masked_mean or first_token but is {self.cfg.pooling}"
        )

    def forward(self, batch):
        ids = batch["ids"].to(self.device)
        masks = batch["mask"].to(self.device)
        pooled = []
        for encoder in self.encoders:
            hidden = encoder(input_ids=ids, attention_mask=masks).last_hidden_state
            pooled.append(self.pool(hidden, masks))
        return self.readout(torch.cat(pooled, dim=-1))
