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


class ChemBertaModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg.checkpoint,
        )
        self.encoder = AutoModel.from_pretrained(
            cfg.checkpoint,
        ).to(device)

        self.encoder.requires_grad_(not cfg.freeze_encoder)
        self.readout = build_readout(
            readout, self.encoder.config.hidden_size, n_targets
        ).to(self.encoder.device)

    @property
    def device(self):
        return self.encoder.device

    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_encoder:
            self.encoder.eval()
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
                {"params": list(self.encoder.parameters()), "lr": self.cfg.encoder_lr}
            )
        return groups
    
    def set_epoch(self, epoch):
        if self.cfg.freeze_encoder:
            return
        if epoch <= self.cfg.no_warmup_epochs:
            self.encoder.requires_grad_(False)
        else: 
            self.encoder.requires_grad_(True)

    def forward(self, batch):
        ids, masks = batch["ids"].to(self.device), batch["mask"].to(self.device)
        encoder_output = self.encoder(input_ids=ids, attention_mask=masks)
        last_hidden_state = encoder_output.last_hidden_state
        if self.cfg.pooling == "masked_mean":
            masks = masks.unsqueeze(-1).to(last_hidden_state.dtype)  # for broadcasting
            masked_mean = (
                (masks * last_hidden_state) / masks.sum(dim=1).unsqueeze(-1)
            ).sum(dim=1)
            readout_input = masked_mean
        elif self.cfg.pooling == "first_token":
            first_index = last_hidden_state[:, 0, :]
            readout_input = first_index
        elif self.cfg.pooling == "masked_max":
            masks = masks.unsqueeze(-1).bool()
            masked_max = (
                last_hidden_state.masked_fill(~masks, float("-inf"))
            ).max(dim=1).values
            readout_input = masked_max
        else:
            raise ValueError(
                f"cfg.pooling has to be masked_mean or first_token or masked_max but is {self.cfg.pooling}"
            )
        return self.readout(readout_input)
