"""Pretrained Atom-JEPA encoder with a readout head from models/readouts.py."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from atom_jepa import AtomJEPA
from models.readouts import build_readout


class Conformers(Dataset):
    def __init__(self, frame, folder, targets):
        self.frame, self.folder = frame.reset_index(drop=True), folder
        self.y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        with np.load(self.folder / f'{self.frame.iloc[i].key}.npz') as d:
            return {'atomic_numbers': torch.tensor(d['z'], dtype=torch.long),
                    'node_coordinates': torch.tensor(d['pos'], dtype=torch.float32),
                    'y': torch.tensor(self.y[i])}


class AtomJEPAModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.cfg, self.folder = cfg, data_dir / 'conformers'
        self.encoder = AtomJEPA.from_pretrained(cfg.checkpoint, device=device,
                                                precision=cfg.precision, cuequivariance=False)
        # Code added to initially freeze the encoder for some amount of epochs, if specified in the config.
        # How many epochs to freeze, if not set, set to 0 (no freezing)
        self.freeze_epochs = cfg.get('freeze_encoder_epochs', 0)
        # Error if freeze_epochs is negative
        if self.freeze_epochs < 0:
            raise ValueError("freeze_encoder_epochs must be >= 0.")
        self._encoder_frozen = None
        self.update_encoder_freeze_state(1)
        self.readout = build_readout(readout, self.encoder.embedding_dim, n_targets).to(self.encoder.device)

    @property
    def device(self):
        return self.encoder.device

    # Method added to set the encoder freeze state for each epoch
    def update_encoder_freeze_state(self, epoch):
        # Set the encoder freeze state if we have a fully frozen encoder or if we are in the freezing stage (epoch <= freeze_epochs)
        freeze_for_whole_run = self.cfg.freeze_encoder
        in_freezing_stage = epoch <= self.freeze_epochs
        frozen = freeze_for_whole_run or in_freezing_stage

        # If the frozen state is the same, do nothing
        if frozen == self._encoder_frozen:
            return
        # Methods moved here to set the encoder freeze state, so that it can be called from the training loop in finetune.py
        self.encoder.requires_grad_(not frozen)
        self.encoder.set_grad_checkpointing(not frozen)
        self._encoder_frozen = frozen
        if frozen:
            self.encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        # Check if the encoder is currently frozen
        if self._encoder_frozen:
            self.encoder.eval()
        return self

    def fit_preprocessing(self, train):
        pass

    def loader(self, frame, targets, batch_size, shuffle=False):
        return DataLoader(Conformers(frame, self.folder, targets), batch_size=batch_size,
                          shuffle=shuffle, collate_fn=self.encoder.collate, num_workers=0)

    def param_groups(self):
        groups = [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        if not self.cfg.freeze_encoder:
            groups.append({'params': list(self.encoder.parameters()), 'lr': self.cfg.encoder_lr})
        return groups

    def forward(self, batch):
        return self.readout(self.encoder(batch))  # Differentiable forward; do NOT use encoder.embed().
