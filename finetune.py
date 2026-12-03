#!/usr/bin/env python3
"""Fine-tune one model (Atom-JEPA or a baseline) for regression OR classification.

Configured with Hydra (conf/), e.g. python finetune.py model=morgan_mlp task=classification"""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random

import hydra
from hydra.core.hydra_config import HydraConfig
import numpy as np
from omegaconf import OmegaConf
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import matthews_corrcoef, mean_absolute_error, r2_score, roc_auc_score, average_precision_score
from models import MODELS
from models.gbm import LightGBMModel
from prepare_data import REG, CLS


def masked_loss(pred, y, task, mean, std, weight_BCE, class_loss_weight=1.0, regression_loss="mse"):
    hinge_loss_bool = (y.shape[1] > pred.shape[1])
    y_conf_low, y_conf_high = y[:, pred.shape[1]:pred.shape[1] + len(REG)], y[:, pred.shape[1] + len(REG):]
    if hinge_loss_bool:
        y_conf_low_std, y_conf_high_std = (y_conf_low - mean[:4])/std[:4], (y_conf_high - mean[:4])/std[:4]
    y = y[:, :pred.shape[1]]
    mask = torch.isfinite(y)
    if not mask.any():
        return None
    # Index BEFORE applying the loss: multiplying NaN losses by zero is not safe.
    if task == 'regression':
        if hinge_loss_bool:
            loss = torch.sum(torch.clamp(y_conf_low_std[mask]-pred[mask], min=0) + torch.clamp(pred[mask] - y_conf_high_std[mask], min=0))
            loss = loss/mask.sum()
            return loss 
        elif regression_loss == "mae":
            loss = nn.functional.l1_loss(pred[mask], ((y - mean) / std)[mask])
            return loss
        return nn.functional.mse_loss(pred[mask], ((y - mean) / std)[mask])
    elif task == "reg-and-classification":
        y_tilde = (y-mean)/std
        if hinge_loss_bool:
            reg_loss = torch.sum(torch.clamp(y_conf_low_std[mask[:, :4]]-pred[:, :4][mask[:, :4]], min=0) + torch.clamp(pred[:, :4][mask[:, :4]] - y_conf_high_std[mask[:, :4]], min=0))
        else:
            reg_loss = nn.functional.mse_loss(pred[:, :4][mask[:, :4]], y_tilde[:, :4][mask[:, :4]], reduction = "sum")
        class_loss = nn.functional.binary_cross_entropy_with_logits(pred[:,4:6][mask[:, 4:6]], y[:,4:6][mask[:, 4:6]], reduction="sum", pos_weight=weight_BCE.expand_as(y[:, 4:6])[mask[:,4:6]])
        return (reg_loss + class_loss_weight * class_loss) / mask.sum()
    class_loss = nn.functional.binary_cross_entropy_with_logits(pred[mask], y[mask], reduction="sum", pos_weight=weight_BCE.expand_as(y)[mask])
    return class_loss/mask.sum()


def metrics(frame, predictions, targets, task):
    if task == "reg-and-classification":
        reg_metrics = metrics(frame, predictions[:, :4], targets=REG, task="regression")
        class_metrics = metrics(frame, predictions[:, [4, 5]], CLS, task="classification")
        return reg_metrics | class_metrics
    result = {}
    for j, target in enumerate(targets):
        y = frame[target].to_numpy(dtype=float)
        mask = np.isfinite(y)
        y, pred = y[mask], predictions[mask, j]
        if not len(y):
            result[target] = {'n': 0, ('ST-RAE' if task == 'regression' else 'MCC'): None}
            continue
        if task == 'regression':
            low = frame[target + '_conf_low'].to_numpy(dtype=float)[mask]
            high = frame[target + '_conf_high'].to_numpy(dtype=float)[mask]
            if not (np.isfinite(low).all() and np.isfinite(high).all() and (low <= high).all()):
                raise ValueError(f'Invalid credible intervals for {target}')
            distance = lambda p: np.maximum(low - p, 0) + np.maximum(p - high, 0)
            denom = distance(y.mean()).sum()
            result[target] = {'MAE': float(mean_absolute_error(y, pred)),
                              'R2': float(r2_score(y, pred)) if len(y) > 1 else None,
                              'ST-RAE': float(distance(pred).sum() / denom) if denom > 0 else None,
                              'n': len(y)}
        else:
            both = len(np.unique(y)) == 2
            result[target] = {'MCC': float(matthews_corrcoef(y, pred >= .5)),
                              'AUROC': float(roc_auc_score(y, pred)) if both else None,
                              'AP': float(average_precision_score(y, pred)) if both else None,
                              'n': len(y), 'positive_fraction': float(y.mean())}
    primary = 'ST-RAE' if task == 'regression' else 'MCC'
    scores = [result[t][primary] for t in targets]
    # Do not silently omit an endpoint when reporting a macro score.
    result['macro_' + primary] = (float(np.mean(scores))
        if all(s is not None and np.isfinite(s) for s in scores) else None)
    return result


@torch.no_grad()
def predict(model, loader, task, mean, std):
    model.eval()
    out = []
    for batch in loader:
        p = model(batch)
        if task == "regression":
            p = p*std + mean
        elif task == "reg-and-classification":
            p = p*std + mean
            p[:, [4,5]] = p[:, [4, 5]].sigmoid()
        else:
            p = p.sigmoid()
        out.append(p.float().cpu().numpy())
    values = np.concatenate(out)
    if not np.isfinite(values).all():
        raise RuntimeError('Nonfinite predictions')
    return values


def train_torch(cfg, train, val, targets, task, data, out):
    """Trains a torch model with the epoch loop; returns a function frame -> predictions."""
    if cfg.train.epochs < 1 or cfg.train.batch_size < 1:
        raise ValueError('epochs and batch_size must be positive')
    model = MODELS[cfg.model.type](cfg.model, cfg.readout, len(targets), data, cfg.device)
    model.fit_preprocessing(train)  # Feature scaling etc. is fitted on the training split ONLY.
    mean = torch.zeros(len(targets), device=model.device)
    std = torch.ones_like(mean)
    weight_BCE = torch.ones(len(CLS), device=model.device)
    if cfg.weighted_BCE and cfg.weighted_BCE != "positive":
        raise ValueError(f"Tried to pass cfg.weighted_BCE as {cfg.weighted_BCE} but it only allows 'positive'.")
    if task=="regression" and cfg.weighted_BCE:
        raise ValueError(f"Tried to pass cfg.weighted_BCE as {cfg.weighted_BCE} but it doesn't apply to regression.")
    if task == 'regression':
        # Fit scaling on the training fold ONLY, separately for each observed endpoint.
        mean = torch.tensor(train[targets].mean().to_numpy(), dtype=torch.float32, device=model.device)
        std = torch.tensor(train[targets].std(ddof=0).to_numpy(), dtype=torch.float32,
                           device=model.device).clamp_min(1e-6)
    elif task == "reg-and-classification":
        mean[0:4] = torch.tensor(train[REG].mean().to_numpy(), dtype=torch.float32, device=model.device)
        std[0:4] = torch.tensor(train[REG].std(ddof=0).to_numpy(), dtype=torch.float32,
                           device=model.device).clamp_min(1e-6)
        mean[4], mean[5] = 0, 0
        std[4], std[5] = 1,1
        if cfg.weighted_BCE == "positive":
            pos_class_rate = torch.tensor(train[CLS].mean().to_numpy(), dtype=torch.float32, device=model.device)
            weight_BCE = (1-pos_class_rate)/pos_class_rate
    elif task == "classification" and cfg.weighted_BCE == "positive":
        pos_class_rate = torch.tensor(train[CLS].mean().to_numpy(), dtype=torch.float32, device=model.device)
        weight_BCE = (1-pos_class_rate)/pos_class_rate
    batch_size = cfg.train.batch_size
    loader_columns = targets
    if cfg.hinge_loss_training and task=="classification":
        raise ValueError(f"Tried to make the loss on regression a hinge loss but task is {task}.")
    if cfg.hinge_loss_training:
        REG_conf_low = [f'{c}_pIC50_direct_inhibition_conf_low' for c in ['CYP1A2', 'CYP2C9', 'CYP2D6', 'CYP3A4']]
        REG_conf_high = [f'{c}_pIC50_direct_inhibition_conf_high' for c in ['CYP1A2', 'CYP2C9', 'CYP2D6', 'CYP3A4']]
        loader_columns = [*targets, *REG_conf_low, *REG_conf_high ]
    train_loader = model.loader(train, loader_columns, batch_size, shuffle=True)
    val_loader = model.loader(val, loader_columns, batch_size)
    optimizer = torch.optim.AdamW(model.param_groups(), weight_decay=cfg.train.weight_decay)
    best, best_class = float('inf'), float('inf')  # best represents regression if joint
    for epoch in range(1, cfg.train.epochs + 1):
        # If the model has the method update_encoder_freeze_state, use to set the encoder freeze state for this epoch.
        if hasattr(model, "update_encoder_freeze_state"):
            model.update_encoder_freeze_state(epoch)
        model.train()
        if hasattr(model, "set_epoch"):
            model.set_epoch(epoch)
        loss_sum, observed = 0., 0
        for batch in train_loader:
            y = batch['y'].to(model.device)
            loss = masked_loss(model(batch).float(), y, task, mean, std, weight_BCE, class_loss_weight=cfg.train.get("class_loss_weight", 1.0), regression_loss=cfg.get("regression_loss", "mse"))
            if loss is None:
                continue
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g['params']],
                                     cfg.train.grad_clip)
            optimizer.step()
            n = int(torch.isfinite(y).sum())
            loss_sum += loss.item() * n
            observed += n
        score = metrics(val, predict(model, val_loader, task, mean, std), targets, task)
        if task == "regression":
            selection = score["macro_ST-RAE"]
        elif task == "classification":
            selection = -score["macro_MCC"]
        else:
            selection = score["macro_ST-RAE"]
            selection_class = -score["macro_MCC"]
            

        if selection is None:
            raise ValueError('Validation metric undefined; check endpoint coverage and split')
        record = {'epoch': epoch, 'train_loss': loss_sum / observed, **score}
        with (out / 'history.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
        print(json.dumps(record), flush=True)
        if selection < best:
            best = selection
            torch.save({'model': model.state_dict(), 'mean': mean, 'std': std,
                        'epoch': epoch, 'config': cfg_dict(cfg)}, out / 'best.pt')
        if task == "reg-and-classification": 
            if selection_class < best_class:
                best_class = selection_class
                torch.save({'model': model.state_dict(), 'mean': mean, 'std': std,
                        'epoch': epoch, 'config': cfg_dict(cfg)}, out / 'best_class.pt')
    saved = torch.load(out / 'best.pt', map_location=model.device, weights_only=True)
    if task == "reg-and-classification":
        saved_class = torch.load(out / 'best_class.pt', map_location=model.device, weights_only=True)
    model.load_state_dict(saved['model'])
    mean, std = saved['mean'], saved['std']
    print(f'Best epoch: {saved["epoch"]}', flush=True)
    if task == "reg-and-classification":
        print(f'Best epoch for classification: {saved_class["epoch"]}', flush=True)
        model.load_state_dict(saved_class["model"])
        score_class = metrics(val, predict(model, val_loader, task, mean, std), targets, task)
        (out / 'validation_metrics_class.json').write_text(json.dumps(score_class, indent=2))
        model.load_state_dict(saved["model"])

    return lambda frame: predict(model, model.loader(frame, targets, batch_size), task, mean, std)


def cfg_dict(cfg):
    return OmegaConf.to_container(cfg, resolve=True)


@hydra.main(config_path='conf', config_name='config', version_base='1.3')
def main(cfg):
    if cfg.task not in ('regression', 'classification', "reg-and-classification"):
        raise ValueError(f'Unknown task {cfg.task!r}')
    out = Path(HydraConfig.get().runtime.output_dir)
    data = Path(cfg.data)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    task = cfg.task
    if task=="regression":
        targets = REG
    elif task=="classification":
        targets = CLS
    else:
        targets = [*REG, *CLS]
    
    train_all = pd.read_csv(data / task / 'train.csv')
    val_all = pd.read_csv(data / task / 'val.csv')
    if cfg.extra_data=="surrogate":
        if task != "regression":
            raise ValueError(f"Tried to train with surrogate data on something other than regression but surrogate data is only available for regression.")
        if not Path(f"{data}/regression/train_extra.csv").exists():
            raise ValueError(f"Tried to train with surrogate data but surrogate data not found in data/regression/train_extra.csv, run prepare_extra_data.sh first.")     
        train_extra = pd.read_csv(data/"regression"/"train_extra.csv")
        train_all = pd.concat([train_all, train_extra], ignore_index=True)
    elif cfg.extra_data == "pubchem":
        if task != "regression":
            raise ValueError(f"Tried to train with pubchem data on something other than regression but pubchem data is only available for regression.")
        if not Path(f"{data}/regression/train_pubchem.csv").exists():
            raise ValueError(f"Tried to train with pubchem data but pubchem data not found in data/regression/train_pubchem.csv, run prepare_pubchem_data.sh first.")     
        train_pubchem = pd.read_csv(data/"regression"/"train_pubchem.csv")
        train_all = pd.concat([train_all, train_pubchem], ignore_index=True)
    elif cfg.extra_data is not None:
        raise ValueError(f"Extra data dial set to {cfg.extra_data} but can only be surrogate, pubchem or null")

    frame = pd.concat([train_all, val_all], ignore_index=True)
    train = train_all[train_all[targets].notna().any(axis=1)].copy()
    val = val_all[val_all[targets].notna().any(axis=1)].copy()
    if not len(train) or not len(val):
        raise ValueError('Empty train or validation set')
    if set(train_all.canonical_smiles) & set(val_all.canonical_smiles):
        raise ValueError('Exact molecule leakage between train and validation')
    for t in targets:
        if not train[t].notna().any() or not val[t].notna().any():
            raise ValueError(f'Missing train/validation labels for {t}')
        if t in CLS:
            if not set(frame[t].dropna()).issubset({0, 1}):
                raise ValueError(f'Nonbinary labels: {t}')
            if train[t].nunique() != 2 or val[t].nunique() != 2:
                raise ValueError(f'{t} needs both classes in train and validation; revise split')
    config = cfg_dict(cfg)
    packages = ['torch', 'atom-jepa', 'rdkit', 'numpy', 'pandas', 'scikit-learn', 'hydra-core',
                'descriptastorus', 'lightgbm']
    config.update(targets=targets, output_dir=str(out),
                  versions={k: importlib.metadata.version(k) for k in packages},
                  preparation=json.loads((data / 'manifest.json').read_text()),
                  split_sha256={name: hashlib.sha256((data / task / f'{name}.csv').read_bytes()).hexdigest()
                                for name in ['train', 'val', 'test']})
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    frame[['Molecule_Name', 'key', 'split']].to_csv(out / 'split.csv', index=False)
    # Sanity baseline fitted on training labels only.
    baseline = np.tile(train[targets].mean().to_numpy(), (len(val), 1))
    (out / 'baseline_metrics.json').write_text(json.dumps(metrics(val, baseline, targets, task), indent=2))
    if cfg.model.type == 'lightgbm':
        model = LightGBMModel(cfg.model, data, cfg.seed)
        best = model.fit(train, val, targets, task, out)
        (out / 'best_iterations.json').write_text(json.dumps(best, indent=2))
        predict_frame = model.predict
    else:
        predict_frame = train_torch(cfg, train, val, targets, task, data, out)
    validation_predictions = predict_frame(val)
    (out / 'validation_metrics.json').write_text(json.dumps(metrics(val, validation_predictions, targets, task), indent=2))
    vp = val[['SMILES', 'Molecule_Name']].copy()
    vp[targets] = validation_predictions
    vp.to_csv(out / 'validation_predictions.csv', index=False)
    # Only now load and evaluate the held-out labelled test split.
    test = pd.read_csv(data / task / 'test.csv')
    if not len(test):
        raise ValueError('Empty test set')
    if set(frame.canonical_smiles) & set(test.canonical_smiles):
        raise ValueError('Exact molecule leakage into the test split')
    predictions = predict_frame(test)
    test_scores = metrics(test, predictions, targets, task)
    (out / 'test_metrics.json').write_text(json.dumps(test_scores, indent=2))
    # Classification exports probabilities; metrics use a fixed 0.5 threshold.
    output = test[['SMILES', 'Molecule_Name']].copy()
    output[targets] = predictions
    output.to_csv(out / 'test_predictions.csv', index=False)
    print(f'Held-out test metrics: {test_scores}')

if __name__ == '__main__':
    main()
