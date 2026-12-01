"""
train.py
Training Loop with AdamW, Weighted CrossEntropyLoss (Smoothed Square-Root Class Weights),
ReduceLROnPlateau Scheduler, Early Stopping (on Val Macro-F1), and Best Checkpoint Saving.
Extracted from Kaggle Notebook: 05_baselines_and_fusion.ipynb (Tasks T15-T16).
"""

import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def train_model(model: nn.Module, data_splits: dict, class_weights: torch.Tensor,
                device: torch.device, epochs: int = 25, batch_size: int = 256,
                lr: float = 5e-4, weight_decay: float = 1e-2, label_smoothing: float = 0.0,
                patience: int = 6, save_path: str = 'best_model.pth'):
    """
    Huấn luyện mô hình PyTorch trên tập Train và chọn checkpoint tốt nhất theo Validation Macro-F1.
    Trả về: (y_true_val, y_pred_val, history)
    """
    model = model.to(device)
    tr_d, va_d = data_splits['train'], data_splits['val']
    tr_loader = DataLoader(
        TensorDataset(tr_d['img'], tr_d['txt'], tr_d['tab'], tr_d['y']),
        batch_size=batch_size,
        shuffle=True,
    )
    va_loader = DataLoader(
        TensorDataset(va_d['img'], va_d['txt'], va_d['tab'], va_d['y']),
        batch_size=batch_size,
        shuffle=False,
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2
    )

    best_f1 = -1.0
    no_improve = 0
    history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for img, txt, tab, y in tr_loader:
            img, txt, tab, y = img.to(device), txt.to(device), tab.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(img, txt, tab)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * y.size(0)
        tr_loss /= len(tr_loader.dataset)

        model.eval()
        va_loss = 0.0
        preds, trues = [], []
        with torch.no_grad():
            for img, txt, tab, y in va_loader:
                img, txt, tab, y = img.to(device), txt.to(device), tab.to(device), y.to(device)
                logits = model(img, txt, tab)
                loss = criterion(logits, y)
                va_loss += loss.item() * y.size(0)
                preds.append(logits.argmax(dim=1).cpu().numpy())
                trues.append(y.cpu().numpy())

        va_loss /= len(va_loader.dataset)
        preds, trues = np.concatenate(preds), np.concatenate(trues)
        va_acc = accuracy_score(trues, preds)
        va_f1 = f1_score(trues, preds, average='macro', zero_division=0)

        history['train_loss'].append(tr_loss)
        history['val_loss'].append(va_loss)
        history['val_acc'].append(va_acc)
        history['val_f1'].append(va_f1)
        scheduler.step(va_f1)

        if va_f1 > best_f1:
            best_f1 = va_f1
            no_improve = 0
            torch.save(model.state_dict(), save_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for img, txt, tab, y in va_loader:
            img, txt, tab = img.to(device), txt.to(device), tab.to(device)
            preds.append(model(img, txt, tab).argmax(dim=1).cpu().numpy())
            trues.append(y.numpy())
    return np.concatenate(trues), np.concatenate(preds), history
