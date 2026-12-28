"""Lightweight PyTorch 1D-CNN (supervised) and 1D-CNN Autoencoder (good-only) on raw windows."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def _select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class _CNN1DNet(nn.Module):
    """Compact 1D-CNN filter bank for 2048-sample tri-axial vibration windows."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(3, 16, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(-1)


class _Conv1DAutoencoder(nn.Module):
    """Compact 1D convolutional autoencoder for good-only waveform reconstruction."""

    def __init__(self) -> None:
        super().__init__()
        # 2048 -> 512 -> 128 -> 32
        self.encoder = nn.Sequential(
            nn.Conv1d(3, 16, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.Conv1d(16, 32, kernel_size=9, stride=4, padding=4),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 16, kernel_size=5, stride=4, padding=2),
            nn.GELU(),
        )
        # 32 -> 128 -> 512 -> 2048
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(16, 32, kernel_size=8, stride=4, padding=2),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.ConvTranspose1d(32, 16, kernel_size=8, stride=4, padding=2),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.ConvTranspose1d(16, 3, kernel_size=8, stride=4, padding=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class Supervised1DCNN:
    """Supervised 1D-CNN trained on file-grouped windows with positive class weighting."""

    name = "sup_1dcnn"
    paradigm = "supervised"

    def __init__(
        self,
        epochs: int = 18,
        batch_size: int = 128,
        lr: float = 1.5e-3,
        seed: int = 42,
    ) -> None:
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.device = _select_device()
        self.channel_std_: np.ndarray | None = None
        self.model_: _CNN1DNet | None = None

    def _fit_norm(self, windows: np.ndarray) -> None:
        # windows: (N_files, W, 3, L); already zero-mean per window
        std = np.std(windows, axis=(0, 1, 3), keepdims=True).astype(np.float32)
        self.channel_std_ = np.maximum(std, 1e-6)

    def _apply_norm(self, windows: np.ndarray) -> np.ndarray:
        assert self.channel_std_ is not None
        return (windows / self.channel_std_).astype(np.float32, copy=False)

    def fit(self, windows_train: np.ndarray, y_train: np.ndarray) -> Supervised1DCNN:
        _seed_everything(self.seed)
        self._fit_norm(windows_train)
        w_norm = self._apply_norm(windows_train)
        n_files, n_win, c, length = w_norm.shape
        x_flat = w_norm.reshape(n_files * n_win, c, length)
        y_flat = np.repeat(y_train.astype(np.float32), n_win)

        n_pos = float(np.sum(y_flat == 1.0))
        n_neg = float(np.sum(y_flat == 0.0))
        pos_weight = torch.tensor([min(n_neg / max(n_pos, 1.0), 30.0)], device=self.device)

        ds = TensorDataset(torch.from_numpy(x_flat), torch.from_numpy(y_flat))
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        model = _CNN1DNet().to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-3)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        model.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()

        self.model_ = model
        return self

    def score(self, windows: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        w_norm = self._apply_norm(windows)
        n_files, n_win, c, length = w_norm.shape
        x_flat = w_norm.reshape(n_files * n_win, c, length)

        self.model_.eval()
        probs_list: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(x_flat), 256):
                xb = torch.from_numpy(x_flat[start : start + 256]).to(self.device)
                probs = torch.sigmoid(self.model_(xb)).cpu().numpy()
                probs_list.append(probs)

        all_probs = np.concatenate(probs_list, axis=0).reshape(n_files, n_win)
        return np.mean(all_probs, axis=1).astype(np.float64)


class OneClass1DAE:
    """Good-only 1D-CNN Autoencoder scoring files by mean window reconstruction MSE."""

    name = "oc_1dae"
    paradigm = "one_class"

    def __init__(
        self,
        epochs: int = 16,
        batch_size: int = 128,
        lr: float = 2e-3,
        seed: int = 42,
    ) -> None:
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.device = _select_device()
        self.channel_std_: np.ndarray | None = None
        self.model_: _Conv1DAutoencoder | None = None

    def _fit_norm(self, windows_good: np.ndarray) -> None:
        std = np.std(windows_good, axis=(0, 1, 3), keepdims=True).astype(np.float32)
        self.channel_std_ = np.maximum(std, 1e-6)

    def _apply_norm(self, windows: np.ndarray) -> np.ndarray:
        assert self.channel_std_ is not None
        return (windows / self.channel_std_).astype(np.float32, copy=False)

    def fit(self, windows_train: np.ndarray, y_train: np.ndarray) -> OneClass1DAE:
        _seed_everything(self.seed)
        windows_good = windows_train[y_train == 0]
        self._fit_norm(windows_good)
        w_norm = self._apply_norm(windows_good)
        n_files, n_win, c, length = w_norm.shape
        x_flat = w_norm.reshape(n_files * n_win, c, length)

        ds = TensorDataset(torch.from_numpy(x_flat))
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        model = _Conv1DAutoencoder().to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.MSELoss()

        model.train()
        for _ in range(self.epochs):
            for (xb,) in loader:
                xb = xb.to(self.device)
                opt.zero_grad(set_to_none=True)
                recon = model(xb)
                loss = loss_fn(recon, xb)
                loss.backward()
                opt.step()

        self.model_ = model
        return self

    def score(self, windows: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        w_norm = self._apply_norm(windows)
        n_files, n_win, c, length = w_norm.shape
        x_flat = w_norm.reshape(n_files * n_win, c, length)

        self.model_.eval()
        errs_list: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(x_flat), 256):
                xb = torch.from_numpy(x_flat[start : start + 256]).to(self.device)
                recon = self.model_(xb)
                mse = torch.mean((recon - xb) ** 2, dim=(1, 2)).cpu().numpy()
                errs_list.append(mse)

        all_errs = np.concatenate(errs_list, axis=0).reshape(n_files, n_win)
        return np.mean(all_errs, axis=1).astype(np.float64)
