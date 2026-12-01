"""
models.py
Neural Network Architectures for Single-Modal Baselines and Multi-Modal Fusion (2880-d).
Includes:
  - TabularEncoder (107-d -> 64-d)
  - Model 1: TabularBaselineModel
  - Model 2: ImageBaselineModel (ResNet-50 2048-d -> 256 -> 4)
  - Model 3: TextBaselineHead (DistilBERT 768-d -> 256 -> 4)
  - Model 4: MultiModalFusionHead (2048 + 768 + 64 = 2880-d -> 512 -> 256 -> 4)
"""

import torch
import torch.nn as nn

NUM_CLASSES = 4   # ['Casual', 'Ethnic', 'Formal', 'Sports']
TAB_IN_DIM  = 107 # OneHot(gender, masterCategory, subCategory, baseColour, season) + Scaled(year)


class TabularEncoder(nn.Module):
    """Mã hóa vector Tabular đầu vào (107-d) -> 64-d chuẩn thiết kế."""

    def __init__(self, in_dim: int = TAB_IN_DIM, out_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class TabularBaselineModel(nn.Module):
    """Model 1: Tabular-Only (Input 107-d -> 64-d -> 4 classes)."""

    def __init__(self, in_dim: int = TAB_IN_DIM, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.encoder = TabularEncoder(in_dim, 64, dropout=0.2)
        self.head = nn.Linear(64, num_classes)

    def forward(self, img, txt, tab):
        return self.head(self.encoder(tab))


class ImageBaselineModel(nn.Module):
    """Model 2: Image-Only (ResNet-50 2048-d -> 256 -> 4 classes)."""

    def __init__(self, in_dim: int = 2048, num_classes: int = NUM_CLASSES, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, img, txt, tab):
        return self.net(img)


class TextBaselineHead(nn.Module):
    """Model 3: Text-Only (DistilBERT 768-d -> 256 -> 4 classes)."""

    def __init__(self, in_dim: int = 768, num_classes: int = NUM_CLASSES, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, img, txt=None, tab=None):
        x = img if txt is None else txt
        return self.net(x)


class MultiModalFusionHead(nn.Module):
    """
    Model 4: Multi-Modal Fusion (Mid-Level Feature Concatenation):
    Image (2048-d) + Text (768-d) + Tabular (64-d) -> Concat (2880-d) -> 512 -> 256 -> 4 classes.
    Hỗ trợ bật/tắt từng nhánh (use_img, use_txt, use_tab) cho Ablation Study.
    """

    def __init__(self, img_dim: int = 2048, txt_dim: int = 768, tab_in_dim: int = TAB_IN_DIM,
                 num_classes: int = NUM_CLASSES, hidden_dims=(512, 256), dropout: float = 0.35,
                 use_img: bool = True, use_txt: bool = True, use_tab: bool = True):
        super().__init__()
        self.use_img, self.use_txt, self.use_tab = use_img, use_txt, use_tab
        h1, h2 = hidden_dims

        self.img_norm = nn.Sequential(nn.LayerNorm(img_dim), nn.Dropout(dropout))
        self.txt_norm = nn.Sequential(nn.LayerNorm(txt_dim), nn.Dropout(dropout * 0.7))
        self.tab_enc = TabularEncoder(tab_in_dim, 64, dropout=0.2)

        self.fusion_net = nn.Sequential(
            nn.Linear(img_dim + txt_dim + 64, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(),
            nn.Dropout(max(0.1, dropout - 0.1)),
            nn.Linear(h2, num_classes),
        )

    def forward(self, img, txt, tab):
        f_img = self.img_norm(img) if self.use_img else torch.zeros_like(img)
        f_txt = self.txt_norm(txt) if self.use_txt else torch.zeros_like(txt)
        f_tab = self.tab_enc(tab) if self.use_tab else torch.zeros(img.size(0), 64, device=img.device)

        fused_2880 = torch.cat([f_img, f_txt, f_tab], dim=1)  # (B, 2880)
        return self.fusion_net(fused_2880)
