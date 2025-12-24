# -*- coding: utf-8 -*-
"""
SSVEP Transformer Viz (Global Average Version)
功能:
1. 跑完完整的 LOSO (70折)。
2. 中间不画图，只累积数据。
3. 最后生成一张综合 t-SNE (包含所有被试的所有测试样本) 和一张平均注意力热力图。
"""

import os
import glob
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from scipy.io import loadmat
from tqdm import tqdm

# 后端设置
matplotlib.use('Agg')
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
matplotlib.rcParams['axes.unicode_minus'] = False

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.manifold import TSNE

# MNE Check
try:
    import mne

    HAS_MNE = True
except ImportError:
    HAS_MNE = False
    print("[Info] MNE not installed. Topomap will be replaced by Bar plot.")

# ================== CONFIG ==================
DATA_FOLDER = "../BETA0"  # 数据路径
RESULT_DIR = "./viz_global_results"  # 结果保存路径

FS = 250
START_SEC = 0.5
DURATION_SEC = 2.0
BAND = [5., 45.]

BATCH_SIZE = 32
EPOCHS = 20
LR = 5e-4
WEIGHT_DECAY = 0.015
LABEL_SMOOTH = 0.1
PROJ_DIM = 128

# 对比学习参数
USE_CONTRASTIVE = True
CONTRASTIVE_TEMP = 0.1
CONTRASTIVE_LAMBDA = 0.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

CHANNEL_NAMES = [
    'FP1', 'FPZ', 'FP2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1', 'FZ', 'F2', 'F4', 'F6', 'F8',
    'FT7', 'FC5', 'FC3', 'FC1', 'FCZ', 'FC2', 'FC4', 'FC6', 'FT8',
    'T7', 'C5', 'C3', 'C1', 'CZ', 'C2', 'C4', 'C6', 'T8',
    'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2', 'CP4', 'CP6', 'TP8',
    'P7', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', 'P6', 'P8',
    'PO7', 'PO5', 'PO3', 'POZ', 'PO4', 'PO6', 'PO8',
    'CB1', 'O1', 'OZ', 'O2', 'CB2'
]


# ================== SEED & UTILS ==================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True


set_seed(SEED)
os.makedirs(RESULT_DIR, exist_ok=True)


def trial_zscore(x, axis=-1, eps=1e-6):
    mu = x.mean(axis=axis, keepdims=True)
    sd = x.std(axis=axis, keepdims=True)
    return (x - mu) / (sd + eps)


def subject_channel_norm(x, eps=1e-6):
    ch_pow = np.sqrt((x ** 2).mean(axis=(0, 2), keepdims=True))
    return x / (ch_pow + eps)


# ================== DATA LOADER ==================
def load_one_subject(path, fs=250, start_sec=0.5, dur_sec=2.0):
    try:
        d = loadmat(path)
    except:
        return None, None
    if "data" in d:
        eeg = d["data"][0][0]["EEG"]
    elif "EEG" in d:
        eeg = d["EEG"]
    else:
        return None, None

    if eeg.ndim == 4:
        shape = eeg.shape
        c_idx = -1
        for i, s in enumerate(shape):
            if s == 64: c_idx = i; break
        if c_idx == -1: c_idx = 0
        t_idx = np.argmax(shape)
        rem = [i for i in range(4) if i not in [c_idx, t_idx]]
        b_idx, k_idx = rem[0], rem[1]
        x = eeg.transpose(b_idx, k_idx, c_idx, t_idx)
        x = x.reshape(-1, x.shape[2], x.shape[3])
        start = int(start_sec * fs)
        end = min(x.shape[-1], start + int(dur_sec * fs))
        x = x[..., start:end]
        n_trials = x.shape[0]
        n_classes = 40
        y = np.array([i % n_classes for i in range(n_trials)], dtype=np.int64)
        x = trial_zscore(x)
        x = subject_channel_norm(x)
        return x.astype(np.float32), y
    return None, None


def load_all_subjects(folder):
    files = sorted(glob.glob(os.path.join(folder, "S*.mat")))
    X_list, Y_list, names = [], [], []
    print(f"Loading data from {folder}...")
    for f in files:
        x, y = load_one_subject(f)
        if x is not None:
            X_list.append(x)
            Y_list.append(y)
            names.append(os.path.basename(f).replace('.mat', ''))
    return X_list, Y_list, names


# ================== MODEL DEFINITION ==================
class ChComb(nn.Module):
    def __init__(self, Chans=64, Samples=450, dropout=0.5):
        super().__init__()
        self.conv = nn.Conv1d(Chans, Chans, kernel_size=1)
        self.ln = nn.LayerNorm(Samples)
        self.act = nn.GELU()
        self.do = nn.Dropout(p=dropout)

    def forward(self, x): return self.do(self.act(self.ln(self.conv(x))))


class SubjectAdapter(nn.Module):
    def __init__(self, Chans=64, Samples=450, hidden=128, dropout=0.2):
        super().__init__()
        self.ln = nn.LayerNorm([Chans, Samples])
        self.fc1 = nn.Linear(Samples, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, Samples)
        self.do = nn.Dropout(dropout)

    def forward(self, x): return x + self.fc2(self.do(self.act(self.fc1(self.ln(x)))))


class MlpHead(nn.Module):
    def __init__(self, Chans=64, Samples=450, n_classes=40, dropout=0.5):
        super().__init__()
        self.ln = nn.LayerNorm([Chans, Samples])
        self.fc = nn.Linear(Chans * Samples, n_classes)
        self.do = nn.Dropout(p=dropout)

    def forward(self, x): return self.fc(self.do(self.ln(x).flatten(1)))


class Encoder(nn.Module):
    def __init__(self, Chans=64, Samples=450, dropout=0.5, n_heads=4):
        super().__init__()
        if Samples % n_heads != 0:
            for h in (8, 4, 2, 1):
                if Samples % h == 0: n_heads = h; break
        self.ln1 = nn.LayerNorm([Chans, Samples])
        self.attn = nn.MultiheadAttention(embed_dim=Samples, num_heads=n_heads, batch_first=True)
        self.do1 = nn.Dropout(p=dropout)
        self.ln2 = nn.LayerNorm([Chans, Samples])
        self.mlp = nn.Sequential(
            nn.Linear(Samples, Samples), nn.GELU(), nn.Dropout(p=dropout),
            nn.Linear(Samples, Samples), nn.Dropout(p=dropout),
        )

    def forward(self, x, return_weights=False):
        h = self.ln1(x)
        h_attn, weights = self.attn(h, h, h, need_weights=return_weights)
        x = x + self.do1(h_attn)
        h = self.ln2(x)
        h = self.mlp(h)
        x = x + h
        if return_weights: return x, weights
        return x


class SSVEPFormerTH(nn.Module):
    def __init__(self, Chans=64, n_classes=40, fs=250, band=None, resolution=0.25, drop_rate=0.5):
        super().__init__()
        if band is None: band = [5., 45.]
        self.nfft = round(fs / resolution)
        self.fft_start = int(round(band[0] / resolution))
        self.fft_end = int(round(band[1] / resolution)) + 1
        samples = (self.fft_end - self.fft_start) * 2
        filters = Chans
        self.channel_comb = ChComb(filters, samples, drop_rate)
        self.encoder1 = Encoder(filters, samples, drop_rate)
        self.encoder2 = Encoder(filters, samples, drop_rate)
        self.adapter = SubjectAdapter(filters, samples, hidden=128, dropout=0.2)
        self.head = MlpHead(filters, samples, n_classes, drop_rate)
        self.proj_head = nn.Sequential(
            nn.LayerNorm([filters, samples]), nn.Flatten(1),
            nn.Linear(filters * samples, PROJ_DIM), nn.GELU(),
            nn.Linear(PROJ_DIM, PROJ_DIM)
        )

    def transform(self, x):
        samples = x.shape[-1]
        X = torch.fft.fft(x, n=self.nfft, dim=-1) / samples
        X = X[..., self.fft_start:self.fft_end]
        X = torch.stack([X.real, X.imag], dim=-2).flatten(-2, -1)
        return X

    def forward(self, x, return_features=False):
        x = self.transform(x)
        x = self.channel_comb(x)
        if return_features:
            x, attn_weights = self.encoder1(x, return_weights=True)
        else:
            x = self.encoder1(x)
        x = self.encoder2(x)
        x = self.adapter(x)
        latent_feat = x.flatten(1)
        logits = self.head(x)
        proj_feat = F.normalize(self.proj_head(x), dim=1)
        if return_features: return logits, latent_feat, attn_weights
        return logits, proj_feat


# ================== LOSS ==================
class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        device = features.device
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        anchor_dot_contrast = torch.div(torch.matmul(features, features.T), self.temperature)
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        exp_logits = torch.exp(logits) * mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)
        mask_pos = mask.clone()
        mask_pos.fill_diagonal_(0)
        mean_log_prob_pos = (mask_pos * log_prob).sum(1) / (mask_pos.sum(1) + 1e-6)
        return -mean_log_prob_pos.mean()


# ================== VIZ HELPERS ==================
def accumulate_features(model, loader, device, global_lists):
    """
    不画图，只收集数据
    """
    model.eval()
    avg_attn = None
    count = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            # 获取特征和权重
            _, feats, attn = model(xb, return_features=True)

            # 1. 收集特征 (用于 t-SNE)
            global_lists['feats'].append(feats.cpu().numpy())
            global_lists['labels'].append(yb.numpy())

            # 2. 收集权重 (用于 Heatmap 平均)
            if attn.dim() == 3:
                curr = attn.mean(dim=0).cpu().numpy()
            elif attn.dim() == 4:
                curr = attn.mean(dim=(0, 1)).cpu().numpy()
            else:
                curr = attn.mean(dim=0).cpu().numpy()

            if avg_attn is None:
                avg_attn = curr
            else:
                avg_attn += curr
            count += 1

    # 返回该被试的平均 Attention
    return avg_attn / count


def draw_final_plots(global_lists, global_attn_sum, n_subjects):
    print(f"\n[Viz] Generating Global Plots from {n_subjects} subjects...")

    # --- 1. Global Heatmap & Topomap ---
    # 计算所有被试的总平均
    final_attn = global_attn_sum / n_subjects

    # Heatmap
    plt.figure(figsize=(10, 8), dpi=150)
    ch_names = CHANNEL_NAMES[:final_attn.shape[0]]
    sns.heatmap(final_attn, xticklabels=ch_names, yticklabels=ch_names, cmap='Reds')
    plt.title("Grand Average Attention Heatmap (All Subjects)")
    plt.savefig(os.path.join(RESULT_DIR, "Global_Heatmap.png"))
    plt.close()
    print("  > Saved Global_Heatmap.png")

    # Topomap
    if final_attn.ndim == 2:
        diag = np.diagonal(final_attn)
        diag = (diag - diag.min()) / (diag.max() - diag.min() + 1e-9)
        if HAS_MNE:
            try:
                montage = mne.channels.make_standard_montage('standard_1020')
                v_ch, v_data = [], []
                for i, c in enumerate(ch_names):
                    c_up = c.upper().replace('CB1', 'PO9').replace('CB2', 'PO10')
                    if c_up in montage.ch_names:
                        v_ch.append(c_up)
                        v_data.append(diag[i])
                info = mne.create_info(v_ch, sfreq=FS, ch_types='eeg')
                evoked = mne.EvokedArray(np.array(v_data)[:, None], info)
                evoked.set_montage(montage)
                fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
                mne.viz.plot_topomap(evoked.data[:, 0], evoked.info, axes=ax, show=False, cmap='Reds', contours=6)
                plt.title("Grand Average Spatial Attention")
                plt.savefig(os.path.join(RESULT_DIR, "Global_Topomap.png"), transparent=True)
                plt.close()
                print("  > Saved Global_Topomap.png")
            except Exception as e:
                print(f"  [Warn] Topomap error: {e}")

    # --- 2. Global t-SNE ---
    # 合并所有特征
    all_feats = np.concatenate(global_lists['feats'], axis=0)
    all_labels = np.concatenate(global_lists['labels'], axis=0)

    print(f"  > Running t-SNE on {all_feats.shape[0]} samples (this may take a while)...")

    # 如果数据量过大 (>1万样本)，可以考虑降采样来加速画图，这里默认全部画
    tsne = TSNE(n_components=2, init='pca', learning_rate='auto', random_state=SEED)
    X_tsne = tsne.fit_transform(all_feats)

    # 归一化
    x_min, x_max = X_tsne.min(0), X_tsne.max(0)
    X_norm = (X_tsne - x_min) / (x_max - x_min)

    plt.figure(figsize=(10, 10), dpi=150)
    # 使用 jet colormap 区分 40 类
    plt.scatter(X_norm[:, 0], X_norm[:, 1], c=all_labels, cmap='jet', alpha=0.5, s=5)
    plt.title(f"Global t-SNE Visualization ({n_subjects} Subjects)")
    plt.colorbar(label='Class Label')
    plt.axis('off')
    plt.savefig(os.path.join(RESULT_DIR, "Global_tSNE.png"))
    plt.close()
    print("  > Saved Global_tSNE.png")


# ================== MAIN ==================
def main():
    X_list, Y_list, names = load_all_subjects(DATA_FOLDER)
    if not X_list:
        print("No data found!")
        return

    n_sub = len(X_list)
    n_classes = len(np.unique(Y_list[0]))
    chans = X_list[0].shape[1]

    print(f"Start Global Viz Loop: {n_sub} subjects.")

    # 全局容器
    global_lists = {'feats': [], 'labels': []}
    global_attn_sum = None

    # LOSO Loop
    for test_id in range(n_sub):
        subject_name = names[test_id]
        print(f"[{test_id + 1}/{n_sub}] Processing {subject_name}...")

        # Split Data
        train_ids = [i for i in range(n_sub) if i != test_id]
        x_train = np.concatenate([X_list[i] for i in train_ids])
        y_train = np.concatenate([Y_list[i] for i in train_ids])
        x_test, y_test = X_list[test_id], Y_list[test_id]

        # Dataset
        train_ds = TensorDataset(torch.tensor(x_train), torch.tensor(y_train))
        train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        test_ds = TensorDataset(torch.tensor(x_test), torch.tensor(y_test))
        test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

        # Init Model
        model = SSVEPFormerTH(Chans=chans, n_classes=n_classes, fs=FS, band=BAND).to(DEVICE)
        opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        crit = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
        crit_con = SupConLoss(temperature=CONTRASTIVE_TEMP).to(DEVICE)

        # Train
        model.train()
        for ep in range(EPOCHS):
            for xb, yb in train_dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad()
                logits, feats = model(xb)
                loss = crit(logits, yb) + CONTRASTIVE_LAMBDA * crit_con(feats, yb)
                loss.backward()
                opt.step()

        # Accumulate (不画图)
        subj_attn = accumulate_features(model, test_dl, DEVICE, global_lists)

        if global_attn_sum is None:
            global_attn_sum = subj_attn
        else:
            global_attn_sum += subj_attn

    # Loop 结束，统一画图
    draw_final_plots(global_lists, global_attn_sum, n_sub)
    print("\nAll Done! Check ./viz_global_results/")


if __name__ == "__main__":
    main()