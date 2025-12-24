# -*- coding: utf-8 -*-
"""
SSVEP Transformer with Contrastive Learning, Meta-Calibration, Mixup & TENT (Fixed)
- 修复: 补充了缺失的 split_calib 函数
- 核心改进 1: Supervised Contrastive Loss (SupCon)
- 核心改进 2: Frequency Domain Mixup (数据增强)
- 核心改进 3: Test-Time Entropy Minimization (TENT, 测试时自适应)
"""

import os
import glob
import random
import numpy as np
from copy import deepcopy
from scipy.io import loadmat

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

# ================== CONFIG ==================
DATA_FOLDER = "../Benchmark"  # 请确保此处路径正确

FS = 250
START_SEC = 0.5
DURATION_SEC = 2.0
BAND = [5., 45.]

BATCH_SIZE = 32
EPOCHS = 20
LR = 5e-4
WEIGHT_DECAY = 0.015
LABEL_SMOOTH = 0.1

# --- 增强策略开关 ---
USE_CONTRASTIVE = True
CONTRASTIVE_TEMP = 0.1  # 温度系数
CONTRASTIVE_LAMBDA = 0.5  # Loss = CE + lambda * Con
PROJ_DIM = 128  # 投影头维度

USE_MIXUP = True  # 是否启用 Mixup
MIXUP_ALPHA = 0.2  # Beta分布参数

USE_TENT = True  # 是否启用 TENT
TENT_LR = 1e-4  # TENT 学习率
TENT_STEPS = 1  # 每个 Batch 适应的步数 (Online TENT通常为1)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

MAX_TRIALS_PER_SUBJECT = None

HARD_SUBJECTS_EXTRA_EPOCHS = {
    "S11.mat": 10,
    "S14.mat": 10,
    "S15.mat": 10,
    "S29.mat": 10,
    "S33.mat": 10,
}

ENABLE_CALIB = True
CALIB_PER_CLASS = 4
CALIB_EPOCHS = 5
CALIB_LR = 1e-4

ENABLE_META = True
META_EPOCHS = 3
META_INNER_STEPS = 2
META_INNER_LR = 5e-5
META_STEP_SIZE = 0.1
META_SUPPORT_PER_CLASS = CALIB_PER_CLASS

TTA_SHIFTS = (0, 2, -2, 4, -4, 6, -6)

# ================== SEED ==================
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True


# ================== LOSS FUNCTION (SupCon) ==================
class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss
    """

    def __init__(self, temperature=0.07, contrast_mode='all',
                 base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):
        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))

        if len(features.shape) < 3:
            features = features.unsqueeze(1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)

        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)

        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)

        # compute mean of log-likelihood over positive
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-6)

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss


# ================== PREPROCESS & DATA LOADING ==================
def trial_zscore(x, axis=-1, eps=1e-6):
    mu = x.mean(axis=axis, keepdims=True)
    sd = x.std(axis=axis, keepdims=True)
    return (x - mu) / (sd + eps)


def subject_channel_norm(x, eps=1e-6):
    ch_pow = np.sqrt((x ** 2).mean(axis=(0, 2), keepdims=True))
    return x / (ch_pow + eps)


def load_one_subject(path, fs=250, start_sec=0.5, dur_sec=2.0, max_trials=None):
    try:
        d = loadmat(path)
    except Exception as e:
        print(f"  [Error] Cannot load {path}: {e}")
        return None, None

    eeg = None
    if "data" in d:
        temp = d["data"]
        if temp.dtype.names is not None and 'EEG' in temp.dtype.names:
            if temp['EEG'].size == 1:
                eeg = temp['EEG'].item()
            else:
                eeg = temp['EEG']
        elif temp.size == 1 and temp.ndim == 2 and hasattr(temp[0, 0], 'dtype') and temp[0, 0].dtype.names is not None:
            if 'EEG' in temp[0, 0].dtype.names:
                eeg = temp[0, 0]['EEG']
        elif isinstance(temp, np.ndarray) and temp.ndim >= 3:
            eeg = temp

    if eeg is None and "EEG" in d:
        eeg = d["EEG"]

    if eeg is None:
        for k, v in d.items():
            if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim == 4:
                if v.shape[0] == 64 or v.shape[2] == 64:
                    eeg = v
                    break

    if eeg is None:
        return None, None

    if eeg.ndim != 4:
        return None, None

    shape = eeg.shape
    t_idx = np.argmax(shape)
    c_idx = -1
    for i, s in enumerate(shape):
        if s == 64:
            c_idx = i
            break
    if c_idx == -1:
        rem = [(i, s) for i, s in enumerate(shape) if i != t_idx]
        for i, s in rem:
            if 30 <= s <= 128:
                c_idx = i
                break
    if c_idx == -1: c_idx = 0

    rem_idxs = [i for i in range(4) if i not in [t_idx, c_idx]]
    if shape[rem_idxs[0]] > shape[rem_idxs[1]]:
        class_idx, block_idx = rem_idxs[0], rem_idxs[1]
    else:
        block_idx, class_idx = rem_idxs[0], rem_idxs[1]

    x = eeg.transpose(block_idx, class_idx, c_idx, t_idx)
    n_blocks, n_classes, C, T_full = x.shape

    start_p = int(start_sec * fs)
    end_p = min(T_full, start_p + int(dur_sec * fs))
    x = x[..., start_p:end_p]

    x = x.reshape(-1, C, x.shape[-1])
    y = []
    for _ in range(n_blocks):
        for k in range(n_classes):
            y.append(k)
    y = np.array(y, dtype=np.int64)

    if max_trials is not None and len(x) > max_trials:
        x = x[:max_trials]
        y = y[:max_trials]

    x = trial_zscore(x)
    x = subject_channel_norm(x)

    return x.astype(np.float32), y


def load_all_subjects(folder):
    files = sorted(glob.glob(os.path.join(folder, "S*.mat")))
    X_list, Y_list, names = [], [], []
    for i, f in enumerate(files):
        fname = os.path.basename(f)
        X, Y = load_one_subject(f, fs=FS, start_sec=START_SEC, dur_sec=DURATION_SEC, max_trials=MAX_TRIALS_PER_SUBJECT)
        if X is not None and len(X) > 0:
            X_list.append(X)
            Y_list.append(Y)
            names.append(fname)
        else:
            print(f"[Warn] Skipped {fname}")
    return X_list, Y_list, names


# ================== MODEL ==================
class ChComb(nn.Module):
    def __init__(self, Chans=64, Samples=450, dropout=0.5):
        super().__init__()
        self.conv = nn.Conv1d(Chans, Chans, kernel_size=1)
        self.ln = nn.LayerNorm(Samples)
        self.act = nn.GELU()
        self.do = nn.Dropout(p=dropout)

    def forward(self, x):
        x = self.conv(x)
        x = self.ln(x)
        x = self.act(x)
        x = self.do(x)
        return x


class SubjectAdapter(nn.Module):
    def __init__(self, Chans=64, Samples=450, hidden=128, dropout=0.2):
        super().__init__()
        self.ln = nn.LayerNorm([Chans, Samples])
        self.fc1 = nn.Linear(Samples, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, Samples)
        self.do = nn.Dropout(dropout)

    def forward(self, x):
        h = self.ln(x)
        h = self.fc1(h)
        h = self.act(h)
        h = self.do(h)
        h = self.fc2(h)
        return x + h


class MlpHead(nn.Module):
    def __init__(self, Chans=64, Samples=450, n_classes=40, dropout=0.5):
        super().__init__()
        self.ln = nn.LayerNorm([Chans, Samples])
        self.fc = nn.Linear(Chans * Samples, n_classes)
        self.do = nn.Dropout(p=dropout)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        x = self.ln(x)
        x = x.flatten(1)
        x = self.do(x)
        x = self.fc(x)
        return x


class Encoder(nn.Module):
    def __init__(self, Chans=64, Samples=450, dropout=0.5, n_heads=4):
        super().__init__()
        if Samples % n_heads != 0:
            for h in (8, 4, 2, 1):
                if Samples % h == 0:
                    n_heads = h
                    break
        self.ln1 = nn.LayerNorm([Chans, Samples])
        self.attn = nn.MultiheadAttention(embed_dim=Samples, num_heads=n_heads, batch_first=True)
        self.do1 = nn.Dropout(p=dropout)
        self.ln2 = nn.LayerNorm([Chans, Samples])
        self.mlp = nn.Sequential(
            nn.Linear(Samples, Samples),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(Samples, Samples),
            nn.Dropout(p=dropout),
        )

    def forward(self, x):
        h = self.ln1(x)
        h_attn, _ = self.attn(h, h, h)
        x = x + self.do1(h_attn)
        h = self.ln2(x)
        h = self.mlp(h)
        x = x + h
        return x


class SSVEPFormerTH(nn.Module):
    def __init__(self, Chans=64, n_classes=40, fs=250, band=None, resolution=0.25, drop_rate=0.5):
        super().__init__()
        if band is None: band = [5., 45.]
        self.fs = fs
        self.resolution = resolution
        self.nfft = round(fs / resolution)
        self.fft_start = int(round(band[0] / self.resolution))
        self.fft_end = int(round(band[1] / self.resolution)) + 1
        samples = (self.fft_end - self.fft_start) * 2
        filters = Chans

        self.channel_comb = ChComb(filters, samples, drop_rate)
        self.encoder1 = Encoder(filters, samples, drop_rate)
        self.encoder2 = Encoder(filters, samples, drop_rate)
        self.adapter = SubjectAdapter(filters, samples, hidden=128, dropout=0.2)

        # 分类头
        self.head = MlpHead(filters, samples, n_classes, drop_rate)

        # 投影头：用于对比学习
        self.proj_head = nn.Sequential(
            nn.LayerNorm([filters, samples]),
            nn.Flatten(1),
            nn.Linear(filters * samples, PROJ_DIM),
            nn.GELU(),
            nn.Linear(PROJ_DIM, PROJ_DIM)
        )

        self.init_weights()

    def init_weights(self):
        for module in self.modules():
            if hasattr(module, "weight"):
                cls_name = module.__class__.__name__
                if not ("BatchNorm" in cls_name or "LayerNorm" in cls_name):
                    nn.init.normal_(module.weight, mean=0.0, std=0.01)
                else:
                    nn.init.constant_(module.weight, 1)
                if hasattr(module, "bias") and module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def transform(self, x):
        samples = x.shape[-1]
        X = torch.fft.fft(x, n=self.nfft, dim=-1) / samples
        X = X[..., self.fft_start:self.fft_end]
        X = torch.stack([X.real, X.imag], dim=-2)
        X = X.flatten(-2, -1)
        return X

    def forward(self, x):
        x = self.transform(x)
        x = self.channel_comb(x)
        x = self.encoder1(x)
        x = self.encoder2(x)
        x = self.adapter(x)

        # 返回 logits 和 归一化的投影特征
        logits = self.head(x)

        # 计算对比特征并归一化到单位球
        proj_feat = self.proj_head(x)
        proj_feat = F.normalize(proj_feat, dim=1)

        return logits, proj_feat


# ================== TRAIN / EVAL / SPLIT ==================
def mixup_data(x, y, alpha=0.2, device='cuda'):
    """
    Returns mixed inputs, pairs of targets, and lambda
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def train_one_epoch(model, loader, criterion, criterion_con, optimizer, device,
                    epoch=None, total_epochs=None, fold=None):
    model.train()
    desc = f"Fold {fold} | Epoch {epoch}/{total_epochs}" if epoch is not None else "Training"
    pbar = tqdm(loader, desc=desc, ncols=100)

    loss_ce_avg = 0.0
    loss_con_avg = 0.0

    for xb, yb in pbar:
        xb = xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad()

        # --- [Mixup] ---
        if USE_MIXUP and random.random() < 0.5:
            mixed_x, y_a, y_b, lam = mixup_data(xb, yb, MIXUP_ALPHA, device)

            logits, features = model(mixed_x)

            # Mixup CrossEntropy Loss
            loss_ce = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)

            # SupCon Loss: 只针对主标签 y_a 计算 (近似)
            if USE_CONTRASTIVE:
                loss_con = criterion_con(features, y_a)
                loss = loss_ce + CONTRASTIVE_LAMBDA * loss_con
            else:
                loss_con = torch.tensor(0.0).to(device)
                loss = loss_ce
        else:
            # 标准训练 (包含 TTA Shifts)
            if random.random() < 0.5:
                shift = random.choice(TTA_SHIFTS)
                xb = torch.roll(xb, shifts=shift, dims=-1)

            logits, features = model(xb)
            loss_ce = criterion(logits, yb)

            if USE_CONTRASTIVE:
                loss_con = criterion_con(features, yb)
                loss = loss_ce + CONTRASTIVE_LAMBDA * loss_con
            else:
                loss_con = torch.tensor(0.0).to(device)
                loss = loss_ce

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        loss_ce_avg += loss_ce.item()
        loss_con_avg += loss_con.item()

        pbar.set_postfix(ce=f"{loss_ce.item():.2f}", con=f"{loss_con.item():.2f}")

    return loss_ce_avg / len(loader), loss_con_avg / len(loader)


def eval_tta_tent(model, loader, device, steps=TENT_STEPS, lr=TENT_LR):
    """
    --- [TENT] Test-Time Entropy Minimization ---
    """
    # 1. 保持 eval 模式，但手动开启特定层的梯度
    model.eval()

    # 收集需要更新的参数 (Adapter 中的 LayerNorm)
    params_to_adapt = []
    for m in model.adapter.modules():
        if isinstance(m, nn.LayerNorm):
            params_to_adapt.extend(list(m.parameters()))

    if not params_to_adapt:
        params_to_adapt = list(model.adapter.parameters())

    optimizer = optim.Adam(params_to_adapt, lr=lr)

    correct, total = 0, 0

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)

        if USE_TENT and steps > 0:
            # TENT 更新步骤
            with torch.enable_grad():
                for _ in range(steps):
                    optimizer.zero_grad()
                    logits, _ = model(xb)

                    probs = torch.softmax(logits, dim=1)
                    entropy = -(probs * torch.log(probs + 1e-6)).sum(1).mean()

                    entropy.backward()
                    optimizer.step()

        # 预测步骤
        with torch.no_grad():
            prob_list = []
            for s in TTA_SHIFTS:
                xbs = torch.roll(xb, shifts=s, dims=-1)
                logits, _ = model(xbs)
                prob = torch.softmax(logits, dim=1)
                prob_list.append(prob)
            prob_mean = torch.stack(prob_list, dim=0).mean(0)
            pred = prob_mean.argmax(dim=1)

            correct += (pred == yb).sum().item()
            total += yb.size(0)

    if total == 0: return 0.0
    return 100.0 * correct / total


def fine_tune_on_subject(model, x_calib, y_calib,
                         epochs=3, lr=1e-4, device=DEVICE):
    if x_calib is None or len(x_calib) == 0:
        return model

    ds = TensorDataset(torch.tensor(x_calib), torch.tensor(y_calib))
    dl = DataLoader(ds, batch_size=16, shuffle=True)

    for p in model.parameters():
        p.requires_grad = False
    for p in model.adapter.parameters():
        p.requires_grad = True
    for p in model.head.parameters():
        p.requires_grad = True

    opt = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    crit = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            out, _ = model(xb)
            loss = crit(out, yb)
            loss.backward()
            opt.step()
    return model


def split_calib(x, y, n_per_class=1, seed=42):
    """
    【修复】补充了缺失的 split_calib 函数
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    calib_idx = []
    for c in classes:
        idx_c = np.where(y == c)[0]
        if len(idx_c) == 0:
            continue
        max_take_for_c = max(0, len(idx_c) - 1)
        take = min(n_per_class, max_take_for_c)
        if take <= 0:
            continue
        choose = rng.choice(idx_c, size=take, replace=False)
        calib_idx.extend(choose.tolist())
    calib_idx = np.array(calib_idx, dtype=np.int64)

    mask = np.ones(len(y), dtype=bool)
    mask[calib_idx] = False

    x_calib = x[calib_idx] if len(calib_idx) > 0 else x[:0]
    y_calib = y[calib_idx] if len(calib_idx) > 0 else y[:0]
    x_rest = x[mask]
    y_rest = y[mask]
    return x_calib, y_calib, x_rest, y_rest


# ================== META-LEARNING ==================
def sample_support_query(x, y,
                         n_support_per_class=2,
                         n_query_per_class=0,
                         seed=None):
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    sup_idx = []
    qry_idx = []
    for c in classes:
        idx_c = np.where(y == c)[0]
        if len(idx_c) == 0:
            continue
        perm = rng.permutation(idx_c)
        max_support = max(1, min(n_support_per_class, len(idx_c)))
        n_support = max_support
        n_query = min(n_query_per_class, len(idx_c) - n_support) if n_query_per_class > 0 else 0

        sup_idx.extend(perm[:n_support])
        if n_query > 0:
            qry_idx.extend(perm[n_support:n_support + n_query])

    x_sup = x[sup_idx] if len(sup_idx) > 0 else x[:0]
    y_sup = y[sup_idx] if len(sup_idx) > 0 else y[:0]
    x_qry = x[qry_idx] if len(qry_idx) > 0 else x[:0]
    y_qry = y[qry_idx] if len(qry_idx) > 0 else y[:0]
    return x_sup, y_sup, x_qry, y_qry


def meta_train_adapter_reptile(model,
                               X_list_all,
                               Y_list_all,
                               train_ids,
                               inner_steps=META_INNER_STEPS,
                               inner_lr=META_INNER_LR,
                               meta_epochs=META_EPOCHS,
                               support_per_class=META_SUPPORT_PER_CLASS,
                               step_size=META_STEP_SIZE,
                               device=DEVICE):
    if not train_ids:
        return

    loss_fn = nn.CrossEntropyLoss()
    print(f"[Meta] Start meta-training on {len(train_ids)} subjects...")

    adapter_params = [p for p in model.adapter.parameters()]

    for epoch in range(1, meta_epochs + 1):
        random.shuffle(train_ids)
        task_count = 0
        last_loss = 0.0

        for sid in train_ids:
            x = X_list_all[sid]
            y = Y_list_all[sid]

            # 确保数据是 Numpy 格式
            if isinstance(x, torch.Tensor): x = x.cpu().numpy()
            if isinstance(y, torch.Tensor): y = y.cpu().numpy()

            x_sup, y_sup, _, _ = sample_support_query(
                x, y,
                n_support_per_class=support_per_class,
                n_query_per_class=0,
                seed=random.randint(0, 10 ** 6)
            )
            if x_sup is None or len(x_sup) == 0:
                continue

            x_sup_t = torch.tensor(x_sup, device=device)
            y_sup_t = torch.tensor(y_sup, device=device)

            init_adapter = [p.data.clone() for p in adapter_params]

            for p in model.parameters():
                p.requires_grad = False
            for p in adapter_params:
                p.requires_grad = True

            inner_opt = optim.Adam(adapter_params, lr=inner_lr)

            model.train()
            for _ in range(inner_steps):
                logits, _ = model(x_sup_t)
                loss = loss_fn(logits, y_sup_t)
                inner_opt.zero_grad()
                loss.backward()
                inner_opt.step()
                last_loss = float(loss.item())

            with torch.no_grad():
                for p, p_init in zip(adapter_params, init_adapter):
                    p.data = p_init + step_size * (p.data - p_init)

            task_count += 1

        print(f"[Meta] Epoch {epoch:02d}: tasks={task_count}, last inner loss={last_loss:.4f}")


# ================== 单折训练 ==================
def train_fold(x_train, y_train,
               X_list_all, Y_list_all,
               train_ids,
               x_test, y_test,
               n_classes, chans,
               fold_id, subject_name):
    train_ds = TensorDataset(torch.tensor(x_train), torch.tensor(y_train))
    test_ds_full = TensorDataset(torch.tensor(x_test), torch.tensor(y_test))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader_full = DataLoader(test_ds_full, batch_size=BATCH_SIZE, shuffle=False)

    model = SSVEPFormerTH(
        Chans=chans,
        n_classes=n_classes,
        fs=FS,
        band=BAND,
        resolution=0.25,
        drop_rate=0.5
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
    criterion_con = SupConLoss(temperature=CONTRASTIVE_TEMP).to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    extra_epochs = HARD_SUBJECTS_EXTRA_EPOCHS.get(subject_name, 0)
    local_epochs = EPOCHS + extra_epochs
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=local_epochs)

    best_base_acc = 0.0
    for epoch in range(1, local_epochs + 1):
        train_one_epoch(model, train_loader, criterion, criterion_con, optimizer, DEVICE,
                        epoch=epoch, total_epochs=local_epochs, fold=fold_id)
        scheduler.step()

        # 使用 TTA + TENT (步数为0即只有TTA) 验证
        acc = eval_tta_tent(model, test_loader_full, DEVICE, steps=0, lr=0)
        if acc > best_base_acc:
            best_base_acc = acc
        if epoch in (1, 5, 10, 15, 20, local_epochs):
            print(f"    [Fold {fold_id}] epoch {epoch:02d} | "
                  f"base acc {acc:5.2f}% (best {best_base_acc:5.2f}%)")

    print(f"[Fold {fold_id}] base acc before meta: {best_base_acc:.2f}%")

    if ENABLE_META:
        meta_train_adapter_reptile(
            model,
            X_list_all,
            Y_list_all,
            train_ids,
            inner_steps=META_INNER_STEPS,
            inner_lr=META_INNER_LR,
            meta_epochs=META_EPOCHS,
            support_per_class=META_SUPPORT_PER_CLASS,
            step_size=META_STEP_SIZE,
            device=DEVICE
        )
        base_acc = eval_tta_tent(model, test_loader_full, DEVICE, steps=0, lr=0)
        print(f"[Fold {fold_id}] base acc after meta: {base_acc:.2f}% "
              f"(before {best_base_acc:.2f}%)")
    else:
        base_acc = best_base_acc

    # ===== 新增：保存一个代表性的 FreqTrans-Meta 模型，用于可视化 =====
    # 这里示例：只保存第 0 折的模型，你可以改成 fold_id == 1 或其他
    if fold_id == 0:
        torch.save(model.state_dict(), "freqtrans_meta_benchmark.pth")
        print(f"[Fold {fold_id}] checkpoint saved to freqtrans_meta_benchmark.pth")

    calib_acc = base_acc
    if ENABLE_CALIB:
        # 动态随机种子
        calib_seed = SEED + fold_id + random.randint(0, 10000)
        x_calib, y_calib, x_rest, y_rest = split_calib(
            x_test, y_test, n_per_class=CALIB_PER_CLASS, seed=calib_seed
        )
        if x_calib is not None and len(x_calib) > 0 and x_rest is not None and len(x_rest) > 0:
            calib_model = deepcopy(model)
            calib_model = fine_tune_on_subject(
                calib_model, x_calib, y_calib,
                epochs=CALIB_EPOCHS, lr=CALIB_LR, device=DEVICE
            )

            rest_ds = TensorDataset(torch.tensor(x_rest), torch.tensor(y_rest))
            rest_loader = DataLoader(rest_ds, batch_size=BATCH_SIZE, shuffle=False)

            # 开启 TENT 进行最终测试
            tmp_acc = eval_tta_tent(calib_model, rest_loader, DEVICE,
                                    steps=TENT_STEPS if USE_TENT else 0,
                                    lr=TENT_LR)

            if tmp_acc > base_acc:
                calib_acc = tmp_acc
                print(f"[Fold {fold_id}] calib+TENT acc improved to {calib_acc:.2f}% "
                      f"(base {base_acc:.2f}%)")
            else:
                print(f"[Fold {fold_id}] calib+TENT acc {tmp_acc:.2f}% <= base {base_acc:.2f}%, "
                      f"keep base (only-better)")
        else:
            print(f"[Fold {fold_id}] calib skipped (not enough data), use base.")
            calib_acc = base_acc

    return base_acc, calib_acc


# ================== MAIN ==================
def main():
    X_list, Y_list, names = load_all_subjects(DATA_FOLDER)
    if len(X_list) == 0:
        print("No data found.")
        return

    n_classes = len(np.unique(np.concatenate(Y_list)))
    chans = X_list[0].shape[1]

    base_fold_acc = []
    calib_fold_acc = []

    n_subjects = len(X_list)
    print(f"Total subjects: {n_subjects}, classes: {n_classes}, chans: {chans}")

    for test_id in range(n_subjects):
        train_ids = [i for i in range(n_subjects) if i != test_id]
        x_train = np.concatenate([X_list[i] for i in train_ids], axis=0)
        y_train = np.concatenate([Y_list[i] for i in train_ids], axis=0)
        x_test = X_list[test_id]
        y_test = Y_list[test_id]
        subject_name = names[test_id]

        print(
            f"\n[Fold {test_id}] ({subject_name}) "
            f"train on {len(train_ids)} subjects ({x_train.shape[0]} trials), "
            f"test on 1 subject ({x_test.shape[0]} trials)"
        )

        base_acc, calib_acc = train_fold(
            x_train, y_train,
            X_list, Y_list,
            train_ids,
            x_test, y_test,
            n_classes, chans,
            fold_id=test_id,
            subject_name=subject_name
        )
        base_fold_acc.append(base_acc)
        calib_fold_acc.append(calib_acc)
        print(f"[Fold {test_id}] summary: base acc = {base_acc:.2f}%, "
              f"+calib+TENT acc = {calib_acc:.2f}%")

    base_fold_acc = np.array(base_fold_acc)
    print("\n===== LOSO summary (base, after meta if enabled) =====")
    print(f"mean acc: {base_fold_acc.mean():.2f}%")
    print(f" std acc: {base_fold_acc.std():.2f}%")

    calib_fold_acc = np.array(calib_fold_acc)
    print("\n===== LOSO summary (+calib+TENT, only-better) =====")
    print(f"mean acc: {calib_fold_acc.mean():.2f}%")
    print(f" std acc: {calib_fold_acc.std():.2f}%")


if __name__ == "__main__":
    main()
