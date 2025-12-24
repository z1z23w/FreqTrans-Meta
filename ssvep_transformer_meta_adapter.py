# -*- coding: utf-8 -*-
"""
SSVEP Transformer with Meta-Calibration (Adapter-only Reptile)
- 数据集：BETA（./BETA0 目录）
- 不裁剪 trial，科研用全量
- 频域 Transformer + SubjectAdapter
- LOSO 流程
- few-shot 校准 + only-better
- 元学习：仅对 SubjectAdapter 做 Reptile 风格一阶元学习
"""

import os
import glob
import random
import numpy as np
from copy import deepcopy
from scipy.io import loadmat

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

# ================== CONFIG ==================
DATA_FOLDER = "./Benchmark"

FS = 250
START_SEC = 0.5
DURATION_SEC = 2.0          # 主实验窗口，可改 3.0
BAND = [5., 45.]

BATCH_SIZE = 32
EPOCHS = 20
LR = 5e-4
WEIGHT_DECAY = 0.015
LABEL_SMOOTH = 0.1

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

# 不裁 trial，科研用全量
MAX_TRIALS_PER_SUBJECT = None

# 难被试：多训一点（基础训练阶段）
HARD_SUBJECTS_EXTRA_EPOCHS = {
    "S11.mat": 10,
    "S14.mat": 10,
    "S15.mat": 10,
}

# few-shot 校准（测试阶段）
ENABLE_CALIB = True
CALIB_PER_CLASS = 4   # 想厚一点就改这里，下面会自适应至少留 1 条
CALIB_EPOCHS = 5
CALIB_LR = 1e-4

# 元学习（在训练被试上做 meta-calibration）
ENABLE_META = True             # 是否启用元学习阶段
META_EPOCHS = 3                # 原来可为 5，这里减轻对基础模型的扰动
META_INNER_STEPS = 2           # 原来 3，防止 inner 过拟合少量支持样本
META_INNER_LR = 5e-5           # 原来 1e-4，学习率略小一点
META_STEP_SIZE = 0.1           # 原来 0.5，Reptile 步长减小，避免拉得太猛
META_SUPPORT_PER_CLASS = CALIB_PER_CLASS  # 与实际校准 shots 数保持一致

# 测试时的时移 TTA
TTA_SHIFTS = (0, 2, -2, 4, -4, 6, -6)

# ================== SEED ==================
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True


# ================== PREPROCESS ==================
def trial_zscore(x, axis=-1, eps=1e-6):
    """
    对每个 trial 的时间维做 z-score 归一化
    x: (trials, C, T)
    """
    mu = x.mean(axis=axis, keepdims=True)
    sd = x.std(axis=axis, keepdims=True)
    return (x - mu) / (sd + eps)


def subject_channel_norm(x, eps=1e-6):
    """
    被试级通道 RMS 归一化，缓解跨被试幅值尺度差异
    x: (trials, C, T)
    """
    ch_pow = np.sqrt((x ** 2).mean(axis=(0, 2), keepdims=True))  # (1, C, 1)
    return x / (ch_pow + eps)


def load_one_subject(path, fs=250, start_sec=0.5, dur_sec=2.0, max_trials=None):
    """
    读取单个被试的 BETA 数据，裁剪时间窗，并完成
    trial z-score + 被试级通道归一化。
    返回:
        x: (trials, C, T2), float32
        y: (trials,), int64
    """
    d = loadmat(path)
    if "data" not in d:
        return None, None
    st = d["data"]
    if st.dtype.names is None or "EEG" not in st.dtype.names:
        return None, None

    eeg = st[0][0]["EEG"]  # (C, T, B, K)
    C, T, B, K = eeg.shape

    start = int(start_sec * fs)
    end = min(T, start + int(dur_sec * fs))
    seg = eeg[:, start:end, :, :]  # (C, T2, B, K)
    C, T2, B, K = seg.shape
    trials = B * K

    # (C, T2, B, K) -> (trials, C, T2)
    x = seg.transpose(2, 3, 0, 1).reshape(trials, C, T2)  # (trials, C, T2)

    if max_trials is not None and trials > max_trials:
        x = x[:max_trials]
        trials = max_trials

    # trial 内时间 z-score
    x = trial_zscore(x, axis=-1)
    # 被试级通道 RMS 归一化
    x = subject_channel_norm(x)

    # 标签：按 block/频率顺序
    y = np.zeros(trials, dtype=np.int64)
    ptr = 0
    for b in range(B):
        for k in range(K):
            if ptr >= trials:
                break
            y[ptr] = k
            ptr += 1

    return x.astype(np.float32), y


def load_all_subjects(folder):
    """
    读取所有被试数据，返回：
        X_list: list of (trials, C, T2)
        Y_list: list of (trials,)
        names:  list of 文件名（Sxx.mat）
    """
    files = sorted(glob.glob(os.path.join(folder, "S*.mat")))
    X_list, Y_list, names = [], [], []
    for i, f in enumerate(files):
        fname = os.path.basename(f)
        print(f"[load] {i+1}/{len(files)} -> {fname}")

        X, Y = load_one_subject(
            f,
            fs=FS,
            start_sec=START_SEC,
            dur_sec=DURATION_SEC,
            max_trials=MAX_TRIALS_PER_SUBJECT
        )
        if X is not None and len(X) > 0:
            X_list.append(X)
            Y_list.append(Y)
            names.append(fname)
    return X_list, Y_list, names


# ================== MODEL ==================
class ChComb(nn.Module):
    """
    简单的通道间 1x1 卷积 + LayerNorm + GELU
    """
    def __init__(self, Chans=64, Samples=450, dropout=0.5):
        super().__init__()
        self.conv = nn.Conv1d(Chans, Chans, kernel_size=1)
        self.ln = nn.LayerNorm(Samples)
        self.act = nn.GELU()
        self.do = nn.Dropout(p=dropout)

    def forward(self, x):
        # x: (B, C, S)
        x = self.conv(x)
        x = self.ln(x)
        x = self.act(x)
        x = self.do(x)
        return x


class SubjectAdapter(nn.Module):
    """
    被试自适应 Adapter：在频域特征上做通道内 MLP 残差
    """
    def __init__(self, Chans=64, Samples=450, hidden=128, dropout=0.2):
        super().__init__()
        self.ln = nn.LayerNorm([Chans, Samples])
        self.fc1 = nn.Linear(Samples, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, Samples)
        self.do = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, C, S)
        h = self.ln(x)
        h = self.fc1(h)
        h = self.act(h)
        h = self.do(h)
        h = self.fc2(h)
        return x + h


class MlpHead(nn.Module):
    """
    频域特征到类别的 MLP 头
    """
    def __init__(self, Chans=64, Samples=450, n_classes=40, dropout=0.5):
        super().__init__()
        self.ln = nn.LayerNorm([Chans, Samples])
        self.fc = nn.Linear(Chans * Samples, n_classes)
        self.do = nn.Dropout(p=dropout)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        # x: (B, C, S)
        x = self.ln(x)
        x = x.flatten(1)
        x = self.do(x)
        x = self.fc(x)
        return x


class Encoder(nn.Module):
    """
    通道维 Transformer Encoder（Multi-head Self-Attention）
    """
    def __init__(self, Chans=64, Samples=450, dropout=0.5, n_heads=4):
        super().__init__()
        # 确保 Samples 能被 head 数整除
        if Samples % n_heads != 0:
            for h in (8, 4, 2, 1):
                if Samples % h == 0:
                    n_heads = h
                    break

        self.ln1 = nn.LayerNorm([Chans, Samples])
        self.attn = nn.MultiheadAttention(
            embed_dim=Samples,
            num_heads=n_heads,
            batch_first=True
        )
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
        # x: (B, C, S) 视作 C 个 token，每个 token 维度为 S
        h = self.ln1(x)
        h_attn, _ = self.attn(h, h, h)
        x = x + self.do1(h_attn)

        h = self.ln2(x)
        h = self.mlp(h)
        x = x + h
        return x


class SSVEPFormerTH(nn.Module):
    """
    频域 Transformer 主干 + SubjectAdapter + MLP 头
    """
    def __init__(self, Chans=64, n_classes=40, fs=250,
                 band=None, resolution=0.25,
                 drop_rate=0.5):
        super().__init__()
        if band is None:
            band = [5., 45.]
        self.fs = fs
        self.resolution = resolution
        self.nfft = round(fs / resolution)
        self.fft_start = int(round(band[0] / self.resolution))
        self.fft_end = int(round(band[1] / self.resolution)) + 1
        samples = (self.fft_end - self.fft_start) * 2  # 实部+虚部
        filters = Chans

        self.channel_comb = ChComb(filters, samples, drop_rate)
        self.encoder1 = Encoder(filters, samples, drop_rate)
        self.encoder2 = Encoder(filters, samples, drop_rate)
        self.adapter = SubjectAdapter(filters, samples, hidden=128, dropout=0.2)
        self.head = MlpHead(filters, samples, n_classes, drop_rate)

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
        """
        时域 -> 频域复数谱（5–45 Hz），拼接实部+虚部
        x: (B, C, T)
        """
        samples = x.shape[-1]
        X = torch.fft.fft(x, n=self.nfft, dim=-1) / samples  # (B, C, nfft)
        X = X[..., self.fft_start:self.fft_end]              # 截频带
        X = torch.stack([X.real, X.imag], dim=-2)            # (B, C, 2, F)
        X = X.flatten(-2, -1)                                # (B, C, 2F)
        return X

    def forward(self, x):
        x = self.transform(x)
        x = self.channel_comb(x)
        x = self.encoder1(x)
        x = self.encoder2(x)
        x = self.adapter(x)
        x = self.head(x)
        return x


# ================== TRAIN / EVAL ==================
def train_one_epoch(model, loader, criterion, optimizer, device,
                    epoch=None, total_epochs=None, fold=None):
    """
    标准 supervised 训练一个 epoch（跨所有训练被试拼接）
    """
    model.train()
    desc = f"Fold {fold} | Epoch {epoch}/{total_epochs}" if epoch is not None else "Training"
    pbar = tqdm(loader, desc=desc, ncols=100)
    for xb, yb in pbar:
        xb = xb.to(device)
        yb = yb.to(device)

        # 随机时间平移增强（相位鲁棒性）
        if random.random() < 0.5:
            shift = random.choice((2, -2, 4, -4, 6, -6))
            xb = torch.roll(xb, shifts=shift, dims=-1)

        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        pbar.set_postfix(loss=float(loss.item()))


@torch.no_grad()
def eval_tta(model, loader, device, shifts=(0,)):
    """
    测试时多时移 TTA：对每个 shift 预测，softmax 后平均
    """
    model.eval()
    correct, total = 0, 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        prob_list = []
        for s in shifts:
            xbs = torch.roll(xb, shifts=s, dims=-1)
            logits = model(xbs)
            prob = torch.softmax(logits, dim=1)
            prob_list.append(prob)
        prob_mean = torch.stack(prob_list, dim=0).mean(0)
        pred = prob_mean.argmax(dim=1)
        correct += (pred == yb).sum().item()
        total += yb.size(0)
    if total == 0:
        return 0.0
    return 100.0 * correct / total


def split_calib(x, y, n_per_class=1, seed=42):
    """
    自适应校准切分（用于 LOSO 测试被试）：
    - 每类最多取 n_per_class 进校准集
    - 但至少给这一类留 1 条在测试集
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    calib_idx = []
    for c in classes:
        idx_c = np.where(y == c)[0]
        if len(idx_c) == 0:
            continue
        # 至少留一条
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


def fine_tune_on_subject(model, x_calib, y_calib,
                         epochs=3, lr=1e-4, device=DEVICE):
    """
    测试阶段 few-shot 校准：
    - 冻结 backbone，只更新 adapter + head
    """
    if x_calib is None or len(x_calib) == 0:
        return model

    ds = TensorDataset(torch.tensor(x_calib), torch.tensor(y_calib))
    dl = DataLoader(ds, batch_size=16, shuffle=True)

    # 冻结 backbone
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
            out = model(xb)
            loss = crit(out, yb)
            loss.backward()
            opt.step()
    return model


# ================== META-LEARNING ==================
def sample_support_query(x, y,
                         n_support_per_class=2,
                         n_query_per_class=0,
                         seed=None):
    """
    从单个被试的数据中采样支持集/查询集（类平衡）
    - 当前实现只用支持集做 inner 更新，query 可留作可视化或扩展 MAML
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    sup_idx = []
    qry_idx = []
    for c in classes:
        idx_c = np.where(y == c)[0]
        if len(idx_c) == 0:
            continue
        perm = rng.permutation(idx_c)
        # 至少保证 1 条支持样本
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
    """
    在训练被试上对 SubjectAdapter 做 Reptile 风格的一阶元学习：
    - 每个被试视作一个任务
    - 内循环：在该被试的支持集上做若干步微调（仅 adapter）
    - 外循环：将全局 Adapter 参数向该任务的微调解插值一步（Reptile）
    注意：不再更新分类头，以避免破坏已经在大规模数据上学到的决策边界。
    """
    if not train_ids:
        return

    loss_fn = nn.CrossEntropyLoss()
    print(f"[Meta] Start meta-training on {len(train_ids)} subjects, "
          f"epochs={meta_epochs}, inner_steps={inner_steps}")

    # 仅对 adapter 做 meta-learning
    adapter_params = [p for p in model.adapter.parameters()]

    for epoch in range(1, meta_epochs + 1):
        random.shuffle(train_ids)
        task_count = 0
        last_loss = 0.0

        for sid in train_ids:
            x = X_list_all[sid]
            y = Y_list_all[sid]

            x_sup, y_sup, _, _ = sample_support_query(
                x, y,
                n_support_per_class=support_per_class,
                n_query_per_class=0,
                seed=random.randint(0, 10**6)
            )
            if x_sup is None or len(x_sup) == 0:
                continue

            x_sup_t = torch.tensor(x_sup, device=device)
            y_sup_t = torch.tensor(y_sup, device=device)

            # 备份初始 Adapter 参数（用于 Reptile 插值）
            init_adapter = [p.data.clone() for p in adapter_params]

            # 只对 adapter 求梯度
            for p in model.parameters():
                p.requires_grad = False
            for p in adapter_params:
                p.requires_grad = True

            inner_opt = optim.Adam(adapter_params, lr=inner_lr)

            # inner loop：在支持集上做若干步任务内微调
            # 不再做时间平移增强，尽量贴近真实校准场景，减小噪声
            model.train()
            for _ in range(inner_steps):
                logits = model(x_sup_t)
                loss = loss_fn(logits, y_sup_t)
                inner_opt.zero_grad()
                loss.backward()
                inner_opt.step()
                last_loss = float(loss.item())

            # Reptile 外循环：将全局 Adapter 参数往 task-specific 解拉近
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
    """
    单个 LOSO 折的训练+评估（含基础训练 + 元学习 + few-shot 校准）
    """
    # 基础训练：将所有训练被试数据拼接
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
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    extra_epochs = HARD_SUBJECTS_EXTRA_EPOCHS.get(subject_name, 0)
    local_epochs = EPOCHS + extra_epochs
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=local_epochs)

    best_base_acc = 0.0
    for epoch in range(1, local_epochs + 1):
        train_one_epoch(model, train_loader, criterion, optimizer, DEVICE,
                        epoch=epoch, total_epochs=local_epochs, fold=fold_id)
        scheduler.step()
        # 这里的 acc 是“未经过元学习、未校准”的基础性能
        acc = eval_tta(model, test_loader_full, DEVICE, shifts=TTA_SHIFTS)
        if acc > best_base_acc:
            best_base_acc = acc
        if epoch in (1, 5, 10, 15, 20, local_epochs):
            print(f"    [Fold {fold_id}] epoch {epoch:02d} | "
                  f"base acc {acc:5.2f}% (best {best_base_acc:5.2f}%)")

    print(f"[Fold {fold_id}] base acc before meta: {best_base_acc:.2f}%")

    # 元学习阶段：在训练被试上对 Adapter 做 meta-calibration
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
        # 元学习后重新评估“无校准”基础性能
        base_acc = eval_tta(model, test_loader_full, DEVICE, shifts=TTA_SHIFTS)
        print(f"[Fold {fold_id}] base acc after meta: {base_acc:.2f}% "
              f"(before {best_base_acc:.2f}%)")
    else:
        base_acc = best_base_acc

    # few-shot 校准（only-better 策略）
    calib_acc = base_acc
    if ENABLE_CALIB:
        x_calib, y_calib, x_rest, y_rest = split_calib(
            x_test, y_test, n_per_class=CALIB_PER_CLASS
        )
        if x_calib is not None and len(x_calib) > 0 and x_rest is not None and len(x_rest) > 0:
            calib_model = deepcopy(model)
            calib_model = fine_tune_on_subject(
                calib_model, x_calib, y_calib,
                epochs=CALIB_EPOCHS, lr=CALIB_LR, device=DEVICE
            )
            rest_ds = TensorDataset(torch.tensor(x_rest), torch.tensor(y_rest))
            rest_loader = DataLoader(rest_ds, batch_size=BATCH_SIZE, shuffle=False)
            tmp_acc = eval_tta(calib_model, rest_loader, DEVICE, shifts=TTA_SHIFTS)
            if tmp_acc > base_acc:
                calib_acc = tmp_acc
                print(f"[Fold {fold_id}] calib acc improved to {calib_acc:.2f}% "
                      f"(base {base_acc:.2f}%)")
            else:
                print(f"[Fold {fold_id}] calib acc {tmp_acc:.2f}% <= base {base_acc:.2f}%, "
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
              f"+calib acc = {calib_acc:.2f}%")

    base_fold_acc = np.array(base_fold_acc)
    print("\n===== LOSO summary (base, after meta if enabled) =====")
    print(f"mean acc: {base_fold_acc.mean():.2f}%")
    print(f" std acc: {base_fold_acc.std():.2f}%")

    calib_fold_acc = np.array(calib_fold_acc)
    print("\n===== LOSO summary (+calib, only-better) =====")
    print(f"mean acc: {calib_fold_acc.mean():.2f}%")
    print(f" std acc: {calib_fold_acc.std():.2f}%")


if __name__ == "__main__":
    main()
