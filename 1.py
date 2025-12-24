# -*- coding: utf-8 -*-
"""
可视化 Benchmark 上 FreqTrans-Meta 的：
1) 通道注意力权重热力图
2) 5 名被试在不同特征阶段的 t-SNE 可视化

前提：
- 已经用 main_Benchmark.py 训练好模型并生成 freqtrans_meta_benchmark.pth
"""

import os
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

# ========= 根据你的训练脚本文件名修改这里 =========
from main_Benchmark import (
    SSVEPFormerTH,
    load_all_subjects,
    DATA_FOLDER,
    FS,
    BAND,
    BATCH_SIZE,
    DEVICE,
)

# 训练脚本里保存的模型文件
CHECKPOINT_PATH = "freqtrans_meta_benchmark.pth"


# ---------------------------------------------------------------------
# 1. 载入已训练好的 FreqTrans-Meta 模型
# ---------------------------------------------------------------------
def load_trained_model(X_list, Y_list):
    """
    根据数据自动推断通道数和类别数，载入已训练的 FreqTrans-Meta 模型。
    """
    chans = X_list[0].shape[1]
    all_y = np.concatenate(Y_list, axis=0)
    n_classes = int(all_y.max()) + 1  # 假设标签从 0 开始

    model = SSVEPFormerTH(
        Chans=chans,
        n_classes=n_classes,
        fs=FS,
        band=BAND,
        resolution=0.25,
        drop_rate=0.5,
    ).to(DEVICE)

    state_dict = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"[INFO] 模型已从 {CHECKPOINT_PATH} 载入。")
    return model


# ---------------------------------------------------------------------
# 2. 计算通道注意力并画热力图
# ---------------------------------------------------------------------
def compute_channel_attention(model, X_list, batch_size=BATCH_SIZE):
    """
    针对整套 Benchmark 数据，统计 encoder2 中 Multi-head Attention 的
    通道×通道平均注意力权重（对 batch 和 head 取均值）。

    返回：
        attn_mean: [C, C] 的 numpy 数组，行/列均为通道索引。
    """
    # 把所有被试拼在一起
    X_all = np.concatenate(X_list, axis=0).astype(np.float32)
    dataset = TensorDataset(torch.from_numpy(X_all))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    stats = {"sum": None, "count": 0}

    def attn_hook(module, inputs, output):
        # output: (attn_output, attn_weights)
        _, attn_weights = output  # [B, H, C, C]
        w = attn_weights.detach().cpu()
        if stats["sum"] is None:
            stats["sum"] = torch.zeros(w.size(-2), w.size(-1))
        # 对 batch 和 head 求和
        stats["sum"] += w.sum(dim=(0, 1))
        stats["count"] += w.shape[0] * w.shape[1]

    # 只在第二层 encoder 上注册 hook（最终通道关系）
    handle = model.encoder2.attn.register_forward_hook(attn_hook)

    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(DEVICE)
            _logits, _proj = model(xb)  # 只需触发前向传播

    handle.remove()

    attn_mean = stats["sum"] / stats["count"]  # [C, C]
    return attn_mean.numpy()


def plot_attention_heatmap(attn_matrix, save_path="freqtrans_meta_channel_attention_benchmark.png"):
    """画通道×通道注意力热力图。"""
    plt.figure(figsize=(6, 5), dpi=300)
    im = plt.imshow(attn_matrix, interpolation="nearest", aspect="auto")
    plt.title("Channel-wise Attention (FreqTrans-Meta, Benchmark)")
    plt.xlabel("Source channel index")
    plt.ylabel("Target channel index")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[INFO] 通道注意力热力图已保存: {save_path}")


# ---------------------------------------------------------------------
# 3. 提取多阶段特征并做 5 名被试的 t-SNE
# ---------------------------------------------------------------------
def extract_multi_stage_features(model, X_list, subject_indices, max_trials_per_subj=80):
    """
    对指定的若干被试，提取三个阶段的特征并拉平成向量：
    - F: 频域特征（transform 之后）
    - H_shared: Transformer 主干输出
    - H_subject: 经过 Subject Adapter 之后的被试特异特征
    """
    feats_F = []
    feats_Hshared = []
    feats_Hsubject = []
    subj_ids = []

    model.eval()
    with torch.no_grad():
        for sid in subject_indices:
            X = X_list[sid].astype(np.float32)  # [N, C, T]
            n_trials = X.shape[0]
            n_use = min(n_trials, max_trials_per_subj)

            # 随机抽取若干试次
            idx = np.random.choice(n_trials, n_use, replace=False)
            xb = torch.from_numpy(X[idx]).to(DEVICE)  # [n_use, C, T]

            # 频域变换
            F = model.transform(xb)  # [n_use, C, S]
            # Transformer 主干
            H0 = model.channel_comb(F)      # [n_use, C, S]
            H1 = model.encoder1(H0)         # [n_use, C, S]
            H_shared = model.encoder2(H1)   # [n_use, C, S]
            # 被试适配模块
            H_subject = model.adapter(H_shared)  # [n_use, C, S]

            # 拉平成向量用于 t-SNE
            feats_F.append(F.reshape(n_use, -1).cpu().numpy())
            feats_Hshared.append(H_shared.reshape(n_use, -1).cpu().numpy())
            feats_Hsubject.append(H_subject.reshape(n_use, -1).cpu().numpy())

            subj_ids.extend([sid] * n_use)

    feats_F = np.concatenate(feats_F, axis=0)
    feats_Hshared = np.concatenate(feats_Hshared, axis=0)
    feats_Hsubject = np.concatenate(feats_Hsubject, axis=0)
    subj_ids = np.array(subj_ids)

    return feats_F, feats_Hshared, feats_Hsubject, subj_ids


def plot_tsne_three_stages(
    feats_F,
    feats_Hshared,
    feats_Hsubject,
    subj_ids,
    save_path="freqtrans_meta_tsne_5subjects_benchmark.png",
):
    """
    对三个阶段分别做 t-SNE，并在一张图中画出 5 名被试的分布变化。
    每一列是一个阶段：F / H_shared / H_subject
    """
    stages = [
        ("Frequency-domain features F", feats_F),
        ("Backbone output H_shared", feats_Hshared),
        ("Subject-adapted H_subject", feats_Hsubject),
    ]

    unique_subj = np.unique(subj_ids)
    colors = plt.cm.tab10(np.linspace(0.0, 1.0, len(unique_subj)))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=300)

    for ax, (title, feats) in zip(axes, stages):
        tsne = TSNE(
            n_components=2,
            init="pca",
            random_state=0,
            perplexity=30,
        )
        Z = tsne.fit_transform(feats)  # [N, 2]

        for c, sid in zip(colors, unique_subj):
            mask = subj_ids == sid
            ax.scatter(
                Z[mask, 0],
                Z[mask, 1],
                s=8,
                alpha=0.8,
                c=[c],
                label=f"Subject {sid + 1}" if title == "Frequency-domain features F" else None,
            )

        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])

    # 只在第一幅子图上画图例，避免重复
    axes[0].legend(loc="best", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"[INFO] t-SNE 可视化已保存: {save_path}")


# ---------------------------------------------------------------------
# 4. 主函数：一步生成热力图 + t-SNE 图
# ---------------------------------------------------------------------
def main():
    # 读取所有被试的 Benchmark 数据
    print("[INFO] 正在加载 Benchmark 数据集 ...")
    X_list, Y_list, names = load_all_subjects(DATA_FOLDER)
    print(f"[INFO] 共加载 {len(X_list)} 名被试。")

    # 载入训练好的 FreqTrans-Meta 模型
    print("[INFO] 正在载入训练好的 FreqTrans-Meta Benchmark 模型 ...")
    model = load_trained_model(X_list, Y_list)

    # 1) 通道注意力热力图
    print("[INFO] 正在统计通道注意力权重 ...")
    attn_matrix = compute_channel_attention(model, X_list)
    plot_attention_heatmap(attn_matrix)

    # 2) 5 名被试多阶段 t-SNE（默认取前 5 个被试，可根据需要改索引）
    print("[INFO] 正在提取 5 名被试的多阶段特征并进行 t-SNE ...")
    subject_indices = [0, 1, 2, 3, 4]  # 对应前 5 个被试
    feats_F, feats_Hshared, feats_Hsubject, subj_ids = extract_multi_stage_features(
        model,
        X_list,
        subject_indices,
        max_trials_per_subj=80,
    )
    plot_tsne_three_stages(feats_F, feats_Hshared, feats_Hsubject, subj_ids)


if __name__ == "__main__":
    main()
