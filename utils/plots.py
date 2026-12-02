import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import umap


def get_auto_perplexity(num_samples):
    return min(max(5, num_samples // 100), 30)

def get_auto_marker_size(num_samples):
    # 简洁版，自适应 marker 大小
    return max(1, 50000 // num_samples)


def plot_tsne(embeddings, labels, save_path, title=None, seed=42, use_pca=False, emb_type="tsne"):
    # print(f"plot embeddings -- {emb_type}")
    # 处理输入
    if isinstance(embeddings, torch.Tensor):
        embeddings = embeddings.detach().cpu().numpy()
    else:
        embeddings = np.asarray(embeddings)

    labels = labels.cpu().numpy()
    labels = labels.astype(int)
    labels = labels - labels.min()
    num_classes = labels.max() + 1
    num_samples = embeddings.shape[0]

    # # 自动计算 perplexity 和 marker大小
    perplexity = get_auto_perplexity(num_samples)
    marker_size = get_auto_marker_size(num_samples)

    if emb_type.lower() == "sklearntsne":
        from sklearn.manifold import TSNE
        tsne = TSNE(n_components=2, random_state=seed, perplexity=perplexity) #, perplexity=perplexity
        tsne_embeddings = tsne.fit_transform(embeddings)
    elif emb_type.lower() == "opentsne":
        from openTSNE import TSNE
        tsne = TSNE(n_components=2, n_jobs=8, perplexity=perplexity) # random_state=seed, , perplexity=perplexity
        tsne_embeddings = tsne.fit(embeddings)
    else: # umap
        umap_model = umap.UMAP(n_components=2) # , random_state=seed
        tsne_embeddings = umap_model.fit_transform(embeddings)

    # 绘图
    plt.figure(figsize=(10,10))
    scatter = plt.scatter(tsne_embeddings[:, 0], tsne_embeddings[:, 1], c=labels, alpha=0.7, vmin=0, vmax=num_classes-1, s=marker_size) #
    # plt.colorbar(scatter, label='Class') # colorbar
    # # 处理标题
    # if title is None:
    #     title = os.path.basename(save_path).split('.')[0]
    # plt.title(f"t-SNE ({title})", fontsize=14)

    # 美化图像
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.axis('tight')
    plt.margins(0)
    if save_path is None:
        plt.show()
    else:
        plt.savefig(save_path, dpi=300,bbox_inches='tight'
        ) # , pad_inches=0.1
    plt.close()


def plot_attention_weights(attentions, layer, head, tokens):
    fig, ax = plt.subplots(figsize=(10, 10))
    attention = attentions[layer][0, head].detach().numpy()
    cax = ax.matshow(attention, cmap='viridis')
    ax.set_xticks(range(len(tokens)))
    ax.set_yticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=90)
    ax.set_yticklabels(tokens)
    plt.colorbar(cax)
    plt.title(f'Attention weights - Layer {layer + 1}, Head {head + 1}')
    plt.show()

def plot_alignlogit_entry_heatmap(align_logit, entry_i=0, entry_j=0, save_path=None, title='OT Transport Matrix 1'):
    """
    可视化 align_logit[:, i, j] 并 reshape 成 B×B 热力图
    align_logit: Tensor of shape [B², L, L]
    """
    if isinstance(align_logit, torch.Tensor):
        align_logit = align_logit.detach().cpu().numpy()

    raw_vector = align_logit[:, entry_i, entry_j]  # shape: [B²]
    B = int(np.sqrt(raw_vector.shape[0]))          # 推出 B
    matrix = raw_vector.reshape(B, B)              # reshape 成 [B, B]
    entropy = -np.sum(raw_vector * np.log(raw_vector + 1e-10)) / (B * B)
    logging.info(f"OT Avg: {raw_vector.mean():.4e}, Min: {raw_vector.min():.4f},Max: {raw_vector.max():.4f}, Entropy: {entropy:.4f}")
    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(matrix, cmap="viridis", square=True, annot=False)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("")
    # plt.xlabel("Target")
    # plt.ylabel("Source")
    # plt.title(title) #  or f"align_logit[:, {entry_i}, {entry_j}] → {B}×{B} Heatmap"
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.axis('tight')
    plt.margins(0)
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"OT Heatmap saved to {save_path}")
    else:
        plt.show()

def plot_transport_assignment(optimal_transport_matrix, save_path=None, title="OT Transport Matrix", xticklabels=None, yticklabels=None):
    """
    Visualize a 2D OT transport matrix with optional token and neighbor labels.

    Args:
        optimal_transport_matrix (Tensor): Shape [T, N] or [1, T, N]
        save_path (str, optional): If given, save plot to this path. Otherwise display.
        title (str, optional): Title for the plot.
        xticklabels (list[str], optional): Labels for neighbor axis (columns).
        yticklabels (list[str], optional): Labels for token axis (rows).
    """
    if isinstance(optimal_transport_matrix, torch.Tensor):
        if optimal_transport_matrix.ndimension() == 3:
            optimal_transport_matrix = optimal_transport_matrix.squeeze(0)
        assert optimal_transport_matrix.ndimension() == 2, "OT matrix must be 2D"
        matrix = optimal_transport_matrix.detach().cpu().numpy()
    else:
        matrix = optimal_transport_matrix  # assume numpy

    plt.figure(figsize=(10, 8))
    # ax = sns.heatmap(matrix, cmap='viridis', square=True, cbar=True, annot=False) # , xticklabels=xticklabels, yticklabels=yticklabels
    ax = sns.heatmap(matrix, cmap='viridis', square=True, cbar=True, annot=False, vmin=0,
        vmax=1)  # Set vmin and vmax to control colormap scaling
    ax.set_title(title)
    # ax.set_xlabel("")
    # ax.set_ylabel("")
    # plt.xticks([])
    # plt.yticks([])
    plt.tight_layout()
    plt.axis('tight')
    plt.margins(0)
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Heatmap saved to {save_path}")
    else:
        plt.show()

    plt.close()

def plot_y_disturb(node_id, label_counts, save_path=None, title="Label Distribution for Node and its Neighbors"):
    # 绘制标签分布图
    plt.figure(figsize=(8, 6))
    plt.bar(label_counts.keys(), label_counts.values())
    plt.title(f"Label Distribution for Node {node_id} and its Neighbors")
    plt.xlabel("Label")
    plt.ylabel("Count")
    plt.xticks(list(label_counts.keys()))  # 设置x轴标签为所有不同的标签
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Heatmap saved to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_label_distribution(nodes_to_include, node_id, node_labels, save_path=None, title="Label Distribution for Node and its Neighbors"):
    # # 创建标签到颜色的映射
    unique_labels = np.unique(node_labels)
    # label_colors = {label: color for label, color in zip(unique_labels, mcolors.TABLEAU_COLORS.values())}
    #
    # # 为每个节点分配颜色
    # node_colors = [label_colors[label] for label in node_labels]
    label_matrix = np.array([node_labels])  # 只考虑邻居的标签，所以排除当前节点标签

    # 使用Seaborn绘制热图
    plt.figure(figsize=(8, 2))  # 设置图形大小

    ax = sns.heatmap(label_matrix, annot=True, cmap="Blues", cbar=True, xticklabels=[f"Node {i}" for i in nodes_to_include],
                     yticklabels=["Labels"], linewidths=0.5)
    # 添加标题和标签
    plt.title(f"Label Heatmap for Node {node_id} and its Neighbors")
    plt.xlabel("Node")
    plt.ylabel("Node Labels")

    cbar = ax.collections[0].colorbar
    cbar.set_label('Label Value')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Heatmap saved to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_multiple_metrics(results_df, metrics, save_path, title=None):
    plt.figure(figsize=(8, 6))
    edge_p = results_df["edge_p"].values

    for metric in metrics:
        avg_col = f"{metric}_avg"
        std_col = f"{metric}_std"
        if avg_col not in results_df.columns:
            continue
        y_avg = results_df[avg_col].values
        y_std = results_df[std_col].values
        plt.plot(edge_p, y_avg, label=metric, marker='o')
        plt.fill_between(edge_p, y_avg - y_std, y_avg + y_std, alpha=0.1)

    plt.xlabel("Edge Perturbation")
    plt.ylabel("Metric Value")
    if title:
        plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.show()
    plt.close()
import matplotlib.pyplot as plt
import os

def plot_multiple_metrics_node(df, metrics, save_path, title=None):
    num_metrics = len(metrics)
    num_cols = 3
    num_rows = (num_metrics + num_cols - 1) // num_cols

    fig, axes = plt.subplots(num_rows, num_cols, figsize=(5 * num_cols, 4 * num_rows))
    axes = axes.flatten()

    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        x = df["node_p"]
        y = df[metric]

        ax.scatter(x, y, label=metric, alpha=0.7)
        ax.set_xlabel("node_p")
        ax.set_ylabel(metric)
        ax.set_title(metric)
        ax.grid(True)
        ax.legend()

    # 去除多余子图
    for idx in range(len(metrics), len(axes)):
        fig.delaxes(axes[idx])

    if title:
        fig.suptitle(title, fontsize=16)

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"图保存至 {save_path}")
    plt.show()
    plt.close()

def plot_similarity_distribution(similarities, title, save_path):
    similarities = np.array(similarities)
    plt.figure(figsize=(6, 4))
    plt.hist(similarities, bins=50, color='skyblue', edgecolor='black')
    plt.title(title)
    plt.xlabel('Cosine Similarity')
    plt.ylabel('Frequency')
    plt.grid(True)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
def plot_multiple_metrics_dot(results_df, metrics, save_path, title=None):
    plt.figure(figsize=(8, 6))
    edge_p = results_df["edge_p"].values

    for metric in metrics:
        avg_col = f"{metric}_avg"
        if avg_col not in results_df.columns:
            continue
        y_vals = results_df[avg_col].values
        plt.scatter(edge_p, y_vals, label=metric, s=30)  # s 为点的大小

    plt.xlabel("Edge Perturbation")
    plt.ylabel("Metric Value")
    if title:
        plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.show()
    plt.close()
def plot_multiple_metrics_dot_node(results_df, metrics, save_path, title=None):
    plt.figure(figsize=(8, 6))
    node_p = results_df["node_p"].values

    for metric in metrics:
        avg_col = f"{metric}_avg"
        if avg_col not in results_df.columns:
            continue
        y_vals = results_df[avg_col].values
        plt.scatter(node_p, y_vals, label=metric, s=30)  # s 为点的大小

    plt.xlabel("Edge Perturbation")
    plt.ylabel("Metric Value")
    if title:
        plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.show()
    plt.close()
if __name__ == '__main__':

    # 设置
    save_path = None # show
    save_path = "texas_our.pdf" # show

    title = None
    seed = 0


    # 加载保存的文件
    data = torch.load(rf"D:\AAAAA\code\tags\res\texas\emb_peTrue_finetune_distilbert_ml512_seed0.pt")
    embeddings = data['embeddings']
    logits = data['logits']
    preds = data['predictions']
    labels = data['labels']

    # 画图
    plot_tsne(embeddings=embeddings, labels=labels, save_path=save_path, title=title, seed=seed, use_pca=False, emb_type="tsne")
