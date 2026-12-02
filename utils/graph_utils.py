import os

import scipy as sp
import torch
import torch.nn.functional as F
import logging

import matplotlib.pyplot as plt

import numpy as np
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from torch_geometric.utils import coalesce, to_undirected, to_dense_adj
from torch_sparse import SparseTensor
from torch_geometric.utils import subgraph
from collections import defaultdict


def adjacency_to_edge_index(adj):
    """
    Convert an adjacency matrix (shape: [node_num, node_num])
    to an edge list format with shape [2, num_edges].

    Parameters:
      adj: numpy.ndarray or torch.Tensor of shape (node_num, node_num)
           where a nonzero (or True) entry indicates the presence of an edge.

    Returns:
      edge_index: numpy array with shape (2, num_edges)
    """
    # If the input is a torch.Tensor, convert it to a numpy array
    if isinstance(adj, torch.Tensor):
        adj = adj.numpy()

    # Get the row and column indices of nonzero values (i.e. the edges)
    row, col = np.where(adj)

    # Stack these indices to form an array of shape [2, num_edges]
    edge_index = np.vstack((row, col))
    return edge_index


# Example usage:
# Suppose `adj` is your adjacency matrix of shape (node_num, node_num)
# edge_index = adjacency_to_edge_index(adj)
def precompute_neighbor_features_undirected_mask(node_features, edge_index, max_num_neighbors):
    from collections import defaultdict
    import torch

    num_nodes, dim = node_features.size()
    neighbors_dict = defaultdict(list)

    # 构建邻接表（双向）
    edge_index = torch.cat([edge_index, edge_index[[1, 0], :]], dim=1)
    for src, dst in zip(edge_index[0], edge_index[1]):
        neighbors_dict[src.item()].append(dst.item())

    # 初始化邻居张量和 mask
    neighbor_features = torch.zeros(num_nodes, max_num_neighbors, dim)
    mask = torch.zeros(num_nodes, max_num_neighbors, dtype=torch.int)

    for node in range(num_nodes):
        neighbors = neighbors_dict[node]
        if len(neighbors) == 0:
            neighbors = [node]  # fallback to self-loop
        if len(neighbors) > max_num_neighbors:
            neighbors = neighbors[:max_num_neighbors]
        neighbor_features[node, :len(neighbors)] = node_features[neighbors]
        mask[node, :len(neighbors)] = 1

    return neighbor_features, mask


def precompute_neighbor_features_undirected_mask0(node_features, edge_index, max_num_neighbors):
    """
    针对无向图，基于 edge_index 构建每个节点的邻居特征张量，并返回掩码矩阵以标记有效邻居。

    Args:
        node_features (torch.Tensor): 节点特征，形状为 (num_nodes, embedding_dim)。
        edge_index (torch.Tensor): 形状为 (2, num_edges) 的 edge_index 张量，表示无向图的边。
        max_num_neighbors (int): 限制的最大邻居数量。

    Returns:
        tuple:
            - torch.Tensor: 每个节点的邻居特征矩阵，形状为 (num_nodes, max_num_neighbors, embedding_dim)。
            - torch.Tensor: 掩码矩阵，形状为 (num_nodes, max_num_neighbors)，标记有效邻居。
    """
    num_nodes = node_features.size(0)
    embedding_dim = node_features.size(1)

    # 初始化邻居特征矩阵和掩码矩阵
    neighbor_features = torch.full((num_nodes, max_num_neighbors, embedding_dim), -1.0)
    mask = torch.zeros((num_nodes, max_num_neighbors), dtype=torch.int)

    # 遍历每个节点，找到其邻居并填充邻居特征和掩码
    for node in range(num_nodes):
        neighbors = edge_index[1, edge_index[0] == node]  # 找到当前节点的所有邻居

        # 限制邻居数量
        if neighbors.size(0) > max_num_neighbors:
            neighbors = neighbors[:max_num_neighbors]

        # 填充邻居特征和掩码
        neighbor_features[node, :neighbors.size(0)] = node_features[neighbors]
        mask[node, :neighbors.size(0)] = 1  # 有效邻居位置设为1

    return neighbor_features, mask


def hedge(G, labels):
    # Count edges where the labels of the two connected nodes are the same
    same_label_edges = sum(1 for u, v in G.edges if labels[u] == labels[v])
    # Total number of edges in the graph
    total_edges = len(G.edges)
    # Return the proportion of edges with nodes of the same label
    return same_label_edges / total_edges if total_edges > 0 else 0


def add_random_edges(data, p):
    n = data.num_nodes
    m = data.num_edges
    num_edges_to_add = int(p * m)
    edge_index_to_add = torch.randint(0, n, (2, num_edges_to_add), dtype=torch.long)
    edge_index_to_add = to_undirected(edge_index_to_add)
    data.edge_index = torch.cat([data.edge_index, edge_index_to_add], dim=1)
    return data


def del_random_edges(data, p):
    n = data.num_nodes
    m = data.num_edges
    num_edges_to_del = int(p * m)
    if p == 0:
        return data
    edges_to_del = torch.randperm(m)[:num_edges_to_del]
    mask = torch.ones(m, dtype=torch.bool)
    mask[edges_to_del] = False
    data.edge_index = data.edge_index[:, mask]
    return data


def random_disturb_edges(data, p):
    n = data.num_nodes
    m = data.num_edges
    num_edges_to_disturb = int(p * m)
    if p > 0:
        edge_index_to_add = torch.randint(0, n, (2, num_edges_to_disturb), dtype=torch.long)
        edge_index_to_add = to_undirected(edge_index_to_add)
        data.edge_index = torch.cat([data.edge_index, edge_index_to_add], dim=1)
    elif p < 0:
        edges_to_del = torch.randperm(m)[:abs(num_edges_to_disturb)]
        mask = torch.ones(m, dtype=torch.bool)
        mask[edges_to_del] = False
        data.edge_index = data.edge_index[:, mask]
    else:
        pass
    return data

def random_disturb_edges_strict(num_nodes, edge_index, p):
    """
    对图进行严格扰动：
    - p > 0 时：添加 p 条新的非重复边（保证不在原图中）
    - p < 0 时：删除 p 条边（只删一半对称边）
    - 返回扰动后的 edge_index，保证对称无重边
    """
    from torch_geometric.utils import to_undirected, coalesce
    device = edge_index.device
    edge_index = deduplicate_edge_index(edge_index, num_nodes=num_nodes)

    if p == 0:
        return edge_index

    n = num_nodes
    existing_set = set((u.item(), v.item()) for u, v in edge_index.t())
    existing_set |= set((v, u) for (u, v) in existing_set)  # 补全对称边

    if p > 0:
        added = set()
        while len(added) < p:
            u = torch.randint(0, n, (1,)).item()
            v = torch.randint(0, n, (1,)).item()
            if u == v: continue
            if (u, v) in existing_set or (v, u) in existing_set: continue
            added.add((u, v))
            added.add((v, u))
        added_edges = torch.tensor(list(added), dtype=torch.long, device=device).t()
        edge_index = torch.cat([edge_index, added_edges], dim=1)
        print(f"[+] Added {len(added) // 2} new edges.")

    elif p < 0:
        # 删除 p 条边（只从 u < v 中挑）
        edge_index = edge_index[:, edge_index[0] < edge_index[1]]
        m = edge_index.size(1)
        if abs(p) > m:
            raise ValueError(f"Cannot delete {abs(p)} edges; only {m} unique undirected edges available.")
        perm = torch.randperm(m, device=device)
        keep_mask = torch.ones(m, dtype=torch.bool, device=device)
        keep_mask[perm[:abs(p)]] = False
        edge_index = edge_index[:, keep_mask]
        edge_index = to_undirected(edge_index, num_nodes=num_nodes)
        print(f"[-] Deleted {abs(p)} edges.")

    edge_index = deduplicate_edge_index(edge_index, num_nodes=num_nodes)
    return edge_index

def random_disturb_edges_y(num_nodes, edge_index, p,labels):
    """
    对图进行严格扰动：
    - p > 0 时：添加 p 条新的非重复边（保证不在原图中）
    - p < 0 时：删除 p 条边（只删一半对称边）
    - 返回扰动后的 edge_index，保证对称无重边
    """
    from torch_geometric.utils import to_undirected, coalesce
    device = edge_index.device
    edge_index = deduplicate_edge_index(edge_index, num_nodes=num_nodes)

    if p == 0:
        return edge_index

    n = num_nodes
    existing_set = set((u.item(), v.item()) for u, v in edge_index.t())
    existing_set |= set((v, u) for (u, v) in existing_set)  # 补全对称边

    if p > 0:
        added = set()
        while len(added) < p:
            u = torch.randint(0, n, (1,)).item()
            v = torch.randint(0, n, (1,)).item()
            if u == v:
                continue
            if (u, v) in existing_set or (v, u) in existing_set:
                continue
            if labels[u] == labels[v]:
                continue
            added.add((u, v))
            added.add((v, u))
        added_edges = torch.tensor(list(added), dtype=torch.long, device=device).t()
        edge_index = torch.cat([edge_index, added_edges], dim=1)
        print(f"[+] Added {len(added) // 2} new edges.")
        edge_index = deduplicate_edge_index(edge_index, num_nodes=num_nodes)
        print(f"[+] Added {len(added) // 2} new edges.")

    elif p < 0:
        # 删除 p 条边（只从 u < v 中挑）
        edge_index = edge_index[:, edge_index[0] < edge_index[1]]
        row, col = edge_index
        mask = (labels[row] == labels[col])
        indices_same = mask.nonzero(as_tuple=True)[0]
        m = edge_index.size(1)
        if abs(p) < m:
            # raise ValueError(f"Cannot delete {abs(p)} edges; only {m} unique undirected edges available.")
            # perm = torch.randperm(m, device=device)
            selected = indices_same[torch.randperm(len(indices_same))[:p]]
            keep_mask = torch.ones(m, dtype=torch.bool, device=device)
            # keep_mask[perm[:abs(p)]] = False
            keep_mask[selected] = False
            edge_index = edge_index[:, keep_mask]
            print(f"[-] Deleted {abs(p)} edges.")
            edge_index = deduplicate_edge_index(edge_index, num_nodes=num_nodes)
    return edge_index

def random_disturb_edges_fast(num_nodes, edge_index, p, seed=0):
    # Get device (GPU or CPU)
    device = edge_index.device
    num_edges = edge_index.shape[1]
    n = num_nodes
    m = num_edges
    # num_edges_to_disturb = int(p * m)
    num_edges_to_disturb = p
    # Add edges
    if p > 0:
        edge_index_to_add = torch.randint(0, n, (2, num_edges_to_disturb), dtype=torch.long, device=device)

        # Check for existing edges
        existing_edges_mask = torch.zeros(n, n, dtype=torch.bool, device=device)
        existing_edges_mask[edge_index[0], edge_index[1]] = True
        existing_edges_mask[edge_index[1], edge_index[0]] = True  # For undirected graphs

        # Filter out edges that already exist using tensor-based operations
        mask_add = ~existing_edges_mask[edge_index_to_add[0], edge_index_to_add[1]]
        edge_index_to_add = edge_index_to_add[:, mask_add]

        # Add new edges
        edge_index = torch.cat([edge_index, edge_index_to_add], dim=1)
        edge_index = deduplicate_edge_index(edge_index, num_nodes=num_nodes)
    # Remove edges
    elif p < 0:
        edge_index = edge_index[:, edge_index[0] < edge_index[1]]  # 只保留 u < v 的边
        m = edge_index.size(1)
        edges_to_del = torch.randperm(m, device=device)[:abs(num_edges_to_disturb)]
        mask = torch.ones(m, dtype=torch.bool, device=device)
        mask[edges_to_del] = False
        edge_index = edge_index[:, mask]
        edge_index = deduplicate_edge_index(edge_index, num_nodes=num_nodes)
    return edge_index


def hnode(G, labels):
    # Iterate over each node in the graph
    return sum(  # For each node, calculate the proportion of neighbors that share the same label
        sum(1 for u in G.neighbors(v) if labels[u] == labels[v]) / len(list(G.neighbors(v))) for v in
        G.nodes) / len(G.nodes)  # Return the average for all nodes



import torch

def hclass(G, labels):
    # Group nodes by their class labels
    class_nodes = defaultdict(list)
    for v, label in labels.items():
        class_nodes[label].append(v)

    total_classes = len(class_nodes)
    total_nodes = len(G.nodes)
    hclass_value = 0

    # For each class, calculate homophily based on neighbors
    for class_label, nodes in class_nodes.items():
        D_k = sum(len(list(G.neighbors(v))) for v in nodes)  # Total degree of nodes in the class
        n_k = len(nodes)  # Number of nodes in the class
        intra_class_edges = sum(
            sum(1 for u in G.neighbors(v) if labels[u] == labels[v]) for v in nodes  # Count same-label neighbors
        )
        # Add the homophily score for the current class
        hclass_value += max((intra_class_edges / D_k) - (n_k / total_nodes), 0  # Ensure the result is non-negative
                            )

    # Normalize by the number of classes
    return hclass_value / (total_classes - 1) if total_classes > 1 else 0


def hagg(G, labels, features):
    # Create a mapping of node features and labels
    feature_labels = {v: (features[v], labels[v]) for v in G.nodes}
    # Calculate the aggregated homophily score
    aggregated_values = sum(  # Count how many neighbors have the same label as the current node
        sum(1 for u in G.neighbors(v) if feature_labels[u][1] == feature_labels[v][1]) for v in G.nodes)
    # Return the aggregated homophily value normalized by the number of edges
    return aggregated_values / len(G.edges) if len(G.edges) > 0 else 0


def hge(G, embeddings, labels):
    # Calculate the homophily score based on embeddings and neighbors' labels
    return sum(  # Count how many neighbors have the same label and positive embedding similarity
        sum(1 for u in G.neighbors(v) if np.dot(embeddings[u], embeddings[v]) > 0 and labels[u] == labels[v]) for v in
        G.nodes) / sum(len(list(G.neighbors(v))) for v in G.nodes)  # Normalize by total neighbors


def hadj(G, labels):
    # Calculate the homophily based on edges
    hedge_value = hedge(G, labels)
    # Sum the squared degrees of each node
    degree_squared_sum = sum(len(list(G.neighbors(v))) ** 2 for v in G.nodes)
    total_edges = len(G.edges)
    # Return the normalized homophily score
    return hedge_value / (1 - (degree_squared_sum / (2 * total_edges)) ** 2) if total_edges > 0 else 0


def li(G, labels):
    # Calculate the label information based on neighbors' labels
    return sum(sum(1 for u in G.neighbors(v) if labels[u] == labels[v]) / len(list(G.neighbors(v))) for v in
               G.nodes) / len(G.nodes)  # Return the average over all nodes


def get_token_embeddings(text, tokenizer, model):
    tokens = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
    with torch.no_grad():
        outputs = model(**tokens)
    return outputs.last_hidden_state.to(device)  # Shape: [batch_size, sequence_length, hidden_size]


# Function to compute token-level cosine similarity between two nodes' texts on GPU
def compute_fine_grained_heterophily(token_emb, edge_index, max_length, model_name, plot_dir=None):
    fine_grained_dissimilarities = []
    max_similarity = float('-inf')  # Initialize to negative infinity
    min_similarity = float('inf')  # Initialize to positive infinity
    similarity_scores = []

    for i in range(edge_index.shape[1]):
        u = edge_index[0, i].item()
        v = edge_index[1, i].item()

        # embedding_u = token_emb[u].to(device)
        # embedding_v = token_emb[v].to(device)
        # embedding_u = F.normalize(embedding_u, dim=1)
        # embedding_v = F.normalize(embedding_v, dim=1)
        # Cosine similarity between each token in u and v using GPU
        similarities = F.cosine_similarity(token_emb[u], token_emb[v], dim=0)
        similarities = torch.clamp(similarities, -1.0, 1.0)
        similarity_scores.extend(similarities.cpu().numpy().tolist())

        # Aggregate the cosine similarity across all tokens
        dissimilarity = 1 - np.abs(torch.mean(similarities).cpu().numpy())  # Use the absolute value to avoid negative similarity
        fine_grained_dissimilarities.append(dissimilarity)

        # Track the maximum and minimum similarity values
        max_similarity = max(max_similarity, torch.max(similarities).cpu().numpy())
        min_similarity = min(min_similarity, torch.min(similarities).cpu().numpy())
    # if plot_dir:
    #     plot_similarity_distribution(similarity_scores, title="Fine-Grained Similarity Distribution", save_path=os.path.join(plot_dir, f"fine_grained_similarity_{model_name}_maxlength{max_length}.png"))
    # Return the average token-level similarity for fine-grained heterophily and the max and min similarity
    avg_fine_grained_dissimilarities = np.mean(fine_grained_dissimilarities)
    logging.info(f"Fine-Grained Heterophily - Max Similarity: {max_similarity}, Min Similarity: {min_similarity}, dissimilarity (final res): {avg_fine_grained_dissimilarities}")
    return avg_fine_grained_dissimilarities


def compute_node_level_coarse_heterophily(text_emb, edge_index, max_length, model_name, threshold=0.5, plot_dir=None):
    """
    计算节点级 coarse-grained 异质性：找出那些节点，其所有邻居都与它语义不相似。
    """
    from collections import defaultdict
    neighbor_map = defaultdict(list)

    # 构造邻接表
    for u, v in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        neighbor_map[u].append(v)

    dissimilar_node_count = 0
    total_node_count = 0
    all_avg_similarities = []

    for node in range(text_emb.shape[0]):
        neighbors = neighbor_map[node]
        if not neighbors:
            continue
        # embedding_i = F.normalize(text_emb[node].to(device), dim=0)
        sims = []

        for nei in neighbors:
            # embedding_j = F.normalize(text_emb[nei].to(device), dim=0)
            # logging.info(embedding_i.shape, embedding_j.shape)

            sim = F.cosine_similarity(text_emb[node], text_emb[nei], dim=0)
            sim = torch.clamp(sim, -1.0, 1.0).item()
            sims.append(sim)

        avg_sim = np.mean(sims)
        all_avg_similarities.append(avg_sim)

        if avg_sim < threshold:
            dissimilar_node_count += 1

        total_node_count += 1

    # if plot_dir:
    #     plot_similarity_distribution(all_avg_similarities, title="Per-Node Avg Neighbor Similarity", save_path=os.path.join(plot_dir, f"node_level_coarse_similarity_{model_name}_maxlength{max_length}.png"))

    ratio = dissimilar_node_count / total_node_count if total_node_count > 0 else 0
    logging.info(f"[Node-Level Coarse Heterophily] #Dissimilar Nodes: {dissimilar_node_count}, Total: {total_node_count}, Final Ratio: {ratio:.4f}")
    return ratio


def compute_coarse_grained_heterophily(text_emb, edge_index, max_length, model_name, threshold=0.5, plot_dir=None):
    """
    Compute coarse-grained heterophily based on text embeddings and graph structure.
    If the cosine similarity between connected nodes is below a certain threshold,
    it suggests coarse-grained heterophily (semantic dissimilarity or random connection).

    :param text_emb: Tensor of shape [num_nodes, hidden_size] containing text embeddings.
    :param edge_index: Tensor of shape [2, num_edges] containing the edge list.
    :param threshold: The cosine similarity threshold to classify nodes as dissimilar (for heterophily).
    :return: Coarse-grained heterophily score (fraction of dissimilar connected nodes).
    """
    coarse_heterophily_count = 0
    total_count = edge_index.shape[1]
    max_similarity = float('-inf')  # Initialize to negative infinity
    min_similarity = float('inf')  # Initialize to positive infinity
    similarity_scores = []

    for i in range(total_count):
        u, v = edge_index[0, i].item(), edge_index[1, i].item()

        # Get embeddings for the connected nodes
        embedding_u = text_emb[u].to(device)
        embedding_v = text_emb[v].to(device)
        # logging.info(embedding_u.shape, embedding_v.shape)

        embedding_u = F.normalize(embedding_u, dim=0)
        embedding_v = F.normalize(embedding_v, dim=0)
        # Compute cosine similarity between the connected nodes' embeddings using GPU
        # logging.info(embedding_u.shape, embedding_v.shape)

        similarity = F.cosine_similarity(embedding_u, embedding_v, dim=0)
        similarity = torch.clamp(similarity, -1.0, 1.0)
        similarity_scores.append(similarity.item())
        similarity = similarity.cpu().numpy()

        # Track the maximum and minimum similarity values
        max_similarity = max(max_similarity, similarity)
        min_similarity = min(min_similarity, similarity)

        # If similarity is below threshold, count it as coarse heterophily
        if similarity < threshold:
            coarse_heterophily_count += 1
    # if plot_dir:
    #     plot_similarity_distribution(similarity_scores, title="Coarse-Grained Similarity Distribution", save_path=os.path.join(plot_dir, f"coarse_grained_similarity_{model_name}_maxlength{max_length}.png"))
    coarse_heterophily_score = coarse_heterophily_count / total_count
    logging.info(f"Coarse-Grained Heterophily - Max Similarity: {max_similarity}, Min Similarity: {min_similarity}, coarse_heterophily_score (final res): {coarse_heterophily_score}")
    return coarse_heterophily_score

def fast_hnode(edge_index, labels, num_nodes=None):
    """
    edge_index: torch.LongTensor [2, num_edges]
    labels: torch.LongTensor [num_nodes]
    num_nodes: int, total number of nodes
    """
    if num_nodes is None:
        num_nodes = labels.size(0)
    if labels.ndim == 2 and labels.size(1) == 1:
        labels = labels.squeeze(1)  # 自动去掉最后一维
    device = labels.device
    row, col = edge_index  # u->v

    # 判断哪些边是同label
    same = (labels[row] == labels[col]).to(torch.float32)  # [num_edges]

    # 对每个节点统计总邻居数和相同label数
    deg = torch.bincount(row, minlength=num_nodes).to(torch.float32)  # 度数
    same_count = torch.bincount(row, weights=same, minlength=num_nodes)  # label相同数量

    mask = deg > 0  # 有邻居的节点
    h_per_node = torch.zeros_like(deg)
    h_per_node[mask] = same_count[mask] / deg[mask]

    return h_per_node.mean().item()


def fast_hedge(edge_index, labels, num_nodes):
    """
    快速计算同标签边的比例：通过矢量化操作避免显式遍历每条边。

    Parameters:
    - edge_index: 图的边 (2, num_edges) 张量，表示所有边的起始节点和终止节点。
    - labels: 节点标签，形状为 (num_nodes,)。
    - num_nodes: 节点总数。

    Returns:
    - 同标签边的比例。
    """
    # 获取边的起始节点和终止节点
    u, v = edge_index

    # 使用Tensor的矢量化操作直接计算边的标签是否相同
    same_label = labels[u] == labels[v]

    # 计算同标签边的数量
    same_label_edges = same_label.sum().item()

    # 计算总边数
    total_edges = edge_index.size(1)

    # 返回同标签边的比例
    return same_label_edges / total_edges if total_edges > 0 else 0



def get_all_statistics(edge_index, y):
    return {'R_NYS': ratio_all_neighbors_same_pyg(edge_index, y),
            'R_NYD': ratio_all_neighbors_different_pyg(edge_index, y),
            'R_NYM': ratio_mixed_neighbors_pyg(edge_index, y),
            'R_UYSE': fast_ratio_similar_unconnected_pairs(edge_index, y),
            'R_UYSN': fast_avg_ratio_similar_unconnected_per_node(edge_index, y)}

def sample_subgraph(graph, num_sampled_nodes=None, seed=42):
    """
    从大图中随机采样一个包含 num_sampled_nodes 节点的 induced 子图。
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    num_nodes = graph.num_nodes
    sampled_nodes = torch.randperm(num_nodes)[:num_sampled_nodes]

    sub_edge_index, _ = subgraph(sampled_nodes, graph.edge_index, relabel_nodes=True, num_nodes=num_nodes)

    subgraph_data = type(graph)()  # 保持同一数据类型
    subgraph_data.edge_index = sub_edge_index
    subgraph_data.num_nodes = sampled_nodes.size(0)
    subgraph_data.y = graph.y[sampled_nodes]
    if hasattr(graph, 'x'):
        subgraph_data.x = graph.x[sampled_nodes]

    return subgraph_data, sampled_nodes


def compute_unconnected_semantic_similarity_batch(text_emb, edge_index, sample_pairs=None, threshold=0.5, plot_dir=None, model_name="model", max_length=256, batch_pair_size=4096):
    """
    Batched fast Unconnected Semantic Similarity using node text embeddings.
    """
    num_nodes = text_emb.size(0)
    device = text_emb.device

    # 建立已连接对集合
    # edge_set = set((u, v) for u, v in edge_index.t().tolist())
    # edge_set |= set((v, u) for u, v in edge_index.t().tolist())
    edges = edge_index.t().tolist()
    edge_set = set()
    for u, v in edges:
        edge_set.add((u, v))
        edge_set.add((v, u))  # 无向图处理

    # 生成未连接的节点对
    candidate_pairs = []
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if (i, j) not in edge_set:
                candidate_pairs.append((i, j))

    np.random.shuffle(candidate_pairs)
    if sample_pairs is not None:
        candidate_pairs = candidate_pairs[:sample_pairs]

    i_list = [pair[0] for pair in candidate_pairs]
    j_list = [pair[1] for pair in candidate_pairs]
    i_list = torch.tensor(i_list, device=device)
    j_list = torch.tensor(j_list, device=device)

    # Batch计算
    num_pairs = i_list.size(0)
    print(f"Total unconnected pairs to process: {num_pairs}")
    similarities = []

    for start in tqdm(range(0, num_pairs, batch_pair_size), desc="Unconnected Similarity (batched)"):
        end = min(start + batch_pair_size, num_pairs)
        batch_i = i_list[start:end]
        batch_j = j_list[start:end]
        # emb_i = F.normalize(text_emb[batch_i], dim=-1)
        # emb_j = F.normalize(text_emb[batch_j], dim=-1)
        # sim = (emb_i * emb_j).sum(dim=-1)  # batch inner product
        sim = F.cosine_similarity(text_emb[batch_i], text_emb[batch_j], dim=-1)
        similarities.extend(sim.tolist())

    similarities_tensor = torch.tensor(similarities, device=device)
    high_sim_count = (similarities_tensor > threshold).sum().item()

    unconnected_high_similarity_ratio = high_sim_count / len(similarities) if similarities else 0

    return unconnected_high_similarity_ratio

def delete_high_similarity_edges(text_emb, edge_index, num_del):
    """
    删除最相似的边（基于文本级 coarse-grained similarity）
    - text_emb: [N, D]
    - edge_index: [2, E]
    - num_del: 要删除的边数（正整数）
    """
    device = text_emb.device
    N = text_emb.size(0)

    # 构造边对列表（只保留一半，无需双向重复）
    edge_pairs = list(set((u.item(), v.item()) for u, v in edge_index.t() if u.item() < v.item()))
    print(f"Total edges before deletion: {len(edge_pairs)}")

    if len(edge_pairs) <= num_del:
        raise ValueError("Not enough edges to delete.")

    i_list = torch.tensor([u for u, v in edge_pairs], device=device)
    j_list = torch.tensor([v for u, v in edge_pairs], device=device)

    # 计算 cosine similarity
    emb_i = F.normalize(text_emb[i_list], dim=-1)
    emb_j = F.normalize(text_emb[j_list], dim=-1)
    sim = (emb_i * emb_j).sum(dim=-1)  # [num_edges]

    # 找出相似度最高的边的索引
    _, indices_to_remove = torch.topk(sim, k=num_del, largest=True)
    edges_to_remove = set((i_list[i].item(), j_list[i].item()) for i in indices_to_remove)

    # 重新构建剩余边集（去掉双向边）
    remaining_edges = []
    for u, v in edge_index.t().tolist():
        if (min(u, v), max(u, v)) not in edges_to_remove:
            remaining_edges.append([u, v])

    # 转为 tensor
    new_edge_index = torch.tensor(remaining_edges, device=device).T  # [2, new_E]
    return deduplicate_edge_index(new_edge_index, num_nodes=N)

def add_low_similarity_edges(text_emb, edge_index, num_add, top_k_pool=500000):
    """
    添加相似度最低的未连接边
    - text_emb: [N, D] 文本级 embedding
    - edge_index: [2, E] 原始边
    - num_add: 要添加的边数
    - top_k_pool: 从多少个候选未连接边中挑选
    """
    device = text_emb.device
    N = text_emb.size(0)

    # 构建已连接边集合
    edge_set = set((u.item(), v.item()) for u, v in edge_index.t())
    edge_set |= set((v, u) for (u, v) in edge_set)

    # 生成未连接对
    candidate_pairs = []
    for i in range(N):
        for j in range(i + 1, N):
            if (i, j) not in edge_set:
                candidate_pairs.append((i, j))
    print(f"Total unconnected candidate pairs: {len(candidate_pairs)}")

    # 采样部分未连接对
    np.random.shuffle(candidate_pairs)
    candidate_pairs = candidate_pairs[:top_k_pool]
    i_list = torch.tensor([i for i, j in candidate_pairs], device=device)
    j_list = torch.tensor([j for i, j in candidate_pairs], device=device)

    # 相似度计算（可替换为 token_emb）
    emb_i = F.normalize(text_emb[i_list], dim=-1)
    emb_j = F.normalize(text_emb[j_list], dim=-1)
    sim = (emb_i * emb_j).sum(dim=-1)  # [pool_size]

    # 选择相似度最低的前 num_add 个
    _, indices = torch.topk(sim, k=num_add, largest=False)
    selected_edges = [(i_list[i].item(), j_list[i].item()) for i in indices]

    # 转为 edge_index 格式
    added_edge_index = torch.tensor(selected_edges, device=device).T  # [2, num_add]
    added_edge_index = to_undirected(added_edge_index, num_nodes=N)

    # 拼接原始边
    new_edge_index = torch.cat([edge_index, added_edge_index], dim=1)
    return deduplicate_edge_index(new_edge_index, num_nodes=N)


def compute_unconnected_semantic_similarity_batch_2hop(text_emb, edge_index, sample_pairs=None, threshold=0.5, plot_dir=None, model_name="model", max_length=256, batch_pair_size=4096):
    """
    Compute Unconnected Semantic Similarity only for node pairs that are not 1-hop or 2-hop neighbors.
    """
    num_nodes = text_emb.size(0)
    device = text_emb.device

    # 构建邻接列表
    from collections import defaultdict
    adj = defaultdict(set)
    for u, v in edge_index.t().tolist():
        adj[u].add(v)
        adj[v].add(u)

    # 预计算每个节点的 1-hop 和 2-hop 邻居集合
    excluded_neighbors = []
    for i in range(num_nodes):
        hop1 = adj[i]
        hop2 = set()
        for nei in hop1:
            hop2 |= adj[nei]
        exclude = hop1 | hop2 | {i}
        excluded_neighbors.append(exclude)

    # 构造候选节点对（不在1/2阶邻居中）
    candidate_pairs = []
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if j not in excluded_neighbors[i]:
                candidate_pairs.append((i, j))

    np.random.shuffle(candidate_pairs)
    if sample_pairs is not None:
        candidate_pairs = candidate_pairs[:sample_pairs]

    i_list = torch.tensor([pair[0] for pair in candidate_pairs], device=device)
    j_list = torch.tensor([pair[1] for pair in candidate_pairs], device=device)

    print(f"Total unconnected (non-1/2-hop) pairs to process: {len(i_list)}")
    similarities = []

    for start in tqdm(range(0, len(i_list), batch_pair_size), desc="Unconnected Similarity (batched)"):
        end = min(start + batch_pair_size, len(i_list))
        batch_i = i_list[start:end]
        batch_j = j_list[start:end]
        sim = F.cosine_similarity(text_emb[batch_i], text_emb[batch_j], dim=-1)
        similarities.extend(sim.tolist())

    similarities_tensor = torch.tensor(similarities, device=device)
    high_sim_count = (similarities_tensor > threshold).sum().item()
    unconnected_high_similarity_ratio = high_sim_count / len(similarities) if similarities else 0

    return unconnected_high_similarity_ratio

def compute_unconnected_semantic_similarity_batch_fast(text_emb, edge_index, sample_pairs=50000, threshold=0.5, plot_dir=None, model_name="model", max_length=32, batch_pair_size=4096):
    """
    Extremely fast version: sample random node pairs first, then filter out connected ones.
    """
    num_nodes = text_emb.size(0)
    device = text_emb.device

    # 建立已连接对集合
    edge_set = set((u, v) for u, v in edge_index.t().tolist())
    edge_set |= set((v, u) for u, v in edge_index.t().tolist())

    # Step 1: 随机采样 candidate pairs
    candidate_pairs = []
    rng = np.random.default_rng()

    max_trials = sample_pairs * 5  # 保证采够
    trials = 0

    while len(candidate_pairs) < sample_pairs and trials < max_trials:
        i = rng.integers(0, num_nodes)
        j = rng.integers(0, num_nodes)
        if i != j and (i, j) not in edge_set:
            candidate_pairs.append((i, j))
        trials += 1

    if len(candidate_pairs) < sample_pairs:
        print(f"Warning: only sampled {len(candidate_pairs)} unconnected pairs")

    i_list = torch.tensor([pair[0] for pair in candidate_pairs], device=device)
    j_list = torch.tensor([pair[1] for pair in candidate_pairs], device=device)

    # Step 2: Batch计算
    num_pairs = i_list.size(0)
    print(f"Total sampled unconnected pairs to process: {num_pairs}")
    similarities = []

    for start in tqdm(range(0, num_pairs, batch_pair_size), desc="Unconnected Similarity (fast)"):
        end = min(start + batch_pair_size, num_pairs)
        batch_i = i_list[start:end]
        batch_j = j_list[start:end]

        emb_i = F.normalize(text_emb[batch_i], dim=-1)
        emb_j = F.normalize(text_emb[batch_j], dim=-1)
        sim = (emb_i * emb_j).sum(dim=-1)  # batch inner product
        similarities.extend(sim.tolist())

    similarities_tensor = torch.tensor(similarities, device=device)
    high_sim_count = (similarities_tensor > threshold).sum().item()

    unconnected_high_similarity_ratio = high_sim_count / len(similarities) if similarities else 0

    return unconnected_high_similarity_ratio

def compute_fine_grained_misalignment_batch(token_emb, edge_index, sample_neighbors=None, plot_dir=None, model_name="model", max_length=256, batch_pair_size=1024):
    """
    Fully batched fast Fine-Grained Misalignment calculation using token embeddings.
    Batch neighbor pairs together and compute all similarities in one GPU call.
    """
    fine_similarities = []
    num_nodes = token_emb.size(0)
    device = token_emb.device

    # Step 1: Build all (u,v) pairs to compare
    seen_pairs = set()
    u_list = []
    v_list = []
    neighbor_map = [[] for _ in range(num_nodes)]
    for u, v in edge_index.t().tolist():
        neighbor_map[u].append(v)
        neighbor_map[v].append(u)  # ✅ 添加这一行，确保无向图邻居完整

    for u in range(num_nodes):
        neighbors = neighbor_map[u]
        if not neighbors:
            continue
        if sample_neighbors is not None:
            sampled_neighbors = np.random.choice(neighbors, min(sample_neighbors, len(neighbors)), replace=False)
        else:
            sampled_neighbors = neighbors
        for v in sampled_neighbors:
            if u == v:
                continue
            pair = tuple(sorted((u, v)))  # 无序对
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            u_list.append(u)
            v_list.append(v)

    u_list = torch.tensor(u_list, device=device)
    v_list = torch.tensor(v_list, device=device)

    # Step 2: Process in batches
    num_pairs = u_list.size(0)
    print(f"Total neighbor pairs to process: {num_pairs}")

    for start in tqdm(range(0, num_pairs, batch_pair_size), desc="Fine-Grained Misalignment (batched)"):
        end = min(start + batch_pair_size, num_pairs)
        batch_u = u_list[start:end]
        batch_v = v_list[start:end]

        # Gather embeddings
        # u_tokens = F.normalize(token_emb[batch_u], dim=-1)  # [batch_size, seq_len, hidden]
        # v_tokens = F.normalize(token_emb[batch_v], dim=-1)

        # Batch matrix multiplication
        u_tokens = F.normalize(token_emb[batch_u], dim=-1)  # [B, L, D]
        v_tokens = F.normalize(token_emb[batch_v], dim=-1)  # [B, L, D]
        similarity_matrix = torch.bmm(u_tokens, v_tokens.transpose(1, 2))  # [B, L, L]
        # similarity_matrix = F.cosine_similarity(token_emb[batch_u], token_emb[batch_v].transpose(1, 2))
        # Take mean similarity per pair
        avg_similarity = similarity_matrix.mean(dim=[1, 2])  # [batch_size]
        fine_similarities.extend(avg_similarity.tolist())

    # Step 3: Aggregate
    avg_similarity = np.mean(fine_similarities) if fine_similarities else 0
    fine_grained_misalignment = 1 - avg_similarity

    return fine_grained_misalignment

def compute_fine_grained_misalignment_partial_batch(token_emb, edge_index, node_range_start, node_range_end, sample_neighbors=None, batch_pair_size=1024):
    """
    Fine-Grained Misalignment for a partial range of nodes.
    Only uses token_emb[node_range_start:node_range_end]
    and edge_index where both nodes are in [start, end).
    """
    fine_similarities = []
    device = token_emb.device
    num_nodes = node_range_end - node_range_start

    # Step 1: build local (u,v) pairs where u,v in [start, end)
    neighbor_map = [[] for _ in range(num_nodes)]
    seen_pairs = set()
    u_list, v_list = [], []

    # 仅选取边在这个局部范围的
    for u, v in edge_index.t().tolist():
        if node_range_start <= u < node_range_end and node_range_start <= v < node_range_end:
            u_local = u - node_range_start
            v_local = v - node_range_start
            neighbor_map[u_local].append(v_local)
            neighbor_map[v_local].append(u_local)

    for u in range(num_nodes):
        neighbors = neighbor_map[u]
        if not neighbors:
            continue
        if sample_neighbors is not None:
            sampled_neighbors = np.random.choice(neighbors, min(sample_neighbors, len(neighbors)), replace=False)
        else:
            sampled_neighbors = neighbors
        for v in sampled_neighbors:
            if u == v:
                continue
            pair = tuple(sorted((u, v)))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            u_list.append(u)
            v_list.append(v)

    if not u_list:
        return 0

    u_list = torch.tensor(u_list, device=device)
    v_list = torch.tensor(v_list, device=device)

    # Step 2: batch-wise similarity computation
    for start in range(0, len(u_list), batch_pair_size):
        end = min(start + batch_pair_size, len(u_list))
        batch_u = u_list[start:end]
        batch_v = v_list[start:end]

        u_tokens = F.normalize(token_emb[batch_u], dim=-1)
        v_tokens = F.normalize(token_emb[batch_v], dim=-1)

        similarity_matrix = torch.bmm(u_tokens, v_tokens.transpose(1, 2))
        avg_similarity = similarity_matrix.mean(dim=[1, 2])
        fine_similarities.extend(avg_similarity.tolist())

    return 1 - np.mean(fine_similarities)


def compute_coarse_grained_misalignment_batch(text_emb, edge_index, sample_neighbors=None, plot_dir=None, model_name="model", max_length=256, batch_pair_size=4096):
    """
    Batched fast Coarse-Grained Misalignment using node text embeddings.
    """
    coarse_similarities = []
    num_nodes = text_emb.size(0)
    device = text_emb.device

    # 邻居pair列表
    seen_pairs = set()
    u_list = []
    v_list = []
    neighbor_map = [[] for _ in range(num_nodes)]
    for u, v in edge_index.t().tolist():
        neighbor_map[u].append(v)
        neighbor_map[v].append(u)  # <== 加这一句

    for u in range(num_nodes):
        neighbors = neighbor_map[u]
        if not neighbors:
            continue
        if sample_neighbors is not None:
            sampled_neighbors = np.random.choice(neighbors, min(sample_neighbors, len(neighbors)), replace=False)
        else:
            sampled_neighbors = neighbors
        for v in sampled_neighbors:
            if u == v:
                continue
            pair = tuple(sorted((u, v)))  # 无序对
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            u_list.append(u)
            v_list.append(v)

    u_list = torch.tensor(u_list, device=device)
    v_list = torch.tensor(v_list, device=device)

    # Batch计算
    num_pairs = u_list.size(0)
    print(f"Total neighbor pairs to process (Coarse): {num_pairs}")

    for start in tqdm(range(0, num_pairs, batch_pair_size), desc="Coarse-Grained Misalignment (batched)"):
        end = min(start + batch_pair_size, num_pairs)
        batch_u = u_list[start:end]
        batch_v = v_list[start:end]
        sim = F.cosine_similarity(text_emb[batch_u], text_emb[batch_v], dim=-1)

        # emb_u = F.normalize(text_emb[batch_u], dim=-1)
        # emb_v = F.normalize(text_emb[batch_v], dim=-1)
        #
        # sim = (emb_u * emb_v).sum(dim=-1)  # batch inner product
        coarse_similarities.extend(sim.tolist())

    avg_similarity = np.mean(coarse_similarities) if coarse_similarities else 0
    coarse_grained_misalignment = 1 - avg_similarity

    return coarse_grained_misalignment


#####################################################################
def ratio_all_neighbors_different_pyg(edge_index, y):
    num_nodes = y.size(0)
    neighbor_map = [[] for _ in range(num_nodes)]
    for u, v in edge_index.t().tolist():
        neighbor_map[u].append(v)

    count = 0
    total = 0
    for node in range(num_nodes):
        neighbors = neighbor_map[node]
        if not neighbors:
            continue
        total += 1
        if all(y[n] != y[node] for n in neighbors):
            count += 1
    return count / total if total > 0 else 0


def ratio_mixed_neighbors_pyg(edge_index, y):
    num_nodes = y.size(0)
    neighbor_map = [[] for _ in range(num_nodes)]
    for u, v in edge_index.t().tolist():
        neighbor_map[u].append(v)

    count = 0
    total = 0
    for node in range(num_nodes):
        neighbors = neighbor_map[node]
        if not neighbors:
            continue
        total += 1
        same = any(y[n] == y[node] for n in neighbors)
        diff = any(y[n] != y[node] for n in neighbors)
        if same and diff:
            count += 1
    return count / total if total > 0 else 0


def ratio_all_neighbors_same_pyg(edge_index, y):
    num_nodes = y.size(0)
    neighbor_map = [[] for _ in range(num_nodes)]
    for u, v in edge_index.t().tolist():
        neighbor_map[u].append(v)

    count = 0
    total = 0
    for node in range(num_nodes):
        neighbors = neighbor_map[node]
        if not neighbors:
            continue
        total += 1
        if all(y[n] == y[node] for n in neighbors):
            count += 1
    return count / total if total > 0 else 0


def fast_ratio_similar_unconnected_pairs(edge_index, y):
    num_nodes = y.size(0)
    device = y.device
    threshold = 10000  # 小于1万节点，用dense方法

    if num_nodes <= threshold:
        # 小图，用Dense的方法（快）
        adj = torch.zeros((num_nodes, num_nodes), dtype=torch.bool, device=device)
        adj[edge_index[0], edge_index[1]] = True
        adj[edge_index[1], edge_index[0]] = True
        adj[torch.arange(num_nodes), torch.arange(num_nodes)] = True

        y_expand1 = y.unsqueeze(1)
        y_expand2 = y.unsqueeze(0)
        same_label = (y_expand1 == y_expand2)

        unconnected_same_label = same_label & (~adj)

        total_same_label_pairs = same_label.triu(1).sum().item()
        unconnected_pairs = unconnected_same_label.triu(1).sum().item()

        return unconnected_pairs / total_same_label_pairs if total_same_label_pairs > 0 else 0

    else:
        # 大图，按类别分组计算
        label_to_nodes = defaultdict(list)
        for idx, label in enumerate(y.tolist()):
            label = label[0] if isinstance(label, list) else label  # 加一行保险
            label_to_nodes[label].append(idx)

        total_same_label_pairs = 0
        unconnected_pairs = 0

        adj = SparseTensor(row=edge_index[0], col=edge_index[1], sparse_sizes=(num_nodes, num_nodes))

        for nodes in label_to_nodes.values():
            nodes = torch.tensor(nodes, device=device)
            n = len(nodes)
            if n <= 1:
                continue
            total_same_label_pairs += n * (n - 1) // 2

            sub_adj = adj[nodes][:, nodes].to_dense()
            unconnected = (1 - sub_adj).triu(1)
            unconnected_pairs += unconnected.sum().item()

        return unconnected_pairs / total_same_label_pairs if total_same_label_pairs > 0 else 0


def fast_avg_ratio_similar_unconnected_per_node(edge_index, y):
    num_nodes = y.size(0)
    device = y.device
    threshold = 10000

    if num_nodes <= threshold:
        # 小图 dense
        adj = torch.zeros((num_nodes, num_nodes), dtype=torch.bool, device=device)
        adj[edge_index[0], edge_index[1]] = True
        adj[edge_index[1], edge_index[0]] = True
        adj[torch.arange(num_nodes), torch.arange(num_nodes)] = True

        y_expand1 = y.unsqueeze(1)
        y_expand2 = y.unsqueeze(0)
        same_label = (y_expand1 == y_expand2)

        total_similar = same_label.sum(dim=1) - 1
        unconnected_similar = ((same_label) & (~adj)).sum(dim=1)

        valid_mask = total_similar > 0
        ratios = unconnected_similar[valid_mask].float() / total_similar[valid_mask].float()

        return ratios.mean().item() if len(ratios) > 0 else 0

    else:
        # 大图 稀疏处理
        adj = SparseTensor(row=edge_index[0], col=edge_index[1], sparse_sizes=(num_nodes, num_nodes))

        total_ratios = []
        for label in torch.unique(y):
            mask = (y == label)
            idx = mask.nonzero(as_tuple=False).reshape(-1)

            if idx.size(0) <= 1:
                continue

            sub_adj = adj[idx][:, idx].to_dense()
            total_similar = idx.size(0) - 1
            unconnected_per_node = (1 - sub_adj).sum(dim=1) - 1  # 除去自己
            ratios = unconnected_per_node / total_similar
            total_ratios.append(ratios)

        total_ratios = torch.cat(total_ratios)
        return total_ratios.mean().item() if len(total_ratios) > 0 else 0



def deduplicate_edge_index(edge_index, num_nodes=None):
    # 保证无向图对称，且自动去重
    if isinstance(edge_index, SparseTensor):
        edge_index = edge_index.to_dense().nonzero(as_tuple=False).t()
    edge_index = to_undirected(edge_index, num_nodes=num_nodes)
    edge_index = coalesce(edge_index, num_nodes=num_nodes)
    return edge_index


def auto_set_sampling_params(num_nodes, edge_index):
    """
    根据图的节点数和边数，自动设置 sample_neighbors 和 sample_pairs。
    小图用全量，大图用采样。
    """
    num_edges = edge_index.shape[1]

    # --- 决策规则 ---
    if num_nodes <= 5000:
        sample_neighbors = None  # 全部邻居
        sample_pairs = None  # 全部未连边节点对
    elif num_nodes <= 50000:
        sample_neighbors = 10
        sample_pairs = 50000
    elif num_nodes <= 200000:
        sample_neighbors = 5
        sample_pairs = 50000
    else:
        sample_neighbors = 3
        sample_pairs = 20000  # 超大图进一步减少

    return sample_neighbors, sample_pairs


def compute_fine_grained_misalignment(token_emb, edge_index, sample_neighbors=None, plot_dir=None, model_name="model", max_length=256):
    """
    Fine-grained misalignment: token-level cosine similarity between a node and a few sampled neighbors.
    """
    fine_similarities = []
    num_nodes = token_emb.shape[0]
    device = token_emb.device

    # 构建邻居表
    neighbor_map = [[] for _ in range(num_nodes)]
    for u, v in edge_index.t().tolist():
        neighbor_map[u].append(v)

    for u in range(num_nodes):
        neighbors = neighbor_map[u]
        if not neighbors:
            continue

        # 随机采样一些邻居，加速
        if sample_neighbors is None:
            sampled_neighbors = neighbors
        else:
            sampled_neighbors = np.random.choice(neighbors, min(sample_neighbors, len(neighbors)), replace=False)
        # u_tokens = F.normalize(token_emb[u], dim=-1)  # [seq_len, hidden_dim]

        for v in sampled_neighbors:
            # v_tokens = F.normalize(token_emb[v], dim=-1)
            # token-level相似度
            sim = F.cosine_similarity(token_emb[u],token_emb[v].T, dim=-1)

            # sim = torch.matmul(u_tokens, v_tokens.T)  # [seq_len_u, seq_len_v]
            fine_similarities.append(sim.mean().item())  # 平均相似度

    # if plot_dir:
    #     plot_similarity_distribution(fine_similarities, "Fine-Grained Token Similarity", os.path.join(plot_dir, f"fine_grained_similarity_{model_name}_maxlength{max_length}.png"))

    avg_similarity = np.mean(fine_similarities) if fine_similarities else 0
    fine_grained_misalignment = 1 - avg_similarity
    return fine_grained_misalignment


def compute_coarse_grained_misalignment(text_emb, edge_index, sample_neighbors=None, plot_dir=None, model_name="model", max_length=256):
    """
    Coarse-grained misalignment: cosine similarity between a node's text embedding and neighbors' text embeddings.
    """
    coarse_similarities = []
    num_nodes = text_emb.shape[0]
    device = text_emb.device

    neighbor_map = [[] for _ in range(num_nodes)]
    for u, v in edge_index.t().tolist():
        neighbor_map[u].append(v)

    for u in range(num_nodes):
        neighbors = neighbor_map[u]
        if not neighbors:
            continue

        if sample_neighbors is None:
            sampled_neighbors = neighbors
        else:
            sampled_neighbors = np.random.choice(neighbors, min(sample_neighbors, len(neighbors)), replace=False)
        # u_vec = F.normalize(text_emb[u], dim=0)

        for v in sampled_neighbors:
            # v_vec = F.normalize(text_emb[v], dim=0)
            sim = F.cosine_similarity(text_emb[u], text_emb[v], dim=0)
            coarse_similarities.append(sim.item())

    # if plot_dir:
    #     plot_similarity_distribution(coarse_similarities, "Coarse-Grained Node Similarity", os.path.join(plot_dir, f"coarse_grained_similarity_{model_name}_maxlength{max_length}.png"))

    avg_similarity = np.mean(coarse_similarities) if coarse_similarities else 0
    coarse_grained_misalignment = 1 - avg_similarity
    return coarse_grained_misalignment


def compute_unconnected_semantic_similarity(text_emb, edge_index, sample_pairs=None, threshold=0.5, plot_dir=None, model_name="model", max_length=256):
    """
    Measure how many unconnected node pairs are semantically similar (cosine > threshold).
    """
    num_nodes = text_emb.shape[0]
    device = text_emb.device

    edge_set = set((u, v) for u, v in edge_index.t().tolist())
    edge_set |= set((v, u) for u, v in edge_index.t().tolist())  # 无向图

    candidate_pairs = []
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if (i, j) not in edge_set:
                candidate_pairs.append((i, j))

    np.random.shuffle(candidate_pairs)
    if sample_pairs is not None:
        candidate_pairs = candidate_pairs[:sample_pairs]

    similarities = []
    for i, j in candidate_pairs:
        # emb_i = F.normalize(text_emb[i], dim=0)
        # emb_j = F.normalize(text_emb[j], dim=0)
        sim = F.cosine_similarity(text_emb[i], text_emb[j], dim=0).item()
        similarities.append(sim)

    # if plot_dir:
    #     plot_similarity_distribution(similarities, "Unconnected Node Pair Similarity", os.path.join(plot_dir, f"unconnected_similarity_{model_name}_maxlength{max_length}.png"))

    similarities_tensor = torch.tensor(similarities, device=device)
    high_sim_count = (similarities_tensor > threshold).sum().item()

    unconnected_high_similarity_ratio = high_sim_count / len(similarities) if similarities else 0
    return unconnected_high_similarity_ratio



def create_train_adj_matrix(edge_index, node_id, num_nodes):
    """
    Create an adjacency matrix only for training nodes.

    Args:
    edge_index: Tensor, shape [2, e_num] - The edge index tensor.
    node_id: Tensor, shape [num_nodes] - Node indices for nodes included in training.
    num_nodes: int - Total number of nodes in the graph.
    Returns:
    Tensor - Adjacency matrix for training nodes.
    """
    node_id_list = node_id.tolist()
    train_adj_matrix = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    # Fill the adjacency matrix
    for i in range(edge_index.size(1)):
        src, dest = edge_index[:, i]
        src_idx = node_id_list.index(src.item()) if src.item() in node_id_list else None
        dest_idx = node_id_list.index(dest.item()) if dest.item() in node_id_list else None
        if src_idx is not None and dest_idx is not None:
            train_adj_matrix[src_idx, dest_idx] = 1
    return train_adj_matrix


def compute_laplacian(adj):
    I = torch.eye(adj.size(0)).to(adj.device)
    D = torch.diag(torch.pow(adj.sum(1), -0.5))
    L = I - torch.mm(torch.mm(D, adj), D)
    return L


def compute_degree(data):
    # 计算出度
    out_degree = data.edge_index.sum(dim=1).to(torch.long).squeeze()

    # 计算入度
    in_degree = data.edge_index.sum(dim=0).to(torch.long).squeeze()

    # 如果图是无向的，可以计算总度
    # 对于无向图，通常将出度和入度相加
    total_degree = out_degree + in_degree
    max_degree = total_degree.max()
    min_degree = total_degree.min()
    logging.info(f"max_degree:{max_degree}, min_degree:{min_degree}")


def compute_high_low_signals_ADJ(features, adj):
    D_inv_sqrt = torch.diag(torch.pow(adj.sum(1), -0.5))
    L = torch.eye(adj.size(0)).to(adj.device) - D_inv_sqrt @ adj @ D_inv_sqrt
    high_freq = torch.spmm(L, features)
    low_freq = features - high_freq
    return low_freq, high_freq
def compute_avg_text_similarity_among_neighbors(text_emb, edge_index):
    u, v = edge_index
    sim = F.cosine_similarity(text_emb[u], text_emb[v], dim=-1)
    return sim.mean().item()


def describe_node_references(num_nodes, edges, tokenizer):
    from collections import defaultdict
    # 创建一个字典以存储每个节点的邻居
    neighbors = defaultdict(list)
    # 填充邻居字典
    for edge in edges:
        neighbors[edge[0]].append(edge[1])
    # 生成自然语言描述
    descriptions = []
    for node in range(num_nodes):
        if neighbors[node]:
            neighbors_list = ', '.join(map(str, neighbors[node]))
            descriptions.append(f"{node} : {neighbors_list}")
        else:
            descriptions.append(f"No neighbors of node {node}")
    # print("Descriptions:", descriptions)
    max_length = max(len(desc.split()) for desc in descriptions)
    tokens = tokenizer(descriptions, max_length=max_length, truncation=True, padding='max_length', return_tensors='pt')
    # print("tokens input_ids:", tokens['input_ids'])
    return tokens, neighbors, max_length


def edges_to_adj_matrix_optimized_gpu(edges, num_nodes):
    device = edges.device
    values = torch.ones(edges.shape[1], dtype=torch.float, device=device)
    adj = sp.coo_matrix((values.cpu().numpy(), (edges[0].cpu().numpy(), edges[1].cpu().numpy())), shape=(
    num_nodes, num_nodes))
    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    return torch.tensor(adj.toarray(), dtype=torch.float, device=device)


def get_local_adj_matrix(node_id, neighbors, data):


    # 当前节点与其邻居的所有节点
    nodes_to_include = [node_id] + list(neighbors)
    nodes_to_include = sorted(nodes_to_include)

    # 获取邻接矩阵（局部的）并将其切割为对应的子矩阵
    adj_matrix = to_dense_adj(data.edge_index, max_num_nodes=data.num_nodes)[0]

    # 选择节点与其邻居的子矩阵
    local_adj_matrix = adj_matrix[nodes_to_include, :][:, nodes_to_include]
    return local_adj_matrix