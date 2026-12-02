from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_dense_adj

from utils.graph_utils import get_local_adj_matrix
from utils.plots import plot_transport_assignment, plot_y_disturb, plot_label_distribution


def get_raw_text_webpage(data_name, current_dir, use_text=True, use_pe=True, seed=0):

    path = Path(current_dir) / "dataset" / "WebPage" / f"{data_name}_dataset_enhanced.npz"
    with np.load(path, allow_pickle=True) as archive:
        data = dict(archive)

    classes = ["student", "course", "project", "staff", "faculty"]

    num_classes = len(classes)
    num_nodes = len(data['node_texts'])
    # 创建 PyG Data 对象
    edge_index = torch.tensor(data['edges'], dtype=torch.long).T
    # print(f"edge_index shape: {edge_index.shape}")
    edge_index = edge_index.t().contiguous()
    data['node_features'] = data['node_features'].astype(np.float32)
    node_features = torch.tensor(data['node_features'], dtype=torch.float)
    node_labels = torch.tensor(data['node_labels'], dtype=torch.long)  # 节点标签

    data_pyg = Data(edge_index=edge_index,
                y=node_labels,
                num_nodes=num_nodes,
                x=node_features
                    )
    # data.enhanced_texts = data['enhanced_texts']
    # data.texts = data['node_texts']
    node_id = np.arange(data_pyg.num_nodes)
    np.random.shuffle(node_id)
    data_pyg.train_id = np.sort(node_id[:int(data_pyg.num_nodes * 0.6)])
    data_pyg.val_id = np.sort(node_id[int(data_pyg.num_nodes * 0.6):int(data_pyg.num_nodes * 0.8)])
    data_pyg.test_id = np.sort(node_id[int(data_pyg.num_nodes * 0.8):])

    data_pyg.train_mask = torch.tensor([x in data_pyg.train_id for x in range(data_pyg.num_nodes)])
    data_pyg.val_mask = torch.tensor([x in data_pyg.val_id for x in range(data_pyg.num_nodes)])
    data_pyg.test_mask = torch.tensor([x in data_pyg.test_id for x in range(data_pyg.num_nodes)])
    # print(f"Train: {data_pyg.train_mask.sum().item()}, Val: {data_pyg.val_mask.sum().item()}, Test: {data_pyg.test_mask.sum().item()}")
    # if val_overlap(data_pyg.train_id, data_pyg.val_id, data_pyg.test_id):
    #     exit(-1)
    # data_pyg.train_mask = data_pyg.train_mask.to(torch.bool)  # if it's not a boolean tensor

    if use_pe:
        return data_pyg, data['enhanced_texts'], data_pyg.x.shape[1], num_classes
    else:
        return data_pyg, data['node_texts'], data_pyg.x.shape[1], num_classes

if __name__ == "__main__":
    '''
    wisconsin: Train: 159, Val: 53, Test: 53 Data(x=[265, 1703], edge_index=[2, 530], y=[265], num_nodes=265, train_id=[159], val_id=[53], test_id=[53], train_mask=[265], val_mask=[265], test_mask=[265])
    cornell Train: 117, Val: 39, Test: 39 Data(x=[195, 1703], edge_index=[2, 304], y=[195], num_nodes=195, train_id=[117], val_id=[39], test_id=[39], train_mask=[195], val_mask=[195], test_mask=[195])
    '''
    # dataset = "wisconsin"  # texas cornell
    data_name = "cornell"
    print(f"-------------------- My Data ---------------")
    data, text, input_dim, num_classes = get_raw_text_webpage(data_name, "", use_text=True, use_pe=True, seed=0)
    print(data)
    isolated_nodes = [i for i in range(data.num_nodes) if not any((data.edge_index[0] == i) | (data.edge_index[1] == i))]
    print(f"Number of isolated nodes: {len(isolated_nodes)}")
    label_counts = Counter(data.y.tolist())
    print(label_counts)

    # heter_edge = hedge(data, data.y)
    # print(f"-------------------- Benchmark Data ---------------")
    # data = DataLoader(data_name)[0]
    # print(data)
    # isolated_nodes = [i for i in range(data.num_nodes) if not any((data.edge_index[0] == i) | (data.edge_index[1] == i))]
    # print(f"Number of isolated nodes: {len(isolated_nodes)}")
    # label_counts = Counter(data.y.tolist())
    # print(label_counts)
    # heter_edge = hedge(data, data.y)


    # 邻接矩阵
    adj_matrix = to_dense_adj(data.edge_index, max_num_nodes=data.num_nodes)[0]
    # plot_transport_assignment(adj_matrix, save_path=f"{data_name}_adj", title="Adjacency Matrix", xticklabels=None,
    #     yticklabels=None)

    # 标签相似性矩阵
    labels = data.y
    labels = labels.cpu().numpy() if isinstance(labels, torch.Tensor) else np.array(labels)
    num_nodes = len(labels)
    label_sim = (labels[:, None] == labels[None, :]).astype(int)
    plot_transport_assignment(label_sim, save_path=f"{data_name}_y_sim", title="Label Similarity Matrix", xticklabels=None,
        yticklabels=None)

    # 特征相似度矩阵
    import torch.nn.functional as F
    x = F.normalize(data.x, p=2, dim=1)
    cos_sim = x @ x.T  # shape: [N, N]
    # cos_sim = torch.cdist(x, x, p=2)  # 欧氏距离矩阵，越小越相似
    plot_transport_assignment(cos_sim, save_path=f"{data_name}_x_sim", title="Feature Similarity Matrix", xticklabels=None,
        yticklabels=None)



    # plot_transport_assignment(cos_sim, save_path=f"{data_name}_text_sim", title="Text Similarity Matrix", xticklabels=None,
    #     yticklabels=None)



    # 嵌入
    # project_root = os.path.abspath(os.path.join(__file__, "..", ".."))
    # paths = generate_save_paths_ftbert(project_root, data_name, "distilbert", use_pe=True, max_length=256, batch_size=256, seed=5,
    #     learning_rate=2e-5, warmup_ratio=0.1)
    # embedding_logits = torch.load(paths['embedding_logits_path'])
    # all_embeddings = embedding_logits['embeddings']
    # all_logits = embedding_logits['logits']
    # all_preds = embedding_logits['predictions']
    # all_labels = embedding_logits['labels']
    # x = F.normalize(all_embeddings, p=2, dim=1)
    # cos_sim = x @ x.T  # shape: [N, N]
    # plot_transport_assignment(cos_sim, save_path=f"{data_name}_text_sim", title="Text Similarity Matrix", xticklabels=None,
    #     yticklabels=None)


    # 假设 `data` 包含你的图数据，`labels` 存储节点标签
    # 首先，确保标签是numpy数组，如果是Tensor类型则转换
    labels = data.y.cpu().numpy() if isinstance(data.y, torch.Tensor) else np.array(data.y)

    # 现在我们需要找到一个节点，其所有邻居的标签都不同
    for node_id in range(data.num_nodes):
        node_label = labels[node_id]

        # 获取当前节点的邻居
        neighbors = list(data.edge_index[1][data.edge_index[0] == node_id].cpu().numpy())
        neighbors.extend(list(data.edge_index[0][data.edge_index[1] == node_id].cpu().numpy()))
        # neighbors.extend([node_id])
        neighbors = list(set(neighbors))
        neighbors = sorted(neighbors)
        # print(neighbors)
        num_neighbors =len(neighbors)
        # 检查所有邻居的标签是否都与当前节点的标签不同 # cornell-- 31:9,, 164:8;
        all_neighbors_different = True
        for neighbor in neighbors:
            if labels[neighbor] == node_label:
                all_neighbors_different = False
                break  # 如果有任何邻居的标签与当前节点相同，则跳出循环

        # if all_neighbors_different :
        if node_id in [31,164]:
            print(f"节点 {node_id} 标签：{node_label}, 所有邻居标签都与它不同,邻居个数：{num_neighbors}")
            # 邻接矩阵图
            local_adj_matrix = get_local_adj_matrix(node_id, neighbors, data)
            plot_transport_assignment(local_adj_matrix, save_path=f"{data_name}_{node_id}_localadj", title=f"{node_id} Local Adj", xticklabels=None,
                    yticklabels=None)

            # 特征相似图
            nodes_to_include = [node_id] + list(neighbors)
            nodes_to_include = sorted(nodes_to_include)
            features = x[nodes_to_include]
            features = F.normalize(features, p=2, dim=1)  # 归一化每个节点的特征
            cos_sim = torch.mm(features, features.T)  # shape: [N, N] (点积就是余弦相似度，因为特征已经归一化)
            plot_transport_assignment(cos_sim, save_path=f"{data_name}_{node_id}_x_cos_sim",
                title=f"{node_id} Feature Similarity", xticklabels=None, yticklabels=None)

            # 标签分布图
            node_labels = labels[nodes_to_include]
            label_counts = Counter(node_labels)
            # plot_y_disturb(node_id, label_counts, save_path=f"{data_name}_{node_id}_label_count", title=f"Label Count for Node {node_id} and its Neighbors")
            plot_label_distribution(nodes_to_include, node_id, node_labels, save_path=f"{data_name}_{node_id}_label_distribution",
                title="Label Distribution for Node and its Neighbors")

            print(f"node {node_id}, text:{text[node_id]}")
            print(f"node {nodes_to_include}, text:{text[nodes_to_include]}")
            print("---------------------------------------------------------------------------------------------")
