from collections import Counter
from pathlib import Path

import numpy as np
from torch_geometric.data import Data
import torch
from torch_geometric.utils import add_self_loops


def get_raw_text_actor(current_dir, use_text=True, use_pe=True, seed=0):
    path = Path(current_dir) / "dataset" / "Actor" / "Actor_filteredge_dataset_enhanced.npz"
    with np.load(path, allow_pickle=True) as archive:
        data = dict(archive)
    classes = ["American film actors only", "American film actors and American television actors",
               "American television actors and American stage actors", "English actors", "Canadian actors"]
    num_classes = len(classes)
    num_nodes = len(data['node_texts'])
    # 创建 PyG Data 对象
    edge_index = torch.tensor(data['edges'], dtype=torch.long).T
    edge_index = edge_index.t().contiguous()
    node_features = torch.tensor(data['node_features'], dtype=torch.float)  # 节点标签
    node_labels = torch.tensor(data['node_labels'], dtype=torch.long)  # 节点标签
    data_pyg = Data(edge_index=edge_index,
                y=node_labels,
                num_nodes=num_nodes,
                x=node_features)
    data_pyg.edge_index, _ = add_self_loops(data_pyg.edge_index, num_nodes=data_pyg.num_nodes)
    edge_index = data_pyg.edge_index
    reversed_edge_index = edge_index[[1, 0], :]  # 交换方向
    undirected_edge_index = torch.cat([edge_index, reversed_edge_index], dim=1)
    undirected_edge_index = torch.unique(undirected_edge_index, dim=1)
    data_pyg.edge_index = undirected_edge_index
    node_id = np.arange(data_pyg.num_nodes)
    np.random.shuffle(node_id)
    data_pyg.train_id = np.sort(node_id[:int(data_pyg.num_nodes * 0.6)])
    data_pyg.val_id = np.sort(node_id[int(data_pyg.num_nodes * 0.6):int(data_pyg.num_nodes * 0.8)])
    data_pyg.test_id = np.sort(node_id[int(data_pyg.num_nodes * 0.8):])
    data_pyg.train_mask = torch.tensor([x in data_pyg.train_id for x in range(data_pyg.num_nodes)])
    data_pyg.val_mask = torch.tensor([x in data_pyg.val_id for x in range(data_pyg.num_nodes)])
    data_pyg.test_mask = torch.tensor([x in data_pyg.test_id for x in range(data_pyg.num_nodes)])
    # print(f"Train: {data_pyg.train_mask.sum().item()}, Val: {data_pyg.val_mask.sum().item()}, Test: {data_pyg.test_mask.sum().item()}")
    if use_pe:
        return data_pyg, data['enhanced_texts'], data_pyg.x.shape[1], num_classes
    else:
        return data_pyg, data['node_texts'], data_pyg.x.shape[1], num_classes
def hedge(G, labels):
    # Count edges where the labels of the two connected nodes are the same
    same_label_edges = (labels[G.edge_index[0]] == labels[G.edge_index[1]]).sum().item()
    total_edges = G.num_edges
    heter_edge= same_label_edges*1.0 / total_edges
    print(f"total_nodes:{G.num_nodes}, total_edge:{total_edges}, same_label_edges:{same_label_edges}, heter_edge：{heter_edge}")
    return heter_edge
if __name__ == "__main__":
    data,texts,num_node,num_classes = get_raw_text_actor("", use_text=True, use_pe=True, seed=0)
    label_counts = Counter(data.y.tolist())
    print(label_counts)
    num_nodes = data.num_nodes
    row, col = data.edge_index
    deg = torch.bincount(row, minlength=num_nodes)
    # print("孤立节点个数：", (deg == 0).sum().item())
    heter_edge = hedge(data, data.y)

    '''
    Train: 2649, Val: 883, Test: 884
    Data(x=[4416, 932], edge_index=[2, 24292], y=[4416], num_nodes=4416, train_id=[2649], val_id=[883], test_id=[884], train_mask=[4416], val_mask=[4416], test_mask=[4416])
    孤立节点个数： 0
    total_edge:24292, same_label_edges:13516
    hedge:0.5563971677918657
    '''

    from torch_geometric.datasets import Actor

    dataset = Actor(root='../dataset/Actor_pyg')
    data = dataset[0]
    label_counts = Counter(data.y.tolist())
    num_nodes = data.num_nodes
    print(label_counts)
    heter_edge = hedge(data, data.y)
