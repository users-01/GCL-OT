import os
import warnings

import numpy as np
import torch
from torch_geometric.loader import NeighborLoader
# from utils.graph_utils import precompute_neighbor_features_undirected_mask
from data.load_arxiv_2023 import get_raw_text_arxiv_2023
from data.load_cora import get_raw_text_cora
from data.load_ogbn_arxiv import get_raw_text_arxiv_origin
from data.load_products import get_raw_text_products
from data.load_pubmed import get_raw_text_pubmed
from data.load_actor import get_raw_text_actor
from data.load_amazon_ratings import get_raw_text_amazon_ratings
from data.load_webpage import get_raw_text_webpage
from utils.graph_utils import precompute_neighbor_features_undirected_mask
from utils.util import token_dataloader, preprocess_texts_spacy_full


def data_attributes(data_name):
    datasets_info = {'cora': {'num_nodes': 2708, 'num_edges': 5278, 'num_classes': 7, 'feat_dim': 1433},
                     'citeseer': {'num_nodes': 3327, 'num_edges': 4732, 'num_classes': 6, 'feat_dim': 3703},
                     'pubmed': {'num_nodes': 19717, 'num_edges': 44324, 'num_classes': 3, 'feat_dim': 500},
                     'arxiv': {'num_nodes': 169343, 'num_edges': 1166243, 'num_classes': 40, 'feat_dim': 128},
                     'arxiv_2023': {'num_nodes': 46198, 'num_edges': 78548, 'num_classes': 40, 'feat_dim': 128},
                     'products': {'num_nodes': 54025, 'num_edges': 74420, 'num_classes': 47, 'feat_dim': 100},
                     # 'cornell': {'num_nodes': 183, 'num_edges': 298, 'num_classes': 5, 'feat_dim': 1703}, #
                     'cornell': {'num_nodes': 195, 'num_edges': 304, 'num_classes': 5, 'feat_dim': 1703},
                     # 'texas': {'num_nodes': 183, 'num_edges': 325, 'num_classes': 5, 'feat_dim': 1703}, #
                     'texas': {'num_nodes': 187, 'num_edges': 328, 'num_classes': 5, 'feat_dim': 1703},
                     # 'wisconsin': {'num_nodes': 251, 'num_edges': 515, 'num_classes': 5, 'feat_dim': 1703}, #
                     'wisconsin': {'num_nodes': 265, 'num_edges': 530, 'num_classes': 5, 'feat_dim': 1703},
                     # 'Actor': {'num_nodes': 7600, 'num_edges': 30019, 'num_classes': 5, 'feat_dim': 932}, #
                     'actor': {'num_nodes': 4416, 'num_edges': 12172, 'num_classes': 5, 'feat_dim': 932},
                     'amazon_ratings': {'num_nodes': 24492, 'num_edges': 186100, 'num_classes': 5, 'feat_dim': 300},
                     'arxiv_year': {'num_nodes': 169343, 'num_edges': 1166243, 'num_classes': 5, 'feat_dim': 128}, }

    return datasets_info.get(data_name.lower(), "数据集不存在")


def get_main_data(data_name, current_dir, seed, use_text=True, use_pe=True):
    if data_name.lower() == "pubmed":
        graph, text_list, input_dim, num_classes = get_raw_text_pubmed(current_dir, use_text=use_text, use_pe=use_pe,
            seed=seed)
    elif data_name.lower() == "arxiv_2023":
        graph, text_list, input_dim, num_classes = get_raw_text_arxiv_2023(current_dir, use_text=use_text,
            use_pe=use_pe, seed=seed)
    elif data_name.lower() == "cora":
        graph, text_list, input_dim, num_classes = get_raw_text_cora(current_dir, use_text=use_text, use_pe=use_pe,
            seed=seed)
    elif data_name.lower() == "ogbn_arxiv":
        graph, text_list, input_dim, num_classes = get_raw_text_arxiv_origin(current_dir, use_text=use_text,
            use_pe=use_pe, seed=seed)
    elif data_name.lower() == "ogbn_products":
        graph, text_list, input_dim, num_classes = get_raw_text_products(current_dir, use_text=use_text, use_pe=use_pe,
            seed=seed)
    elif data_name.lower() == "amazon_ratings":
        graph, text_list, input_dim, num_classes = get_raw_text_amazon_ratings(current_dir, use_text=use_text,
            use_pe=use_pe, seed=seed)
    elif data_name.lower() == "wisconsin":
        graph, text_list, input_dim, num_classes = get_raw_text_webpage("wisconsin", current_dir, use_text=True,
            use_pe=True, seed=0)
    elif data_name.lower() == "cornell":
        graph, text_list, input_dim, num_classes = get_raw_text_webpage("cornell", current_dir, use_text=True,
            use_pe=True, seed=0)
    elif data_name.lower() == "texas":
        graph, text_list, input_dim, num_classes = get_raw_text_webpage("texas", current_dir, use_text=True,
            use_pe=True, seed=0)
    elif data_name.lower() == "actor":
        graph, text_list, input_dim, num_classes = get_raw_text_actor(current_dir, use_text=True, use_pe=False)
    else:
        print(f"No {data_name.lower()}!")
        graph, text_list, input_dim, num_classes = None, None, None, None
    # text_list = preprocess_texts_spacy_full(text_list)
    return graph, text_list, input_dim, num_classes


def get_dataloader(device, token_file, seed, data_name, current_dir, tokenizer, max_length, batch_size, use_text=True,
                   use_pe=True):
    graph, text_list, input_dim, num_classes = get_main_data(data_name, current_dir, seed, use_text=use_text,
        use_pe=use_pe)
    train_dataloader, val_dataloader, test_dataloader, input_dim, num_classes = token_dataloader(graph, text_list,
        token_file, tokenizer, max_length, batch_size, input_dim, num_classes)
    return train_dataloader, val_dataloader, test_dataloader, input_dim, num_classes


def main_dataloader(data, text, args, tokenizer, device):
    if isinstance(text, np.ndarray):
        text = text.tolist()
    # tokens
    if os.path.exists(args.token_file):
        tokens = torch.load(args.token_file, map_location=torch.device("cpu"))
    else:
        tokens = tokenizer(text, max_length=args.max_length, truncation=True, padding='max_length', return_tensors='pt')
        os.makedirs(os.path.dirname(os.path.abspath(args.token_file)), exist_ok=True)
        torch.save(tokens, args.token_file)
    data.input_ids = tokens['input_ids']  # .contiguous()
    data.attention_mask = tokens['attention_mask']  # .contiguous()

    split_idx = {'train': torch.tensor(data.train_id).long(), 'valid': torch.tensor(data.val_id).long(),
                 'test': torch.tensor(data.test_id).long()}
    data.node_id = torch.tensor(np.arange(0, data.num_nodes))
    data.y = data.y.long() #
    # graph = data #.to(device, 'x', 'y', 'edge_index','train_mask','val_mask','test_mask')  # ,'input_ids','attention_mask'
    # graph.x = graph.x.contiguous()
    # graph.y = graph.y.contiguous()
    # # graph.y = graph.y.squeeze()
    # graph.y = data.y.view(-1)
    # graph.edge_index = graph.edge_index.contiguous()
    # # graph.node_id = graph.node_id.contiguous()
    data.num_classes = data.y.max().item() + 1

    # # 后加，把训练中的这一步放到这里来计算了
    precomputed_neighbor_features, graph_mask_outputs = precompute_neighbor_features_undirected_mask(
        node_features=data.x, edge_index=data.edge_index, max_num_neighbors=args.max_neighbors)
    data.batch_neighbors_features = precomputed_neighbor_features # .to(device)
    data.batch_neighbors_mask = graph_mask_outputs # .to(device)

    # num_workers=12,
    # persistent_workers=True, 这两句加了会变0！！！
    text_infer_loader = NeighborLoader(data, input_nodes=None, num_neighbors=args.num_neighbors,
        batch_size=args.bert_batch_size, replace=True,subgraph_type ="bidirectional") # , shuffle=False ,directed=False
    graph_infer_loader = NeighborLoader(data, input_nodes=None, num_neighbors=[-1],
        batch_size=args.subgraphdataloader_batchsize, replace=True,subgraph_type ="bidirectional") # ,  shuffle=False ,directed=False
    train_loader = NeighborLoader(data=data, input_nodes=data.train_mask, num_neighbors=args.num_neighbors,
        batch_size=args.batch_size, shuffle=True,subgraph_type ="bidirectional") # ,directed=False replace=True,,
    # * :obj:`batch_size` 种子节点数（批次中的第一个节点）
    # * :obj:`n_id` 每个采样节点的全局节点索引
    # * :obj:`e_id` 每个采样边的全局边索引
    # * :obj:`input_id`：:obj:`input_nodes` 的全局索引
    # * :obj:`num_sampled_nodes`：每跳采样节点数
    # * :obj:`num_sampled_edges`：每跳采样边数
    return train_loader, text_infer_loader, graph_infer_loader, data, split_idx



def get_main_dataloader(args, tokenizer, device, seed, use_text=True, use_pe=True):
    graph, text_list, input_dim, num_classes = get_main_data(args.data_name, args.current_dir, seed, use_text=use_text,
        use_pe=use_pe)
    train_loader, bert_infer_loader, gnn_infer_loader, graph, split_idx = main_dataloader(graph, text_list, args,
        tokenizer, device)
    return train_loader, bert_infer_loader, gnn_infer_loader, graph, split_idx
