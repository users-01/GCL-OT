import logging
import logging
import os
import warnings

from torch_geometric.loader import NeighborLoader
from transformers import BertTokenizer, DistilBertTokenizer

from utils.util import read_results, val_overlap, TextDataset, collate_fn

warnings.filterwarnings("ignore", category=UserWarning, module="transformers.utils.generic")
warnings.filterwarnings('ignore', category=FutureWarning, module='transformers.optimization')

import platform

import numpy as np
import torch
import random

from torch_geometric.datasets import Planetoid
import torch_geometric.transforms as T
from torch.utils.data import DataLoader, RandomSampler


# return cora dataset as pytorch geometric Data object together with 60/20/20 split, and list of cora IDs
def get_cora_casestudy(current_dir,SEED=0):
    data_X, data_Y, data_citeid, data_edges = parse_cora(current_dir)
    # data_X = sklearn.preprocessing.normalize(data_X, norm="l1")

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)
    np.random.seed(SEED)  # Numpy module.
    random.seed(SEED)  # Python random module.

    # load data
    data_name = 'cora'
    dataset_root = os.path.join(current_dir,'dataset')
    # path = osp.join(osp.dirname(osp.realpath(__file__)), 'dataset')
    dataset = Planetoid(dataset_root, data_name, transform=T.NormalizeFeatures())
    data = dataset[0]

    data.x = torch.tensor(data_X).float()
    data.edge_index = torch.tensor(data_edges).long()
    data.y = torch.tensor(data_Y).long()
    data.num_nodes = len(data_Y)

    # split data
    node_id = np.arange(data.num_nodes)
    np.random.shuffle(node_id)

    data.train_id = np.sort(node_id[:int(data.num_nodes * 0.6)])
    data.val_id = np.sort(node_id[int(data.num_nodes * 0.6):int(data.num_nodes * 0.8)])
    data.test_id = np.sort(node_id[int(data.num_nodes * 0.8):])

    data.train_mask = torch.tensor([x in data.train_id for x in range(data.num_nodes)])
    data.val_mask = torch.tensor([x in data.val_id for x in range(data.num_nodes)])
    data.test_mask = torch.tensor([x in data.test_id for x in range(data.num_nodes)])
    if val_overlap(data.train_id, data.val_id, data.test_id):
        exit(-1)
    return data, data_citeid
    #
    # data.train_indices = data.train_mask.nonzero(as_tuple=True)[0]  # 将布尔掩码转换为整数索引
    # data.val_indices = data.val_mask.nonzero(as_tuple=True)[0]  # 将布尔掩码转换为整数索引
    # data.test_indices = data.test_mask.nonzero(as_tuple=True)[0]  # 将布尔掩码转换为整数索引
# credit: https://github.com/tkipf/pygcn/issues/27, xuhaiyun


def parse_cora(current_dir):
    path = 'dataset/cora_orig/cora'
    text_path = "{}.content".format(path)
    text_path = os.path.join(current_dir,text_path)
    idx_features_labels = np.genfromtxt(text_path, dtype=np.dtype(str))

    data_X = idx_features_labels[:, 1:-1].astype(np.float32)
    labels = idx_features_labels[:, -1]
    class_map = {x: i for i, x in enumerate(['Case_Based', 'Genetic_Algorithms', 'Neural_Networks',
                                            'Probabilistic_Methods', 'Reinforcement_Learning', 'Rule_Learning', 'Theory'])}
    data_Y = np.array([class_map[l] for l in labels])
    data_citeid = idx_features_labels[:, 0]
    idx = np.array(data_citeid, dtype=np.dtype(str))
    idx_map = {j: i for i, j in enumerate(idx)}
    cites_path = "{}.cites".format(path)
    cites_path = os.path.join(current_dir,cites_path)
    edges_unordered = np.genfromtxt(cites_path, dtype=np.dtype(str))
    edges = np.array(list(map(idx_map.get, edges_unordered.flatten()))).reshape(edges_unordered.shape)
    data_edges = np.array(edges[~(edges == None).max(1)], dtype='int')
    data_edges = np.vstack((data_edges, np.fliplr(data_edges)))
    return data_X, data_Y, data_citeid, np.unique(data_edges, axis=0).transpose()

def get_raw_text_cora(current_dir, use_text=True, use_pe=True, seed=0):
    data, data_citeid = get_cora_casestudy(current_dir, seed)
    n = data.y.shape[0]
    input_dim = data.x.shape[1]
    num_classes = data.y.max().item() + 1

    if not use_text:
        return data, None, input_dim, num_classes


    if not use_pe:
        logging.info("--- readlines dataset/cora_orig/mccallum/cora/papers")
        with open(os.path.join(current_dir, f'dataset/cora_orig/mccallum/cora/papers')) as f:
            lines = f.readlines()
        pid_filename = {}
        for line in lines:
            pid = line.split('\t')[0]
            fn = line.split('\t')[1]
            pid_filename[pid] = fn
        logging.info("--- dataset/cora_orig/mccallum/cora/extractions/")

        path = os.path.join(current_dir, f'dataset/cora_orig/mccallum/cora/extractions/')
        text = []
        for pid in data_citeid:
            fn = pid_filename[pid]
            if platform.system() == 'Windows':
                fn = fn.replace(":", "_")
            with open(path + fn) as f:
                lines = f.read().splitlines()
            for line in lines:
                if 'Title:' in line:
                    ti = line
                if 'Abstract:' in line:
                    ab = line
            text.append(ti + '\n' + ab)
        logging.info("--- return data, text")
        return data, text, input_dim, num_classes

    new_res_file = os.path.join(current_dir, f"res/cora/text_pe_new2.txt")
    text = read_results(new_res_file)
    return data, text, input_dim, num_classes
####################################################################################### + TEXT

def load_cora_dataloader(device, args):
    data, text, input_dim, num_classes = get_raw_text_cora(args.current_dir, use_text=True, use_pe=True, seed=0)
    if text is not None:
        bert_name = args.bert_version.split('/')[-1] if platform.system() != 'Windows' else args.bert_version.split('\\')[-1]
        token_file = os.path.join(args.current_dir, f"res/{args.data_name}/tokens_{bert_name}_maxlength{args.max_length}.pt")
        if os.path.exists(token_file):
            logging.info(f"token_file {token_file} exists")
            tokens = torch.load(token_file)
        else:
            logging.info(f"token_file {token_file} not exists, need generate\ntokens bert_version:{args.bert_version}")
            if 'distill' in args.bert_version:
                tokenizer = DistilBertTokenizer.from_pretrained(args.bert_version)
            else:
                tokenizer = BertTokenizer.from_pretrained(args.bert_version)
            tokens = tokenizer(text, max_length=args.max_length, truncation=True, padding='max_length',return_tensors='pt')
            torch.save(tokens, token_file)
        data.input_ids = tokens['input_ids']# .contiguous()
        data.attention_mask = tokens['attention_mask']# .contiguous()

    split_idx = {'train': torch.tensor(data.train_id).long(), 'valid': torch.tensor(data.val_id).long(), 'test': torch.tensor(data.test_id).long()}
    # logging.info(split_idx['train'])

    data.y = data.y.unsqueeze(1).long()
    graph = data.to(device, 'x', 'y')
    graph.x = graph.x.contiguous()
    graph.y = graph.y.contiguous()
    graph.edge_index = graph.edge_index.contiguous()
    # logging.info("\n在创建 NeighborLoader 前, graph.y:", graph.y)

    train_loader = NeighborLoader(
        data=graph,
        input_nodes= graph.train_mask,
        num_neighbors=args.num_neighbors,
        batch_size=args.bert_batch_size,
        shuffle=True,
        # num_workers=12,
        # persistent_workers=True, 这两句加了会变0！！！
    )
    # logging.info("\n在创建 NeighborLoader 后, batch循环前, , graph.y:", graph.y)
    # logging.info("\n在load_cora_dataloader中, batch循环前, , train_loader.data.x:", train_loader.data.x, train_loader.data.x.max())
    # logging.info("\n在load_cora_dataloader中, batch循环前, , train_loader.data.y:", train_loader.data.y, train_loader.data.y.max())
    # logging.info("\n在load_cora_dataloader中, batch循环前, , graph.y:", graph.y)
    # for batch in train_loader:
    #     logging.info("\n在load_cora_dataloader中, batch, , train_loader.data.y:", train_loader.data.y)
    #     input_nodes = batch.n_id[:args.batch_size]
    #     logging.info("\n在load_cora_dataloader中, batch, graph.y:", graph.y, "graph.y.max():", graph.y.max(), "graph.y.min():",
    #           graph.y.min())
    #     logging.info("\n在load_cora_dataloader中,  batch, graph.y[input_nodes]:", graph.y[input_nodes])
    #     logging.info("\nload_cora_dataloader中,  batch, graph.y[input_nodes].squeeze():", graph.y[input_nodes].squeeze())
    #     logging.info("\nload_cora_dataloader中,  batch, batch.y:", batch.y)
    #     logging.info("\nload_cora_dataloader中,  batch, batch.y[:batch_size].squeeze():", batch.y[:args.batch_size].squeeze())
    # exit(0)
    text_infer_loader = NeighborLoader(
        graph,
        input_nodes=None,
        num_neighbors=args.num_neighbors,
        batch_size=args.bert_batch_size,
        shuffle=True,
        # num_workers=1,
        # persistent_workers=True,
    )
    graph_infer_loader = NeighborLoader(
        graph,
        input_nodes=None,
        num_neighbors=[-1],
        batch_size=args.subgraphdataloader_batchsize,
        # num_workers=1,
        # persistent_workers=True,
    )
    return train_loader, text_infer_loader, graph_infer_loader, graph, split_idx


########################################################################################## PE

def load_cora_pe_dataloader(device, tokenizer, args, seed, use_text=True, use_pe=True, need_degree=False):
    data, text, input_dim, num_classes = get_raw_text_cora(args.current_dir, use_text=use_text, use_pe=use_pe, seed=seed)
    logging.info(f"---- Finish Get data -----")
    input_dim = data.x.shape[1]
    labels = data.y.view(-1)
    num_classes = labels.max().item() + 1
    logging.info(f"---- token -----")

    # # Calculate degrees
    # degrees = torch.zeros(data.num_nodes, device=device)
    # for i in range(data.edge_index.size(1)):
    #     u, v = data.edge_index[:, i]
    #     degrees[u] += 1
    #     degrees[v] += 1
    # max_degree = degrees.max()

    # tokens
    if os.path.exists(args.token_file):
        tokens = torch.load(args.token_file)
    else:
        tokens = tokenizer(text, max_length=args.max_length, truncation=True, padding='max_length', return_tensors='pt')
        torch.save(tokens, args.token_file)

    data.input_ids = tokens['input_ids']# .contiguous()
    data.attention_mask = tokens['attention_mask']# .contiguous()
    split_idx = {'train': torch.tensor(data.train_id).long(), 'valid': torch.tensor(data.val_id).long(), 'test': torch.tensor(data.test_id).long()}
    data.node_id = torch.tensor(np.arange(0, data.num_nodes))
    data.y = data.y.unsqueeze(1).long()
    graph = data.to(device, 'x', 'y', 'edge_index', 'node_id')
    # graph.node_degree = degrees
    # graph.degree_weight = degrees/max_degree*1.0

    graph.x = graph.x.contiguous()
    graph.y = graph.y.contiguous()
    graph.y = graph.y.squeeze()
    graph.edge_index = graph.edge_index.contiguous()
    graph.node_id = graph.node_id.contiguous()
    graph.num_classes = graph.y.max().item()+1

    # logging.info("\n在创建 NeighborLoader 前, graph.y:", graph.y)
    train_loader = NeighborLoader(
        data=graph,
        input_nodes= graph.train_mask,
        num_neighbors=args.num_neighbors,
        batch_size=args.batch_size,
        shuffle=True,
        # drop_last=True,
        # num_workers=12,
        # persistent_workers=True, 这两句加了会变0！！！
    )
    # logging.info("\n在创建 NeighborLoader 后, batch循环前, , graph.y:", graph.y)
    # logging.info("\n在load_cora_dataloader中, batch循环前, , train_loader.data.x:", train_loader.data.x, train_loader.data.x.max())
    # logging.info("\n在load_cora_dataloader中, batch循环前, , train_loader.data.y:", train_loader.data.y, train_loader.data.y.max())
    # logging.info("\n在load_cora_dataloader中, batch循环前, , graph.y:", graph.y)
    # for batch in train_loader:
    #     logging.info("\n在load_cora_dataloader中, batch, , train_loader.data.y:", train_loader.data.y)
    #     input_nodes = batch.n_id[:args.batch_size]
    #     logging.info("\n在load_cora_dataloader中, batch, graph.y:", graph.y, "graph.y.max():", graph.y.max(), "graph.y.min():", graph.y.min())
    #     logging.info("\n在load_cora_dataloader中,  batch, graph.y[input_nodes]:", graph.y[input_nodes])
    #     logging.info("\nload_cora_dataloader中,  batch, graph.y[input_nodes].squeeze():", graph.y[input_nodes].squeeze())
    #     logging.info("\nload_cora_dataloader中,  batch, batch.y:", batch.y)
    #     logging.info("\nload_cora_dataloader中,  batch, batch.y[:batch_size].squeeze():", batch.y[:args.batch_size].squeeze())
    #     logging.info("\nload_cora_dataloader中,  batch, batch.y[input_nodes].squeeze():", batch.y[input_nodes].squeeze())
    # exit(0)
    text_infer_loader = NeighborLoader(
        graph,
        input_nodes=None,
        num_neighbors=args.num_neighbors,
        batch_size=args.bert_batch_size,
        shuffle=True,
        # num_workers=1,
        # persistent_workers=True,
    )
    graph_infer_loader = NeighborLoader(
        graph,
        input_nodes=None,
        num_neighbors=[-1],
        batch_size=args.subgraphdataloader_batchsize,
        # num_workers=1,
        # persistent_workers=True,
    )
    return train_loader, text_infer_loader, graph_infer_loader, graph, split_idx

####################################################################################### Finetune bert

# 创建自定义 Dataset
def load_cora_textpe_dataloader_finetune(device, token_file, seed, data_name, current_dir, tokenizer, max_length, batch_size,use_pe=True):
    logging.info(f"---- Get data -----")
    if use_pe:
        data, text, input_dim, num_classes = get_raw_text_cora(current_dir, use_text=True, use_pe=True, seed=seed)
        new_res_file = os.path.join(current_dir, f"res/{data_name}/text_pe_new2.txt")
        # text = read_results(new_res_file)
        text = read_results(new_res_file)
    else:
        data, text, input_dim, num_classes = get_raw_text_cora(current_dir, use_text=True, use_pe=False, seed=0)
    logging.info(f"---- Finish Get data -----")
    input_dim = data.x.shape[1]
    labels = data.y.view(-1)
    num_classes = labels.max().item() + 1
    logging.info(f"---- token -----")
    if os.path.exists(token_file):
        tokens = torch.load(token_file)
    else:
        tokens = tokenizer(text, max_length=max_length, truncation=True, padding='max_length', return_tensors='pt')
        torch.save(tokens, token_file)
    logging.info(f"---- TextDataset -----")
    train_dataset = TextDataset(tokens['input_ids'], tokens['attention_mask'], labels, data.train_id)
    valid_dataset = TextDataset(tokens['input_ids'], tokens['attention_mask'], labels, data.val_id)
    test_dataset = TextDataset(tokens['input_ids'], tokens['attention_mask'], labels, data.test_id)
    logging.info(f"---- RandomSampler -----")
    train_sampler = RandomSampler(train_dataset)
    valid_sampler = RandomSampler(valid_dataset)
    test_sampler = RandomSampler(test_dataset)
    logging.info(f"---- DataLoader -----")
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, sampler=valid_sampler, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, sampler=test_sampler, collate_fn=collate_fn)
    logging.info(f"train_loader:{len(train_loader)}, valid_loader:{len(valid_loader)}, test_loader:{len(test_loader)}")
    return train_loader, valid_loader, test_loader, input_dim, num_classes

if __name__ == '__main__':
    # current_dir = ""
    current_dir = os.path.abspath("/home/jupyter-renyating1/tags/")
    data, text, input_dim, num_classes = get_raw_text_cora(current_dir, use_text=True, use_pe=True, seed=0)
    print(data)
    print(text[0])