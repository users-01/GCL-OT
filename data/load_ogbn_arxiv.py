import logging
import os
import platform
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from ogb.nodeproppred import PygNodePropPredDataset
from torch_geometric.loader import NeighborLoader
from transformers import DistilBertTokenizer, BertTokenizer
import torch_geometric.transforms as T
from torch.utils.data import Dataset, DataLoader, DistributedSampler, RandomSampler
from utils.util import val_overlap, create_dataloaders


def get_raw_text_arxiv_origin(current_dir, use_text=True, use_pe=True, seed=0):
    dataset = PygNodePropPredDataset(name='ogbn-arxiv', transform=T.ToSparseTensor())
    data = dataset[0]
    input_dim = data.x.shape[1]
    labels = data.y.view(-1)
    num_classes = labels.max().item() + 1
    idx_splits = dataset.get_idx_split()
    train_mask = torch.zeros(data.num_nodes).bool()
    val_mask = torch.zeros(data.num_nodes).bool()
    test_mask = torch.zeros(data.num_nodes).bool()
    train_mask[idx_splits['train']] = True
    val_mask[idx_splits['valid']] = True
    test_mask[idx_splits['test']] = True
    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask

    data.edge_index = data.adj_t.to_symmetric()
    row, col, _ = data.edge_index.coo()
    data.edge_index = torch.stack([row, col], dim=0)
    if not use_text:
        return data, None, input_dim, num_classes
    nodeidx2paperid = pd.read_csv(os.path.join(current_dir, 'dataset/ogbn_arxiv/mapping/nodeidx2paperid.csv.gz'), compression='gzip', encoding='utf-8')
    raw_text = pd.read_csv(os.path.join(current_dir,'dataset/ogbn_arxiv_orig/titleabs.tsv'), sep='\t', names=['paper id', 'title', 'abs'], encoding='utf-8') # header=None,
    # logging.info(raw_text.head())
    # raw_text = pd.read_csv('dataset/ogbn_arxiv_orig/titleabs.csv', names=['paper id', 'title', 'abs'], encoding='utf-8') # header=None,
    df = pd.merge(nodeidx2paperid, raw_text, on='paper id')
    text = []
    for ti, ab in zip(df['title'], df['abs']):
        t = 'Title: ' + ti + '\n' + 'Abstract: ' + ab
        text.append(t)
    if not use_pe:
        return data, text, input_dim, num_classes
    arxiv_explanation = torch.load(os.path.join(current_dir, f"dataset/ogbn_arxiv/arxiv_explanation.pt"))
    df = pd.DataFrame({'text': text, 'explanation': arxiv_explanation})
    df['all_text'] = df['text'] + df['explanation']
    text_list = df['all_text'].tolist()
    text_list = np.array(text_list)
    # logging.info(text_list)
    return data, text, input_dim, num_classes

def get_raw_text_arxiv(use_text=False, seed=0):
    current_dir = os.path.dirname(__file__)
    num_class = 40
    file_path = os.path.join(current_dir, "scripts/data_file.txt")
    root_dir = os.path.join(current_dir, "dataset/")
    text_file = os.path.join(current_dir, "dataset/ogbn_arxiv_orig/titleabs.tsv") # no header; columns: paper_id, title, abstract
    nodeidx2paperid_file = os.path.join(current_dir, "dataset/ogbn_arxiv/mapping/nodeidx2paperid.csv.gz")  # have header; columns: node idx, paper id
    label_map_file = os.path.join(current_dir, 'dataset/ogbn_arxiv/mapping/labelidx2arxivcategeory.csv')  # have header; columns: node idx, paper id
    # logging.info(f"Current directory: {current_dir}")
    # logging.info(f"Text file path: {text_file}")
    # logging.info(f"Node index to paper ID file path: {nodeidx2paperid_file}")
    # logging.info(f"Label map file path: {label_map_file}")

    dataset = PygNodePropPredDataset(name='ogbn-arxiv', root=root_dir)
    graph = dataset[0]

    idx_splits = dataset.get_idx_split()
    train_mask = torch.zeros(graph.num_nodes).bool()
    val_mask = torch.zeros(graph.num_nodes).bool()
    test_mask = torch.zeros(graph.num_nodes).bool()
    train_mask[idx_splits['train']] = True
    val_mask[idx_splits['valid']] = True
    test_mask[idx_splits['test']] = True
    graph.train_mask = train_mask
    graph.val_mask = val_mask
    graph.test_mask = test_mask

    graph.edge_index = graph.adj_t.to_symmetric()
    if not use_text:
        return graph, None

    nodeidx2paperid = pd.read_csv(nodeidx2paperid_file, compression='gzip', encoding='utf-8')
    raw_text = pd.read_csv(text_file, sep='\t', names=['paper id', 'title', 'abs'], encoding='utf-8')  # header=None,
    # logging.info(raw_text.head())

    # 类别映射文件
    label_mapping = pd.read_csv(label_map_file, encoding='utf-8') # names=['label idx','arxiv category'],
    # logging.info(label_mapping.head())
    label_dict = {row['label idx']: row['arxiv category'] for _, row in label_mapping.iterrows()}
    graph.category = [label_dict[label.item()] for label in graph.y]
    # 将 nodeidx2paperid 与 raw_text 合并
    df = pd.merge(nodeidx2paperid, raw_text, on='paper id')

    # 创建包含 paper id 和 label 的数据框
    paper_id_to_label = pd.DataFrame({'paper id': nodeidx2paperid['paper id'], 'label': graph.y.squeeze().numpy()})

    # 将 label 合并到 df 中
    df = pd.merge(df, paper_id_to_label, on='paper id')

    # 将 label idx 映射到 arxiv category
    df['arxiv category'] = df['label'].map(label_dict)
    # logging.info(df.head())
    # text = []
    # for ti, ab in zip(df['title'], df['abs']):
    #     t = 'Title: ' + ti + '\n' + 'Abstract: ' + ab
    #     text.append(t)

    return graph, df

def get_ogbn_arxiv_graph_text(current_dir):
    data_name = 'ogbn-arxiv'
    # logging.info('current_dir:', current_dir)
    file_path = os.path.join(current_dir, "scripts/data_file.txt")
    root_dir = os.path.join(current_dir, "dataset/")
    text_file = os.path.join(current_dir,  "dataset/ogbn_arxiv_orig/titleabs.tsv")  # no header; columns: paper_id, title, abstract
    id_mapping_file = os.path.join(current_dir, "dataset/ogbn_arxiv/mapping/nodeidx2paperid.csv.gz")  # have header; columns: node idx, paper id

    # graph
    dataset = PygNodePropPredDataset(name=data_name, root=root_dir)
    graph = dataset[0]
    idx_splits = dataset.get_idx_split()
    train_mask = torch.zeros(graph.num_nodes).bool()
    val_mask = torch.zeros(graph.num_nodes).bool()
    test_mask = torch.zeros(graph.num_nodes).bool()
    train_mask[idx_splits['train']] = True
    val_mask[idx_splits['valid']] = True
    test_mask[idx_splits['test']] = True
    graph.train_mask = train_mask
    graph.val_mask = val_mask
    graph.test_mask = test_mask
    # graph.edge_index = graph.adj_t.to_symmetric()
    # logging.info(graph.edge_index)
    # split_idx = dataset.get_idx_split()
    # train_id, valid_id, test_id = split_idx["train"], split_idx["valid"], split_idx["test"]
    # 90941, 29799, 48603
    # logging.info(graph)
    # input_dim = graph.x.shape[1]
    # # Data(num_nodes=169343, edge_index=[2, 1166243], x=[169343, 128], node_year=[169343, 1], y=[169343, 1])
    # labels = graph.y.view(-1)

    # text
    colname = ['paper_id', 'title', 'abstract']
    df = pd.read_csv(text_file, sep='\t', header=None, names=colname)
    df.set_index('paper_id', inplace=True)
    df['text'] = 'Title: ' + df['title'] + '\nAbstract: ' + df['abstract']
    # logging.info(df)


    # text-graph 匹配
    # logging.info('\ntext-graph')
    id_mapping = pd.read_csv(id_mapping_file)
    id_mapping.columns = ['node_id', 'paper_id']
    id_mapping.sort_values(by='node_id', inplace=True)
    id_mapping.set_index('paper_id', inplace=True)
    df = df.loc[id_mapping.index]
    df['node_id'] = id_mapping['node_id'].values
    df.sort_values(by='node_id', inplace=True)
    df.reset_index(drop=True, inplace=True)
    text_list = df['text'].tolist()

    # 读取类别映射文件
    label_mapping = pd.read_csv(os.path.join(current_dir, 'dataset/ogbn_arxiv/mapping/labelidx2arxivcategeory.csv'))
    label_dict = {row['label idx']: row['arxiv category'] for _, row in label_mapping.iterrows()}
    graph.category = [label_dict[label.item()] for label in graph.y]

    return dataset, graph, text_list, list(label_dict.values())

def get_gpt_explanation():
    arxiv_openai = torch.load("dataset/ogbn_arxiv/arxiv_openai.pt")

    arxiv_explanation = torch.load("dataset/ogbn_arxiv/arxiv_explanation.pt")

    return arxiv_explanation

def load_ogbn_arxiv(bert_version, batch_size=32, max_length=512):
    bert_name = bert_version.split('/')[-1]
    data_name = 'ogbn-arxiv'
    current_dir = os.path.dirname(__file__)
    num_classes = 40
    file_path = os.path.join(current_dir, "scripts/data_file.txt")
    root_dir = os.path.join(current_dir, "dataset/")
    text_file = os.path.join(current_dir, "dataset/ogbn_arxiv_orig/titleabs.tsv") # no header; columns: paper_id, title, abstract
    id_mapping_file = os.path.join(current_dir, "dataset/ogbn_arxiv/mapping/nodeidx2paperid.csv.gz")  # have header; columns: node idx, paper id
    token_file = os.path.join(current_dir, f"res/ogbn_arxiv/tokens_{bert_name}_maxlength{max_length}.pt")

    # graph
    dataset = PygNodePropPredDataset(name=data_name, root=root_dir)
    graph = dataset[0]
    # Data(num_nodes=169343, edge_index=[2, 1166243], x=[169343, 128], node_year=[169343, 1], y=[169343, 1])
    input_dim = graph.x.shape[1]
    # text
    colname = ['paper_id', 'title', 'abstract']
    df = pd.read_csv(text_file, sep='\t', header=None, names=colname)
    df.set_index('paper_id', inplace=True)
    df['text'] = 'Title: ' + df['title'] + '\nAbstract: ' + df['abstract']
    # df.set_index('node_id', inplace=True)

    # text-graph 匹配
    id_mapping = pd.read_csv(id_mapping_file)
    id_mapping.columns = ['node_id', 'paper_id']
    id_mapping.sort_values(by='node_id', inplace=True)
    id_mapping.set_index('paper_id', inplace=True)

    # df = df.loc[id_mapping['node_id']]
    df = df.loc[id_mapping.index]
    df['node_id'] = id_mapping['node_id'].values
    # df['paper_id_map'] = id_mapping['paper_id'].values
    df.sort_values(by='node_id', inplace=True)
    df.reset_index(drop=True, inplace=True)
    text_list = df['text'].tolist()
    if 'distill' in bert_version:
        tokenizer = DistilBertTokenizer.from_pretrained(bert_version)
    else:
        tokenizer = BertTokenizer.from_pretrained(bert_version)
    # tokens
    if os.path.exists(token_file):
        tokens = torch.load(token_file)
    else:
        tokens = tokenizer(text_list, max_length=max_length, truncation=True, padding='max_length', return_tensors='pt')
        torch.save(tokens, token_file)
    # df['input_ids'] = tokens['input_ids']
    # df['attention_mask'] = tokens['attention_mask']
    # logging.info(f"Time:{datetime.now()}, ------------------------------- create_dataloaders --------------------------")
    input_ids = tokens['input_ids']
    attention_mask = tokens['attention_mask']
    labels = graph.y.view(-1)
    train_dataloader, val_dataloader, test_dataloader = create_dataloaders(input_ids=input_ids, attention_mask=attention_mask, labels=labels, batch_size=batch_size)
    return train_dataloader, val_dataloader, test_dataloader, input_dim, num_classes

def load_ogbn_arxiv_pyg(bert_version, batch_size=512, max_length=512, suggraphdataloader_batchsize=2048, device='cuda'):
    bert_name = bert_version.split('/')[-1]
    data_name = 'ogbn-arxiv'
    num_classes = 40
    current_dir = os.path.dirname(__file__)
    # res_dir = os.path.join(current_dir, "res", "data_name")
    file_path = os.path.join(current_dir, "../scripts/data_file.txt")
    root_dir = os.path.join(current_dir, "../dataset/")
    text_file = os.path.join(current_dir, "../dataset/ogbn_arxiv_orig/titleabs.tsv") # no header; columns: paper_id, title, abstract
    id_mapping_file = os.path.join(current_dir, "../dataset/ogbn_arxiv/mapping/nodeidx2paperid.csv.gz")  # have header; columns: node idx, paper id
    # bert_version = os.path.join(current_dir, "../local_scibert/")
    # token_file = os.path.join(res_dir, f"ogbn_arxiv_{bert_name}_tokens.pt")
    token_file = os.path.abspath(os.path.join(current_dir, f"../res/ogbn_arxiv/tokens_{bert_name}_maxlength{max_length}.pt"))

    # graph
    dataset = PygNodePropPredDataset(name=data_name, root=root_dir)
    split_idx = dataset.get_idx_split()
    train_id, valid_id, test_id = split_idx["train"], split_idx["valid"], split_idx["test"]
    # 90941, 29799, 48603
    graph = dataset[0]
    input_dim = graph.x.shape[1]
    # Data(num_nodes=169343, edge_index=[2, 1166243], x=[169343, 128], node_year=[169343, 1], y=[169343, 1])
    labels = graph.y.view(-1)

    # text
    colname = ['paper_id', 'title', 'abstract']
    df = pd.read_csv(text_file, sep='\t', header=None, names=colname)
    df.set_index('paper_id', inplace=True)
    df['text'] = 'Title: ' + df['title'] + '\nAbstract: ' + df['abstract']
    # df.set_index('node_id', inplace=True)

    # text-graph 匹配
    id_mapping = pd.read_csv(id_mapping_file)
    id_mapping.columns = ['node_id', 'paper_id']
    id_mapping.sort_values(by='node_id', inplace=True)
    id_mapping.set_index('paper_id', inplace=True)
    # df = df.loc[id_mapping['node_id']]
    df = df.loc[id_mapping.index]
    df['node_id'] = id_mapping['node_id'].values
    # df['paper_id_map'] = id_mapping['paper_id'].values
    df.sort_values(by='node_id', inplace=True)
    df.reset_index(drop=True, inplace=True)
    text_list = df['text'].tolist()

    # tokens
    if 'distill' in bert_version:
        tokenizer = DistilBertTokenizer.from_pretrained(bert_version)
    else:
        tokenizer = BertTokenizer.from_pretrained(bert_version)
    if os.path.exists(token_file):
        tokens = torch.load(token_file)
    else:
        tokens = tokenizer(
            text_list,
            max_length=max_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        torch.save(tokens, token_file)
    input_ids = tokens['input_ids']
    attention_mask = tokens['attention_mask']
    # node_features = {
    #     'input_ids': input_ids,
    #     'attention_mask': attention_mask
    # }
    # graph.node_features = node_features
    graph.input_ids = input_ids
    graph.attention_mask = attention_mask

    # logging.info(f"Time:{datetime.now()}, ------------------------------- create_dataloaders --------------------------")
    data = graph.to(device, 'x', 'y')
    train_loader = NeighborLoader(
        data,
        input_nodes=train_id,
        num_neighbors=[10, 10, 5],
        batch_size=batch_size,
        shuffle=True,
        num_workers=12,
        persistent_workers=True,
    )
    train_loader = NeighborLoader(
        data,
        input_nodes=train_id,
        num_neighbors=[10, 10, 5],
        batch_size=batch_size,
        shuffle=True,
        num_workers=12,
        persistent_workers=True,
    )
    # val_loader = NeighborLoader(
    #     data,
    #     input_nodes=valid_id,
    #     num_neighbors=[10, 10, 5],
    #     batch_size=512,
    #     shuffle=True,
    #     num_workers=12,
    #     persistent_workers=True,
    # )
    subgraph_loader = NeighborLoader(
        data,
        input_nodes=None,
        num_neighbors=[-1],
        batch_size=suggraphdataloader_batchsize,
        num_workers=12,
        persistent_workers=True,
    )
    # return train_loader, val_loader, subgraph_loader, input_dim, num_classes, split_idx
    return train_loader, subgraph_loader, graph, split_idx

def load_ogbn_arxiv_pyg_hubuzhixin(device, args):
    # logging.info(f"Time:{datetime.now()}, ------------------------------- load_ogbn_arxiv_pyg_hubuzhixin --------------------------")
    bert_name = args.bert_version.split('/')[-1] if platform.system() != 'Windows' else args.bert_version.split('\\')[-1]
    token_file = os.path.join(args.current_dir, f"res/ogbn_arxiv/tokens_{bert_name}_maxlength{args.max_length}.pt")

    dataset, graph, text_list, classes  = get_ogbn_arxiv_graph_text(args.current_dir)
    split_idx = dataset.get_idx_split()
    # train_id, valid_id, test_id = split_idx["train"], split_idx["valid"], split_idx["test"]
    # 90941, 29799, 48603
    # Data(num_nodes=169343, edge_index=[2, 1166243], x=[169343, 128], node_year=[169343, 1], y=[169343, 1])
    arxiv_explanation = torch.load(os.path.join(args.current_dir, f"dataset/ogbn_arxiv/arxiv_explanation.pt"))
    df = pd.DataFrame({'text': text_list, 'explanation': arxiv_explanation})
    df['all_text'] = df['text'] + df['explanation']
    text_list = df['all_text'].tolist()
    text_list = np.array(text_list)
    # logging.info(text_list)

    # tokens
    # logging.info(f'tokens bert_version:{args.bert_version}')
    if 'distill' in args.bert_version:
        tokenizer = DistilBertTokenizer.from_pretrained(args.bert_version)
    else:
        tokenizer = BertTokenizer.from_pretrained(args.bert_version)
    if os.path.exists(token_file):
        # logging.info(f"token_file {token_file} exists")
        tokens = torch.load(token_file)
    else:
        logging.info(f"token_file {token_file} not exists, need generate")
        tokens = tokenizer(text_list, max_length=args.max_length, truncation=True, padding='max_length', return_tensors='pt')
        torch.save(tokens, token_file)

    input_ids = tokens['input_ids']
    attention_mask = tokens['attention_mask']
    graph.input_ids = input_ids
    graph.attention_mask = attention_mask

    # logging.info(f"Time:{datetime.now()}, ------------------------------- create_dataloaders --------------------------")
    graph = graph.to(device, 'x', 'y')

    # logging.info(graph)
    idx_splits = dataset.get_idx_split()
    train_mask = torch.zeros(graph.num_nodes).bool()
    val_mask = torch.zeros(graph.num_nodes).bool()
    test_mask = torch.zeros(graph.num_nodes).bool()
    train_mask[idx_splits['train']] = True
    val_mask[idx_splits['valid']] = True
    test_mask[idx_splits['test']] = True
    graph.train_mask = train_mask
    graph.val_mask = val_mask
    graph.test_mask = test_mask

    train_loader = NeighborLoader(
        data=graph,
        input_nodes=graph.train_mask,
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
    )
    graph_infer_loader = NeighborLoader(
        graph,
        input_nodes=None,
        num_neighbors=[-1],
        batch_size=args.subgraphdataloader_batchsize,
    )
    # return train_loader, subgraph_loader, graph, split_idx
    return train_loader, text_infer_loader, graph_infer_loader, graph, split_idx


class TextDataset(Dataset):
    def __init__(self, input_ids, attention_mask, labels, indices):
        self.input_ids = input_ids[indices]
        self.attention_mask = attention_mask[indices]
        self.labels = labels[indices]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.attention_mask[idx], self.labels[idx]


def collate_fn(batch):
    input_ids = torch.stack([item[0] for item in batch])
    attention_mask = torch.stack([item[1] for item in batch])
    labels = torch.tensor([item[2] for item in batch])
    return input_ids, attention_mask, labels

def load_ogbn_arxiv_ft(device, token_file, seed, data_name, current_dir, tokenizer, max_length, batch_size, use_pe=True):
    # logging.info(f"Time:{datetime.now()}, ------------------------------- load_ogbn_arxiv_pyg_hubuzhixin --------------------------")
    graph, text_list  = get_raw_text_arxiv_origin(current_dir, use_text=True, seed=seed)

    val_overlap(graph.train_id, graph.val_id, graph.test_id)
    input_dim = graph.x.shape[1]
    labels = graph.y.view(-1)
    num_classes = labels.max().item() + 1
    # split_idx = dataset.get_idx_split()
    # train_id, valid_id, test_id = split_idx["train"], split_idx["valid"], split_idx["test"]
    # 90941, 29799, 48603
    # Data(num_nodes=169343, edge_index=[2, 1166243], x=[169343, 128], node_year=[169343, 1], y=[169343, 1])
    if use_pe:
        arxiv_explanation = torch.load(os.path.join(current_dir, f"dataset/ogbn_arxiv/arxiv_explanation.pt"))
        df = pd.DataFrame({'text': text_list, 'explanation': arxiv_explanation})
        df['all_text'] = df['text'] + df['explanation']
        text_list = df['all_text'].tolist()
        text_list = np.array(text_list)
    # logging.info(text_list)

    # tokens
    if os.path.exists(token_file):
        tokens = torch.load(token_file)
    else:
        tokens = tokenizer(text_list, max_length=max_length, truncation=True, padding='max_length', return_tensors='pt')
        torch.save(tokens, token_file)
    train_dataset = TextDataset(tokens['input_ids'], tokens['attention_mask'], graph.y, graph.train_mask)
    valid_dataset = TextDataset(tokens['input_ids'], tokens['attention_mask'], graph.y, graph.val_mask)
    test_dataset = TextDataset(tokens['input_ids'], tokens['attention_mask'], graph.y, graph.test_mask)
    train_sampler = RandomSampler(train_dataset)
    valid_sampler = RandomSampler(valid_dataset)
    test_sampler = RandomSampler(test_dataset)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, sampler=valid_sampler, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, sampler=test_sampler, collate_fn=collate_fn)
    # logging.info(f"train_loader:{len(train_loader)},valid_loader:{len(valid_loader)},test_loader:{len(test_loader)}")
    return train_loader, valid_loader, test_loader, input_dim, num_classes



if __name__ == '__main__':
    current_dir = rf"D:\AAAAA\code\tags"
    # current_dir = os.path.abspath("")
    data, text, input_dim, num_classes = get_raw_text_arxiv_origin(current_dir, use_text=True, use_pe=True, seed=0)

    print(data)
    print(text[0])