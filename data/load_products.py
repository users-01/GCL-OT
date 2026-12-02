import logging
from ogb.nodeproppred import PygNodePropPredDataset
import torch_geometric.transforms as T
import torch
import pandas as pd
import json
import numpy as np
import os
import time

from torch_sparse import SparseTensor

from utils.graph_utils import deduplicate_edge_index

FILE = 'dataset/ogbn_products_orig/ogbn-products.csv'


def _process():
    if os.path.isfile(FILE):
        return

    print("Processing raw text...")

    data = []
    files = ['dataset/ogbn_products/Amazon-3M.raw/trn.json', 'dataset/ogbn_products/Amazon-3M.raw/tst.json']
    for file in files:
        with open(file) as f:
            for line in f:
                data.append(json.loads(line))

    df = pd.DataFrame(data)
    df.set_index('uid', inplace=True)

    nodeidx2asin = pd.read_csv('dataset/ogbn_products/mapping/nodeidx2asin.csv.gz', compression='gzip')

    dataset = PygNodePropPredDataset(name='ogbn-products', transform=T.ToSparseTensor())
    graph = dataset[0]
    graph.n_id = np.arange(graph.num_nodes)
    graph.n_asin = nodeidx2asin.loc[graph.n_id]['asin'].values

    graph_df = df.loc[graph.n_asin]
    graph_df['nid'] = graph.n_id
    graph_df.reset_index(inplace=True)

    if not os.path.isdir('dataset/ogbn_products_orig'):
        os.mkdir('dataset/ogbn_products_orig')
    pd.DataFrame.to_csv(graph_df, FILE, index=False, columns=['uid', 'nid', 'title', 'content'])


def get_raw_text_products(current_dir, use_text=True, use_pe=True, seed=0):
    data = torch.load(os.path.join(current_dir, f'dataset/ogbn_products_sub/ogbn-products_subset.pt'))
    text = pd.read_csv(os.path.join(current_dir, f'dataset/ogbn_products_orig/ogbn-products_subset.csv'))
    text = [f'Product:{ti}; Description: {cont}\n' for ti, cont in zip(text['title'], text['content'])]

    n = data.y.shape[0]
    input_dim = data.x.shape[1]
    num_classes = data.y.max().item() + 1


    if isinstance(data.adj_t, SparseTensor):
        adj = data.adj_t.to_symmetric()
        row, col, _ = adj.coo()  # 注意是 coo() 而不是 indices()
        data.edge_index = torch.stack([row, col], dim=0).long()
    else:
        data.edge_index = data.edge_index.long()

    data.edge_index = deduplicate_edge_index(data.edge_index, num_nodes=n)


    if not use_text:
        return data, None, input_dim, num_classes
    if not use_pe:
        return data, text, input_dim, num_classes
    llmfolder_path = os.path.join(current_dir, f'dataset/ogbn_products_sub/gpt_responses')
    print(f"using gpt: {llmfolder_path}, num:{n}, node_num:{n}")

    text_llm = []
    for i in range(n):
        filename = str(i) + '.json'
        file_path = os.path.join(llmfolder_path, filename)
        with open(file_path, 'r') as file:
            json_data = json.load(file)
            content = json_data['choices'][0]['message']['content']
            content = content.replace('\n', ' ').replace('\r', ' ').replace('  ', ' ')
            text[i] = text[i] + content
            text[i] = text[i].replace('\n', ' ').replace('\r', ' ').replace('  ', ' ')
            text_llm.append(content)  # logging.info(f"{content}")
    text = np.array(text)
    logging.info(f"len:{len(text[0])}")
    logging.info(f"{text[0]}")
    return data, text, input_dim, num_classes


if __name__ == '__main__':
    data, text, input_dim, num_classes = get_raw_text_products("../", use_text=True, use_pe=True, seed=0)
    print(data)
    print(text[0])
