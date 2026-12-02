import json
import logging
import os
import pandas as pd
import numpy as np
import torch

from utils.util import token_dataloader


def get_raw_text_arxiv_2023(current_dir, use_text=True, use_pe=True, seed=0):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    np.random.seed(seed)  # Numpy module.
    data = torch.load(os.path.join(current_dir,'dataset/arxiv_2023/graph.pt'))
    # split data
    data.num_nodes = len(data.y)
    n = data.y.shape[0]
    input_dim = data.x.shape[1]
    num_classes = data.y.max().item() + 1
    num_nodes = data.num_nodes
    node_id = np.arange(num_nodes)
    np.random.shuffle(node_id)
    data.train_id = np.sort(node_id[:int(num_nodes * 0.6)])
    data.val_id = np.sort(node_id[int(num_nodes * 0.6):int(num_nodes * 0.8)])
    data.test_id = np.sort(node_id[int(num_nodes * 0.8):])
    data.train_mask = torch.tensor([x in data.train_id for x in range(num_nodes)])
    data.val_mask = torch.tensor([x in data.val_id for x in range(num_nodes)])
    data.test_mask = torch.tensor([x in data.test_id for x in range(num_nodes)])
    # data.edge_index = data.adj_t.to_symmetric()

    if not use_text:
        return data, None,input_dim,num_classes
    # Load the text data corresponding to the node IDs used in the graph
    df = pd.read_csv(os.path.join(current_dir, 'dataset/arxiv_2023_orig/paper_info.csv'))
    df = df.iloc[node_id]  # Reorder and select rows based on node_id
    text = [f"Title: {row['title']}\nAbstract: {row['abstract']}" for index, row in df.iterrows()]
    if not use_pe:
        return data, text,input_dim,num_classes
    # data, text = get_raw_text_arxiv_2023(current_path, use_text=True, seed=0)
    llmfolder_path = 'dataset/arxiv_2023/llm_response'
    # print(f"using gpt: {llmfolder_path}")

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

            text_llm.append(content)
        # logging.info(f"{content}")
    text = np.array(text)
    return data, text,input_dim,num_classes

def get_dataloader_arxiv_2023(device, token_file, seed, data_name, current_dir, tokenizer, max_length, batch_size, use_text=True,use_pe=True):
    graph,text_list,input_dim,num_classes=get_raw_text_arxiv_2023(current_dir, use_text=use_text, use_pe=use_pe, seed=seed)
    train_dataloader, val_dataloader, test_dataloader, input_dim, num_classes = token_dataloader(graph, text_list, token_file, tokenizer, max_length, batch_size, input_dim, num_classes)
    return train_dataloader, val_dataloader, test_dataloader, input_dim, num_classes
# data, text = get_raw_text_arxiv_2023(use_text=True, seed=0)
# print(f"data:{data.shape()},text:{text.shape()}")

if __name__ == "__main__":
    device = torch.device(f'cuda:2')
    data_name = "arxiv_2023"
    current_path = "/home/jupyter-renyating1/tags"
    bert_version ="/home/jupyter-renyating1/tags/distillbert"
    max_length = 512
    batch_size = 64


    # np.savetxt(text, text, delimiter=",", fmt='%s')
