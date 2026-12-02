import datetime
import logging
import os
import random
import subprocess
import time
from functools import lru_cache
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime


import networkx as nx
import nltk
import numpy as np
import pandas as pd
import pytz
import scipy.sparse as sp
import seaborn as sns
import torch
import torch.distributed as dist
import yaml
from matplotlib import pyplot as plt
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity
from textblob import TextBlob
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.data import Dataset, TensorDataset, random_split
from torch_sparse import SparseTensor
from transformers import get_linear_schedule_with_warmup

from utils.dummywandb import DummyWandb
from wandb_wrapper import wandb


def setup_logging(log_dir="logs", log_filename_prefix="train_log"):
    """设置日志模块，支持同时输出到文件和控制台"""

    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # 生成带时间戳的log文件
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"{log_filename_prefix}.log"
    log_path = os.path.join(log_dir, log_filename)

    # 创建logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)  # 最低日志级别（DEBUG/INFO/WARNING/ERROR）

    # 文件Handler
    file_handler = logging.FileHandler(log_path, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    file_handler.setFormatter(file_formatter)

    # 控制台Handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(asctime)s - (levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    console_handler.setFormatter(console_formatter)

    # 把两个Handler都加到logger上
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    # 返回log文件路径，方便后面想用
    return log_path


def load_checkpoint_scheduler(model, optimizer, scaler, filename, scheduler=None):
    if not os.path.isfile(filename):
        return 0, None, float('inf')
    checkpoint = torch.load(filename)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    return checkpoint['epoch'], checkpoint.get('optimizer', None), checkpoint.get('loss', float('inf'))


def save_checkpoint_scheduler(model, optimizer, epoch, loss, filename='checkpoint.pth.tar', scheduler=None):
    state = {'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
             'loss': loss, }
    if scheduler is not None:
        state['scheduler_state_dict'] = scheduler.state_dict()
    torch.save(state, filename)


def load_checkpoint_2_dp(model, optimizer, scaler, filename='checkpoint.pth.tar'):
    """
    从指定的检查点文件中加载模型、优化器和梯度缩放器的状态。

    参数：
        model (torch.nn.Module): 要加载的模型。
        optimizer (torch.optim.Optimizer): 要加载的优化器。
        scaler (torch.cuda.amp.GradScaler): 要加载的梯度缩放器（用于混合精度训练）。
        filename (str): 检查点文件的路径。

    返回：
        epoch (int): 保存的训练轮数。
        loss (float): 保存时的损失值。
    """
    if os.path.isfile(filename):
        print(f"正在加载检查点 '{filename}'")
        checkpoint = torch.load(filename)

        # 如果模型是 DataParallel，需要 .module.load_state_dict
        if isinstance(model, torch.nn.DataParallel):
            model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint['model_state_dict'])
        print("模型状态已加载。")

        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print("优化器状态已加载。")

        # 加载梯度缩放器（如果存在）
        # if scaler is not None and 'scaler_state_dict' in checkpoint:
        #     scaler.load_state_dict(checkpoint['scaler_state_dict'])
        #     print("梯度缩放器状态已加载。")

        epoch = checkpoint.get('epoch', 0)
        loss = checkpoint.get('loss', None)
        print(f"检查点加载完成：轮数={epoch}, 损失={loss}")
        return epoch, loss
    else:
        print(f"没有找到检查点文件 '{filename}'，将从头开始训练。")
        return 0, None


def load_checkpoint_2_0(model, optimizer, scheduler, filename='checkpoint.pth.tar'):
    """
    从指定的检查点文件中加载模型、优化器和梯度缩放器的状态。

    参数：
        model (torch.nn.Module): 要加载的模型。
        optimizer (torch.optim.Optimizer): 要加载的优化器。
        filename (str): 检查点文件的路径。

    返回：
        epoch (int): 保存的训练轮数。
        loss (float): 保存时的损失值。
    """
    if os.path.isfile(filename):
        print(f"正在加载检查点 '{filename}'")
        checkpoint = torch.load(filename)

        # 加载模型状态
        model.load_state_dict(checkpoint['model_state_dict'])
        print("模型状态已加载。")

        # 加载优化器状态
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print("优化器状态已加载。")

        # # 加载梯度缩放器状态（如果存在）
        # if scaler is not None and 'scaler_state_dict' in checkpoint:
        #     scaler.load_state_dict(checkpoint['scaler_state_dict'])
        #     print("梯度缩放器状态已加载。")

        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        # 获取保存的epoch和loss
        epoch = checkpoint.get('epoch', 0)
        loss = checkpoint.get('loss', None)

        print(f"检查点加载完成：轮数={epoch}, 损失={loss}")
        return epoch, loss
    else:
        print(f"没有找到检查点文件 '{filename}'，将从头开始训练。")
        return 0, None

def load_checkpoint_2(model, optimizer, scheduler, filename='checkpoint.pth.tar'):
    """
    从指定的检查点文件中加载模型、优化器和调度器的状态。

    参数：
        model (torch.nn.Module): 要加载的模型。
        optimizer (torch.optim.Optimizer): 要加载的优化器。
        scheduler (torch.optim.lr_scheduler, optional): 学习率调度器。
        filename (str): 检查点文件的路径。

    返回：
        epoch (int): 保存的训练轮数。
        loss (float): 保存时的损失值。
    """
    if os.path.isfile(filename):
        print(f"正在加载检查点 '{filename}'")
        try:
            checkpoint = torch.load(filename, map_location='cpu')  # 推荐用 map_location
        except Exception as e:
            print(f" 加载检查点失败：{e}")
            print("将从头开始训练。")
            return 0, None

        try:
            model.load_state_dict(checkpoint['model_state_dict'])
            print("模型状态已加载。")
        except Exception as e:
            print(f" 加载模型状态失败：{e}")

        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print("优化器状态已加载。")
        except Exception as e:
            print(f" 加载优化器状态失败：{e}")

        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            try:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                print("学习率调度器状态已加载。")
            except Exception as e:
                print(f" 加载调度器状态失败：{e}")

        epoch = checkpoint.get('epoch', 0)
        loss = checkpoint.get('loss', None)

        print(f"检查点加载完成：轮数={epoch}, 损失={loss}")
        return epoch, loss
    else:
        print(f"没有找到检查点文件 '{filename}'，将从头开始训练。")
        return 0, None

def create_dataloaders(input_ids, attention_mask, labels, batch_size):
    dataset = TensorDataset(input_ids, attention_mask, labels)
    train_size = int(0.8 * len(dataset))
    val_size = int(0.1 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])
    num_workers = os.cpu_count() // 2
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    return train_dataloader, val_dataloader, test_dataloader


def assert_no_nan_or_inf(name, tensor):
    if torch.isnan(tensor).any():
        raise ValueError(f"NaN detected in {name}")
    if torch.isinf(tensor).any():
        raise ValueError(f"Inf detected in {name}")


def safe_min_max_norm(x, eps=1e-8):
    x_min = x.min().detach()
    x_max = x.max().detach()
    if (x_max - x_min) < 1e-6:
        print(" Warning: min ≈ max, input might be constant.")
    return (x - x_min) / (x_max - x_min + eps)


def check_tensor_validity(tensor, name="tensor"):
    if torch.isnan(tensor).any():
        print(f" {name} contains NaN")
    if torch.isinf(tensor).any():
        print(f" {name} contains Inf")
    if torch.all(tensor == 0):
        print(f" {name} is all zeros")
    if torch.all(tensor == 1):
        print(f" {name} is all ones")


def synonym_replacement(sentence, n):
    words = sentence.split()
    new_words = words.copy()
    random_word_list = list(set([word for word in words if wordnet.synsets(word)]))
    random.shuffle(random_word_list)
    num_replaced = 0
    for random_word in random_word_list:
        synonyms = wordnet.synsets(random_word)
        if synonyms:
            synonym = synonyms[0].lemmas()[0].name()
            new_words = [synonym if word == random_word else word for word in new_words]
            num_replaced += 1
        if num_replaced >= n:
            break
    sentence = ' '.join(new_words)
    return sentence


def random_deletion(sentence, p):
    words = sentence.split()
    if len(words) == 1:
        return sentence
    new_words = []
    for word in words:
        if random.uniform(0, 1) > p:
            new_words.append(word)
    if len(new_words) == 0:
        return words[random.randint(0, len(words) - 1)]
    return ' '.join(new_words)


class TextDataset(Dataset):
    def __init__(self, input_ids, attention_mask, labels, indices):
        self.input_ids = input_ids[indices]
        self.attention_mask = attention_mask[indices]
        self.labels = labels[indices]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.attention_mask[idx], self.labels[idx]


def sanitize_hyperparams(params):
    for key, value in params.items():
        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                params[key] = value.item()
            else:
                params[key] = value.tolist()
    return params


def find_semantically_unrelated_nodes(graph, threshold=0.2, model_name='all-MiniLM-L6-v2'):
    """
    找出图中与其邻居在 title 上无语义相关关系的节点，并输出相关信息。
    参数:
    - graph: NetworkX 图对象
    - threshold: float, 语义相似度的阈值，小于该值视为无相关关系
    - model_name: str, SentenceTransformer 模型名称，用于生成嵌入
    返回:
    - nodes_with_low_similarity: list, 所有与邻居无语义相关的节点
    """
    # 初始化嵌入模型
    model = SentenceTransformer(model_name)
    # 获取节点的 title 列表
    node_titles = [graph.nodes[node]['title'] for node in graph.nodes()]
    title_embeddings = model.encode(node_titles)
    # 为节点创建索引映射
    node_to_index = {node: idx for idx, node in enumerate(graph.nodes())}
    nodes_with_low_similarity = []
    for node in graph.nodes():
        node_idx = node_to_index[node]
        node_embedding = title_embeddings[node_idx]
        neighbors = list(graph.neighbors(node))
        if len(neighbors) < 3:
            continue
        unique = True
        sims = []
        neighbors_titles = []
        for neighbor in neighbors:
            neighbor_idx = node_to_index[neighbor]
            neighbor_embedding = title_embeddings[neighbor_idx]
            # 计算语义相似度
            similarity = cosine_similarity([node_embedding], [neighbor_embedding])[0][0]
            sims.append(similarity)
            neighbor_title = graph.nodes[neighbor]['title']
            neighbors_titles.append({"neighbor": neighbor, "neighbor_title": neighbor_title, "similarity": similarity})
            if similarity >= threshold:
                unique = False
                break  # # 输出邻居信息  # print(f" - Neighbor ID: {neighbor}, Title: {neighbor_title}, Similarity: {similarity:.2f}")
        if max(sims) <= threshold:
            unique = True
            print(f"Node ID: {node}, Title: {graph.nodes[node]['title']}\n")
            print("Neighbors:", neighbors_titles)
            time.sleep(10)
        if unique:
            nodes_with_low_similarity.append(node)
            print("This node has no semantic relationship with its neighbors.")
    print(f"Total nodes with no semantic relationship with neighbors: {len(nodes_with_low_similarity)}")
    return nodes_with_low_similarity


def collate_fn(batch):
    input_ids = torch.stack([item[0] for item in batch])
    attention_mask = torch.stack([item[1] for item in batch])
    labels = torch.tensor([item[2] for item in batch])
    return input_ids, attention_mask, labels


def format_value(value, decimal_places=4):
    return round(value, decimal_places)


def init_random_state(seed=0):
    import torch
    import random
    # import dgl
    # dgl.seed(seed)
    # dgl.random.seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.benchmark = True

# 计算准确率
def compute_accuracy(predictions, labels):
    predictions = torch.argmax(predictions, dim=1)
    predictions = predictions.view(-1)
    labels = labels.view(-1)

    correct = (predictions == labels).sum().item()
    total = labels.size(0)
    accuracy = correct / total
    return accuracy


def compute_statistics_2(data):
    """
    计算并输出网络统计量。
    """
    # 将数据转移到CPU以便处理
    data = data.cpu()

    # 转换为NetworkX图
    G = nx.Graph()
    edge_index = data.edge_index.numpy()
    G.add_edges_from(edge_index.T.tolist())

    # 节点数和边数
    num_nodes = data.num_nodes
    num_edges = G.number_of_edges()

    # 平均度
    avg_degree = sum(dict(G.degree()).values()) / num_nodes

    # 全局聚类系数
    global_clustering = nx.transitivity(G)

    # 平均局部聚类系数
    local_clustering = nx.average_clustering(G)

    # 直径
    try:
        diameter = nx.diameter(G)
    except nx.NetworkXError:
        diameter = float('inf')  # 如果图不连通，则设为无穷大

    # 节点特征维度
    input_dim = data.x.shape[1]

    # 类别数和类别分布
    labels = data.y.numpy()
    num_classes = len(np.unique(labels))
    class_counts = pd.Series(labels).value_counts().sort_index()

    # 边同质性
    same_label_edges = 0
    for u, v in G.edges():
        if labels[u] == labels[v]:
            same_label_edges += 1
    edge_homophily = same_label_edges / num_edges if num_edges > 0 else 0

    # 调整后的同质性
    label_series = pd.Series(labels)
    label_counts = label_series.value_counts().sort_index()
    p_i = label_counts / num_nodes
    expected_homophily = np.sum(p_i ** 2)
    adjusted_homophily = (edge_homophily - expected_homophily) / (1 - expected_homophily) if (
                                                                                                     1 - expected_homophily) != 0 else 0

    # 标签信息量（熵）
    entropy = -np.sum(p_i * np.log2(p_i + 1e-9))  # 加一个小值防止log2(0)
    max_entropy = np.log2(len(p_i))
    label_informativeness = entropy / max_entropy if max_entropy != 0 else 0
    label_informativeness2 = compute_mutual_info(labels, data.x)
    # 打印统计量
    print(f"节点数: {num_nodes}")
    print(f"边数: {num_edges}")
    print(f"平均度: {avg_degree:.2f}")
    print(f"全局聚类系数: {global_clustering:.2f}")
    print(f"平均局部聚类系数: {local_clustering:.2f}")
    print(f"直径: {diameter if diameter != float('inf') else '无穷大'}")
    print(f"节点特征维度: {input_dim}")
    print(f"类别数: {num_classes}")
    for idx, count in enumerate(class_counts, 1):
        print(f"类别 {idx}: {count} 个节点")
    print(f"边同质性: {edge_homophily:.2f}")
    print(f"调整后的同质性: {adjusted_homophily:.2f}")
    print(f"标签信息量 (归一化熵): {label_informativeness:.2f}")
    print(f"标签信息量 (互信息): {label_informativeness2:.2f}")


def compute_mutual_info(labels, features, n_components=10):
    """
    计算标签与节点特征之间的互信息。
    通过PCA降维后，计算每个主成分与标签的互信息，取平均值作为标签信息量。
    """
    # 降维
    from sklearn.decomposition import PCA
    from sklearn.metrics import mutual_info_score

    pca = PCA(n_components=n_components)
    features_reduced = pca.fit_transform(features)

    # 计算每个主成分与标签的互信息
    mi_scores = []
    for i in range(features_reduced.shape[1]):
        # 离散化特征以计算互信息
        feature = features_reduced[:, i]
        # 使用分位数进行离散化
        feature_bins = pd.qcut(feature, q=10, duplicates='drop').codes
        mi = mutual_info_score(labels, feature_bins)
        mi_scores.append(mi)

    # 取平均互信息作为标签信息量
    label_informativeness = np.mean(mi_scores)
    return label_informativeness


def collate_fn_trainner(batch):
    input_ids = torch.stack([item[0] for item in batch])
    attention_mask = torch.stack([item[1] for item in batch])
    labels = torch.tensor([item[2] for item in batch])
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def token_dataloader(graph, text_list, token_file, tokenizer, max_length, batch_size, input_dim, num_classes,
                     use_trainer_format=False):
    # tokens
    if os.path.exists(token_file):
        tokens = torch.load(token_file)
    else:
        if isinstance(text_list, np.ndarray):
            text_list = text_list.tolist()
        tokens = tokenizer(text_list, max_length=max_length, truncation=True, padding='max_length', return_tensors='pt')
        os.makedirs(os.path.dirname(token_file), exist_ok=True)
        torch.save(tokens, token_file)
    train_dataset = TextDataset(tokens['input_ids'], tokens['attention_mask'], graph.y, graph.train_mask)
    valid_dataset = TextDataset(tokens['input_ids'], tokens['attention_mask'], graph.y, graph.val_mask)
    test_dataset = TextDataset(tokens['input_ids'], tokens['attention_mask'], graph.y, graph.test_mask)

    if use_trainer_format:
        mycollate_fn = collate_fn_trainner
    else:
        mycollate_fn = collate_fn
    # train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=RandomSampler(train_dataset),
    #     collate_fn=mycollate_fn, pin_memory=True, num_workers=4, persistent_workers=True)
    # valid_loader = DataLoader(valid_dataset, batch_size=batch_size, sampler=RandomSampler(valid_dataset),
    #     collate_fn=mycollate_fn, pin_memory=True, num_workers=4, persistent_workers=True)
    # test_loader = DataLoader(test_dataset, batch_size=batch_size, sampler=RandomSampler(test_dataset),
    #     collate_fn=mycollate_fn, pin_memory=True, num_workers=4, persistent_workers=True)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=RandomSampler(train_dataset),
        collate_fn=mycollate_fn, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, sampler=RandomSampler(valid_dataset),
        collate_fn=mycollate_fn, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, sampler=RandomSampler(test_dataset),
        collate_fn=mycollate_fn, pin_memory=True)
    # logging.info(f"Dataloader Sizes - Train: {len(train_loader)}, Val: {len(valid_loader)}, Test: {len(test_loader)}")
    return train_loader, valid_loader, test_loader, input_dim, num_classes


def get_wholedataloader4tSNE(graph, text_list, token_file, tokenizer, max_length, batch_size, input_dim, num_classes):
    # tokens
    if os.path.exists(token_file):
        tokens = torch.load(token_file)
    else:
        if isinstance(text_list, np.ndarray):
            text_list = text_list.tolist()
        tokens = tokenizer(text_list, max_length=max_length, truncation=True, padding='max_length', return_tensors='pt')
        os.makedirs(os.path.dirname(token_file), exist_ok=True)
        torch.save(tokens, token_file)
    node_id = np.arange(graph.num_nodes)
    graph.node_id = node_id
    graph.all_mask = torch.tensor([x in graph.node_id for x in range(graph.num_nodes)])
    whole_dataset = TextDataset(tokens['input_ids'], tokens['attention_mask'], graph.y, graph.all_mask)
    whole_loader = DataLoader(whole_dataset, batch_size=batch_size, sampler=RandomSampler(whole_dataset),
        collate_fn=collate_fn, pin_memory=True)
    # logging.info(f"whole_loader:{len(whole_loader)}")
    return whole_loader, input_dim, num_classes


def compute_class_counts(labels):
    """
    计算每个类别的样本数量并打印结果。

    参数：
        labels (dict): 一个字典，键为节点ID，值为类别标签。

    返回：
        Counter: 一个Counter对象，包含每个类别及其对应的样本数量。
    """
    # 使用Counter计算每个类别的数量
    counter = Counter(labels.values())

    # 按类别排序并打印结果
    for cls in sorted(counter.keys()):
        print(f"类别 {cls}: {counter[cls]} 个节点")

    return counter


@torch.no_grad()
def test(data, model, out):
    model.eval()
    train_acc = compute_accuracy(out[data.train_mask], data.y[data.train_mask])
    val_acc = compute_accuracy(out[data.val_mask], data.y[data.val_mask])
    test_acc = compute_accuracy(out[data.test_mask], data.y[data.test_mask])
    return train_acc, val_acc, test_acc


# def initialize_wandb(args, device, seed, str=""):
#     if args.use_wandb:
#         import wandb
#         wandb.init(project="my_project", config=args)
#         os.environ["WANDB_MODE"] = "offline"  # 设置为离线模式
#         wandb.init(project=f"{args.data_name}_{str}", config={"device": device}, reinit=True)
#         wandb_run_name = wandb.run.name
#         args.wandb_run_name = wandb_run_name
#         wandb.config.update(make_json_serializable(vars(args)), allow_val_change=True)  # 在程序入口处
#     else:
#         wandb = DummyWandb()
#     return wandb


def load_model_state(statedict_path, new_statedict_path, model, device):
    if os.path.exists(new_statedict_path):
        logging.info(f"load_state_dict: {new_statedict_path}.")
        model.bert.load_state_dict(torch.load(new_statedict_path, map_location=device))
    else:
        logging.info(f"Checking for files matching: {statedict_path}")
        # files = glob.glob(statedict_path)
        # logging.info(f"Files found: {files}")
        if 'bert' in str(statedict_path) and os.path.exists(statedict_path):
            # if files:
            #     statedict_path = files[0]
            logging.info(f"Using statedict_path: {statedict_path}.")
            new_state_dict = correct_ddpbert_statedict_forload(statedict_path, device)
            torch.save(new_state_dict, new_statedict_path)
            logging.info(f"load_state_dict: {new_statedict_path}.")
            model.bert.load_state_dict(torch.load(new_statedict_path, map_location=device))
        else:
            logging.info(f"No pretrained model found at {statedict_path}.")
            return False
    return True


def step_scheduler(scheduler_state, valid_loss=None):
    """
    每个 epoch 或 step 结束时调用，根据当前策略更新 scheduler。
    """
    current = scheduler_state["current"]
    strategy = scheduler_state["strategy"]

    if current == "linear":
        scheduler_state["linear"].step()
        scheduler_state["step_count"] += 1

        if strategy == "composite" and scheduler_state["step_count"] >= scheduler_state["warmup_steps"]:
            scheduler_state["current"] = "plateau"
            print(">>> [Scheduler] Switched to ReduceLROnPlateau.")

    elif current == "plateau":
        if valid_loss is None:
            raise ValueError("valid_loss must be provided for ReduceLROnPlateau.")
        scheduler_state["plateau"].step(valid_loss)

    else:
        raise ValueError(f"Unknown current scheduler: {current}")


def create_scheduler_controller(optimizer, train_loader, num_epochs, warmup_ratio=0.1, strategy="composite",
                                # "linear", "plateau", "composite"
                                mode="min", plateau_patience=5):
    """
    创建学习率调度器控制器（不嵌套 step 函数）
    返回 scheduler 状态 dict，需要与 step_scheduler() 配合使用
    """

    total_steps = len(train_loader) * num_epochs
    warmup_steps = int(total_steps * warmup_ratio)

    scheduler_state = {"strategy": strategy, "current": None, "step_count": 0, "warmup_steps": warmup_steps,
                       "linear": None, "plateau": None, }

    if strategy in ["linear", "composite"]:
        scheduler_state["linear"] = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps,
            num_training_steps=total_steps)
        scheduler_state["current"] = "linear"

    if strategy in ["plateau", "composite"]:
        scheduler_state["plateau"] = ReduceLROnPlateau(optimizer, mode=mode, factor=0.5, patience=plateau_patience,
            verbose=True)
        if strategy == "plateau":
            scheduler_state["current"] = "plateau"

    return scheduler_state


def find_available_port(start_port=12356, max_attempts=100):
    import socket
    for port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(('localhost', port)) != 0:
                return port
    raise RuntimeError("No available ports found in the specified range.")


def setup2(rank, world_size):
    import platform
    if not dist.is_initialized():
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = str(find_available_port())
        backend = "nccl" if platform.system() != 'Windows' else "gloo"
        dist.init_process_group(backend, rank=rank, world_size=world_size)


def auto_select_gpus(num_gpus=2, max_used_mem=1000):
    """
    自动选择空闲 GPU 并设置 CUDA_VISIBLE_DEVICES。

    参数：
        num_gpus (int): 需要用几张卡（比如2表示用前2张最空的）
        max_used_mem (int): 最大允许已用显存 (单位MB)，默认1000MB以下视为空闲卡
    """
    try:
        # 查询每张卡的显存使用情况（单位MiB）
        result = subprocess.check_output("nvidia-smi --query-gpu=memory.used --format=csv,nounits,noheader", shell=True)
        mem_list = [int(x) for x in result.decode("utf-8").strip().split('\n')]
        # print("当前显存使用：", mem_list)

        # 找出显存使用小于 max_used_mem 的卡
        available = sorted([(i, mem) for i, mem in enumerate(mem_list)], key=lambda x: x[1])
        selected = [str(i) for i, mem in available[:num_gpus]]

        if len(selected) < num_gpus:
            print(f" 只有 {len(selected)} 张卡符合条件，要求 {num_gpus} 张卡。")

        # 设置环境变量
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(selected)
        print(f"自动选择GPU: {os.environ['CUDA_VISIBLE_DEVICES']} (used memory < {max_used_mem} MB)")

    except Exception as e:
        print(f" 自动选择GPU失败，错误信息: {e}")
        print("请手动设置 CUDA_VISIBLE_DEVICES")


# 假设 `data` 是 PyG 的图数据
def save_to_gephi_format(G, text=None, label=None, filename="graph.gexf"):
    import networkx as nx
    for node, data in G.nodes(data=True):
        for key, value in data.items():
            if not isinstance(value, (str, int, float, bool)):  # 检查是否为标量
                print(f"Node {node} has non-scalar attribute {key}: {value}")

    # 保存为 GEXF 格式
    nx.write_gexf(G, filename)
    print(f"Graph saved to {filename} for Gephi.")


def draw_distance(dist_matrix):
    # 将距离矩阵转换为numpy数组
    dist_matrix_np = dist_matrix.numpy()

    # 绘制热图
    plt.figure(figsize=(8, 6))
    sns.heatmap(dist_matrix_np, annot=True, cmap='viridis')
    plt.title('Tensor距离矩阵热图')
    plt.xlabel('Tensor索引')
    plt.ylabel('Tensor索引')

    # 保存图片
    plt.savefig('distance_matrix_heatmap.png', dpi=300)
    plt.show()


def draw(graph):
    from torch_geometric.utils import to_networkx
    import networkx as nx
    import matplotlib.pyplot as plt
    nids = graph.n_id
    graph = to_networkx(graph)
    for i, nid in enumerate(nids):
        graph.nodes[i]['txt'] = str(nid.item())
    node_labels = nx.get_node_attributes(graph, 'txt')
    # print(node_labels)
    # {0: '14', 1: '32', 2: '33', 3: '18', 4: '30', 5: '28', 6: '20'}
    nx.draw_networkx(graph, labels=node_labels, node_color='#00BFFF')
    plt.axis("off")
    plt.show()


def setup(rank, world_size):
    import platform
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12345'
    backend = "nccl" if platform.system() != 'Windows' else "gloo"
    logging.info(f"Initializing process group: rank={rank}, world_size={world_size}, backend={backend}")
    dist.init_process_group(backend, rank=rank, world_size=world_size)
    logging.info(f"Process group initialized: rank={rank}")


# 定义Warmup调度器函数

# def get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, last_epoch=-1):
#     def lr_lambda(current_step):
#         if current_step < num_warmup_steps:
#             return float(current_step) / float(max(1, num_warmup_steps))
#         return max(
#             0.0, float(num_training_steps - current_step) / float(max(1, num_training_steps - num_warmup_steps))
#         )
#     return LambdaLR(optimizer, lr_lambda, last_epoch)


def vote_predictions(all_graph_outputs, all_text_logits, fuse_outputs, input_type='logits'):
    """
    对三个模型的输出进行投票，按照指定规则返回最终的预测类别。
    当存在唯一众数时，选择该众数；否则，选择置信度最高的模型的预测类别。
    """

    # 根据输入类型转换为概率分布
    if input_type == 'logits':
        probs1 = torch.softmax(all_graph_outputs, dim=1)
        probs2 = torch.softmax(all_text_logits, dim=1)
        probs3 = torch.softmax(fuse_outputs, dim=1)
    elif input_type == 'probs':
        probs1 = all_graph_outputs
        probs2 = all_text_logits
        probs3 = fuse_outputs
    elif input_type == 'log_probs':
        probs1 = torch.exp(all_graph_outputs)
        probs2 = torch.exp(all_text_logits)
        probs3 = torch.exp(fuse_outputs)
    else:
        raise ValueError("Invalid input_type. Expected 'logits', 'probs', or 'log_probs'.")

    # 获取每个模型的预测类别和置信度
    pred1, conf1 = probs1.max(dim=1)  # GCN
    pred2, conf2 = probs2.max(dim=1)  # BERT
    pred3, conf3 = probs3.max(dim=1)  # FUSE

    # 堆叠预测类别
    preds = torch.stack([pred1, pred2, pred3], dim=1)  # shape: (n_samples, 3)

    # 堆叠置信度
    confs = torch.stack([conf1, conf2, conf3], dim=1)  # shape: (n_samples, 3)

    # 初始化最终预测为众数
    final_preds = torch.zeros(preds.size(0), dtype=torch.long, device=preds.device)

    for i in range(preds.size(0)):
        unique_classes, counts = preds[i].unique(return_counts=True)
        if counts.max() > 1:
            # 存在唯一众数
            modes = unique_classes[counts == counts.max()]
            if modes.size(0) == 1:
                final_preds[i] = modes.item()
            else:
                # 多个众数，选择置信度最高的模型的预测
                # 找到这些众数在三个模型中的置信度
                mode_confidences = {}
                for cls in modes.tolist():
                    # 找到该类别在三个模型中的最大置信度
                    cls_confs = []
                    for j in range(3):
                        if preds[i, j].item() == cls:
                            cls_confs.append(confs[i, j].item())
                    mode_confidences[cls] = max(cls_confs) if cls_confs else 0.0
                # 选择置信度最高的类别
                best_class = max(mode_confidences.items(), key=lambda x: x[1])[0]
                final_preds[i] = best_class
        else:
            # 没有众数，选择置信度最高的模型的预测类别
            best_conf, best_idx = confs[i].max(dim=0)
            final_preds[i] = preds[i, best_idx].item()

    return final_preds


def preprocess_text(text):
    text = text.lower()  # 统一大小写
    # text = text.translate(str.maketrans('', '', string.punctuation))  # 去除标点符号
    text = str(TextBlob(text).correct())  # 拼写纠正
    text = " ".join([word for word in text.split() if word.lower() not in ENGLISH_STOP_WORDS])  # 去除停用词
    lemmatizer = WordNetLemmatizer()
    text = " ".join([lemmatizer.lemmatize(word) for word in text.split()])  # 词形还原
    return text
import spacy
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

@lru_cache(maxsize=1)
def get_spacy_pipeline():
    return spacy.load("en_core_web_trf")

def preprocess_texts_spacy(text_list):
    processed = []
    docs = get_spacy_pipeline().pipe(text_list, batch_size=32)
    for doc in docs:
        tokens = [
            token.lemma_.lower()
            for token in doc
            if not token.is_stop and not token.is_punct and not token.like_num
        ]
        processed.append(" ".join(tokens))
    return processed

def preprocess_texts_spacy_full(text_list):
    processed = []
    docs = get_spacy_pipeline().pipe(text_list, batch_size=512)
    for doc in docs:
        tokens = [
            token.lemma_.lower()
            for token in doc
            if not token.is_stop and not token.is_punct and not token.like_num
        ]
        processed.append(" ".join(tokens))
    return processed

def save_to_csv(texts, file_path="processed_texts.csv"):
    df = pd.DataFrame({"processed_text": texts})
    df.to_csv(file_path, index=False, encoding="utf-8")
def read_results(file_path):
    with open(file_path, 'r') as file:
        lines = file.readlines()
    return lines


# 读取文件并进行预处理
def read_and_preprocess_results(file_path):
    logging.info(f"read and preprocess LLM results {file_path}")
    with open(file_path, 'r') as file:
        lines = file.readlines()
    preprocessed_lines = [preprocess_text(line) for line in lines]
    logging.info(f"return LLM results {file_path}")

    return preprocessed_lines


def cleanup():

    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    wandb.run.log_code('.')
    wandb.finish()
    if dist.is_initialized():
        dist.destroy_process_group()

def get_class_count(data_name):
    # Creating the dictionary with the provided dataset and class information
    dataset_class_dict = {"Arxiv": 40, "arxiv": 40, "ogbn_arxiv": 40, "ogbn-arxiv-TA": 40, "arxiv_2023": 40, "actor": 5,
                          "wisconsin": 5, "cornell": 5, "texas": 5, "Books-Children": 24, "Books-History": 12,
                          "Ele-Computers": 10, "Ele-Photo": 12, "Sports-Fitness": 13, "amazon_ratings": 5, "cora": 7,
                          "pubmed": 3, "ogbn-products": 47, "ogbn_products": 47, "tape-arxiv23": 40, "CitationV8": None,
                          "GoodReads": None}
    return dataset_class_dict.get(data_name.lower())


# 构建非停用词的所有词库
def build_candidate_all_word_pool(texts, source="localgraph"):
    from nltk.corpus import stopwords, brown
    stop_words = set(stopwords.words("english"))
    if source == "localgraph":
        # 使用图中的词汇
        all_words = []
        for text in texts:
            all_words.extend([word.lower() for word in nltk.word_tokenize(text) if
                              word.isalpha() and word.lower() not in stop_words])
        return all_words

    elif source == "brown":
        # 使用brown词库，categories=['adventure', 'belles_lettres', 'editorial', 'fiction', 'government', 'hobbies', 'humor', 'learned', 'lore', 'mystery', 'news', 'religion', 'reviews', 'romance', 'science_fiction']
        all_words = brown.words()  # brown.words(categories="")
        filtered_words = [word.lower() for word in all_words if word.lower() not in stop_words and word.isalpha()]
        return filtered_words

    else:
        print(f"无候选词")
        return [""]


# 添加词
def perturb_add_words(text, candidate_words, add_word_num=1):
    words = text.split()
    for _ in range(add_word_num):
        insert_position = random.randint(0, len(words))  # 随机插入位置
        insert_word = random.choice(candidate_words)  # 随机选一个词
        words.insert(insert_position, insert_word)
    return " ".join(words)


# 扰动函数
def perturb_text(texts, candidate_words, node_p, perturb_word_p):
    if node_p == 0 or perturb_word_p == 0:
        return texts
    node_num = len(texts)  # 节点数量
    perturb_node_num = int(node_num * node_p)  # 扰动节点数量
    samples = list(range(0, node_num))
    selected_samples = random.sample(samples, perturb_node_num)  # 随机抽样指定数量的节点
    # print(f"node_num:{node_num}, perturb_node_num:{perturb_node_num}, selected_samples:{selected_samples}")

    perturbed_texts = texts.copy()
    for i in selected_samples:
        text = texts[i]
        word_num = len(text.split())
        perturb_word_num = int(perturb_word_p * word_num)
        # print(f"word_num:{word_num}, perturb_word_num: {perturb_word_num}\n")
        if perturb_word_num < 0:
            # 随机删除词
            perturb_word_num = - perturb_word_num
            words = text.split()
            for _ in range(perturb_word_num):
                if words:
                    words.pop(random.randint(0, len(words) - 1))
            tmpt = " ".join(words)
        else:
            # 随机添加词
            tmpt = perturb_add_words(text, candidate_words, add_word_num=perturb_word_num)
        # print(f"原始文本：{text}\n扰动后的：{tmpt}\n")
        perturbed_texts[i] = tmpt
    return perturbed_texts


# Add words to text
def perturb_add_words_fast(words, candidate_words, add_word_num=1):
    insert_positions = torch.randint(0, len(words) + 1, (add_word_num,),
        device='cuda')  # Random positions for insertion
    insert_words = random.choices(candidate_words, k=add_word_num)  # Random words to insert
    for pos, word in zip(insert_positions.cpu().numpy(), insert_words):  # Move to CPU for insertion
        words.insert(pos, word)  # Insert words at selected positions
    return words


# Parallel helper function to perturb a single text
def perturb_single_text(text, candidate_words, perturb_word_p):
    words = text.split()
    word_num = len(words)
    perturb_word_num = int(perturb_word_p * word_num)

    if perturb_word_num < 0:
        # Remove words
        perturb_word_num = -perturb_word_num
        for _ in range(perturb_word_num):
            if words:
                words.pop(random.randint(0, len(words) - 1))
    else:
        # Add words
        words = perturb_add_words_fast(words, candidate_words, add_word_num=perturb_word_num)
    return " ".join(words)


# Perturb text based on node and word perturbation probabilities
def perturb_text_fast(texts, candidate_words, node_p, perturb_word_p):
    if node_p == 0 or perturb_word_p == 0:
        return texts

    node_num = len(texts)
    perturb_node_num = int(node_num * node_p)

    # Ensure unique selection of nodes using torch.randperm
    selected_samples = torch.randperm(node_num)[:perturb_node_num].cpu().numpy()  # Random unique node indices

    perturbed_texts = texts.copy()

    # Parallelizing perturbation using ThreadPoolExecutor
    with ThreadPoolExecutor() as executor:
        perturbed_texts = list(executor.map(
            lambda i: perturb_single_text(texts[i], candidate_words, perturb_word_p) if i in selected_samples else
            texts[i], range(node_num)))

    return perturbed_texts

def perturb_text_topk_by_degree(texts, edge_index, candidate_words, node_p, perturb_word_p):
    """
    只对度数最大的前 node_p 百分比的节点进行文本扰动
    """
    if node_p == 0 or perturb_word_p == 0:
        return texts

    node_num = len(texts)
    perturb_node_num = int(node_num * node_p)

    degrees = torch.bincount(edge_index[0], minlength=node_num).cpu().numpy()
    topk_nodes = np.argsort(-degrees)[:perturb_node_num]  # 降序排序取前k
    perturbed_texts = texts.copy()
    with ThreadPoolExecutor() as executor:
        perturbed_texts = list(executor.map(
            lambda i: perturb_single_text(texts[i], candidate_words, perturb_word_p) if i in topk_nodes else texts[i],
            range(node_num)
        ))

    return perturbed_texts

def val_overlap(train_id, val_id, test_id):
    # 假设 train_id, val_id, test_id 已经定义并包含相关的节点索引
    train_id = set(train_id.tolist())
    val_id = set(val_id.tolist())
    test_id = set(test_id.tolist())

    # 找到重叠的节点索引
    overlap_train_val = train_id & val_id
    overlap_train_test = train_id & test_id
    overlap_val_test = val_id & test_id

    # 打印重叠的结果
    # logging.info(f"Overlap between train and val:{overlap_train_val}")
    # logging.info(f"Overlap between train and test: {overlap_train_test}")
    # logging.info(f"Overlap between val and test:{overlap_val_test}")

    # 检查是否有任何重叠
    if overlap_train_val or overlap_train_test or overlap_val_test:
        logging.info("There are overlaps between the masks.")
        return True
    else:
        # logging.info("There are no overlaps between the masks.")
        return False


def correct_ddpbert_statedict_forload(file_path, device):
    # Load the state dictionary
    state_dict = torch.load(file_path, map_location=device)
    # Remove `module.` prefix from the keys
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k  # remove 'module.' prefix
        new_state_dict[name] = v
    return new_state_dict
def build_optimizer(args, model):
    # 区分
    bert_params = []
    gnn_params = []
    other_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("bert."):
            bert_params.append(param)
        elif name.startswith("gnn."):
            gnn_params.append(param)
        else:
            other_params.append(param)

    # 分组设置
    optimizer = torch.optim.Adam([
        {'params': bert_params, 'lr': args.bert_lr, 'weight_decay': args.weight_decay},
        {'params': gnn_params, 'lr': args.gnn_lr, 'weight_decay': args.weight_decay},
        {'params': other_params, 'lr': args.gnn_lr, 'weight_decay': args.weight_decay}
    ])
    check_optimizer_params(model, optimizer)
    return optimizer

def check_optimizer_params(model, optimizer):
    # 获取优化器中所有参数的集合
    optimizer_params = set()
    for group in optimizer.param_groups:
        for p in group['params']:
            optimizer_params.add(p)

    # 检查模型中的每个参数是否在优化器中
    for name, param in model.named_parameters():
        if param.requires_grad:
            if param not in optimizer_params:
                print(f"参数 {name} 未被包含在优化器中！")

def log_final_results(test_accs, test_f1s, test_rocaucs):
    test_accs = torch.tensor(test_accs)
    test_f1s = torch.tensor(test_f1s)
    test_rocaucs = torch.tensor(test_rocaucs)
    test_acc_mean = test_accs.mean()
    logging.info(f'Final Test: {test_accs.mean():.4f} ± {test_accs.std():.4f}')
    if wandb.run:
        wandb.log({"Final_Test_Accuracy_Mean": test_acc_mean, "Final_Test_Accuracy_STD": test_accs.std(),
                   "Final_Test_Accuracy_MAX": test_accs.max(), "Final_Test_F1_Mean": test_f1s.mean(),
                   "Final_Test_F1_STD": test_f1s.std(), "Final_Test_F1_MAX": test_f1s.max(),
                   "Final_Test_ROCAUC_Mean": test_rocaucs.mean(), "Final_Test_ROCAUC_STD": test_rocaucs.std(),
                   "Final_Test_ROCAUC_MAX": test_rocaucs.max()})
        wandb.run.log_code('.')
        wandb.finish()
    return test_acc_mean


def index_to_mask(index, size):
    mask = torch.zeros(size, dtype=torch.bool)
    mask[index] = 1
    return mask


def edges_to_ay_softdj_matrix(edges, num_nodes):
    adj = sp.coo_matrix((torch.ones(edges.shape[1]), (edges[0].cpu(), edges[1].cpu())), shape=(num_nodes, num_nodes))
    # adj = sp.coo_matrix((torch.ones(edges.shape[1]), (edges[0], edges[1])), shape=(num_nodes, num_nodes))
    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    return torch.tensor(adj.toarray(), dtype=torch.float)


def random_splits(label, num_classes, percls_trn, val_lb, seed=42):
    num_nodes = label.shape[0]
    index = [i for i in range(num_nodes)]
    train_idx = []
    rnd_state = np.random.RandomState(seed)
    for c in range(num_classes):
        class_idx = np.where(label.cpu() == c)[0]
        if len(class_idx) < percls_trn:
            train_idx.extend(class_idx)
        else:
            train_idx.extend(rnd_state.choice(class_idx, percls_trn, replace=False))
    rest_index = [i for i in index if i not in train_idx]
    val_idx = rnd_state.choice(rest_index, val_lb, replace=False)
    test_idx = [i for i in rest_index if i not in val_idx]

    train_mask = index_to_mask(train_idx, size=num_nodes)
    val_mask = index_to_mask(val_idx, size=num_nodes)
    test_mask = index_to_mask(test_idx, size=num_nodes)
    return train_mask, val_mask, test_mask


# 生成三元组

def compute_high_low_signals_adj(features, adj):
    D_inv_sqrt = torch.diag(torch.pow(adj.sum(1), -0.5))
    L = torch.eye(adj.size(0)).to(adj.device) - D_inv_sqrt @ adj @ D_inv_sqrt

    # zheli少了一部
    high_freq = torch.spmm(L, features)
    low_freq = features - high_freq
    return low_freq, high_freq


def compute_high_low_signals(features, edges, num_nodes):
    # Calculate degrees
    degrees = torch.zeros(num_nodes, device=features.device)
    for i in range(edges.size(1)):
        u, v = edges[:, i]
        degrees[u] += 1
        degrees[v] += 1

    # Calculate D^-0.5
    D_inv_sqrt = torch.pow(degrees, -0.5)
    D_inv_sqrt[torch.isinf(D_inv_sqrt)] = 0  # Handle isolated nodes

    # Initialize high frequency signal
    high_freq = torch.zeros_like(features)

    # Compute high frequency signals
    for i in range(edges.size(1)):
        u, v = edges[:, i]
        high_freq[u] += (features[u] - features[v]) * D_inv_sqrt[u] * D_inv_sqrt[v]
        high_freq[v] += (features[v] - features[u]) * D_inv_sqrt[u] * D_inv_sqrt[v]

    # Compute low frequency signals
    low_freq = features - high_freq

    return low_freq, high_freq


# 定义roll操作的函数
def roll_hidden_states_and_attentions(hidden_states, shift):
    rolled_hidden_states = [layer.roll(shifts=shift, dims=0) for layer in hidden_states]
    return rolled_hidden_states


# * ============================= Time Related =============================
def time2str(t):
    if t > 86400:
        return '{:.2f}day'.format(t / 86400)
    if t > 3600:
        return '{:.2f}h'.format(t / 3600)
    elif t > 60:
        return '{:.2f}min'.format(t / 60)
    else:
        return '{:.2f}s'.format(t)


def get_cur_time(timezone='Asia/Shanghai', t_format='%m-%d %H:%M:%S'):
    return datetime.fromtimestamp(int(time.time()), pytz.timezone(timezone)).strftime(t_format)


def time_logger(func):
    def wrapper(*args, **kw):
        start_time = time.time()
        print(f'Start running {func.__name__} at {get_cur_time()}')
        ret = func(*args, **kw)


        print(
            f'Finished running {func.__name__} at {get_cur_time()}, running time = {time2str(time.time() - start_time)}.')
        return ret

    return wrapper


def cs(data, y_soft):  # 用到gcn后面很差
    # num_nodes 是节点的数量
    #
    # edge_index_sym = to_undirected(data.edge_index).to(data.y.device)

    edge_index_sym = data.edge_index.to(data.y.device)
    if data.edge_weight is None:
        edge_weight = torch.ones(edge_index_sym.shape[1]).to(data.y.device)
    else:
        edge_weight = data.edge_weight.to(data.y.device)
    num_nodes = edge_index_sym.max().item() + 1
    # adj = torch.sparse_coo_tensor(indices=edge_index_sym, values=edge_weight, size=(num_nodes, num_nodes))
    # adj_t = adj.transpose(0, 1)
    adj = SparseTensor(row=edge_index_sym[0], col=edge_index_sym[1], value=edge_weight,
        sparse_sizes=(num_nodes, num_nodes)).to(data.y.device)
    adj_t = adj.t()

    deg = adj_t.sum(dim=1).to(torch.float)
    deg_inv_sqrt = deg.pow_(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
    DAD = deg_inv_sqrt.view(-1, 1) * adj_t * deg_inv_sqrt.view(1, -1)
    DA = deg_inv_sqrt.view(-1, 1) * deg_inv_sqrt.view(-1, 1) * adj_t

    from torch_geometric.nn import CorrectAndSmooth

    post = CorrectAndSmooth(num_correction_layers=1, correction_alpha=1.0, num_smoothing_layers=1,
        smoothing_alpha=0.8, )
    print('Correct and smooth...')

    y_soft = post.correct(y_soft=y_soft, y_true=data.y[data.train_mask], mask=data.train_mask, edge_index=DAD)
    y_soft = post.smooth(y_soft=y_soft, y_true=data.y[data.train_mask], mask=data.train_mask, edge_index=DA)
    print('Done!')

    return y_soft


def use_best_hyperparams(args, dataset_name):
    best_params_file_path = os.path.join(os.path.dirname(__file__), "..", "best_hyperparams.yml")
    with open(best_params_file_path, "r") as file:
        hyperparams = yaml.safe_load(file)

    for name, value in hyperparams[dataset_name].items():
        if hasattr(args, name):
            setattr(args, name, value)
        else:
            raise ValueError(f"Trying to set non existing parameter: {name}")

    return args


def get_available_accelerator():
    if torch.cuda.is_available():
        return "gpu"
    # Keep the following commented out as some of the operations
    # we use are currently not supported by mps
    # elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
    #     return "mps"
    else:
        return "cpu"


def load_checkpoint(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))

    if isinstance(checkpoint, dict):
        # 检查是否包含 'model_state_dict' 或 'state_dict'
        if 'model_state_dict' in checkpoint or 'state_dict' in checkpoint:
            return 'state_dict', checkpoint
        else:
            # 进一步检查是否是完整模型或直接的 state_dict
            # 这里假设如果键的名称与模型的 state_dict 匹配，则为 state_dict
            # 您可以根据实际情况调整条件
            sample_keys = ['conv1.bias', 'conv1.lin.weight', 'conv2.bias', 'conv2.lin.weight']
            if all(key in checkpoint for key in sample_keys):
                return 'direct_state_dict', checkpoint
            else:
                return 'dict', checkpoint
    else:
        # 假设是整个模型
        return 'model', checkpoint


def load_model(checkpoint_path, model):
    checkpoint_type, checkpoint = load_checkpoint(checkpoint_path)
    logging.info(f"Checkpoint type: {checkpoint_type}, keys: {checkpoint.keys()}.")

    if checkpoint_type == 'state_dict':
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            logging.info("成功加载 'model_state_dict' 模型。")
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
            logging.info("成功加载 'state_dict' 模型。")
        else:
            raise KeyError("检查点中不包含 'model_state_dict' 或 'state_dict'.")
        return model

    elif checkpoint_type == 'direct_state_dict':
        # 直接加载 state_dict
        try:
            model.load_state_dict(checkpoint)
            logging.info("成功直接加载 state_dict 模型。")
            return model
        except Exception as e:
            raise ValueError("无法加载直接的 state_dict。") from e

    elif checkpoint_type == 'model':
        # 加载整个模型
        try:
            loaded_model = torch.load(checkpoint_path, map_location=torch.device('cpu'))
            logging.info("成功加载整个模型。")
            return loaded_model
        except Exception as e:
            raise ValueError("无法加载整个模型。") from e

    elif checkpoint_type == 'dict':
        # 处理其他类型的字典
        # 这里假设如果包含 'model' 键，则加载整个模型
        if 'model' in checkpoint:
            model = checkpoint['model']
            logging.info("成功从字典中加载整个模型。")
            return model
        else:
            # 尝试将整个字典作为 state_dict 加载
            try:
                model.load_state_dict(checkpoint)
                logging.info("成功从字典中直接加载 state_dict 模型。")
                return model
            except Exception as e:
                raise ValueError("字典中不包含模型信息，也不是有效的 state_dict。") from e
    else:
        raise ValueError("未知的检查点类型。")


# 定义 Min-Max 归一化函数
def min_max_normalize(tensor, feature_range=(-1, 1)):
    min_val = tensor.min(dim=0, keepdim=True)[0]
    max_val = tensor.max(dim=0, keepdim=True)[0]
    tensor = (tensor - min_val) / (max_val - min_val)  # 归一化到 [0, 1]

    scale = feature_range[1] - feature_range[0]
    return tensor * scale + feature_range[0]  # 再映射到 [feature_range[0], feature_range[1]]


def if_used_softmax(logits):
    # 假设 text_logits 的形状为 [batch_size, num_classes]
    probs = torch.exp(logits)
    sums = probs.sum(dim=-1)  # 计算每个样本中所有类别概率的和

    # 如果每个样本的和都接近1，则可能已经应用了 log_softmax
    if torch.allclose(sums, torch.ones_like(sums), atol=1e-5):
        print("输出看起来是经过 log_softmax 处理后的结果")
    else:
        print("输出看起来是原始 logits，没有经过 log_softmax")
def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        import argparse
        raise argparse.ArgumentTypeError("Boolean value expected.")
