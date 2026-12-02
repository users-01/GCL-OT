import logging
import os.path
from time import sleep

import networkx as nx
import numpy as np
import re

import torch
from gensim.models import KeyedVectors
from collections import defaultdict, Counter
from sklearn.metrics import homogeneity_score, adjusted_mutual_info_score
import math
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import KFold

from torch_geometric.utils import from_networkx, coalesce, to_undirected
from torch_geometric.data import Data

from utils.util import val_overlap, draw, save_to_gephi_format, find_semantically_unrelated_nodes


def parse_data(filename):
    products = {}
    with open(filename, 'r', encoding='utf-8') as f:
        product = None
        origin_text_lines = []  # 用于收集每个产品的文本内容
        for line in f:
            line = line.strip()
            if line.startswith("Id:"):
                # 在遇到新的产品时，保存上一个产品
                if product:
                    product['origin_text'] = "\n".join(origin_text_lines)
                    products[product['ASIN']] = product
                #重置
                product = {'categories': [], 'reviews': [], 'similar': [], 'group': '', 'avg_rating': 0.0}
                origin_text_lines = []  # 重置origin_text_lines
            elif line.startswith("ASIN:"):
                product['ASIN'] = line.split("ASIN:")[1].strip()
                origin_text_lines.append(line)  # 记录这一行文本
            elif line.startswith("title:"):
                product['title'] = line.split("title:")[1].strip()
                origin_text_lines.append(line)  # 记录这一行文本
            elif line.startswith("group:"):
                product['group'] = line.split("group:")[1].strip()
                origin_text_lines.append(line)  # 记录这一行文本
            elif line.startswith("salesrank:"):
                try:
                    product['salesrank'] = int(line.split("salesrank:")[1].strip())
                except ValueError:
                    product['salesrank'] = 0
                origin_text_lines.append(line)  # 记录这一行文本
            elif line.startswith("similar:"):
                parts = line.split()
                count = int(parts[1])
                product['similar'] = parts[2:]
                origin_text_lines.append(line)  # 记录这一行文本
            elif line.startswith("categories:"):
                num_categories = int(line.split("categories:")[1].strip())
                categories = []
                for _ in range(num_categories):
                    try:
                        category_line = next(f).strip()
                        categories.append(category_line)
                        origin_text_lines.append(category_line)  # 记录这一行文本
                    except StopIteration:
                        break
                product['categories'] = categories
            elif line.startswith("reviews:"):
                review_info = line.split()
                if len(review_info) >= 8:
                    try:
                        product['total_reviews'] = int(review_info[2])
                        product['downloaded_reviews'] = int(review_info[4])
                        product['avg_rating'] = float(review_info[7])
                        line_without_avg_rating = " ".join(review_info[:6])  # 不包括avg_rating
                        origin_text_lines.append(line_without_avg_rating)  # 记录去掉avg_rating后的内容
                    except ValueError:
                        product['total_reviews'] = 0
                        product['downloaded_reviews'] = 0
                        product['avg_rating'] = 0.0
                        origin_text_lines.append(line)  # 记录原始内容
            elif re.match(r'\d{4}-\d{1,2}-\d{1,2}', line):
                # 这是评论行，可以根据需要提取更多信息
                origin_text_lines.append(line)  # 记录评论行的文本
                # pass
        # 添加最后一个产品
        if product:
            product['origin_text'] = "\n".join(origin_text_lines)
            products[product['ASIN']] = product
    return products

def filter_products(products, allowed_groups):
    filtered_products = {}
    for asin, data in products.items():
        group = data.get('group', '')
        avg_rating = data.get('avg_rating', 0)
        title = data.get('title', '')
        categories = data.get('categories', [])
        if group in allowed_groups and avg_rating > 0 and (title or categories):
            filtered_products[asin] = data
    return filtered_products

def build_graph(products):
    G = nx.Graph()
    for asin, data in products.items():
        # 将 title 作为节点属性添加
        G.add_node(asin, title=data.get('title', ''), node_group=data.get('group', ''),
                   total_reviews=data.get('total_reviews', 0), salesrank=data.get('salesrank', 0),categories=str(data.get('categories', []))) #
    for asin, data in products.items():
        for similar_asin in data['similar']:
            if similar_asin in products:
                G.add_edge(asin, similar_asin)

    # print("边列表:")
    # for edge in G.edges(data=True):
    #     print(edge)

        # for node, attrs in G.nodes(data=True):
        #     # 获取邻居信息
        #     neighbors = list(G.neighbors(node))
        #     if len(neighbors) >2:
        #         print(f"---------------------------")
        #         print(f"Node: {node}, Title: {attrs['title']}, Class: {attrs['node_label']}")
        #         print(f"Neighbors of node {node}:")
        #         for neighbor in neighbors:
        #             neighbor_attrs = G.nodes[neighbor]
        #             print(f"  - Neighbor: {neighbor}, Title: {neighbor_attrs['title']}, Class: {neighbor_attrs['node_label']}")
        # sleep(5)
    return G
def compute_node_features(products, model):
    features = {}
    for asin, data in products.items():
        # text = data.get('title', '') + ' ' + ' '.join(data.get('categories', []))
        text =  data.get('origin_text', '')
        words = re.findall(r'\w+', text.lower())
        word_vectors = []
        for word in words:
            if word in model:
                word_vectors.append(model[word])
        if word_vectors:
            features[asin] = np.mean(word_vectors, axis=0)
        else:
            # 如果没有找到词向量，跳过该产品
            continue
    return features
import pandas as pd
def compute_labels_subgraph(products, G_sub):
    avg_ratings = pd.Series([products[asin]['avg_rating'] for asin in G_sub.nodes()], index=G_sub.nodes())
    Counter(avg_ratings)

    labels_sub = {}
    for asin, data in products.items():
        avg_rating = data.get('avg_rating', 0)
        # 将平均评分分为五个类别
        if avg_rating == 5.0:
            labels_sub[asin] = 0
        elif avg_rating == 4.5:
            labels_sub[asin] = 1
        elif avg_rating == 4:
            labels_sub[asin] = 2
        elif avg_rating == 3.5:
            labels_sub[asin] = 3
        else:
            labels_sub[asin] = 4
            # 评分: Counter({4.5: 9010, 5.0: 6560, 4.0: 5678, 3.5: 2183, 3.0: 772, 2.5: 173, 2.0: 78, 1.5: 21, 1.0: 17})
            # 类别: Counter({1: 9010, 0: 6560, 2: 5678, 3: 2183, 4: 1061})
            # pygbaozhong de data: (tensor([0, 1, 2, 3, 4]), tensor([6560, 9010, 5678, 2183, 1061]))
            # suoyi: 6560:0:5.0, 9010:1:4.5, 5678:2:4, 2183:3:3.5, 1061:4:<3.5
    return labels_sub

def extract_largest_5_core(G):
    # 提取图的 5-core
    G_core = nx.k_core(G, k=5)
    # 选取最大连通分量
    if len(G_core) == 0:
        print("图的 5-core 为空。")
        return G_core
    largest_cc = max(nx.connected_components(G_core), key=len)
    G_sub = G_core.subgraph(largest_cc).copy()
    return G_sub



def get_raw_text_amazon_ratings_0(current_dir, use_text=True, use_pe=True, seed=0):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    np.random.seed(seed)  # Numpy module.
    # if os.path.exists('dataset/amazon-meta.txt/graph_data2.pt'):
    #     data = torch.load('dataset/amazon-meta.txt/graph_data.pt')
    # else:
    filename = os.path.join(current_dir,"dataset/amazon-meta.txt/amazon-meta.txt")  # 数据文件名
    products = parse_data(filename)
    print("共解析了 {} 个产品".format(len(products)))

    # 定义允许的产品组
    allowed_groups = {'Book', 'Music', 'DVD', 'Video'}

    # 根据产品组、平均评分和文本信息进行过滤
    products = filter_products(products, allowed_groups)
    print("过滤后剩余 {} 个产品".format(len(products)))
    # print(products['origin_text'][0])

    # 加载 fastText 预训练模型计算节点特征
    import pickle
    # if not os.path.exists('dataset/amazon-meta.txt/features.pkl'):
    fasttext_model = KeyedVectors.load_word2vec_format('dataset/amazon-meta.txt/cc.en.300.vec', binary=False)
    features = compute_node_features(products, fasttext_model)
    products = {asin: data for asin, data in products.items() if asin in features}
    with open('dataset/amazon-meta.txt/features.pkl', 'wb') as f:
        pickle.dump(features, f)
    # else:
    #     with open('dataset/amazon-meta.txt/features.pkl', 'rb') as f:
    #         features = pickle.load(f)
    # 构建图
    G = build_graph(products)
    print("构建的图中有 {} 个节点和 {} 条边".format(G.number_of_nodes(), G.number_of_edges()))
    G_sub = extract_largest_5_core(G)
    print("5-core 的最大连通分量有 {} 个节点和 {} 条边".format(G_sub.number_of_nodes(), G_sub.number_of_edges()))
    isolated_nodes = list(nx.isolates(G_sub))
    # if len(isolated_nodes) > 0:
    print("孤立节点:", len(isolated_nodes))
    # 更新标签，只保留在 G_sub 中的节点
    labels_sub = compute_labels_subgraph(products, G_sub)
    features_sub = {node: features[node] for node in G_sub.nodes()}
    counts = Counter(labels_sub.values())
    print("类别:", counts)
    # 将 features 和 labels_sub 转换为与 G_sub 节点顺序对应的列表
    nodes = list(G_sub.nodes())
    features_list = []
    labels_list = []
    titles_list = []
    for node in nodes:
        features_list.append(features_sub[node])  # 从 features 字典获取节点特征
        labels_list.append(labels_sub[node])  # 从 labels_sub 字典获取节点标签
        titles_list.append(G_sub.nodes[node]['title'])  # 获取节点的 title 属性
        # titles_list.append(str(G_sub.nodes()[node]['group']+': '+G_sub.nodes()[node]['title']))  # 获取节点的 title 属性
    print("构建的图中有 {} 个节点和 {} 条边".format(G_sub.number_of_nodes(), G_sub.number_of_edges()))
    # save_to_gephi_format(G=G_sub, filename="dataset/amazon-meta.txt/graph.gexf")
    # 使用 from_networkx 函数转换图
    data = from_networkx(G_sub)
    data.x = torch.tensor(np.array(features_list), dtype=torch.float)
    # data.edge_index = data.edge_index.clone().detach()
    data.y = torch.tensor(np.array(labels_list), dtype=torch.long)
    data.titles = titles_list
    print("pyg graph 有 {} 个节点和 {} 条边".format(data.num_nodes, data.num_edges))
    data.edge_index, _ = coalesce(data.edge_index, None, num_nodes=data.num_nodes + 1)
    data.edge_index = to_undirected(data.edge_index)
    torch.save(data, 'dataset/amazon-meta.txt/graph_data.pt')
    num_classes = data.y.max() + 1
    node_id = np.arange(data.num_nodes)
    np.random.shuffle(node_id)
    data.train_id = np.sort(node_id[:int(data.num_nodes * 0.6)])
    data.val_id = np.sort(node_id[int(data.num_nodes * 0.6):int(data.num_nodes * 0.8)])
    data.test_id = np.sort(node_id[int(data.num_nodes * 0.8):])
    data.train_mask = torch.tensor([x in data.train_id for x in range(data.num_nodes)])
    data.val_mask = torch.tensor([x in data.val_id for x in range(data.num_nodes)])
    data.test_mask = torch.tensor([x in data.test_id for x in range(data.num_nodes)])
    # print(f"Train: {data.train_mask.sum().item()}, Val: {data.val_mask.sum().item()}, Test: {data.test_mask.sum().item()}")
    if val_overlap(data.train_id, data.val_id, data.test_id):
        exit(-1)
    return data, data.titles, data.x.shape[1], num_classes


def compute_statistics(G_sub, labels):
    num_nodes = G_sub.number_of_nodes()
    print("节点数: {}".format(num_nodes))

    num_edges = G_sub.number_of_edges()
    print("边数: {}".format(num_edges))

    avg_degree = sum(dict(G_sub.degree()).values()) / num_nodes
    print("平均度: {:.2f}".format(avg_degree))

    global_clustering = nx.transitivity(G_sub)
    local_clustering = nx.average_clustering(G_sub)
    try:
        diameter = nx.diameter(G_sub)
    except:
        diameter = float('inf')
    print("全局聚类系数: {:.2f}".format(global_clustering))
    print("平均局部聚类系数: {:.2f}".format(local_clustering))
    print("直径: {}".format(diameter))

    # 计算边同质性
    label_list = []
    for node in G_sub.nodes():
        label_list.append(labels[node])
    label_set = set(label_list)
    num_classes = len(label_set)
    print("节点特征维度: {}".format(300))
    print("类别数: {}".format(num_classes))

    same_label_edges = 0
    total_edges = G_sub.number_of_edges()
    for u, v in G_sub.edges():
        if labels[u] == labels[v]:
            same_label_edges += 1
    edge_homophily = same_label_edges / total_edges
    print("边同质性: {:.2f}".format(edge_homophily))

    # 计算调整后的同质性
    label_distribution = [label_list.count(l) for l in label_set]
    expected_homophily = sum([ (count / num_nodes) ** 2 for count in label_distribution ])
    adjusted_homophily = (edge_homophily - expected_homophily) / (1 - expected_homophily)
    print("调整后的同质性: {:.2f}".format(adjusted_homophily))

    # 计算标签信息量（基尼系数）
    label_probs = np.array(label_distribution) / num_nodes
    label_informativeness = 1 - np.sum(label_probs ** 2)
    print("标签信息量: {:.2f}".format(label_informativeness))

def get_raw_text_amazon_ratings(current_dir, use_text=True, use_pe=True, seed=0):
    # np.load(r"D:\AAAAA\code\tags\dataset\Amazon\Amazon_dataset_enhanced.npz", edges=edges,
    # node_texts=texts, node_labels=labels, label_texts=label_texts, llmtexts=llm_texts)
    data = dict(np.load(r"D:\AAAAA\code\tags\dataset\Amazon\Amazon_dataset_enhanced.npz", allow_pickle=True))
    # edges = data['edges']
    # texts = data['node_texts']
    # labels = data['node_labels']
    # label_texts = data['label_texts']
    # node_features = data['node_features']
    # llm_texts = data['llm_texts']
    # data['enhanced_texts']
    classes = ["Rating 5.0", "Rating 4.5", "Rating 4.0", "Rating 3.5", "Rating lower than 3.5"]
    # enhanced_texts = [f"{a} {b}" for a, b in zip(texts, llm_texts)]
    # data['enhanced_texts'] = enhanced_texts
    num_classes = len(classes)
    num_nodes = len(data['node_texts'])
    # 创建 PyG Data 对象
    edge_index = torch.tensor(data['edges'], dtype=torch.long)
    # print(f"edge_index shape: {edge_index.shape}")
    # edge_index = edge_index.t().contiguous()
    node_features = torch.tensor(data['node_features'], dtype=torch.float)  # 节点标签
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
    if use_pe:
        return data_pyg, data['enhanced_texts'], data_pyg.x.shape[1], num_classes
    else:
        return data_pyg, data['node_texts'], data_pyg.x.shape[1], num_classes

if __name__ == "__main__":
    # data, titles, shape1, num_classes = get_raw_text_amazon_ratings(r"D://AAAAA//code//tags//", use_text=True, use_pe=True, seed=0)

    # data = np.load(r"D:\AAAAA\code\tags\dataset\Amazon\amazon_ratings.npz")
    # print(data)
    # features = data['node_features']
    # labels = data['node_labels']
    # edges = data['edges']
    # edges = data['edges']
    # print(data)

    data = np.load(r"D:\AAAAA\code\tags\dataset\Amazon\Amazon_dataset.npz")
    edges = data['edges']
    texts = data['node_texts']
    labels = data['node_labels']
    label_texts = data['label_texts']

    print(data)

    data_pyg, node_texts, num_nordes, num_classes = get_raw_text_amazon_ratings(r"D://AAAAA//code//tags//", use_text=True, use_pe=True, seed=0)
    # Print the arrays to check their contents
    # print("Edges:", edges)
    # print("Node Texts:", node_texts)
    # print("Node Labels:", node_labels)
    # new_res_file = os.path.join(current_dir, f"res/{data_name}/text_pe_new2.txt")
    # for i in range(0, len(text)):
    #     new_text = text[i] + " PE:" + lines[i]
    #     new_text = new_text.replace("\n", ". ")
    #     print(i, "-----", classes[data.y[i]], "-----", new_text)
    #     with open(new_res_file, "a") as file:
    #         file.write(new_text + "\n")
    # print("所有结果已保存到", new_res_file)
