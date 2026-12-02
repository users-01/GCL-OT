import inspect

from torch import nn
from torch_geometric.nn import MessagePassing
from torch_scatter import scatter

class OptimizedNeighborExtractor:
    def __init__(self, max_num_neighbors):
        self.max_num_neighbors = max_num_neighbors  # 每个节点最多的邻居数目

    def get_neighbor_tensor(self, edge_index, graph_emb):
        num_nodes = graph_emb.size(0)
        max_num_neighbors = self.max_num_neighbors
        embedding_dim = graph_emb.size(1)

        # 创建邻居特征张量，初始化为节点本身的特征
        neighbor_features = torch.repeat_interleave(graph_emb.unsqueeze(1), max_num_neighbors, dim=1).to(graph_emb.device)
        neighbor_mask = torch.zeros(num_nodes, max_num_neighbors, dtype=torch.int).to(graph_emb.device)

        # 为每个节点的第一个位置填充自身特征
        neighbor_mask[:, 0] = 1  # 标记节点自身为有效邻居

        # 获取边的源节点和目标节点
        src_nodes, dst_nodes = edge_index[0], edge_index[1]

        # 使用矢量化操作批量填充邻居特征
        for src_node, dst_node in zip(src_nodes, dst_nodes):
            self._fill_neighbors(src_node, dst_node, graph_emb, neighbor_features, neighbor_mask, num_nodes)

        return neighbor_features, neighbor_mask

    def _fill_neighbors(self, src_node, dst_node, graph_emb, neighbor_features, neighbor_mask, num_nodes):


        # Ensure that the node index is valid (within the range of num_nodes)
        if src_node >= num_nodes or dst_node >= num_nodes:
            return  # Skip invalid nodes

        # 为源节点和目标节点填充邻居特征
        for node, neighbor in [(src_node, dst_node), (dst_node, src_node)]:
            if node >= num_nodes:  # Ensure that node index does not exceed the number of nodes
                continue  # Skip invalid nodes
            for j in range(1, self.max_num_neighbors):
                if neighbor_mask[node, j] == 0:  # 确保索引不会超出范围
                    # if neighbor_mask[node, j] == 0:  # 找到空闲位置

                    neighbor_features[node, j] = graph_emb[neighbor]

                    neighbor_mask[node, j] = 1  # 标记该位置为有效
                    break

class NeighborExtractor3:
    def __init__(self, max_num_neighbors):
        self.max_num_neighbors = max_num_neighbors  # 每个节点最多的邻居数目

    def get_neighbor_tensor3(self, edge_index, graph_emb):
        """
        Get the neighbor features for each node in the batch as a 3D tensor, including self-loop (self features).

        Args:
            edge_index (Tensor): The edge index (2, num_edges).
            graph_emb (Tensor): The node embeddings (num_nodes, embedding_dim).

        Returns:
            Tuple: A tuple of two tensors.
                - neighbor_features (Tensor): A 3D tensor of neighbor embeddings for each node, shape:  (num_nodes, self.max_num_neighbors, embedding_dim).
                - neighbor_mask (Tensor): A mask indicating which neighbors is valid, shape:  (num_nodes, self.max_num_neighbors).
        """
        num_nodes = graph_emb.size(0)
        max_num_neighbors = self.max_num_neighbors
        embedding_dim = graph_emb.size(1)

        # 创建邻居特征张量，初始值为零
        neighbor_features = torch.zeros(num_nodes, max_num_neighbors, embedding_dim).to(graph_emb.device)
        neighbor_mask = torch.zeros(num_nodes, max_num_neighbors, dtype=torch.int).to(graph_emb.device)

        # 为每个节点添加自连接（即将节点自身作为邻居）
        for node in range(num_nodes):
            neighbor_features[node, 0] = graph_emb[node]  # 第一位置存储节点自身特征
            neighbor_mask[node, 0] = 1  # 标记该位置为有效

        # 遍历每条边并填充邻居特征
        for i in range(edge_index.size(1)):
            src_node = edge_index[0, i]
            dst_node = edge_index[1, i]

            # 检查是否为有效节点，且节点是否在范围内
            if src_node < num_nodes and dst_node < num_nodes:
                # 为源节点填充邻居特征
                for j in range(1, max_num_neighbors):  # 从第2个位置开始填充
                    if neighbor_mask[src_node, j] == 0:  # 找到空闲的位置
                        neighbor_features[src_node, j] = graph_emb[dst_node]
                        neighbor_mask[src_node, j] = 1  # 标记该位置为有效
                        break

                # 为目标节点填充邻居特征
                for j in range(1, max_num_neighbors):  # 从第2个位置开始填充
                    if neighbor_mask[dst_node, j] == 0:  # 找到空闲的位置
                        neighbor_features[dst_node, j] = graph_emb[src_node]
                        neighbor_mask[dst_node, j] = 1  # 标记该位置为有效
                        break

        # 如果某个节点的邻居不足 max_num_neighbors - 1 个，就用节点自身的特征填充剩余位置
        for node in range(num_nodes):
            num_neighbors = neighbor_mask[node].sum().item()  # 当前节点的有效邻居数量
            if num_neighbors < max_num_neighbors:
                # 计算缺失的邻居数
                missing_neighbors = max_num_neighbors - num_neighbors
                for j in range(1, missing_neighbors + 1):
                    # 填充不足的邻居位置为节点本身的特征
                    neighbor_features[node, j] = graph_emb[node]
                    neighbor_mask[node, j] = 0  # 标记该位置为无效
        # 确保没有全零的邻居特征（逐个检查每个邻居特征）
        for node in range(num_nodes):
            for j in range(1, max_num_neighbors):
                if torch.all(neighbor_features[node, j] == 0):  # 如果该邻居特征全为零
                    # 用节点的自身特征填充
                    neighbor_features[node, j] = graph_emb[node]
                    neighbor_mask[node, j] = 0  # 标记该位置为无效
        # # 打印检查
        # print("Neighbor Features:")
        # print(neighbor_features)
        # print("Neighbor Mask:")
        # print(neighbor_mask)


        # neighbor_features = neighbor_features / neighbor_features.norm(dim=-1, keepdim=True)
        # print("Norm Neighbor Features:")
        # print(neighbor_features)

        # if torch.any(torch.isnan(neighbor_features)):
        #     print("NaN detected in neighbor features")
        #     print(neighbor_features)
        #     raise ValueError("Neighbor features contain NaN values")
        return neighbor_features, neighbor_mask


import torch

class NeighborExtractor2:
    def __init__(self, max_neighbors=32):
        self.max_neighbors = max_neighbors

    def get_neighbor_tensor2(self, edge_index, x):
        num_nodes = x.size(0)
        num_features = x.size(1)
        # num_edges = edge_index.size(1)

        # 初始化邻居特征张量和掩码
        neighbor_tensor = torch.zeros((num_nodes, self.max_neighbors, num_features), device=x.device)
        mask = torch.zeros((num_nodes, self.max_neighbors), dtype=torch.bool, device=x.device)
        # print(f"batch.edge_index: {edge_index}")
        # print("batch.edge_index[0].max().item(): ", edge_index[0].max().item())
        # print("batch.edge_index[1].max().item(): ", edge_index[1].max().item())
        # print("batch.edge_index Max: ", edge_index.max().item())
        # print(f"batch.x.size(0): {num_nodes}")

        # 遍历每个节点
        for i in range(num_nodes):

            # 获取当前节点的邻居
            # neighbors = edge_index[1][edge_index[0] == i]
            # temp = edge_index[0] == i
            # print(f"edge_index[0] == i: {temp}")
            #
            # print(f"edge_index[1]: {edge_index[1]}")
            # print(f"edge_index[1][edge_index[0] == i]: {edge_index[1][temp]}")

            out_neighbors = edge_index[1][edge_index[0] == i]
            out_neighbors = out_neighbors[out_neighbors < x.size(0)]

            # temp = edge_index[1] == i

            in_neighbors = edge_index[0][edge_index[1] == i]
            # print(f"node: {i}, out_neighbors: {out_neighbors}, in_neighbors: {in_neighbors}")
            in_neighbors = in_neighbors[in_neighbors < x.size(0)]

            # 如果没有邻居，可以设置为默认值或者跳过
            if out_neighbors.size(0) <= 0 and in_neighbors.size(0) <= 0:
                print(f"节点 {i} 没有邻居,")
                continue  # 或者按需要处理这个情况

            neighbors = torch.unique(torch.cat([out_neighbors, in_neighbors]))
            # neighbors = neighbors[neighbors < x.size(0)]

            num_neighbors = min(neighbors.size(0), self.max_neighbors)
            # print(f"node: {i}, num_neighbors: {num_neighbors}, neighbors: {neighbors}")

            # 将邻居特征填充到邻居特征张量中
            # temp = neighbors[:num_neighbors]
            # print(f"neighbors[:num_neighbors]: {temp}")
            #
            # print(f"x[neighbors[:num_neighbors]]: {x[temp]}")

            neighbor_tensor[i, :num_neighbors] = x[neighbors[:num_neighbors]]
            mask[i, :num_neighbors] = 1

        return neighbor_tensor, mask

# 定义钩子函数
# class NeighborExtractor:
#     def __init__(self):
#         self.neighbor_features = []  # 用于保存邻居特征
#
#     def message_hook(self, module, input, output):
#         # input 包含 x_j 和 edge_weight 两个
#         x_j = input[0]['x_j']  # 获取邻居特征
#         self.neighbor_features.append(x_j)  # 将邻居特征保存到列表中
#         return x_j  # 返回邻居特征
class NeighborExtractor:
    def __init__(self):
        self.neighbor_features = []  # 用于保存邻居特征

    def message_hook(self, module, input, output):
        # input[0] 是一个字典，包含了多个键值对，其中键 'x_j' 对应邻居特征
        x_j = input[0]['x_j']  # 获取邻居特征
        print("捕获的 input:", input)
        print("捕获的 input[0]:", input[0])
        print("捕获的邻居特征 x_j:", x_j.shape, x_j)
        print("output:", output.shape,output)
        print("module:", module)

        self.neighbor_features.append(x_j)  # 将邻居特征保存到列表中
        return x_j  # 返回邻居特征


class GNNNeighborExtractor:
    def __init__(self, model: nn.Module, max_neighbors: int = 32):
        self.model = model
        self.max_neighbors = max_neighbors
        self.hooks = []
        self.message_layers = []

        for module in model.modules():
            if isinstance(module, MessagePassing):
                self._register_hook(module)
                self.message_layers.append(module)

    def _register_hook(self, conv: MessagePassing):
        original_message = conv.message
        sig = inspect.signature(original_message)

        def patched_message(*args, **kwargs):
            bound_args = sig.bind(*args, **kwargs)
            bound_args.apply_defaults()

            x_j = bound_args.arguments.get("x_j", None)
            if x_j is not None:
                conv.cached_x_j = x_j ############################ .detach()

            return original_message(*args, **kwargs)

        conv.message = patched_message
        self.hooks.append((conv, original_message))

    def reset(self):
        for conv, orig in self.hooks:
            conv.message = orig
        self.hooks.clear()

    def get_first_message_layer(self):
        if not self.message_layers:
            raise ValueError("No MessagePassing layers found in model.")
        return self.message_layers[0]

    def get_neighbor_tensor(self, conv: MessagePassing, edge_index: torch.Tensor): # 边少
        x_j = getattr(conv, 'cached_x_j', None)
        if x_j is None or edge_index is None:
            raise ValueError("No neighbor info collected.")

        num_nodes = x_j.size(0)

        # print(f"edge_index:{edge_index}")
        edge_index_i = edge_index[1]
        # print(f"edge_index_i:{edge_index_i},edge_index_i.max().item():{edge_index_i.max().item()}")

        dim = x_j.size(1)
        max_k = self.max_neighbors
        # num_nodes = edge_index_i.max().item() + 1
        num_nodes = len(torch.unique(edge_index_i))  # 计算唯一节点数

        neighbor_tensor = torch.zeros((num_nodes, max_k, dim), device=x_j.device)
        mask = torch.zeros((num_nodes, max_k), dtype=torch.bool, device=x_j.device)
        counter = torch.zeros(num_nodes, dtype=torch.long, device=x_j.device)

        for idx in range(x_j.size(0)):
            i = edge_index_i[idx].item()
            k = counter[i].item()
            if k < max_k:
                neighbor_tensor[i, k] = x_j[idx]
                mask[i, k] = 1
                counter[i] += 1

        return neighbor_tensor, mask


    def get_neighbor_tensor2(self, conv: MessagePassing, edge_index: torch.Tensor):  # 边多使用
        x_j = getattr(conv, 'cached_x_j', None)
        if x_j is None or edge_index is None:
            raise ValueError("No neighbor info collected.")

        edge_index_i = edge_index[1]
        num_nodes = edge_index_i.max().item() + 1
        dim = x_j.size(1)
        max_k = self.max_neighbors

        dim = x_j.size(1)

        # Step 1: 计算每个节点的邻居数量
        node_degree = scatter(torch.ones_like(edge_index_i), edge_index_i, dim=0, dim_size=num_nodes, reduce='sum')

        # Step 2: 对 edge_index_i 排序，并处理对应的 x_j
        sorted_indices = torch.argsort(edge_index_i)
        edge_index_i_sorted = edge_index_i[sorted_indices]
        x_j_sorted = x_j[sorted_indices]

        node_counts = torch.zeros(num_nodes + 1, dtype=torch.long, device=x_j.device)
        node_counts[1:] = node_degree
        node_offsets = torch.cumsum(node_counts, dim=0)

        neighbor_tensor = torch.zeros((num_nodes, max_k, dim), device=x_j.device)
        mask = torch.zeros((num_nodes, max_k), dtype=torch.bool, device=x_j.device)

        for node_id in range(num_nodes):
            start = node_offsets[node_id].item()
            end = node_offsets[node_id + 1].item()
            k = min(end - start, max_k)
            if k > 0:
                neighbor_tensor[node_id, :k] = x_j_sorted[start:start + k]
                mask[node_id, :k] = 1

        return neighbor_tensor, mask