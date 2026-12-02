import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_sparse
from torch.nn import Linear, Dropout, Parameter
from torch.nn import Linear as Lin
from torch_geometric.nn import GCNConv, SGConv, GATConv, JumpingKnowledge, APPNP, SAGEConv
from torch_geometric.nn import MessagePassing
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import add_self_loops, softmax
from torch_geometric.utils import degree
from torch_scatter import scatter_add
from torch_sparse import SparseTensor, matmul


class MLP3d(nn.Module):

    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout=.5):
        super(MLP3d, self).__init__()
        self.lins = nn.ModuleList()
        self.norms = nn.ModuleList()
        if num_layers == 1:
            # just linear layer i.e. logistic regression
            self.lins.append(nn.Linear(in_channels, out_channels))
        else:
            self.lins.append(nn.Linear(in_channels, hidden_channels))
            self.norms.append(nn.LayerNorm(hidden_channels))
            for _ in range(num_layers - 2):
                self.lins.append(nn.Linear(hidden_channels, hidden_channels))
                self.norms.append(nn.LayerNorm(hidden_channels))
            self.lins.append(nn.Linear(hidden_channels, out_channels))

        self.dropout = dropout

    def forward(self, x):
        for i, lin in enumerate(self.lins[:-1]):
            x = lin(x)
            x = F.relu(x, inplace=True)
            x = self.norms[i](x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lins[-1](x)
        return x

class MLP_proj(nn.Module):
    """ adapted from https://github.com/CUAI/CorrectAndSmooth/blob/master/gen_models.py """

    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout=.5):
        super(MLP_proj, self).__init__()
        self.lins = nn.ModuleList()
        self.bns = nn.ModuleList()
        if num_layers == 1:
            # just linear layer i.e. logistic regression
            self.lins.append(nn.Linear(in_channels, out_channels))
        else:
            self.lins.append(nn.Linear(in_channels, hidden_channels))
            self.bns.append(nn.BatchNorm1d(hidden_channels))
            for _ in range(num_layers - 2):
                self.lins.append(nn.Linear(hidden_channels, hidden_channels))
                self.bns.append(nn.BatchNorm1d(hidden_channels))
            self.lins.append(nn.Linear(hidden_channels, out_channels))

        self.dropout = dropout

    def forward(self, x, edge_index=None):
        for i, lin in enumerate(self.lins[:-1]):
            x = lin(x)
            x = F.relu(x, inplace=True)
            x = self.bns[i](x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lins[-1](x)
        return x

class MLP(nn.Module):
    """ adapted from https://github.com/CUAI/CorrectAndSmooth/blob/master/gen_models.py """

    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout=.5):
        super(MLP, self).__init__()
        self.lins = nn.ModuleList()
        self.bns = nn.ModuleList()
        if num_layers == 1:
            # just linear layer i.e. logistic regression
            self.lins.append(nn.Linear(in_channels, out_channels))
        else:
            self.lins.append(nn.Linear(in_channels, hidden_channels))
            self.bns.append(nn.BatchNorm1d(hidden_channels))
            for _ in range(num_layers - 2):
                self.lins.append(nn.Linear(hidden_channels, hidden_channels))
                self.bns.append(nn.BatchNorm1d(hidden_channels))
            self.lins.append(nn.Linear(hidden_channels, out_channels))

        self.dropout = dropout

    def reset_parameters(self):
        for lin in self.lins:
            lin.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(self, x, edge_index=None):
        for i, lin in enumerate(self.lins[:-1]):
            x = lin(x)
            x = F.relu(x, inplace=True)
            x = self.bns[i](x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        # x = self.lins[-1](x)
        return x, self.lins[-1](x)


class GCN(torch.nn.Module):
    def __init__(self, num_node_features, out_channels, num_classes, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(num_node_features, out_channels)
        self.conv2 = GCNConv(out_channels, num_classes)
        self.dropout = dropout
        self.activation = nn.ReLU()

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = self.activation(x)
        x = F.dropout(x, training=self.training, p=self.dropout)
        x2 = self.conv2(x, edge_index)
        return x, x2

    def loss(self, pred, label):
        # criterion = nn.NLLLoss()

        # loss = criterion(pred, label)
        loss = F.cross_entropy(pred, label)
        return loss

    def reset_parameters(self):
        # for conv in self.conv1:
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()

    def inference(self, x_all, subgraph_loader, device):
        # pbar = tqdm(total=x_all.size(0) * self.num_layers)
        # pbar.set_description('Evaluating')
        # Compute representations of nodes layer by layer, using *all*
        # available edges. This leads to faster computation in contrast to
        # immediately computing the final representations of each batch.
        # for i in range(self.num_layers):
        xs = []
        # print(f"x_all.shape:{x_all.shape}")
        for batch in subgraph_loader:
            x = x_all[batch.n_id]
            edge_index = batch.edge_index
            x = self.conv1(x, edge_index)  # + self.skips[i](x)
            x = x[:batch.batch_size]
            x = F.relu(x)
            xs.append(x.cpu())  # pbar.update(batch.batch_size)
        x_all = torch.cat(xs, dim=0).to(device)
        xs = []
        for batch in subgraph_loader:
            x = x_all[batch.n_id]
            edge_index = batch.edge_index
            x = self.conv2(x, edge_index)  # + self.skips[i](x)
            x = x[:batch.batch_size]
            xs.append(x.cpu())  # pbar.update(batch.batch_size)
        x_all = torch.cat(xs, dim=0).to(device)
        # pbar.close()
        return x_all

# class GCN3(torch.nn.Module):
#     def __init__(self, num_node_features, out_channels, num_classes, dropout=0.5):
#         super().__init__()
#         self.conv1 = GCNConv(num_node_features, out_channels)
#         self.conv2 = GCNConv(out_channels, out_channels)
#         self.conv3 = GCNConv(out_channels, num_classes)
#
#         self.dropout = dropout
#         self.activation = nn.ReLU()
#
#     def forward(self, x, edge_index):
#         x = self.conv1(x, edge_index)
#         x = self.activation(x)
#         x = F.dropout(x, training=self.training, p=self.dropout)
#         x = self.conv2(x, edge_index)
#         x = self.activation(x)
#         x = F.dropout(x, training=self.training, p=self.dropout)
#         x2 = self.conv3(x, edge_index)
#         return x, x2
#
#     def loss(self, pred, label):
#         # criterion = nn.NLLLoss()
#
#         # loss = criterion(pred, label)
#         loss = F.cross_entropy(pred, label)
#         return loss
#
#     def reset_parameters(self):
#         # for conv in self.conv1:
#         self.conv1.reset_parameters()
#         self.conv2.reset_parameters()
#
#     def inference(self, x_all, subgraph_loader, device):
#         # pbar = tqdm(total=x_all.size(0) * self.num_layers)
#         # pbar.set_description('Evaluating')
#         # Compute representations of nodes layer by layer, using *all*
#         # available edges. This leads to faster computation in contrast to
#         # immediately computing the final representations of each batch.
#         # for i in range(self.num_layers):
#         xs = []
#         # print(f"x_all.shape:{x_all.shape}")
#         for batch in subgraph_loader:
#             x = x_all[batch.n_id]
#             edge_index = batch.edge_index
#             x = self.conv1(x, edge_index)  # + self.skips[i](x)
#             x = x[:batch.batch_size]
#             x = F.relu(x)
#             xs.append(x.cpu())  # pbar.update(batch.batch_size)
#         x_all = torch.cat(xs, dim=0).to(device)
#         xs = []
#         for batch in subgraph_loader:
#             x = x_all[batch.n_id]
#             edge_index = batch.edge_index
#             x = self.conv2(x, edge_index)  # + self.skips[i](x)
#             x = x[:batch.batch_size]
#             xs.append(x.cpu())  # pbar.update(batch.batch_size)
#         x_all = torch.cat(xs, dim=0).to(device)
#         # pbar.close()
#         return x_all

class GAT(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5, use_bn=False, heads=2,
                 out_heads=1):
        super(GAT, self).__init__()
        self.heads = heads
        self.hidden_channels = hidden_channels
        self.convs = nn.ModuleList()
        self.convs.append(GATConv(in_channels, hidden_channels, dropout=dropout, heads=heads, concat=True))

        self.bns = nn.ModuleList()
        self.bns.append(nn.BatchNorm1d(hidden_channels * heads))
        for _ in range(num_layers - 2):
            self.convs.append(
                GATConv(hidden_channels * heads, hidden_channels, dropout=dropout, heads=heads, concat=True))
            self.bns.append(nn.BatchNorm1d(hidden_channels * heads))

        self.convs.append(
            GATConv(hidden_channels * heads, out_channels, dropout=dropout, heads=out_heads, concat=False))

        self.dropout = dropout
        self.activation = F.elu
        self.use_bn = use_bn

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            if self.use_bn:
                x = self.bns[i](x)
            x = self.activation(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x2 = self.convs[-1](x, edge_index)
        x3 = x.view(x.size(0), self.heads, self.hidden_channels).mean(
            dim=1)  # # 重塑 x 的形状为 (N, heads, hidden_channels)在 heads 维度上取平均，得到 (N, hidden_channels)
        return x3, x2

    def loss(self, pred, label):
        criterion = nn.CrossEntropyLoss()
        loss = criterion(pred, label)
        return loss

    def loss_proteins(self, pred, label):
        criterion = nn.BCEWithLogitsLoss()
        loss = criterion(pred, label.to(torch.float))
        return loss


class SAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout):
        super().__init__()

        self.num_layers = num_layers
        self.dropout = dropout
        self.convs = torch.nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
        self.convs.append(SAGEConv(hidden_channels, out_channels))

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x, edge_index):
        x2 = None
        for i, conv in enumerate(self.convs):
            # x = conv(x, edge_index)
            if i != self.num_layers - 1:
                x = conv(x, edge_index)
                x = x.relu()
                x = F.dropout(x, p=0.5, training=self.training)
            else:
                x2 = conv(x, edge_index)
        return x, x2

    def loss(self, pred, label):
        criterion = nn.CrossEntropyLoss()
        loss = criterion(pred, label)
        return loss

    def inference(self, x_all, subgraph_loader, device):
        # pbar = tqdm(total=x_all.size(0) * self.num_layers)
        # pbar.set_description('Evaluating')
        # Compute representations of nodes layer by layer, using *all* available edges. This leads to faster computation in contrast to immediately computing the final representations of each batch.
        for i in range(self.num_layers):
            xs = []
            for batch in subgraph_loader:
                x = x_all[batch.n_id].to(device)
                edge_index = batch.edge_index.to(device)
                x = self.convs[i](x, edge_index)
                x = x[:batch.batch_size]
                if i != self.num_layers - 1:
                    x = x.relu()
                xs.append(x.cpu())  # pbar.update(batch.batch_size)
            x_all = torch.cat(xs, dim=0)
        # pbar.close()
        return x_all


class SGC(nn.Module):
    def __init__(self, in_channels, out_channels, hops):
        """ takes 'hops' power of the normalized adjacency"""
        super(SGC, self).__init__()
        self.conv = SGConv(in_channels, out_channels, hops, cached=False)

    def reset_parameters(self):
        self.conv.reset_parameters()

    def forward(self, x, edge_index):
        x1 = self.conv(x, edge_index)
        return x, x1


class MixHopLayer(nn.Module):
    """ Our MixHop layer """

    def __init__(self, in_channels, out_channels, hops=2):
        super(MixHopLayer, self).__init__()
        self.hops = hops
        self.lins = nn.ModuleList()
        for hop in range(self.hops + 1):
            lin = nn.Linear(in_channels, out_channels)
            self.lins.append(lin)

    def reset_parameters(self):
        for lin in self.lins:
            lin.reset_parameters()

    def forward(self, x, adj_t):
        xs = [self.lins[0](x)]
        for j in range(1, self.hops + 1):
            # less runtime efficient but usually more memory efficient to mult weight matrix first
            x_j = self.lins[j](x)
            for hop in range(j):
                x_j = matmul(adj_t, x_j)
            xs += [x_j]
        return torch.cat(xs, dim=1)


class MixHop(nn.Module):
    """ our implementation of MixHop
    some assumptions: the powers of the adjacency are [0, 1, ..., hops],
        with every power in between
    each concatenated layer has the same dimension --- hidden_channels
    """

    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5, hops=2):
        super(MixHop, self).__init__()

        self.convs = nn.ModuleList()
        self.convs.append(MixHopLayer(in_channels, hidden_channels, hops=hops))

        self.bns = nn.ModuleList()
        self.bns.append(nn.BatchNorm1d(hidden_channels * (hops + 1)))
        for _ in range(num_layers - 2):
            self.convs.append(MixHopLayer(hidden_channels * (hops + 1), hidden_channels, hops=hops))
            self.bns.append(nn.BatchNorm1d(hidden_channels * (hops + 1)))

        self.convs.append(MixHopLayer(hidden_channels * (hops + 1), out_channels, hops=hops))

        # note: uses linear projection instead of paper's attention output
        self.final_project = nn.Linear(out_channels * (hops + 1), out_channels)

        self.dropout = dropout
        self.activation = F.relu

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
        self.final_project.reset_parameters()

    def forward(self, x, edge_index):
        n = x.shape[0]
        edge_weight = None
        if isinstance(edge_index, torch.Tensor):
            edge_index, edge_weight = gcn_norm(edge_index, edge_weight, n, False, dtype=x.dtype)
            row, col = edge_index
            adj_t = SparseTensor(row=col, col=row, value=edge_weight, sparse_sizes=(n, n))
        elif isinstance(edge_index, SparseTensor):
            edge_index = gcn_norm(edge_index, edge_weight, n, False, dtype=x.dtype)
            edge_weight = None
            adj_t = edge_index
        else:
            adj_t = edge_index
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, adj_t)
            x = self.bns[i](x)
            x = self.activation(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, adj_t)

        x1 = self.final_project(x)
        return x, x1


class APPNP_Net(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, dropout=.5, K=10, alpha=.1):
        super(APPNP_Net, self).__init__()
        self.lin1 = nn.Linear(in_channels, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, out_channels)
        self.prop1 = APPNP(K, alpha)
        self.dropout = dropout

    def reset_parameters(self):
        self.lin1.reset_parameters()
        self.lin2.reset_parameters()

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x0 = self.lin2(x)
        x = self.prop1(x0, edge_index)
        return x0, x



class SIGN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, hops, num_layers, dropout, use_bn=False):
        super().__init__()
        # print(f'in_channel:{in_channels}')
        self.lins = torch.nn.ModuleList()
        self.lins.append(torch.nn.Linear(in_channels * (hops + 1), hidden_channels))
        self.bns = torch.nn.ModuleList()
        self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        for _ in range(num_layers - 2):
            self.lins.append(torch.nn.Linear(hidden_channels, hidden_channels))
            self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        self.lins.append(torch.nn.Linear(hidden_channels, out_channels))

        self.dropout = dropout
        self.num_layers = num_layers
        self.hops = hops
        self.use_bn = use_bn

    def reset_parameters(self):
        for lin in self.lins:
            lin.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(self, data):
        x = data.graph['node_feat']
        edge_index = data.graph['edge_index']
        N = x.shape[0]

        row, col = edge_index
        d = degree(col, N).float()
        d_norm_in = (1. / d[col]).sqrt()
        d_norm_out = (1. / d[row]).sqrt()
        value = torch.ones_like(row) * d_norm_in * d_norm_out
        value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
        adj = SparseTensor(row=col, col=row, value=value, sparse_sizes=(N, N))

        embedding = [x]
        for _ in range(self.hops):
            x = torch_sparse.matmul(adj, x)
            embedding.append(x)

        x = torch.cat(embedding, dim=1)
        for i, lin in enumerate(self.lins[:-1]):
            x = lin(x)
            if self.use_bn:
                x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lins[-1](x)
        return x


class GPR_prop(MessagePassing):
    '''
    GPRGNN, from original repo https://github.com/jianhao2016/GPRGNN
    propagation class for GPR_GNN
    '''

    def __init__(self, K, alpha, Init, Gamma=None, bias=True, **kwargs):
        super(GPR_prop, self).__init__(aggr='add', **kwargs)
        self.K = K
        self.Init = Init
        self.alpha = alpha

        assert Init in ['SGC', 'PPR', 'NPPR', 'Random', 'WS']
        if Init == 'SGC':
            # SGC-like
            TEMP = 0.0 * np.ones(K + 1)
            TEMP[alpha] = 1.0
        elif Init == 'PPR':
            # PPR-like
            TEMP = alpha * (1 - alpha) ** np.arange(K + 1)
            TEMP[-1] = (1 - alpha) ** K
        elif Init == 'NPPR':
            # Negative PPR
            TEMP = (alpha) ** np.arange(K + 1)
            TEMP = TEMP / np.sum(np.abs(TEMP))
        elif Init == 'Random':
            # Random
            bound = np.sqrt(3 / (K + 1))
            TEMP = np.random.uniform(-bound, bound, K + 1)
            TEMP = TEMP / np.sum(np.abs(TEMP))
        elif Init == 'WS':
            # Specify Gamma
            TEMP = Gamma
        else:
            TEMP = Gamma
        self.temp = nn.Parameter(torch.tensor(TEMP))

    def reset_parameters(self):
        nn.init.zeros_(self.temp)
        for k in range(self.K + 1):
            self.temp.data[k] = self.alpha * (1 - self.alpha) ** k
        self.temp.data[-1] = (1 - self.alpha) ** self.K

    def forward(self, x, edge_index, edge_weight=None):
        if isinstance(edge_index, torch.Tensor):
            edge_index, norm = gcn_norm(edge_index, edge_weight, num_nodes=x.size(0), dtype=x.dtype)
        elif isinstance(edge_index, SparseTensor):
            edge_index = gcn_norm(edge_index, edge_weight, num_nodes=x.size(0), dtype=x.dtype)
            norm = None
        else:
            norm = None
        hidden = x * (self.temp[0])
        hidden = hidden.detach().clone()
        for k in range(self.K):
            x = self.propagate(edge_index, x=x, norm=norm)
            gamma = self.temp[k + 1]
            hidden = hidden + gamma * x
            if k == self.K - 2:
                hidden = hidden.detach().clone()
        return hidden

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j

    def __repr__(self):
        return '{}(K={}, temp={})'.format(self.__class__.__name__, self.K, self.temp)


class GPRGNN(nn.Module):
    """GPRGNN, from original repo https://github.com/jianhao2016/GPRGNN"""

    def __init__(self, in_channels, hidden_channels, out_channels, Init='PPR', dprate=.5, dropout=.5, K=10, alpha=.1,
                 Gamma=None, ppnp='GPR_prop'):
        super(GPRGNN, self).__init__()
        self.lin1 = nn.Linear(in_channels, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, out_channels)

        if ppnp == 'PPNP':
            self.prop1 = APPNP(K, alpha)
        elif ppnp == 'GPR_prop':
            self.prop1 = GPR_prop(K, alpha, Init, Gamma)

        self.Init = Init
        self.dprate = dprate
        self.dropout = dropout

    def reset_parameters(self):
        self.lin1.reset_parameters()
        self.lin2.reset_parameters()
        self.prop1.reset_parameters()

    def forward(self, x, edge_index):

        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin2(x)

        if self.dprate == 0.0:
            x1 = self.prop1(x, edge_index)
            return x, x1
        else:
            x = F.dropout(x, p=self.dprate, training=self.training)
            x1 = self.prop1(x, edge_index)
            return x, x1


class FAGCNConv(MessagePassing):
    def __init__(self, in_channels, out_channels, dropout=0.5, alpha=0.2):
        super(FAGCNConv, self).__init__(aggr='add')
        self.dropout = Dropout(p=dropout)
        self.alpha = alpha

        self.linear = Linear(in_channels, out_channels)
        # self.att = Parameter(torch.Tensor(out_channels))
        self.att = Parameter(torch.Tensor(1, out_channels))  # Initialize as 2D tensor

        torch.nn.init.xavier_uniform_(self.att.data)

    def forward(self, x, edge_index):
        x = self.linear(x)
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        return self.propagate(edge_index, x=x)

    def message(self, x_i, x_j, index):
        # Flexible attention mechanism
        attention = (x_i + x_j) * self.att
        attention = F.leaky_relu(attention, negative_slope=0.2)
        attention = softmax(attention, index)
        return self.dropout(attention * x_j)


class FAGCN(torch.nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout=0.5, alpha=0.2):
        super(FAGCN, self).__init__()
        self.conv1 = FAGCNConv(nfeat, nhid, dropout=dropout, alpha=alpha)
        self.conv2 = FAGCNConv(nhid, nclass, dropout=dropout, alpha=alpha)
        self.dropout = Dropout(p=dropout)

    def forward(self, x, edge_index):
        x = self.dropout(x)
        x = F.relu(self.conv1(x, edge_index))
        x = self.dropout(x)
        # x = self.conv2(x, edge_index)
        return x, self.conv2(x, edge_index)



class H2GCN(nn.Module):
    def __init__(self, feat_dim: int, hidden_dim: int, class_dim: int, k: int = 2, dropout: float = 0.5,
                 relu: bool = True):
        super(H2GCN, self).__init__()
        self.dropout = dropout
        self.k = k
        self.w_embed = nn.Parameter(torch.zeros(size=(feat_dim, hidden_dim)), requires_grad=True)
        self.w_classify = nn.Parameter(torch.zeros(size=((2 ** (self.k + 1) - 1) * hidden_dim, class_dim)),
            requires_grad=True)
        self.params = [self.w_embed, self.w_classify]
        self.initialized = False
        self.a1 = None
        self.a2 = None
        self.relu = relu
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.w_embed)
        nn.init.xavier_uniform_(self.w_classify)

    @staticmethod
    def _indicator(sp_tensor: torch.sparse.Tensor) -> torch.sparse.Tensor:
        csp = sp_tensor.coalesce()
        return torch.sparse_coo_tensor(indices=csp.indices(), values=torch.where(csp.values() > 0, 1, 0),
            size=csp.size(), dtype=torch.float)

    @staticmethod
    def _spspmm(sp1: torch.sparse.Tensor, sp2: torch.sparse.Tensor) -> torch.sparse.Tensor:
        assert sp1.shape[1] == sp2.shape[0], 'Cannot multiply size %s with %s' % (sp1.shape, sp2.shape)
        sp1, sp2 = sp1.coalesce(), sp2.coalesce()
        index1, value1 = sp1.indices(), sp1.values()
        index2, value2 = sp2.indices(), sp2.values()
        m, n, k = sp1.shape[0], sp1.shape[1], sp2.shape[1]
        indices, values = torch_sparse.spspmm(index1, value1, index2, value2, m, n, k)
        return torch.sparse_coo_tensor(indices=indices, values=values, size=(m, k), dtype=torch.float)

    @classmethod
    def _adj_norm(cls, adj: torch.sparse.Tensor) -> torch.sparse.Tensor:
        n = adj.size(0)
        d_diag = torch.pow(torch.sparse.sum(adj, dim=1).values(), -0.5)
        d_diag = torch.where(torch.isinf(d_diag), torch.full_like(d_diag, 0), d_diag)
        d_tiled = torch.sparse_coo_tensor(indices=[list(range(n)), list(range(n))], values=d_diag, size=(n, n))
        return cls._spspmm(cls._spspmm(d_tiled, adj), d_tiled)

    def _prepare_prop(self, edge_index, n):
        # convert edge index to torch sparse tensor
        device = edge_index.device() if callable(getattr(edge_index, "device", None)) else edge_index.device
        values = torch.ones(edge_index.size(1), device=device)
        adj = torch.sparse_coo_tensor(indices=edge_index.int(),  values=values, size=(n, n))
        # n = adj.size(0)
        device = edge_index.device
        self.initialized = True
        sp_eye = torch.sparse_coo_tensor(indices=[list(range(n)), list(range(n))], values=[1.0] * n, size=(n, n),
            dtype=torch.float).to(device)
        # initialize A1, A2
        a1 = self._indicator(adj - sp_eye)
        a2 = self._indicator(self._spspmm(adj, adj) - adj - sp_eye)
        # norm A1 A2
        self.a1 = self._adj_norm(a1)
        self.a2 = self._adj_norm(a2)

    # def forward(self, adj: torch.sparse.Tensor, x: FloatTensor) -> FloatTensor:
    def forward(self, x, edge_index):
        if not self.initialized:
            edge_index = edge_index
            num_nodes = len(x)
            self._prepare_prop(edge_index, num_nodes)
        # H2GCN propagation
        # x = graph['x']

        if self.relu:
            rs = [F.relu(torch.mm(x, self.w_embed))]
        else:
            rs = [torch.mm(x, self.w_embed)]
        for i in range(self.k):
            r_last = rs[-1]
            r1 = torch.spmm(self.a1, r_last)
            r2 = torch.spmm(self.a2, r_last)
            rs.append(torch.cat([r1, r2], dim=1))
        r_final = torch.cat(rs, dim=1)
        r_final = F.dropout(r_final, self.dropout, training=self.training)
        return r_final, torch.softmax(torch.mm(r_final, self.w_classify), dim=1)


def load_gnn(gnn_name, input_dim, gnn_hidden_dim, num_classes, num_layers, num_heads, dropout, use_bn=True):
    if gnn_name.lower() == "gcn":
        model = GCN(input_dim, gnn_hidden_dim, num_classes, dropout=dropout)
    # if gnn_name.lower() == "gcn3":
    #     model = GCN3(input_dim, gnn_hidden_dim, num_classes, dropout=dropout)
    elif gnn_name.lower() == "gcn2":
        model = GCN2(input_dim, gnn_hidden_dim, num_classes, dropout=dropout)
    elif gnn_name.lower() == "gcn_hl":
        model = GCN_hl(input_dim, gnn_hidden_dim, num_classes, dropout=dropout)
    elif gnn_name.lower() == "gat":
        model = GAT(input_dim, gnn_hidden_dim, num_classes, num_layers=num_layers, dropout=dropout, use_bn=use_bn,
            heads=num_heads, out_heads=1)
    elif gnn_name.lower() == "sage":
        model = SAGE(input_dim, gnn_hidden_dim, num_classes, num_layers=num_layers, dropout=dropout)

    elif gnn_name.lower() == "sgc":
        model = SGC(in_channels=input_dim, out_channels=num_classes, hops=2)
    elif gnn_name.lower() == "appnp":
        model = APPNP_Net(in_channels=input_dim, hidden_channels=gnn_hidden_dim, out_channels=num_classes)
    elif gnn_name.lower() == "mixhop":
        model = MixHop(in_channels=input_dim, hidden_channels=gnn_hidden_dim, out_channels=num_classes,
            num_layers=num_layers)
    elif gnn_name.lower() == "gprgnn":
        model = GPRGNN(in_channels=input_dim, hidden_channels=gnn_hidden_dim, out_channels=num_classes,dropout=dropout)
    elif gnn_name.lower() == "mlp":
        model = MLP(in_channels=input_dim, hidden_channels=gnn_hidden_dim, out_channels=num_classes,
            num_layers=num_layers, dropout=dropout)
    elif gnn_name.lower() == "h2gcn":
        model = H2GCN(feat_dim=input_dim, hidden_dim=gnn_hidden_dim, class_dim=num_classes, dropout=dropout)
    # elif gnn_name.lower() == "geom-gcn":
    #     model = GeomGCN(nfeat=input_dim, nhid=gnn_hidden_dim, nclass=num_classes, dropout=dropout)
    elif gnn_name.lower() == "fagcn":
        model = FAGCN(nfeat=input_dim, nhid=gnn_hidden_dim, nclass=num_classes, dropout=dropout)
    elif gnn_name.lower() == "sgformer":
        model = GCN_sgformer(in_channels=input_dim, hidden_channels=gnn_hidden_dim, out_channels=num_classes)

    # elif gnn_name.lower() == "bernet":
    #     model = BernNet(in_channels=input_dim, hidden_channels=gnn_hidden_dim, out_channels=num_classes, K=5,
    #         dropout=dropout)
    # elif gnn_name.lower() == "gcnii":
    #     model = GCNII(input_dim=input_dim, hidden_dim=gnn_hidden_dim, output_dim=num_classes, dropout=dropout,
    #         alpha=0.1, theta=0.5, layer=32)
    # elif gnn_name.lower() == "snowball":
    #     model = Snowball(input_dim=input_dim, hidden_dim=gnn_hidden_dim, output_dim=num_classes, num_layers=num_layers,
    #         dropout=dropout)
    else:
        model = None  # elif gnn_name.lower() =="revgat":  #     pass  # activation = torch.nn.Mish()  # model = RevGAT(input_dim,  #     num_heads,  #     gnn_hidden_dim,  #     num_layers,  #     num_heads,  #     activation=activation,  #     dropout=dropout)
    return model


class GCN_hl(torch.nn.Module):
    def __init__(self, num_node_features, out_channels, num_classes, dropout=0.5, num_node=None):
        super(GCN_hl, self).__init__()
        self.low_freq_conv1 = GCNConv(num_node_features, out_channels)
        self.low_freq_conv2 = GCNConv(out_channels, num_classes)
        self.high_freq_lin1 = nn.Linear(num_node_features, out_channels)
        self.high_freq_conv2 = GCNConv(out_channels, num_classes, add_self_loops=True)
        self.dropout = dropout
        self.activation = nn.ReLU()

    def high_freq_message_passing(self, x, edge_index):
        row, col = edge_index
        deg = torch.bincount(row)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        high_freq_x = x[row] - x[col]
        high_freq_x = high_freq_x * norm.view(-1, 1)

        high_freq_x = scatter_add(high_freq_x, row, dim=0, dim_size=x.size(0))

        high_freq_x = self.high_freq_lin1(high_freq_x)
        return high_freq_x

    def forward(self, x, edge_index):
        # low-pass embedding
        low_freq_x = self.low_freq_conv1(x, edge_index)
        low_freq_x = self.activation(low_freq_x)
        low_freq_x = F.dropout(low_freq_x, training=self.training, p=self.dropout)
        # low-pass logits
        low_freq_x = self.low_freq_conv2(low_freq_x, edge_index)

        # high-pass embedding
        high_freq_x = self.high_freq_message_passing(x, edge_index).to(x.device)
        high_freq_x = self.activation(high_freq_x)
        high_freq_x = F.dropout(high_freq_x, training=self.training, p=self.dropout)
        # high-pass logits
        high_freq_x = self.high_freq_conv2(high_freq_x, edge_index)

        # # 添加正则化
        # high_freq_x = F.normalize(high_freq_x, p=2, dim=1)

        # fused logits
        combined_x = F.log_softmax(low_freq_x, dim=1) + F.log_softmax(high_freq_x, dim=1)
        # combined_x = torch.cat((F.log_softmax(low_freq_x, dim=1), F.log_softmax(high_freq_x, dim=1)), dim=1)
        return None, None, combined_x

    # def _init_param(self):
    #     torch.nn.init.kaiming_uniform_(self.temp_low, nonlinearity='relu')
    #     torch.nn.init.kaiming_uniform_(self.temp_high, nonlinearity='relu')

    def reset_parameters(self):
        self.low_freq_conv1.reset_parameters()
        # self.high_freq_conv1.reset_parameters()
        self.low_freq_conv2.reset_parameters()
        self.high_freq_conv2.reset_parameters()
        self.high_freq_lin.reset_parameters()

    def inference(self, x_all, subgraph_loader, device):
        xs_low = []
        xs_high = []

        for batch in subgraph_loader:
            x = x_all[batch.n_id]
            edge_index = batch.edge_index

            # 低频信息提取
            low_freq_x = self.low_freq_conv1(x, edge_index)
            low_freq_x = F.relu(low_freq_x)
            xs_low.append(low_freq_x.cpu())

            # 高频信息提取
            high_freq_x = self.high_freq_message_passing(x, edge_index)
            high_freq_x = F.relu(high_freq_x)
            xs_high.append(high_freq_x.cpu())

        x_all_low = torch.cat(xs_low, dim=0).to(device)
        x_all_high = torch.cat(xs_high, dim=0).to(device)
        xs_low = []
        xs_high = []

        for batch in subgraph_loader:
            x_low = x_all_low[batch.n_id]
            edge_index = batch.edge_index
            x_low = self.low_freq_conv2(x_low, edge_index)
            x_low = x_low[:batch.batch_size]
            xs_low.append(x_low.cpu())

            x_high = x_all_high[batch.n_id]
            edge_index = batch.edge_index
            x_high = self.high_freq_conv2(x_high, edge_index)
            x_high = x_high[:batch.batch_size]
            xs_high.append(x_high.cpu())

        x_all_low = torch.cat(xs_low, dim=0).to(device)
        x_all_high = torch.cat(xs_high, dim=0).to(device)

        # 合并高频和低频信息
        combined_x_all = x_all_low + x_all_high

        return combined_x_all


class GCN0(torch.nn.Module):
    def __init__(self, num_node_features, out_channels, num_classes, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(num_node_features, out_channels)
        self.conv2 = GCNConv(out_channels, num_classes)
        self.dropout = dropout
        self.activation = nn.ReLU()

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = self.activation(x)
        x = F.dropout(x, training=self.training, p=self.dropout)
        x2 = self.conv2(x, edge_index)
        return x, F.log_softmax(x2, dim=1)  # origin

    def loss(self, pred, label):
        criterion = nn.NLLLoss()
        loss = criterion(pred, label)
        return loss

    def reset_parameters(self):
        # for conv in self.conv1:
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()

    def inference(self, x_all, subgraph_loader, device):
        # pbar = tqdm(total=x_all.size(0) * self.num_layers)
        # pbar.set_description('Evaluating')
        # Compute representations of nodes layer by layer, using *all*
        # available edges. This leads to faster computation in contrast to
        # immediately computing the final representations of each batch.
        # for i in range(self.num_layers):
        xs = []
        # print(f"x_all.shape:{x_all.shape}")
        for batch in subgraph_loader:
            x = x_all[batch.n_id]
            edge_index = batch.edge_index
            x = self.conv1(x, edge_index)  # + self.skips[i](x)
            x = x[:batch.batch_size]
            x = F.relu(x)
            xs.append(x.cpu())  # pbar.update(batch.batch_size)
        x_all = torch.cat(xs, dim=0).to(device)
        xs = []
        for batch in subgraph_loader:
            x = x_all[batch.n_id]
            edge_index = batch.edge_index
            x = self.conv2(x, edge_index)  # + self.skips[i](x)
            x = x[:batch.batch_size]
            xs.append(x.cpu())  # pbar.update(batch.batch_size)
        x_all = torch.cat(xs, dim=0).to(device)
        # pbar.close()
        return x_all


class GCN2(torch.nn.Module):
    def __init__(self, num_node_features, out_channels, num_classes, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(num_node_features, out_channels)
        self.conv2 = GCNConv(out_channels, num_classes)
        self.dropout = dropout
        self.activation = nn.ReLU()

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        # x = F.relu(x)
        # self.activation
        x = self.activation(x)
        x = F.dropout(x, training=self.training, p=self.dropout)
        x2 = self.conv2(x, edge_index)
        return x, x2

    def reset_parameters(self):
        # for conv in self.conv1:
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()

    def inference(self, x_all, subgraph_loader, device):
        # pbar = tqdm(total=x_all.size(0) * self.num_layers)
        # pbar.set_description('Evaluating')
        # Compute representations of nodes layer by layer, using *all*
        # available edges. This leads to faster computation in contrast to
        # immediately computing the final representations of each batch.
        # for i in range(self.num_layers):
        xs = []
        # print(f"x_all.shape:{x_all.shape}")
        for batch in subgraph_loader:
            x = x_all[batch.n_id]
            edge_index = batch.edge_index
            x = self.conv1(x, edge_index)  # + self.skips[i](x)
            x = x[:batch.batch_size]
            x = F.relu(x)
            xs.append(x.cpu())  # pbar.update(batch.batch_size)
        x_all = torch.cat(xs, dim=0).to(device)
        xs = []
        for batch in subgraph_loader:
            x = x_all[batch.n_id]
            edge_index = batch.edge_index
            x = self.conv2(x, edge_index)  # + self.skips[i](x)
            x = x[:batch.batch_size]
            xs.append(x.cpu())  # pbar.update(batch.batch_size)
        x_all = torch.cat(xs, dim=0).to(device)
        # pbar.close()
        return x_all


class GCN_skip(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5, save_mem=True,
                 use_bn=True):
        super(GCN_skip, self).__init__()

        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels, cached=not save_mem, normalize=not save_mem))

        self.bns = nn.ModuleList()
        self.bns.append(nn.BatchNorm1d(hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels, cached=not save_mem, normalize=not save_mem))
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        self.convs.append(GCNConv(hidden_channels, out_channels, cached=not save_mem, normalize=not save_mem))

        self.skips = nn.ModuleList()
        self.skips.append(Lin(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            self.skips.append(Lin(hidden_channels, hidden_channels))
        self.skips.append(Lin(hidden_channels, out_channels))

        self.dropout = dropout
        self.activation = F.relu
        self.use_bn = use_bn

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
        for skip in self.skips:
            skip.reset_parameters()

    def forward(self, x, edge_index):
        for i, (conv, skip) in enumerate(zip(self.convs[:-1], self.skips[:-1])):
            x = conv(x, edge_index) + skip(x)  # 进行跳跃连接
            if self.use_bn:
                x = self.bns[i](x)
            x = self.activation(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index) + self.skips[-1](x)  # 最后一层也进行跳跃连接
        return x


class GAT2(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, heads):
        super().__init__()

        self.num_layers = num_layers

        self.convs = torch.nn.ModuleList()
        self.convs.append(GATConv(in_channels, hidden_channels, heads))
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(heads * hidden_channels, hidden_channels, heads))
        self.convs.append(GATConv(heads * hidden_channels, out_channels, heads, concat=False))

        self.skips = torch.nn.ModuleList()
        self.skips.append(Lin(in_channels, hidden_channels * heads))
        for _ in range(num_layers - 2):
            self.skips.append(Lin(hidden_channels * heads, hidden_channels * heads))
        self.skips.append(Lin(hidden_channels * heads, out_channels))

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for skip in self.skips:
            skip.reset_parameters()

    def forward(self, x, edge_index):
        for i, (conv, skip) in enumerate(zip(self.convs, self.skips)):
            x = conv(x, edge_index) + skip(x)
            if i != self.num_layers - 1:
                x = F.elu(x)
                x = F.dropout(x, p=0.5, training=self.training)
        return x

    def inference(self, x_all, subgraph_loader, device):
        # pbar = tqdm(total=x_all.size(0) * self.num_layers)
        # pbar.set_description('Evaluating')

        # Compute representations of nodes layer by layer, using *all*
        # available edges. This leads to faster computation in contrast to
        # immediately computing the final representations of each batch.

        for i in range(self.num_layers):
            xs = []
            for batch in subgraph_loader:
                x = x_all[batch.n_id]
                edge_index = batch.edge_index
                x = self.convs[i](x, edge_index) + self.skips[i](x)
                x = x[:batch.batch_size]
                if i != self.num_layers - 1:
                    x = F.elu(x)
                xs.append(x.cpu())

                # pbar.update(batch.batch_size)

            x_all = torch.cat(xs, dim=0)

        # pbar.close()

        return x_all


class GAT_skips(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels=128, out_channels=40, num_layers=3, heads=4):
        super(GAT_skips, self).__init__()
        self.num_layers = num_layers

        self.convs = torch.nn.ModuleList()
        self.convs.append(GATConv(in_channels, hidden_channels, heads))
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(heads * hidden_channels, hidden_channels, heads))
        self.convs.append(GATConv(heads * hidden_channels, out_channels, heads, concat=False))

        self.skips = torch.nn.ModuleList()
        self.skips.append(Lin(in_channels, hidden_channels * heads))
        for _ in range(num_layers - 2):
            self.skips.append(Lin(hidden_channels * heads, hidden_channels * heads))
        self.skips.append(Lin(hidden_channels * heads, out_channels))

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for skip in self.skips:
            skip.reset_parameters()

    def forward(self, x, edge_index):
        for i, (conv, skip) in enumerate(zip(self.convs, self.skips)):
            x = conv(x, edge_index) + skip(x)
            if i != self.num_layers - 1:
                x = F.elu(x)
                x = F.dropout(x, p=0.5, training=self.training)
        return x

    def inference(self, x_all, subgraph_loader, device):
        # pbar = tqdm(total=x_all.size(0) * self.num_layers)
        # pbar.set_description('Evaluating')
        # Compute representations of nodes layer by layer, using *all*
        # available edges. This leads to faster computation in contrast to
        # immediately computing the final representations of each batch.
        for i in range(self.num_layers):
            xs = []
            for batch in subgraph_loader:
                x = x_all[batch.n_id].to(device)
                edge_index = batch.edge_index.to(device)
                x = self.convs[i](x, edge_index) + self.skips[i](x)
                x = x[:batch.batch_size]
                if i != self.num_layers - 1:
                    x = F.elu(x)
                xs.append(x.cpu())  # pbar.update(batch.batch_size)
            x_all = torch.cat(xs, dim=0)
        # pbar.close()
        return x_all


class GCN_sgformer(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5, save_mem=True,
                 use_bn=True):
        super(GCN_sgformer, self).__init__()

        self.convs = nn.ModuleList()
        # self.convs.append(
        #     GCNConv(in_channels, hidden_channels, cached=not save_mem, normalize=not save_mem))
        self.convs.append(GCNConv(in_channels, hidden_channels, cached=not save_mem))

        self.bns = nn.ModuleList()
        self.bns.append(nn.BatchNorm1d(hidden_channels))
        for _ in range(num_layers - 2):
            # self.convs.append(
            #     GCNConv(hidden_channels, hidden_channels, cached=not save_mem, normalize=not save_mem))
            self.convs.append(GCNConv(hidden_channels, hidden_channels, cached=not save_mem))
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        # self.convs.append(
        #     GCNConv(hidden_channels, out_channels, cached=not save_mem, normalize=not save_mem))
        self.convs.append(GCNConv(hidden_channels, out_channels, cached=not save_mem))

        self.dropout = dropout
        self.activation = F.relu
        self.use_bn = use_bn

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(self, x, edge_index):
        # x = graph['node_feat']
        # edge_index = graph['edge_index']
        edge_weight = None # graph['edge_weight'] if 'edge_weight' in graph else
        for i, conv in enumerate(self.convs[:-1]):
            if edge_weight is None:
                x = conv(x, edge_index)
            else:
                x = conv(x, edge_index, edge_weight)
            if self.use_bn:
                x = self.bns[i](x)
            x = self.activation(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        # x = self.convs[-1](x, edge_index)
        return x, self.convs[-1](x, edge_index)


class SIGNGNN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, hops, num_layers, dropout, use_bn=False):
        super().__init__()
        # print(f'in_channel:{in_channels}')
        self.lins = torch.nn.ModuleList()
        self.lins.append(torch.nn.Linear(in_channels * (hops + 1), hidden_channels))
        self.bns = torch.nn.ModuleList()
        self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        for _ in range(num_layers - 2):
            self.lins.append(torch.nn.Linear(hidden_channels, hidden_channels))
            self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        self.lins.append(torch.nn.Linear(hidden_channels, out_channels))

        self.dropout = dropout
        self.num_layers = num_layers
        self.hops = hops
        self.use_bn = use_bn

    def reset_parameters(self):
        for lin in self.lins:
            lin.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(self, x, edge_index):
        N = x.shape[0]

        row, col = edge_index
        d = degree(col, N).float()
        d_norm_in = (1. / d[col]).sqrt()
        d_norm_out = (1. / d[row]).sqrt()
        value = torch.ones_like(row) * d_norm_in * d_norm_out
        value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
        adj = SparseTensor(row=col, col=row, value=value, sparse_sizes=(N, N))

        embedding = [x]
        for _ in range(self.hops):
            x = torch_sparse.matmul(adj, x)
            embedding.append(x)

        x = torch.cat(embedding, dim=1)
        for i, lin in enumerate(self.lins[:-1]):
            x = lin(x)
            if self.use_bn:
                x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lins[-1](x)
        return x


class GCNJK(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5, save_mem=False,
                 jk_type='max'):
        super(GCNJK, self).__init__()

        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels, cached=not save_mem, normalize=not save_mem))

        self.bns = nn.ModuleList()
        self.bns.append(nn.BatchNorm1d(hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels, cached=not save_mem, normalize=not save_mem))
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        self.convs.append(GCNConv(hidden_channels, hidden_channels, cached=not save_mem, normalize=not save_mem))

        self.dropout = dropout
        self.activation = F.relu
        self.jump = JumpingKnowledge(jk_type, channels=hidden_channels, num_layers=1)
        if jk_type == 'cat':
            self.final_project = nn.Linear(hidden_channels * num_layers, out_channels)
        else:  # max or lstm
            self.final_project = nn.Linear(hidden_channels, out_channels)

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
        self.jump.reset_parameters()
        self.final_project.reset_parameters()

    def forward(self, x, edge_index):
        xs = []
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.bns[i](x)
            x = self.activation(x)
            xs.append(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
        xs.append(x)
        x = self.jump(xs)
        x = self.final_project(x)
        return x


class GATJK(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5, heads=2, jk_type='max'):
        super(GATJK, self).__init__()

        self.convs = nn.ModuleList()
        self.convs.append(GATConv(in_channels, hidden_channels, heads=heads, concat=True))

        self.bns = nn.ModuleList()
        self.bns.append(nn.BatchNorm1d(hidden_channels * heads))
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_channels * heads, hidden_channels, heads=heads, concat=True))
            self.bns.append(nn.BatchNorm1d(hidden_channels * heads))

        self.convs.append(GATConv(hidden_channels * heads, hidden_channels, heads=heads))

        self.dropout = dropout
        self.activation = F.elu  # note: uses elu

        self.jump = JumpingKnowledge(jk_type, channels=hidden_channels * heads, num_layers=1)
        if jk_type == 'cat':
            self.final_project = nn.Linear(hidden_channels * heads * num_layers, out_channels)
        else:  # max or lstm
            self.final_project = nn.Linear(hidden_channels * heads, out_channels)

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
        self.jump.reset_parameters()
        self.final_project.reset_parameters()

    def forward(self, x, edge_index):
        xs = []
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.bns[i](x)
            x = self.activation(x)
            xs.append(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
        xs.append(x)
        x = self.jump(xs)
        x = self.final_project(x)
        return x
