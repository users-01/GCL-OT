import gc

import torch
import torch.nn.functional as F
from torch import nn
# from losses.nce_multisinkorn import ContrastiveLoss, AlignmentContrastiveLoss

from losses.nce2 import ContrastiveLoss, AlignmentContrastiveLoss
from models.GNNNeighborExtractor import OptimizedNeighborExtractor
from models.bert import load_pretrained_model_and_tokenizer_supervised, load_pretrained_model_and_tokenizer
from models.gnns import load_gnn, MLP, MLP_proj
from utils.path_config import find_bert_path


class OTCL(nn.Module):
    def __init__(self, args):
        super(OTCL, self).__init__()
        self.args = args
        if args.num_nodes <1000:
            self.bert = load_pretrained_model_and_tokenizer_supervised(args.current_dir, args.bert_name, args.num_classes,
                find_bert_path(args))[0]  # 易配小数据
        else:
            self.bert = load_pretrained_model_and_tokenizer(args.current_dir, args.bert_name, args.num_classes)[
                0]  # 其他数据
        self.freeze_bert_layers(args.freeze_layers_count)
        self.gnn = load_gnn(args.gnn_name, args.input_dim, args.gnn_hidden_dim, args.num_classes, args.num_layers,
            args.num_heads, args.dropout)
        # self.extractor = GNNNeighborExtractor(self.gnn, max_neighbors=args.max_neighbors)
        self.act_fn = nn.ReLU()
        # self.neighbors_linear = MLP3d(in_channels=args.input_dim, hidden_channels=args.gnn_hidden_dim, out_channels=args.gnn_hidden_dim, num_layers=args.num_layers, dropout=args.dropout)  #
        # self.classifier = MLP(in_channels=args.gnn_hidden_dim + args.bert_hidden_dim, hidden_channels=args.gnn_hidden_dim, out_channels=args.num_classes, num_layers=args.num_layers, dropout=args.dropout)  #
        self.proj_g = MLP_proj(in_channels=args.gnn_hidden_dim, hidden_channels=args.gnn_hidden_dim,
            out_channels=args.gnn_hidden_dim, num_layers=args.num_layers, dropout=args.dropout)  #
        if args.fuse_way in ("add", "add_uncertainty"):
            self.proj_t = MLP_proj(in_channels=args.bert_hidden_dim, hidden_channels=args.gnn_hidden_dim,
                out_channels=args.gnn_hidden_dim, num_layers=args.num_layers, dropout=args.dropout)  #
            in_dim_cls = args.gnn_hidden_dim
        else:
            self.proj_t = MLP_proj(in_channels=args.bert_hidden_dim, hidden_channels=args.bert_hidden_dim,
                out_channels=args.bert_hidden_dim, num_layers=args.num_layers, dropout=args.dropout)  #
            in_dim_cls = args.gnn_hidden_dim + args.bert_hidden_dim
        self.neighbors_linear = nn.Linear(args.input_dim, args.gnn_hidden_dim)
        # ---------- LayerNorm ----------
        self.ln_g = nn.LayerNorm(args.gnn_hidden_dim)      # graph 端 LN
        self.ln_t = nn.LayerNorm(in_dim_cls)                # text 端 LN
        self.classifier = MLP(in_channels=in_dim_cls, hidden_channels=args.gnn_hidden_dim, out_channels=args.num_classes, num_layers=args.num_layers + 1, dropout=args.dropout)  #
        self.sequence_contrast = AlignmentContrastiveLoss(args=args)
        self.mm_contra_loss = ContrastiveLoss(sequence_contrast=self.sequence_contrast, args=args)
        self.embw = nn.Parameter(torch.ones(1) * args.embw, requires_grad=args.learn_embw)
        self.neighbor_extractor = OptimizedNeighborExtractor(max_num_neighbors=args.max_neighbors)
        self.use_uncertainty_weighting = getattr(args, 'use_uncertainty_weighting', False)

        if self.use_uncertainty_weighting:
            self.log_sigma_text = nn.Parameter(torch.tensor(args.weight_loss_text))
            self.log_sigma_graph = nn.Parameter(torch.tensor(args.weight_loss_graph))
            self.log_sigma_fuse = nn.Parameter(torch.tensor(args.weight_loss_fuse))

    def forward(self, batch_size, x, edge_index, text_input, attention_mask):
        # TEXT
        bert_output = self.bert(text_input, attention_mask=attention_mask,
            output_hidden_states=True)  # , output_hidden_states=True
        text_logits = bert_output.logits
        token_emb = bert_output.hidden_states[-1]  # 获取最后一层的隐藏状态
        text_emb = token_emb[:, 0, :]  # 提取 [CLS] token 的 embedding

        # GRAPH
        graph_emb, graph_logits = self.gnn(x=x, edge_index=edge_index)
        # conv = self.extractor.get_first_message_layer()
        # batch_neighbors_features, batch_graph_mask_outputs = self.extractor.get_neighbor_tensor(conv, edge_index=edge_index)
        graph_emb = graph_emb[: batch_size]
        graph_logits = graph_logits[:batch_size]
        # batch_neighbors_features = batch_neighbors_features[: batch_size]
        # batch_graph_mask_outputs = batch_graph_mask_outputs[: batch_size]
        # Fuse 如果 normalize 后再 concat，本质上信息没保留。
        # graph_emb = F.normalize(graph_emb, p=2, dim=1)
        # text_emb = F.normalize(text_emb, p=2, dim=1)
        # fuse_emb = torch.cat([graph_emb, text_emb], dim=1)  # F.dropout()
        graph_emb = self.proj_g(graph_emb)
        text_emb = self.proj_t(text_emb)
        if self.args.fuse_way == "add":
            embw_alpha = F.sigmoid(self.embw)
            fuse_emb = torch.mul(embw_alpha, graph_emb) + torch.mul(1 - embw_alpha, text_emb)
        elif self.args.fuse_way == "add_uncertainty":
            w_g = 1.0 / torch.exp(self.log_sigma_graph)
            w_t = 1.0 / torch.exp(self.log_sigma_text)
            coef = 1.0 / (w_g + w_t)
            fuse_emb = coef * (w_g * graph_emb + w_t * text_emb)
        elif self.args.fuse_way == "concat_uncertainty":
            w_g = 1.0 / torch.exp(self.log_sigma_graph)
            w_t = 1.0 / torch.exp(self.log_sigma_text)
            coef = 1.0 / (w_g + w_t)
            # fuse_emb = coef * (w_g * graph_emb + w_t * text_emb)
            fuse_emb = torch.cat([coef * w_g * graph_emb, coef * w_t * text_emb], dim=1)  # F.dropout()
        else:
            fuse_emb = torch.cat([graph_emb, text_emb], dim=1)  # F.dropout()
        fuse_emb2, fuse_logits = self.classifier(fuse_emb)
        logits_ensemb = (graph_logits + text_logits + fuse_logits) / 3
        return fuse_logits, text_logits, graph_logits, logits_ensemb, text_emb, graph_emb, fuse_emb, fuse_emb2, token_emb

    @torch.no_grad()
    def inference(self, device, node_id, x, edge_index, y, bert_infer_loader):
        # GRAPH

        all_graph_embs, all_graph_logits = self.get_emb_graph(x, edge_index)
        # TEXT
        num_nodes = len(x)

        text_embs_all = torch.empty((num_nodes, self.args.bert_hidden_dim), device=device)
        text_logits_all = torch.empty((num_nodes, self.args.num_classes), device=device)
        y_text = torch.empty_like(y, device=device)
        text_node_ids_all = torch.empty(num_nodes, dtype=torch.long, device=device)
        offset = 0
        for batch in bert_infer_loader:
            batch_size = batch.batch_size
            text_input = batch.input_ids[:batch_size].to(device)
            attention_mask = batch.attention_mask[:batch_size].to(device)
            bert_output = self.bert(text_input, attention_mask=attention_mask, output_hidden_states=True)
            # 拼接
            text_embs_all[offset:offset + batch_size] = \
            self.proj_t(bert_output.hidden_states[-1][:, 0, :][:batch_size])[1]
            text_logits_all[offset:offset + batch_size] = bert_output.logits[:batch_size]
            text_node_ids_all[offset:offset + batch_size] = batch.node_id[:batch_size]
            y_text[offset:offset + batch_size] = batch.y[:batch_size]
            offset += batch_size
        # sort
        sorted_indices = text_node_ids_all.argsort()
        y_text = y_text[sorted_indices]
        text_embs_all = text_embs_all[sorted_indices]
        text_logits_all = text_logits_all[sorted_indices]
        text_node_ids_all = text_node_ids_all[sorted_indices]
        assert torch.equal(y_text, y), "text_y and graph_y do not match!"
        assert torch.equal(text_node_ids_all, node_id), "text_node_id and graph_id do not match!"

        # fuse
        # all_graph_embs = F.normalize(all_graph_embs, p=2, dim=1)
        # text_embs_all = F.normalize(text_embs_all, p=2, dim=1)
        # fuse_emb = torch.cat([all_graph_embs, text_embs_all], dim=1)
        # fuse_emb = torch.mul(self.embw, all_graph_embs) + torch.mul((1-self.embw), text_embs_all)
        if self.args.fuse_way == "add":
            fuse_emb = torch.mul(self.embw, all_graph_embs) + torch.mul((1 - self.embw), text_embs_all)
        else:
            fuse_emb = torch.cat([all_graph_embs, text_embs_all], dim=1)  # F.dropout()
        _, fuse_logits = self.classifier(fuse_emb)
        ensemb_logits = (all_graph_logits + text_logits_all + fuse_logits) / 3

        gc.collect()
        torch.cuda.empty_cache()

        return all_graph_embs, text_embs_all, fuse_emb, fuse_logits, all_graph_logits, text_logits_all, ensemb_logits

    @torch.no_grad()
    def inference_test(self, device, node_id, x, edge_index, y, bert_infer_loader):
        # GRAPH
        all_graph_embs, all_graph_logits = self.get_emb_graph(x, edge_index)
        # TEXT
        num_nodes = len(x)
        text_embs_all = torch.empty((num_nodes, self.args.bert_hidden_dim), device=device)
        text_logits_all = torch.empty((num_nodes, self.args.num_classes), device=device)
        y_text = torch.empty_like(y, device=device)
        text_node_ids_all = torch.empty(num_nodes, dtype=torch.long, device=device)
        token_emb_all = torch.empty((num_nodes, self.args.max_length, self.args.bert_hidden_dim), device=device)
        attention_mask_all = torch.empty((num_nodes, self.args.max_length), device=device)
        offset = 0
        for batch in bert_infer_loader:
            batch_size = batch.batch_size
            text_input = batch.input_ids[:batch_size].to(device)
            attention_mask = batch.attention_mask[:batch_size].to(device)
            bert_output = self.bert(text_input, attention_mask=attention_mask, output_hidden_states=True)
            text_embs_all[offset:offset + batch_size] = \
            self.proj_t(bert_output.hidden_states[-1][:, 0, :][:batch_size])[1]
            token_emb_all[offset: offset + batch_size] = bert_output.hidden_states[-1][:batch_size]
            attention_mask_all[offset: offset + batch_size] = attention_mask
            text_logits_all[offset:offset + batch_size] = bert_output.logits[:batch_size]
            text_node_ids_all[offset:offset + batch_size] = batch.node_id[:batch_size]
            y_text[offset:offset + batch_size] = batch.y[:batch_size]
            offset += batch_size
        # sort
        sorted_indices = text_node_ids_all.argsort()
        y_text = y_text[sorted_indices]
        text_embs_all = text_embs_all[sorted_indices]
        text_logits_all = text_logits_all[sorted_indices]
        text_node_ids_all = text_node_ids_all[sorted_indices]
        token_emb_all = token_emb_all[sorted_indices]
        attention_mask_all = attention_mask_all[sorted_indices]
        assert torch.equal(y_text, y), "text_y and graph_y do not match!"
        assert torch.equal(text_node_ids_all, node_id), "text_node_id and graph_id do not match!"
        # precomputed_neighbor_features = graph.precomputed_neighbor_features
        # graph_mask_outputs = graph.graph_mask_outputs
        # neighbors_features, neighbors_mask = self.neighbor_extractor.get_neighbor_tensor(edge_index, all_graph_embs)

        # fuse
        if self.args.fuse_way == "add":
            fuse_emb = torch.mul(self.embw, all_graph_embs) + torch.mul((1 - self.embw), text_embs_all)
        else:
            fuse_emb = torch.cat([all_graph_embs, text_embs_all], dim=1)  # F.dropout()
        fuse_emb2, fuse_logits = self.classifier(fuse_emb)
        ensemb_logits = (all_graph_logits + text_logits_all + fuse_logits) / 3
        gc.collect()
        torch.cuda.empty_cache()
        # return all_graph_embs, text_embs_all, fuse_emb, fuse_emb2, fuse_logits, all_graph_logits, text_logits_all, ensemb_logits, neighbors_features, token_emb_all, neighbors_mask, attention_mask_all
        return all_graph_embs, text_embs_all, fuse_emb, fuse_emb2, fuse_logits, all_graph_logits, text_logits_all, ensemb_logits, None, token_emb_all, None, attention_mask_all

    @torch.no_grad()
    def get_emb_graph2(self, graph):
        all_graph_embs, all_graph_logits = self.gnn(graph.x, graph.edge_index)
        return all_graph_embs, all_graph_logits

    @torch.no_grad()
    def get_emb_graph(self, x, edge_index):
        all_graph_embs, all_graph_logits = self.gnn(x, edge_index)
        all_graph_embs = self.proj_g(all_graph_embs)
        return all_graph_embs, all_graph_logits

    def freeze_bert_layers(self, freeze_layers_count):
        for name, param in self.bert.named_parameters():
            layer_num = self.extract_layer_num(name)
            if layer_num is not None and layer_num < freeze_layers_count:
                param.requires_grad = False
            else:
                param.requires_grad = True

    def extract_layer_num(self, name):
        # Extracts the layer number from parameter name
        # Example: "encoder.layer.0.attention.self.query.weight" -> 0
        import re
        match = re.search(r'layer\.(\d+)\.', name)
        if match:
            return int(match.group(1))
        return None

    def classification_loss(self, logits, labels):
        losses = F.cross_entropy(logits, labels)
        return losses

    def get_loss(self, fuse_logits, text_logits, graph_logits, y, text_emb, graph_emb, batch_neighbors_features,
                 token_emb, batch_graph_mask_outputs, attention_mask, if_contrast_loss=True):

        fuse_loss = self.classification_loss(fuse_logits, y)
        text_loss = self.classification_loss(text_logits, y)
        graph_loss = self.gnn.loss(graph_logits, y)

        if if_contrast_loss:
            batch_neighbors_features = self.neighbors_linear(batch_neighbors_features)  # [num_nodes, num_neighbors, 256]
            contra_loss = self.mm_contra_loss(node_emb_gcn=graph_emb, node_emb_bert=text_emb,
                neighbors_feat=batch_neighbors_features, tokens_feat=token_emb,
                graph_mask_outputs=batch_graph_mask_outputs, text_mask_outputs=attention_mask) * 0.01  # 00001
            assert not torch.isnan(contra_loss), "NaN in contra_loss"
        else:
            contra_loss = torch.tensor(0.0, device=y.device)

        if self.use_uncertainty_weighting:
            loss_text = (1.0 / (2 * torch.exp(self.log_sigma_text))) * text_loss + self.log_sigma_text / 2
            loss_graph = (1.0 / (2 * torch.exp(self.log_sigma_graph))) * graph_loss + self.log_sigma_graph / 2
            loss_fuse = (1.0 / (2 * torch.exp(self.log_sigma_fuse))) * fuse_loss + self.log_sigma_fuse / 2
            loss = loss_text + loss_graph + loss_fuse + contra_loss
        else:
            loss = self.args.weight_loss_fuse * fuse_loss + self.args.weight_loss_text * text_loss + self.args.weight_loss_graph * graph_loss + contra_loss
        return loss, fuse_loss.item(), text_loss.item(), graph_loss.item(), contra_loss.item()
