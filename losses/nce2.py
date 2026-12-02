# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
softmax-based NCE loss, used by this project.
"""
import os.path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from utils.plots import plot_transport_assignment, plot_alignlogit_entry_heatmap
from utils.util import safe_min_max_norm
from .loss import Loss


class ContrastiveLoss(Loss):
    """Contrastive Loss of ours"""

    def __init__(self, sequence_contrast=None, args=None):
        super().__init__()
        self.loss = nn.CrossEntropyLoss()

        # Initialize AlignmentContrastiveLoss if provided
        if sequence_contrast is not None:
            self.sequenceloss = sequence_contrast
        else:
            self.sequenceloss = AlignmentContrastiveLoss(args=args)
        self.args = args

    def log_sinkhorn_iterations(self, Z: torch.Tensor, log_mu: torch.Tensor, log_nu: torch.Tensor) -> torch.Tensor:
        """ Perform Sinkhorn Normalization in Log-space for stability"""
        u, v = torch.zeros_like(log_mu), torch.zeros_like(log_nu)
        for _ in range(self.args.sinkhorn_iterations):
            u = log_mu - torch.logsumexp(Z + v.unsqueeze(0), dim=1)
            v = log_nu - torch.logsumexp(Z + u.unsqueeze(1), dim=0)
        return Z + u.unsqueeze(1) + v.unsqueeze(0)

    @torch.no_grad()
    def log_optimal_transport(self, scores: torch.Tensor) -> torch.Tensor:
        """ Perform Differentiable Optimal Transport in Log-space for stability """
        m, n = scores.shape
        one = scores.new_tensor(1)
        ms, ns = (m * one).to(scores), (n * one).to(scores)

        norm = - (ms + ns).log()
        log_mu = norm.expand(m)
        log_nu = norm.expand(n)

        Z = self.log_sinkhorn_iterations(scores, log_mu, log_nu)
        Z = Z - norm  # multiply probabilities by M+N
        return Z



    def __call__(self, node_emb_gcn, node_emb_bert, neighbors_feat, tokens_feat, graph_mask_outputs, text_mask_outputs, **kwargs):
        """
        Computes the MM Contrastive Loss.
        Args:
            node_emb_gcn (torch.Tensor): GCN extracted node features.
            node_emb_bert (torch.Tensor): BERT extracted text features.
        Returns:
            torch.Tensor: Computed MM contrastive loss.
        """

        assert not torch.isnan(node_emb_gcn).any(), "node_emb_gcn contains NaN"
        assert not torch.isnan(node_emb_bert).any(), "node_emb_bert contains NaN"


        # Sequence contrast loss
        if self.args.sequence_contrast_weight is not None:
            sequence_contrast_loss = self.sequenceloss(node_emb_gcn, node_emb_bert, neighbors_feat, tokens_feat, graph_mask_outputs, text_mask_outputs,**kwargs)
        else:
            sequence_contrast_loss = 0
        assert not torch.isnan(sequence_contrast_loss), "NaN in sequence_contrast_loss"

        #
        logits_per_graph = (node_emb_gcn @ node_emb_bert.t()) / self.args.temperature
        logits_per_text = (node_emb_bert @ node_emb_gcn.t()) / self.args.temperature

        if self.args.sinkhorn_iterations is not None:
            # Faulty Negative Exploitation by optimal transport
            Q = self.log_optimal_transport(logits_per_graph).exp()  # Q
            # if not torch.is_grad_enabled() and not os.path.exists(self.args.fnq_matrix_save_path):
            # if (self.args.saveq == 1) and (not os.path.exists(self.args.fnq_matrix_save_path)):
            if self.args.saveq == 1:
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                print(f"Q.size():{Q.size()}") # [N*N]
                save_path = f"{self.args.fnq_maxtrix_save_path}_{timestamp}.pt"
                torch.save({'Q': Q.exp().cpu(), 'node_emb_gcn': node_emb_gcn.cpu(), 'node_emb_bert': node_emb_bert.cpu()},
                    save_path)
                save_path = f"{self.args.fnq_save_path}_{timestamp}.png"
                plot_transport_assignment(Q.exp().cpu(), save_path=save_path, title="OT Transport Matrix",
                    xticklabels=None, yticklabels=None)
                # cos_sim = torch.nn.functional.cosine_similarity(node_emb_gcn, node_emb_bert, dim=1)
                # save_path = f"{self.args.fnq_save_path}_EmbeddingSimilarityMatrix_{timestamp}.png"
                # plot_transport_assignment(cos_sim, save_path=save_path, title="Embedding Similarity Matrix",
                #     xticklabels=None, yticklabels=None)
            # assert not torch.isinf(Q).any() and not torch.isnan(Q).any(), "Q contains inf or NaN"
            # Rectify the target matrix
            sim_targets = torch.zeros_like(logits_per_graph).to(logits_per_graph.device)
            sim_targets.fill_diagonal_(1)
            sim_v2t_targets = self.args.beta * Q + (1 - self.args.beta) * sim_targets
            sim_t2v_targets = self.args.beta * Q.T + (1 - self.args.beta) * sim_targets
            # Compute loss
            loss_graph = -torch.sum(F.log_softmax(logits_per_graph, dim=1) * sim_v2t_targets, dim=1).mean()
            loss_text = -torch.sum(F.log_softmax(logits_per_text, dim=1) * sim_t2v_targets, dim=1).mean()
        else:
            # Standard
            targets = torch.arange(node_emb_gcn.size(0), dtype=torch.long, device=node_emb_gcn.device)
            loss_graph = self.loss(logits_per_graph, targets)
            loss_text = self.loss(logits_per_text, targets)
       #  Faulty Negative Loss = loss_graph + loss_text
       #  assert not torch.isnan(loss_graph), "NaN in loss_graph"
       #  assert not torch.isnan(loss_text), "NaN in loss_text"

        loss_fn = loss_graph + loss_text
        return self.args.faulty_negative_weight * loss_fn + self.args.sequence_contrast_weight * sequence_contrast_loss



class AlignmentContrastiveLoss(Loss):
    def __init__(self,args=None):
        super().__init__()
        self.args = args
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / args.logit_scale_init))  # learnable temperature


        assert args.num_nodes % args.num_g == 0, "num_nodes_per_subgraph must be divisible by num_subgraph"
        self.loss = nn.CrossEntropyLoss()

    def __call__(self, node_emb_gcn, node_emb_bert, graph_feat, text_feat, graph_mask_outputs, text_mask_outputs, **kwargs):
        """
        The resulting tensor, with shape [n, i, m, j], holds the dot products (i.e. cosine similarities after normalization) between every token and every graph neighbor across nodes.
        n – the number of nodes,
        i – the token index within a node’s text,
        m – again the node index (when comparing a given text against graph features),
        j – the neighbor index from the graph.
        """
        # fine
        # graph_feat = neighbors_feat  # [num_nodes, num_neighbors, dim]
        # text_feat = tokens_feat  # [num_nodes, sequence_length, dim]
        # 检查是否存在 NaN 或 inf
        assert not torch.any(torch.isnan(graph_feat))
        assert not torch.any(torch.isinf(graph_feat))
        # graph_feat = graph_feat / graph_feat.norm(dim=-1, keepdim=True)
        #
        # text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
        graph_feat = F.normalize(graph_feat, p=2, dim=-1)
        assert not torch.isnan(graph_feat).any(), "NaN in graph_feat"
        text_feat = F.normalize(text_feat, p=2, dim=1)
        assert not torch.isnan(text_feat).any(), "NaN in text_feat"

        retrieve_logits = torch.einsum('nid,mjd->nimj', text_feat, graph_feat)  # Computing Pairwise Similarity
        retrieve_logits = retrieve_logits.permute(0, 2, 1, 3)  # [n, m, sequence_length, num_neighbors]
        text_mask = text_mask_outputs.unsqueeze(1).unsqueeze(-1)  # [n, 1, sequence_length, 1]
        graph_mask = graph_mask_outputs.unsqueeze(0).unsqueeze(2)
        retrieve_logits = retrieve_logits * text_mask * graph_mask
        assert not torch.isnan(retrieve_logits).any(), "NaN in retrieve_logits"
        #
        t2v_logits = (retrieve_logits / self.args.alpha_lse).exp()
        t2v_logits = torch.sum(t2v_logits, dim=3)
        t2v_logits = torch.log(t2v_logits) * self.args.alpha_lse
        # t2v_logits = torch.logsumexp(retrieve_logits / self.args.alpha_lse, dim=3) * self.args.alpha_lse  # 结果 shape: [n, m, seq_len]
        t2v_logits = t2v_logits.sum(dim=2) / (text_mask_outputs.sum(-1).unsqueeze(1))
        t2v_logits = (t2v_logits - torch.min(t2v_logits)) / (torch.max(t2v_logits) - torch.min(t2v_logits))
        assert not torch.isnan(t2v_logits).any(), "NaN in t2v_logits"

        v2t_logits = (retrieve_logits / self.args.alpha_lse).exp()
        v2t_logits = torch.sum(v2t_logits, dim=2)
        v2t_logits = torch.log(v2t_logits) * self.args.alpha_lse
        # v2t_logits = torch.logsumexp(retrieve_logits / self.args.alpha_lse, dim=2) * self.args.alpha_lse  # [n, m, num_neigh]
        v2t_logits = v2t_logits.sum(dim=2) / (graph_mask_outputs.sum(-1).unsqueeze(0))
        v2t_logits = (v2t_logits - torch.min(v2t_logits)) / (torch.max(v2t_logits) - torch.min(v2t_logits))
        logsum_logits = (v2t_logits + t2v_logits) / 2

        # coarse (global)
        node_emb_gcn_norm = node_emb_gcn / node_emb_gcn.norm(dim=-1, keepdim=True)
        node_emb_bert_norm = node_emb_bert / node_emb_bert.norm(dim=-1, keepdim=True)
        node_logit = torch.mm(node_emb_bert_norm, node_emb_gcn_norm.T)
        node_logit = safe_min_max_norm(node_logit)
        assert not torch.isnan(node_logit).any(), "NaN in node_logit"

        ## fusion fine and coarse similarity
        node_logit = (self.args.fusion_weight * node_logit + logsum_logits) / (self.args.fusion_weight + 1)

        assert not torch.isnan(node_logit).any(), "NaN in node_logit"
        long_graph_size = node_emb_bert.shape[0] // self.args.num_g
        if self.args.prompt_ratio is not None:
            prompt_token_node, _ = torch.kthvalue(torch.diag(node_logit), int(self.args.prompt_ratio * node_emb_bert.shape[0]))
        else:
            prompt_token_node = None
        assert not torch.isnan(prompt_token_node), "NaN in prompt_token_node"

        distance = node_logit.view(long_graph_size, self.args.num_g, long_graph_size, self.args.num_g).transpose(1, 2).reshape(-1, self.args.num_g, self.args.num_g)
        # print("distance min:", distance.min().item())
        # print("distance max:", distance.max().item())
        assert not torch.isnan(distance).any(), "NaN in distance"

        logits_prompt = self.calculate_graph_logits(distance, prompt_token_node, long_graph_size) #
        targets = torch.arange(logits_prompt.size(0), dtype=torch.long, device=logits_prompt.device)

        loss_t = self.loss(logits_prompt, targets)
        assert not torch.isnan(loss_t), "NaN in loss_t"

        loss_v = self.loss(logits_prompt.T, targets)
        assert not torch.isnan(loss_v), "NaN in loss_v"

        return loss_t + loss_v

    def log_sinkhorn_iterations(self, Z: torch.Tensor, log_mu: torch.Tensor, log_nu: torch.Tensor) -> torch.Tensor:
        """ Perform Sinkhorn Normalization in Log-space for stability"""
        u, v = torch.zeros_like(log_mu), torch.zeros_like(log_nu)
        for _ in range(self.args.sinkhorn_iterations):
            u = log_mu - torch.logsumexp(Z + v.unsqueeze(1), dim=2)
            v = log_nu - torch.logsumexp(Z + u.unsqueeze(2), dim=1)
        return Z + u.unsqueeze(2) + v.unsqueeze(1)

    @torch.no_grad()
    def log_optimal_transport_prompt(self, scores: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        """
        Perform Differentiable Optimal Transport in Log-space for stability, with prompt vectors

        Args:
            scores (torch.Tensor): Similarity matrix.
            P (torch.Tensor): Value of prompt vectors.

        Returns:
            torch.Tensor: Transport assignment matrix (log probabilities).
        """
        b, m, n = scores.shape
        one = scores.new_tensor(1)
        ms, ns = (m * one).to(scores), (n * one).to(scores)

        bins0 = P.expand(b, m, 1)
        bins1 = P.expand(b, 1, n)
        P_expanded = P.expand(b, 1, 1)

        # Append the prompt vectors to the scores matrix
        couplings = torch.cat([
            torch.cat([scores, bins0], dim=-1),
            torch.cat([bins1, P_expanded], dim=-1)
        ], dim=1
        )

        norm = - (ms + ns).log()
        log_mu = torch.cat([norm.expand(m), (ns.log() + norm).unsqueeze(0)], dim=0)
        log_nu = torch.cat([norm.expand(n), (ms.log() + norm).unsqueeze(0)], dim=0)
        log_mu = log_mu[None].expand(b, -1)
        log_nu = log_nu[None].expand(b, -1)

        Z = self.log_sinkhorn_iterations(couplings, log_mu, log_nu)
        print("couplings.min(): ", couplings.min(),couplings.max())
        Z = Z - norm  # Multiply probabilities by M+N

        # Remove the prompt vectors from the OT assignment matrix
        Z = Z[:, :m, :n]


        # === 只在推理 (eval) + 打开可视化开关时落盘一次 ===
        # if (not torch.is_grad_enabled()) and not os.path.exists(self.args.alighq_matrix_save_path):
        if self.args.saveq == 1 : #and not os.path.exists(self.args.alighq_matrix_save_path):
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            torch.save(Z.exp().cpu(), self.args.alighq_matrix_save_path)
            # plot_transport_assignment(Q.exp().cpu(), save_path=self.args.fnq_save_path, title="OT Transport Matrix",
            #     xticklabels=None, yticklabels=None)
            save_path =f"{self.args.alighq_save_path}_{timestamp}.png"
            plot_alignlogit_entry_heatmap(align_logit=Z.exp().cpu(), save_path=save_path)
        return Z

    def calculate_graph_logits(self, distance, prompt_token, long_graph_size):
        """
        Output logits of graph-paragraph similarity matrix.
        Args:
            distance (torch.Tensor): node-caption similarity matrix.
            prompt_token (torch.Tensor): Value of the prompt .
            long_graph_size (int): Number of graph nodes per sequence.
        Returns:
            torch.Tensor: Logits for graph-paragraph similarity.
        """
        with torch.no_grad():
            self.logit_scale.clamp_(0, 4.6052)  # $\tau$ between 0.01, 1
        # if self.args.prompt_ratio is not None:
        align_logit = self.log_optimal_transport_prompt(distance / self.args.scale, prompt_token / self.args.scale) # Re-align node with caption through optimal transport
        mass = align_logit.exp().sum(dim=[1, 2], keepdim=True)  # Compute moving mass of optimal transport for each graph-paragraph pair
        total_mass = self.args.num_g
        align_logit = align_logit.exp() * (total_mass / mass)  # Keep the mass of each graph-paragraph pair the same
        # print("align_logit = align_logit.exp() * (total_mass / mass):", align_logit.min().item(), align_logit.max().item(), align_logit.mean().item())
        # Accumulate the similarity scores of node-caption pairs to obtain the graph-paragraph logits
        logits_prompt = self.logit_scale.exp() * torch.sum(align_logit * distance, dim=[1, 2]).view(long_graph_size, -1)
        return logits_prompt