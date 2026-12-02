import logging
import os
import re

from utils.util import load_model

def try_find_existing_file(base_dir, candidates):
    for name in candidates:
        path = os.path.join(base_dir, name)
        if os.path.exists(path):
            return path
    return os.path.join(base_dir, candidates[-1])  # fallback: 最后一个默认
def build_extra(args):
    suffix = ""
    if getattr(args, 'perturb_edge_num', 0) != 0:
        suffix += f"_edgenum{args.perturb_edge_num}"
    if getattr(args, 'perturb_node_p', 0) != 0:
        suffix += f"_nodep{args.perturb_node_p}"
    if getattr(args, 'perturb_word_p', 0) != 0:
        suffix += f"_perturbwordp{args.perturb_word_p}"
    # if args.perturb_node_p == 0.0 and args.data_name =='amazon_ratings':
    #     suffix += f"_nodep{args.perturb_node_p}_perturbwordp{args.perturb_word_p}"
    return suffix


def format_common_suffix(args, seed, extra=""):
    # return f"{args.bert_name}_{args.gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}{extra}"

    return f"{args.bert_name}_{args.gnn_name}_gdim{args.gnn_hidden_dim}_seed{seed}{extra}"


def initialize_paths_all(args, seed, fuse_way="concat", unsupervised=False):
    args.seed = seed
    use_pe = args.use_pe
    extra = build_extra(args)

    # f"{args.bert_name}_{args.gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}{extra}"
    prefix = f"res/{args.data_name}/pe{use_pe}"
    all_prefix = f"{prefix}_add" if fuse_way == "add" else prefix
    if unsupervised:
        all_prefix += "_unsupervised"
    full_suffix = f"{args.bert_name}_{args.gnn_name}_gdim{args.gnn_hidden_dim}_seed{seed}{extra}" #format_common_suffix(args, seed, extra)

    args.gcn_statedict_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/ft_{args.gnn_name.lower()}_dim{args.gnn_hidden_dim}_seed{seed}_dropout{args.dropout:.1f}.pth")

    # if os.path.exists(os.path.join(args.current_dir,
    #         f"{prefix}_tokens_{args.bert_name}_maxlength{args.max_length}{extra}.pt")):
    #     args.token_file = os.path.join(args.current_dir,
    #         f"{prefix}_tokens_{args.bert_name}_maxlength{args.max_length}{extra}.pt")
    # elif os.path.exists(os.path.join(args.current_dir,
    #         f"tokens_{prefix}_{args.bert_name}_maxlength{args.max_length}{extra}.pt")):
    #     args.token_file = os.path.join(args.current_dir,
    #         f"tokens_{prefix}_{args.bert_name}_maxlength{args.max_length}{extra}.pt")
    # elif os.path.exists(
    #         os.path.join(args.current_dir, f"tokens_{prefix}_{args.bert_name}_ml{args.max_length}{extra}.pt")):
    #     args.token_file = os.path.join(args.current_dir,
    #         f"tokens_{prefix}_{args.bert_name}_ml{args.max_length}{extra}.pt")
    # else:
    #     args.token_file = os.path.join(args.current_dir,
    #         f"tokens_{prefix}_{args.bert_name}_ml{args.max_length}{extra}.pt")
    # ==== token file ====
    token_patterns = [
        f"{prefix}_tokens_{args.bert_name}_maxlength{args.max_length}{extra}.pt",
        f"tokens_{prefix}_{args.bert_name}_maxlength{args.max_length}{extra}.pt",
        f"tokens_{prefix}_{args.bert_name}_ml{args.max_length}{extra}.pt",
        f"{prefix}_tokens_{args.bert_name}_ml{args.max_length}{extra}.pt",
    ]
    args.token_file = try_find_existing_file(args.current_dir, token_patterns)

    # ==== finetune BERT ====
    bert_patterns = [
        f"{prefix}_finetune_{args.bert_name}_bs{args.batch_size}_ml{args.max_length}_seed{seed}{extra}.pth",
        f"{prefix}_finetune_{args.bert_name}_ml{args.max_length}_seed{seed}{extra}.pth",
        f"{prefix}_finetune_{args.bert_name}_seed{seed}{extra}.pth",
        f"{prefix}_finetune_{args.bert_name}_maxlength{args.max_length}_seed{seed}{extra}.pth",
        f"{prefix}_finetune_{args.bert_name}_ml{args.max_length}_seed{seed}{extra}.pth",  # fallback
        ]
    args.bert_statedict_path = try_find_existing_file(args.current_dir, bert_patterns)


    args.new_bert_statedict_path = os.path.join(args.current_dir,
        f"{prefix}_correct_finetune_{args.bert_name}_ml{args.max_length}_seed{seed}{extra}.pth")
    args.new_new_bert_statedict_path = os.path.join(args.current_dir,
        f"{prefix}_finetune_{args.bert_name}_ml{args.max_length}_seed{seed}{extra}.pth")
    # args.gcn_statedict_path = os.path.join(args.current_dir, f"{prefix}_ft_{args.gnn_name.lower()}_dim{args.gnn_hidden_dim}_seed{seed}_dropout{args.dropout:.1f}.pth")

    args.checkpoint_path = os.path.join(args.current_dir, f"{all_prefix}_checkpoint_{full_suffix}.pth.tar")
    args.best_model_save_path = os.path.join(args.current_dir, f"{all_prefix}_best_model_{full_suffix}.pth")

    # for modality in ["text", "graph", "fuse"]:
    #     setattr(args, f"infer_{modality}_emb_save_path", os.path.join(args.current_dir, f"{prefix}_infer_{modality}_emb_{full_suffix}.pt"))
    #     setattr(args, f"infer_{modality}_logits_save_path", os.path.join(args.current_dir, f"{prefix}_infer_{modality}_logits_{full_suffix}.pt"))
    #     setattr(args, f"{modality}_infer_emb_tsne_path", os.path.join(args.current_dir, f"{prefix}_{modality}_infer_emb_tsne_path_{full_suffix}.pdf"))

    # best emb & logits
    args.alighq_save_path = os.path.join(args.current_dir, f"{all_prefix}_alighq_{full_suffix}.png")
    args.alighq_matrix_save_path = os.path.join(args.current_dir, f"{all_prefix}_alighq_matrix_{full_suffix}.pt")
    args.fnq_maxtrix_save_path = os.path.join(args.current_dir, f"{all_prefix}_fnq_matrix_{full_suffix}.pt")
    args.fnq_save_path = os.path.join(args.current_dir, f"{all_prefix}_fnq_{full_suffix}.png")
    args.best_emb_save_path = os.path.join(args.current_dir, f"{all_prefix}_best_infer_emb_{full_suffix}.pt")
    args.best_logits_save_path = os.path.join(args.current_dir, f"{all_prefix}_best_infer_logits_{full_suffix}.pt")
    args.best_emb_tsne_path = os.path.join(args.current_dir, f"{all_prefix}_best_infer_emb_tsne_{full_suffix}.pdf")
    args.best_logits_tsne_path = os.path.join(args.current_dir,
        f"{all_prefix}_best_infer_logits_tsne_{full_suffix}.pdf")

    os.makedirs(os.path.dirname(args.best_emb_save_path), exist_ok=True)

    return args


def initialize_paths(args, seed):
    bert_name = args.bert_name
    gnn_name = args.gnn_name

    use_pe = args.use_pe
    args.token_file = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_tokens_{bert_name}_maxlength{args.max_length}.pt")
    args.bert_statedict_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_finetune_{bert_name}_bs{args.batch_size}_ml{args.max_length}_seed{seed}.pth")
    # args.new_bert_statedict_path = os.path.join(args.current_dir, f"res/{args.data_name}/correct_pe_finetune_{bert_name}_bs{args.batch_size}_ml{args.max_length}_seed{seed}.pth")
    args.gcn_statedict_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/ft_{gnn_name}_dim{args.gnn_hidden_dim}_seed{seed}_dropout{args.dropout:.1f}.pth")
    args.checkpoint_path = os.path.join(args.current_dir,
        f'res/{args.data_name}/pe{use_pe}_checkpoint_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}.pth')
    args.use_pe = use_pe
    args.bert_name = args.bert_name
    args.gnn_name = args.gnn_name
    args.seed = seed
    args.infer_text_emb_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_infer_text_emb_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}.pt")
    args.infer_text_logits_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_infer_text_logits_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}.pt")
    args.infer_graph_emb_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_infer_graph_emb_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}.pt")
    args.infer_graph_logits_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_infer_graph_logits_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}.pt")
    # _wcontrast{args.w_contrast}_sequencecontrastweight{args.sequence_contrast_weight}
    args.best_model_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_best_model_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}.pth")
    args.infer_fuse_emb_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_infer_fuse_emb_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}.pt")
    args.infer_fuse_logits_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_infer_fuse_logits_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}.pt")
    args.fuse_infer_emb_tsne_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_fuse_infer_emb_tsne_path_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}.pdf")
    args.text_infer_emb_tsne_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_text_infer_emb_tsne_path_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}.pdf")
    args.graph_infer_emb_tsne_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_graph_infer_emb_tsne_path_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}.pdf")

    args.best_emb_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_best_infer_emb_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}.pt")
    args.best_logits_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_best_infer_logits_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}.pt")

    args.best_emb_tsne_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_best_infer_emb_tsne_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}.pdf")
    args.best_logits_tsne_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_best_infer_logits_tsne_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}.pdf")

    return args


def initialize_paths_perturb_edge(args, seed):
    bert_name = args.bert_name
    gnn_name = args.gnn_name
    args.seed = seed
    use_pe = args.use_pe

    args.token_file = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_tokens_{bert_name}_maxlength{args.max_length}_edgenum{args.perturb_edge_num}.pt")
    args.bert_statedict_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe_finetune_{bert_name}_bs{args.batch_size}_ml{args.max_length}_seed{seed}_edgenum{args.perturb_edge_num}.pth")
    args.new_bert_statedict_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/correct_pe_finetune_{bert_name}_bs{args.batch_size}_ml{args.max_length}_seed{seed}_edgenum{args.perturb_edge_num}.pth")
    args.gcn_statedict_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/ft_{gnn_name}_dim{args.gnn_hidden_dim}_seed{seed}_dropout{args.dropout:.1f}.pth")

    args.checkpoint_path = os.path.join(args.current_dir,
        f'res/{args.data_name}/pe{use_pe}_checkpoint_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_edgenum{args.perturb_edge_num}.pth')
    args.best_model_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_best_model_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_edgep{args.perturb_edge_num}_edgenum{args.perturb_edge_num}.pth")

    args.infer_text_emb_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_infer_text_emb_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_edgenum{args.perturb_edge_num}.pt")
    args.infer_text_logits_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_infer_text_logits_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_edgenum{args.perturb_edge_num}.pt")
    args.infer_graph_emb_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_infer_graph_emb_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_edgenum{args.perturb_edge_num}.pt")
    args.infer_graph_logits_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_infer_graph_logits_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_edgenum{args.perturb_edge_num}.pt")
    # _wcontrast{args.w_contrast}_sequencecontrastweight{args.sequence_contrast_weight}
    args.infer_fuse_emb_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_infer_fuse_emb_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_edgenum{args.perturb_edge_num}.pt")
    args.infer_fuse_logits_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_infer_fuse_logits_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_edgenum{args.perturb_edge_num}.pt")
    args.fuse_infer_emb_tsne_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_fuse_infer_emb_tsne_path_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_edgenum{args.perturb_edge_num}.pdf")
    args.text_infer_emb_tsne_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_text_infer_emb_tsne_path_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_edgenum{args.perturb_edge_num}.pdf")
    args.graph_infer_emb_tsne_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_graph_infer_emb_tsne_path_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_edgenum{args.perturb_edge_num}.pdf")
    args.best_emb_tsne_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_best_infer_emb_tsne_path_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_edgenum{args.perturb_edge_num}.pdf")

    return args


def initialize_paths_perturb(args, seed):
    # if args.perturb_node_p == 0 and args.perturb_word_p == 0 and args.perturb_edge_num == 0:
    #     initialize_paths(args, seed)
    # elif args.perturb_edge_num != 0:
    #     initialize_paths_perturb_edge(args, seed)
    # else:
    bert_name = args.bert_name
    gnn_name = args.gnn_name
    args.seed = seed
    use_pe = args.use_pe

    args.token_file = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_tokens_{bert_name}_maxlength{args.max_length}_nodep{args.perturb_node_p}_perturbwordp{args.perturb_word_p}.pt")
    args.bert_statedict_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe_finetune_{bert_name}_bs{args.batch_size}_ml{args.max_length}_seed{seed}_nodep{args.perturb_node_p}_perturbwordp{args.perturb_word_p}.pth")
    args.new_bert_statedict_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/correct_pe_finetune_{bert_name}_bs{args.batch_size}_ml{args.max_length}_seed{seed}_nodep{args.perturb_node_p}_perturbwordp{args.perturb_word_p}.pth")
    args.gcn_statedict_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/ft_{gnn_name}_dim{args.gnn_hidden_dim}_seed{seed}_dropout{args.dropout:.1f}.pth")

    args.checkpoint_path = os.path.join(args.current_dir,
        f'res/{args.data_name}/pe{use_pe}_checkpoint_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_nodep{args.perturb_node_p}_perturbwordp{args.perturb_word_p}.pth')
    args.best_model_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_best_model_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_nodep{args.perturb_node_p}_perturbwordp{args.perturb_word_p}.pth")

    args.infer_text_emb_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_infer_text_emb_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_nodep{args.perturb_node_p}_perturbwordp{args.perturb_word_p}.pt")
    args.infer_text_logits_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_infer_text_logits_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_nodep{args.perturb_node_p}_perturbwordp{args.perturb_word_p}.pt")
    args.infer_graph_emb_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_infer_graph_emb_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_nodep{args.perturb_node_p}_perturbwordp{args.perturb_word_p}.pt")
    args.infer_graph_logits_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_infer_graph_logits_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_nodep{args.perturb_node_p}_perturbwordp{args.perturb_word_p}.pt")
    # _wcontrast{args.w_contrast}_sequencecontrastweight{args.sequence_contrast_weight}
    args.infer_fuse_emb_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_infer_fuse_emb_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_nodep{args.perturb_node_p}_perturbwordp{args.perturb_word_p}.pt")
    args.infer_fuse_logits_save_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_infer_fuse_logits_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_nodep{args.perturb_node_p}_perturbwordp{args.perturb_word_p}.pt")
    args.fuse_infer_emb_tsne_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_fuse_infer_emb_tsne_path_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_nodep{args.perturb_node_p}_perturbwordp{args.perturb_word_p}.pdf")
    args.text_infer_emb_tsne_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_text_infer_emb_tsne_path_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_nodep{args.perturb_node_p}_perturbwordp{args.perturb_word_p}.pdf")
    args.graph_infer_emb_tsne_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_graph_infer_emb_tsne_path_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_nodep{args.perturb_node_p}_perturbwordp{args.perturb_word_p}.pdf")
    args.best_emb_tsne_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_best_infer_emb_tsne_path_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_nodep{args.perturb_node_p}_perturbwordp{args.perturb_word_p}.pdf")
    args.best_logits_tsne_path = os.path.join(args.current_dir,
        f"res/{args.data_name}/pe{use_pe}_best_infer_logits_tsne_path_{bert_name}_{gnn_name}_bs{args.batch_size}_gdim{args.gnn_hidden_dim}_drop{args.dropout:.1f}_seed{seed}_nodep{args.perturb_node_p}_perturbwordp{args.perturb_word_p}.pdf")
    return args

def find_bert_path(args):
    import torch
    from utils.util import correct_ddpbert_statedict_forload
    # print(args.new_bert_statedict_path)
    # print(args.bert_statedict_path)
    # D:\AAAAA\code\tags\res / cornell / peTrue_correct_finetune_distilbert_ml256_seed0.pth
    # D:\AAAAA\code\tags\res / cornell / peTrue_finetune_distilbert_bs256_ml256_seed0.pth
    if os.path.exists(args.new_bert_statedict_path) and os.path.isdir(args.new_bert_statedict_path):
        return args.new_bert_statedict_path
    elif os.path.isdir(args.bert_statedict_path):
        return args.bert_statedict_path
    elif os.path.exists(args.new_new_bert_statedict_path) and os.path.isdir(args.new_new_bert_statedict_path):
        return args.new_new_bert_statedict_path
    else:
        return None

def load_bert_path(args):
    import torch
    from utils.util import correct_ddpbert_statedict_forload
    print(args.new_bert_statedict_path)
    print(args.bert_statedict_path)

    if os.path.exists(args.new_bert_statedict_path):
        # logging.info(f"load_state_dict: {args.new_bert_statedict_path}.")
        # model.bert.load_state_dict(torch.load(args.new_bert_statedict_path, map_location=args.device))
        pass
    elif os.path.exists(args.bert_statedict_path):
        # logging.info(f"Using statedict_path: {args.bert_statedict_path}.")
        correct_bert_statedict = correct_ddpbert_statedict_forload(args.bert_statedict_path, args.device)
        torch.save(correct_bert_statedict, args.new_bert_statedict_path)
    else:
        return None
    return args.new_bert_statedict_path


def load_models(args, model):
    # ALL
    # if os.path.exists(args.best_model_save_path):
    #     logging.info(f"Exists.")
    #     return 0

    # BERT
    bert_path = find_bert_path(args)
    if bert_path is not None and os.path.isdir(bert_path):
        print(f"path dir :{bert_path}")
        pass
    else:
        import torch
        path = load_bert_path(args)
        print(f"path:{path}")
        if path:
            model.bert.load_state_dict(torch.load(path, map_location=args.device))
        # if os.path.exists(args.new_bert_statedict_path):
        #     logging.info(f"load_state_dict: {args.new_bert_statedict_path}.")
        #     model.bert.load_state_dict(torch.load(args.new_bert_statedict_path, map_location=args.device))
        # elif os.path.exists(args.bert_statedict_path):
        #     logging.info(f"Using statedict_path: {args.bert_statedict_path}.")
        #     correct_bert_statedict = correct_ddpbert_statedict_forload(args.bert_statedict_path, args.device)
        #     torch.save(correct_bert_statedict, args.new_bert_statedict_path)
        #     model.bert.load_state_dict(correct_bert_statedict)
        # else:
        #     args.bert_statedict_path = os.path.join(args.current_dir, f"res/{args.data_name}/pe{args.use_pe}_finetune_{args.bert_name}_bs{args.batch_size}_ml{args.max_length}_seed{args.seed}.pth")
        #     args.new_bert_statedict_path = os.path.join(args.current_dir, f"res/{args.data_name}/correct_pe{args.use_pe}_finetune_{args.bert_name}_bs{args.batch_size}_ml{args.max_length}_seed{args.seed}.pth")
        #     if os.path.exists(args.bert_statedict_path):
        #         logging.info(f"Using statedict_path: {args.bert_statedict_path}.")
        #         new_bert_statedict_path = correct_ddpbert_statedict_forload(args.bert_statedict_path, device)
        #         torch.save(new_bert_statedict_path, args.new_bert_statedict_path)
        #         model.bert.load_state_dict(new_bert_statedict_path)
        else:
            print(f"No pretrained model found at {args.bert_statedict_path}.")
            return 0

    # GNN
    if not os.path.exists(args.gcn_statedict_path):
        print(f"No pretrained GCN model found at {args.gcn_statedict_path}.")
        return 0
    # print(f"load_state_dict: {args.gcn_statedict_path}.")
    model.gnn = load_model(args.gcn_statedict_path, model.gnn)
    return 1


# def generate_save_paths_ftbert(base_dir, data_name, model_name, use_pe, max_length, batch_size, seed, learning_rate,
#                         warmup_ratio):
#     """统一生成所有存储路径"""
#     file_prefix = f"pe{use_pe}_{model_name}_maxlength{max_length}_bs{batch_size}_seed{seed}_lr{learning_rate}_wr{warmup_ratio}"
#     res_dir = os.path.join(base_dir, "res", data_name)
#     os.makedirs(res_dir, exist_ok=True)
#
#     paths = {"token_file": os.path.join(res_dir, f"{file_prefix}_tokens.pt"),
#              "statedict_path": os.path.join(res_dir, f"finetune_{file_prefix}.pth"),
#              "checkpoint_path": os.path.join(res_dir, f"ckpt_{file_prefix}.pth.tar"),
#              "embedding_logits_path": os.path.join(res_dir, f"emb_{file_prefix}.pt"),
#              "embedding_tsne_path": os.path.join(res_dir, f"embtsne_{file_prefix}.pdf"), }
#     return paths


def generate_save_paths_ftbert(base_dir, data_name, model_name, use_pe, max_length, batch_size, seed, learning_rate,
                               warmup_ratio):
    """统一生成所有存储路径"""
    # file_prefix = f"pe{use_pe}_finetune_{model_name}_bs{batch_size}_ml{max_length}_seed{seed}" # _lr{learning_rate}_wr{warmup_ratio}
    file_prefix = f"pe{use_pe}_finetune_{model_name}_ml{max_length}_seed{seed}"  # _lr{learning_rate}_wr{warmup_ratio}
    res_dir = os.path.join(base_dir, "res", data_name)
    os.makedirs(res_dir, exist_ok=True)

    paths = {"token_file": os.path.join(res_dir, f"tokens_{file_prefix}.pt"),
             "statedict_path": os.path.join(res_dir, f"{file_prefix}.pth"),
             "checkpoint_path": os.path.join(res_dir, f"ckpt_{file_prefix}.pth.tar"),
             "embedding_logits_path": os.path.join(res_dir, f"emb_{file_prefix}.pt"),
             "embedding_tsne_path": os.path.join(res_dir, f"embtsne_{file_prefix}.pdf"), }
    return paths
