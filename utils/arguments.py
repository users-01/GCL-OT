import argparse
import logging
import os

import torch

from utils.util import str2bool


def get_default_current_dir():
    # return os.path.dirname(__file__) if '__file__' in globals() else os.getcwd()
    base_dir = os.path.dirname(__file__) if '__file__' in globals() else os.getcwd()
    return os.path.abspath(os.path.join(base_dir, ".."))

parser = argparse.ArgumentParser("GCL-OT")

### Dataset Args
parser.add_argument("--data_name", default="wisconsin", type=str, help="Name of dataset") # cora amazon_ratings texas, cornell,wisconsin
# parser.add_argument("--dataset_directory", type=str, help="Directory to save datasets", default="dataset")
# parser.add_argument("--checkpoint_directory", type=str, help="Directory to save checkpoints", default="checkpoint")

### Preprocessing Args
parser.add_argument('--use_pe', type=str2bool, default=True, help='Whether to use PE')
parser.add_argument("--max_length", default=256, type=int)
parser.add_argument("--perturb_edge_num", default=0.0, type=float, help="number of disturbed edges") # [-num_edges,num_edges]
parser.add_argument("--perturb_edge_p", default=0.0, type=float, help="percentage of disturbed edges") # [-1,1]
parser.add_argument("--perturb_node_p", default=0.0, type=float, help="percentage of disturbed nodes") # [-1,1]
parser.add_argument("--perturb_word_p", default=0.0, type=float, help="percentage of disturbed words in a node text") # [-1,1]

### Model Args
parser.add_argument("--gnn_name", default="GCN", type=str, help="GNN model type")
parser.add_argument("--num_layers", default=2, type=int, help="Number of GNN layers")
parser.add_argument("--gnn_hidden_dim", default=768, type=int, help="Hidden dimension of GNN model")
parser.add_argument("--num_neighbors", default=[-1, -1], nargs='+', type=int)
parser.add_argument("--num_heads", default=8, type=int, help="Attention head Number of GAT")
parser.add_argument("--max_neighbors", default=3, type=int)
parser.add_argument("--bert_name", default="distilbert", type=str, help="PLM model type")
parser.add_argument("--freeze_layers_count", default=3, type=int)
parser.add_argument("--bert_hidden_dim", default=768, type=int, help="Hidden dimension of PLM model")
parser.add_argument("--dropout", default=0.0, type=float, help="Feature dropout")
parser.add_argument("--fuse_way", default="add", type=str, help="fuse_way") # "add"
parser.add_argument("--embw", default=0.5, type=float) # if fuse_way == "add"
parser.add_argument('--learn_embw', type=str2bool, default=True, help='Whether to learn embedding fusion weight') # if fuse_way == "add"
parser.add_argument("--num_g", default=1, type=int, help="Number of graphs/subgraphs in contrastive loss") #
parser.add_argument("--temperature", default=0.07, type=float)
parser.add_argument("--scale", default=0.1, type=float)
parser.add_argument("--alpha_lse", default=0.4, type=float)
parser.add_argument("--prompt_ratio", default=0.1, type=float, help="select the bottom x% similarity as p")
parser.add_argument("--sequence_contrast_weight", default=1.0, type=float)
parser.add_argument("--logit_scale_init", default=0.07, type=float)
parser.add_argument("--beta", default=0.3, type=float)
parser.add_argument("--sinkhorn_iterations", default=30, type=int)
parser.add_argument('--use_uncertainty_weighting', type=str2bool, default=True, help='Whether to use use_uncertainty_weighting')
parser.add_argument("--fusion_weight", default=1.0, type=float)
parser.add_argument("--faulty_negative_weight", default=1.0, type=float)
parser.add_argument("--weight_loss_graph", default=0.5, type=float)
parser.add_argument("--weight_loss_text", default=1.0, type=float)
parser.add_argument("--weight_loss_fuse", default=1.0, type=float)
parser.add_argument("--weight_loss_contrast", default=1.0, type=float)
parser.add_argument('--ot_impl', type=str, default='full',
                    choices=["",'full','sinkhorn', 'wasserstein', 'gromov_wasserstein', 'fused_gromov_wasserstein', 'entropic_gromov_wasserstein', 'coot',"lowrank_sinkhorn_torch2jax"],
                    help='Choose Sinkhorn variant implemented in lcn')
parser.add_argument('--nystrom_rank', type=int, default=512,
                    help='Number of Nyström landmarks k')
parser.add_argument('--lcn_neighbors', type=int, default=32,
                    help='Number of local neighbours s for LCN correction')

### Training Args
# parser.add_argument("--use_optuna", action='store_true', default=False)
parser.add_argument("--num_runs", type=int, help="Max number of runs", default=10)
parser.add_argument("--epochs", default=1000, type=int)
parser.add_argument("--patience", type=int, help="Patience for early stopping", default=20)
parser.add_argument("--accumulation_steps", type=int, help="Num of accumulation_steps", default=20)
parser.add_argument("--batch_size", default=512, type=int) # 256 for little data
parser.add_argument("--bert_batch_size", default=512, type=int)
parser.add_argument("--subgraphdataloader_batchsize", default=2048, type=int)
parser.add_argument("--weight_decay", default=0, type=float) #5e-4
parser.add_argument("--bert_lr", default=2e-5, type=float)
parser.add_argument("--gnn_lr", default=1e-2, type=float)
parser.add_argument("--warmup_ratio", type=float, help="warmup_ratio", default=0.1)
parser.add_argument("--num_workers", type=int, help="Num of workers for the dataloader", default=0)
parser.add_argument('--use_optuna', type=str2bool, default=False, help='Whether to use Optuna')

### System Args
parser.add_argument("--current_dir", type=str, default=get_default_current_dir(), help="Current working directory.")
# parser.add_argument("--use_best_hyperparams", action="store_true", default=False)
parser.add_argument("--use_best_hyperparams", type=str2bool, default=False, help='Whether to use best hyperparams')
parser.add_argument("--gpu_idx", type=int, help="Indexes of gpu to run program on", default=0)
parser.add_argument("--log", type=str, help="Log Level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
# parser.add_argument("--profiler", action="store_true")
parser.add_argument("--profiler", type=str2bool, default=False, help='Whether to use profiler')
# parser.add_argument("--use_wandb", action='store_true', default=False, help="If use wandb to log training log.")
parser.add_argument('--use_wandb', type=str2bool, default=False, help='Whether to use wandb for logging')
# parser.add_argument("--do_tsne", action='store_true', default=True, help="If do_tsne.")\
parser.add_argument('--do_tsne', type=str2bool, default=True, help='Whether to perform t-SNE')
parser.add_argument("--wandb_group", type=str, default=None, help="WandB experiment group name.")


args = parser.parse_args()
if args.num_runs < 1 or args.epochs < 1:
    parser.error("--num_runs and --epochs must be positive")
args.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

logger = logging.getLogger(__name__)
logger.setLevel(level=getattr(logging, args.log.upper(), None))
