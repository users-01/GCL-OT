import logging
import os

import numpy as np
import torch
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from data.load_data import data_attributes, get_main_dataloader
from models.Evaluator import get_evaluator
from models.OTCL import OTCL
from models.bert import load_pretrained_model_and_tokenizer
from trainer.trainer_neighorx import Trainer
from utils.arguments import args
from utils.path_config import find_bert_path, initialize_paths_all, load_models
from utils.util import build_optimizer, cleanup, init_random_state, use_best_hyperparams
from wandb_wrapper import setup_wandb


def main(args):
    test_accs = []
    for seed in range(args.num_runs):
        init_random_state(seed=seed)
        initialize_paths_all(args, seed, fuse_way=args.fuse_way)
        if not os.path.isfile(args.gcn_statedict_path):
            raise FileNotFoundError(f"Missing GNN weights: {args.gcn_statedict_path}")
        bert_dir = find_bert_path(args)
        if bert_dir is None and not any(
            os.path.isfile(path)
            for path in (args.new_bert_statedict_path, args.bert_statedict_path)
        ):
            raise FileNotFoundError(f"Missing fine-tuned language model: {args.bert_statedict_path}")

        attrs = data_attributes(args.data_name)
        args.num_nodes = attrs["num_nodes"]
        args.input_dim = attrs["feat_dim"]
        args.num_classes = attrs["num_classes"]
        setup_wandb(args, seed, suffix=f"{args.gnn_name}_{args.bert_name}_{args.fuse_way}")

        model = OTCL(args=args).to(args.device)
        if not load_models(args, model):
            raise RuntimeError(f"Could not load model weights for seed {seed}")
        optimizer = build_optimizer(args, model)
        if bert_dir is not None:
            tokenizer = AutoTokenizer.from_pretrained(bert_dir)
        else:
            _, tokenizer = load_pretrained_model_and_tokenizer(
                args.current_dir, args.bert_name, args.num_classes
            )
        train_loader, bert_infer_loader, _, graph, split_idx = get_main_dataloader(
            args, tokenizer, args.device, seed, use_text=True, use_pe=args.use_pe
        )
        evaluator = get_evaluator(args.data_name, args.num_classes, args.device)
        total_steps = len(train_loader) * args.epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=int(args.warmup_ratio * total_steps), num_training_steps=total_steps
        )
        trainer = Trainer(model, optimizer, scheduler, args)
        trainer.fit(graph, evaluator, train_loader, bert_infer_loader, split_idx)
        result = trainer.test(graph, bert_infer_loader, evaluator, split_idx, mode="test")
        accuracy = float(result["best_acc"])
        logging.info("%s seed=%d test accuracy=%.4f", args.data_name, seed, accuracy)
        test_accs.append(accuracy)
        del trainer, scheduler, optimizer, model
        cleanup()

    logging.info("%s test accuracy = %.4f +/- %.4f", args.data_name, np.mean(test_accs), np.std(test_accs))


def cli():
    logging.basicConfig(level=args.log, format="%(asctime)s | %(levelname)s | %(message)s")
    if args.use_best_hyperparams:
        use_best_hyperparams(args, args.data_name)
    args.model_name = f"{args.data_name}_pe{args.use_pe}_{args.bert_name}_{args.gnn_name}"
    main(args)


if __name__ == "__main__":
    cli()
