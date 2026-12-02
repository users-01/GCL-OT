# wandb_wrapper.py
import os



try:
    import wandb as real_wandb
except ImportError:
    real_wandb = None


class DummyConfig:
    def __getattr__(self, name): return None
    def __setattr__(self, name, value): pass
    def update(self, *args, **kwargs): pass
class DummyWandb:
    def __init__(self):
        self.config = DummyConfig()
        self.run = self
        self.name = "nowandb"

    def init(self, *args, **kwargs): return self
    def log(self, *args, **kwargs): pass
    def finish(self): pass
    def watch(self, *args, **kwargs): pass
    # def config(self): pass
    def __call__(self, *args, **kwargs): return self
    def __getattr__(self, name): return self



# 默认值
wandb = DummyWandb()


def setup_wandb(args: object, seed: object, suffix: object = "") -> object:
    if args.use_wandb:
        import wandb
        args.wandb_group = f"{args.data_name}_pe_{args.bert_name}_{args.gnn_name}"

        # 设置 offline 模式（在 init 前）
        os.environ["WANDB_MODE"] = "offline"

        # 初始化 wandb run
        wandb.init(
            project=f"{args.data_name}_{suffix}",
            config={"device": args.device, "seed": seed, **vars(args)},
            reinit=True
        )

        args.wandb_run_name = wandb.run.name

        # 更新 config 保证可 JSON 序列化
        wandb.config.update(make_json_serializable(vars(args)), allow_val_change=True)
        return wandb
    else:

        return DummyWandb()

def finish_wandb():
    global wandb
    if hasattr(wandb, "finish"):
        wandb.finish()

# def make_json_serializable(argss):
#     if not isinstance(argss, dict):
#         argss = vars(argss)
#
#     serializable = {}
#     for k, v in argss.items():
#         try:
#             json.dumps(v)
#             serializable[k] = v
#         except (TypeError, OverflowError):
#             serializable[k] = str(v)
#     return serializable

def make_json_serializable(args_or_dict):
    from pathlib import Path
    import json
    import numpy as np
    import torch

    if not isinstance(args_or_dict, dict):
        args_or_dict = vars(args_or_dict)

    def convert(v):
        if isinstance(v, (Path,)):
            return str(v)
        if isinstance(v, (np.ndarray, torch.Tensor)):
            return v.tolist()
        try:
            json.dumps(v)
            return v
        except (TypeError, OverflowError):
            return str(v)

    return {k: convert(v) for k, v in args_or_dict.items()}
