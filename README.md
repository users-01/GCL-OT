# GCL-OT

## Data: 
https://bhpan.buaa.edu.cn/link/AA4915430B60BA4DEB9FEE028C8D1DD3DF

## Extension: 

[Arxiv](https://arxiv.org/abs/2511.16778)

## Quick start

Download the [Texas dataset](https://github.com/users-01/GCL-OT/releases/download/texas-assets-v1/texas-dataset.zip)
and [GCN weights for seeds 0–2](https://github.com/users-01/GCL-OT/releases/download/texas-assets-v1/texas-gcn-seeds-0-2.zip).
Download the fine-tuned DistilBERT weights for
[seed 0](https://github.com/users-01/GCL-OT/releases/download/texas-assets-v1/texas-distilbert-seed-0.zip),
[seed 1](https://github.com/users-01/GCL-OT/releases/download/texas-assets-v1/texas-distilbert-seed-1.zip), or
[seed 2](https://github.com/users-01/GCL-OT/releases/download/texas-assets-v1/texas-distilbert-seed-2.zip).
Extract the ZIP files into the repository root. The smoke test below only needs seed 0.

```bash
# Create a clean Python environment.
conda create -n gclot python=3.10 -y
conda activate gclot
pip install -r requirements.txt

# Run a single Texas training, validation and test cycle.
python run.py \
  --data_name texas \
  --gnn_name gcn \
  --bert_name distilbert \
  --fuse_way concat \
  --num_runs 1 \
  --epochs 1 \
  --do_tsne false
```

Place the following inputs under the repository root, or point `--current_dir` to the directory containing them.

- `dataset/WebPage/texas_dataset_enhanced.npz`
- `res/texas/ft_gcn_dim768_seed0_dropout0.0.pth`
- `res/texas/peTrue_finetune_distilbert_ml256_seed0.pth/`, a Hugging Face model directory containing the fine-tuned DistilBERT model and tokenizer. If supplying a PyTorch state-dict file at that path, also provide the base model and tokenizer under `distillbert/`.

Use trusted dataset and checkpoint files. The loader supports NumPy datasets with object arrays and PyTorch checkpoints. Additional seeds require the corresponding weights for each seed.

The root entry point uses the local `OTCL` model and `losses/nce2.py`. The one-epoch command is a smoke test of that implementation. It does not establish reproduction of the paper results.
