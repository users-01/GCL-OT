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
# Create a clean Python 3.10 environment.
conda create -n gclot python=3.10 -y
conda activate gclot
python -m pip install --upgrade pip

# CPU wheels for Linux and Windows.
python -m pip install --no-deps torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps --no-index --only-binary=:all: torch-scatter==2.1.2 torch-sparse==0.6.18 -f https://data.pyg.org/whl/torch-2.2.0+cpu.html
python -m pip install -r requirements.txt
python -m pip check

# Run a single Texas training, validation and test cycle.
python run.py --data_name texas --gnn_name gcn --bert_name distilbert --fuse_way concat --num_runs 1 --epochs 1 --do_tsne false
```

For an NVIDIA CUDA 12.1 installation on Linux or Windows, replace `/whl/cpu` with `/whl/cu121` in the PyTorch command and `+cpu.html` with `+cu121.html` in the PyG command.

Place the following inputs under the repository root, or point `--current_dir` to the directory containing them.

- `dataset/WebPage/texas_dataset_enhanced.npz`
- `res/texas/ft_gcn_dim768_seed0_dropout0.0.pth`
- `res/texas/peTrue_finetune_distilbert_ml256_seed0.pth/`, a Hugging Face model directory containing the fine-tuned DistilBERT model and tokenizer. If supplying a PyTorch state-dict file at that path, also provide the base model and tokenizer under `distillbert/`.

Use trusted dataset and checkpoint files. The loader supports NumPy datasets with object arrays and PyTorch checkpoints. Additional seeds require the corresponding weights for each seed.

The root entry point uses the local `OTCL` model and `losses/nce2.py`. The one-epoch command is a smoke test of that implementation. It does not establish reproduction of the paper results.
