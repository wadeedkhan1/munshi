# Training Munshi

Munshi was trained locally on an RTX 5060 (8 GB) with the [finetune-anywhere](https://github.com/junaiddshaukat/finetune-anywhere) NVIDIA path (`paths/nvidia-gpu/train_unsloth.py`). It is a LoRA fine-tune on a 4-bit base (QLoRA) of `Qwen/Qwen3-1.7B` with Unsloth, exported as a Q4_K_M GGUF. On Windows it runs inside WSL2 (Ubuntu), because the finetune-anywhere environment targets Linux and Python 3.11.

Settings (finetune-anywhere json-extractor defaults): rank 16, alpha 32, learning rate 2e-4, 3 epochs (1125 steps), max sequence length 1024, batch size 1, gradient accumulation 4, seed 42. Training took 21 minutes. Final train loss 0.068, validation loss 0.097.

## 1. Data

```
python generate_dataset.py --out data --train 1500 --valid 150 --eval 150 --seed 42
```

This writes `data/train.jsonl`, `data/valid.jsonl` and `data/eval.jsonl`, one `{"messages": [system, user, assistant]}` object per line. The same seed always gives the same files.

The eval split uses held-out customer names (for example Saleem, Mehwish, Ghulam Rasool), held-out items (besan, maida, surf, masoor daal) and held-out phrasings. It also mixes in one training phrasing per type and the shared expense vocabulary, so not every eval row is completely new. No eval message appears in train or valid; `tests/test_leakage.py` checks this.

The 50 hand-written real messages are in `data/real_eval.txt`. `python make_real_eval.py` turns them into `data/real_eval.jsonl` (see [data/REAL_EVAL.md](../data/REAL_EVAL.md)). They are never used for training.

## 2. Set up WSL (once)

In Ubuntu, check that `nvidia-smi` shows the GPU. Don't install a Linux NVIDIA driver inside WSL. `uv` installs Python 3.11 without sudo:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc
cd ~ && git clone https://github.com/junaiddshaukat/finetune-anywhere && cd finetune-anywhere
uv venv -p 3.11 .venv-nvidia && source .venv-nvidia/bin/activate
uv pip install -r paths/nvidia-gpu/requirements.txt
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0)); assert torch.cuda.is_available()'
```

## 3. Add the Munshi recipe

Replace `/mnt/d/Repos/munshi` with the path to your clone of this repo (as seen from WSL):

```bash
mkdir -p recipes/munshi/data
sed 's/^recipe: .*/recipe: munshi/' recipes/json-extractor/config.yaml > recipes/munshi/config.yaml
cp /mnt/d/Repos/munshi/data/{train,valid,eval}.jsonl recipes/munshi/data/
```

## 4. Download the base model, smoke test, train

The merge step needs the 16-bit base model from Hugging Face. Download it first, so a short network drop at the end of training can't break the export:

```bash
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('unsloth/Qwen3-1.7B'))"
python paths/nvidia-gpu/train_unsloth.py --config recipes/munshi/config.yaml --max-steps 5 --output outputs/smoke --export-gguf
python paths/nvidia-gpu/train_unsloth.py --config recipes/munshi/config.yaml --export-gguf
```

Training runs on the GPU. The merge and GGUF conversion afterwards run on the CPU. The GGUF ends up at `outputs/munshi/gguf_gguf/Qwen3-1.7B.Q4_K_M.gguf` (about 1.1 GB), and `outputs/munshi/run.json` records the settings, versions, GPU, training time and data hashes.

## 5. Import into Ollama

```bash
cp outputs/munshi/gguf_gguf/Qwen3-1.7B.Q4_K_M.gguf /mnt/d/Repos/munshi/finetuned-q4_k_m.gguf
```

Then, in the repo folder on Windows: `ollama create munshi -f Modelfile`.

## Troubleshooting

- **WSL won't start ("failed to start", `E_FAIL`)**: the drive holding the WSL disk may be full. Free space or move the distro with `wsl --manage <distro> --move <new folder>`.
- **The merge or export runs out of memory**: give WSL more RAM in `%UserProfile%\.wslconfig` (`[wsl2]`, `memory=12GB`, `swap=16GB`), run `wsl --shutdown` and retry. `run.json` and the adapter are saved before the export, so training is not lost.
- **"Network is unreachable" during the export**: WSL briefly lost network. Retry; the adapter in `outputs/munshi/adapter` can be merged and exported again without retraining.
