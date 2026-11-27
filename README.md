# Munshi

**An offline bookkeeping assistant for small shopkeepers in Pakistan.**

A *munshi* is the clerk who keeps a shop's accounts. Most kiryana shops still track credit (*udhaar*) in a paper register or in WhatsApp notes to themselves. Munshi lets the shopkeeper type the note the way they already would, in Roman Urdu:

```
> Ahmed ko 5 kilo chawal udhaar diye
  {"type": "udhaar", "party": "Ahmed", "item": "chawal", "qty": 5, "unit": "kg", "amount": null}
  Save? (y/n) y
```

Munshi then keeps the ledger and balances. It runs entirely on the shop's own laptop through [Ollama](https://ollama.com). It doesn't need internet, an account, or a cloud bill.

Built for the **Qwen Local Hackathon 2026**.

## How it works

1. **The model extracts.** A fine-tuned **Qwen3 1.7B** turns one message into one JSON entry with the fields `type`, `party`, `item`, `qty`, `unit` and `amount`. The `type` is one of `udhaar`, `payment`, `sale`, `purchase` or `expense`. That is the model's only job.
2. **The code does the maths.** Plain Python stores entries in SQLite and calculates balances with SQL. The model never adds or subtracts anything.
3. **The user confirms.** Every extracted entry is shown first. Nothing is saved until the shopkeeper types `y`.

| File | What it does |
|---|---|
| `generate_dataset.py` | Builds the synthetic train/valid/eval data in chat format |
| `make_real_eval.py` | Turns hand-written real messages into `data/real_eval.jsonl` (see [data/REAL_EVAL.md](data/REAL_EVAL.md)) |
| `evaluate.py` | Compares the base and fine-tuned models through Ollama |
| `ledger.py` | The demo app (SQLite ledger) |
| `system_prompt.txt` | The system prompt used in training, evaluation and the demo |
| `Modelfile` | Ollama import of the fine-tuned GGUF |

## Setup

You need Python 3.10+ and [Ollama](https://ollama.com/download). The scripts use only the Python standard library.

**Windows (PowerShell)**

```powershell
winget install Ollama.Ollama      # or use the installer from ollama.com
git clone TODO-repo-url munshi; cd munshi
ollama pull qwen3:1.7b            # base model, for comparison
# put the fine-tuned GGUF next to the Modelfile as finetuned-q4_k_m.gguf, then:
ollama create munshi -f Modelfile
```

**Linux**

```bash
curl -fsSL https://ollama.com/install.sh | sh
git clone TODO-repo-url munshi && cd munshi
ollama pull qwen3:1.7b
ollama create munshi -f Modelfile   # with finetuned-q4_k_m.gguf in this folder
```

The fine-tuned GGUF isn't stored in git. Download it from TODO-model-link, or train your own (see below).

## Regenerating the data

```
python generate_dataset.py --out data --train 1500 --valid 150 --eval 150 --seed 42
```

This writes `data/train.jsonl`, `data/valid.jsonl` and `data/eval.jsonl`, with one `{"messages": [system, user, assistant]}` object per line. The same seed always produces the same files.

The eval split uses held-out customer names (for example Saleem, Mehwish, Ghulam Rasool), held-out items (besan, maida, surf, masoor daal) and held-out phrasings. It also mixes in one training phrasing per type and the shared expense vocabulary, so not every eval row is completely new. An exact eval message never appears in train or valid. `tests/test_leakage.py` checks this.

`data/eval.jsonl` is synthetic. For a check on real messages, add 30–50 hand-written ones as described in [data/REAL_EVAL.md](data/REAL_EVAL.md).

## Training (finetune-anywhere, local NVIDIA GPU)

Munshi is trained locally on an RTX 5060 (8 GB) with the [finetune-anywhere](https://github.com/junaiddshaukat/finetune-anywhere) NVIDIA path (`paths/nvidia-gpu/train_unsloth.py`). It does a LoRA fine-tune on a 4-bit base (QLoRA) of `Qwen/Qwen3-1.7B` (the `starter` alias) with Unsloth and exports a Q4_K_M GGUF. On Windows it runs inside WSL2 (Ubuntu); the finetune-anywhere environment targets Linux and Python 3.11.

1. **Set up WSL once.** In Ubuntu, check that `nvidia-smi` shows the GPU. Don't install a Linux NVIDIA driver inside WSL. Then create the training environment. `uv` installs Python 3.11 without needing sudo:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc
   cd ~ && git clone https://github.com/junaiddshaukat/finetune-anywhere && cd finetune-anywhere
   uv venv -p 3.11 .venv-nvidia && source .venv-nvidia/bin/activate
   uv pip install -r paths/nvidia-gpu/requirements.txt
   python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0)); assert torch.cuda.is_available()'
   ```

2. **Add the Munshi recipe.** Copy the json-extractor settings and this repo's data:

   ```bash
   mkdir -p recipes/munshi/data
   sed 's/^recipe: .*/recipe: munshi/' recipes/json-extractor/config.yaml > recipes/munshi/config.yaml
   cp /mnt/d/Repos/Munshi/data/{train,valid,eval}.jsonl recipes/munshi/data/
   ```

3. **Smoke test.** This runs a few steps to check the setup, not the model quality:

   ```bash
   python paths/nvidia-gpu/train_unsloth.py --config recipes/munshi/config.yaml --max-steps 5 --output outputs/smoke
   ```

4. **Train and export.** The settings come from `recipes/munshi/config.yaml` (rank 16, alpha 32, learning rate 2e-4, 3 epochs, batch size 1, gradient accumulation 4, seed 42):

   ```bash
   python paths/nvidia-gpu/train_unsloth.py --config recipes/munshi/config.yaml --export-gguf
   ```

   This writes the adapter, merged weights and `run.json` under `outputs/munshi/`, and the Q4_K_M GGUF to `outputs/munshi/gguf_gguf/Qwen3-1.7B.Q4_K_M.gguf` (about 1.1 GB). Training runs on the GPU. The merge and the GGUF conversion afterwards run on the CPU, so the GPU sits idle for the last few minutes.

5. **Import into Ollama.** Copy the GGUF next to the `Modelfile`, then in Windows PowerShell run `ollama create munshi -f Modelfile`:

   ```bash
   cp outputs/munshi/gguf_gguf/Qwen3-1.7B.Q4_K_M.gguf /mnt/d/Repos/Munshi/finetuned-q4_k_m.gguf
   ```

Keep `outputs/munshi/run.json` (settings, versions, GPU, training time and data hashes) with your results. If the merge or GGUF export runs out of memory, give WSL more RAM in `%UserProfile%\.wslconfig` (`[wsl2]` then `memory=12GB`), run `wsl --shutdown` and try again. `run.json` is written before the export step, so the training is not lost.

## Evaluating

```
python evaluate.py --eval data/eval.jsonl data/real_eval.jsonl --models qwen3:1.7b munshi
```

The script reports exact match, valid-JSON rate, per-field accuracy and average latency for each model on each eval file. Empty eval files are skipped. Every model output is written to `results_<model>_<evalfile>.jsonl`, which is handy for picking before/after examples. Numbers are compared after normalisation, so `"1,500"` equals `1500`, and strings are compared case-insensitively.

## Running the demo

```
python ledger.py                  # uses the "munshi" model, stores entries in ledger.db
python ledger.py --model qwen3:1.7b --db base.db   # try the base model instead
```

Type a message, or one of these commands: `hisaab` (who owes how much), `list` (all entries) or `exit`.

## Results

All numbers come from `evaluate.py` (temperature 0, Q4_K_M through Ollama 0.40.18 on an RTX 5060 8 GB, run on 27 Nov 2026).

| Model | Eval set | Exact match | Valid JSON | type | party | item | qty | unit | amount | Avg latency |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3:1.7b (base) | eval.jsonl (150, synthetic) | 9/150 (6%) | 150/150 | 49% | 53% | 30% | 54% | 53% | 75% | 2.25 s |
| munshi (fine-tuned) | eval.jsonl (150, synthetic) | **94/150 (63%)** | 150/150 | 81% | 91% | 79% | 91% | 91% | 96% | 2.24 s |
| qwen3:1.7b (base) | real_eval.jsonl (50, hand-written) | 16/50 (32%) | 50/50 | 64% | 64% | 64% | 60% | 72% | 82% | 2.25 s |
| munshi (fine-tuned) | real_eval.jsonl (50, hand-written) | **34/50 (68%)** | 50/50 | 86% | 98% | 90% | 92% | 94% | 94% | 2.35 s |

For comparison, two larger general models with the same system prompt and the same eval files:

| Model | Eval set | Exact match | Valid JSON | type | party | item | qty | unit | amount | Avg latency |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5:7b (4.7 GB) | eval.jsonl (150, synthetic) | 46/150 (31%) | 150/150 | 89% | 91% | 48% | 94% | 86% | 86% | 2.72 s |
| qwen2.5:7b (4.7 GB) | real_eval.jsonl (50, hand-written) | 31/50 (62%) | 50/50 | 76% | 96% | 86% | 94% | 90% | 90% | 2.62 s |
| llama3.2:3b (2.0 GB) | eval.jsonl (150, synthetic) | 5/150 (3%) | 150/150 | 61% | 57% | 34% | 66% | 49% | 71% | 2.39 s |
| llama3.2:3b (2.0 GB) | real_eval.jsonl (50, hand-written) | 3/50 (6%) | 50/50 | 52% | 64% | 64% | 66% | 52% | 76% | 2.33 s |

The 1.1 GB fine-tuned 1.7B beats the 7B on both sets (63% vs 31% synthetic, 68% vs 62% real). The 7B gets the transaction type right more often on the synthetic set (89% vs 81%), but often keeps the item as written instead of the standard name (48% item accuracy), which the system prompt alone does not teach. On the real set the gap is smaller (34 vs 31 of 50).

The munshi synthetic row is from a second run: the PC went to sleep during the first one, which inflated its latency. Accuracy was identical apart from `amount` (95% in the first run).

The most common remaining mistake is a customer **payment** read as **udhaar**: 12 of 150 synthetic and 4 of 50 real messages, mostly with wording the training data never uses (for example "adaigi", "hisaab clear kar diya"). That is why every entry is shown for confirmation before it is saved.

## Known limitations

- `hisaab` adds up `amount` only. An udhaar message without a price, like "Ahmed ko 5 kilo chawal udhaar diye", is saved with `amount: null` and adds Rs 0 to the balance. The model is not asked to guess prices, and shouldn't be.
- The training data is synthetic, so real messages will be messier. That is why the real eval set exists.
- Every sale in the training data uses the masculine verb "becha" and has a price. A sale written with "bechi"/"beche" or without a price, like "5 kilo cheeni bechi", can come out as `purchase`.
- The model needs the system prompt from `system_prompt.txt`. `ledger.py` and `evaluate.py` send it, and the `Modelfile` builds it in for `ollama run munshi` and the Ollama app.

## Development

```
python -m pip install -r requirements-dev.txt   # pytest only
python -m pytest
```

The tests cover JSON parsing, normalisation and the train/eval leakage check. None of them need a model.

## License

TODO
