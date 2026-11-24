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

## Training (finetune-anywhere on Colab)

Munshi is trained with the [finetune-anywhere](https://github.com/junaiddshaukat/finetune-anywhere) Colab notebook ([open in Colab](https://colab.research.google.com/github/junaiddshaukat/finetune-anywhere/blob/main/paths/colab/finetune_unsloth_colab.ipynb)). The notebook does a LoRA fine-tune on a 4-bit base (QLoRA) with Unsloth and exports a Q4_K_M GGUF.

1. **Create the recipe.** Fork finetune-anywhere and copy `recipes/json-extractor` to `recipes/munshi`.
2. **Swap in the data.** Replace `recipes/munshi/data/train.jsonl`, `valid.jsonl` and `eval.jsonl` with the three files from this repo's `data/`. In `recipes/munshi/config.yaml`, set `recipe: munshi`. The json-extractor recipe also has a `data/manifest.json`; update it to describe the new data (TODO: check whether the notebook reads it).
3. **Point the notebook at your fork.** The notebook clones the upstream repo, so change the `git clone` URL in the setup cell to your fork. Alternatively, keep the upstream clone and, in a new cell after it, run `!cp -r recipes/json-extractor recipes/munshi`, then upload the three data files into `recipes/munshi/data/` from the Files panel.
4. **Settings cell.** Set `RECIPE = 'munshi'` and keep `MODEL_ALIAS = 'starter'` (Qwen3 1.7B). Run all cells.
5. **Get the GGUF.** Set `DOWNLOAD_GGUF = True`, or `SAVE_TO_DRIVE = True`, to keep the Q4_K_M file. Save it next to the `Modelfile` as `finetuned-q4_k_m.gguf` and run `ollama create munshi -f Modelfile`.

The notebook also writes a small `run-evidence.zip` (run settings, training log and its own comparison). Keep it with your results.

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

All numbers come from `evaluate.py`. Nothing here has been run yet.

| Model | Eval set | Exact match | Valid JSON | type | party | item | qty | unit | amount | Avg latency | Hardware |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3:1.7b (base) | eval.jsonl (150, synthetic) | | | | | | | | | | |
| munshi (fine-tuned) | eval.jsonl (150, synthetic) | | | | | | | | | | |
| qwen3:1.7b (base) | real_eval.jsonl (TODO n, hand-written) | | | | | | | | | | |
| munshi (fine-tuned) | real_eval.jsonl (TODO n, hand-written) | | | | | | | | | | |

## Known limitations

- `hisaab` adds up `amount` only. An udhaar message without a price, like "Ahmed ko 5 kilo chawal udhaar diye", is saved with `amount: null` and adds Rs 0 to the balance. The model is not asked to guess prices, and shouldn't be.
- The training data is synthetic, so real messages will be messier. That is why the real eval set exists.

## Development

```
python -m pip install -r requirements-dev.txt   # pytest only
python -m pytest
```

The tests cover JSON parsing, normalisation and the train/eval leakage check. None of them need a model.

## License

TODO
