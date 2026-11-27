<p align="center">
  <img src="assets/logo.jpg" alt="Munshi logo" width="380">
</p>

<p align="center"><b>An offline bookkeeping assistant for small shopkeepers in Pakistan.</b><br>
Built for the Qwen Local Hackathon 2026.<br>
<a href="https://www.linkedin.com/posts/wadeedkhan_qwenlocalhackathon-qwen-finetuning-ugcPost-7532132908493541376-olv7/">Demo video</a> · <a href="https://huggingface.co/wadeedkhan1/munshi-qwen3-1.7b-gguf">Model on Hugging Face</a></p>

---

A *munshi* is the clerk who keeps a shop's accounts. Most kiryana shops still track credit (*udhaar*) in a paper register or in WhatsApp notes. Munshi lets the shopkeeper type the note the way they already do, in Roman Urdu, and keeps the ledger for them:

```
> Ahmed ko 5 kilo chawal udhaar diye 1500 ka
  {"type": "udhaar", "party": "Ahmed", "item": "chawal", "qty": 5, "unit": "kg", "amount": 1500}
  Save? (y/n) y
> Ahmed ne 500 jama karwaye
  {"type": "payment", "party": "Ahmed", "item": null, "qty": null, "unit": null, "amount": 500}
  Save? (y/n) y
> hisaab
  Ahmed              Rs 1,000
```

Everything runs on the shop's own laptop through [Ollama](https://ollama.com). No internet, no account, no cloud bill.

## How it works

1. **The model extracts.** A fine-tuned **Qwen3 1.7B** turns one message into one JSON entry: `type` (`udhaar`, `payment`, `sale`, `purchase`, `expense`), `party`, `item`, `qty`, `unit`, `amount`. That is its only job.
2. **The code does the maths.** Plain Python stores entries in SQLite and calculates balances with SQL. The model never adds anything up.
3. **The shopkeeper confirms.** Every entry is shown first and saved only after `y`.

## Results

Same system prompt and the same held-out messages for every model, measured with `evaluate.py` (temperature 0, Ollama, RTX 5060 8 GB). Exact match means all six fields are right.

| Model | Size | Synthetic eval (150) | Real hand-written messages (50) | Avg latency |
|---|---|---|---|---|
| **Munshi (fine-tuned Qwen3 1.7B)** | **1.1 GB** | **63%** | **68%** | 2.2 s |
| qwen3:1.7b (base, not fine-tuned) | 1.4 GB | 6% | 32% | 2.3 s |
| qwen2.5:7b (4× larger) | 4.7 GB | 31% | 62% | 2.7 s |
| llama3.2:3b | 2.0 GB | 3% | 6% | 2.4 s |

Fine-tuning taught what the prompt can't: Roman-Urdu spellings mapped to standard item names (`chawl` → `chawal`), local units (`darjan` → dozen, `bori`), amounts like `10k` or `dedh hazar`, and leaving the price empty instead of guessing.

| Held-out message | Base Qwen3 1.7B | Munshi |
|---|---|---|
| Mumtaz se 2000 mil gaye | sale, item "2000", qty 2000 ❌ | payment, Rs 2000 ✅ |
| dukan ki safai 300 | expense, party "dukan ki safai" ❌ | expense, item "safai", Rs 300 ✅ |
| Kamal ko 3 litre doodh udhaar | udhaar, amount 0 ❌ | udhaar, amount null ✅ |

Per-field accuracy for every model is in the [model card](MODEL_CARD.md).

## Run it

You need Python 3.10+ and [Ollama](https://ollama.com/download). The scripts use only the Python standard library.

```bash
git clone https://github.com/wadeedkhan1/munshi && cd munshi
hf download wadeedkhan1/munshi-qwen3-1.7b-gguf finetuned-q4_k_m.gguf --local-dir .   # pip install huggingface_hub
ollama create munshi -f Modelfile
python ledger.py
```

Type a message, or `hisaab` (who owes how much), `list` (all entries) or `exit`.

To reproduce the results:

```bash
ollama pull qwen3:1.7b
python evaluate.py --eval data/eval.jsonl data/real_eval.jsonl --models qwen3:1.7b munshi
```

## Model, data and method

| | |
|---|---|
| **Base model** | [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B), loaded 4-bit as `unsloth/Qwen3-1.7B-unsloth-bnb-4bit` |
| **Data** | Synthetic Roman-Urdu shop messages from `generate_dataset.py` (seed 42): 1500 train / 150 validation / 150 eval, in chat format. The eval split uses held-out names, items and phrasings, and never overlaps with training (`tests/test_leakage.py`). Plus 50 hand-written real messages (`data/real_eval.txt`) used only for testing. All in [`data/`](data/). |
| **Method** | QLoRA with Unsloth via [finetune-anywhere](https://github.com/junaiddshaukat/finetune-anywhere): LoRA rank 16, alpha 32, learning rate 2e-4, 3 epochs (1125 steps), batch 1 × gradient accumulation 4, max length 1024, seed 42. Merged and exported to GGUF Q4_K_M (1.1 GB). |
| **Hardware** | Trained and tested on one NVIDIA RTX 5060 (8 GB) GPU, Windows 11 + WSL2. Training took 21 minutes and about 3 GB of VRAM. Inference: Ollama 0.40.18, about 1.4 GB loaded, ~2.2 s per message. |
| **Published** | [Hugging Face](https://huggingface.co/wadeedkhan1/munshi-qwen3-1.7b-gguf): the Q4_K_M GGUF, the LoRA adapter (`adapter/`) and the Ollama `Modelfile` |

## Train it yourself

Step-by-step local training instructions: [docs/TRAINING.md](docs/TRAINING.md).

| File | What it does |
|---|---|
| `generate_dataset.py` | Builds the synthetic train/valid/eval data (seed 42) |
| `make_real_eval.py` | Turns the hand-written messages into `data/real_eval.jsonl` |
| `evaluate.py` | Compares models through Ollama: exact match, per field, latency |
| `ledger.py` | The demo app (SQLite ledger) |
| `system_prompt.txt` | The system prompt used in training, evaluation and the app |
| `Modelfile` | Ollama import of the fine-tuned GGUF, with the system prompt built in |

## Limitations

- The most common mistake is a customer **payment** read as **udhaar** (12/150 synthetic, 4/50 real), mostly for wording not in the training data such as "adaigi". That is why every entry is confirmed before saving.
- Sales written with "bechi"/"beche" or without a price (e.g. "5 kilo cheeni bechi") can come out as `purchase`: the training data only uses "becha" with a price.
- `hisaab` adds up `amount` only, so an udhaar entry without a price adds Rs 0. The model doesn't guess prices.
- For some phrasings (e.g. "Ahmed ke naam 1500 ka saman udhaar") the model leaves out the empty keys instead of writing `null`. The app and `evaluate.py` treat a missing key as `null`.
- The training data is synthetic. The 50 hand-written messages are the check on real-world wording.

## Tests

```bash
python -m pip install -r requirements-dev.txt   # pytest only
python -m pytest
```

The tests cover JSON parsing, normalisation, the real-eval file formats and the train/eval leakage check. None of them need a model.

## License

TODO
