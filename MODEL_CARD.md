---
# DRAFT: fill in every TODO before uploading to Hugging Face / ModelScope.
license: TODO            # check that it is compatible with the base model (Qwen3-1.7B is Apache-2.0)
base_model: Qwen/Qwen3-1.7B   # TODO: confirm the exact ID in finetune-anywhere configs/models.yaml ("starter")
language:
  - ur
tags:
  - qwen3
  - roman-urdu
  - json-extraction
  - bookkeeping
  - gguf
  - ollama
  - qwen-local-hackathon-2026
pipeline_tag: text-generation
---

# Munshi: Qwen3 1.7B for Roman-Urdu shop ledger entries

Munshi turns a shopkeeper's Roman-Urdu message into **one JSON ledger entry**. It is the extraction step of [Munshi](TODO-repo-url), an offline bookkeeping assistant for small shops in Pakistan, built for the Qwen Local Hackathon 2026.

```
Input:  Ahmed ko 5 kilo chawal udhaar diye
Output: {"type": "udhaar", "party": "Ahmed", "item": "chawal", "qty": 5, "unit": "kg", "amount": null}
```

## Intended use

- Extracting a structured entry from a short Roman-Urdu message about credit (`udhaar`), a customer payment (`payment`), a cash `sale`, a stock `purchase` or a shop `expense`.
- Running locally on modest hardware through Ollama or llama.cpp.
- The model only extracts. In the Munshi app, plain code stores the entries and calculates balances, and the user confirms every entry before it is saved.

**Not intended for:** doing arithmetic or keeping balances, guessing prices that are not in the message, financial or legal advice, or saving entries without a person checking them.

## How to use

Use the exact system prompt from training (`system_prompt.txt` in the repo):

```
You turn a shopkeeper's Roman Urdu message into one ledger entry. Reply with JSON only, with exactly these keys: "type" (one of "udhaar", "payment", "sale", "purchase", "expense"), "party" (person or supplier name, or null), "item" (standard item name, or null), "qty" (number or null), "unit" (kg, litre, packet, dozen, bori, piece, or null), "amount" (rupees as a number, or null).
```

With Ollama:

```
ollama create munshi -f Modelfile     # Modelfile: FROM ./finetuned-q4_k_m.gguf, temperature 0
```

Then send the system prompt and the message to `/api/chat` with `"format": "json"` and `"think": false`. See `evaluate.py` and `ledger.py` in the repo.

## Training

| | |
|---|---|
| Base model | Qwen3 1.7B (TODO: exact ID) |
| Method | LoRA on a 4-bit base (QLoRA) with Unsloth + TRL SFTTrainer, via the finetune-anywhere Colab notebook |
| Settings | TODO: confirm the values you used. The json-extractor recipe defaults are rank 16, alpha 32, learning rate 2e-4, 3 epochs, max sequence length 1024, batch size 1, gradient accumulation 4, seed 42 |
| Hardware | TODO (e.g. Colab GPU type) |
| Training time | TODO |
| Export | GGUF, Q4_K_M |

## Data

The data is synthetic Roman-Urdu messages from `generate_dataset.py` (seed 42): **1500 train / 150 valid / 150 eval**, in chat format. Messages vary spelling (`chawal`/`chawl`), units (`kilo`, `darjan`, `bori`), amount wording (`dedh hazar`, `5k`, `10,000`), casing and filler words.

The eval split uses held-out names, items and phrasings. Exact eval messages never appear in training. Some eval rows still reuse a training phrasing and the shared expense vocabulary, so the synthetic eval is not entirely out-of-distribution. A separate hand-written real eval set is TODO (n = TODO).

Dataset link: TODO

## Evaluation

All results come from `evaluate.py` (temperature 0, Ollama). TODO: run it and fill in this table. Do not estimate.

| Model | Eval set | Exact match | Valid JSON | Per-field (type / party / item / qty / unit / amount) | Avg latency |
|---|---|---|---|---|---|
| qwen3:1.7b (base) | synthetic eval (150) | TODO | TODO | TODO | TODO |
| Munshi | synthetic eval (150) | TODO | TODO | TODO | TODO |
| qwen3:1.7b (base) | real eval (TODO) | TODO | TODO | TODO | TODO |
| Munshi | real eval (TODO) | TODO | TODO | TODO | TODO |

Hardware used for evaluation: TODO

## Limitations

- It is trained on synthetic data with a small vocabulary: 25 training names, 12 items, 6 units and 8 expense kinds. Real messages with other items, multiple items per message, or Urdu script are out of scope.
- If a message has no price, `amount` is `null`. The model is trained not to guess, so an udhaar entry may carry no rupee value.
- Some training messages contain small grammar slips, such as a masculine verb after a female name. TODO: update this note if the generator is fixed.
- Always show the extracted entry to the user before saving it.

## Citation / links

- Code: TODO-repo-url
- Training tool: https://github.com/junaiddshaukat/finetune-anywhere
- Demo video: TODO
