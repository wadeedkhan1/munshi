# Real eval set

`eval.jsonl` is synthetic: it comes from the same generator as the training data. `real_eval.jsonl` checks how Munshi handles messages that real people actually write. Aim for **30–50 hand-written messages**.

## How to add messages

1. Open `data/real_eval.txt` and add one message per line:

   ```
   message | type | party | item | qty | unit | amount
   ```

   Use `-` for an empty (null) field. Lines starting with `#` are ignored. For example:

   ```
   Ahmed ko 5 kilo chawal udhaar diye | udhaar | Ahmed | chawal | 5 | kg | -
   Bilal ne 2000 jama karwaye | payment | Bilal | - | - | - | 2000
   bijli ka bill 3500 diya | expense | - | bijli bill | - | - | 3500
   ```

   Or put the message on one line and its JSON entry on the next, after `->` (the two layouts can be mixed):

   ```
   Mumtaz se 2000 mil gaye
     -> {"type": "payment", "party": "Mumtaz", "item": null, "qty": null, "unit": null, "amount": 2000}
   ```

2. Build the JSONL. This adds the system prompt from `system_prompt.txt`, checks every field, and skips any message that is already in train/valid:

   ```
   python make_real_eval.py
   ```

3. Evaluate it next to the synthetic set. Each file is reported separately:

   ```
   python evaluate.py --eval data/eval.jsonl data/real_eval.jsonl --models qwen3:1.7b munshi
   ```

## Rules for the labels

The fields follow `system_prompt.txt`:

| field | value |
|---|---|
| `type` | `udhaar` (goods/money given on credit), `payment` (customer pays back), `sale` (cash sale), `purchase` (stock bought from a supplier), `expense` (shop running cost) |
| `party` | the person or supplier name as written (capitalised), or `-` |
| `item` | the **standard** name, not the spelling in the message: `chawal`, `cheeni`, `aata`, `ghee`, `daal`, `doodh`, `anday`, `chai patti`, `sabun`, `biscuit`, `tel`, `namak`, `besan`, `maida`, `surf`, `masoor daal`. For expenses use `bijli bill`, `kiraya`, `chai`, `rickshaw`, `safai` or `petrol` |
| `qty` | a number, or `-` |
| `unit` | `kg`, `litre`, `packet`, `dozen`, `bori`, `piece`, or `-` |
| `amount` | rupees as a plain number (`1500`, not `dedh hazar` or `1,500`), or `-` if the message has no amount |

## Tips

- Write messages the way people really type them: misspellings, missing words, `5k`, `dedh hazar`, mixed English. Better still, ask a shopkeeper or relative to write some.
- Spread them across the five types, roughly the same number of each.
- Put in some names and items the generator never uses.
- **Never** copy these messages into training data, and don't tune the generator to match them. If you do, the real eval stops measuring anything.
- If a label is ambiguous even to a person, leave the message out.
