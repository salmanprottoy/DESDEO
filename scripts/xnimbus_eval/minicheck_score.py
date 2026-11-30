"""Score (document, sentence) pairs with MiniCheck-Flan-T5-Large (Tang et al. 2024, MIT licence).

Standalone: needs only torch and transformers (on CSC Roihu, the python of the python-vllm module), not
DESDEO. Reads the JSON lines that ``claim_audit.py pairs`` writes and adds ``support``, the probability that
the document supports the sentence, computed as in MiniCheck's ``Inferencer`` for flan-t5-large: the input is
``"predict: " + document + </s> + sentence``, one decoder step from token 0, and a softmax over the logits of
token 3 ("not supported") and token 209 ("supported").

    python scripts/xnimbus_eval/minicheck_score.py pairs.jsonl scores.jsonl --model <snapshot directory>
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

LABEL_TOKENS = [3, 209]  # not supported, supported (minicheck/inference.py)
MAX_LENGTH = 2048  # MiniCheck's default input length for flan-t5-large


def main() -> None:
    """Score every pair and write it back with its support probability."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", required=True, help="local snapshot of lytang/MiniCheck-Flan-T5-Large")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(device).eval()
    pairs = [json.loads(line) for line in args.pairs.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = [f"predict: {tokenizer.eos_token.join([pair['document'], pair['sentence']])}" for pair in pairs]

    supports: list[float] = []
    with torch.no_grad():
        for start in range(0, len(texts), args.batch_size):
            batch = tokenizer(
                texts[start : start + args.batch_size],
                max_length=MAX_LENGTH,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(device)
            decoder_input_ids = torch.zeros((batch["input_ids"].shape[0], 1), dtype=torch.long, device=device)
            logits = model(**batch, decoder_input_ids=decoder_input_ids).logits.squeeze(1)
            probabilities = torch.softmax(logits[:, LABEL_TOKENS], dim=-1)[:, 1]
            supports.extend(probabilities.float().cpu().tolist())

    with args.out.open("w", encoding="utf-8") as handle:
        for pair, support in zip(pairs, supports, strict=True):
            handle.write(json.dumps({**pair, "support": support}) + "\n")
    print(f"{len(pairs)} pairs scored on {device} -> {args.out}")


if __name__ == "__main__":
    main()
