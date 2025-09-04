"""
Inférence autonome à partir d'un dossier `model/` contenant:
- model.pt (poids)
- config.json (hyperparamètres)
- vocab.json (liste ordonnée des caractères)

Usage
-----
python infer.py --model-dir model --prompt "Bonjour" --max-new-tokens 200 | cat
"""

import argparse
import json
import os
import torch
from config import GPTConfig
from model import GPTLanguageModel


def load_checkpoint(model_dir: str):
    with open(os.path.join(model_dir, 'config.json'), 'r', encoding='utf-8') as f:
        cfg = GPTConfig(**json.load(f))
    with open(os.path.join(model_dir, 'vocab.json'), 'r', encoding='utf-8') as f:
        chars = json.load(f)["chars"]
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    vocab_size = len(chars)
    model = GPTLanguageModel(config=cfg, vocab_size=vocab_size)
    sd = torch.load(os.path.join(model_dir, 'model.pt'), map_location=cfg.device)
    model.load_state_dict(sd)
    model = model.to(cfg.device)
    model.eval()
    return cfg, model, stoi, itos


def encode(s: str, stoi):
    return [stoi[c] for c in s if c in stoi]


def decode(idxs, itos):
    return ''.join([itos[i] for i in idxs])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', type=str, default='model')
    parser.add_argument('--prompt', type=str, default='')
    parser.add_argument('--max-new-tokens', type=int, default=200)
    args = parser.parse_args()

    cfg, model, stoi, itos = load_checkpoint(args.model_dir)

    if args.prompt:
        ctx = torch.tensor([encode(args.prompt, stoi)], dtype=torch.long, device=cfg.device)
    else:
        ctx = torch.zeros((1, 1), dtype=torch.long, device=cfg.device)

    with torch.no_grad():
        out = model.generate(ctx, max_new_tokens=args.max_new_tokens)[0].tolist()
    print(decode(out, itos))


if __name__ == '__main__':
    main()


