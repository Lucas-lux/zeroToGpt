import torch
import regex as re
import os
import json
from config import GPTConfig
from typing import Dict, List, Tuple
from collections import defaultdict

# --- Fonctions utilitaires (inchangées) ---

def get_stats(ids: List[int]) -> Dict[Tuple[int, int], int]:
    counts = defaultdict(int)
    for pair in zip(ids, ids[1:]):
        counts[pair] += 1
    return counts

def merge(ids: List[int], pair: Tuple[int, int], idx: int) -> List[int]:
    new_ids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
            new_ids.append(idx)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids


class DataModule:
    """
    Module de données qui entraîne un tokeniseur BPE une seule fois,
    le sauvegarde, et le recharge lors des utilisations ultérieures.
    """
    def __init__(self, config: GPTConfig, vocab_size: int = 8000):
        self.config = config
        self.target_vocab_size = vocab_size # Taille cible du vocabulaire

        # 1. Définir un chemin de sauvegarde unique pour le tokeniseur
        basename = os.path.basename(self.config.data_path).replace('.txt', '')
        self.tokenizer_path = f"bpe_{basename}_vs{self.target_vocab_size}.json"

        # 2. Vérifier si le tokeniseur est déjà entraîné
        if os.path.exists(self.tokenizer_path):
            self._load_tokenizer()
        else:
            self._train_and_save_tokenizer()

        # 3. Charger et préparer les données comme avant
        with open(self.config.data_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        data = torch.tensor(self.encode(text), dtype=torch.long)
        n = int(self.config.train_ratio * len(data))
        self.train_data = data[:n]
        self.val_data = data[n:]

    def _build_vocab_from_merges(self):
        """Construit le vocabulaire (itos) à partir des règles de fusion."""
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        for (p0, p1), idx in self.merges.items():
            self.vocab[idx] = self.vocab[p0] + self.vocab[p1]
        self.itos = self.vocab
        self.vocab_size = len(self.vocab)

    def _load_tokenizer(self):
        """Charge un tokeniseur pré-entraîné depuis un fichier."""
        print(f"Chargement du tokeniseur depuis '{self.tokenizer_path}'...")
        with open(self.tokenizer_path, 'r', encoding='utf-8') as f:
            serializable_merges = json.load(f)
        
        # Convertit les clés string "p0_p1" en tuples d'entiers (p0, p1)
        self.merges = {tuple(map(int, k.split('_'))): v for k, v in serializable_merges.items()}
        self._build_vocab_from_merges()
        print(f"Tokeniseur chargé. Taille du vocabulaire : {self.vocab_size}")

    def _train_and_save_tokenizer(self):
        """Entraîne le tokeniseur BPE et le sauvegarde sur le disque."""
        print("Le tokeniseur n'a pas été trouvé. Lancement de l'entraînement...")
        with open(self.config.data_path, 'r', encoding='utf-8') as f:
            text = f.read()

        text_chunks = re.findall(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""", text)
        text_ids = [list(chunk.encode("utf-8")) for chunk in text_chunks]
        
        self.merges = {}
        num_merges = self.target_vocab_size - 256
        
        for i in range(num_merges):
            stats = defaultdict(int)
            for chunk_ids in text_ids:
                for pair, count in get_stats(chunk_ids).items():
                    stats[pair] += count
            
            if not stats: break
            
            top_pair = max(stats, key=stats.get)
            new_id = 256 + i
            text_ids = [merge(chunk_ids, top_pair, new_id) for chunk_ids in text_ids]
            self.merges[top_pair] = new_id
            if (i+1) % 100 == 0: print(f"Fusion {i+1}/{num_merges}")

        self._build_vocab_from_merges()
        
        # Sauvegarde des fusions dans un fichier JSON
        # Convertit les clés tuple (p0, p1) en string "p0_p1" pour la sérialisation
        serializable_merges = {"_".join(map(str, k)): v for k, v in self.merges.items()}
        with open(self.tokenizer_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_merges, f, ensure_ascii=False, indent=2)
            
        print(f"Entraînement terminé. Tokeniseur sauvegardé dans '{self.tokenizer_path}'")

    def encode(self, s: str) -> List[int]:
        tokens = list(s.encode("utf-8"))
        while len(tokens) >= 2:
            stats = get_stats(tokens)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges: break
            new_id = self.merges[pair]
            tokens = merge(tokens, pair, new_id)
        return tokens

    def decode(self, idxs: List[int]) -> str:
        tokens = b"".join(self.itos.get(idx, b'') for idx in idxs)
        return tokens.decode("utf-8", errors='replace')

    def get_batch(self, split: str) -> Tuple[torch.Tensor, torch.Tensor]:
        data = self.train_data if split == 'train' else self.val_data
        ix = torch.randint(len(data) - self.config.block_size, (self.config.batch_size,))
        x = torch.stack([data[i:i + self.config.block_size] for i in ix])
        y = torch.stack([data[i + 1:i + self.config.block_size + 1] for i in ix])
        x, y = x.to(self.config.device), y.to(self.config.device)
        return x, y


@torch.no_grad()
def estimate_loss(model: torch.nn.Module, data: DataModule, eval_iters: int) -> Dict[str, float]:
    """Estime la perte moyenne sur train/val en gelant les gradients."""
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = data.get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = float(losses.mean().item())
    model.train()
    return out