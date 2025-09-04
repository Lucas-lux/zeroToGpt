"""
Gestion des données pour entraînement/validation d'un GPT caractère.

Fonctions principales
---------------------
- Lecture du corpus brut (fichier texte) et création du vocabulaire caractère.
- Encodage (str -> indices), décodage (indices -> str).
- Découpage entraînement/validation selon un ratio configurable.
- Génération de mini-batches (x, y) contigus pour l'apprentissage auto-régressif.

Notes
-----
- x[b, t] prédit y[b, t] = token suivant.
- Le batching prélève des fenêtres de longueur `block_size` à des positions
  de départ aléatoires pour diversifier les contextes vus par le modèle.
"""

from typing import Dict, List, Tuple
import torch
from config import GPTConfig


class DataModule:
    """
    Module de données minimal pour modèle de langage caractère.

    - Lit le fichier brut `config.data_path`
    - Construit le vocabulaire et les mappings (stoi/itos)
    - Expose `encode`, `decode`, `vocab_size`
    - Fournit `get_batch(split)` pour produire des paires (x, y)
    """

    def __init__(self, config: GPTConfig):
        self.config = config

        # Lecture du corpus brut. Chaque caractère devient un token unique.
        with open(self.config.data_path, 'r', encoding='utf-8') as f:
            self.text = f.read()

        # Vocabulaire et mappings
        # Vocabulaire: tri pour un ordre stable, stoï/itos pour aller-retour
        self.chars = sorted(list(set(self.text)))
        self.vocab_size = len(self.chars)
        self.stoi: Dict[str, int] = {ch: i for i, ch in enumerate(self.chars)}
        self.itos: Dict[int, str] = {i: ch for i, ch in enumerate(self.chars)}

        # Encodage complet du texte et split train/val
        # Encodage complet en indices puis split train/val selon `train_ratio`
        data = torch.tensor(self.encode(self.text), dtype=torch.long)
        n = int(self.config.train_ratio * len(data))
        self.train_data = data[:n]
        self.val_data = data[n:]

    def encode(self, s: str) -> List[int]:
        """Transforme une chaîne en liste d'indices selon `stoi`."""
        return [self.stoi[c] for c in s]

    def decode(self, idxs: List[int]) -> str:
        """Transforme une liste d'indices en chaîne selon `itos`."""
        return ''.join([self.itos[i] for i in idxs])

    def get_batch(self, split: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retourne un batch (x, y) sur le device configuré.

        Batching auto-régressif
        -----------------------
        - Sélectionne `batch_size` positions i aléatoires dans le split choisi
        - x[b] = data[i : i + block_size]
        - y[b] = data[i + 1 : i + block_size + 1]
        """
        data = self.train_data if split == 'train' else self.val_data
        ix = torch.randint(len(data) - self.config.block_size, (self.config.batch_size,))
        x = torch.stack([data[i:i + self.config.block_size] for i in ix])
        y = torch.stack([data[i + 1:i + self.config.block_size + 1] for i in ix])
        x = x.to(self.config.device)
        y = y.to(self.config.device)
        return x, y


@torch.no_grad()
def estimate_loss(model: torch.nn.Module, data: DataModule, eval_iters: int) -> Dict[str, float]:
    """
    Estime la perte moyenne sur train/val en gelant les gradients.

    Procédure
    ---------
    - Passe le modèle en eval() (dropout figé)
    - Moyenne la perte sur `eval_iters` mini-batches pour chaque split
    - Revient en train() à la fin
    """
    out: Dict[str, float] = {}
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

