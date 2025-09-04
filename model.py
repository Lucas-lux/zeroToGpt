"""
Définition de l'architecture GPT (causal Transformer) minimaliste et pédagogique.

Objectif
--------
- Implémenter un modèle de langage de type GPT au niveau caractère.
- Décomposer les briques: tête d'attention causale, multi-têtes, MLP (FeedForward),
  bloc Transformer (pré-LayerNorm), et modèle complet.
- Documenter les dimensions et formules critiques.

Notations
---------
- B: taille de batch (nombre de séquences traitées en parallèle)
- T: longueur de séquence (contexte, limité par config.block_size)
- C: dimension d'embedding (config.n_embd)
- hs: head_size = C / n_head (dimension par tête d'attention)
- d_k: dimension des clés/requêtes par tête (= hs)

Formule d'attention (par tête)
------------------------------
Soient Q, K, V \in R^{B×T×d_k}, on calcule:
  scores = Q K^T / sqrt(d_k)  \in R^{B×T×T}
  scores_masked = MaskCausal(scores)  (valeurs futures -> -inf)
  weights = softmax(scores_masked, dim=-1)
  out = weights V  \in R^{B×T×d_k}

Masque causal
-------------
On empêche la position t de regarder les positions > t. On applique un masque
triangulaire inférieure avant softmax. Les -inf deviennent 0 après softmax.

Pré-LayerNorm et connexions résiduelles
---------------------------------------
Schéma (par bloc):
  x = x + Attention(LN(x))
  x = x + MLP(LN(x))
Cette variante (pré-LN) stabilise l'optimisation et facilite les gradients.

Complexité
----------
Auto-attention dense O(T^2 · C). Pour T grands, il existe des variantes (FlashAttention,
attention clairsemée, etc.), non couvertes ici.
"""

import torch
import torch.nn as nn
from torch.nn import functional as F
from config import GPTConfig
from typing import Optional


class Head(nn.Module):
    """
    Tête d'auto-attention causale (dimension hs par tête).

    Rôle
    ----
    - Projette l'entrée x (B, T, C) en Q, K, V (B, T, hs)
    - Calcule les scores d'attention (B, T, T), applique masque causal et softmax
    - Mélange les valeurs V en sortie (B, T, hs)
    """

    def __init__(self, n_embd: int, head_size: int, block_size: int, dropout: float):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)    # K: C -> hs
        self.query = nn.Linear(n_embd, head_size, bias=False)  # Q: C -> hs
        self.value = nn.Linear(n_embd, head_size, bias=False)  # V: C -> hs
        # Buffer non entraînable: matrice triangulaire inférieure (masque causal)
        # Taille max = block_size; on découpera à T au forward.
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        k = self.key(x)   # (B, T, hs)
        q = self.query(x) # (B, T, hs)
        # Produit matriciel QK^T avec normalisation 1/sqrt(d_k) (ici d_k = hs)
        # Stabilise l'échelle des scores quand hs augmente (évite softmax trop pointu)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)  # (B, T, hs)
        # Combinaison linéaire pondérée des valeurs
        out = wei @ v      # (B, T, hs)
        return out


class MultiHeadAttention(nn.Module):
    """
    Plusieurs têtes d'attention en parallèle, concaténées et re-projetées.

    Intuition
    ---------
    Chaque tête apprend des sous-espaces différents (relation locales/globales,
    différents motifs). La concaténation enrichit la représentation, puis on
    re-projette vers C pour réinjecter dans le flux du modèle.
    """

    def __init__(self, n_embd: int, num_heads: int, head_size: int, block_size: int, dropout: float):
        super().__init__()
        self.heads = nn.ModuleList([
            Head(n_embd=n_embd, head_size=head_size, block_size=block_size, dropout=dropout)
            for _ in range(num_heads)
        ])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # (B, T, num_heads*hs) = (B, T, C)
        out = self.dropout(self.proj(out))                   # (B, T, C)
        return out


class FeedFoward(nn.Module):
    """
    MLP positionnel (C -> 4C -> C) avec ReLU et Dropout.

    - Appliqué indépendamment à chaque position temporelle (1x1 conv mentalement)
    - Le facteur 4 augmente la capacité non-linéaire (goulot inversé)
    - Alternatives courantes: GELU, SwiGLU
    """

    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """
    Bloc Transformer pré-LN avec résidus: Attention -> MLP.

    - Deux normalisations de couche (avant chaque sous-couche)
    - Deux connexions résiduelles (après attention, après MLP)
    - Favorise des gradients plus stables (pré-LN) et l'entraînement profond
    """

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_embd=n_embd, num_heads=n_head, head_size=head_size,
                                     block_size=block_size, dropout=dropout)
        self.ffwd = FeedFoward(n_embd=n_embd, dropout=dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.sa(self.ln1(x))   # résidu après attention
        x = x + self.ffwd(self.ln2(x)) # résidu après MLP
        return x


class GPTLanguageModel(nn.Module):
    """
    Modèle de langage GPT (caractère) orchestré par une config `GPTConfig`.

    Pipeline
    --------
    1) Embedding de tokens + embedding de positions (somme)
    2) Empilement de `config.n_layer` blocs Transformer
    3) LayerNorm finale + projection linéaire vers le vocabulaire (logits)
    """

    def __init__(self, config: GPTConfig, vocab_size: int):
        super().__init__()
        self.config = config

        self.token_embedding_table = nn.Embedding(vocab_size, config.n_embd)
        self.position_embedding_table = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.Sequential(*[
            Block(n_embd=config.n_embd, n_head=config.n_head,
                  block_size=config.block_size, dropout=config.dropout)
            for _ in range(config.n_layer)
        ])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, vocab_size)

        # Initialisation légère (N(0, 0.02)) pour linéaires et embeddings
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        """
        Passe avant.

        Paramètres
        ----------
        - idx: (B, T) indices des tokens
        - targets: (B, T) cibles (facultatif). Si fourni -> calcule la CE.

        Étapes
        -----
        - tok_emb = Embedding(idx) -> (B, T, C)
        - pos_emb = Embedding(arange(T)) -> (T, C), broadcasté en (B, T, C)
        - x = tok_emb + pos_emb -> blocs -> LN -> logits (B, T, |V|)
        """
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=self.config.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """
        Génération auto-régressive de `max_new_tokens` tokens.

        - Tronque le contexte aux `block_size` derniers tokens (fenêtre glissante)
        - Ne garde que les logits du dernier pas (t = -1)
        - Convertit en probabilités (softmax) et échantillonne 1 token
        - Concatène et boucle
        """
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

