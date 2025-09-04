"""
Configuration centralisée pour l'entraînement et l'inférence du mini-GPT.

Objectif
--------
- Regrouper en un seul endroit tous les hyperparamètres importants du projet
  (données, entraînement, architecture) pour faciliter la reproductibilité,
  le suivi des expériences et la réutilisation entre modules.

Utilisation
-----------
- Importer et instancier `GPTConfig`, puis passer l'instance aux fonctions
  et classes qui en ont besoin (chargement des données, modèle, entraînement).
- Modifier les valeurs par défaut ici pour établir une configuration de base,
  ou créer une nouvelle instance en surchargeant certains champs.

Notes pratiques
---------------
- Les valeurs par défaut sont adaptées à un petit modèle pédagogique et à un
  dataset texte simple. Pour des datasets volumineux, augmenter `n_embd`,
  `n_layer`, `n_head`, et ajuster `batch_size`, `block_size` et `learning_rate`.
- Le champ `device` détecte automatiquement CUDA si disponible.
"""

from dataclasses import dataclass
import torch


@dataclass
class GPTConfig:
    # Données
    # Chemin vers le fichier texte brut utilisé pour l'entraînement.
    # Format attendu: un corpus texte unique (une grande chaîne de caractères).
    data_path: str = 'data/input_tiny_shakespeare.txt'

    # Fraction du dataset à utiliser pour l'entraînement (reste pour la validation).
    # 0.9 => 90% train, 10% validation. Ajuster selon la taille du corpus.
    train_ratio: float = 0.9

    # Entraînement
    # Nombre de séquences traitées par itération (gradient step).
    # Plus grand => meilleur usage GPU mais plus de mémoire requise.
    batch_size: int = 64

    # Longueur (en tokens) du contexte maximum que le modèle voit.
    # Plus grand => meilleure modélisation des dépendances longues mais
    # coût quadratique en attention (mémoire/temps).
    block_size: int = 512

    # Nombre total d'itérations d'optimisation (steps).
    # Augmenter pour de meilleures performances jusqu'au sur-apprentissage.
    max_iters: int = 2000

    # Fréquence (en steps) d'évaluation sur le set de validation.
    eval_interval: int = 250

    # Nombre d'itérations utilisées pour estimer la métrique de validation
    # (moyenne multi-batch pour stabiliser l'estimation).
    eval_iters: int = 200

    # Taille du vocabulaire pour l'entrainement du BPE pour tokeniser mais mots
    vocab_size: int = 2000

    # Taux d'apprentissage de l'optimiseur (Adam / AdamW typiquement).
    # Valeurs usuelles: 1e-4 à 3e-4 pour petits modèles; à ajuster avec le batch.
    learning_rate: float = 3e-4 

    # Probabilité de dropout appliqué dans le modèle (régularisation).
    # 0.0 désactive le dropout; 0.1-0.5 courant selon la taille de données.
    dropout: float = 0.4

    # Périphérique d'exécution: 'cuda' si une GPU CUDA est dispo, sinon 'cpu'.
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Modèle
    # Dimension de l'espace d'embedding et des états internes du transformeur.
    # Plus grand => capacité accrue, coût mémoire/temps plus élevé.
    n_embd: int = 256 
    # Nombre de têtes d'attention par bloc (n_embd doit être divisible par n_head).
    # Plus de têtes => meilleure expressivité angulaire, coût similaire si n_embd fixe.
    n_head: int = 4

    # Nombre de blocs transformeur empilés (profondeur du réseau).
    # Plus grand => capacité accrue, mais temps/mémoire plus élevés.
    n_layer: int = 4

