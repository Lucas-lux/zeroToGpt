### nanoGPT pédagogique (caractère) — Cours/Atelier complet

Implémentation minimaliste et didactique d’un modèle de langage de type GPT au niveau caractère. Le dépôt montre de bout en bout comment:
- construire un vocabulaire caractère à partir d’un corpus brut,
- entraîner un Transformer causal (pré-LayerNorm) avec AdamW,
- générer du texte de manière auto-régressive.

Ce projet est pensé comme un support de cours inspiré des contenus d’Andrej Karpathy, pour apprendre en lisant et en modifiant un code simple mais fidèle aux concepts clés.

### Points clés
- **Simplicité**: code court, clair et annoté.
- **De bout en bout**: chargement des données → entraînement → génération.
- **Config unique**: tous les hyperparamètres dans `config.py`.
- **Char-level**: vocabulaire de caractères (pas de BPE), idéal pour l’apprentissage.

### Structure du dépôt
```
.
├─ gpt.py        # Point d’entrée: orchestre config, données, entraînement, génération
├─ data.py       # Chargement corpus, vocabulaire caractère, batches (x, y), éval
├─ model.py      # Architecture GPT (têtes d’attention, blocs, tête LM, génération)
├─ config.py     # Dataclass GPTConfig: hyperparamètres entraînement/modèle
├─ input.txt     # Corpus texte brut (à fournir/adapter)
└─ README.md
```

### Architecture et flux
- **`config.py`**: `GPTConfig` regroupe le chemin des données, la taille des séquences (`block_size`), la taille d’embedding, le nombre de têtes/blocs, le `dropout`, le `learning_rate`, etc. Le device est choisi automatiquement (CUDA si dispo, sinon CPU).
- **`data.py`**: `DataModule` lit `input.txt`, construit `stoi/itos`, encode/décode, découpe train/val selon `train_ratio` et fournit `get_batch(split)` pour des fenêtres contiguës de longueur `block_size`. `estimate_loss` évalue la perte moyenne sur train/val sans gradients.
- **`model.py`**: `GPTLanguageModel` implémente un Transformer causal pré-LN: embeddings de tokens et positions, empilement de `Block` (multi-head attention + MLP), `LayerNorm` finale, et projection vers le vocabulaire. Méthode `generate` pour la génération auto-régressive. Initialisation légère des poids incluse (`_init_weights`).
- **`gpt.py`**: boucle d’entraînement AdamW, évaluation périodique, puis génération de texte à la fin à partir d’un contexte minimal.

### Prérequis
- Python ≥ 3.9
- [PyTorch](https://pytorch.org/get-started/locally/) (CPU ou CUDA selon votre machine)

### Installation rapide
```bash
python -m venv .venv
.\.venv\Scripts\activate  # Windows PowerShell
pip install torch
```
Astuce: suivez l’assistant d’installation PyTorch pour choisir la bonne commande (CUDA/CPU) via la page « Get Started ».

### Données (corpus)
- Placez votre corpus brut dans `input.txt` à la racine du projet.
- Le vocabulaire est construit au niveau caractère à partir de ce fichier.
- Paramétrez le ratio d’entraînement/validation via `GPTConfig.train_ratio`.

### Configuration
Tous les hyperparamètres sont dans `config.py` (dataclass `GPTConfig`). Valeurs par défaut actuelles:
- **data_path**: `input.txt`
- **train_ratio**: `0.9`
- **batch_size**: `64`
- **block_size**: `256`
- **max_iters**: `5000`
- **eval_interval**: `500`
- **eval_iters**: `200`
- **learning_rate**: `3e-4`
- **dropout**: `0.2`
- **device**: `cuda` si dispo, sinon `cpu`
- **n_embd**: `384`
- **n_head**: `6`
- **n_layer**: `6`

Pour modifier, éditez `config.py` avant l’exécution. Exemple: réduire `block_size` si votre GPU/CPU manque de mémoire.

### Entraîner et générer
```bash
python gpt.py | cat
```
Ce script:
- fixe une graine aléatoire (reproductibilité),
- instancie `GPTConfig`, `DataModule` et `GPTLanguageModel`,
- entraîne avec AdamW pendant `max_iters` itérations en journalisant une estimation de la perte train/val toutes les `eval_interval` itérations,
- génère ensuite ~500 nouveaux caractères et affiche le texte décodé.

### Conseils de performance
- Utilisez un GPU CUDA si possible pour accélérer l’entraînement.
- Ajustez `batch_size` et `block_size` en fonction de la mémoire disponible.
- Un `dropout` plus élevé peut régulariser mais ralentit légèrement la convergence.

### Limitations et périmètre
- Vocabulaire caractère uniquement (pas de tokenisation subword/BPE).
- Auto-attention dense en O(T²): `block_size` trop grand peut être coûteux.

### Sauvegarde et inférence autonome
Après l'entraînement, un checkpoint est automatiquement écrit dans `model/`:
- `model.pt`: poids du modèle (state_dict)
- `config.json`: configuration complète `GPTConfig`
- `vocab.json`: liste ordonnée des caractères du vocabulaire (`chars`)

Pour interroger le modèle sans réentraîner, utilisez `infer.py` (voir plus bas).

### Références et inspirations
- Cours « Neural Networks: Zero To Hero » d’Andrej Karpathy — voir la page officielle: [Zero To Hero](https://karpathy.ai/zero-to-hero.html)
- Implémentation de référence: [nanoGPT (GitHub)](https://github.com/karpathy/nanoGPT)

### Licence
MIT
