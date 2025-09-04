"""
Point d’entrée: orchestre la config, les données et le modèle, et exécute
la boucle d'entraînement et la génération. Ce fichier sert de « cours »
pratique expliquant la chaîne complète de traitement.

Rôles des modules
-----------------
- `config.py` : contient `GPTConfig`, une dataclass centralisant hyperparamètres
  (tailles, learning rate, device, etc.).
- `data.py` : 
  - `DataModule` charge le corpus, construit le vocabulaire caractère, expose
    `encode/decode` et produit des mini-batches `(x, y)`.
  - `estimate_loss(model, data, eval_iters)` estime la perte moyenne train/val.
- `model.py` : définit l’architecture `GPTLanguageModel` (embeddings, blocs
  Transformer, attention causale multi-têtes, MLP, normalisations, tête LM).

Chaîne d'entraînement (vue d’ensemble)
--------------------------------------
1) Chargement config et données, création du vocabulaire (taille |V|).
2) Instanciation du modèle avec dimension `n_embd`, `n_head`, `n_layer` et
   longueur de contexte `block_size`.
3) Boucle d’entraînement:
   - Échantillonner un batch `(x, y)` de taille `(B, T)` via `data.get_batch`.
   - Passer `x` dans le modèle -> logits `z` de taille `(B, T, |V|)`.
   - Calculer la perte d’entropie croisée avec `y`.
   - Backpropagation: `loss.backward()` calcule ∂loss/∂paramètres.
   - Optimisation AdamW: `optimizer.step()` met à jour les poids.
   - Répéter pour `max_iters` itérations.
4) Génération auto-régressive: à partir d’un contexte (ici zéro), on produit
   des tokens un par un avec `softmax` et échantillonnage multinomial.

Formules clés (rappel)
----------------------
- Softmax: pour un vecteur de logits `z` sur le vocabulaire, \( p_i = \exp(z_i)/\sum_j \exp(z_j) \)
- Entropie croisée (classification): \( \mathrm{CE}(p, y) = -\log p_{y} \)
  Sur la séquence complète, on moyenne sur les positions et les éléments de batch.
- AdamW (grands traits, par paramètre w):
  - Moments: \( m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t \), \( v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2 \)
  - Correction de biais: \( \hat m_t = m_t/(1-\beta_1^t), \hat v_t = v_t/(1-\beta_2^t) \)
  - Mise à jour Adam: \( w \leftarrow w - \eta \cdot \hat m_t/(\sqrt{\hat v_t}+\epsilon) \)
  - Décroissance L2 découplée (W decoupled): \( w \leftarrow w - \eta \cdot \lambda \cdot w \)
    (appliquée séparément, ce qui distingue AdamW d’Adam + weight decay classique).
"""

import torch
import os
import json
from config import GPTConfig
from data_token_bpe import DataModule, estimate_loss
from model import GPTLanguageModel
from dataclasses import asdict

# Fonction de save pour chars et words token

# def save_checkpoint(out_dir: str, model: GPTLanguageModel, config: GPTConfig, data: DataModule) -> None:
#     """
#     Sauvegarde un checkpoint minimal pour l'inférence autonome dans `out_dir`.

#     Contenu écrit:
#     - model.pt: poids du modèle (state_dict)
#     - config.json: hyperparamètres (dataclass -> dict)
#     - vocab.json: liste ordonnée des caractères (reconstruit stoi/itos à l'inférence)
#     """
#     os.makedirs(out_dir, exist_ok=True)
#     torch.save(model.state_dict(), os.path.join(out_dir, 'model.pt'))
#     with open(os.path.join(out_dir, 'config.json'), 'w', encoding='utf-8') as f:
#         json.dump(asdict(config), f, ensure_ascii=False, indent=2)
#     with open(os.path.join(out_dir, 'vocab.json'), 'w', encoding='utf-8') as f:
#         json.dump({"vocab": data.vocab}, f, ensure_ascii=False, indent=2)

# Fonction de save pour BPE token
def save_checkpoint(out_dir: str, model: GPTLanguageModel, config: GPTConfig, data: DataModule) -> None:
    """
    Sauvegarde un checkpoint minimal pour l'inférence autonome dans `out_dir`.
    """
    os.makedirs(out_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out_dir, 'model.pt'))
    
    with open(os.path.join(out_dir, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(asdict(config), f, ensure_ascii=False, indent=2)
    
    # --- SECTION CORRIGÉE ---
    # 1. Créer une version du vocabulaire compatible avec JSON
    # On transforme chaque valeur `bytes` en une liste d'entiers.
    serializable_vocab = {idx: list(byte_val) for idx, byte_val in data.vocab.items()}
    
    # 2. Sauvegarder ce nouveau dictionnaire
    with open(os.path.join(out_dir, 'vocab.json'), 'w', encoding='utf-8') as f:
        json.dump({"vocab": serializable_vocab}, f, ensure_ascii=False, indent=2)

def main() -> None:
    # Reproductibilité: fixe la graine pour initialisations et tirages stochastiques
    torch.manual_seed(1337)

    # 1) Config centralisée: un seul point de vérité des hyperparamètres
    config = GPTConfig()

    print(config.device)

    # 2) Données et vocabulaire: construit stoi/itos, encode/décode, split train/val
    # Permet de tokenizer par mots ou par chars 
    # data = DataModule(config)

    # Permet de tokenizer avec l'algorithme Byte Pair Encoding (BPE)
    # vocab_size limite la taille du vocabulaire defini par BPE
    data = DataModule(config, vocab_size=config.vocab_size) 

    # 3) Modèle (Transformer causal) et optimiseur AdamW
    #    - Taille d'embedding C = config.n_embd
    #    - Attention multi-têtes avec n_head têtes
    #    - Empilement de n_layer blocs pré-LN
    #    - Contexte maximum T = config.block_size
    model = GPTLanguageModel(config=config, vocab_size=data.vocab_size)
    model = model.to(config.device)
    print(sum(p.numel() for p in model.parameters()) / 1e6, 'M parameters')

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=0.1)

    # 4) Boucle d'entraînement
    #    À chaque itération:
    #    a) Évaluation périodique: on appelle `estimate_loss` (sans gradients)
    #       pour obtenir une estimation Monte Carlo de la perte train/val.
    #    b) Tirage d’un mini-batch (x, y): séquences contiguës (x) et cibles
    #       décalées d’un pas (y). Dimensions: x, y 
    #       de taille (B, T) = (config.batch_size, config.block_size).
    #    c) Avant (forward): logits z = model(x) de forme (B, T, |V|).
    #    d) Perte CE: on aplatit en (B*T, |V|) et compare aux cibles (B*T,).
    #    e) Backward: calcule les gradients via autograd.
    #    f) AdamW step: met à jour les paramètres.
    for iter in range(config.max_iters):
        if iter % config.eval_interval == 0 or iter == config.max_iters - 1:
            losses = estimate_loss(model, data, eval_iters=config.eval_iters)
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        xb, yb = data.get_batch('train')
        logits, loss = model(xb, yb)  # forward + CE si y fourni
        optimizer.zero_grad(set_to_none=True)
        loss.backward()               # rétropropagation (calcul des gradients)
        optimizer.step()              # mise à jour AdamW

    # Sauvegarde du modèle et des artefacts nécessaires à l'inférence autonome
    save_checkpoint(out_dir='model/model_tiny_shakespeare_bpe', model=model, config=config, data=data)
    print("Checkpoint sauvegardé dans le dossier 'model/' (model.pt, config.json, vocab.json)")

    # 5) Génération auto-régressive (inférence)
    #    - Contexte initial: un token zéro (peut être remplacé par un prompt)
    #    - À chaque pas, on tronque au dernier bloc de contexte (block_size), on
    #      calcule les logits du dernier pas, on applique softmax, puis on
    #      échantillonne 1 token avec multinomial et on concatène.
    context = torch.zeros((1, 1), dtype=torch.long, device=config.device)
    out = model.generate(context, max_new_tokens=500)[0].tolist()
    print(data.decode(out))  # décodage des indices en texte lisible


if __name__ == '__main__':
    main()
