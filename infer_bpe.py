# infer.py
import torch
import os
import json
import argparse
from collections import defaultdict

# --- Importations de votre projet ---
from model import GPTLanguageModel 
from config import GPTConfig 

# --- Fonctions utilitaires BPE (nécessaires pour l'encodage/décodage) ---
def get_stats(ids: list) -> dict:
    counts = defaultdict(int)
    for pair in zip(ids, ids[1:]):
        counts[pair] += 1
    return counts

def merge(ids: list, pair: tuple, idx: int) -> list:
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

# --- Classe Tokenizer autonome pour l'inférence ---
class BPETokenizer:
    """Charge et utilise un tokeniseur BPE pré-entraîné."""
    def __init__(self):
        self.merges = {}
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        self.itos = self.vocab
        self.vocab_size = 256

    def load(self, file_path: str):
        print(f"Chargement du tokeniseur depuis '{file_path}'...")
        with open(file_path, 'r', encoding='utf-8') as f:
            serializable_merges = json.load(f)
        
        self.merges = {tuple(map(int, k.split('_'))): v for k, v in serializable_merges.items()}
        
        for (p0, p1), idx in self.merges.items():
            self.vocab[idx] = self.vocab[p0] + self.vocab[p1]
            
        self.itos = self.vocab
        self.vocab_size = len(self.vocab)
        print(f"Tokeniseur BPE chargé. Taille du vocabulaire : {self.vocab_size}")

    def encode(self, text: str) -> list[int]:
        tokens = list(text.encode("utf-8"))
        while len(tokens) >= 2:
            stats = get_stats(tokens)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            new_id = self.merges[pair]
            tokens = merge(tokens, pair, new_id)
        return tokens

    def decode(self, ids: list[int]) -> str:
        tokens = b"".join(self.itos.get(idx, b'') for idx in ids)
        return tokens.decode("utf-8", errors='replace')

# --- Script principal ---
def main():
    # 1. Définition des arguments de la ligne de commande
    parser = argparse.ArgumentParser(description="Génère du texte à partir d'un modèle GPT entraîné avec un tokeniseur BPE.")
    parser.add_argument('--model-dir', type=str, required=True, help="Dossier contenant model.pt et config.json.")
    parser.add_argument('--prompt', type=str, default="\n", help="Texte de départ pour la génération. Par défaut, un saut de ligne.")
    parser.add_argument('--max-new-tokens', type=int, default=500, help="Nombre maximum de nouveaux tokens à générer.")
    args = parser.parse_args()
    
    # --- Chargement du modèle et du tokeniseur ---
    # Charger la configuration
    config_path = os.path.join(args.model_dir, 'config.json')
    with open(config_path, 'r') as f:
        config_dict = json.load(f)
    config = GPTConfig(**config_dict)

    # Charger le tokeniseur BPE. Le script retrouve le nom du fichier automatiquement.
    basename = os.path.basename(config.data_path).replace('.txt', '')
    tokenizer_path = f"bpe_{basename}_vs{config.vocab_size}.json"
    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError(f"Fichier tokeniseur non trouvé: {tokenizer_path}. Assurez-vous qu'il est dans le dossier racine du projet.")
    
    tokenizer = BPETokenizer()
    tokenizer.load(tokenizer_path)

    # Initialiser le modèle avec la bonne taille de vocabulaire
    config.vocab_size = tokenizer.vocab_size
    model = GPTLanguageModel(config=config, vocab_size=config.vocab_size)
    
    # Charger les poids du modèle
    state_dict = torch.load(os.path.join(args.model_dir, 'model.pt'), map_location=config.device)
    model.load_state_dict(state_dict)
    
    model.eval()
    model.to(config.device)

    # --- Génération ---
    start_ids = tokenizer.encode(args.prompt)
    x = (torch.tensor(start_ids, dtype=torch.long, device=config.device)[None, ...])

    with torch.no_grad():
        y = model.generate(x, args.max_new_tokens)
        output_text = tokenizer.decode(y[0].tolist())
        print(output_text)

if __name__ == '__main__':
    main()