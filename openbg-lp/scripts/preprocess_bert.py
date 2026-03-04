import torch
import pandas as pd
from transformers import BertTokenizer, BertModel
from tqdm import tqdm
import os

# 1. Configure paths
DATA_PATH = "datasets/openbg500/raw/OpenBG500-L_entity2text.tsv"
SAVE_PATH = "cache/entity_bert_emb.pt"
MODEL_NAME = "bert-base-chinese"  # Can also be a specific local path

# Ensure the cache directory exists
os.makedirs("cache", exist_ok=True)

def main():
    # 2. Check device: Use Mac's GPU (MPS)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # 3. Load pre-trained model
    print("Loading BERT model...")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model = BertModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    # 4. Read data
    df = pd.read_csv(DATA_PATH, sep='\t', header=None, names=['entity_id', 'text'])
    df['text'] = df['text'].fillna("无").astype(str)
    texts = df['text'].tolist()
    
    embeddings = []
    
    # 5. Batch vector extraction (Batch processing)
    batch_size = 32 
    print(f"Starting feature extraction, total {len(texts)} entries...")
    
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size)):
            batch_texts = texts[i:i + batch_size]
            # Tokenize text and convert to tensors
            inputs = tokenizer(batch_texts, padding=True, truncation=True, 
                              max_length=64, return_tensors="pt").to(device)
            
            # Pass through BERT
            outputs = model(**inputs)
            
            # Take [CLS] token as semantic representation of the whole sentence (dimension: 768)
            cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu()
            embeddings.append(cls_embeddings)

    # 6. Merge and save
    all_embeddings = torch.cat(embeddings, dim=0)
    torch.save(all_embeddings, SAVE_PATH)
    print(f"✅ Feature extraction completed! Saved to: {SAVE_PATH}")
    print(f"Vector shape: {all_embeddings.shape}") # Expected shape: [total number of entities, 768]

if __name__ == "__main__":
    main()
