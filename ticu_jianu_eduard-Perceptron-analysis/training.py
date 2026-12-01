import os
import re
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron, LogisticRegression
from sklearn.ensemble import StackingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

# ==========================================
# 1. LOAD & CLEAN DATASETS
# ==========================================
def clean_text_bert(text):
    # Keep punctuation/structure for HateBERT; strip URLs, mentions, HTML entities
    text = re.sub(r"http\S+|www\S+|@\w+|&#\d+;", "", str(text))
    return re.sub(r"\s+", " ", text).strip()

# --- DATASET 1: tdavidson/hate_speech_offensive ---
# Labels: 0 = Hate Speech, 1 = Offensive Language, 2 = Neither
ds1 = load_dataset("tdavidson/hate_speech_offensive")["train"].to_pandas()
df1 = ds1[["tweet", "class"]].rename(columns={"tweet": "text", "class": "label"})
df1["clean_text"] = df1["text"].apply(clean_text_bert)

# --- DATASET 2: ucberkeley-dlab/measuring-hate-speech ---
ds2 = load_dataset("ucberkeley-dlab/measuring-hate-speech")["train"].to_pandas()
df2 = ds2.groupby("comment_id", as_index=False).agg({
    "text": "first",
    "hate_speech_score": "mean"
})

def map_berkeley_label(score):
    if score > 0.5:
        return 0
    elif score >= -1.0:
        return 1
    else:
        return 2

df2["label"] = df2["hate_speech_score"].apply(map_berkeley_label)
df2["clean_text"] = df2["text"].apply(clean_text_bert)

print(f"Dataset 1 (Davidson) shape: {df1.shape}")
print(f"Dataset 2 (Berkeley deduplicated) shape: {df2.shape}")

# ==========================================
# 2. HATEBERT + LORA FINE-TUNING & ENCODING
# ==========================================
MODEL_NAME = "GroNLP/hateBERT"

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.encodings = tokenizer(
            list(texts), truncation=True, padding=True, max_length=max_len, return_tensors="pt"
        )
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item

def get_hatebert_lora_embeddings(df, dataset_name, epochs=2, batch_size=32, lr=2e-4):
    cache_file = f"{dataset_name}_hatebert_lora.npy"
    if os.path.exists(cache_file):
        print(f"Loading cached LoRA embeddings from {cache_file}...")
        return np.load(cache_file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nFine-tuning {MODEL_NAME} with LoRA on {dataset_name} using {device}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    base_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)

    # Apply LoRA to query & value attention projections
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["query", "value"]
    )
    model = get_peft_model(base_model, lora_config).to(device)
    model.print_trainable_parameters()

    dataset = TextDataset(df["clean_text"], df["label"], tokenizer)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    eval_loader = DataLoader(dataset, batch_size=batch_size * 2, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0, num_training_steps=len(train_loader) * epochs
    )

    # Fine-tune LoRA adapters
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        print(f"  Epoch {epoch + 1}/{epochs} | Loss: {total_loss / len(train_loader):.4f}")

    # Extract 768-dim mean-pooled embeddings from the LoRA-adapted encoder
    model.eval()
    all_embeddings = []
    with torch.no_grad():
        for batch in eval_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model.base_model.model.bert(input_ids=input_ids, attention_mask=attention_mask)
            mask = attention_mask.unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
            pooled = torch.sum(outputs.last_hidden_state * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
            all_embeddings.append(pooled.cpu().numpy())

    embeddings = np.vstack(all_embeddings)
    np.save(cache_file, embeddings)
    print(f"Saved embeddings {embeddings.shape} to {cache_file}")
    return embeddings

# ==========================================
# 3. PERCEPTRON + OOF STACKING GRID SEARCH
# ==========================================
# Align these 3 LR and 3 WD values with your teammates
LRS = [1e-1, 1e-2, 1e-3]     # Perceptron learning rates (eta0)
WDS = [1e-3, 1e-4, 1e-5]     # L2 regularization / weight decay (alpha)
STACK_SIZES = [2, 3, 4]      # Number of stacked Perceptron base learners

def evaluate_pipeline(df, dataset_name):
    X_raw = get_hatebert_lora_embeddings(df, dataset_name)
    X = StandardScaler().fit_transform(X_raw)
    y = df["label"].values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = []
    for n_learners in STACK_SIZES:
        for lr in LRS:
            for wd in WDS:
                estimators = [
                    (f"perc_{i}", Perceptron(
                        penalty="l2", alpha=wd, eta0=lr,
                        class_weight="balanced", max_iter=1000, random_state=42 + i
                    ))
                    for i in range(n_learners)
                ]

                model = StackingClassifier(
                    estimators=estimators,
                    final_estimator=LogisticRegression(max_iter=1000),
                    cv=5,
                    stack_method="decision_function",
                    n_jobs=-1
                )

                t0 = time.time()
                cv_res = cross_validate(
                    model, X, y, cv=skf,
                    scoring=["accuracy", "precision_macro", "recall_macro", "f1_macro"],
                    n_jobs=-1
                )
                elapsed = time.time() - t0

                results.append({
                    "Dataset": dataset_name,
                    "Encoder": "HateBERT-LoRA",
                    "Stack_Units": n_learners,
                    "LR": lr,
                    "WD": wd,
                    "Accuracy": f"{cv_res['test_accuracy'].mean():.4f} ± {cv_res['test_accuracy'].std():.4f}",
                    "Precision": f"{cv_res['test_precision_macro'].mean():.4f} ± {cv_res['test_precision_macro'].std():.4f}",
                    "Recall": f"{cv_res['test_recall_macro'].mean():.4f} ± {cv_res['test_recall_macro'].std():.4f}",
                    "F1-Score": f"{cv_res['test_f1_macro'].mean():.4f} ± {cv_res['test_f1_macro'].std():.4f}",
                    "Time (s)": round(elapsed, 2)
                })

    res_df = pd.DataFrame(results)
    out_csv = f"{dataset_name}_HateBERT_LoRA_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\n--- Top 5 Configurations for {dataset_name} (HateBERT + LoRA) ---")
    print(res_df.sort_values(by="F1-Score", ascending=False).head(5).to_string(index=False))
    return res_df

res_davidson = evaluate_pipeline(df1, "Davidson")
res_berkeley = evaluate_pipeline(df2, "Berkeley_MHS")