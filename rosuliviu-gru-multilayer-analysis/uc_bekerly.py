"""
Hate speech detection: HateBERT (LoRA) -> multilayer GRU (left-to-right) -> pooling -> classifier.
Unit: GRU | Architecture: Multilayer (stacked GRU layers)

Install:
    pip install transformers torch peft optuna scikit-learn pandas matplotlib better-profanity datasets

Run:
    python main.py
Choose what runs with STEPS_TO_RUN below.
"""
import gc
import html
import json
import os
import random
import re
import time
import unicodedata
from dataclasses import asdict, dataclass, replace
from functools import lru_cache

import datasets
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import torch
from better_profanity import profanity
from peft import LoraConfig, get_peft_model
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import (ENGLISH_STOP_WORDS, CountVectorizer,
                                             TfidfVectorizer)
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

DATASET_NAME = "measuring_hate_speech"
SMOKE_TEST_SIZE = None      

STEPS_TO_RUN = ["eda", "tokenizer_check", "train"]

# 1. CONFIGURATION
SEED = 42
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = DEVICE == "cuda"                  # mixed precision only on GPU (set False if loss is nan)

HF_DATASET_ID = "ucberkeley-dlab/measuring-hate-speech"
DATASET_CONFIG = "default"
HATE_THRESHOLD = 0.5                        # hate_speech_score > 0.5 -> hateful
CLASS_NAMES = {0: "not hate", 1: "hate"}
NUM_CLASSES = len(CLASS_NAMES)

ENCODER_IDS = {"hatebert": "GroNLP/hateBERT", "bertweet": "vinai/bertweet-base"}
MAX_LENGTH = 128                            # maximum subword tokens per text

# preprocessing
MIN_WORDS = 3
MIN_LETTER_RATIO = 0.4
MIN_UNIQUE_WORD_RATIO = 0.3
TEST_FRACTION = 0.15
VALIDATION_FRACTION = 0.15

# training details
WARMUP_FRACTION = 0.1
MAX_GRADIENT_NORM = 1.0
DECISION_THRESHOLD = 0.5
ENCODER_PARAMETER_PREFIX = "encoder."
LORA_TARGET_MODULES = ["query", "value"]
LORA_DROPOUT = 0.1
MASKED_MAX_FILL_VALUE = -1e4

# reduced plan for the expensive steps (6 GB GPU)
CV_FOLDS = 3
CV_EPOCHS = 2
EARLY_STOPPING_FRACTION = 0.1
TUNING_TRIALS = 8
TUNING_EPOCHS = 2
TUNING_TRAIN_FRACTION = 0.25
ABLATION_TRAIN_FRACTION = 0.5
ABLATION_EPOCHS = 2
SCALABILITY_FRACTIONS = [0.1, 0.25, 0.5, 1.0]
SCALABILITY_EPOCHS = 1
INFERENCE_BATCH_SIZES = [1, 8, 32, 64, 128]
INFERENCE_SAMPLES = 512

BEST_SETTINGS_PATH = f"{OUT_DIR}/{DATASET_NAME}_best_settings.json"

pd.set_option("display.max_colwidth", None)
pd.set_option("display.width", 200)


# 2. SETTINGS (everything that tuning / ablation can change)
@dataclass(frozen=True)
class Settings:
    # encoder
    encoder_name: str = "hatebert"
    use_lora: bool = True
    lora_rank: int = 8
    freeze_encoder: bool = False        # only used when use_lora is False

    # multilayer GRU (left-to-right, stacked)
    use_gru: bool = True
    gru_layers: int = 2
    gru_hidden_size: int = 128
    bidirectional: bool = False         # only switched on in the ablation, as a comparison

    # classifier
    pooling: str = "mean_max"           # "mean_max" or "mean"
    dropout: float = 0.3

    # training
    epochs: int = 3
    batch_size: int = 32                # use 16 if the GPU runs out of memory
    encoder_learning_rate: float = 2e-4
    head_learning_rate: float = 1e-3
    weight_decay: float = 0.01


def save_settings(settings, path):
    with open(path, "w") as file:
        json.dump(asdict(settings), file, indent=2)


def load_best_settings():
    """Settings found by tuning, or the defaults if tuning has not been run yet."""
    if not os.path.exists(BEST_SETTINGS_PATH):
        print("no tuned settings found, using the defaults")
        return Settings()
    with open(BEST_SETTINGS_PATH) as file:
        return Settings(**json.load(file))


# 3. DATA LOADING
def load_data():
    """One row per comment (the raw data has one row per annotator rating)."""
    raw = datasets.load_dataset(HF_DATASET_ID, DATASET_CONFIG)["train"].to_pandas()
    df = (raw.groupby("comment_id")
             .agg(text=("text", "first"), score=("hate_speech_score", "mean"))
             .reset_index())
    df["label"] = (df["score"] > HATE_THRESHOLD).astype(int)

    print("annotation rows:", len(raw))
    print("unique comments:", len(df))
    print(df["label"].value_counts())
    return df


# 4. PREPROCESSING
SCRIPT_PATTERN = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
LINK_PATTERN = re.compile(r"http\S+|www\.\S+")
HANDLE_PATTERN = re.compile(r"@\w+")
WORD_PATTERN = re.compile(r"\b\w+\b")
QUOTE_AND_DASH_REPLACEMENTS = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-",
}


def split_into_words(text):
    """Simple word splitter, used for statistics and filtering only."""
    return WORD_PATTERN.findall(text.lower())


def remove_html(text):
    text = html.unescape(text)
    text = SCRIPT_PATTERN.sub(" ", text)
    return HTML_TAG_PATTERN.sub(" ", text)


def mask_links_and_handles(text):
    text = LINK_PATTERN.sub("URL", text)
    return HANDLE_PATTERN.sub("@USER", text)


def normalize_quotes_and_dashes(text):
    for old_character, new_character in QUOTE_AND_DASH_REPLACEMENTS.items():
        text = text.replace(old_character, new_character)
    return text


def shorten_repetitions(text):
    text = re.sub(r"([!?.,])\1{2,}", r"\1\1", text)   # "!!!!!" -> "!!"
    return re.sub(r"(.)\1{3,}", r"\1\1\1", text)      # "soooooo" -> "sooo"


def normalize_whitespace(text):
    return re.sub(r"\s+", " ", text).strip()


def clean_text(text):
    """Clean one text. Case is kept: HateBERT's tokenizer lowercases by itself."""
    text = unicodedata.normalize("NFKC", str(text))
    text = remove_html(text)
    text = mask_links_and_handles(text)
    text = normalize_quotes_and_dashes(text)
    text = shorten_repetitions(text)
    return normalize_whitespace(text)


def has_enough_words(text):
    return len(split_into_words(text)) >= MIN_WORDS


def has_enough_letters(text):
    letter_count = sum(character.isalpha() for character in text)
    return letter_count / max(len(text), 1) > MIN_LETTER_RATIO


def is_not_repetitive(text):
    words = split_into_words(text)
    return len(set(words)) / max(len(words), 1) > MIN_UNIQUE_WORD_RATIO


def clean_dataframe(df):
    """Clean every text, then drop short, junk, repetitive and duplicate records."""
    cleaned = df.copy()
    cleaned["text"] = cleaned["text"].map(clean_text)
    keep = (cleaned["text"].map(has_enough_words)
            & cleaned["text"].map(has_enough_letters)
            & cleaned["text"].map(is_not_repetitive))
    cleaned = cleaned[keep].drop_duplicates(subset="text")

    print(f"removed {len(df) - len(cleaned)} records ({len(df)} -> {len(cleaned)})")
    print(cleaned["label"].value_counts())
    return cleaned


def split_dataframe(df):
    """Train / validation / test, stratified by label (no comment is in two splits)."""
    train_and_validation, test = train_test_split(
        df, test_size=TEST_FRACTION, stratify=df["label"], random_state=SEED)
    validation_share = VALIDATION_FRACTION / (1 - TEST_FRACTION)
    train, validation = train_test_split(
        train_and_validation, test_size=validation_share,
        stratify=train_and_validation["label"], random_state=SEED)
    return train, validation, test


def prepare_data():
    """Load, clean, optionally subsample (smoke test) and split."""
    df_raw = load_data()
    df_clean = clean_dataframe(df_raw)

    if SMOKE_TEST_SIZE:
        df_clean = df_clean.sample(SMOKE_TEST_SIZE, random_state=SEED)
        df_raw = df_raw.loc[df_clean.index]   # keep before/after comparisons on the same records
        print(f"SMOKE TEST: using {len(df_clean)} records")

    train_df, validation_df, test_df = split_dataframe(df_clean)
    for split_name, split_df in [("train", train_df), ("validation", validation_df), ("test", test_df)]:
        print(f"{split_name:<11} {len(split_df):>6} records, {split_df['label'].mean():.1%} hate")
    assert not set(train_df.index) & set(test_df.index)
    assert not set(train_df.index) & set(validation_df.index)
    assert not set(validation_df.index) & set(test_df.index)
    return df_raw, df_clean, train_df, validation_df, test_df


# 5. EXPLORATORY DATA ANALYSIS
WORD_REGEX = r"(?u)\b[a-zA-Z]{2,}\b"
# our own placeholders and contraction fragments carry no meaning
STOP_WORDS = list(ENGLISH_STOP_WORDS | {"user", "url", "don", "ve", "ll"})


def plot_class_distribution(df):
    class_counts = df["label"].value_counts().sort_index()
    class_labels = [CLASS_NAMES[label] for label in class_counts.index]
    percentages = class_counts / class_counts.sum()

    figure, axis = plt.subplots(figsize=(5, 4))
    bars = axis.bar(class_labels, class_counts.values, color="skyblue")
    axis.bar_label(bars, labels=[f"{count}\n({share:.1%})"
                                 for count, share in zip(class_counts, percentages)])
    axis.set_title(f"Distribution of classes ({DATASET_NAME})")
    axis.set_xlabel("Class")
    axis.set_ylabel("Frequency")
    axis.set_ylim(0, class_counts.max() * 1.15)
    figure.tight_layout()
    figure.savefig(f"{OUT_DIR}/{DATASET_NAME}_class_distribution.png", dpi=150)
    plt.close(figure)
    print(f"Majority / minority ratio: {class_counts.max() / class_counts.min():.2f}")


def describe_texts(texts, group_name):
    words_per_text = texts.map(split_into_words)
    words_in_each_text = words_per_text.map(len)
    all_words = [word for words in words_per_text for word in words]
    return {
        "Class": group_name,
        "Mean": round(words_in_each_text.mean(), 2),
        "Min": words_in_each_text.min(),
        "Max": words_in_each_text.max(),
        "StdDev": round(words_in_each_text.std(), 2),
        "Unique": len(set(all_words)),
        "All": len(all_words),
    }


def build_token_statistics(df):
    """One row per class plus one row for the entire dataset."""
    rows = [describe_texts(df.loc[df["label"] == label, "text"], class_name)
            for label, class_name in CLASS_NAMES.items()]
    rows.append(describe_texts(df["text"], "Entire dataset"))
    return pd.DataFrame(rows).set_index("Class")


def choose_bins(measure_name, x_max):
    if measure_name == "Word count":
        return np.arange(0, int(x_max) + 2)   # one bin per whole number
    return 60


def plot_length_distributions(df_before, df_after):
    measures = {
        "Character length": lambda texts: texts.str.len(),
        "Word count": lambda texts: texts.map(split_into_words).map(len),
    }
    figure, axes = plt.subplots(2, 2, figsize=(11, 7))
    for row, (measure_name, measure) in enumerate(measures.items()):
        values_before, values_after = measure(df_before["text"]), measure(df_after["text"])
        x_max = max(values_before.quantile(0.99), values_after.quantile(0.99))
        for column, (stage, values) in enumerate([("raw", values_before), ("cleaned", values_after)]):
            axis = axes[row, column]
            axis.hist(values, bins=choose_bins(measure_name, x_max), range=(0, x_max),
                      color="steelblue", edgecolor="black")
            axis.set_title(f"{measure_name} ({stage})")
            axis.set_xlabel(measure_name)
            axis.set_ylabel("Frequency")
    figure.suptitle(f"Before vs after cleaning ({DATASET_NAME})")
    figure.tight_layout()
    figure.savefig(f"{OUT_DIR}/{DATASET_NAME}_length_distributions.png", dpi=150)
    plt.close(figure)


def get_group_masks(df):
    masks = {"Entire dataset": np.ones(len(df), dtype=bool)}
    for label, class_name in CLASS_NAMES.items():
        masks[class_name] = (df["label"] == label).to_numpy()
    return masks


def build_top_words_table(df, top_n=10):
    """Most representative words per group = highest average TF-IDF score."""
    vectorizer = TfidfVectorizer(stop_words=STOP_WORDS, min_df=5, max_df=0.5,
                                 token_pattern=WORD_REGEX)
    tfidf_matrix = vectorizer.fit_transform(df["text"]).tocsr()
    vocabulary = np.array(vectorizer.get_feature_names_out())

    top_words = {}
    for group_name, mask in get_group_masks(df).items():
        average_scores = np.asarray(tfidf_matrix[mask].mean(axis=0)).ravel()
        best_word_ids = average_scores.argsort()[::-1][:top_n]
        top_words[group_name] = " ".join(vocabulary[best_word_ids])
    return pd.DataFrame({"Top-10 words": top_words})


def build_top_topic_table(df, n_topics=6, top_n=10):
    """Most representative topic per group = topic with the highest average weight."""
    vectorizer = CountVectorizer(stop_words=STOP_WORDS, min_df=5, max_df=0.5,
                                 token_pattern=WORD_REGEX)
    word_counts = vectorizer.fit_transform(df["text"])
    vocabulary = np.array(vectorizer.get_feature_names_out())

    topic_model = LatentDirichletAllocation(n_components=n_topics, learning_method="online",
                                            random_state=SEED, n_jobs=-1)
    topic_weights = topic_model.fit_transform(word_counts)

    top_topics = {}
    for group_name, mask in get_group_masks(df).items():
        best_topic = topic_weights[mask].mean(axis=0).argmax()
        best_word_ids = topic_model.components_[best_topic].argsort()[::-1][:top_n]
        top_topics[group_name] = f"Topic {best_topic}: " + " ".join(vocabulary[best_word_ids])
    return pd.DataFrame({"Top-1 topic": top_topics})


def censor_table(table):
    """Masked copy of a text table (the hate class contains slurs)."""
    return table.apply(lambda column: column.map(profanity.censor))


def run_eda(df_raw, df_clean):
    plot_class_distribution(df_clean)

    stats_before = build_token_statistics(df_raw)
    stats_after = build_token_statistics(df_clean)
    print("BEFORE cleaning")
    print(stats_before)
    print("\nAFTER cleaning")
    print(stats_after)
    stats_before.to_csv(f"{OUT_DIR}/{DATASET_NAME}_token_statistics_before.csv")
    stats_after.to_csv(f"{OUT_DIR}/{DATASET_NAME}_token_statistics_after.csv")

    plot_length_distributions(df_raw, df_clean)

    top_words = build_top_words_table(df_clean)
    top_topics = build_top_topic_table(df_clean)
    # uncensored copies stay on disk only; printed and report versions are masked
    top_words.to_csv(f"{OUT_DIR}/{DATASET_NAME}_top_words.csv")
    top_topics.to_csv(f"{OUT_DIR}/{DATASET_NAME}_top_topics.csv")
    censor_table(top_words).to_csv(f"{OUT_DIR}/{DATASET_NAME}_top_words_censored.csv")
    censor_table(top_topics).to_csv(f"{OUT_DIR}/{DATASET_NAME}_top_topics_censored.csv")
    print(censor_table(top_words))
    print(censor_table(top_topics))


# 6. TOKENIZATION
@lru_cache(maxsize=None)
def load_tokenizer(encoder_name):
    return AutoTokenizer.from_pretrained(ENCODER_IDS[encoder_name])


def count_subword_tokens(texts, tokenizer):
    """Tokens per text, including the special tokens [CLS] and [SEP]."""
    encoded = tokenizer(texts.tolist(), truncation=False)
    return [len(token_ids) for token_ids in encoded["input_ids"]]


def make_data_loader(df, encoder_name, batch_size, shuffle):
    """Tokenize (padding + truncation) and wrap the texts in a DataLoader."""
    encoded = load_tokenizer(encoder_name)(df["text"].tolist(), truncation=True,
                                           padding="max_length", max_length=MAX_LENGTH,
                                           return_tensors="pt")
    dataset = TensorDataset(encoded["input_ids"], encoded["attention_mask"],
                            torch.tensor(df["label"].values))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def trim_padding(input_ids, attention_mask):
    """Cut the padding that no text in this batch uses (faster training)."""
    longest_text = int(attention_mask.sum(dim=1).max())
    return input_ids[:, :longest_text], attention_mask[:, :longest_text]


def run_tokenizer_check(train_df):
    tokenizer = load_tokenizer("hatebert")
    token_counts = pd.Series(count_subword_tokens(train_df["text"], tokenizer))
    print(token_counts.describe())
    for max_length in [64, 128, 192, 256]:
        print(f"max_length={max_length}: {(token_counts > max_length).mean():.1%} of texts get cut")


# 7. MODEL: Transformer (LoRA) -> multilayer GRU -> pooling -> classifier
def build_encoder(settings):
    """Load the Transformer and add LoRA adapters (or freeze it, for the ablation)."""
    encoder = AutoModel.from_pretrained(ENCODER_IDS[settings.encoder_name])

    if settings.use_lora:
        lora_config = LoraConfig(r=settings.lora_rank, lora_alpha=2 * settings.lora_rank,
                                 lora_dropout=LORA_DROPOUT, target_modules=LORA_TARGET_MODULES,
                                 bias="none")
        return get_peft_model(encoder, lora_config)

    if settings.freeze_encoder:
        for parameter in encoder.parameters():
            parameter.requires_grad = False
    return encoder


def masked_mean(features, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(features.dtype)
    return (features * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


def masked_max(features, attention_mask):
    is_real_token = attention_mask.unsqueeze(-1).bool()
    return features.masked_fill(~is_real_token, MASKED_MAX_FILL_VALUE).max(dim=1).values


class HateSpeechClassifier(nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.encoder = build_encoder(settings)

        feature_size = AutoConfig.from_pretrained(ENCODER_IDS[settings.encoder_name]).hidden_size
        if settings.use_gru:
            self.gru = nn.GRU(input_size=feature_size,
                              hidden_size=settings.gru_hidden_size,
                              num_layers=settings.gru_layers,
                              batch_first=True,
                              bidirectional=settings.bidirectional,
                              dropout=settings.dropout if settings.gru_layers > 1 else 0.0)
            directions = 2 if settings.bidirectional else 1
            feature_size = settings.gru_hidden_size * directions

        pooled_size = feature_size * (2 if settings.pooling == "mean_max" else 1)
        self.dropout = nn.Dropout(settings.dropout)
        self.classifier = nn.Linear(pooled_size, NUM_CLASSES)

    def run_gru(self, features, attention_mask):
        """Run the GRU only over real tokens, never over padding."""
        text_lengths = attention_mask.sum(dim=1).cpu()
        packed_input = pack_padded_sequence(features.float(), text_lengths,
                                            batch_first=True, enforce_sorted=False)
        packed_output, _ = self.gru(packed_input)
        output, _ = pad_packed_sequence(packed_output, batch_first=True,
                                        total_length=features.size(1))
        return output

    def pool(self, features, attention_mask):
        features = features.float()
        pooled = masked_mean(features, attention_mask)
        if self.settings.pooling == "mean_max":
            pooled = torch.cat([pooled, masked_max(features, attention_mask)], dim=-1)
        return pooled

    def forward(self, input_ids, attention_mask):
        features = self.encoder(input_ids=input_ids,
                                attention_mask=attention_mask).last_hidden_state
        if self.settings.use_gru:
            features = self.run_gru(features, attention_mask)
        pooled = self.pool(features, attention_mask)
        return self.classifier(self.dropout(pooled))


# 8. EVALUATION
@torch.no_grad()
def predict_probabilities(model, data_loader):
    """Predicted probability of the hate class, and the true labels."""
    model.eval()
    all_probabilities, all_labels = [], []
    for input_ids, attention_mask, labels in data_loader:
        input_ids, attention_mask = trim_padding(input_ids, attention_mask)
        input_ids, attention_mask = input_ids.to(DEVICE), attention_mask.to(DEVICE)
        with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=USE_AMP):
            logits = model(input_ids, attention_mask)
        all_probabilities.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu())
        all_labels.append(labels)
    return torch.cat(all_probabilities).numpy(), torch.cat(all_labels).numpy()


def compute_metrics(probabilities, labels):
    predictions = (probabilities >= DECISION_THRESHOLD).astype(int)
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision,
        "recall": recall,
        "macro_f1": macro_f1,
        "auc": roc_auc_score(labels, probabilities),
    }


def evaluate_model(model, settings, df):
    """(metrics, probabilities, labels) for a dataframe."""
    data_loader = make_data_loader(df, settings.encoder_name, settings.batch_size, shuffle=False)
    probabilities, labels = predict_probabilities(model, data_loader)
    return compute_metrics(probabilities, labels), probabilities, labels


def show_classification_report(probabilities, labels):
    predictions = (probabilities >= DECISION_THRESHOLD).astype(int)
    print(classification_report(labels, predictions,
                                target_names=list(CLASS_NAMES.values()), digits=4))


def plot_confusion_matrix(probabilities, labels):
    predictions = (probabilities >= DECISION_THRESHOLD).astype(int)
    ConfusionMatrixDisplay.from_predictions(
        labels, predictions, display_labels=list(CLASS_NAMES.values()), cmap="Blues")
    plt.title(f"Confusion matrix, test set ({DATASET_NAME})")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{DATASET_NAME}_confusion_matrix.png", dpi=150)
    plt.close()


def plot_training_curves(history):
    history_df = pd.DataFrame(history)
    figure, axis = plt.subplots(figsize=(5, 3.5))
    axis.plot(history_df["epoch"], history_df["train_loss"], marker="o", label="train loss")
    axis.plot(history_df["epoch"], history_df["validation_macro_f1"], marker="o",
              label="validation macro-F1")
    axis.set_xlabel("Epoch")
    axis.legend()
    axis.set_title(f"Training curves ({DATASET_NAME})")
    figure.tight_layout()
    figure.savefig(f"{OUT_DIR}/{DATASET_NAME}_training_curves.png", dpi=150)
    plt.close(figure)


def save_misclassified_examples(test_df, probabilities, top_n=20):
    """Most confident mistakes, saved for the error analysis (they contain slurs, so not printed)."""
    predictions = (probabilities >= DECISION_THRESHOLD).astype(int)
    results = test_df.assign(predicted=predictions, probability=probabilities)
    wrong = results[results["label"] != results["predicted"]]
    columns = ["text", "label", "predicted", "probability"]

    false_negatives = wrong[wrong["label"] == 1].sort_values("probability").head(top_n)
    false_positives = wrong[wrong["label"] == 0].sort_values("probability", ascending=False).head(top_n)
    false_negatives[columns].to_csv(f"{OUT_DIR}/{DATASET_NAME}_false_negatives.csv", index=False)
    false_positives[columns].to_csv(f"{OUT_DIR}/{DATASET_NAME}_false_positives.csv", index=False)


# 9. TRAINING
@dataclass
class TrainingResult:
    model: nn.Module
    history: list
    best_validation_macro_f1: float
    training_seconds: float
    samples_per_second: float
    trainable_parameters: int
    peak_memory_gb: float


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def release_memory():
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


def compute_class_weights(labels):
    """The rarer class gets a larger weight (handles the 74/26 imbalance)."""
    class_counts = np.bincount(labels.values)
    weights = len(labels) / (len(class_counts) * class_counts)
    return torch.tensor(weights, dtype=torch.float, device=DEVICE)


def build_optimizer(model, settings):
    """LoRA weights and GRU/classifier weights get different learning rates."""
    encoder_parameters, head_parameters = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith(ENCODER_PARAMETER_PREFIX):
            encoder_parameters.append(parameter)
        else:
            head_parameters.append(parameter)

    parameter_groups = [{"params": head_parameters, "lr": settings.head_learning_rate}]
    if encoder_parameters:
        parameter_groups.append({"params": encoder_parameters,
                                 "lr": settings.encoder_learning_rate})
    return torch.optim.AdamW(parameter_groups, weight_decay=settings.weight_decay)


def count_trainable_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def save_trainable_weights(model):
    return {name: parameter.detach().cpu().clone()
            for name, parameter in model.named_parameters() if parameter.requires_grad}


def restore_trainable_weights(model, saved_weights):
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in saved_weights:
                parameter.copy_(saved_weights[name].to(parameter.device))


def train_one_epoch(model, data_loader, loss_function, optimizer, scheduler, scaler):
    model.train()
    total_loss = 0.0
    for input_ids, attention_mask, labels in data_loader:
        input_ids, attention_mask = trim_padding(input_ids, attention_mask)
        input_ids, attention_mask = input_ids.to(DEVICE), attention_mask.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=USE_AMP):
            logits = model(input_ids, attention_mask)
        loss = loss_function(logits.float(), labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), MAX_GRADIENT_NORM)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / len(data_loader)


def train_model(settings, train_df, validation_df, seed=SEED, verbose=True):
    """Class-weighted training; keeps the weights of the best validation epoch."""
    set_seed(seed)
    model = HateSpeechClassifier(settings).to(DEVICE)

    train_loader = make_data_loader(train_df, settings.encoder_name, settings.batch_size, shuffle=True)
    validation_loader = make_data_loader(validation_df, settings.encoder_name,
                                         settings.batch_size, shuffle=False)

    loss_function = nn.CrossEntropyLoss(weight=compute_class_weights(train_df["label"]))
    optimizer = build_optimizer(model, settings)
    total_steps = len(train_loader) * settings.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(WARMUP_FRACTION * total_steps), total_steps)
    scaler = torch.amp.GradScaler(DEVICE, enabled=USE_AMP)

    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start_time = time.time()

    history = []
    best_macro_f1, best_weights = -1.0, None
    for epoch in range(1, settings.epochs + 1):
        epoch_start = time.time()
        train_loss = train_one_epoch(model, train_loader, loss_function,
                                     optimizer, scheduler, scaler)
        probabilities, labels = predict_probabilities(model, validation_loader)
        validation_macro_f1 = compute_metrics(probabilities, labels)["macro_f1"]
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "validation_macro_f1": validation_macro_f1})
        if verbose:
            print(f"epoch {epoch}: train loss {train_loss:.4f} | "
                  f"validation macro-F1 {validation_macro_f1:.4f} | "
                  f"{time.time() - epoch_start:.0f} s")

        if validation_macro_f1 > best_macro_f1:
            best_macro_f1 = validation_macro_f1
            best_weights = save_trainable_weights(model)

    training_seconds = time.time() - start_time
    restore_trainable_weights(model, best_weights)

    return TrainingResult(
        model=model,
        history=history,
        best_validation_macro_f1=best_macro_f1,
        training_seconds=training_seconds,
        samples_per_second=len(train_df) * settings.epochs / training_seconds,
        trainable_parameters=count_trainable_parameters(model),
        peak_memory_gb=torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else 0.0,
    )


def run_main_training(train_df, validation_df, test_df):
    settings = Settings()
    print(settings)
    result = train_model(settings, train_df, validation_df)
    print(f"trainable parameters: {result.trainable_parameters:,}")
    print(f"training time: {result.training_seconds:.0f} s | "
          f"peak GPU memory: {result.peak_memory_gb:.2f} GB")
    plot_training_curves(result.history)

    metrics, probabilities, labels = evaluate_model(result.model, settings, test_df)
    print("TEST:", {name: round(value, 4) for name, value in metrics.items()})
    show_classification_report(probabilities, labels)
    plot_confusion_matrix(probabilities, labels)
    save_misclassified_examples(test_df, probabilities)
    print("false negatives / false positives saved to results/ (not printed: they contain slurs)")

    pd.DataFrame([{"model": "multilayer GRU", **metrics}]).to_csv(
        f"{OUT_DIR}/{DATASET_NAME}_main_result.csv", index=False)


# 10. CROSS-VALIDATION (train + validation only; the test set is never used)
def run_cross_validation(train_df, validation_df):
    settings = replace(Settings(), epochs=CV_EPOCHS)
    df = pd.concat([train_df, validation_df]).reset_index(drop=True)
    splitter = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    fold_results = []
    for fold_number, (train_ids, held_out_ids) in enumerate(splitter.split(df, df["label"]), start=1):
        fold_training_data, held_out_data = df.iloc[train_ids], df.iloc[held_out_ids]
        # a small part of the training fold is used to pick the best epoch
        fold_train, fold_validation = train_test_split(
            fold_training_data, test_size=EARLY_STOPPING_FRACTION,
            stratify=fold_training_data["label"], random_state=SEED)

        result = train_model(settings, fold_train, fold_validation,
                             seed=SEED + fold_number, verbose=False)
        metrics, _, _ = evaluate_model(result.model, settings, held_out_data)
        fold_results.append({"fold": fold_number, **metrics})
        print(f"fold {fold_number}: macro-F1 {metrics['macro_f1']:.4f}")
        del result
        release_memory()

    results_df = pd.DataFrame(fold_results).set_index("fold")
    print(results_df.round(4))
    print(results_df.agg(["mean", "std"]).round(4))
    results_df.to_csv(f"{OUT_DIR}/{DATASET_NAME}_cross_validation.csv")


# 11. HYPERPARAMETER TUNING (Optuna, validation macro-F1)
def run_tuning(train_df, validation_df):
    base_settings = Settings()
    tuning_train_df = train_df.sample(frac=TUNING_TRAIN_FRACTION, random_state=SEED)

    def objective(trial):
        settings = replace(
            base_settings,
            epochs=TUNING_EPOCHS,
            gru_hidden_size=trial.suggest_categorical("gru_hidden_size", [64, 128, 256]),
            gru_layers=trial.suggest_int("gru_layers", 2, 3),     # stays multilayer
            dropout=trial.suggest_float("dropout", 0.1, 0.5),
            lora_rank=trial.suggest_categorical("lora_rank", [4, 8, 16]),
            encoder_learning_rate=trial.suggest_float("encoder_learning_rate", 5e-5, 5e-4, log=True),
            head_learning_rate=trial.suggest_float("head_learning_rate", 3e-4, 3e-3, log=True),
            batch_size=trial.suggest_categorical("batch_size", [8, 16, 32]),
        )
        result = train_model(settings, tuning_train_df, validation_df, verbose=False)
        score = result.best_validation_macro_f1
        del result
        release_memory()
        return score

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=TUNING_TRIALS)
    study.trials_dataframe().to_csv(f"{OUT_DIR}/{DATASET_NAME}_tuning_trials.csv", index=False)

    best_settings = replace(base_settings, **study.best_params)
    save_settings(best_settings, BEST_SETTINGS_PATH)
    print("best validation macro-F1:", round(study.best_value, 4))
    print(best_settings)


# 12. ABLATION (each variant changes ONE thing compared with the best settings)
ABLATION_CHANGES = {
    "full model (best settings)": {},
    "1 GRU layer": {"gru_layers": 1},
    "2 GRU layers": {"gru_layers": 2},
    "3 GRU layers": {"gru_layers": 3},
    "bidirectional GRU": {"bidirectional": True},
    "no GRU (pool encoder output)": {"use_gru": False},
    "mean pooling only": {"pooling": "mean"},
    "frozen encoder, no LoRA": {"use_lora": False, "freeze_encoder": True},
    "encoder = BERTweet": {"encoder_name": "bertweet"},
}


def plot_ablation(results_df):
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.barh(results_df["variant"], results_df["macro_f1"], color="steelblue")
    axis.set_xlim(results_df["macro_f1"].min() - 0.03, results_df["macro_f1"].max() + 0.01)
    axis.invert_yaxis()
    axis.set_xlabel("Test macro-F1")
    axis.set_title(f"Ablation study ({DATASET_NAME})")
    figure.tight_layout()
    figure.savefig(f"{OUT_DIR}/{DATASET_NAME}_ablation.png", dpi=150)
    plt.close(figure)


def run_ablation(train_df, validation_df, test_df):
    best_settings = replace(load_best_settings(), epochs=ABLATION_EPOCHS)
    ablation_train_df = train_df.sample(frac=ABLATION_TRAIN_FRACTION, random_state=SEED)

    rows = []
    for variant_name, changes in ABLATION_CHANGES.items():
        print("ablation:", variant_name)
        settings = replace(best_settings, **changes)
        result = train_model(settings, ablation_train_df, validation_df, verbose=False)
        metrics, _, _ = evaluate_model(result.model, settings, test_df)
        rows.append({"variant": variant_name, **metrics,
                     "trainable_parameters": result.trainable_parameters,
                     "training_seconds": round(result.training_seconds, 1)})
        print(f"   test macro-F1 {metrics['macro_f1']:.4f}")
        del result
        release_memory()

    results_df = pd.DataFrame(rows)
    print(results_df.round(4))
    results_df.to_csv(f"{OUT_DIR}/{DATASET_NAME}_ablation.csv", index=False)
    plot_ablation(results_df)


# 13. SCALABILITY
def plot_training_scalability(results_df):
    columns = ["training_seconds", "peak_memory_gb", "test_macro_f1"]
    figure, axes = plt.subplots(1, len(columns), figsize=(14, 3.8))
    for axis, column in zip(axes, columns):
        axis.plot(results_df["train_samples"], results_df[column], marker="o")
        axis.set_xlabel("Training samples")
        axis.set_title(column)
    figure.tight_layout()
    figure.savefig(f"{OUT_DIR}/{DATASET_NAME}_scalability_training.png", dpi=150)
    plt.close(figure)


def measure_inference_scalability(model, settings, test_df):
    samples = test_df.iloc[:INFERENCE_SAMPLES]
    rows = []
    for batch_size in INFERENCE_BATCH_SIZES:
        data_loader = make_data_loader(samples, settings.encoder_name, batch_size, shuffle=False)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        start_time = time.time()
        predict_probabilities(model, data_loader)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        seconds = time.time() - start_time
        rows.append({"batch_size": batch_size,
                     "samples_per_second": len(samples) / seconds,
                     "milliseconds_per_sample": 1000 * seconds / len(samples)})
    results_df = pd.DataFrame(rows)
    print(results_df.round(2))
    results_df.to_csv(f"{OUT_DIR}/{DATASET_NAME}_scalability_inference.csv", index=False)


def run_scalability(train_df, validation_df, test_df):
    settings = replace(load_best_settings(), epochs=SCALABILITY_EPOCHS)

    rows = []
    small_model = None
    for fraction in SCALABILITY_FRACTIONS:
        subset = train_df if fraction == 1.0 else train_df.sample(frac=fraction, random_state=SEED)
        result = train_model(settings, subset, validation_df, verbose=False)
        metrics, _, _ = evaluate_model(result.model, settings, test_df)
        rows.append({"train_fraction": fraction, "train_samples": len(subset),
                     "training_seconds": result.training_seconds,
                     "samples_per_second": result.samples_per_second,
                     "peak_memory_gb": result.peak_memory_gb,
                     "test_macro_f1": metrics["macro_f1"]})
        print(rows[-1])
        if small_model is None:
            small_model = result.model       # kept for the inference-speed test
        del result
        release_memory()

    results_df = pd.DataFrame(rows)
    print(results_df.round(3))
    results_df.to_csv(f"{OUT_DIR}/{DATASET_NAME}_scalability_training.csv", index=False)
    plot_training_scalability(results_df)

    measure_inference_scalability(small_model, settings, test_df)


# 14. MAIN
def main():
    df_raw, df_clean, train_df, validation_df, test_df = prepare_data()

    if "eda" in STEPS_TO_RUN:
        run_eda(df_raw, df_clean)
    if "tokenizer_check" in STEPS_TO_RUN:
        run_tokenizer_check(train_df)
    if "train" in STEPS_TO_RUN:
        run_main_training(train_df, validation_df, test_df)
    if "cross_validation" in STEPS_TO_RUN:
        run_cross_validation(train_df, validation_df)
    if "tuning" in STEPS_TO_RUN:
        run_tuning(train_df, validation_df)
    if "ablation" in STEPS_TO_RUN:
        run_ablation(train_df, validation_df, test_df)
    if "scalability" in STEPS_TO_RUN:
        run_scalability(train_df, validation_df, test_df)


if __name__ == "__main__":
    main()