# Hate Speech Detection

An end-to-end Machine Learning / Deep Learning pipeline for **Hate Speech Detection** built for the DMCF course at **National University of Science and Technology POLITEHNICA Bucharest** (Faculty of Automatic Control and Computers), using a **BiLSTM** base unit and a **Stack** architecture over representations extracted with **HateBERT** and **RoBERTa** fine-tuned via **LoRA**.

## Datasets and Exploratory Data Analysis (EDA)

The pipeline is analyzed across two complementary datasets[cite: 28, 38]:
1. **Measuring Hate Speech** (`ucberkeley-dlab/measuring-hate-speech`): **39,565** unique records after deduplication and score discretization into 3 classes (`hate-speech`, `offensive-language`, `neither`).
2. **Hate Speech and Offensive Language** (`tdavidson/hate_speech_offensive`): **24,783** records split into 3 discrete classes (`hate-speech`, `offensive-language`, `neither`).

### Class Imbalance
Class imbalance is inverted between the two datasets[cite: 44, 46]:
* In **`measuring-hate-speech`**, the **`neither`** class clearly dominates (**29,128** / **73.62%**), followed by **`offensive-language`** (**6,353** / **16.06%**) and **`hate-speech`** (**4,084** / **10.32%**).
* In **`hate_speech_offensive`**, **`offensive-language`** heavily dominates (**19,190** / **77.43%**), followed by **`neither`** (**4,163** / **16.80%**) and **`hate-speech`** (**1,430** / **5.77%**).

Because of severe imbalance on minority classes (especially `hate-speech`), overall accuracy can be heavily influenced by the majority class, making **F1-Score**, **Precision**, and **Recall** essential.

### Sequence Length and Token Statistics
* **`measuring-hate-speech`** contains longer and more varied texts: mean is **24.84** tokens (`std = 19.70`), max is **124** tokens, with **982,949** total tokens and **39,339** unique tokens.
* **`hate_speech_offensive`** contains shorter and more concentrated tweets: mean is **13.70** tokens (`std = 7.11`), max is **86** tokens, with **339,469** total tokens and **21,682** unique tokens.

| Dataset | Records | Min Tokens | Max Tokens | Mean Tokens | StdDev | Total Tokens | Unique Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Measuring Hate Speech | 39,565 | 0 | 124 | 24.84 | 19.70 | 982,949 | 39,339 |
| Hate Speech & Offensive | 24,783 | 1 | 86 | 13.70 | 7.11 | 339,469 | 21,682 |

### Impact of Text Cleaning (Before vs. After Preprocessing)
Removing HTML tags, URLs, `@user` mentions, and special characters, along with normalizing text, reduces noise and upper-tail outliers:
* In **`measuring-hate-speech`** (histograms clipped at the 99th percentile, $\le 522$ characters and $\le 96$ words), cleaning reduces the extreme right-tail spike and compacts the distribution.
* In **`hate_speech_offensive`** (histograms clipped at the 99th percentile, $\le 162$ characters and $\le 29$ words), the spike around 140–160 characters (often associated with links, mentions, or special characters on Twitter) disappears after cleaning, shifting the distribution toward shorter lengths.

### Dominant Lexicon (Top-10 Words Without Basic Stopwords)
* In **`measuring-hate-speech`**, the token `url` (6,072 occurrences across the dataset) and group/identity terms (`people`, `white`, `women`) appear frequently alongside profanity/offensive terms (`fuck`, `fucking`, `bitch`, `ass`, `shit`).
* In **`hate_speech_offensive`**, colloquial terms and slurs predominate (`bitch` – 8,344, `bitches` – 3,117, `hoes` – 2,398, `pussy` – 2,157, `hoe` – 1,947), along with numeric codes originating from Unicode/emoji characters (`128514`, `8220`, `8230`) and `amp` (from `&amp;`).

## Architecture and Methodology
* **Base Unit and Architecture**: `<BiLSTM, Stack>` evaluated across **2, 3, and 4 hidden layers** (ablation testing), combining bidirectional context with sequence pooling and a classification layer.
* **Text Encoding**: `GroNLP/hateBERT` and `roberta-base` fine-tuned with **LoRA** to extract sequence representations[cite: 10].
* **Evaluation and Validation**: *5-Fold Stratified Cross-Validation* (80% train-val / 20% test per fold, and 90% train / 10% validation inside train-val) and *Grid Search* over learning rate and weight decay, measuring **Accuracy**, **Precision**, **Recall**, **F1-Score** ($\text{mean} \pm \text{standard deviation}$), and **execution time**.

## Conclusions and Next Steps
* **Handling Imbalance**: Since `hate-speech` is a minority class in both datasets (10.32% and 5.77%, respectively), interpreting results relies on **F1-Score**, **Precision**, and **Recall**, not just Accuracy[cite: 19, 41, 44, 46].
* **Preprocessing and Sequence Length**: Social media artifacts (URLs, mentions, special symbols, and numeric codes) justify careful cleaning and choosing an appropriate maximum sequence length (`MAX_LEN`).
