# Part C: Ticket Text Classification

## 1. Text Cleaning and Preprocessing

### 1.1 Cleaning Method

The `clean_text()` function was implemented in `src/text.py`.

The following operations are performed:

1. Convert text to lowercase.
2. Remove URLs.
3. Remove order references.
4. Remove user mentions.
5. Remove hashtags.
6. Remove punctuation and digits.
7. Tokenize text into individual words.

### 1.2 Preprocessing Method

The `preprocess()` function performs additional operations:

1. Calls `clean_text()` to clean and tokenize the text.
2. Removes English stop words using Scikit-learn's `ENGLISH_STOP_WORDS`.
3. Applies Porter stemming using NLTK's `PorterStemmer`.

### 1.3 Five Original and Cleaned Ticket Examples

| Example | Original ticket | Cleaned ticket |
|---|---|---|
| 1 | I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed |
| 2 | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent |
| 3 | CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent |
| 4 | incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent |
| 5 | order delayed by almost an hour, nobody is updating me, thanks | order delayed by almost an hour nobody is updating me thanks |

### 1.4 Stemming vs Lemmatization

Three differences observed in the ticket vocabulary:

| Original word | Porter stemming | Lemmatization |
|---|---|---|
| already | alreadi | already |
| application | applic | application |
| are | are | be |

**Reason for choosing Porter stemming:**

Porter stemming was selected because it is computationally lightweight and reduces vocabulary variations. This can help reduce the feature space when building Bag of Words and TF-IDF representations.

Although stemming may generate incomplete words, it is suitable for a traditional machine-learning text-classification pipeline.

## 2. Text Cleaning Validation

The cleaning function was tested against all 900 records in `data/raw/tickets.csv`.

| Validation check | Violations |
|---|---:|
| URLs | 0 |
| User mentions | 0 |
| Hashtags | 0 |
| Order references | 0 |
| Digits | 0 |
| Punctuation | 0 |

**Total tickets tested:** 900

**Tickets containing unwanted content:** 0

**Cleaning success rate:** 100%

### Conclusion

The `clean_text()` function successfully removed all six categories of unwanted content from the 900-ticket dataset. The `preprocess()` function additionally performed stop-word removal and Porter stemming, preparing ticket text for subsequent feature extraction and classification.


## 3. Bag of Words and TF-IDF

### 3.1 Bag of Words

CountVectorizer was used to convert the preprocessed ticket corpus into a Bag of Words matrix.

Results:

- Vocabulary size: 170
- Matrix shape: (900, 170)
- Total matrix cells: 153,000
- Zero cells: 147,072
- Sparsity: 96.13%

### 3.2 TF-IDF

TfidfVectorizer was used to generate TF-IDF representations of the same preprocessed ticket corpus.

Results:

- Vocabulary size: 170
- Matrix shape: (900, 170)
- Total matrix cells: 153,000
- Zero cells: 147,072
- Sparsity: 96.13%

Both matrices have identical sparsity because they represent the same document-term relationships. TF-IDF changes term weights but does not change the locations of zero entries.

### 3.3 Manual TF-IDF Calculation

Selected ticket:

- Ticket ID: T0545
- Preprocessed text: `promis refund come account disappoint`
- Selected term: `refund`

Term frequency:

TF = 1 / 5 = 0.2

Document frequency:

DF = 129

Total documents:

N = 900

Inverse document frequency:

IDF = ln(900 / 129) = 1.942582

Manual TF-IDF:

TF-IDF = 0.2 × 1.942582

**Final score = 0.388516**

### 3.4 Five Highest-Scoring Terms

| Rank | Term | TF-IDF score |
|---|---|---:|
| 1 | come | 0.716704 |
| 2 | promis | 0.562682 |
| 3 | account | 0.522548 |
| 4 | disappoint | 0.507943 |
| 5 | refund | 0.388516 |

### 3.5 Interpretation

The vocabulary contains 170 unique terms after preprocessing.

Both matrices have 96.13% sparsity, which is expected because individual support tickets contain relatively few words compared with the complete vocabulary.

The manual calculation demonstrates how term frequency and inverse document frequency combine to assign importance to a term within a ticket.


## 4. Ticket Class Distribution

The ticket dataset contains 900 records distributed equally across six categories.

| Ticket category | Number of tickets | Percentage |
|---|---:|---:|
| app_or_account | 150 | 16.67% |
| food_quality | 150 | 16.67% |
| late_delivery | 150 | 16.67% |
| payment_failure | 150 | 16.67% |
| refund_status | 150 | 16.67% |
| wrong_or_missing_item | 150 | 16.67% |
| **Total** | **900** | **100%** |

### Interpretation

The dataset is perfectly balanced, with each category representing approximately 16.67% of all tickets.

This balanced distribution reduces the risk of a classifier favouring a majority category simply because it appears more frequently.

Therefore, macro-F1 and per-class precision, recall and F1 will be useful evaluation metrics for comparing the classification models.


# Part C – Text Classification Report

## 1. Objective

Two different text-classification approaches were implemented to classify customer-support tickets into six categories.

## 2. Models Evaluated

### Classifier 1: TF-IDF + Logistic Regression

- Text representation: TF-IDF
- Classification algorithm: Logistic Regression
- Model file: `models/ticket_tfidf_v1.pkl`

### Classifier 2: Sentence Embeddings + PyTorch Neural Network

- Embedding model: all-MiniLM-L6-v2
- Embedding dimension: 384
- Neural network architecture: 384 → 128 → 64 → 6
- Training epochs: 150
- Model file: `models/ticket_mlp_v1.pt`

## 3. Performance Comparison

| Metric | TF-IDF + Logistic Regression | Sentence Embeddings + MLP |
|---|---:|---:|
| Accuracy | 0.9500 | 0.9722 |
| Macro F1 | 0.9500 | 0.9722 |

Both models were evaluated using an 80/20 stratified train-test split.

## 4. MLP Classification Results

- Accuracy: 0.9722
- Macro F1: 0.9722
- Correct predictions: 175
- Incorrect predictions: 5

## 5. Conclusion

The Sentence Embeddings + PyTorch Neural Network achieved better test performance than TF-IDF + Logistic Regression.

Based on the current evaluation, the MLP is the stronger candidate for ticket classification.

Further validation is recommended before production use.