# Voices of the City: Multilingual Citizen-Feedback Routing

## 1. Project Overview

**Voices of the City** is a multilingual machine learning project that explores how text embeddings represent language and meaning in citizen feedback messages.

The main hypothesis is:

> In multilingual text, clusters capture language before meaning.

The project investigates whether machine learning models group messages according to their language or their semantic topic. It also evaluates generative models, analyzes language-related performance differences, and implements an MLOps pipeline.

**Project:** Machine Learning II — SFT6540  
**Final Project:** RK2  
**Variant:** 3

## 2. Dataset

The project uses the **Amazon MASSIVE dataset** (`mteb/amazon_massive_scenario`).

The selected dataset contains five languages:

- English (en)
- Russian (ru)
- Turkish (tr)
- Arabic (ar)
- Swahili (sw)

Dataset characteristics:

| Parameter | Value |
|---|---:|
| Languages | 5 |
| Topics | 18 |
| Training IDs | 3,000 |
| Test IDs | 1,000 |
| Training messages | 15,000 |
| Test messages | 5,000 |

The dataset contains parallel examples: the same IDs represent messages in different languages.

Kazakh is not included in the selected dataset.

## 3. Project Architecture

The project consists of four main stages.

### Stage 1 — Clustering and Dimensionality Reduction

This stage investigates whether text embeddings group messages by language or by topic.

**Models and methods:**
- `all-MiniLM-L6-v2` — English-only baseline.
- `paraphrase-multilingual-MiniLM-L12-v2` — multilingual encoder.
- PCA for dimensionality reduction.
- UMAP for clustering and visualization.
- K-Means, Gaussian Mixture Models (GMM), and HDBSCAN.

**Evaluation metrics:**
- Silhouette Score
- Davies-Bouldin Index
- Calinski-Harabasz Index
- Bayesian Information Criterion (BIC)
- Normalized Mutual Information (NMI)
- Adjusted Rand Index (ARI)

A null model and bootstrap stability analysis are also used to validate the clustering results.

### Stage 2 — Generative Models

This stage evaluates whether generative models can produce useful synthetic embeddings.

**Implemented models:**
- Conditional Variational Autoencoder (CVAE)
- Conditional Wasserstein GAN with Gradient Penalty (CWGAN-GP)

Both models operate on 384-dimensional text embeddings.

The CVAE is evaluated with different β values from 0.1 to 4.

**Evaluation metrics:**
- Fréchet Distance (FD)
- k-NN Recall
- Diversity Ratio
- Conditional Consistency
- Train on Synthetic, Test on Real (TSTR)
- Distance to Closest Record (DCR)
- Train-versus-test similarity

The models generate embeddings rather than new text messages. For interpretation, the nearest real sentence is retrieved using cosine similarity.

### Stage 3 — Bias and Fairness Analysis

This stage evaluates differences in model performance across languages.

The analysis considers:
- Accuracy parity gap
- Equal opportunity gap
- Worst-language accuracy
- Language and message-length subgroups
- Language prediction as a proxy for bias

Two mitigation methods are applied:
- Language-mean centering
- Reweighting

The goal is to reduce performance differences between language groups.

### Stage 4 — MLOps and Deployment

The final stage prepares the model for deployment and monitoring.

**Implemented components:**
- FastAPI prediction endpoint (`/predict`)
- Health-check endpoint (`/health`)
- Pydantic input validation
- Docker containerization
- Pytest automated tests
- GitHub Actions CI pipeline
- MLflow experiment tracking
- Population Stability Index (PSI)
- Kolmogorov-Smirnov (KS) drift monitoring
- Model registry and rollback strategy

The monitoring system detects changes in input data and helps identify potential model performance degradation.

## 4. Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Generative models |
| Sentence Transformers | Text embeddings |
| Scikit-learn | Machine learning and evaluation |
| UMAP | Dimensionality reduction |
| Pandas / NumPy | Data processing |
| FastAPI | API development |
| Pydantic | Input validation |
| Docker | Containerization |
| Pytest | Automated testing |
| GitHub Actions | Continuous Integration |
| MLflow | Experiment tracking |

## 5. Repository Structure

```text
voices-of-the-city/
│
├── app/
│   └── main.py
│
├── configs/
│   └── config.yaml
│
├── data/
│   └── processed/
│       └── messages.csv
│
├── models/
│
├── notebooks/
│
├── results/
│
├── src/
│   └── voices/
│       ├── cli.py
│       ├── data.py
│       ├── embed.py
│       ├── stage1_clustering.py
│       ├── models.py
│       ├── stage2_generative.py
│       ├── fairness.py
│       ├── stage3_bias.py
│       ├── router.py
│       ├── train_router.py
│       ├── drift.py
│       ├── tracking.py
│       └── utils.py
│
├── tests/
│
├── AI_USAGE.md
├── Dockerfile
├── Makefile
├── requirements.txt
└── README.md
```

## 6. Installation and Reproduction

### Requirements

- Python 3.10+
- pip
- Git
- Docker (optional)

### Clone the repository

```bash
git clone https://github.com/lauranysanbekova/voices-of-the-city.git
cd voices-of-the-city
```

### Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
pip install -e .
```

### Run the complete pipeline

```bash
python -m voices.cli all --config configs/config.yaml
```

The complete pipeline may take approximately 30–60 minutes on CPU, depending on the environment.

### Run tests

```bash
python -m pytest -q
```

### Start the API

```bash
uvicorn app.main:app --port 8000
```

After starting the server, API documentation is available at:

`http://localhost:8000/docs`

### Run with Docker

```bash
docker build -t voices-router .
docker run -p 8000:8000 voices-router
```

### Open MLflow

```bash
make mlflow
```

## 7. Key Results

### Stage 1 — Clustering Results

| Metric | English-only Encoder | Multilingual Encoder |
|---|---:|---:|
| NMI Topic | 0.169 | 0.452 |
| NMI Language | 0.665 | 0.116 |
| Single-language clusters | 29/30 | 3/30 |

The English-only encoder showed stronger language-based clustering. The multilingual encoder grouped messages more strongly by topic.

The null model achieved a topic NMI of 0.004, supporting the relevance of the observed clustering results.

### Stage 2 — Generative Results

| Metric | CVAE (β=1) | CWGAN-GP |
|---|---:|---:|
| Fréchet Distance | 79.8 | 165.0 |
| TSTR Accuracy | 0.625 | 0.136 |
| Train-vs-holdout closeness | 55.7% | 55.2% |

The CVAE performed better than CWGAN-GP on the evaluated quality metrics.

The real-data TRTR baseline accuracy was 0.750.

### Stage 3 — Fairness Results

The multilingual router showed differences in accuracy across languages.

| Language | Training Samples | Accuracy |
|---|---:|---:|
| English | 3,000 | 0.848 |
| Russian | 900 | 0.796 |
| Turkish | 450 | 0.788 |
| Arabic | 300 | 0.684 |
| Swahili | 150 | 0.416 |

The accuracy gap decreased from 0.476 to 0.432 after reweighting and language-mean centering.

The worst-performing subgroup was short Swahili messages, with an accuracy of 0.319.

### Stage 4 — Drift Monitoring Results

- Normal data conditions produced no drift alarm, with all PSI values below 0.1.
- New slang triggered PSI above 0.25 when slang reached 78% of the tested data.
- Under this scenario, accuracy decreased from 0.700 to 0.576.
- Concept drift cannot always be detected using input PSI alone and requires labeled data for validation.

## 8. Rollback Plan

The project includes a rollback strategy to respond to API failures and model degradation.

Rollback can be triggered when:

- The health check fails or API errors exceed 1%.
- Weekly PSI exceeds 0.25 and labeled accuracy decreases by more than 5 percentage points.
- Worst-language accuracy decreases by more than 5 percentage points compared with the previous evaluation.

The previous stable model version can then be restored through the model registry.

## 9. Limitations

- The dataset includes five languages and does not include Kazakh.
- The number of samples is not equally distributed across languages.
- The Swahili subset is relatively small, which affects model performance.
- Generative models produce embeddings rather than complete natural-language messages.
- Input drift monitoring cannot detect every type of concept drift.
- Synthetic-data evaluation does not replace validation on real-world citizen feedback.

## 10. AI Assistance and Academic Responsibility

During this project, Claude (Anthropic) was used as a supporting AI assistant.

AI assistance helped with understanding technical concepts, exploring possible solutions, reviewing code, identifying errors, debugging, and improving project documentation.

The project development, experiment execution, evaluation of results, analysis, and final technical decisions were carried out and reviewed by the project author.

AI-generated suggestions and code were checked and tested before being included in the project. The author is responsible for the implementation, experimental results, analysis, and final conclusions.

Further details about AI assistance are provided in `AI_USAGE.md`.

## 11. Conclusion

This project investigated whether multilingual text clusters capture language before meaning.

The results show that clustering behavior depends on the selected text encoder. The English-only encoder grouped messages mainly by language, while the multilingual encoder produced stronger topic-based clusters.

However, language information does not disappear completely from multilingual embeddings. The fairness analysis also revealed significant performance differences between language groups, particularly for Swahili.

The main conclusion is that multilingual models can capture semantic similarities across languages, but unequal language representation and performance remain important challenges.

The project demonstrates the importance of evaluating multilingual machine learning systems not only by overall performance but also by clustering behavior, fairness, synthetic-data quality, and production monitoring.
