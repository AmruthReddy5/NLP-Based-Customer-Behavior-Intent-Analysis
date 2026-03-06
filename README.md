# NLP-Based Customer Behavior & Intent Analysis

AI-powered Natural Language Processing system for analyzing customer messages in contact centers.
This project automatically detects **customer intent**, **sentiment**, and **behavior patterns** using **Machine Learning, Deep Learning, and NLP techniques**.

The system processes customer messages and provides actionable insights that help businesses improve **customer support efficiency and decision-making**.

---

# Project Author

**Amruth Nath Reddy**
MCA – Data Science & Generative AI

---

# Project Overview

In modern contact centers and customer support platforms, thousands of customer messages arrive every day through:

* Chat messages
* Emails
* Support tickets
* Social media interactions

Manually reading and categorizing these messages is **time-consuming and inefficient**.

This project builds an **automated AI system** that can:

* Understand what the **customer wants (Intent)**
* Understand **how the customer feels (Sentiment)**
* Group similar customers together (**Customer Segmentation**)

The system uses **Natural Language Processing (NLP)** and **Deep Learning** techniques to automate this process. 

---

# Key Features

The system performs the following tasks automatically:

1. Generate customer message dataset
2. Clean and preprocess raw text
3. Convert text into numerical vectors using TF-IDF
4. Reduce dimensionality using a Deep Autoencoder
5. Extract meaningful embeddings
6. Group customers using clustering
7. Classify customer intent
8. Detect sentiment (positive / neutral / negative)
9. Provide business insights from clusters
10. Predict intent and sentiment for new customer messages

---

# Technologies Used

| Technology   | Purpose                     |
| ------------ | --------------------------- |
| Python       | Core programming language   |
| NLTK         | Text preprocessing          |
| Scikit-Learn | Machine learning algorithms |
| PyTorch      | Deep learning autoencoder   |
| Pandas       | Data manipulation           |
| NumPy        | Numerical computation       |
| Matplotlib   | Data visualization          |
| Seaborn      | Statistical visualizations  |

Install required libraries:

```bash
pip install torch torchvision nltk scikit-learn pandas numpy matplotlib seaborn
```

---

# Project Workflow

The project follows a **12-step machine learning pipeline**.

---

# Step 1 — Dataset Generation

Since real customer chat data is not available, we simulate a dataset.

Dataset Characteristics:

* **2000 customer messages**
* **5 intent categories**
* **3 sentiment categories**

Intent Categories:

| Intent       | Meaning                       |
| ------------ | ----------------------------- |
| Complaint    | Customer is unhappy           |
| Inquiry      | Customer asking a question    |
| Feedback     | Customer giving suggestions   |
| Request      | Customer asking for an action |
| Appreciation | Customer thanking or praising |

Example:

```
"My order arrived damaged and I am very disappointed"
```

---

# Step 2 — Text Preprocessing

Raw text contains noise and inconsistencies.

We clean the text using the following steps:

1. Convert text to lowercase
2. Remove punctuation
3. Tokenization
4. Stopword removal
5. Lemmatization

Example:

```
Before: "My Order is BROKEN!!!"
After: "order break"
```

Libraries used:

```
NLTK
Regex
```

---

# Step 3 — TF-IDF Vectorization

Machine learning models require **numerical data**.

We convert text into numbers using **TF-IDF (Term Frequency – Inverse Document Frequency)**.

Configuration:

```
max_features = 5000
ngram_range = (1,2)
sublinear_tf = True
```

Output:

Each message becomes a **5000-dimensional vector**.

---

# Step 4 — Deep Autoencoder (PyTorch)

A 5000-dimensional vector is too large.

We train a **Deep Autoencoder** to compress the data into a smaller representation.

Architecture:

```
Input Layer        : 5000
Encoder Layer 1    : 1024
Encoder Layer 2    : 256
Bottleneck Layer   : 32
Decoder Layer 1    : 256
Decoder Layer 2    : 1024
Output Layer       : 5000
```

Purpose:

* Remove noise
* Capture semantic meaning
* Reduce dimensionality

---

# Step 5 — Training the Autoencoder

Training configuration:

| Parameter     | Value              |
| ------------- | ------------------ |
| Batch Size    | 64                 |
| Epochs        | 50                 |
| Learning Rate | 0.001              |
| Optimizer     | Adam               |
| Loss Function | Mean Squared Error |

Training steps:

1. Pass TF-IDF vectors to the encoder
2. Compress vectors to 32 dimensions
3. Reconstruct original input
4. Calculate reconstruction loss
5. Update model weights

Target:

```
> 90% reconstruction accuracy
```

---

# Step 6 — Embedding Extraction

After training, we use **only the encoder**.

Each message is converted into a **32-dimensional embedding**.

Benefits:

* Smaller representation
* Captures semantic meaning
* Faster processing

---

# Step 7 — Customer Segmentation using K-Means

We apply **K-Means clustering** on embeddings.

```
Number of clusters = 5
```

Purpose:

* Discover hidden patterns
* Identify customer segments
* Understand behavior groups

Cluster examples:

| Cluster   | Customer Type |
| --------- | ------------- |
| Cluster 1 | Complaints    |
| Cluster 2 | Inquiries     |
| Cluster 3 | Appreciation  |
| Cluster 4 | Requests      |
| Cluster 5 | Feedback      |

---

# Step 8 — Visualization (PCA & t-SNE)

High dimensional embeddings cannot be visualized directly.

We reduce them to **2 dimensions** using:

### PCA

* Fast
* Linear dimensionality reduction

### t-SNE

* Slower but more accurate
* Shows cluster separation clearly

Plots generated:

* PCA colored by intent
* PCA colored by clusters
* t-SNE colored by intent
* t-SNE colored by clusters

---

# Step 9 — Intent Classification

We train supervised models to predict intent.

Models used:

| Model               | Description             |
| ------------------- | ----------------------- |
| Logistic Regression | Linear classifier       |
| Random Forest       | Ensemble decision trees |

Train/Test Split:

```
80% Training
20% Testing
```

Typical performance:

```
>85% accuracy
```

---

# Step 10 — Sentiment Analysis

A second classifier predicts sentiment.

Sentiment Classes:

| Sentiment | Meaning                     |
| --------- | --------------------------- |
| Positive  | Customer satisfied          |
| Neutral   | Customer asking information |
| Negative  | Customer unhappy            |

Model used:

```
Random Forest
```

---

# Step 11 — Business Insights

Clustering results provide business insights.

Example:

| Cluster      | Insight                | Business Action      |
| ------------ | ---------------------- | -------------------- |
| Complaints   | Unhappy customers      | Provide fast support |
| Inquiries    | Information seekers    | Improve FAQ          |
| Appreciation | Happy customers        | Ask for reviews      |
| Requests     | Action-based customers | Automate services    |
| Feedback     | Product suggestions    | Improve product      |

---

# Step 12 — Live Prediction Pipeline

The system can analyze **new messages in real time**.

Pipeline:

```
Input Message
      ↓
Text Preprocessing
      ↓
TF-IDF Transformation
      ↓
Autoencoder Embedding
      ↓
Intent Classification
      ↓
Sentiment Detection
      ↓
Cluster Assignment
```

Example:

```
Input:
"My order has not arrived yet"

Output:
Intent      : Complaint
Sentiment   : Negative
Cluster     : Customer Support
Confidence  : 91%
```

---

# Model Evaluation Metrics

Models are evaluated using standard ML metrics.

| Metric    | Meaning                              |
| --------- | ------------------------------------ |
| Accuracy  | Overall prediction correctness       |
| Precision | Correct positive predictions         |
| Recall    | Ability to detect all positives      |
| F1 Score  | Balance between precision and recall |

Confusion matrix is used to analyze classification performance.

---

# Project Results

| Component             | Result                  |
| --------------------- | ----------------------- |
| Dataset               | 2000 simulated messages |
| TF-IDF Features       | 5000                    |
| Autoencoder Embedding | 32 dimensions           |
| Intent Classification | >85% accuracy           |
| Sentiment Analysis    | >85% accuracy           |
| Clustering            | 5 customer segments     |

---

# Example Prediction

```python
predict_message("The app keeps crashing and I cannot login")

Output:

Intent: Complaint
Sentiment: Negative
Cluster: Customer Support
Confidence: 0.92
```

---

# Future Improvements

Possible improvements include:

### Transformer Models

Replace TF-IDF with:

```
BERT
Sentence Transformers
```

### API Deployment

Create a REST API using:

```
FastAPI
Flask
```

### Vector Search

Add **FAISS** for semantic similarity search.

### Cloud Deployment

Deploy using:

```
Docker
AWS
Google Cloud
Azure
```

### Real Customer Data

Integrate with CRM systems and customer chat platforms.

---

# Business Impact

This system helps organizations:

* Reduce manual ticket classification
* Improve response time
* Understand customer behavior
* Detect negative sentiment early
* Improve product and services


# Repository Structure

```
NLP-Customer-Intent-Analysis
│
├── NLP_Customer_Analysis_CODE.ipynb
├── NLP_Project_Explanation.pdf
├── README.md
└── requirements.txt
```


