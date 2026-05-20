# 🛒 Autonomous E-Commerce Customer Support using Agentic AI & Transformers

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?logo=pytorch)
![License](https://img.shields.io/badge/License-MIT-lightgrey)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

---

## 📌 GitHub Description

> **A zero-shot Transformer-based intent classifier that autonomously routes e-commerce customer support emails to the right action — refund processing, tech support ticketing, or shipping lookup — with a built-in confidence safeguard for human escalation.**

---

## 📖 Project Overview

This project builds an **Autonomous Customer Support System** for e-commerce platforms by combining a **state-of-the-art zero-shot Transformer model** (`distilbart-mnli-12-1`) with an **Agentic Tool Execution framework** that takes real actions based on classified customer intent.

Instead of just classifying an email and stopping there, the system acts: it calls the right tool, simulates API integrations (Stripe, FedEx, Jira), and includes a **confidence-based safeguard** that escalates low-certainty cases to a human supervisor — making the pipeline both autonomous and responsible.

---

## 🎯 Problem Statement

E-commerce platforms receive thousands of customer support emails daily across categories like billing disputes, technical bugs, and shipping issues. Manually triaging and routing these tickets is slow, costly, and error-prone. This project automates the entire pipeline — from reading a raw email to triggering the appropriate backend action — with no hand-crafted rules.

---

## 🧠 How It Works

```
Customer Email
      │
      ▼
┌─────────────────────────────────────┐
│  Zero-Shot Transformer Classifier   │
│  (distilbart-mnli-12-1 via HF)      │
│  Labels: billing / tech / shipping  │
└──────────────┬──────────────────────┘
               │
       ┌───────┴────────┐
       │ Confidence ≥ 0.50?          │
       │                              │
      YES                            NO
       │                              │
       ▼                              ▼
┌──────────────────┐       ┌──────────────────────────┐
│  Agentic Tool    │       │  Human Supervisor Queue  │
│  Execution       │       │  (Escalation Safeguard)  │
└──────┬───────────┘       └──────────────────────────┘
       │
  ┌────┴──────────────────────────┐
  │                               │
  ▼               ▼               ▼
Stripe API    Jira Ticket     FedEx API
(Refund)      (Tech Support)  (Tracking)
```

---

## ✨ Key Features

- **Zero-Shot Classification** — No fine-tuning required; the model generalizes to new email types using natural language candidate labels.
- **Agentic Tool Dispatch** — Each predicted intent maps to a dedicated tool function simulating real API calls (Stripe, FedEx, Jira).
- **Confidence Safeguard** — Predictions below 0.50 confidence are automatically escalated to a human queue, preventing wrong autonomous actions.
- **Full Evaluation Pipeline** — Includes confusion matrix, classification report (precision, recall, F1), and confidence score distribution.
- **Visualization Suite** — 3 plots covering class distribution, model confidence histogram, and confusion matrix heatmap.

---

## 🗂️ Dataset

A hand-crafted evaluation dataset of **10 real-world customer support emails** spanning 3 intent categories:

| Category | Count | Example |
|---|---|---|
| Billing & Refunds | 4 | *"My card was charged twice for the same transaction."* |
| Technical Issues | 3 | *"The mobile app keeps crashing at the checkout page."* |
| Shipping & Delivery | 3 | *"Where is my order? It was due three days ago."* |

---

## 🤖 Model

| Detail | Value |
|---|---|
| Model | `valhalla/distilbart-mnli-12-1` |
| Task | Zero-Shot Text Classification |
| Source | HuggingFace `transformers` pipeline |
| Inference | CPU / CUDA (auto-detected) |

Candidate labels used:
- `billing and refunds`
- `technical issues`
- `shipping and delivery`

---

## 🛠️ Agentic Tools

| Intent | Tool Invoked | Simulated Action |
|---|---|---|
| Billing & Refunds | `tool_process_refund()` | Connects to Stripe API → Triggers full refund |
| Technical Issues | `tool_trigger_tech_support()` | Opens Jira ticket → Sends diagnostic steps |
| Shipping & Delivery | `tool_check_shipping()` | Queries FedEx API → Sends tracking update |
| Low Confidence | Escalation Handler | Routes to Human Supervisor Queue |

---

## 📊 Evaluation Metrics

The system is evaluated with standard NLP classification metrics:

- **Precision** — Of all emails predicted as a category, how many were correct?
- **Recall** — Of all true emails in a category, how many did the model catch?
- **F1-Score** — Harmonic mean of precision and recall
- **Confusion Matrix** — Visual breakdown of correct vs. misclassified predictions
- **Confidence Distribution** — Histogram of model certainty across all predictions

---

## 📁 Project Structure

```
autonomous-ecommerce-support/
│
├── SP24-BCS-083_Huzaifa-Assignment4.ipynb   # Main notebook (full pipeline)
├── README.md                                # Project documentation
└── requirements.txt                         # Python dependencies
```

---

## ⚙️ Setup & Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/autonomous-ecommerce-support.git
cd autonomous-ecommerce-support
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Notebook

Open in Jupyter or Google Colab and run all cells in order:

```bash
jupyter notebook SP24-BCS-083_Huzaifa-Assignment4.ipynb
```

Or upload directly to [Google Colab](https://colab.research.google.com/).

---

## 📦 Requirements

```
pandas
numpy
matplotlib
seaborn
torch
transformers
scikit-learn
```

Save as `requirements.txt` and install with `pip install -r requirements.txt`.

> **Note:** The first run will download the `distilbart-mnli-12-1` model (~500MB) from HuggingFace automatically. GPU (CUDA) is supported but not required.

---

## 📈 Sample Output

```
📥 Incoming Email: "My card was charged twice for the same transaction."
🔍 Evaluated Classification: billing and refunds (Confidence: 0.91)
🤖 [AGENT ACTION SUCCESSFUL]: Connected to Stripe API -> Verified transaction -> Triggered full refund to bank.
--------------------------------------------------
📥 Incoming Email: "The mobile app keeps crashing at the checkout page."
🔍 Evaluated Classification: technical issues (Confidence: 0.87)
🤖 [AGENT ACTION SUCCESSFUL]: Opened high-priority engineering ticket in Jira -> Sent diagnostic steps to user.
--------------------------------------------------
```

---

## 👤 Author

**Huzaifa**
Roll No: SP24-BCS-083
Assignment 4 — Autonomous AI Systems

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

> ⭐ If you found this project helpful, please give it a star on GitHub!
