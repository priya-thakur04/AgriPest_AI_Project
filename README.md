# 🪲 AgriPest AI — Agricultural Pest Identification

An end-to-end deep learning system and interactive **Streamlit** dashboard for identifying **102 crop pest species** from the **IP102** dataset, featuring **ResNet50** and **MobileNetV3-Large** classifiers with real-time **Grad-CAM** visual explainability.

🚀 **Live Demo:** [https://agricultural-pest-identification.streamlit.app/](https://agricultural-pest-identification.streamlit.app/)

---

## ✨ Features

- **102-Species Pest Classification**: Classifies field specimen images across all 102 IP102 agricultural pest categories.
- **Dual Trained Backbones**:
  - **ResNet50** (`models/resnet50_best.pth`) — higher test accuracy and F1-score.
  - **MobileNetV3-Large** (`models/mobilenetv3_best.pth`) — compact (~16.7 MB) and faster inference throughput.
- **Grad-CAM Explainability**: Generates attention heatmaps overlaid on the specimen image to highlight which visual regions influenced the model's prediction.
- **Image Upload & Live Camera Input**: Supports `JPG`, `JPEG`, `PNG`, and `WEBP` uploads as well as live browser camera capture.
- **Model Benchmarks & Searchable Catalog**: Built-in tabs to compare model accuracy/efficiency metrics, inspect saved evaluation plots from `results/`, and search all 102 supported pest species.
- **Optional YOLO Support**: Supports uploading or loading custom `.pt` Ultralytics YOLO models via Advanced Options.

---

## 📁 Project Structure

```text
AgriPest_AI_Project/
├── .streamlit/
│   └── config.toml                     # Dark emerald Agri-Tech Streamlit theme
├── models/
│   ├── resnet50_best.pth               # Trained ResNet50 weights (102 classes)
│   └── mobilenetv3_best.pth            # Trained MobileNetV3-Large weights (102 classes)
├── Notebooks/
│   └── AgriPest_AI.ipynb               # Training, evaluation, and Grad-CAM notebook
├── results/
│   ├── model_comparison.csv            # Classification metrics comparison
│   ├── model_efficiency_comparison.csv # Size, latency, and throughput metrics
│   ├── resnet50_classification_report.csv
│   ├── resnet50_test_metrics.csv
│   ├── mobilenetv3_test_metrics.csv
│   ├── resnet50_training_history.csv
│   ├── mobilenetv3_training_history.csv
│   ├── top_10_pests.csv
│   ├── worst_10_pests.csv
│   └── *.png                           # Accuracy, loss, confusion matrix, and Grad-CAM plots
├── app.py                              # Streamlit web dashboard
├── requirements.txt                    # Python dependencies
└── README.md
```

---

## 📊 Model Performance Summary

Both models were trained for 5 epochs on `224×224` RGB images with weighted Cross-Entropy loss, AdamW (`lr=1e-4`, `weight_decay=1e-4`), and ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).

| Metric | ResNet50 | MobileNetV3-Large |
| --- | :---: | :---: |
| **Test Accuracy** | **63.57%** | 61.72% |
| **Macro Precision** | **0.5619** | 0.5442 |
| **Macro Recall** | **0.6280** | 0.6079 |
| **Macro F1-score** | **0.5785** | 0.5595 |
| **Weighted F1-score** | **0.6465** | 0.6230 |
| **Training Time** | 46.18 min | **26.57 min** |
| **Model Size** | 90.78 MB | **16.73 MB** |
| **Inference Latency** *(Colab GPU batch eval)* | 5.51 ms/image | **4.97 ms/image** |
| **Throughput** *(Colab GPU batch eval)* | 181.56 img/s | **201.37 img/s** |

---

## 🚀 Quick Start

### 1. Prerequisites

Ensure Python 3.10+ is installed, then install the required dependencies:

```bash
pip install -r requirements.txt
```

*(Optional, only needed if loading `.pt` YOLO models:)*

```bash
pip install ultralytics
```

### 2. Run the Dashboard

From the project root directory (`AgriPest_AI_Project`), launch Streamlit:

```bash
streamlit run app.py
```

Then open your browser to:

```text
http://localhost:8501
```

---

## 🖥️ Using the Dashboard

1. **Choose a Model** in the sidebar:
   - `ResNet50 (Best Accuracy)` (selected by default)
   - `MobileNetV3-Large (Fast & Lightweight)`
2. **Adjust Controls** (optional):
   - Toggle **Show Grad-CAM Heatmap** to view visual model attention alongside the original image.
   - Adjust **Confidence Threshold** and **Top-K Predictions**.
   - Expand **⚙️ Advanced Options** to change the project directory or upload custom `.pth` / `.pt` weights.
3. **Identify a Pest**:
   - In **🔍 Identify Pest**, upload a photo or capture one with **📷 Live Camera** to view the predicted species, confidence score, Top-K candidate breakdown, and Grad-CAM overlay.
4. **Explore Benchmarks & Catalog**:
   - Switch to **📊 Model Benchmarks** to inspect metrics and saved plots from `results/`.
   - Switch to **📖 Pest Catalog (102)** to search all supported IP102 species.

---

## 🧪 Training & Evaluation Notebook

See [`Notebooks/AgriPest_AI.ipynb`](Notebooks/AgriPest_AI.ipynb) for the complete training pipeline, including dataset preprocessing (`NumericImageFolder`), class weighting, training loops, test evaluation, efficiency benchmarking, and Grad-CAM generation.

---

## 👤 Author

**Priya**
