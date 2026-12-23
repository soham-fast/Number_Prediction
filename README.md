### ✍️ DigitAI – Handwritten Digit Recognition
- CNN-based handwritten digit recognition using TensorFlow and MNIST.
- Achieved **98.99% test accuracy**.
- Interactive Streamlit application with live predictions and confidence scores.
- [Live Demo](https://digitai-soham.streamlit.app/) | [Source Code](https://github.com/soham-fast/Number_Prediction)


Draw a digit from 0–9 and see the CNN model predict it instantly!

An end-to-end Machine Learning project that recognizes handwritten digits (0–9) using a Convolutional Neural Network (CNN), with an interactive Streamlit application.

## 🚀 Project Overview

DigitAI allows users to draw a handwritten digit on an interactive canvas and receive an AI-powered prediction along with its confidence score and probability distribution.

The CNN model is trained on the MNIST dataset and achieves **98.99% test accuracy** after 5 epochs.

## ✨ Features

## 🖥️ Application Preview

### DigitAI Dashboard
![DigitAI Dashboard](assets/digitai_dashboard.png)

### Live Digit Prediction
![Digit Prediction](assets/digit_prediction.png)

- Interactive handwritten digit drawing canvas.
- CNN-based digit prediction (0–9).
- Prediction confidence score.
- Probability distribution for all 10 digits.
- Clear Canvas functionality.
- Prediction history with confidence tracking.
- Dashboard metrics for prediction activity.
- Dark-themed Streamlit interface.
- Model information section.

## 🧠 Model Performance

| Metric | Result |
|---|---:|
| Dataset | MNIST |
| Training Images | 60,000 |
| Testing Images | 10,000 |
| Epochs | 5 |
| Training Accuracy | 98.87% |
| Validation Accuracy | 98.97% |
| Test Accuracy | **98.99%** |
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |

## 🏗️ CNN Architecture

1. Input Layer – 28 × 28 grayscale image
2. Conv2D – 32 filters, 3 × 3 kernel, ReLU
3. MaxPooling2D – 2 × 2
4. Conv2D – 64 filters, 3 × 3 kernel, ReLU
5. MaxPooling2D – 2 × 2
6. Flatten Layer
7. Dense Layer – 128 neurons, ReLU
8. Dropout – 0.3
9. Output Layer – 10 neurons, Softmax

Total trainable parameters: 225,034.

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- Pillow
- Streamlit
- Jupyter Notebook

## 📂 Project Structure

```text
Number_Prediction/
│
├── app.py
├── train_cnn.py
├── mnist_cnn_model.keras
├── Predicting_Numbers.ipynb
├── requirements.txt
├── .gitignore
├── README.md
└── assets/
```

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/soham-fast/Number_Prediction.git
cd Number_Prediction
```

### 2. Create a virtual environment

```bash
python -m venv digit_env
```

Activate it on Windows:

```powershell
.\digit_env\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

## 🔬 Model Training

To train the CNN model again:

```bash
python train_cnn.py
```

The trained model is saved as `mnist_cnn_model.keras`.

## 📈 Previous Machine Learning Experiments

The original notebook also explores handwritten digit classification using traditional ML algorithms, including Logistic Regression, SVM, KNN and Random Forest.

Best traditional ML result:

- SVM accuracy: 96.86%

The CNN model achieves 98.99% on the MNIST test dataset. These results come from different datasets and evaluation setups, so they should not be treated as a direct controlled comparison.

## 🔮 Future Improvements

- Deploy the application online.
- Improve drawing preprocessing and robustness.
- Add downloadable prediction reports.
- Add model evaluation visualizations.
- Explore deeper CNN architectures.

## 👨‍💻 Author

**Soham Kadam**

Aspiring Data Scientist | Python | Machine Learning | Deep Learning

GitHub: [soham-fast](https://github.com/soham-fast)

---

*Built with Python, TensorFlow and curiosity.*
