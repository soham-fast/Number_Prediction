# Handwritten Digit Recognition using Machine Learning

A machine learning project that recognizes handwritten digits (0–9) using supervised learning algorithms and the Scikit-learn Digits dataset.

The project explores data preprocessing, model training, performance comparison, and classification evaluation to identify the most effective model for handwritten digit recognition.

## Project Overview

Handwritten digit recognition is a multi-class classification problem in which a machine learning model identifies numerical digits from image pixel values.

This project uses the Scikit-learn Digits dataset, containing 8×8 grayscale images represented as 64 numerical features.

**Key highlights:**
- Dataset containing 1,797 handwritten digit samples.
- Classification across 10 digit classes (0–9).
- Comparison of four supervised machine learning algorithms.
- Model evaluation using accuracy, precision, recall, and F1-score.
- Visual analysis through confusion matrices and sample predictions.

## Dataset Information

| Attribute | Details |
|---|---|
| Dataset | Scikit-learn Digits |
| Total samples | 1,797 |
| Features | 64 pixel values |
| Image dimensions | 8 × 8 |
| Classes | 10 (digits 0–9) |
| Training split | Approximately 77% |
| Testing split | Approximately 23% |
| Random state | 2 |

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Machine Learning Models

Four supervised learning algorithms were implemented and compared:

1. Logistic Regression
2. Support Vector Machine (SVM)
3. K-Nearest Neighbors (KNN)
4. Random Forest Classifier

## Model Performance Comparison

| Model | Accuracy | Weighted F1-score |
|---|---:|---:|
| **Support Vector Machine** | **96.86%** | **96.84%** |
| Random Forest | 95.89% | 95.88% |
| K-Nearest Neighbors | 95.65% | 95.61% |
| Logistic Regression | 94.93% | 94.93% |

SVM achieved the highest test accuracy and weighted F1-score among the four evaluated models.

![Model Accuracy Comparison](model_comparison.png)

## SVM Model Evaluation

The SVM classifier achieved:

- **Accuracy:** 96.86%
- **Weighted Precision:** 0.97
- **Weighted Recall:** 0.97
- **Weighted F1-score:** 0.97

The classification report shows strong performance across all ten digit classes.

![SVM Confusion Matrix](svm_confusion_matrix.png)

## Sample Predictions

The following visualisation demonstrates the model's predictions against the actual digit labels.

![Sample Predictions](sample_predictions.png)

The model correctly identifies most displayed samples. Misclassified examples provide opportunities to investigate visually similar handwritten digits and improve classification performance.

## Project Workflow

1. Load the Scikit-learn Digits dataset.
2. Explore the dataset and inspect handwritten digit images.
3. Prepare training and testing datasets.
4. Train multiple supervised learning models.
5. Compare model accuracy and weighted F1-scores.
6. Evaluate the best-performing model using a classification report and confusion matrix.
7. Visualise sample predictions.

## Getting Started

Clone the repository:

```bash
git clone https://github.com/soham-fast/Number_Prediction.git
cd Number_Prediction
```

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open `Predicting_Numbers.ipynb` and execute the notebook cells.

## Key Learnings

- Understanding multi-class classification.
- Working with image-based numerical datasets.
- Implementing and comparing supervised learning algorithms.
- Evaluating models beyond accuracy.
- Analysing classification errors through confusion matrices.
- Communicating machine learning results through visualisations.

## Future Improvements

- Build an interactive interface for handwritten digit drawing and prediction.
- Experiment with hyperparameter tuning and cross-validation.
- Investigate misclassified samples and improve model generalisation.
- Explore neural networks and deep learning approaches.

## Author

**Soham Kadam**

Aspiring Data Scientist | Machine Learning & AI Enthusiast

GitHub: [@soham-fast](https://github.com/soham-fast)

---

*Built as a hands-on exploration of machine learning and handwritten digit recognition.*
