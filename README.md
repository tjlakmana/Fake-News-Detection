# COVID-19 Fake News Detection

## Authors

- Tara Johnson
- Aliya Lakmana
  
## Project Overview

Fake news became a big problem during the COVID-19 pandemic because many people relied on social media for information about their health. For this project, we wanted to see how machine learning and deep learning models could help identify real and fake tweets.

Our research builds on the work of Zamir et al., *Machine and Deep Learning Algorithms for Sentiment Analysis During COVID-19: A Vision to Create Fake News Resistant Society*. Their best model, BiGRU, achieved 91% accuracy. Since the researchers didn't test transformer models, we wanted to see how these models would perform using the same dataset.

## Research Objectives

- Expand on the research from the parent paper.
- Implement and evaluate seven additional models.
- Compare traditional machine learning, deep learning, and transformer models.
- Identify which model performs the best at detecting fake news.
- Understand the limitations of using machine learning for fake news detection.

## Dataset

We used a COVID-19 Fake News Dataset from Kaggle containing 6,420 labeled tweets.

- **Total tweets:** 6,420
- **Real tweets:** 3,360
- **Fake tweets:** 3,060

### Dataset Split

| Dataset | Percentage | Number of Tweets |
|---|---:|---:|
| Training | 70% | 4,494 |
| Validation | 10% | 642 |
| Testing | 20% | 1,284 |

All seven models were evaluated using the same test set.

## Models

### Transformer Models
- RoBERTa
- DeBERTa
- DistilBERT

### Machine Learning Models
- Support Vector Machine (SVM) + TF-IDF
- XGBoost + TF-IDF

### Ensemble Learning
- Stacking Ensemble
  - Logistic Regression
  - Random Forest
  - Linear SVM
  - Logistic Regression as the final classifier

### Deep Learning
- CNN-LSTM

## Methodology

### Data Preprocessing

We used different preprocessing methods depending on the model.

- Transformer models used their own pretrained tokenizers.
- SVM and XGBoost used TF-IDF with up to 10,000 features.
- The stacking ensemble used TF-IDF with up to 5,000 features.
- CNN-LSTM converted tweets into numerical sequences and padded them to the same length.

### Model Training

- Transformer models were fine-tuned for three epochs using a learning rate of 2e-5.
- SVM and XGBoost used hyperparameter tuning to select the best model settings.
- The stacking ensemble used five-fold cross-validation.
- CNN-LSTM used an embedding layer, convolutional layer, LSTM layer, dropout, and early stopping.

The validation set was used to select model settings and checkpoints where applicable. The test set was used to evaluate final model performance.

### Evaluation Metrics

We evaluated our models using the following metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Results

| Rank | Model | Test Accuracy |
|---:|---|---:|
| 1 | **RoBERTa** | **97.51%** |
| 2 | DeBERTa | 96.96% |
| 3 | DistilBERT | 96.65% |
| 4 | Stacking Ensemble | 93.85% |
| 5 | SVM + TF-IDF | 93.69% |
| 6 | XGBoost + TF-IDF | 93.38% |
| 7 | CNN-LSTM | 91.51% |

### Key Findings

- RoBERTa achieved the highest test accuracy of 97.51%.
- Transformer models outperformed the other models in our study.
- The stacking ensemble achieved higher accuracy than our individual traditional machine learning models.
- All seven models achieved higher reported accuracy than the parent paper's BiGRU model.

Although our models achieved higher reported accuracy, we used a different dataset split from the parent paper, so the results cannot be directly compared under identical testing conditions.

The CNN-LSTM result shown is from its individual test run rather than its average performance across five random seeds.

## Technologies and Libraries

- Python
- Google Colab
- Jupyter Notebook
- Pandas
- NumPy
- Scikit-learn
- PyTorch
- TensorFlow
- Keras
- Hugging Face Transformers
- XGBoost
- Matplotlib
- Seaborn

## Getting Started

1. Clone or download this repository.
2. Open the desired model notebook in Google Colab or Jupyter Notebook.
3. Install the required libraries listed in the notebook.
4. Make sure the training, validation, and testing datasets are available.
5. Update the dataset file paths if needed.
6. Run the notebook.

A GPU is recommended for training the transformer and deep learning models.

## Limitations

- The dataset focuses on COVID-19-related tweets.
- The models may not perform as well on other topics or social media platforms.
- Our dataset split differs from the parent paper.
- Some models use different averaging methods for precision, recall, and F1-score.
- Machine learning models cannot completely replace human fact-checking.

## Future Work

- Test the models using larger and more diverse datasets.
- Explore additional transformer models.
- Standardize evaluation metrics across all models.
- Evaluate model performance across multiple random seeds.
- Explore real-time fake news detection on social media.

## References

1. Zamir et al. *Machine and Deep Learning Algorithms for Sentiment Analysis During COVID-19: A Vision to Create Fake News Resistant Society.*

2. Vieira and Figueira. *Emotional Sequencing as a Marker of Manipulation in Social Media Disinformation.*

3. Bhardwaj et al. *Fake Social Media News and Distorted Campaign Detection Framework Using Sentiment Analysis & Machine Learning.*
   https://doi.org/10.1016/j.heliyon.2024.e36049
