COVID-19 Fake News Detection
Project Overview
Fake news became a big problem during the COVID-19 pandemic because many people relied on social media for information about their health. For this project, we wanted to see how machine learning and deep learning models could help identify real and fake tweets.

Our research builds on the work of Zamir et al., Machine and Deep Learning Algorithms for Sentiment Analysis During COVID-19: A Vision to Create Fake News Resistant Society. Their best model, BiGRU, achieved 91% accuracy. Since the researchers did not test transformer models, we wanted to see how these models would perform using the same dataset. We also tested other machine learning and deep learning approaches to see how they would compare.
Dataset
We used a COVID-19 fake news dataset from Kaggle containing 6,420 labeled tweets:
- 3,360 real tweets
- 3,060 fake tweets
Split	Percentage	Tweets
Training	70%	4,494
Validation	10%	642
Testing	20%	1,284


All seven models were evaluated on the same test set.
Models
Model	Approach
RoBERTa	Fine-tuned pretrained transformer
DeBERTa	Fine-tuned pretrained transformer
DistilBERT	Fine-tuned lightweight transformer
Stacking Ensemble	Logistic Regression, Random Forest and Linear SVM with a Logistic Regression meta-classifier
SVM + TF-IDF	Linear SVM using TF-IDF text features
XGBoost + TF-IDF	Gradient-boosted decision trees using TF-IDF features
CNN-LSTM	Hybrid convolutional and recurrent neural network


Methodology
We used different preprocessing methods depending on the model. The transformer models used their own tokenizers and were fine-tuned for three epochs. SVM and XGBoost used TF-IDF with up to 10,000 features, while the stacking ensemble used up to 5,000 features. For CNN-LSTM, we converted tweets into numerical sequences and padded them to a fixed length.

We used the validation set to select model settings and checkpoints where applicable. The stacking ensemble used five-fold cross-validation on the training set. We evaluated the final models using accuracy, precision, recall and F1-score.
Results
Rank	Model	Test Accuracy
1	RoBERTa	97.51%
2	DeBERTa	96.96%
3	DistilBERT	96.65%
4	Stacking Ensemble	93.85%
5	SVM + TF-IDF	93.69%
6	XGBoost + TF-IDF	93.38%
7	CNN-LSTM	91.51%


RoBERTa achieved the highest test accuracy among the seven models. All seven models had higher reported accuracy than the parent paper's BiGRU model. However, we used a different dataset split, so these results cannot be directly compared under identical testing conditions. The CNN-LSTM result shown is from its individual test run, not its five-seed average.
Getting Started
The experiments are implemented in Python using Jupyter notebooks and can be run in Google Colab.
1. Clone or download this repository.
2. Open a model notebook in Google Colab or Jupyter.
3. Install the dependencies listed in the notebook. Common libraries include pandas, NumPy, scikit-learn, PyTorch, Transformers, TensorFlow and XGBoost.
4. Make the training, validation and testing CSV files available and update the dataset paths in the notebook. Some notebooks use different filenames or Google Drive paths.
5. Run the cells in order. A GPU is recommended for the transformer and CNN-LSTM experiments.
Limitations
- The dataset focuses on COVID-19 tweets, so the results may not generalize to other topics or social media platforms.
- Our dataset split differs from the parent paper's split.
- The original notebooks use different averaging methods for precision, recall and F1-score, so those metrics should be standardized before direct comparison.
- Model predictions are not a substitute for fact-checking.
References
- Zamir et al. Machine and Deep Learning Algorithms for Sentiment Analysis During COVID-19: A Vision to Create Fake News Resistant Society.
- Vieira and Figueira. Emotional Sequencing as a Marker of Manipulation in Social Media Disinformation.
- Bhardwaj et al. Fake Social Media News and Distorted Campaign Detection Framework Using Sentiment Analysis & Machine Learning. https://doi.org/10.1016/j.heliyon.2024.e36049
