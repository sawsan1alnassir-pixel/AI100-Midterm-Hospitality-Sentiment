# AI 100 Midterm Project: Deep Learning Practice

## Project Title
Hotel Review Sentiment Classification in Hospitality

## Project Description
This project uses a deep learning model to classify hotel reviews as positive or negative. The topic is related to Hospitality and RPTM because guest reviews are important for understanding customer satisfaction, service quality, and tourism experiences.

## Problem Definition
The classification problem is to predict whether a hotel review is positive or negative based on the words in the review.

## Dataset
I created a small sample dataset of hotel reviews. The dataset includes positive reviews and negative reviews related to hotel rooms, staff, service, food, location, and guest experience.

## Deep Learning Model
The model uses:
- TextVectorization layer
- Embedding layer
- GlobalAveragePooling1D layer
- Dense neural network layers
- Sigmoid output layer for binary classification

## Results
The model was trained on sample hotel reviews and tested on new hospitality-related reviews. The output shows a prediction score and whether each review is classified as positive or negative.

## Lessons Learned
I learned how text data can be converted into numbers and used by a deep learning model. I also learned that deep learning can be useful in hospitality because it can help businesses understand guest feedback more efficiently.

## How to Run
Install TensorFlow:

```bash
pip install tensorflow
