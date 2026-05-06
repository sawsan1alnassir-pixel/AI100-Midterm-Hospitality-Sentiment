import tensorflow as tf
from tensorflow.keras import layers
import numpy as np

# AI 100 Midterm Project
# Hospitality/RPTM Deep Learning Practice
# Hotel Review Sentiment Classification

# Sample hotel review dataset
reviews = [
    "The hotel staff were friendly and helpful",
    "The room was clean and comfortable",
    "The location was perfect for tourists",
    "The check in process was fast and easy",
    "The breakfast was fresh and delicious",
    "The resort had excellent service",
    "The hotel was quiet and relaxing",
    "The staff made the guest experience wonderful",
    "The room was dirty and noisy",
    "The staff were rude and unhelpful",
    "The service was slow and disappointing",
    "The hotel location was inconvenient",
    "The bathroom was not clean",
    "The food was cold and terrible",
    "The room smelled bad",
    "The front desk ignored our request"
]

# Labels: 1 = positive, 0 = negative
labels = np.array([
    1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0
])

# Convert reviews into TensorFlow dataset
dataset = tf.data.Dataset.from_tensor_slices((reviews, labels))
dataset = dataset.shuffle(buffer_size=16).batch(4)

# Text vectorization layer
vectorize_layer = layers.TextVectorization(
    max_tokens=1000,
    output_mode="int",
    output_sequence_length=20
)

# Adapt vectorization layer to the review text
vectorize_layer.adapt(reviews)

# Build deep learning model
model = tf.keras.Sequential([
    vectorize_layer,
    layers.Embedding(input_dim=1000, output_dim=16),
    layers.GlobalAveragePooling1D(),
    layers.Dense(16, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Train model
history = model.fit(dataset, epochs=20)

# Test the model with new hospitality/RPTM examples
test_reviews = [
    "The hotel service was excellent and the staff were kind",
    "The room was dirty and the service was terrible",
    "The resort was relaxing and the location was beautiful",
    "The front desk was rude and the food was bad"
]

predictions = model.predict(test_reviews)

print("\nPrediction Results:")
for review, prediction in zip(test_reviews, predictions):
    sentiment = "Positive" if prediction[0] >= 0.5 else "Negative"
    print(f"Review: {review}")
    print(f"Prediction Score: {prediction[0]:.4f}")
    print(f"Predicted Sentiment: {sentiment}")
    print("-" * 50)
