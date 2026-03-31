"""
Simple SVM example in Python.

This script uses scikit-learn to train a small linear SVM on a toy dataset.
The code is heavily commented on purpose, so each step is easy to follow.
"""

from sklearn.svm import SVC


# Training data:
# Each inner list is one sample with two numeric features.
# You can think of them as x and y coordinates in a 2D plane.
X = [
    [1, 2],
    [2, 3],
    [2, 0],
    [6, 5],
    [7, 7],
    [8, 6],
]

# Labels for each sample above.
# The first three points belong to class 0.
# The last three points belong to class 1.
y = [0, 0, 0, 1, 1, 1]

# Create a Support Vector Classifier.
# kernel="linear" means the model will try to separate the classes
# using a straight line in the original feature space.
# C controls the balance between having a larger margin and
# classifying the training points correctly.
model = SVC(kernel="linear", C=1.0)

# Train the SVM on the dataset.
# During training, the model finds the decision boundary that
# best separates the two classes with maximum margin.
model.fit(X, y)

# New points that were not seen during training.
# The model will predict which class each point belongs to.
test_points = [
    [3, 2],
    [7, 6],
]

# Ask the trained model to predict the class for each new point.
predictions = model.predict(test_points)

# Print the predictions in a readable format.
print("Predictions for new points:")
for point, predicted_class in zip(test_points, predictions):
    print(f"  Point {point} -> class {predicted_class}")

# Support vectors are the most important training samples.
# They are the points closest to the separating boundary and
# effectively define the classifier.
print("\nSupport vectors:")
for vector in model.support_vectors_:
    print(f"  {vector}")

# The model also stores the index of the support vectors
# relative to the original training dataset.
print("\nIndices of support vectors in the training set:")
print(model.support_)

# For a linear SVM, we can inspect the learned weight vector
# and bias term of the separating hyperplane: w.x + b = 0.
print("\nLearned hyperplane parameters:")
print("Weights:", model.coef_[0])
print("Bias:", model.intercept_[0])
