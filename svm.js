/*
Simple SVM-like example in JavaScript.

This file reproduces the same binary classification idea as the Python example,
but with a very small educational implementation of a linear margin-based model.

Important:
This is not a full production SVM solver. It is a compact learning example that
shows the same core mechanics: weights, bias, margin, training loop, and prediction.
*/

// Training data:
// Each point contains two numeric features, similar to x and y coordinates.
const X = [
  [1, 2],
  [2, 3],
  [2, 0],
  [6, 5],
  [7, 7],
  [8, 6],
];

// Binary labels for the points above.
// We use -1 and +1 because that is the standard convention in SVM math.
const y = [-1, -1, -1, 1, 1, 1];

// Model parameters.
// w is the weight vector of the separating hyperplane.
// b is the bias term.
let w = [0, 0];
let b = 0;

// Training hyperparameters.
// learningRate controls how large each update step is.
// lambda is the regularization strength, which helps keep weights small.
// epochs is the number of passes over the training data.
const learningRate = 0.01;
const lambda = 0.01;
const epochs = 1000;

// Compute the dot product between two 2D vectors.
// This is the core operation used by linear classifiers.
function dot(a, b) {
  return a[0] * b[0] + a[1] * b[1];
}

// Train the model using a simple hinge-loss style update rule.
// The goal is to push correctly classified points outside the margin
// while also keeping the weights from growing too much.
for (let epoch = 0; epoch < epochs; epoch++) {
  for (let i = 0; i < X.length; i++) {
    const xi = X[i];
    const yi = y[i];

    // Compute the signed margin for the current point.
    // If margin >= 1, the point is correctly classified and outside the margin.
    // If margin < 1, the model needs to update more aggressively.
    const margin = yi * (dot(w, xi) + b);

    if (margin >= 1) {
      // Only apply regularization when the point already satisfies the margin.
      w[0] -= learningRate * (2 * lambda * w[0]);
      w[1] -= learningRate * (2 * lambda * w[1]);
    } else {
      // Apply both regularization and classification correction.
      // This nudges the separating boundary in the direction that
      // better classifies the current sample.
      w[0] -= learningRate * (2 * lambda * w[0] - yi * xi[0]);
      w[1] -= learningRate * (2 * lambda * w[1] - yi * xi[1]);
      b += learningRate * yi;
    }
  }
}

// Predict the class of a new point.
// Positive score means class +1, negative score means class -1.
function predict(point) {
  const score = dot(w, point) + b;
  return score >= 0 ? 1 : -1;
}

// New samples to classify after training.
const testPoints = [
  [3, 2],
  [7, 6],
];

console.log("Predictions for new points:");
for (const point of testPoints) {
  console.log(`  Point ${JSON.stringify(point)} -> class ${predict(point)}`);
}

// Show the learned linear boundary parameters.
console.log("\nLearned parameters:");
console.log("Weights:", w);
console.log("Bias:", b);

// Show which training points sit closest to the boundary.
// In a real SVM solver, support vectors are obtained from the optimization result.
// Here we approximate them by checking which points have margin close to 1.
console.log("\nApproximate support vectors:");
for (let i = 0; i < X.length; i++) {
  const margin = y[i] * (dot(w, X[i]) + b);
  if (Math.abs(margin - 1) < 0.25) {
    console.log(`  Point ${JSON.stringify(X[i])} with label ${y[i]}`);
  }
}
