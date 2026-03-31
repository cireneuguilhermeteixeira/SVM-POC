# SVM Proof of Concept

This repository is a small proof of concept for understanding Support Vector Machines (SVMs).

It focuses on the core ideas behind SVM:

- what an SVM is
- what support vectors are
- what kernels do
- the basic mathematical intuition
- how nonlinear feature combinations such as `x * y` can be handled
- how SVM can be extended to more than two classes
- a minimal implementation example in Python
- the same idea reproduced in JavaScript

## 1. What Is an SVM?

A Support Vector Machine is a supervised learning algorithm used for:

- classification
- regression
- outlier detection

In the classification setting, the goal is to find a decision boundary that separates classes as well as possible.

For a binary classification problem, if the data is linearly separable, SVM tries to find the hyperplane with the **maximum margin**.

The margin is the distance between the separating hyperplane and the closest training points from each class.

The key idea is:

- many possible separating lines may exist
- SVM chooses the one that leaves the largest safety gap between classes

This usually improves generalization on unseen data.

## 2. Support Vectors

Support vectors are the training points that lie closest to the separating boundary.

They are important because they define the classifier. If you move or remove points far from the boundary, the solution often changes very little. But if you change the support vectors, the decision boundary can change significantly.

In practice:

- support vectors are the most critical examples
- they determine the margin
- they drive the final decision function

That is why the model is called a **Support Vector Machine**.

## 3. Geometric Intuition

For a 2D binary problem, the decision boundary is a line. In 3D, it is a plane. In higher dimensions, it is called a hyperplane.

A hyperplane can be written as:

```text
w · x + b = 0
```

Where:

- `w` is the weight vector
- `x` is the input vector
- `b` is the bias term

The prediction is based on the sign of:

```text
f(x) = w · x + b
```

If `f(x) > 0`, assign one class. If `f(x) < 0`, assign the other.

## 4. Basic Mathematical Theorem and Optimization Idea

The central optimization idea of a hard-margin SVM is:

```text
minimize   (1/2) ||w||^2
subject to yi (w · xi + b) >= 1, for all i
```

This means:

- we want the separator with the smallest `||w||`
- minimizing `||w||` is equivalent to maximizing the margin
- every training point must be correctly classified and stay outside the margin

For real-world noisy data, the soft-margin formulation is more common:

```text
minimize   (1/2) ||w||^2 + C Σ ξi
subject to yi (w · xi + b) >= 1 - ξi
           ξi >= 0
```

Where:

- `ξi` are slack variables that allow some violations
- `C` controls the tradeoff between a wider margin and fewer classification errors

A fundamental theoretical result behind SVM is that the solution can be expressed in terms of inner products between training points. This is what makes the kernel trick possible.

The dual form looks like:

```text
maximize   Σ αi - (1/2) Σ Σ αi αj yi yj (xi · xj)
subject to αi >= 0
           Σ αi yi = 0
```

And the classifier becomes:

```text
f(x) = Σ αi yi (xi · x) + b
```

Only points with `αi > 0` become support vectors.

## 5. Kernel

Sometimes the data is not linearly separable in the original input space. A kernel allows SVM to behave as if the data had been mapped into a higher-dimensional feature space, without computing that mapping explicitly.

Instead of using:

```text
xi · xj
```

we use:

```text
K(xi, xj) = φ(xi) · φ(xj)
```

This is called the **kernel trick**.

Common kernels:

- Linear kernel: `K(x, z) = x · z`
- Polynomial kernel: `K(x, z) = (x · z + c)^d`
- RBF / Gaussian kernel: `K(x, z) = exp(-γ ||x - z||^2)`
- Sigmoid kernel: `K(x, z) = tanh(a x · z + c)`

## 6. Example of Feature Combinations Such as `x * y`

Some classification problems cannot be solved well using only the original features `x` and `y`, but become separable if we create interaction terms such as:

```text
x^2, y^2, x * y
```

For example, imagine a dataset where the class depends on whether:

```text
x * y > 0
```

This means:

- class A when `x` and `y` have the same sign
- class B when `x` and `y` have opposite signs

In the original 2D space, this creates an XOR-like pattern and is not linearly separable with a single straight line.

But if we define a new feature:

```text
z = x * y
```

then the problem can become separable in the transformed space.

This is exactly the kind of situation where kernels are useful. A polynomial kernel can implicitly represent interactions like:

- `x * y`
- `x^2`
- `y^2`

without you manually building every feature.

## 7. How SVM Works with More Than Two Classes

Standard SVM is naturally a binary classifier. When you have more than two classes, common strategies are:

### One-vs-Rest (OvR)

If there are `K` classes:

- train `K` binary classifiers
- each classifier learns: "class k" versus "all other classes"
- during prediction, choose the class with the highest score

Example with 3 classes: `A`, `B`, `C`

- classifier 1: `A` vs (`B`, `C`)
- classifier 2: `B` vs (`A`, `C`)
- classifier 3: `C` vs (`A`, `B`)

### One-vs-One (OvO)

For `K` classes:

- train one classifier for each pair of classes
- total number of classifiers:

```text
K (K - 1) / 2
```

Example with 3 classes:

- `A` vs `B`
- `A` vs `C`
- `B` vs `C`

Prediction is usually made by voting.

In practice:

- `scikit-learn` commonly uses OvO for `SVC`
- other libraries may use OvR by default

## 8. Simple Python Example

The Python example is available in [`svm.py`](/home/cdearaujo/Documents/projects/SVM-POC/svm.py).

It uses `scikit-learn` to classify a tiny binary dataset and prints:

- predictions for a few test points
- the support vectors
- the indices of the support vectors
- the learned linear hyperplane parameters

### Installing dependency

```bash
pip install scikit-learn
```

### Expected idea

The model learns a linear boundary between the two groups and exposes the support vectors used to define that boundary.

## 9. Equivalent JavaScript Example

The JavaScript version is available in [`svm.js`](/home/cdearaujo/Documents/projects/SVM-POC/svm.js).

JavaScript does not have the same standard ML ecosystem as Python, so this example reproduces the same idea with a small linear margin-based classifier to show the same mechanics: weighted sum plus threshold.

This is not a full industrial SVM solver. It is a simple educational implementation inspired by the same linear separation idea.

### Running the JavaScript example

```bash
node svm.js
```

## 10. Python and JavaScript Comparison

Python version:

- uses a real SVM implementation from `scikit-learn`
- handles optimization internally
- is the best option for real machine learning experiments

JavaScript version:

- demonstrates the same decision-function idea
- is useful for learning and browser/server-side demos
- is not a full replacement for mature SVM libraries

## 11. Summary

SVM is a strong classification method based on maximum margin separation.

The main concepts are:

- the separating hyperplane
- the margin
- support vectors
- kernel functions for nonlinear separation
- multiclass strategies such as One-vs-Rest and One-vs-One

When interactions like `x * y` matter, kernels or explicit feature engineering can transform a nonlinear problem into one that becomes separable in another feature space.

For a proof of concept:

- start with a linear SVM
- inspect support vectors
- test a polynomial kernel when feature interactions matter
- use OvR or OvO when moving to multiclass classification
