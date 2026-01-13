# Multiple Linear Regression from Scratch

A pure Python implementation of **Multiple Linear Regression** using **Gradient Descent**. This project demonstrates the fundamental mathematics of machine learning, including feature scaling, vectorized gradient updates, and cost function optimization.

---

## 🚀 Project Overview
This project implements a linear regression model from the ground up without relying on high-level machine learning libraries like Scikit-Learn. It is designed to predict target values (e.g., house prices) based on multiple input features.

By building this from scratch, I explored:
* **Vectorization** using NumPy to replace slow `for` loops.
* **Feature Scaling** (Z-score normalization) to ensure model stability.
* **Optimization** via Gradient Descent to find global minima.

---

## 🧠 Mathematical Foundations

### 1. Hypothesis Function
The model predicts values using the linear combination of inputs:
$$\hat{y} = Xw + b$$
Where $X$ is the feature matrix, $w$ is the weight vector, and $b$ is the bias.

### 2. Cost Function (Mean Squared Error)
We use MSE to measure how far our predictions are from the actual values:
$$J(w,b) = \frac{1}{2m} \sum_{i=1}^{m} (\hat{y}^{(i)} - y^{(i)})^2$$



### 3. Gradient Descent
The weights and bias are updated iteratively:
$$w = w - \alpha \frac{\partial J}{\partial w}$$
$$b = b - \alpha \frac{\partial J}{\partial b}$$

---

## 🛠️ Implementation Details

* **Z-Score Normalization:** Essential for preventing "overflow" errors and ensuring the features are on a similar scale.
* **Vectorized Math:** Uses `X.T @ error` for gradient calculation, making the code efficient and mathematically concise.
* **Convergence Monitoring:** The script tracks cost history (`j_history`) to ensure the learning rate ($\alpha$) is chosen correctly.

---

## 📊 Results
The model successfully minimizes the cost over time. Below is the convergence plot showing the cost decreasing as the number of iterations increases.

![Cost Convergence](cost_convergence.png)


---

## 📂 Repository Structure
* `linear_regression.py`: Full implementation script.
* `requirements.txt`: Necessary libraries (`numpy`, `pandas`, `matplotlib`).
* `cost_convergence.png`: Output visualization of the training process.

---

## 💻 How to Run
1. **Clone the repo:**
   ```bash
   git clone [https://github.com/yourusername/linear-regression-scratch.git](https://github.com/yourusername/linear-regression-scratch.git)