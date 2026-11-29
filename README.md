# Data Science & Machine Learning Projects

A collection of machine learning projects written in Python. Most core algorithms
(linear regression, gradient descent, logistic regression, k-nearest neighbours, matrix
factorization) are **implemented from scratch with NumPy**. scikit-learn is used for
baselines, hyperparameter search and comparison.

The projects cover **regression, classification, recommendation (matrix factorization) and
text classification (NLP)**, with a focus on optimization methods, regularization and model
selection through cross-validation.

## Projects

| Folder | Task | Methods | Data |
|---|---|---|---|
| [`linear_regression_normal_eq`](linear_regression_normal_eq) | Regression, EDA | Exploratory analysis and box plots; simple linear regression from scratch; multiple linear regression solved with the normal equations using **Gaussian elimination, Cholesky and QR decomposition**; residual analysis and RMSE | Gas prices (`GasPrices.csv`) |
| [`Wine_Quality_Gradient_Descent`](Wine_Quality_Gradient_Descent) | Regression | Linear regression trained with **gradient descent** from scratch; step-length strategies compared: fixed step, **Armijo** line search and **Bold Driver** | UCI Wine Quality |
| [`Logistic_Regression_SGD`](Logistic_Regression_SGD) | Binary classification | Logistic regression from scratch (sigmoid, log-likelihood and its gradient); **stochastic gradient descent** and **AdaGrad**; convergence and test log-loss tracking | UCI Bank Marketing, UCI Occupancy Detection |
| [`Ridge_Regression_Mini_BGD`](Ridge_Regression_Mini_BGD) | Regression & classification | **Ridge (L2-regularized)** linear and logistic regression trained with **mini-batch gradient descent** from scratch; **k-fold cross-validation** implemented by hand; grid search over learning rate and λ | UCI Wine Quality, Bank Marketing (`bank.csv`) |
| [`Ridge_Lasso_SGD_GridSearch`](Ridge_Lasso_SGD_GridSearch) | Regression, model selection | Linear regression vs. **Ridge, Lasso and SGDRegressor** (scikit-learn); `GridSearchCV` and `cross_val_score`; polynomial regression of increasing degree to show **overfitting**, and Ridge regularization to control it | Wine Quality (red), synthetic data |
| [`KNN_Classification_Regression`](KNN_Classification_Regression) | Classification & regression | **k-nearest neighbours** from scratch (Euclidean distance, majority vote / mean); choosing k via error-vs-k curves; scikit-learn **KNN vs. Decision Tree** with `GridSearchCV` and cross-validation | Iris, Wine Quality (red) |
| [`SVM_Logistic_Spam_Classification`](SVM_Logistic_Spam_Classification) | Spam detection (NLP) | **SVM** (linear and RBF kernels, LinearSVC) with cross-validated tuning of C; **TF-IDF** text features in a scikit-learn `Pipeline`; **SVM vs. logistic regression** comparison; export to LibSVM format | UCI Spambase, SMS Spam Collection |
| [`Matrix_Factorization`](Matrix_Factorization) | Recommender systems | **Matrix factorization** with SGD from scratch (latent factors, L2 regularization, mean-centred ratings) evaluated with k-fold RMSE; comparison with scikit-learn **NMF** (coordinate descent) | MovieLens 100k, Wine Quality |

## Tech stack

- **Python 3**
- **NumPy**, **pandas**: numerical work and data handling
- **scikit-learn**: baselines, `GridSearchCV`, cross-validation, SVM, NMF, metrics
- **SciPy**: linear algebra (Cholesky / triangular solves)
- **Matplotlib**: learning curves, error-vs-hyperparameter plots, residual plots
- **ucimlrepo**: downloads datasets from the UCI Machine Learning Repository

## How to run

```bash
git clone https://github.com/salihuyar38/DataScience.git
cd DataScience
pip install numpy pandas scikit-learn scipy matplotlib ucimlrepo
```

Each folder is self-contained. The scripts read their data files with relative paths, so run
them from inside their folder, for example:

```bash
cd KNN_Classification_Regression
python task2_A_classification.py
```

Some scripts download their dataset from the UCI repository through `ucimlrepo`, so they need
an internet connection on the first run. Scripts that produce plots open them in a Matplotlib
window.

## Datasets

All datasets are public:
[Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality),
[Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing),
[Occupancy Detection](https://archive.ics.uci.edu/dataset/357/occupancy+detection),
[Spambase](https://archive.ics.uci.edu/dataset/94/spambase),
[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection),
[MovieLens 100k](https://grouplens.org/datasets/movielens/100k/),
Iris (bundled with scikit-learn), and a gas prices dataset.
