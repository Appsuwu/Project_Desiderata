# load required libraries
import numpy as np
from sklearn.datasets import load_digits, load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss

from multi import MulticlassSoftmax
from binary import BinaryModel
from newt import newton_cg


def prepare(X, y, seed=0):
    """Split, standardize with training statistics, append the bias column last."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed)

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0                     # constant features, e.g. blank pixels in Digits
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    X_train = np.hstack([X_train, np.ones((X_train.shape[0], 1))])
    X_test = np.hstack([X_test, np.ones((X_test.shape[0], 1))])
    return X_train, X_test, y_train, y_test


def one_hot(y, K):
    Y = np.zeros((y.shape[0], K))
    Y[np.arange(y.shape[0]), y] = 1.0
    return Y


def report(name, info):
    print(f"{name} {info['status']}")
    print(f"Outer iteration count = {info['outer_iters']}")
    print(f"Conjugate gradient iteration count = {info['total_cg_iters']}")
    print(f"Hessian Vector Product count = {info['n_hvp']}")
    print(f"Final Objective value = {info['objective']}")
    print(f"Final gradient norm = {info['grad_norm']}")
    print(f"Wall clock time = {info['time']}")

def main():
    lam = 1.0
    # binary tasks
    X, y = load_digits(return_X_y=True)
    keep = y <= 1                           # digits 0 versus 1
    binary_tasks = [("Digits 0 vs 1", X[keep], y[keep]),
                    ("Breast Cancer",) + load_breast_cancer(return_X_y=True)]
    for name, X, y in binary_tasks:
        X_train, X_test, y_train, y_test = prepare(X, y)
        for activation in ("sigmoid", "atan"):
            model = BinaryModel(X_train, y_train, lam, activation=activation)
            w, info = newton_cg(model, np.zeros(X_train.shape[1]))
            accuracy = np.mean((X_test @ w > 0) == y_test)
            report(f"{name}, {activation}", info)
            print(f"test accuracy: {accuracy}")
            if activation == "sigmoid":
                train_ll = log_loss(y_train, model.activation(X_train @ w))
                test_ll = log_loss(y_test, model.activation(X_test @ w))
                print(f"train log loss: {train_ll:.6f}")
                print(f"test log loss: {test_ll:.6f}")
            print("="*50)
    # multiclass tasks
    for name, loader in [("Digits (10 classes)", load_digits), ("Wine", load_wine)]:
        X, y = loader(return_X_y=True)
        K = len(np.unique(y))
        X_train, X_test, y_train, y_test = prepare(X, y)
        model = MulticlassSoftmax(X_train, one_hot(y_train, K), lam)
        W, info = newton_cg(model, np.zeros((X_train.shape[1], K)))
        report(name, info)
        accuracy = np.mean(np.argmax(X_test @ W, axis=1) == y_test)
        print(f"test accuracy: {accuracy}")
        labels = np.arange(K)
        train_ll = log_loss(y_train, model.softmax_rows(X_train @ W), labels=labels)
        test_ll = log_loss(y_test, model.softmax_rows(X_test @ W), labels=labels)
        print(f"train log loss: {train_ll:.6f}")
        print(f"test log loss: {test_ll:.6f}")
        print("="*50)


if __name__ == "__main__":
    main()
