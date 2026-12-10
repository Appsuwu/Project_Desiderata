# load required libraries 
import numpy as np

# Binary model with a choice of activation: "sigmoid" (standard) or "atan" (nonstandard)
class BinaryModel:
    def __init__(self, x, y, lam, activation="sigmoid"):
        assert activation in ("sigmoid", "atan"), "activation must be 'sigmoid' or 'atan'"
        self.x = np.asarray(x, dtype=float)
        assert np.allclose(self.x[:, -1], 1.0), "last column of x must be the bias column of ones"
        self.y = np.asarray(y, dtype=float)
        self.lam = float(lam)
        self.activation_name = activation
        self.s = None        # activation derivative, cached by gradient()

        # Evaluation counters
        self.n_obj = 0
        self.n_grad = 0
        self.n_hvp = 0

    # get sigmoid
    def sigmoid(self, u):
        # to ensure stability a positive number is never exponentiated
        e = np.exp(-np.abs(u))
        return np.where(u >= 0, 1 / (1 + e), e / (1 + e))

    # phi*(u), the integral of the activation, used in the loss
    def phi_star(self, u):
        if self.activation_name == "sigmoid":
            # stable softplus: log(1 + exp(u)) = np.logaddexp(0, u)
            return np.logaddexp(0, u)
        # atan: integral of the activation from 0 to u
        return u / 2 + u * np.arctan(u) / np.pi - np.log1p(u ** 2) / (2 * np.pi)

    def activation(self, u):
        if self.activation_name == "sigmoid":
            return self.sigmoid(u)
        return 0.5 + np.arctan(u) / np.pi

    # s = sigma'(u)
    def activation_derivative(self, u):
        if self.activation_name == "sigmoid":
            z = self.sigmoid(u)
            return z * (1 - z)
        return 1 / (np.pi * (1 + u ** 2))

    def project(self, v):
        return v             # no gauge in the binary model

    def reset_counters(self):
        self.n_obj = self.n_grad = self.n_hvp = 0

    def objective(self, w):
        self.n_obj += 1

        u = self.x @ w

        # loss is phi*(u) - y u for whichever activation was chosen
        loss = np.sum(self.phi_star(u) - self.y * u)

        # regularization term (excluding bias term)
        regularization = (self.lam / 2) * np.sum(w[:-1] ** 2)

        return loss + regularization

    def gradient(self, w):
        self.n_grad += 1

        u = self.x @ w

        # calculate probabilities 
        z = self.activation(u)              

        # calculate activation derivative here once, reused by every HVP at this w
        self.s = self.activation_derivative(u)

        # R to make sure bias isn't included
        R = np.ones_like(w)
        R[-1] = 0

        # calculate gradient
        grad = self.x.T @ (z - self.y) + self.lam * R * w

        return grad

    def hvp(self, v):
        self.n_hvp += 1

        # multiply with vector v overall
        Xv = self.x @ v
        result = self.s * Xv

        Hv = self.x.T @ result

        # removal of bias and the lambda*R*v calculation
        Hv[:-1] += self.lam * v[:-1]

        return Hv