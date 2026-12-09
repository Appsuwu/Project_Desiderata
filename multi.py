# import libraries
import numpy as np

class MulticlassSoftmax:
    def __init__(self, X, Y, lam):
        self.X = np.asarray(X, dtype=float)
        assert np.allclose(self.X[:, -1], 1.0), "last column of X must be the bias column of ones"
        self.Y = np.asarray(Y, dtype=float)
        self.lam = float(lam)
        self.N, D_plus_1 = self.X.shape
        self.D = D_plus_1 - 1
        self.K = self.Y.shape[1] 
        self.Z = None

        # Evaluation counters
        self.n_obj = 0
        self.n_grad = 0
        self.n_hvp = 0

    def logsumexp_rows(self, U):
        """
        Row-wise log(sum_k exp(u_ik)), computed without overflow.
        """
        m = U.max(axis=1, keepdims=True)          # NUMERICALLY STABLE SHIFT: subtract the row max
        return m[:, 0] + np.log(np.exp(U - m).sum(axis=1))


    def softmax_rows(self, U):
        """
        Row-wise softmax z_ik = exp(u_ik) / sum_l exp(u_il) calculated with stable shift
        """
        return np.exp(U - self.logsumexp_rows(U)[:, None])
    
    def apply_C(self, M):
        """
        Return C M without building C = diag(1, ..., 1, 0)
        """
        M_reg = M.copy()
        M_reg[-1, :] = 0.0
        return M_reg

    def logits(self, W):
        """U = X W, shape N x K."""
        return self.X @ W

    def probabilities(self, W):
        """Z = softmax(X W), row-wise, shape N x K."""
        return self.softmax_rows(self.logits(W))

    def reset_counters(self):
        self.n_obj = self.n_grad = self.n_hvp = 0

    def project(self, V):
        """
        Gauge projection V <- V (I - e e^T / K) = V - (V e) e^T / K.
        """
        e = np.ones(self.K)
        return V - np.outer(V @ e, e) / self.K

    def data_term(self, W):
        """sum_i l(y_i, u_i) = sum_i [ logsumexp(u_i) - sum_k u_ik y_ik ]."""
        U = self.logits(W)
        l = self.logsumexp_rows(U) - np.sum(U * self.Y, axis=1)   # l_i for each sample
        return np.sum(l)

    def objective(self, W):
        """L(W) = data term + (lambda/2) Tr(W^T C W)."""
        self.n_obj += 1
        # Tr(W^T C W) = sum_k sum_d c_d W_dk^2 = <W, C W>.
        penalty = 0.5 * self.lam * np.sum(W * self.apply_C(W))
        return self.data_term(W) + penalty

    def gradient(self, W):
        """
        grad = X^T (Z - Y) + lambda C W.

        Also stores Z so that hvp() can reuse it until W changes.
        """
        self.n_grad += 1
        Z = self.probabilities(W)
        self.Z = Z
        return self.X.T @ (Z - self.Y) + self.lam * self.apply_C(W)

    def hvp(self, V, Z=None):
        """
        HV = X^T B + lambda C V, without forming H or any J_i.

        A = XV, s_i = (Z A^T)_ii = sum_l z_il A_il (= mu_i),
        B_ij = z_ij (A_ij - s_i), i.e. B = A o Z - S Z. Multiplying by the
        diagonal S = diag(s) on the left scales row i by s_i, so S Z is
        s[:, None] * Z and S is never built.

        Z defaults to the one stored by the last gradient(W) call unless explicitly given 
        """
        if Z is None:
            if self.Z is None:
                raise RuntimeError("Call gradient(W) before hvp(V)")
            Z = self.Z
        self.n_hvp += 1
        A = self.X @ V                          # A = XV
        s = np.sum(Z * A, axis=1)               # s_i = (Z A^T)_ii = mu_i
        B = A * Z - s[:, None] * Z              # B = A o Z - S Z
        HV = self.X.T @ B + self.lam * self.apply_C(V)
        return HV