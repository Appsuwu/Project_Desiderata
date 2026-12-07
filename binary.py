# The inner conjugate-gradient iteration must use Hessian–vector products
# The full Hessian should not be formed.
import numpy as np

# Standard sigmoid model
def objective(x, y, w, lam):

    # u = w transpose x
    u = w @ x

    # we need the sum of every loss np.sum

    # stable implementation (in case of large u and infinity issues)
    # log(1 + exp(u)) = np.logaddexp(0, u)
    loss = np.sum(np.logaddexp(0, u) - y * u)
    
    # regularization term (excluding bias term)
    regularization = (lam / 2) * np.sum(w[:-1] ** 2)
    
    return loss + regularization
# end of given equation into code

# students must derive and implement the Hessian-vector product
# derivation in notes - Evangeline 

# get sigmoid or z
# 1 / (1 + np.exp(-u))
# the probability between 0 and 1 with u varaible
def sigmoid(u):
    return 1 / (1 + np.exp(-u))


# Gradient/slope i guess
def gradient(x, y, w, lam):

    # calculate probabilities -> array
    z = sigmoid(x @ w)

    # R to make sure bias isn't included
    R = np.ones_like(w)
    R[-1] = 0

    # calculate gradient
    grad = x.T @ (z - y) + lam * R * w
    # using x.T since x is an array so its the sum of them

    return grad

def hessian_vector_product(w, v, x, y, lam):

    # calculate probabilities -> array
    z = sigmoid(x @ w)

    # calculate sigmoid derivative (down 1)
    # derived in notes - Evangeline
    s = z * (1 - z)
    # should be diagonal but same calculation without it

    # multiply with vector v overall
    Xv = x @ v
    result = s * Xv

    # d/dw of X transpose (zi - yi)
    Hv = x.T @ result

    # removal of bias ":-1" and the lamada*R*v cacluation
    Hv[:-1] += lam * v[:-1]

    # yay we get the hessian vector product without a hessian formed needed
    return Hv





# General monotone activation

