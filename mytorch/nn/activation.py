import numpy as np


class Softmax:
    """
    A generic Softmax activation function that can be used for any dimension.
    """
    def __init__(self, dim=-1):
        """
        :param dim: Dimension along which to compute softmax (default: -1, last dimension)
        DO NOT MODIFY
        """
        self.dim = dim

    def forward(self, Z):
        """
        :param Z: Data Z (*) to apply activation function to input Z.
        :return: Output returns the computed output A (*).
        """
        if self.dim > len(Z.shape) or self.dim < -len(Z.shape):
            raise ValueError("Dimension to apply softmax to is greater than the number of dimensions in Z")
        
        axis = self.dim if self.dim >= 0 else Z.ndim + self.dim
        Z = Z - np.max(Z, axis=axis, keepdims=True)
        Z = np.exp(Z)
        self.A = Z / np.sum(Z, axis=axis, keepdims=True)
        return self.A

    def backward(self, dLdA):
        """
        :param dLdA: Gradient of loss wrt output
        :return: Gradient of loss with respect to activation input
        """
        axis = self.dim if self.dim >= 0 else dLdA.ndim + self.dim
        return self.A * (dLdA - np.sum(dLdA * self.A, axis=axis, keepdims=True))
 

    