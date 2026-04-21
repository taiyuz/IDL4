import numpy as np

class Linear:
    def __init__(self, in_features, out_features):
        """
        Initialize the weights and biases with zeros
        W shape: (out_features, in_features)
        b shape: (out_features,)  # Changed from (out_features, 1) to match PyTorch
        """
        # DO NOT MODIFY
        self.W = np.zeros((out_features, in_features))
        self.b = np.zeros(out_features)


    def init_weights(self, W, b):
        """
        Initialize the weights and biases with the given values.
        """
        # DO NOT MODIFY
        self.W = W
        self.b = b

    def forward(self, A):
        """
        :param A: Input to the linear layer with shape (*, in_features)
        :return: Output Z with shape (*, out_features)
        
        Handles arbitrary batch dimensions like PyTorch
        """
        
        self.A = A
        A = A.reshape(-1, self.W.shape[1])
        Z = A @ self.W.T + self.b
        return Z.reshape(*self.A.shape[:-1], self.W.shape[0])

    def backward(self, dLdZ):
        """
        :param dLdZ: Gradient of loss wrt output Z (*, out_features)
        :return: Gradient of loss wrt input A (*, in_features)
        """
        dLdZ = dLdZ.reshape(-1, self.W.shape[0])
        A = self.A.reshape(-1, self.W.shape[1])

        self.dLdW = dLdZ.T @ A
        self.dLdb = dLdZ.sum(axis=0)
        self.dLdA = (dLdZ @ self.W).reshape(self.A.shape)

        return self.dLdA
