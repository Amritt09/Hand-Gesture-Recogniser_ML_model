import numpy as np

X = np.load("X.npy")
Y = np.load("Y.npy")

print("X shape:", X.shape)
print("Y shape:", Y.shape)
print("First label:", Y[0])
