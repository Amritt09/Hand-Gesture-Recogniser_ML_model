import numpy as np
import matplotlib.pyplot as plt

X = np.load("X.npy")
Y = np.load("Y.npy")

# convert one-hot to number
labels = np.argmax(Y, axis=1)

print("First 20 labels:", labels[:20])
print("Unique labels:", np.unique(labels))

# show first image
plt.imshow(X[0], cmap="gray")
plt.title("Label = " + str(labels[0]))
plt.show()
