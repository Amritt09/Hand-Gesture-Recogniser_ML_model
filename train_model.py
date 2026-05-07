import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

# Load data
X = np.load("X.npy")
Y = np.load("Y.npy")

# Convert one-hot to labels
Y = np.argmax(Y, axis=1)

# Normalize
X = X.astype("float32") / 255.0

# Mean centering (boosts learning)
mean = np.mean(X)
std = np.std(X)
X = (X - mean) / std

# Flatten images
X = X.reshape(len(X), -1)

# Split data
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42, shuffle=True
)

# Improved baseline model
model = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(X.shape[1],)),
    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    X_train, Y_train,
    epochs=40,
    batch_size=32,
    validation_data=(X_test, Y_test)
)

model.save("gesture_model_fixed.h5")
print("Model saved successfully!")
model.save_weights("gesture.weights.h5")
