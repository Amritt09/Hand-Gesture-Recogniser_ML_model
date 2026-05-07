import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf

X = np.load("landmark_X.npy")
Y = np.load("landmark_Y.npy")

print("Dataset:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, stratify=Y, random_state=42
)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(71,)),

    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(5, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(
    X_train, y_train,
    epochs=50,
    validation_data=(X_test, y_test),
    batch_size=16
)

model.save("landmark_model.keras")
print("✅ Model saved")