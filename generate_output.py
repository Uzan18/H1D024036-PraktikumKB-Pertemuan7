# Script untuk generate output gambar (non-interaktif)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import os

os.makedirs('output', exist_ok=True)

dataset = pd.read_csv('iris.data', header=None, sep=',')
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = Sequential([
    Input(shape=X_train.shape[1:]),
    Dense(1000, activation='relu'),
    Dense(500, activation='relu'),
    Dense(300, activation='relu'),
    Dense(3, activation='softmax')
])

with open('output/model_summary.txt', 'w') as f:
    model.summary(print_fn=lambda x: f.write(x + '\n'))

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test))

loss, accuracy = model.evaluate(X_test, y_test)
print(f"\nLoss: {loss:.4f}, Accuracy: {accuracy:.4f}")

with open('output/evaluation.txt', 'w') as f:
    f.write(f"Loss: {loss:.4f}\nAccuracy: {accuracy:.4f}\n")

pd.DataFrame(history.history).plot(figsize=(10, 6))
plt.title('Grafik Loss dan Accuracy Selama Pelatihan')
plt.xlabel('Epoch')
plt.ylabel('Nilai')
plt.grid(True)
plt.tight_layout()
plt.savefig('output/training_history.png', dpi=150)
plt.close()
print("Saved: output/training_history.png")

predictions = model.predict(X_test)
predicted_classes = predictions.argmax(axis=1)

cm = confusion_matrix(y_test, predicted_classes)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.savefig('output/confusion_matrix.png', dpi=150)
plt.close()
print("Saved: output/confusion_matrix.png")

new_data = np.array([[5.1, 3.5, 1.4, 0.2]])
prediction = model.predict(new_data)
predicted_class = prediction.argmax(axis=1)
predicted_label = label_encoder.inverse_transform(predicted_class)
print(f"\nContoh prediksi [5.1, 3.5, 1.4, 0.2]: {predicted_label[0]}")
print("\nSelesai!")
