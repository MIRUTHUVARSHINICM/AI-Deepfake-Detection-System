import os
import cv2
import numpy as np

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam

from sklearn.model_selection import train_test_split

# -----------------------------
# Dataset Paths
# -----------------------------
real_path = 'dataset/real'
fake_path = 'dataset/fake'

IMG_SIZE = 224

data = []
labels = []

# -----------------------------
# Load REAL Images
# -----------------------------
for img_name in os.listdir(real_path):

    img_path = os.path.join(real_path, img_name)

    image = cv2.imread(img_path)

    if image is not None:

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

        data.append(image)

        labels.append(0)

# -----------------------------
# Load FAKE Images
# -----------------------------
for img_name in os.listdir(fake_path):

    img_path = os.path.join(fake_path, img_name)

    image = cv2.imread(img_path)

    if image is not None:

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

        data.append(image)

        labels.append(1)

# -----------------------------
# Convert Arrays
# -----------------------------
X = np.array(data, dtype='float32') / 255.0
y = np.array(labels)

print("Dataset Loaded")
print("Total Images:", len(X))

# -----------------------------
# Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Data Augmentation
# -----------------------------
datagen = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True
)

# -----------------------------
# Base Model
# -----------------------------
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224,224,3)
)

base_model.trainable = False

# -----------------------------
# Custom Layers
# -----------------------------
x = base_model.output

x = GlobalAveragePooling2D()(x)

x = Dense(128, activation='relu')(x)

x = Dropout(0.5)(x)

output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)

# -----------------------------
# Compile Model
# -----------------------------
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# -----------------------------
# Train Model
# -----------------------------
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=32),
    validation_data=(X_test, y_test),
    epochs=10
)

# -----------------------------
# Evaluate
# -----------------------------
loss, accuracy = model.evaluate(X_test, y_test)

print(f"Accuracy: {accuracy:.2f}")

# -----------------------------
# Save Model
# -----------------------------
model.save('models/deepfake_model.h5')

print("Model Saved Successfully")