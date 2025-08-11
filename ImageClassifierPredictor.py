import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import datasets, layers, models
from tensorflow.python.ops.metrics_impl import accuracy

(train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()
train_images, test_images = train_images / 255, test_images / 255

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

# Load trained model
model = models.load_model('/Classifier/image_classifier.keras')

# Load and preprocess image
img = cv.imread('/download.webp')
img = cv.cvtColor(img, cv.COLOR_BGR2RGB)  # Convert BGR to RGB
img = cv.resize(img, (32, 32))  # Resize to 32x32 to match model input
img = img / 255.0  # Normalize to [0, 1]

# Display image
plt.imshow(img)  # No cmap for RGB images
plt.axis('off')  # Hide axes
plt.show()

# Make prediction
prediction = model.predict(np.array([img]))  # Add batch dimension
index = np.argmax(prediction[0])  # Get index of highest probability
print(f'Prediction is: {class_names[index]}')