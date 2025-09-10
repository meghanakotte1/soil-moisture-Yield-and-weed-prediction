import cv2
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import seaborn as sns
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt


# 1. Load the Dataset
def load_images_from_folder(folder_path):
    images = []
    labels = []
    for label in os.listdir(folder_path):  # Assuming subfolders for each class
        class_folder = os.path.join(folder_path, label)
        if not os.path.isdir(class_folder):
            continue
        for img_file in os.listdir(class_folder):
            img_path = os.path.join(class_folder, img_file)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, (128, 128))  # Resize to 128x128
                images.append(img)
                labels.append(label)
    return np.array(images), np.array(labels)

# Update folder path to your dataset
dataset_path = "data"
images, labels = load_images_from_folder(dataset_path)

# 2. Extract Features
def extract_features(images):
    features = []
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # Convert to grayscale
        hog = cv2.HOGDescriptor()  # HOG feature extractor
        h = hog.compute(gray)
        features.append(h.flatten())  # Flatten the feature vector
    return np.array(features)

features = extract_features(images)

# 3. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)

# 4. Train Naïve Bayes Classifier
classifier = GaussianNB()
classifier.fit(X_train, y_train)

# 5. Evaluate the Model
y_pred = classifier.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred))

#Confustion Matrix
cm = confusion_matrix(y_test, y_pred)
# Plot confusion matrix as heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=np.unique(labels), yticklabels=np.unique(labels))
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()


accuracy = (y_pred == y_test).mean()

plt.figure(figsize=(6, 4))
plt.bar(['Naïve Bayes'], [accuracy])
plt.ylim(0, 1)
plt.ylabel('Accuracy')
plt.title('Model Accuracy')
plt.show()