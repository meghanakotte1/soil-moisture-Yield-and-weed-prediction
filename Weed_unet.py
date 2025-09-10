import cv2
import numpy as np
import os
import xml.etree.ElementTree as ET
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Step 1: Parse XML Annotations
def parse_xml(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    boxes = []
    labels = []
    for obj in root.iter('object'):
        label = obj.find('name').text  # Weed or crop class
        bndbox = obj.find('bndbox')
        xmin = int(bndbox.find('xmin').text)
        ymin = int(bndbox.find('ymin').text)
        xmax = int(bndbox.find('xmax').text)
        ymax = int(bndbox.find('xmax').text)
        boxes.append((xmin, ymin, xmax, ymax))
        labels.append(label)
    return boxes, labels

# Step 2: Create Binary Mask for Segmentation
def create_mask(image_shape, boxes, labels, target_label='weed'):
    mask = np.zeros(image_shape[:2], dtype=np.float32)
    for box, label in zip(boxes, labels):
        if label == target_label:
            xmin, ymin, xmax, ymax = box
            mask[ymin:ymax, xmin:xmax] = 1
    return mask

# Step 3: Load Data and Create Masks
def load_data(image_folder, annotation_folder, image_size=(128, 128)):
    images = []
    masks = []
    for image_name in os.listdir(image_folder):
        img_path = os.path.join(image_folder, image_name)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, image_size)
            
            # Ensure XML file exists for each image
            xml_name = image_name.replace('.jpg', '.xml')
            xml_path = os.path.join(annotation_folder, xml_name)
            #print(xml_path)
            #print(xml_name)
            if os.path.exists(xml_path):
                boxes, labels = parse_xml(xml_path)
                mask = create_mask(img.shape, boxes, labels)
                
                images.append(img)
                masks.append(mask)
            #else:
               # print(f"Warning: Missing XML for {image_name}. Skipping this image.")
                
    return np.array(images), np.array(masks)

# Step 4: UNet Model Definition
def unet(input_size=(128, 128, 3)):
    inputs = layers.Input(input_size)
    
    # Encoder (Downsampling path)
    conv1 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
    pool1 = layers.MaxPooling2D((2, 2))(conv1)
    
    conv2 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(pool1)
    pool2 = layers.MaxPooling2D((2, 2))(conv2)
    
    # Decoder (Upsampling path)
    up1 = layers.UpSampling2D(size=(2, 2))(pool2)  # Upsample by a factor of 2
    up1 = layers.UpSampling2D(size=(2, 2))(up1)  # Further upsample to match 128x128
    
    # Concatenate with matching encoder feature map
    concat1 = layers.concatenate([conv1, up1], axis=-1)
    
    conv3 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(concat1)
    output = layers.Conv2D(1, (1, 1), activation='sigmoid')(conv3)
    
    model = models.Model(inputs, output)
    return model

# Step 5: Intersection over Union (IoU) Calculation
def IoU(y_true, y_pred):
    # Flatten the arrays to 1D for comparison
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    
    # Calculate intersection and union
    intersection = np.sum(np.logical_and(y_true, y_pred))
    union = np.sum(np.logical_or(y_true, y_pred))
    
    # Compute IoU, adding a small epsilon to prevent division by zero
    iou = intersection / (union + 1e-6)
    
    return iou

# Step 6: Main Process to Load Data, Train, and Evaluate the Model
# Load dataset
image_folder = 'raw_images'  # Folder containing raw images
annotation_folder = 'annotations'  # Folder containing XML annotations
X, y = load_data(image_folder, annotation_folder, image_size=(128, 128))

# Normalize images
X = X / 255.0
y = y.astype(np.float32)

# Train-test split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Create UNet model
model = unet(input_size=(128, 128, 3))

# Compile the model
model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(X_train, y_train, epochs=5, batch_size=8, validation_data=(X_val, y_val))

# Step 7: Evaluate the Model
y_pred = model.predict(X_val)

# Convert predictions to binary masks
y_pred_bin = (y_pred > 0.5).astype(np.float32)  # Apply threshold for binary mask

# Calculate IoU score
iou_score = IoU(y_val, y_pred_bin)
print(f"IoU Score: {iou_score}")

for i in range(50):
    # Original Image
    plt.subplot(1, 3, 1)
    plt.imshow(X_val[i])
    plt.title("Original Image")
    plt.axis("off")

    # Overlay Ground Truth in Red
    plt.subplot(1, 3, 2)
    overlay = X_val[i].copy()
    if overlay.max() <= 1.0:  # Normalize for plotting
        overlay *= 255.0
    overlay = overlay.astype(np.uint8)
    overlay[y_val[i] > 0, :] = [255, 0, 0]  # Red color for ground truth
    plt.imshow(overlay)
    plt.title("Ground Truth Mask Overlay")
    plt.axis("off")

    # Overlay Predicted Mask in Green
    plt.subplot(1, 3, 3)
    overlay_pred = X_val[i].copy()
    if overlay_pred.max() <= 1.0:  # Normalize for plotting
        overlay_pred *= 255.0
    overlay_pred = overlay_pred.astype(np.uint8)
    overlay_pred[y_pred_bin[i, ..., 0] > 0, :] = [0, 255, 0]  # Green color for predictions
    plt.imshow(overlay_pred)
    plt.title("Predicted Mask Overlay")
    plt.axis("off")

    plt.tight_layout()
    plt.show()



