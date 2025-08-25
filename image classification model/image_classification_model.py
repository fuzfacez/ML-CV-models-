import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import os

# Set encoding to ensure compatibility across different environments
os.environ['PYTHONIOENCODING'] = 'UTF-8'

# Define the directory path where the dataset is stored
PROJECT_DATA_DIR = 'C:/Users/ulugb/Desktop/AI project/Original Image'

# Function to prepare data loaders for training and validation
def generate_data_loaders(directory, image_dimensions=(150, 150), batch_volume=32, validation_ratio=0.2):
    """
    Creates data generators for training and validation using Keras' ImageDataGenerator.

    Args:
        directory (str): Path to the dataset directory.
        image_dimensions (tuple): Target image size (width, height).
        batch_volume (int): Number of images per batch.
        validation_ratio (float): Proportion of data to use for validation.

    Returns:
        tuple: Training and validation data generators.
    """
    # Initialize an image data generator with rescaling and validation split
    image_generator = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=validation_ratio)

    # Create a data generator for the training subset
    training_loader = image_generator.flow_from_directory(
        directory,
        target_size=image_dimensions,
        batch_size=batch_volume,
        class_mode='categorical',
        subset='training',
    )

    # Create a data generator for the validation subset
    validation_loader = image_generator.flow_from_directory(
        directory,
        target_size=image_dimensions,
        batch_size=batch_volume,
        class_mode='categorical',
        subset='validation',
    )

    return training_loader, validation_loader

# Function to build the CNN model
def create_neural_network(input_dimensions, total_classes):
    """
    Constructs a Convolutional Neural Network (CNN) for image classification.

    Args:
        input_dimensions (tuple): Shape of input images (height, width, channels).
        total_classes (int): Number of output classes.

    Returns:
        tf.keras.Sequential: Compiled CNN model.
    """
    # Sequentially stack layers to create the CNN
    neural_net = tf.keras.Sequential([
        # First convolutional layer with 32 filters and ReLU activation
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_dimensions),
        tf.keras.layers.MaxPooling2D(2, 2),  # Pooling layer to reduce spatial dimensions

        # Second convolutional layer with 64 filters
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),  # Pooling layer again for dimensionality reduction

        tf.keras.layers.Flatten(),  # Flatten the feature maps into a single vector

        # Dense layer for learning more abstract features
        tf.keras.layers.Dense(128, activation='relu'),

        # Output layer for classification with softmax activation
        tf.keras.layers.Dense(total_classes, activation='softmax'),
    ])

    return neural_net

# Function to visualize training and validation performance
def display_training_results(train_history):
    """
    Plots training and validation accuracy and loss for each epoch.

    Args:
        train_history: History object returned by the model's fit method.
    """
    plt.figure(figsize=(14, 5))

    # Plot training and validation accuracy
    plt.subplot(1, 2, 1)
    plt.plot(train_history.history['accuracy'], label='Train Accuracy')
    plt.plot(train_history.history['val_accuracy'], label='Validation Accuracy')
    plt.legend()
    plt.title('Model Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')

    # Plot training and validation loss
    plt.subplot(1, 2, 2)
    plt.plot(train_history.history['loss'], label='Train Loss')
    plt.plot(train_history.history['val_loss'], label='Validation Loss')
    plt.legend()
    plt.title('Model Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')

    # Display the plots
    plt.tight_layout()
    plt.show()

# Function to generate and display a confusion matrix
def render_confusion_matrix(actual_labels, predicted_labels, label_names):
    """
    Generates and visualizes the confusion matrix.

    Args:
        actual_labels (array-like): True labels of the validation dataset.
        predicted_labels (array-like): Predicted labels from the model.
        label_names (list): List of class names corresponding to labels.
    """
    # Compute the confusion matrix
    confusion_mat = confusion_matrix(actual_labels, predicted_labels)

    # Use ConfusionMatrixDisplay for visualization
    matrix_display = ConfusionMatrixDisplay(confusion_matrix=confusion_mat, display_labels=label_names)
    matrix_display.plot(cmap='Blues')  # Use a blue color map for better visuals
    plt.title('Confusion Matrix')
    plt.show()


# Main execution flow
if __name__ == '__main__':
    # Step 1: Prepare data for training and validation
    train_loader, val_loader = generate_data_loaders(PROJECT_DATA_DIR)

    # Step 2: Build the CNN model
    cnn_model = create_neural_network(input_dimensions=(150, 150, 3), total_classes=len(train_loader.class_indices))
    cnn_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # Step 3: Train the model with the data loaders
    training_history = cnn_model.fit(train_loader, epochs=10, validation_data=val_loader)

    # Step 4: Visualize training performance
    display_training_results(training_history)

    # Step 5: Make predictions and generate a confusion matrix
    predicted_classes = np.argmax(cnn_model.predict(val_loader), axis=1)
    render_confusion_matrix(val_loader.classes, predicted_classes, list(val_loader.class_indices.keys()))
