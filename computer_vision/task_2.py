# Project: Image Clustering with K-means U2110192 
import cv2
import numpy as np

# Load the image from the specified file path
input_path = r'task_2_source.png'  
input_image = cv2.imread(input_path)

# Check if the image was loaded successfully
if input_image is None:
    print("Failed to load the image. Please check the file path.")
    exit()

# Convert the image to RGB format
rgb_image = cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)

# Flatten the image data and convert it to float32
pixel_values = rgb_image.reshape((-1, 3))
pixel_values = np.float32(pixel_values)

# Define the criteria for K-means and the number of clusters
stopping_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1)
num_clusters = 5  # Number of clusters (adjusted)

# Apply K-means clustering to segment the image
_, cluster_labels, cluster_centers = cv2.kmeans(
    pixel_values, 
    num_clusters, 
    None, 
    stopping_criteria, 
    10, 
    cv2.KMEANS_RANDOM_CENTERS
)

# Map the cluster centers back to their original 8-bit values
cluster_centers = np.uint8(cluster_centers)
segmented_pixels = cluster_centers[cluster_labels.flatten()]

# Reshape the clustered data to match the original image dimensions
segmented_result = segmented_pixels.reshape(rgb_image.shape)

# Add a white background by combining with the segmented image
white_background = np.full(segmented_result.shape, 255, dtype=np.uint8)  # Create a white canvas
final_output = np.where(segmented_result > 0, segmented_result, white_background)

# Save and display the final result
output_path = r'task_2_screenshot.png'
cv2.imwrite(output_path, cv2.cvtColor(final_output, cv2.COLOR_RGB2BGR))
cv2.imshow('Final Output', cv2.cvtColor(final_output, cv2.COLOR_RGB2BGR))
cv2.waitKey(0)
cv2.destroyAllWindows()
