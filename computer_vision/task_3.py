# Task 3: Background Subtraction and Replacement with White Background
import cv2
import numpy as np

def replace_background_with_white(image_path, output_path):
    # Read the image
    image = cv2.imread(image_path)
    if image is None:
        print("Error: Failed to load the image.")
        return
    
    # Convert the image to grayscale for thresholding
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply GaussianBlur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Use Otsu's thresholding to create a binary mask
    _, binary_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Invert the mask to treat the object as the foreground
    inverted_mask = cv2.bitwise_not(binary_mask)

    # Create a white background
    white_background = np.ones_like(image, dtype=np.uint8) * 255  # White image

    # Combine the original image and white background using the mask
    result_image = np.where(inverted_mask[:, :, None] == 255, image, white_background)

    # Save the output image
    cv2.imwrite(output_path, result_image)
    print(f"Output saved to {output_path}")

    # Display the result
    cv2.imshow('Background Replaced', result_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Example Usage
input_image_path = r'C:\Users\Ulugbek\Desktop\U2110192 MC Assignment 2\task_3_source.png'
output_image_path = r'C:\Users\Ulugbek\Desktop\U2110192 MC Assignment 2\task_3_result.png'

replace_background_with_white(input_image_path, output_image_path)
