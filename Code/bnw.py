import cv2

# --- 1. Define your settings ---

# ==> IMPORTANT: Change this to your image file's name.
input_image_path = 'Image.jpeg'
output_image_path = 'processed_image.jpg'

# ==> IMPORTANT: Replace (512, 512) with the size you want.
# This should be in (width, height) format.
target_size = (512, 512) 

# --- 2. Read the color image ---
color_image = cv2.imread(input_image_path)

if color_image is None:
    print(f"Error: Could not find the image at '{input_image_path}'")
    exit()

# --- 3. Convert to grayscale ---
gray_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)

# --- 4. Resize the grayscale image ---
resized_image = cv2.resize(gray_image, target_size)

# --- 5. Save and display the result ---
cv2.imwrite(output_image_path, resized_image)
print(f"Successfully processed and saved image to: {output_image_path}")

cv2.imshow('Final Processed Image', resized_image)
print("Press any key to close the window.")
cv2.waitKey(0)
cv2.destroyAllWindows()