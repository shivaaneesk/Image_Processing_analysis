import cv2

input_image_path = 'resized_image.jpg'
output_image_path = 'enhanced_image.jpg'

resized_image = cv2.imread(input_image_path, cv2.IMREAD_GRAYSCALE)

if resized_image is None:
    print(f"Error: Could not find the image at '{input_image_path}'")
    exit()

enhanced_image = cv2.equalizeHist(resized_image)

cv2.imwrite(output_image_path, enhanced_image)
print(f"Successfully enhanced and saved image to: {output_image_path}")

cv2.imshow('Before: Resized Image', resized_image)
cv2.imshow('After: Histogram Equalization', enhanced_image)

print("Press any key to close the windows.")
cv2.waitKey(0)
cv2.destroyAllWindows()