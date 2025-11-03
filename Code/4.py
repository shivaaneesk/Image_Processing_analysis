import cv2
input_image_path = 'gaussian_filtered_image.jpg' 
output_image_path = 'thresholded_image.jpg'

image = cv2.imread(input_image_path, cv2.IMREAD_GRAYSCALE)

if image is None:
    print(f"Error: Could not find the image at '{input_image_path}'")
    exit()
threshold_value, thresholded_image = cv2.threshold(
    image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

print(f"Otsu's method determined the best threshold to be: {threshold_value}")

cv2.imwrite(output_image_path, thresholded_image)
print(f"Successfully saved thresholded image to: {output_image_path}")

cv2.imshow('Before: Gaussian Filtered', image)
cv2.imshow('After: Otsu\'s Thresholding', thresholded_image)

print("Press any key to close the windows.")
cv2.waitKey(0)
cv2.destroyAllWindows()