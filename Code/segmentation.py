import cv2

input_image_path = 'gaussian_filtered_image.jpg' 
output_image_path = 'edge_detected_image.jpg'

image = cv2.imread(input_image_path, cv2.IMREAD_GRAYSCALE)

if image is None:
    print(f"Error: Could not find the image at '{input_image_path}'")
    exit()

maxVal = 200

edges = cv2.Canny(image, minVal, maxVal)

cv2.imwrite(output_image_path, edges)
print(f"Successfully detected edges and saved image to: {output_image_path}")

cv2.imshow('Before: Gaussian Filtered', image)
cv2.imshow('After: Canny Edges', edges)

print("Press any key to close the windows.")
cv2.waitKey(0)
cv2.destroyAllWindows()