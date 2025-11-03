import cv2

input_image_path = 'enhanced_image.jpg'
output_image_path = 'mean_filtered_image.jpg'

noisy_image = cv2.imread(input_image_path, cv2.IMREAD_GRAYSCALE)

if noisy_image is None:
    print(f"Error: Could not find the image at '{input_image_path}'")
    exit()

kernel_size = (5, 5) 

mean_filtered_image = cv2.blur(noisy_image, kernel_size)

cv2.imwrite(output_image_path, mean_filtered_image)
print(f"Successfully applied mean filter and saved image to: {output_image_path}")

cv2.imshow('Before: Gaussian Noise', noisy_image)
cv2.imshow('After: Mean Filter', mean_filtered_image)

print("Press any key to close the windows.")
cv2.waitKey(0)
cv2.destroyAllWindows()