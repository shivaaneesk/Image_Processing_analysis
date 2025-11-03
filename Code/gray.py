import cv2
input_image_path = 'noisy_gaussian_color.jpg'
output_image_path = 'grayscale_image.jpg'

color_image = cv2.imread(input_image_path)

if color_image is None:
    print(f"Error: Could not find the image at '{input_image_path}'")
    exit()

gray_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)

cv2.imwrite(output_image_path, gray_image)
print(f"Successfully converted and saved image to: {output_image_path}")

cv2.imshow('Original Color Image', color_image)
cv2.imshow('Grayscale Image', gray_image)

print("Press any key to close the windows.")
cv2.waitKey(0)
cv2.destroyAllWindows()