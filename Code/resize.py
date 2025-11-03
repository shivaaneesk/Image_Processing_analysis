import cv2

input_image_path = 'grayscale_image.jpg'
output_image_path = 'resized_image.jpg'

gray_image = cv2.imread(input_image_path, cv2.IMREAD_GRAYSCALE)

if gray_image is None:
    print(f"Error: Could not find the image at '{input_image_path}'")
    exit()

target_size = (512, 512) 

resized_image = cv2.resize(gray_image, target_size)

cv2.imwrite(output_image_path, resized_image)
print(f"Successfully resized and saved image to: {output_image_path}")

cv2.imshow('Original Greyscale Image', gray_image)
cv2.imshow('Resized Image (512x512)', resized_image)

print("Press any key to close the windows.")
cv2.waitKey(0)
cv2.destroyAllWindows()