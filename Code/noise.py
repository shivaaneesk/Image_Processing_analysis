import cv2
import numpy as np
from skimage.util import random_noise

input_image_path = 'Image.jpeg' 

gaussian_output_path = 'noisy_gaussian_color.jpg'
salt_pepper_output_path = 'noisy_salt_pepper_color.jpg'

original_image = cv2.imread(input_image_path)

if original_image is None:
    print(f"Error: Could not open or find the image at '{input_image_path}'")
    exit()
gaussian_noisy = random_noise(original_image, mode='gaussian', var=0.02)
gaussian_noisy_image = np.array(255 * gaussian_noisy, dtype='uint8')

sp_noisy = random_noise(original_image, mode='s&p', amount=0.05)
sp_noisy_image = np.array(255 * sp_noisy, dtype='uint8')

cv2.imwrite(gaussian_output_path, gaussian_noisy_image)
cv2.imwrite(salt_pepper_output_path, sp_noisy_image)

print(f"Successfully saved Gaussian color noisy image to: {gaussian_output_path}")
print(f"Successfully saved Salt-and-Pepper color noisy image to: {salt_pepper_output_path}")

cv2.imshow('Original Color', original_image)
cv2.imshow('Gaussian Noise on Color', gaussian_noisy_image)
cv2.imshow('Salt-and-Pepper Noise on Color', sp_noisy_image)

print("\nPress any key to close the image windows.")
cv2.waitKey(0)

cv2.destroyAllWindows()