import cv2
from skimage.metrics import structural_similarity as ssim

original_image_path = 'grayscale_image.jpg' 
mean_filtered_path = 'mean_filtered_image.jpg'
gaussian_filtered_path = 'gaussian_filtered_image.jpg'

original_image = cv2.imread(original_image_path, cv2.IMREAD_GRAYSCALE)
mean_filtered_image = cv2.imread(mean_filtered_path, cv2.IMREAD_GRAYSCALE)
gaussian_filtered_image = cv2.imread(gaussian_filtered_path, cv2.IMREAD_GRAYSCALE)

if original_image is None or mean_filtered_image is None or gaussian_filtered_image is None:
    print("Error: Could not load one or more images. Make sure all three files are present.")
    exit()

ssim_mean = ssim(original_image, mean_filtered_image, data_range=255)
ssim_gaussian = ssim(original_image, gaussian_filtered_image, data_range=255)

print("-" * 35)
print("      SSIM Comparison Results")
print("-" * 35)
print(f"Mean Filter Result:")
print(f"  -> SSIM: {ssim_mean:.4f}")
print("-" * 35)
print(f"Gaussian Filter Result:")
print(f"  -> SSIM: {ssim_gaussian:.4f}")
print("-" * 35)