import cv2
import numpy as np
from matplotlib import pyplot as plt

# --- 1. Load Images ---
color_image_path = 'Image.jpeg' 
original_color = cv2.imread(color_image_path)

canny_image_path = 'edge_detected_image.jpg'
canny_image = cv2.imread(canny_image_path, cv2.IMREAD_GRAYSCALE)

if original_color is None or canny_image is None:
    print("Error: Could not load one or both images.")
    exit()

# --- 2. Resize Color Image and Create Outputs ---
target_size = (512, 512)
original_color_resized = cv2.resize(original_color, target_size)
output_visualization_image = original_color_resized.copy() 

results_page = np.full((800, 512, 3), 255, dtype=np.uint8) 
cv2.putText(results_page, "Feature Extraction Results (Top 5 Objects):", (10, 30), 
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

# --- 3. Find, Filter, and Sort Contours ---
contours, _ = cv2.findContours(canny_image, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

min_area_threshold = 300 
all_relevant_contours = [c for c in contours if cv2.contourArea(c) > min_area_threshold]
all_relevant_contours.sort(key=cv2.contourArea, reverse=True)
top_5_contours = all_relevant_contours[:5]

print(f"Found {len(all_relevant_contours)} relevant objects. Analyzing the 5 largest.")

# --- 4. Draw ALL Contours ---
cv2.drawContours(output_visualization_image, all_relevant_contours, -1, (0, 255, 0), 1) 

y_position_for_text = 60 

# --- 5. Loop and Analyze TOP 5 ---
for i, contour in enumerate(top_5_contours):
    object_number = i + 1
    
    # Get Features
    area = cv2.contourArea(contour)
    M = cv2.moments(contour)
    if M["m00"] != 0:
        cX = int(M["m10"] / M["m00"])
        cY = int(M["m01"] / M["m00"])
    else:
        cX, cY = 0, 0
            
    # Highlight and Label
    cv2.circle(output_visualization_image, (cX, cY), 5, (0, 0, 255), -1) 
    cv2.putText(output_visualization_image, str(object_number), (cX - 15, cY + 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Write data on "Results" page
    info_text = f"Obj {object_number}: Area={area:.0f}, Centroid=({cX},{cY})"
    cv2.putText(results_page, info_text, (10, y_position_for_text), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    y_position_for_text += 25 

    # Calculate Color Histogram
    mask = np.zeros_like(original_color_resized[:,:,0])
    cv2.drawContours(mask, [contour], -1, (255), thickness=cv2.FILLED)
    
    color = ('b', 'g', 'r')
    plt.figure()
    plt.title(f"Object {object_number} - Color Histogram (Area: {area:.0f})")
    
    for j, col in enumerate(color):
        hist = cv2.calcHist([original_color_resized], [j], mask, [256], [0, 256])
        plt.plot(hist, color=col)
        plt.xlim([0, 256])
        
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Number of Pixels")
    
    # --- NEW: Save the histogram plot ---
    histogram_filename = f"histogram_object_{object_number}.png"
    plt.savefig(histogram_filename)
    print(f"Saved histogram to: {histogram_filename}")
    
    plt.show(block=False)

# --- 6. Save the 2 main output images ---
cv2.imwrite("object_visualization.jpg", output_visualization_image)
cv2.imwrite("feature_results_page.jpg", results_page)
print("Saved visualization and results page.")

# --- 7. Display Final Images ---
cv2.imshow("All Objects Outlined (Top 5 Labeled)", output_visualization_image) 
cv2.imshow("Results Page (Top 5)", results_page) 

print("\nPress 'q' in a plot window to close all windows and exit.")
plt.show() 
cv2.waitKey(0)
cv2.destroyAllWindows()