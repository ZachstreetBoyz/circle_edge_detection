import cv2
import numpy as np
import argparse
import os

def detect_single_circle_edges(image_path, output_path=None, show_debug=False):
    """
    Detects inner and outer edges of a single light circle on dark background
    and highlights them in red.
    
    Args:
        image_path: Path to input image
        output_path: Path to save output image (optional)
        show_debug: Show intermediate processing steps
    
    Returns:
        Processed image with edges highlighted in red
    """
    
    # Read the image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    print(f"Processing image: {image_path}")
    print(f"Image dimensions: {img.shape}")
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Create a mask to ignore the grey border (more aggressive border removal)
    h, w = gray.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    
    # Remove outer 10% of image on each side to ignore grey border
    border_h = int(h * 0.1)
    border_w = int(w * 0.1)
    mask[border_h:h-border_h, border_w:w-border_w] = 255
    
    # Apply mask
    masked_gray = cv2.bitwise_and(gray, gray, mask=mask)
    
    if show_debug:
        cv2.imshow('Masked Image', masked_gray)
        cv2.waitKey(0)
    
    # Apply stronger Gaussian blur to reduce noise and eliminate fine details
    blurred = cv2.GaussianBlur(masked_gray, (9, 9), 2)  # Increased kernel size and added sigma
    
    # Create result image
    result = img.copy()
    
    # Method 1: Threshold-based approach to find circle regions
    # Find the mean intensity of non-zero pixels
    non_zero_pixels = masked_gray[masked_gray > 0]
    if len(non_zero_pixels) > 0:
        mean_intensity = np.mean(non_zero_pixels)
        print(f"Mean intensity: {mean_intensity}")
        
        # Create binary threshold with much higher contrast requirement
        _, binary = cv2.threshold(blurred, mean_intensity * 0.9, 255, cv2.THRESH_BINARY)  # Very high threshold
        
        if show_debug:
            cv2.imshow('Binary Threshold', binary)
            cv2.waitKey(0)
        
        # Find contours on binary image
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Find the largest contour (should be the outer edge of circle)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            print(f"Largest contour area: {area}")
            
            if area > 2000:  # Only process very large contours
                # Draw outer edge only if it's significantly large and circular
                perimeter = cv2.arcLength(largest_contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                    if circularity > 0.5:  # Very circular
                        cv2.drawContours(result, [largest_contour], -1, (0, 0, 255), 3)
                
                # Look for inner edges with multiple threshold levels
                # Try different threshold levels to catch inner rings
                thresholds = [mean_intensity * 1.1, mean_intensity * 1.3, mean_intensity * 1.5]
                
                for i, threshold in enumerate(thresholds):
                    _, binary_inner = cv2.threshold(blurred, threshold, 255, cv2.THRESH_BINARY)
                    
                    # Use different erosion levels for different thresholds
                    kernel = np.ones((3 + i*2, 3 + i*2), np.uint8)  # Increasing kernel size
                    eroded = cv2.erode(binary_inner, kernel, iterations=1 + i)
                    
                    # Find inner contours
                    inner_contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    
                    if show_debug:
                        cv2.imshow(f'Inner Binary {i+1}', binary_inner)
                        cv2.imshow(f'Eroded {i+1}', eroded)
                    
                    # Draw significant inner contours
                    for contour in inner_contours:
                        inner_area = cv2.contourArea(contour)
                        inner_perimeter = cv2.arcLength(contour, True)
                        
                        # More lenient requirements for inner edges
                        if inner_area > 200 and inner_perimeter > 20:  # Much lower thresholds
                            if inner_perimeter > 0:
                                inner_circularity = 4 * np.pi * inner_area / (inner_perimeter * inner_perimeter)
                                if inner_circularity > 0.3:  # More lenient circularity
                                    cv2.drawContours(result, [contour], -1, (0, 0, 255), 2)
                                    print(f"Inner contour (thresh {i+1}): Area={inner_area}, Circularity={inner_circularity:.3f}")
                
                if show_debug:
                    cv2.waitKey(0)
    
    # Method 2: Multi-scale edge detection to catch all high-contrast edges
    # Use multiple threshold combinations to catch different edge strengths
    edges_low = cv2.Canny(blurred, 50, 150, apertureSize=3)    # Lower thresholds for inner edges
    edges_medium = cv2.Canny(blurred, 100, 300, apertureSize=3) # Medium thresholds
    edges_high = cv2.Canny(blurred, 120, 360, apertureSize=3)   # High thresholds for outer edges
    
    # Combine all edge images to capture all high-contrast edges
    combined_edges = cv2.bitwise_or(cv2.bitwise_or(edges_low, edges_medium), edges_high)
    
    # Apply morphological opening to remove thin noise lines but preserve circles
    kernel_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    combined_edges = cv2.morphologyEx(combined_edges, cv2.MORPH_OPEN, kernel_clean)
    
    if show_debug:
        cv2.imshow('Canny Edges Low', edges_low)
        cv2.imshow('Canny Edges Medium', edges_medium)
        cv2.imshow('Canny Edges High', edges_high)
        cv2.imshow('Combined Edges', combined_edges)
        cv2.waitKey(0)
    
    # Find contours from edge detection
    edge_contours, _ = cv2.findContours(combined_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter and draw edge contours with very strict requirements
    valid_contours = []
    for contour in edge_contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        # Very strict filtering - only large, highly circular shapes
        if area > 5000 and perimeter > 200:  # Much higher requirements
            # Calculate circularity
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                
                # Calculate bounding rectangle to check aspect ratio
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = float(w) / h if h > 0 else 0
                
                print(f"Contour - Area: {area}, Perimeter: {perimeter}, Circularity: {circularity:.3f}, Aspect: {aspect_ratio:.3f}")
                
                # Very strict requirements: high circularity, good aspect ratio, large size
                if (circularity > 0.6 and 
                    0.7 < aspect_ratio < 1.3 and  # Nearly square bounding box
                    area > 3000):
                    valid_contours.append((contour, area, circularity))
    
    # Sort by circularity and only keep the most circular contours
    valid_contours.sort(key=lambda x: x[2], reverse=True)  # Sort by circularity
    
    # Draw only the top 2 most circular contours (inner and outer edge)
    for i, (contour, area, circularity) in enumerate(valid_contours[:2]):
        cv2.drawContours(result, [contour], -1, (0, 0, 255), 3)
        print(f"Drawing contour {i+1}: Area={area}, Circularity={circularity:.3f}")
    
    # Method 3: Morphological operations with stricter filtering
    # Create a larger kernel for morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))  # Larger kernel
    
    # Apply closing to fill gaps, but only keep large structures
    closed = cv2.morphologyEx(combined_edges, cv2.MORPH_CLOSE, kernel)
    
    # Find contours after morphological operations
    morph_contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Only keep the largest, most circular contours
    for contour in morph_contours:
        area = cv2.contourArea(contour)
        if area > 8000:  # Much larger threshold
            perimeter = cv2.arcLength(contour, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                if circularity > 0.5:  # High circularity requirement
                    cv2.drawContours(result, [contour], -1, (0, 0, 255), 2)
                    print(f"Morphological contour - Area: {area}, Circularity: {circularity:.3f}")
    
    if show_debug:
        cv2.imshow('Morphological Closed', closed)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    # Save output if path provided
    if output_path:
        cv2.imwrite(output_path, result)
        print(f"Output saved to: {output_path}")
    
    return result

def main():
    parser = argparse.ArgumentParser(description='Detect single circle inner and outer edges')
    parser.add_argument('input', help='Input image path')
    parser.add_argument('-o', '--output', help='Output image path')
    parser.add_argument('-d', '--debug', action='store_true', 
                       help='Show debug images during processing')
    
    args = parser.parse_args()
    
    try:
        result = detect_single_circle_edges(args.input, args.output, args.debug)
        
        # Display result if no output path specified
        if not args.output:
            cv2.imshow('Circle Edge Detection Result', result)
            print("Press any key to close the window...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
    except Exception as e:
        print(f"Error: {e}")

# Simple function for direct use without command line
def process_image_simple(input_path, output_path=None, debug=False):
    """Simple function to process an image directly"""
    return detect_single_circle_edges(input_path, output_path, debug)

if __name__ == "__main__":
    # Uncomment these lines and modify paths for direct usage:
    # input_image = "your_image.jpg"
    # output_image = "output_with_edges.jpg"
    # result = process_image_simple(input_image, output_image, debug=True)
    
    main()

# Usage examples:
# python circle_edge_detector.py input.jpg -o output.jpg
# python circle_edge_detector.py input.jpg -d  # Show debug windows
# python circle_edge_detector.py input.jpg     # Just display result