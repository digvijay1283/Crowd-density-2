import torch
import torch.nn as nn
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import random
import os
from PIL import Image
import torchvision.transforms as transforms

class AccuratePeopleCounter:
    """Accurate people counter using multiple detection methods"""
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        print(f"Using device: {self.device}")
        
        # Detection parameters
        self.confidence_threshold = 0.4
        self.nms_threshold = 0.3
        
        # Load Haar cascades for different views
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')
        
    def detect_faces_haar(self, image):
        """Detect faces using Haar cascades"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect frontal faces
        frontal_faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=3,
            minSize=(20, 20),
            maxSize=(300, 300)
        )
        
        # Detect profile faces
        profile_faces = self.profile_cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=3,
            minSize=(20, 20),
            maxSize=(300, 300)
        )
        
        detections = []
        
        # Process frontal faces
        for (x, y, w, h) in frontal_faces:
            detections.append({
                'bbox': [x, y, w, h],
                'confidence': 0.85,
                'type': 'frontal',
                'center': [x + w//2, y + h//2]
            })
        
        # Process profile faces
        for (x, y, w, h) in profile_faces:
            detections.append({
                'bbox': [x, y, w, h],
                'confidence': 0.75,
                'type': 'profile',
                'center': [x + w//2, y + h//2]
            })
        
        return detections
    
    def detect_heads_contour(self, image):
        """Enhanced contour-based head detection"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply multiple preprocessing techniques
        # 1. Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # 2. Apply CLAHE for better contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(blurred)
        
        # 3. Edge detection
        edges = cv2.Canny(enhanced, 50, 150)
        
        # 4. Morphological operations to close gaps
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        
        for contour in contours:
            # Calculate contour properties
            area = cv2.contourArea(contour)
            
            # Filter by area (adjust based on expected head sizes)
            if 300 < area < 8000:
                # Get bounding box
                x, y, w, h = cv2.boundingRect(contour)
                
                # Calculate aspect ratio
                aspect_ratio = w / h
                
                # Filter by aspect ratio (heads should be roughly circular/oval)
                if 0.7 < aspect_ratio < 1.3:
                    # Calculate circularity
                    perimeter = cv2.arcLength(contour, True)
                    if perimeter > 0:
                        circularity = 4 * np.pi * area / (perimeter * perimeter)
                        
                        # Filter by circularity (heads should be somewhat circular)
                        if circularity > 0.3:
                            # Calculate confidence based on multiple factors
                            size_score = min(1.0, area / 4000)  # Normalize by expected area
                            aspect_score = 1.0 - abs(aspect_ratio - 1.0)  # Prefer square-ish
                            circularity_score = circularity
                            
                            confidence = (size_score + aspect_score + circularity_score) / 3
                            
                            detections.append({
                                'bbox': [x, y, w, h],
                                'confidence': confidence,
                                'type': 'contour',
                                'center': [x + w//2, y + h//2],
                                'area': area,
                                'circularity': circularity
                            })
        
        # Sort by confidence
        detections.sort(key=lambda x: x['confidence'], reverse=True)
        
        return detections
    
    def detect_heads_hog(self, image):
        """HOG (Histogram of Oriented Gradients) based people detection"""
        # Initialize HOG descriptor with default people detector
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        
        # Detect people (full bodies)
        boxes, weights = hog.detectMultiScale(
            image,
            winStride=(4, 4),
            padding=(8, 8),
            scale=1.05,
            finalThreshold=2
        )
        
        detections = []
        
        for i, (x, y, w, h) in enumerate(boxes):
            # Estimate head position (top 1/4 of detected person)
            head_h = h // 4
            head_w = w // 2
            head_x = x + (w - head_w) // 2
            head_y = y
            
            confidence = float(weights[i]) if i < len(weights) else 0.5
            
            detections.append({
                'bbox': [head_x, head_y, head_w, head_h],
                'confidence': min(1.0, confidence),
                'type': 'hog',
                'center': [head_x + head_w//2, head_y + head_h//2],
                'full_body': [x, y, w, h]
            })
        
        return detections
    
    def apply_nms(self, detections, iou_threshold=0.3):
        """Apply Non-Maximum Suppression"""
        if len(detections) == 0:
            return []
        
        # Sort by confidence
        detections.sort(key=lambda x: x['confidence'], reverse=True)
        
        kept = []
        
        for detection in detections:
            overlap_found = False
            x1, y1, w1, h1 = detection['bbox']
            
            for kept_detection in kept:
                x2, y2, w2, h2 = kept_detection['bbox']
                
                # Calculate IoU
                xi1 = max(x1, x2)
                yi1 = max(y1, y2)
                xi2 = min(x1 + w1, x2 + w2)
                yi2 = min(y1 + h1, y2 + h2)
                
                if xi2 > xi1 and yi2 > yi1:
                    inter_area = (xi2 - xi1) * (yi2 - yi1)
                    box1_area = w1 * h1
                    box2_area = w2 * h2
                    union_area = box1_area + box2_area - inter_area
                    
                    iou = inter_area / union_area if union_area > 0 else 0
                    
                    if iou > iou_threshold:
                        overlap_found = True
                        break
            
            if not overlap_found:
                kept.append(detection)
        
        return kept
    
    def count_people_accurate(self, image_path, methods=['haar', 'contour']):
        """Count people using multiple methods and ensemble"""
        print(f"Counting people in: {image_path}")
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Could not load image: {image_path}")
            return None
        
        all_detections = []
        
        # Apply different detection methods
        if 'haar' in methods:
            haar_detections = self.detect_faces_haar(image)
            all_detections.extend(haar_detections)
            print(f"Haar cascade detected: {len(haar_detections)} faces")
        
        if 'contour' in methods:
            contour_detections = self.detect_heads_contour(image)
            all_detections.extend(contour_detections)
            print(f"Contour method detected: {len(contour_detections)} heads")
        
        if 'hog' in methods:
            hog_detections = self.detect_heads_hog(image)
            all_detections.extend(hog_detections)
            print(f"HOG method detected: {len(hog_detections)} people")
        
        # Filter by confidence
        filtered_detections = [d for d in all_detections if d['confidence'] > self.confidence_threshold]
        
        # Apply Non-Maximum Suppression
        final_detections = self.apply_nms(filtered_detections, self.nms_threshold)
        
        people_count = len(final_detections)
        
        print(f"Total detections before NMS: {len(filtered_detections)}")
        print(f"Final count after NMS: {people_count}")
        
        return {
            'count': people_count,
            'detections': final_detections,
            'image': image,
            'methods': methods,
            'raw_detections': len(all_detections),
            'filtered_detections': len(filtered_detections)
        }
    
    def visualize_accurate_detection(self, result, save_path=None):
        """Visualize accurate detection results"""
        if result is None:
            return None
        
        image = result['image'].copy()
        detections = result['detections']
        count = result['count']
        
        # Color coding for different detection types
        colors = {
            'frontal': (0, 255, 0),    # Green
            'profile': (0, 255, 255),  # Yellow
            'contour': (255, 0, 0),    # Blue
            'hog': (255, 0, 255)       # Magenta
        }
        
        # Draw detections
        for i, detection in enumerate(detections):
            x, y, w, h = detection['bbox']
            confidence = detection['confidence']
            det_type = detection.get('type', 'unknown')
            
            color = colors.get(det_type, (128, 128, 128))
            
            # Draw bounding box
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
            
            # Draw confidence and type
            label = f"{det_type}: {confidence:.2f}"
            cv2.putText(image, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            # Draw center point
            center = detection['center']
            cv2.circle(image, tuple(center), 3, (255, 255, 255), -1)
            cv2.circle(image, tuple(center), 2, color, -1)
            
            # Number the detection
            cv2.putText(image, str(i+1), (center[0]-5, center[1]+5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Add summary text
        y_offset = 30
        cv2.putText(image, f"People Count: {count}", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
        cv2.putText(image, f"People Count: {count}", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 1)
        
        y_offset += 30
        cv2.putText(image, f"Raw detections: {result['raw_detections']}", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(image, f"Raw detections: {result['raw_detections']}", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        
        y_offset += 25
        cv2.putText(image, f"After filtering: {result['filtered_detections']}", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(image, f"After filtering: {result['filtered_detections']}", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        
        # Convert BGR to RGB for matplotlib
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Create figure
        plt.figure(figsize=(15, 10))
        plt.imshow(image_rgb)
        plt.title(f'Accurate People Detection - {count} People Found')
        plt.axis('off')
        
        # Add legend
        legend_elements = []
        for det_type, color in colors.items():
            if any(d.get('type') == det_type for d in detections):
                # Convert BGR to RGB for legend
                rgb_color = (color[2]/255, color[1]/255, color[0]/255)
                legend_elements.append(plt.Rectangle((0,0),1,1, facecolor=rgb_color, label=det_type.capitalize()))
        
        if legend_elements:
            plt.legend(handles=legend_elements, loc='upper right')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Accurate detection saved to: {save_path}")
        
        plt.close()  # Close instead of show to avoid blocking
        print("Visualization completed!")
        
        return image_rgb

def test_accurate_counting():
    """Test accurate people counting on a random frame"""
    frames_dir = "frames"
    
    # Get all frame files
    frame_files = [f for f in os.listdir(frames_dir) if f.endswith('.jpg')]
    
    if not frame_files:
        print("No frame files found in 'frames' directory!")
        return
    
    # Select random frame
    random_frame = random.choice(frame_files)
    image_path = os.path.join(frames_dir, random_frame)
    
    print(f"Testing accurate counting on: {random_frame}")
    print("=" * 50)
    
    # Initialize counter
    counter = AccuratePeopleCounter()
    
    # Count using all methods
    result = counter.count_people_accurate(image_path, methods=['haar', 'contour'])
    
    if result:
        print(f"\n--- FINAL RESULTS ---")
        print(f"Accurate people count: {result['count']}")
        print(f"Detection breakdown:")
        
        # Count by type
        type_counts = {}
        for detection in result['detections']:
            det_type = detection.get('type', 'unknown')
            type_counts[det_type] = type_counts.get(det_type, 0) + 1
        
        for det_type, count in type_counts.items():
            print(f"  {det_type.capitalize()}: {count}")
        
        # Visualize
        counter.visualize_accurate_detection(result, save_path=f"accurate_count_{random_frame}.png")
        
        # Show confidence statistics
        confidences = [d['confidence'] for d in result['detections']]
        if confidences:
            print(f"\nConfidence statistics:")
            print(f"  Average: {np.mean(confidences):.3f}")
            print(f"  Min: {np.min(confidences):.3f}")
            print(f"  Max: {np.max(confidences):.3f}")
    
    return result

if __name__ == "__main__":
    print("Accurate People Counter with Head Detection")
    print("=" * 48)
    
    # Run test
    test_accurate_counting()
    
    print("\n🎯 Accurate counting completed!")
    print("📁 Check the generated PNG file for detailed results")
    print("🔧 Adjust confidence_threshold and nms_threshold for fine-tuning")
