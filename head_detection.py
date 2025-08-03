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
import json

class HeadDetector:
    """Head detection model using YOLO-style approach for accurate people counting"""
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        print(f"Using device: {self.device}")
        
        # Initialize head detection model (using a simplified CNN for head detection)
        self.model = self._build_head_detection_model()
        self.model.to(self.device)
        self.model.eval()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((416, 416)),  # Standard size for detection
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Head detection parameters
        self.confidence_threshold = 0.3
        self.nms_threshold = 0.4
        self.head_size_range = (15, 100)  # Min and max head size in pixels
    
    def _build_head_detection_model(self):
        """Build a CNN model for head detection"""
        class HeadDetectionCNN(nn.Module):
            def __init__(self):
                super(HeadDetectionCNN, self).__init__()
                
                # Feature extraction backbone
                self.backbone = nn.Sequential(
                    # Block 1
                    nn.Conv2d(3, 32, 3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(32, 32, 3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    
                    # Block 2
                    nn.Conv2d(32, 64, 3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(64, 64, 3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    
                    # Block 3
                    nn.Conv2d(64, 128, 3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(128, 128, 3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    
                    # Block 4
                    nn.Conv2d(128, 256, 3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(256, 256, 3, padding=1),
                    nn.ReLU(inplace=True),
                )
                
                # Detection head - predicts [confidence, x, y, w, h] for each grid cell
                self.detection_head = nn.Conv2d(256, 5, 1)  # 5 = 1 conf + 4 bbox coords
                
            def forward(self, x):
                features = self.backbone(x)
                detections = self.detection_head(features)
                return detections
        
        return HeadDetectionCNN()
    
    def detect_heads_classical(self, image_path):
        """Classical computer vision approach for head detection using Haar cascades"""
        # Load the image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Could not load image: {image_path}")
            return [], image
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Use Haar cascade for face detection (as proxy for heads)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Detect faces/heads
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(20, 20),
            maxSize=(200, 200)
        )
        
        # Convert to our standard format
        detections = []
        for (x, y, w, h) in faces:
            detections.append({
                'bbox': [x, y, w, h],
                'confidence': 0.8,  # Default confidence for Haar cascade
                'center': [x + w//2, y + h//2]
            })
        
        return detections, image
    
    def detect_heads_contour(self, image_path):
        """Contour-based head detection approach"""
        # Load the image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Could not load image: {image_path}")
            return [], image
        
        # Convert to different color spaces for better detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply adaptive thresholding
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY_INV, 11, 2)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        min_area = 200  # Minimum area for a head
        max_area = 5000  # Maximum area for a head
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Filter by area
            if min_area < area < max_area:
                # Get bounding box
                x, y, w, h = cv2.boundingRect(contour)
                
                # Filter by aspect ratio (heads are roughly circular/oval)
                aspect_ratio = w / h
                if 0.6 < aspect_ratio < 1.4:  # Reasonable head proportions
                    # Calculate confidence based on area and aspect ratio
                    confidence = min(1.0, area / max_area * (1 - abs(aspect_ratio - 1)))
                    
                    detections.append({
                        'bbox': [x, y, w, h],
                        'confidence': confidence,
                        'center': [x + w//2, y + h//2],
                        'area': area
                    })
        
        # Sort by confidence
        detections.sort(key=lambda x: x['confidence'], reverse=True)
        
        return detections, image
    
    def detect_heads_template(self, image_path, template_size=(30, 30)):
        """Template matching approach for head detection"""
        # Load the image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Could not load image: {image_path}")
            return [], image
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Create a simple circular template for heads
        template = np.zeros(template_size, dtype=np.uint8)
        center = (template_size[0]//2, template_size[1]//2)
        radius = min(template_size) // 3
        cv2.circle(template, center, radius, 255, -1)
        
        # Apply Gaussian blur to make template softer
        template = cv2.GaussianBlur(template, (5, 5), 0)
        
        # Perform template matching
        result = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
        
        # Find peaks in the result
        threshold = 0.6
        locations = np.where(result >= threshold)
        
        detections = []
        for pt in zip(*locations[::-1]):  # Switch x and y
            x, y = pt
            w, h = template_size
            confidence = result[y, x]
            
            detections.append({
                'bbox': [x, y, w, h],
                'confidence': float(confidence),
                'center': [x + w//2, y + h//2]
            })
        
        # Apply Non-Maximum Suppression to remove overlapping detections
        detections = self.apply_nms(detections)
        
        return detections, image
    
    def apply_nms(self, detections, overlap_threshold=0.3):
        """Apply Non-Maximum Suppression to remove overlapping detections"""
        if len(detections) == 0:
            return []
        
        # Sort by confidence
        detections.sort(key=lambda x: x['confidence'], reverse=True)
        
        kept_detections = []
        
        for i, det in enumerate(detections):
            keep = True
            x1, y1, w1, h1 = det['bbox']
            
            for kept_det in kept_detections:
                x2, y2, w2, h2 = kept_det['bbox']
                
                # Calculate overlap
                overlap_x = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
                overlap_y = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
                overlap_area = overlap_x * overlap_y
                
                area1 = w1 * h1
                area2 = w2 * h2
                union_area = area1 + area2 - overlap_area
                
                if union_area > 0:
                    iou = overlap_area / union_area
                    if iou > overlap_threshold:
                        keep = False
                        break
            
            if keep:
                kept_detections.append(det)
        
        return kept_detections
    
    def count_people(self, image_path, method='classical'):
        """Count people using head detection"""
        print(f"Counting people in: {image_path}")
        print(f"Using method: {method}")
        
        if method == 'classical':
            detections, image = self.detect_heads_classical(image_path)
        elif method == 'contour':
            detections, image = self.detect_heads_contour(image_path)
        elif method == 'template':
            detections, image = self.detect_heads_template(image_path)
        else:
            print(f"Unknown method: {method}")
            return None
        
        # Filter detections by confidence
        filtered_detections = [d for d in detections if d['confidence'] > self.confidence_threshold]
        
        people_count = len(filtered_detections)
        
        return {
            'count': people_count,
            'detections': filtered_detections,
            'image': image,
            'method': method
        }
    
    def visualize_detections(self, result, save_path=None):
        """Visualize head detections with bounding boxes"""
        if result is None:
            return
        
        image = result['image'].copy()
        detections = result['detections']
        count = result['count']
        method = result['method']
        
        # Draw bounding boxes
        for i, detection in enumerate(detections):
            x, y, w, h = detection['bbox']
            confidence = detection['confidence']
            
            # Choose color based on confidence
            if confidence > 0.8:
                color = (0, 255, 0)  # Green for high confidence
            elif confidence > 0.5:
                color = (0, 255, 255)  # Yellow for medium confidence
            else:
                color = (0, 0, 255)  # Red for low confidence
            
            # Draw rectangle
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
            
            # Draw confidence score
            label = f"{confidence:.2f}"
            cv2.putText(image, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            # Draw center point
            center = detection['center']
            cv2.circle(image, tuple(center), 3, (255, 0, 0), -1)
        
        # Add count text
        text = f"People Count: {count} (Method: {method})"
        cv2.putText(image, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(image, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 1)
        
        # Convert BGR to RGB for matplotlib
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Display
        plt.figure(figsize=(12, 8))
        plt.imshow(image_rgb)
        plt.title(f'Head Detection Results - {count} People Detected')
        plt.axis('off')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")
        
        plt.show()
        
        return image_rgb

def compare_detection_methods(image_path):
    """Compare different head detection methods"""
    detector = HeadDetector()
    
    methods = ['classical', 'contour', 'template']
    results = {}
    
    print(f"Comparing detection methods on: {image_path}")
    print("=" * 50)
    
    for method in methods:
        print(f"\nTesting {method} method...")
        result = detector.count_people(image_path, method=method)
        if result:
            results[method] = result
            print(f"Method: {method}")
            print(f"People count: {result['count']}")
            print(f"Detections: {len(result['detections'])}")
            
            # Save visualization
            save_path = f"detection_{method}_{os.path.basename(image_path)}.png"
            detector.visualize_detections(result, save_path=save_path)
    
    # Summary
    print(f"\n--- COMPARISON SUMMARY ---")
    for method, result in results.items():
        print(f"{method.capitalize()}: {result['count']} people")
    
    return results

def test_on_random_frame():
    """Test head detection on a random frame"""
    frames_dir = "frames"
    
    # Get all frame files
    frame_files = [f for f in os.listdir(frames_dir) if f.endswith('.jpg')]
    
    if not frame_files:
        print("No frame files found in 'frames' directory!")
        return
    
    # Select random frame
    random_frame = random.choice(frame_files)
    image_path = os.path.join(frames_dir, random_frame)
    
    print(f"Testing head detection on: {random_frame}")
    
    # Test with best method (classical Haar cascade)
    detector = HeadDetector()
    result = detector.count_people(image_path, method='classical')
    
    if result:
        print(f"\nResults:")
        print(f"People count: {result['count']}")
        print(f"Detections found: {len(result['detections'])}")
        
        # Show confidence distribution
        confidences = [d['confidence'] for d in result['detections']]
        if confidences:
            print(f"Average confidence: {np.mean(confidences):.3f}")
            print(f"Min confidence: {np.min(confidences):.3f}")
            print(f"Max confidence: {np.max(confidences):.3f}")
        
        # Visualize
        detector.visualize_detections(result, save_path=f"head_detection_{random_frame}.png")
    
    return result

def batch_count_people(num_frames=5):
    """Count people in multiple frames"""
    frames_dir = "frames"
    
    # Get all frame files
    frame_files = [f for f in os.listdir(frames_dir) if f.endswith('.jpg')]
    
    if not frame_files:
        print("No frame files found in 'frames' directory!")
        return
    
    # Select random frames
    selected_frames = random.sample(frame_files, min(num_frames, len(frame_files)))
    
    detector = HeadDetector()
    results = []
    
    print(f"Counting people in {len(selected_frames)} frames...")
    print("=" * 50)
    
    for i, frame in enumerate(selected_frames):
        print(f"\n--- Frame {i+1}/{len(selected_frames)}: {frame} ---")
        image_path = os.path.join(frames_dir, frame)
        
        result = detector.count_people(image_path, method='classical')
        if result:
            result['frame'] = frame
            results.append(result)
            print(f"People count: {result['count']}")
    
    # Summary statistics
    if results:
        counts = [r['count'] for r in results]
        print(f"\n--- BATCH SUMMARY ---")
        print(f"Total frames processed: {len(results)}")
        print(f"Total people detected: {sum(counts)}")
        print(f"Average people per frame: {np.mean(counts):.1f}")
        print(f"Min people in frame: {min(counts)}")
        print(f"Max people in frame: {max(counts)}")
        
        print(f"\nDetailed results:")
        for result in results:
            print(f"  {result['frame']}: {result['count']} people")
    
    return results

if __name__ == "__main__":
    print("Accurate Head Detection for People Counting")
    print("=" * 45)
    
    while True:
        print("\nOptions:")
        print("1. Test on random frame")
        print("2. Compare detection methods")
        print("3. Test on specific frame")
        print("4. Batch count people")
        print("5. Exit")
        
        choice = input("\nEnter your choice (1-5): ").strip()
        
        if choice == '1':
            test_on_random_frame()
        
        elif choice == '2':
            frame_name = input("Enter frame name (e.g., seq_000001.jpg): ").strip()
            frame_path = os.path.join("frames", frame_name)
            if os.path.exists(frame_path):
                compare_detection_methods(frame_path)
            else:
                print(f"Frame {frame_name} not found!")
        
        elif choice == '3':
            frame_name = input("Enter frame name (e.g., seq_000001.jpg): ").strip()
            frame_path = os.path.join("frames", frame_name)
            if os.path.exists(frame_path):
                detector = HeadDetector()
                result = detector.count_people(frame_path, method='classical')
                if result:
                    detector.visualize_detections(result, save_path=f"detection_{frame_name}.png")
            else:
                print(f"Frame {frame_name} not found!")
        
        elif choice == '4':
            try:
                num_frames = int(input("Enter number of frames (default 5): ") or "5")
                batch_count_people(num_frames)
            except ValueError:
                print("Invalid number, using default 5")
                batch_count_people(5)
        
        elif choice == '5':
            print("Goodbye!")
            break
        
        else:
            print("Invalid choice, please try again.")
