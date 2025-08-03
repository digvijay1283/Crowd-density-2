import os
import json
import random
import shutil
from PIL import Image
import numpy as np

def create_dummy_annotations(images_dir, annotations_dir, min_people=5, max_people=50):
    """
    Create dummy annotations for testing the model
    This generates random head positions for each image
    """
    os.makedirs(annotations_dir, exist_ok=True)
    
    image_files = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    for img_file in image_files:
        # Load image to get dimensions
        img_path = os.path.join(images_dir, img_file)
        img = Image.open(img_path)
        width, height = img.size
        
        # Generate random number of people
        num_people = random.randint(min_people, max_people)
        
        # Generate random head positions
        points = []
        for _ in range(num_people):
            x = random.randint(50, width - 50)  # Keep away from edges
            y = random.randint(50, height - 50)
            points.append({"x": x, "y": y})
        
        # Save annotation
        ann_file = os.path.splitext(img_file)[0] + '.json'
        ann_path = os.path.join(annotations_dir, ann_file)
        
        with open(ann_path, 'w') as f:
            json.dump({"points": points}, f, indent=2)
        
        print(f"Created annotation for {img_file}: {num_people} people")

def setup_data_structure(source_frames_dir, target_data_dir):
    """
    Set up proper data structure from existing frames
    """
    # Create target directories
    images_dir = os.path.join(target_data_dir, 'images')
    annotations_dir = os.path.join(target_data_dir, 'annotations')
    
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(annotations_dir, exist_ok=True)
    
    # Copy frame images to images directory
    frame_files = [f for f in os.listdir(source_frames_dir) if f.endswith('.jpg')]
    
    print(f"Found {len(frame_files)} frame images")
    
    for frame_file in frame_files:
        src_path = os.path.join(source_frames_dir, frame_file)
        dst_path = os.path.join(images_dir, frame_file)
        shutil.copy2(src_path, dst_path)
    
    print(f"Copied {len(frame_files)} images to {images_dir}")
    
    # Create dummy annotations for testing
    print("Creating dummy annotations for testing...")
    create_dummy_annotations(images_dir, annotations_dir)
    
    return len(frame_files)

def create_manual_annotation_tool():
    """
    Create a simple manual annotation tool
    """
    annotation_tool_code = '''
import cv2
import json
import os
import sys

class ManualAnnotationTool:
    def __init__(self, images_dir, annotations_dir):
        self.images_dir = images_dir
        self.annotations_dir = annotations_dir
        self.current_points = []
        self.current_image = None
        self.current_filename = None
    
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            # Add point
            self.current_points.append({"x": x, "y": y})
            cv2.circle(self.current_image, (x, y), 3, (0, 255, 0), -1)
            cv2.imshow('Annotation Tool', self.current_image)
            print(f"Added point at ({x}, {y}). Total points: {len(self.current_points)}")
        
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Remove last point
            if self.current_points:
                self.current_points.pop()
                self.reload_image()
                print(f"Removed last point. Total points: {len(self.current_points)}")
    
    def reload_image(self):
        # Reload original image and redraw points
        img_path = os.path.join(self.images_dir, self.current_filename)
        self.current_image = cv2.imread(img_path)
        
        for point in self.current_points:
            cv2.circle(self.current_image, (point["x"], point["y"]), 3, (0, 255, 0), -1)
        
        cv2.imshow('Annotation Tool', self.current_image)
    
    def annotate_images(self):
        image_files = [f for f in os.listdir(self.images_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        for i, img_file in enumerate(image_files):
            print(f"\\nAnnotating image {i+1}/{len(image_files)}: {img_file}")
            print("Left click: Add head position")
            print("Right click: Remove last point")
            print("Press 's' to save and continue")
            print("Press 'q' to quit")
            print("Press 'n' to skip to next image")
            
            self.current_filename = img_file
            self.current_points = []
            
            # Load existing annotation if it exists
            ann_file = os.path.splitext(img_file)[0] + '.json'
            ann_path = os.path.join(self.annotations_dir, ann_file)
            
            if os.path.exists(ann_path):
                with open(ann_path, 'r') as f:
                    data = json.load(f)
                    self.current_points = data.get('points', [])
            
            self.reload_image()
            
            cv2.setMouseCallback('Annotation Tool', self.mouse_callback)
            
            while True:
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('s'):
                    # Save annotation
                    with open(ann_path, 'w') as f:
                        json.dump({"points": self.current_points}, f, indent=2)
                    print(f"Saved {len(self.current_points)} points for {img_file}")
                    break
                
                elif key == ord('q'):
                    cv2.destroyAllWindows()
                    return
                
                elif key == ord('n'):
                    print(f"Skipped {img_file}")
                    break
        
        cv2.destroyAllWindows()
        print("Annotation completed!")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python manual_annotate.py <images_dir> <annotations_dir>")
        sys.exit(1)
    
    images_dir = sys.argv[1]
    annotations_dir = sys.argv[2]
    
    tool = ManualAnnotationTool(images_dir, annotations_dir)
    tool.annotate_images()
'''
    
    with open('manual_annotate.py', 'w') as f:
        f.write(annotation_tool_code)
    
    print("Created manual_annotate.py")
    print("Usage: python manual_annotate.py ./data/images ./data/annotations")

def main():
    """Main data preparation function"""
    print("MCNN Data Preparation Tool")
    print("=" * 40)
    
    # Check if frames directory exists
    frames_dir = './frames'
    if not os.path.exists(frames_dir):
        print(f"Error: {frames_dir} directory not found!")
        print("Please ensure your frame images are in the 'frames' directory")
        return
    
    # Set up data structure
    target_data_dir = './data'
    num_images = setup_data_structure(frames_dir, target_data_dir)
    
    print(f"\\nData preparation completed!")
    print(f"- Images: {num_images} files in ./data/images/")
    print(f"- Annotations: {num_images} dummy files in ./data/annotations/")
    
    print("\\nNext steps:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. For testing: python index.py --data_root ./data --epochs 5")
    print("3. For real annotations: python manual_annotate.py ./data/images ./data/annotations")
    
    # Create manual annotation tool
    create_manual_annotation_tool()
    
    print("\\nFiles created:")
    print("- ./data/ (directory structure)")
    print("- manual_annotate.py (for manual annotation)")

if __name__ == "__main__":
    main()
