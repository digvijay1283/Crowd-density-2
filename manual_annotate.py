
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
            print(f"\nAnnotating image {i+1}/{len(image_files)}: {img_file}")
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
