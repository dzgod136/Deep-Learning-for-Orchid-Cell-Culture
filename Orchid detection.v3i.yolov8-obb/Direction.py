from ultralytics import YOLO
import cv2
import numpy as np

# Load the trained YOLOv8-OBB model
model = YOLO(r"D:\Orchid detection.v3i.yolov8-obb\best.pt")  # Path to your trained model

def show_center_points(image_path, conf_threshold=0.25):
    """
    Detect objects and show their center points, excluding 'leaf' class
    
    Args:
        image_path: Path to the input image
        conf_threshold: Confidence threshold for detections
        
    Returns:
        processed_image: Image with center points drawn
    """
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    
    # Run inference
    results = model(image, conf=conf_threshold)
    obb_results = results[0].obb  # YOLOv8 OBB result
    
    # Get class names from model
    class_names = results[0].names
    
    # Define colors for visualization (can customize)
    colors = {i: (int(np.random.randint(0, 255)), 
                 int(np.random.randint(0, 255)), 
                 int(np.random.randint(0, 255))) for i in range(len(class_names))}
    
    # Count objects (excluding leaf)
    valid_objects = 0
    
    # Process each detection
    for box, conf, cls_id in zip(obb_results.xywhr, obb_results.conf, obb_results.cls):
        class_id = int(cls_id)
        class_name = class_names[class_id]
        
        # Skip if the class is 'leaf'
        if class_name == 'leaf':
            continue
            
        valid_objects += 1
        
        # Extract center coordinates
        x, y = map(float, box[:2])
        
        # Draw center point (circle)
        color = colors[class_id]
        cv2.circle(image, (int(x), int(y)), 3, color, -1)  # Filled circle
        
        # Add text label
        #label = f"{class_name} {conf:.2f}"
        #cv2.putText(image, label, (int(x) + 10, int(y)), 
                  #cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    print(f"Displayed {valid_objects} objects (excluding 'leaf' class)")
    return image

if __name__ == "__main__":
    # Example: process a test image
    test_image = r"D:\Mam lan.v3i.yolov8\test\images\1044_png.rf.2b62860f32ff51a933f28d0e9770ae60.jpg"
    
    try:
        # Process image to show center points
        result_image = show_center_points(test_image, conf_threshold=0.25)
        
        # Save result
        output_path = "center_points_output.jpg"
        cv2.imwrite(output_path, result_image)
        print(f"Saved result to {output_path}")
        
        # Show image
        cv2.imshow("Object Center Points", result_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"Error: {e}")

