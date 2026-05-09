from ultralytics import YOLO
import cv2
import cvzone
import math
import argparse
import os

def main():
    parser = argparse.ArgumentParser(description="YOLOv8 Waste Monitoring Inference with Smart Fallback")
    
    # Check for retrained model
    default_weights = "trained_model.pt"
    if os.path.exists("runs/detect/retrain/weights/best.pt"):
        default_weights = "runs/detect/retrain/weights/best.pt"
        
    parser.add_argument("--source", type=str, default="0", help="Path to image/video or webcam index (default: 0)")
    parser.add_argument("--conf", type=float, default=0.3, help="Confidence threshold for custom model (default: 0.3)")
    parser.add_argument("--smart-conf", type=float, default=0.4, help="Confidence threshold for smart fallback (default: 0.4)")
    parser.add_argument("--save", action="store_true", help="Save output image to 'inference_result.jpg' instead of showing it")
    parser.add_argument("--weights", type=str, default=default_weights, help="Path to custom model weights")
    args = parser.parse_args()

    # Load models
    print(f"Loading custom model from: {args.weights}")
    model_custom = YOLO(args.weights)
    
    print(f"Loading smart fallback model (yolov8n.pt)...")
    model_smart = YOLO("yolov8n.pt")
    
    # Smart Mapping: COCO Class -> Waste Category
    # New Target Classes: ['Glass', 'Metal', 'Paper', 'Plastic', 'Waste']
    SMART_MAPPING = {
        # Plastic
        'bottle': 'Plastic',
        'cup': 'Plastic',
        'toothbrush': 'Plastic',
        'backpack': 'Plastic', 
        'handbag': 'Plastic',  
        'suitcase': 'Plastic', 

        # Glass
        'wine glass': 'Glass',

        # Metal
        'fork': 'Metal',
        'knife': 'Metal',
        'spoon': 'Metal',
        'scissors': 'Metal',
        'cell phone': 'Metal',
        'laptop': 'Metal',
        'mouse': 'Metal',
        'remote': 'Metal',
        'keyboard': 'Metal',
        'can': 'Metal',

        # Paper
        'book': 'Paper',

        # Waste (Biodegradable/Organic)
        'banana': 'Waste',
        'apple': 'Waste',
        'sandwich': 'Waste',
        'orange': 'Waste',
        'broccoli': 'Waste',
        'carrot': 'Waste',
        'hot dog': 'Waste',
        'pizza': 'Waste',
        'donut': 'Waste',
        'cake': 'Waste',
    }

    # Custom model classes (dynamic)
    classNames = model_custom.names
    print(f"Custom Model Classes: {classNames}")

    # Determine source type
    source = args.source
    is_webcam = source.isdigit()
    
    if is_webcam:
        cap = cv2.VideoCapture(int(source))
        cap.set(3, 1280)
        cap.set(4, 720)
    else:
        # Check if file exists
        if not os.path.exists(source):
            print(f"Error: Source file '{source}' not found.")
            return
        
        # Check if it's an image
        img_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        if any(source.lower().endswith(ext) for ext in img_extensions):
            img = cv2.imread(source)
            if img is None:
                print(f"Error: Could not read image '{source}'")
                return
            process_frame(img, model_custom, model_smart, classNames, SMART_MAPPING, args.conf, args.smart_conf)
            
            if args.save:
                output_path = "inference_result.jpg"
                cv2.imwrite(output_path, img)
                print(f"Result saved to {output_path}")
            else:
                # Show image and wait for key press
                cv2.imshow("Image Detection", img)
                print("Press any key to exit...")
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            return
        else:
            # Assume video file
            cap = cv2.VideoCapture(source)

    # Video/Webcam loop
    while True:
        success, img = cap.read()
        if not success:
            break
            
        process_frame(img, model_custom, model_smart, classNames, SMART_MAPPING, args.conf, args.smart_conf)
        
        cv2.imshow("Video Detection", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

def process_frame(img, model_custom, model_smart, classNames, smart_mapping, conf_threshold, smart_conf_threshold):
    # 1. Run Smart Model (Standard YOLOv8)
    results_smart = model_smart(img, verbose=False)
    smart_detections = [] # Store (x1, y1, x2, y2) of handled detections to avoid overlap if needed
    
    detected_by_smart = False
    
    for r in results_smart:
        boxes = r.boxes
        for box in boxes:
            conf = math.ceil((box.conf[0] * 100)) / 100
            if conf > smart_conf_threshold:
                cls_id = int(box.cls[0])
                cls_name = model_smart.names[cls_id]
                
                if cls_name in smart_mapping:
                    # It's a known object! Override.
                    waste_category = smart_mapping[cls_name]
                    
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    w, h = x2 - x1, y2 - y1
                    
                    # Draw with a distinct color or label
                    cvzone.cornerRect(img, (x1, y1, w, h), colorR=(0, 255, 0)) # Green for Smart
                    label = f'{waste_category} ({cls_name}) {conf}'
                    cvzone.putTextRect(img, label, (max(0, x1), max(35, y1)), scale=1, thickness=1, colorR=(0, 255, 0))
                    
                    smart_detections.append((x1, y1, x2, y2))
                    detected_by_smart = True

    # 2. Run Custom Model (Fallback)
    results_custom = model_custom(img, verbose=False)
    for r in results_custom:
        boxes = r.boxes
        for box in boxes:
            conf = math.ceil((box.conf[0] * 100)) / 100
            
            if conf > conf_threshold:
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Check IoU or overlap with smart detections to avoid double labeling?
                is_duplicate = False
                for sx1, sy1, sx2, sy2 in smart_detections:
                    # Simple center point check
                    cx, cy = (x1+x2)//2, (y1+y2)//2
                    if sx1 < cx < sx2 and sy1 < cy < sy2:
                        is_duplicate = True
                        break
                
                if not is_duplicate:
                    w, h = x2 - x1, y2 - y1
                    cvzone.cornerRect(img, (x1, y1, w, h)) # Default color
                    cls = int(box.cls[0])
                    
                    # Handle class names being a dict or list
                    if isinstance(classNames, dict):
                         cls_name = classNames[cls]
                    else:
                         cls_name = classNames[cls]

                    label = f'{cls_name} {conf}'
                    cvzone.putTextRect(img, label, (max(0, x1), max(35, y1)), scale=1, thickness=1)

if __name__ == "__main__":
    main()
