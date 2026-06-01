import cv2
import numpy as np
from collections import deque

# Initialize webcam
cap = cv2.VideoCapture(0)

# Get video properties
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

def get_hand_mask(frame):
    """Detect hand using skin color detection"""
    # Convert to HSV for better skin detection
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Define skin color range in HSV
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    
    # Create mask
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    
    # Also check for different skin tones
    lower_skin2 = np.array([170, 20, 70], dtype=np.uint8)
    upper_skin2 = np.array([180, 255, 255], dtype=np.uint8)
    mask2 = cv2.inRange(hsv, lower_skin2, upper_skin2)
    
    # Combine masks
    mask = cv2.bitwise_or(mask, mask2)
    
    # Apply morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    return mask

def find_contours_and_fingers(mask, frame):
    """Find hand contour and count fingers"""
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    #vhul mone hoy
    if len(contours) == 0:
        return 0, frame
    hand_contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(hand_contour)
    if area < 5000:  
        return 0, frame
    cv2.drawContours(frame, [hand_contour], 0, (0, 255, 0), 2)

    hull = cv2.convexHull(hand_contour)
    cv2.drawContours(frame, [hull], 0, (255, 0, 0), 2)

    hull_indices = cv2.convexHull(hand_contour, returnPoints=False)
    defects = cv2.convexityDefects(hand_contour, hull_indices)
    
    fingers = 0
    
    if defects is not None:
        valid_defects = 0
        for i in range(defects.shape[0]):
            s, e, f, d = defects[i, 0]
            start = tuple(hand_contour[s][0])
            end = tuple(hand_contour[e][0])
            far = tuple(hand_contour[f][0])
            
            # Calculate angle
            a = np.sqrt((end[0] - start[0])**2 + (end[1] - start[1])**2)
            b = np.sqrt((far[0] - start[0])**2 + (far[1] - start[1])**2)
            c = np.sqrt((end[0] - far[0])**2 + (end[1] - far[1])**2)
            
            angle = np.arccos((a**2 + b**2 - c**2) / (2*a*b))
            
            # If angle is less than 90 degrees, it's a finger
            if angle < np.pi / 2:
                valid_defects += 1
                cv2.circle(frame, far, 4, (0, 0, 255), -1)
        
        # Fingers = defects + 1 (thumb)
        fingers = valid_defects + 1
        
        
    
    return fingers, frame

def main():
    # Reduce frame size for faster processing
    scale = 1.0  # Process at 60% size
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Flip for selfie view
        frame = cv2.flip(frame, 1)
        
        # SPEED UP: Resize frame for processing
        small_frame = cv2.resize(frame, (int(frame_width * scale), int(frame_height * scale)))
        
        # Get hand mask (on smaller frame - FASTER)
        mask = get_hand_mask(small_frame)
        
        # Find fingers (on smaller frame - FASTER)
        fingers, small_frame = find_contours_and_fingers(mask, small_frame)
        
        # Resize back to original size for display
        frame = cv2.resize(small_frame, (frame_width, frame_height))
        
        # Create dark background for text
        overlay = frame.copy()
        cv2.rectangle(overlay, (20, 20), (frame_width - 20, 180), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
        
        # Display big finger count
        font = cv2.FONT_HERSHEY_SIMPLEX
        text = str(fingers)
        text_size = cv2.getTextSize(text, font, 5, 10)
        text_x = (frame_width - text_size[0][0]) // 2
        text_y = 140
        
        # Draw text with outline
        cv2.putText(frame, text, (text_x - 2, text_y - 2), font, 5, (0, 0, 0), 12)
        cv2.putText(frame, text, (text_x, text_y), font, 5, (0, 255, 255), 10)
        
        # Label
        cv2.putText(frame, "year/s to chill:", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        
        # Instructions
        cv2.putText(frame, " Bad to meet you. Quit ", (20, frame_height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
        
        # Show main window
        cv2.imshow('Finger Counter', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
if __name__ == "__main__":
    main()
