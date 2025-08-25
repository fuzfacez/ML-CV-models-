import cv2
import numpy as np

VIDEO_INPUT = "video.mp4"
VIDEO_OUTPUT = "final_processed_video.mp4"
# white lines
LINE_COLOR = (255, 255, 255)  

def dynamic_roi(image):

    h, w = image.shape[:2]
    vertices = np.array([[
        (int(w*0.1), h),              
        (int(w*0.45), int(h*0.6)),    
        (int(w*0.55), int(h*0.6)),    
        (int(w*0.95), h)               
    ]], dtype=np.int32)
    mask = np.zeros_like(image)
    cv2.fillPoly(mask, [vertices], 255)

    return cv2.bitwise_and(image, mask)

def calculate_lanes(lines, frame_h):

    left, right = [], []
    if lines is None:
        return None, None

    for line in lines:
        x1, y1, x2, y2 = line[0]

        if abs(x2 - x1) < 1e-5: 
            continue
        
        # calculatings of angles and length
        angle = np.arctan2(y2-y1, x2-x1) * 180/np.pi

        length = np.hypot(x2-x1, y2-y1)
        
        if -85 < angle < -25:  
            left.append((x1, y1, x2, y2, length))
        elif 25 < angle < 85:  
            right.append((x1, y1, x2, y2, length))

    def weighted_avg(group):
        if not group: 
            return None
        weights = [l[4] for l in group]
        return np.average(group, axis=0, weights=weights)[:4]

    return weighted_avg(left), weighted_avg(right)

def create_lane_line(params, y_bottom, y_top):

    if params is None: 
        return None
    
    x1, y1, x2, y2 = params
    slope = (y2 - y1) / (x2 - x1 + 1e-5) 
    intercept = y1 - slope * x1
    
    # Calculating new marks for intercepts
    x_bottom = int((y_bottom - intercept)/slope)
    x_top = int((y_top - intercept)/slope)
    
    return (x_bottom, y_bottom, x_top, y_top)

# initiliaze of video
cap = cv2.VideoCapture(VIDEO_INPUT)
original_size = (int(cap.get(3)), int(cap.get(4)))

writer = cv2.VideoWriter(
    VIDEO_OUTPUT,
    cv2.VideoWriter_fourcc(*'mp4v'),
    int(cap.get(5)),
    original_size
)

while cap.isOpened():
    success, frame = cap.read()

    if not success: 
        break
    
    # preprocessing
    processed = cv2.resize(frame, (original_size[0]//2, original_size[1]//2))
    gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
    blurred = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # Canny adoptation here
    v = np.median(blurred)
    lower = int(max(0, (1.0 - 0.33) * v))
    upper = int(min(255, (1.0 + 0.33) * v))
    edges = cv2.Canny(blurred, lower, upper)
    
    kernel = np.ones((3,3), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    
    # using of ROI 
    roi_edges = dynamic_roi(edges)
    
    # detecting lines
    detected = cv2.HoughLinesP(
        roi_edges, 
        rho=1.8,
        theta=np.pi/180,
        threshold=35,
        minLineLength=45,
        maxLineGap=40
    )
    
    left_params, right_params = calculate_lanes(detected, processed.shape[0])
    y_bottom = processed.shape[0]
    y_top = int(y_bottom * 0.65)
    
    # Generation of lines 
    lanes_img = np.zeros_like(processed)

    for params in [left_params, right_params]:
        line = create_lane_line(params, y_bottom, y_top)
        if line is not None:
            # second line for better views 

            cv2.line(lanes_img, (line[0], line[1]), (line[2], line[3]), 
                    LINE_COLOR, 8)
            
            cv2.line(lanes_img, (line[0], line[1]), (line[2], line[3]), 
                    LINE_COLOR, 3)
    
    lanes_img = cv2.resize(lanes_img, original_size)
    final = cv2.addWeighted(frame, 0.8, lanes_img, 1.0, 0)
    
    writer.write(final)

cap.release()
writer.release()
print(f"{VIDEO_OUTPUT} finished")