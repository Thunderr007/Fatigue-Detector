import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance
import time
import winsound  # For Windows alert sound (use 'os' and 'playsound' for cross-platform)

class FatigueDetector:
    """
    Real-time fatigue detection system using facial landmarks
    Detects: eye closure, yawning, drowsiness patterns
    """
    
    def __init__(self):
        # Initialize MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Eye landmarks indices for MediaPipe Face Mesh (468 landmarks)
        # Left eye: [362, 385, 387, 263, 373, 380]
        # Right eye: [33, 160, 158, 133, 153, 144]
        self.LEFT_EYE = [362, 385, 387, 263, 373, 380]
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144]
        
        # Mouth landmarks for yawn detection
        # Upper lip: 13, Lower lip: 14, Left corner: 78, Right corner: 308
        self.MOUTH = [13, 14, 78, 308, 12, 15]
        
        # Thresholds (tuned based on research)
        self.EYE_AR_THRESH = 0.25  # Eye Aspect Ratio threshold
        self.EYE_AR_CONSEC_FRAMES = 20  # Consecutive frames for drowsiness
        self.MOUTH_AR_THRESH = 0.6  # Mouth Aspect Ratio threshold for yawning
        self.YAWN_CONSEC_FRAMES = 15  # Frames to confirm yawn
        
        # Counters and state trackers
        self.eye_counter = 0
        self.yawn_counter = 0
        self.total_yawns = 0
        self.drowsy_time = 0
        self.start_time = time.time()
        self.alert_active = False
        self.eyes_closed_start_time = None
        self.total_eyes_closed_time = 0.0
        self.yawn_blink_state = False
        self.last_blink_time = time.time()
        
    def calculate_ear(self, eye_landmarks):
        """
        Calculate Eye Aspect Ratio (EAR)
        EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
        """
        # Vertical eye distances
        A = distance.euclidean(eye_landmarks[1], eye_landmarks[5])
        B = distance.euclidean(eye_landmarks[2], eye_landmarks[4])
        
        # Horizontal eye distance
        C = distance.euclidean(eye_landmarks[0], eye_landmarks[3])
        
        # Eye Aspect Ratio
        ear = (A + B) / (2.0 * C)
        return ear
    
    def calculate_mar(self, mouth_landmarks):
        """
        Calculate Mouth Aspect Ratio (MAR) for yawn detection
        MAR = ||p2-p6|| / ||p3-p5||
        """
        # Vertical mouth distance
        A = distance.euclidean(mouth_landmarks[1], mouth_landmarks[0])
        
        # Horizontal mouth distance
        B = distance.euclidean(mouth_landmarks[2], mouth_landmarks[3])
        
        # Mouth Aspect Ratio
        mar = A / B if B != 0 else 0
        return mar
    
    def extract_landmarks(self, face_landmarks, indices, img_w, img_h):
        """Extract specific landmark coordinates"""
        landmarks = []
        for idx in indices:
            landmark = face_landmarks.landmark[idx]
            x = int(landmark.x * img_w)
            y = int(landmark.y * img_h)
            landmarks.append((x, y))
        return landmarks
    
    def draw_landmarks(self, frame, landmarks, color=(0, 255, 0)):
        """Draw landmarks on frame"""
        for point in landmarks:
            cv2.circle(frame, point, 2, color, -1)
    
    def play_alert_sound(self):
        """Play alert sound (Windows only, modify for cross-platform)"""
        try:
            # For Windows
            frequency = 2500  # Hz
            duration = 500  # milliseconds
            winsound.Beep(frequency, duration)
        except:
            # Fallback: print alert if sound fails
            print("🚨 ALERT: FATIGUE DETECTED! 🚨")
    
    def process_frame(self, frame):
        """Process each frame for fatigue detection"""
        img_h, img_w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame with MediaPipe
        results = self.face_mesh.process(rgb_frame)
        
        # Variables to track if we need visual alerts
        show_red_overlay = False
        show_yawn_blink = False
        
        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]
            
            # Extract eye landmarks
            left_eye = self.extract_landmarks(face_landmarks, self.LEFT_EYE, img_w, img_h)
            right_eye = self.extract_landmarks(face_landmarks, self.RIGHT_EYE, img_w, img_h)
            
            # Extract mouth landmarks
            mouth = self.extract_landmarks(face_landmarks, self.MOUTH, img_w, img_h)
            
            # Calculate Eye Aspect Ratio
            left_ear = self.calculate_ear(left_eye)
            right_ear = self.calculate_ear(right_eye)
            avg_ear = (left_ear + right_ear) / 2.0
            
            # Calculate Mouth Aspect Ratio
            mar = self.calculate_mar(mouth)
            
            # Draw landmarks
            self.draw_landmarks(frame, left_eye, (0, 255, 0))
            self.draw_landmarks(frame, right_eye, (0, 255, 0))
            self.draw_landmarks(frame, mouth, (255, 0, 0))
            
            # Drowsiness Detection (Closed Eyes)
            if avg_ear < self.EYE_AR_THRESH:
                self.eye_counter += 1
                
                # Start timer when eyes first close
                if self.eyes_closed_start_time is None:
                    self.eyes_closed_start_time = time.time()
                
                # Calculate current closed duration
                current_closed_duration = time.time() - self.eyes_closed_start_time
                
                # Show red overlay if eyes closed for more than 3 seconds
                if current_closed_duration > 3.0:
                    show_red_overlay = True
                
                if self.eye_counter >= self.EYE_AR_CONSEC_FRAMES:
                    if not self.alert_active:
                        self.play_alert_sound()
                        self.alert_active = True
                    
                    # Display drowsiness warning
                    cv2.putText(frame, "⚠️ DROWSINESS DETECTED!", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                    cv2.putText(frame, "WAKE UP!", (10, 70),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                
                # Display closed eye timer
                cv2.putText(frame, f"Eyes Closed: {current_closed_duration:.1f}s", (10, 150),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 140, 255), 2)
            else:
                # Eyes are open - update total time if they were closed
                if self.eyes_closed_start_time is not None:
                    self.total_eyes_closed_time += time.time() - self.eyes_closed_start_time
                    self.eyes_closed_start_time = None
                
                self.eye_counter = 0
                self.alert_active = False
            
            # Yawn Detection
            if mar > self.MOUTH_AR_THRESH:
                self.yawn_counter += 1
                
                if self.yawn_counter >= self.YAWN_CONSEC_FRAMES:
                    # Enable blinking effect for yawning
                    show_yawn_blink = True
                    
                    cv2.putText(frame, "YAWNING DETECTED!", (10, 110),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                    
                    # Count yawn only once per yawn episode
                    if self.yawn_counter == self.YAWN_CONSEC_FRAMES:
                        self.total_yawns += 1
            else:
                self.yawn_counter = 0
            
            # Display metrics
            cv2.putText(frame, f"EAR: {avg_ear:.2f}", (img_w - 200, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"MAR: {mar:.2f}", (img_w - 200, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Yawns: {self.total_yawns}", (img_w - 200, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Total Closed: {self.total_eyes_closed_time:.1f}s", (img_w - 280, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Status indicator
            status = "ALERT" if avg_ear >= self.EYE_AR_THRESH else "DROWSY"
            status_color = (0, 255, 0) if status == "ALERT" else (0, 0, 255)
            cv2.putText(frame, f"Status: {status}", (10, img_h - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        
        else:
            cv2.putText(frame, "No face detected", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Apply visual alerts AFTER all processing
        # Flash red if ANY alert is triggered
        if show_red_overlay or show_yawn_blink:
            current_time = time.time()
            if current_time - self.last_blink_time > 0.3:
                self.yawn_blink_state = not self.yawn_blink_state
                self.last_blink_time = current_time
            
            if self.yawn_blink_state:
                red_overlay = frame.copy()
                cv2.rectangle(red_overlay, (0, 0), (img_w, img_h), (0, 0, 255), -1)
                # Use stronger overlay for eyes closed > 3 seconds
                opacity = 0.6 if show_red_overlay else 0.4
                frame = cv2.addWeighted(frame, 1.0 - opacity, red_overlay, opacity, 0)
        
        return frame
    
    def run(self):
        """Main loop for video capture and processing"""
        cap = cv2.VideoCapture(0)  # Use 0 for default camera
        
        # Set camera resolution to 1080p (1920x1080)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        
        # Verify the resolution was set
        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print("🎥 Fatigue Detection System Started")
        print(f"Camera Resolution: {actual_width}x{actual_height}")
        print("Press 'q' to quit")
        print("-" * 50)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break
            
            # Process frame
            processed_frame = self.process_frame(frame)
            
            # Display instructions
            cv2.putText(processed_frame, "Press 'q' to quit", (10, processed_frame.shape[0] - 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show the frame
            cv2.imshow('Fatigue Detection System', processed_frame)
            
            # Break loop on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        self.face_mesh.close()
        print("\n✅ System terminated")
        print(f"Total yawns detected: {self.total_yawns}")
        print(f"Total time with eyes closed: {self.total_eyes_closed_time:.1f} seconds")

def main():
    """Main function to run the fatigue detector"""
    detector = FatigueDetector()
    detector.run()

if __name__ == "__main__":
    main()
