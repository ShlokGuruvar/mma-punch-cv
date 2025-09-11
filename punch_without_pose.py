import argparse
import time
from collections import deque, defaultdict
import os
import cv2
import numpy as np
from ultralytics import YOLO
import math
import collections

class ActionFrameSaver:
    """Saves frames when punches/kicks are detected with visualization"""
    
    def __init__(self, save_dir='action_frames', max_frames=1000):
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        self.max_frames = max_frames
        self.saved_count = 0
        print(f"ActionFrameSaver initialized. Saving to: {os.path.abspath(self.save_dir)}")
    
    def save_action_frame(self, frame, detections, frame_count, action_type, confidence):
        """Save frame with action detection visualization"""
        if self.saved_count >= self.max_frames:
            return
        
        # Create visualization frame
        viz_frame = frame.copy()
        
        # Draw all detections
        for det in detections:
            x1, y1, x2, y2 = map(int, det['box'])
            conf = det['confidence']
            class_name = det['class_name']
            
            # Color based on action type
            if 'hook' in class_name or 'straight' in class_name:
                color = (0, 255, 0)  # Green for punches
            else:
                color = (255, 0, 0)  # Blue for kicks
            
            # Draw bounding box
            cv2.rectangle(viz_frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw class label
            label = f"{class_name}: {conf:.2f}"
            cv2.putText(viz_frame, label, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Add frame info
        info_text = f"Frame {frame_count}: {action_type} (conf: {confidence:.2f})"
        cv2.putText(viz_frame, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Save frame
        filename = f"action_{self.saved_count:04d}_frame{frame_count}_{action_type.replace(' ', '_')}.png"
        filepath = os.path.join(self.save_dir, filename)
        cv2.imwrite(filepath, viz_frame)
        self.saved_count += 1
        print(f"Saved action frame {self.saved_count}: {filename}")

class ActionCounter:
    """Counts different types of punches and kicks"""
    
    def __init__(self):
        # Define class mappings
        self.class_names = [
            'front_kick_left', 'front_kick_right', 'high_kick_left', 'high_kick_right',
            'hook_left_body', 'hook_left_head', 'hook_right_body', 'hook_right_head',
            'low_kick_left', 'low_kick_right', 'middle_kick_left', 'middle_kick_right',
            'roundhouse_kick_left', 'roundhouse_kick_right', 'side_kick_left', 'side_kick_right',
            'straight_left_body', 'straight_left_head', 'straight_right_body', 'straight_right_head'
        ]
        
        # Action categories
        self.punch_classes = [
            'hook_left_body', 'hook_left_head', 'hook_right_body', 'hook_right_head',
            'straight_left_body', 'straight_left_head', 'straight_right_body', 'straight_right_head'
        ]
        
        self.kick_classes = [
            'front_kick_left', 'front_kick_right', 'high_kick_left', 'high_kick_right',
            'low_kick_left', 'low_kick_right', 'middle_kick_left', 'middle_kick_right',
            'roundhouse_kick_left', 'roundhouse_kick_right', 'side_kick_left', 'side_kick_right'
        ]
        
        # Counters
        self.action_counts = defaultdict(int)
        self.total_punches = 0
        self.total_kicks = 0
        
        # Timing for cooldown
        self.last_detection_frame = defaultdict(int)
        self.cooldown_frames = 15  # ~0.5 seconds at 30fps
    
    def process_detections(self, detections, frame_count):
        """Process detections and count actions"""
        detected_actions = []
        
        for det in detections:
            class_id = det['class_id']
            class_name = det['class_name']
            confidence = det['confidence']
            
            # Apply cooldown to prevent duplicate counting
            if frame_count - self.last_detection_frame[class_name] < self.cooldown_frames:
                continue
            
            # Count the action
            self.action_counts[class_name] += 1
            self.last_detection_frame[class_name] = frame_count
            
            if class_name in self.punch_classes:
                self.total_punches += 1
                detected_actions.append(('punch', class_name, confidence))
            elif class_name in self.kick_classes:
                self.total_kicks += 1
                detected_actions.append(('kick', class_name, confidence))
        
        return detected_actions
    
    def get_stats(self):
        """Get current statistics"""
        stats = {
            'total_punches': self.total_punches,
            'total_kicks': self.total_kicks,
            'total_actions': self.total_punches + self.total_kicks,
            'action_breakdown': dict(self.action_counts)
        }
        return stats

class ActionDetectionPipeline:
    """Main pipeline for action detection"""
    
    def __init__(self, model_path='yolo11n.pt', conf_thresh=0.5):
        self.model_path = model_path
        self.conf_thresh = conf_thresh
        
        # Load the fine-tuned model
        self.model = YOLO(model_path)
        print(f"Loaded fine-tuned model: {model_path}")
        
        # Initialize components
        self.action_counter = ActionCounter()
        
        # Performance tracking
        self.fps_history = deque(maxlen=30)
        self.last_time = time.time()
    
    def process_frame(self, frame, frame_count):
        """Process single frame for action detection"""
        try:
            # Run inference
            results = self.model(frame, conf=self.conf_thresh, verbose=False)
            
            detections = []
            if results and len(results) > 0:
                r = results[0]
                if hasattr(r, 'boxes') and r.boxes is not None:
                    boxes = r.boxes.xyxy.cpu().numpy()
                    confidences = r.boxes.conf.cpu().numpy()
                    class_ids = r.boxes.cls.cpu().numpy().astype(int)
                    
                    for i in range(len(boxes)):
                        class_id = class_ids[i]
                        confidence = confidences[i]
                        
                        # Get class name
                        if class_id < len(self.action_counter.class_names):
                            class_name = self.action_counter.class_names[class_id]
                        else:
                            class_name = f"class_{class_id}"
                        
                        detection = {
                            'box': boxes[i],
                            'confidence': confidence,
                            'class_id': class_id,
                            'class_name': class_name
                        }
                        detections.append(detection)
            
            return detections
            
        except Exception as e:
            print(f"Detection error: {e}")
            return []
    
    def draw_detections(self, frame, detections, frame_count):
        """Draw detection results on frame"""
        vis_frame = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2 = map(int, det['box'])
            confidence = det['confidence']
            class_name = det['class_name']
            
            # Choose color based on action type
            if any(punch in class_name for punch in ['hook', 'straight']):
                color = (0, 255, 0)  # Green for punches
                action_type = "PUNCH"
            else:
                color = (255, 0, 0)  # Blue for kicks
                action_type = "KICK"
            
            # Draw bounding box
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{action_type}: {class_name}"
            cv2.putText(vis_frame, label, (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw confidence
            conf_text = f"{confidence:.2f}"
            cv2.putText(vis_frame, conf_text, (x1, y2+20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return vis_frame
    
    def draw_stats(self, frame, frame_count, total_frames):
        """Draw statistics overlay"""
        # Update FPS
        current_time = time.time()
        self.fps_history.append(1.0 / max(current_time - self.last_time, 1e-6))
        self.last_time = current_time
        avg_fps = np.mean(self.fps_history) if self.fps_history else 0
        
        # Get current stats
        stats = self.action_counter.get_stats()
        
        # Draw stats panel
        panel_height = 200
        cv2.rectangle(frame, (10, 10), (400, panel_height), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (400, panel_height), (255, 255, 255), 2)
        
        # Basic info
        y_pos = 30
        cv2.putText(frame, f"FPS: {avg_fps:.1f}", (20, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_pos += 25
        
        cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", (20, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_pos += 35
        
        # Action counts
        cv2.putText(frame, "ACTION STATISTICS", (20, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        y_pos += 25
        
        cv2.putText(frame, f"Total Punches: {stats['total_punches']}", (20, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        y_pos += 20
        
        cv2.putText(frame, f"Total Kicks: {stats['total_kicks']}", (20, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        y_pos += 20
        
        cv2.putText(frame, f"Total Actions: {stats['total_actions']}", (20, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame

def setup_video_writer(output_dir, W, H, fps=25):
    """Setup video writer with codec fallbacks"""
    codecs_to_try = [
        ('mp4v', 'action_detection.mp4'),
        ('XVID', 'action_detection.avi'),
        ('MJPG', 'action_detection.avi')
    ]
    
    for codec_name, filename in codecs_to_try:
        try:
            fourcc = cv2.VideoWriter_fourcc(*codec_name)
            output_path = os.path.join(output_dir, filename)
            writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))
            if writer.isOpened():
                print(f"✓ Video writer initialized with {codec_name}")
                return writer, output_path
            else:
                writer.release()
        except Exception as e:
            print(f"✗ Error with {codec_name}: {e}")
    
    return None, None

def main():
    parser = argparse.ArgumentParser(description="Action Detection with Fine-tuned YOLO11n")
    parser.add_argument('--model', type=str, default='yolo11n.pt', 
                       help='Fine-tuned YOLO model path')
    parser.add_argument('--source', type=str, default='fight_video.mp4', 
                       help='Video source')
    parser.add_argument('--conf', type=float, default=0.5, 
                       help='Detection confidence threshold')
    parser.add_argument('--show', action='store_true', 
                       help='Display video')
    parser.add_argument('--save_video', action='store_true', 
                       help='Save output video')
    parser.add_argument('--save_dir', type=str, default='action_output', 
                       help='Output directory')
    parser.add_argument('--save_frames', action='store_true', 
                       help='Save frames when actions are detected')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"Output directory: {os.path.abspath(args.save_dir)}")
    
    # Initialize pipeline
    pipeline = ActionDetectionPipeline(model_path=args.model, conf_thresh=args.conf)
    
    # Initialize frame saver if requested
    frame_saver = None
    if args.save_frames:
        frames_dir = os.path.join(args.save_dir, 'action_frames')
        frame_saver = ActionFrameSaver(save_dir=frames_dir, max_frames=1000)
    
    # Open video
    source = 0 if args.source == '0' else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {source}")
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Get frame dimensions
    ret, first_frame = cap.read()
    if not ret:
        raise RuntimeError("Cannot read first frame")
    H, W = first_frame.shape[:2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset to start
    
    # Setup video writer
    writer = None
    output_path = None
    if args.save_video:
        writer, output_path = setup_video_writer(args.save_dir, W, H, fps)
    
    frame_count = 0
    print("Starting action detection...")
    print("=" * 70)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process frame
            detections = pipeline.process_frame(frame, frame_count)
            
            # Count actions
            detected_actions = pipeline.action_counter.process_detections(detections, frame_count)
            
            # Print detected actions
            for action_type, class_name, confidence in detected_actions:
                print(f"Frame {frame_count}: {action_type.upper()} - {class_name} (conf: {confidence:.2f})")
                
                # Save frame if enabled
                if frame_saver:
                    frame_saver.save_action_frame(frame, detections, frame_count, 
                                                class_name, confidence)
            
            # Draw visualizations
            vis_frame = pipeline.draw_detections(frame, detections, frame_count)
            vis_frame = pipeline.draw_stats(vis_frame, frame_count, total_frames)
            
            # Save video frame
            if writer is not None:
                writer.write(vis_frame)
            
            # Display
            if args.show:
                cv2.imshow("Action Detection", vis_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):  # ESC or 'q'
                    break
            
            # Progress update
            if frame_count % 100 == 0:
                stats = pipeline.action_counter.get_stats()
                print(f"\nFrame {frame_count}/{total_frames}")
                print(f"Total Actions: {stats['total_actions']} "
                     f"(Punches: {stats['total_punches']}, Kicks: {stats['total_kicks']})")
                if frame_saver:
                    print(f"Frames saved: {frame_saver.saved_count}")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        # Cleanup
        cap.release()
        if writer is not None:
            writer.release()
            print(f"✓ Video saved to: {output_path}")
        if args.show:
            cv2.destroyAllWindows()
    
    # Final statistics
    final_stats = pipeline.action_counter.get_stats()
    print(f"\n" + "="*70)
    print(f"✓ Processing complete!")
    print(f"✓ Frames processed: {frame_count}")
    if frame_saver:
        print(f"✓ Action frames saved: {frame_saver.saved_count}")
    
    print(f"\nFINAL ACTION STATISTICS:")
    print("-" * 40)
    print(f"Total Actions: {final_stats['total_actions']}")
    print(f"Total Punches: {final_stats['total_punches']}")
    print(f"Total Kicks: {final_stats['total_kicks']}")
    
    print(f"\nDETAILED BREAKDOWN:")
    print("-" * 40)
    for action_name, count in final_stats['action_breakdown'].items():
        if count > 0:
            action_type = "PUNCH" if any(p in action_name for p in ['hook', 'straight']) else "KICK"
            print(f"{action_type}: {action_name} = {count}")

if __name__ == "__main__":
    main()
