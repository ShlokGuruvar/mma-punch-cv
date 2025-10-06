import cv2
import numpy as np
from AttireAnalyzer import AttireAnalyzer
from ultralytics import YOLO

# Replace this with actual inference results from YOLOv11 pose.
# Must return: kpt_xy (Nx2), kpt_conf (N,), and person box xyxy
class mock_pose_loader:
    def __init__(self, weights_path="yolo11s-pose.pt", device=None, conf=0.25, iou=0.5, imgsz=640):
        self.model = YOLO(weights_path)
        # device: "cpu", "cuda:0", etc. If None, ultralytics will auto-select
        self.device = device
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        

    def __call__(self, frame):
        """
        Returns:
            kpt_xy: (K,2) float32 or None
            kpt_conf: (K,) float32 or None
            box_xyxy: (4,) float32 or None
        """
        # Run inference
        results = self.model.predict(
            source=frame,
            device=self.device,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            verbose=False
        )

        if not results:
            return None, None, None

        res = results[0]

        # Expect res.keypoints, res.boxes
        if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
            return None, None, None

        boxes = res.boxes  # ultralytics.engine.results.Boxes
        kpts = res.keypoints  # ultralytics.engine.results.Keypoints

        # Select top-scoring person
        # boxes.conf is (N,)
        confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else boxes.conf.numpy()
        top_i = int(np.argmax(confs))

        # Extract box xyxy
        xyxy = boxes.xyxy[top_i].cpu().numpy().astype(np.float32)  # [x1,y1,x2,y2]

        # Extract keypoints: ulty format is (N, K, 3) with (x,y,conf)
        k = kpts.data[top_i].cpu().numpy().astype(np.float32)  # (K,3)
        kpt_xy = k[:, :2]  # (K,2)
        kpt_conf = k[:, 2]  # (K,)

        return kpt_xy, kpt_conf, xyxy

# Simple drawer for keypoints and skeleton lines used by polygon
def draw_pose_debug(frame, kpt_xy, kpt_conf, min_conf=0.35):
    if kpt_xy is None or kpt_conf is None:
        return frame
    pts = np.asarray(kpt_xy, dtype=float)
    conf = np.asarray(kpt_conf, dtype=float).reshape(-1)
    out = frame.copy()

    # Indices assumed for YOLOv11 pose (verify against model):
    idx_map = {
        "L_SH": 5, "R_SH": 6,
        "L_HIP": 11, "R_HIP": 12,
        "L_KNEE": 13, "R_KNEE": 14
    }

    # Draw keypoints
    for name, i in idx_map.items():
        if i < len(pts) and i < len(conf) and conf[i] >= min_conf:
            p = (int(pts[i,0]), int(pts[i,1]))
            cv2.circle(out, p, 4, (0, 255, 0), -1)
            cv2.putText(out, name, (p[0]+4, p[1]-4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,0), 1, cv2.LINE_AA)

    # Draw lines: left hip->knee, right hip->knee, and hip-to-hip, knee-to-knee
    def ok(i): return i < len(pts) and i < len(conf) and conf[i] >= min_conf

    def line(a, b, color):
        if a is not None and b is not None:
            cv2.line(out, tuple(a.astype(int)), tuple(b.astype(int)), color, 2)

    L_SH,L_HIP,L_KNEE = idx_map["L_SH"], idx_map["L_HIP"], idx_map["L_KNEE"]
    R_SH,R_HIP,R_KNEE = idx_map["R_SH"], idx_map["R_HIP"], idx_map["R_KNEE"]

    lhip = pts[L_HIP] if ok(L_HIP) else None
    rhip = pts[R_HIP] if ok(R_HIP) else None
    lknee = pts[L_KNEE] if ok(L_KNEE) else None
    rknee = pts[R_KNEE] if ok(R_KNEE) else None

    line(lhip, lknee, (255, 200, 0))
    line(rhip, rknee, (255, 200, 0))
    if lhip is not None and rhip is not None:
        line(lhip, rhip, (200, 200, 200))
    if lknee is not None and rknee is not None:
        line(lknee, rknee, (200, 200, 200))

    return out

def label_polygon_vertices(frame, poly):
    if poly is None:
        return frame
    labels = ["TL","TR","BR","BL"]
    for i, p in enumerate(poly.reshape(-1,2)):
        p = (int(p[0]), int(p[1]))
        cv2.circle(frame, p, 5, (0,0,255), -1)
        cv2.putText(frame, labels[i], (p[0]+6, p[1]-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1, cv2.LINE_AA)
    return frame

def main():
    # Source can be 0 (webcam) or a file path
    cap = cv2.VideoCapture("ffight.mp4")

    analyzer = AttireAnalyzer()

    # Tunables with live keys:
    expand_ratio = 0.35         # lateral thigh coverage
    shoulder_influence = 0.35   # pull top toward shoulders
    vertical_upshift_ratio = 0.10  # move up 10% to avoid knees

    print("Controls:")
    print("  A/Z: expand_ratio +/- 0.02")
    print("  S/X: shoulder_influence +/- 0.02")
    print("  D/C: vertical_upshift_ratio +/- 0.02")
    print("  Q: quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Get pose from the model (replace mock with actual)
        kpt_xy, kpt_conf, xyxy = mock_pose_loader(frame)

        vis = frame.copy()

        # Draw raw pose debug first
        vis = draw_pose_debug(vis, kpt_xy, kpt_conf, min_conf=0.35)

        # Draw polygon if pose available
        if kpt_xy is not None and kpt_conf is not None:
            poly, blended = analyzer.draw_thigh_polygon(
                vis, kpt_xy, kpt_conf,
                expand_ratio=expand_ratio,
                shoulder_influence=shoulder_influence,
                vertical_upshift_ratio=vertical_upshift_ratio,
                min_conf=0.35,
                fill_color=(0, 255, 255),
                fill_alpha=0.25,
                line_color=(0, 200, 255),
                line_thickness=2
            )
            if blended is not None:
                vis = blended
            vis = label_polygon_vertices(vis, poly)

        # On-screen telemetry
        txt = f"expand={expand_ratio:.2f} | shoulder={shoulder_influence:.2f} | upshift={vertical_upshift_ratio:.2f}"
        cv2.putText(vis, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50,50,255), 2, cv2.LINE_AA)

        cv2.imshow("Thigh Polygon Debug", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('a'):
            expand_ratio = min(1.0, expand_ratio + 0.02)
        elif key == ord('z'):
            expand_ratio = max(0.0, expand_ratio - 0.02)
        elif key == ord('s'):
            shoulder_influence = min(1.0, shoulder_influence + 0.02)
        elif key == ord('x'):
            shoulder_influence = max(0.0, shoulder_influence - 0.02)
        elif key == ord('d'):
            vertical_upshift_ratio = min(0.5, vertical_upshift_ratio + 0.02)
        elif key == ord('c'):
            vertical_upshift_ratio = max(-0.2, vertical_upshift_ratio - 0.02)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
