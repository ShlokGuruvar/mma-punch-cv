MMA Fighter Analysis Pipeline

Summary
This module provides an end-to-end MMA analysis system that detects, tracks, and labels exactly two fighters, excludes referees, extracts pose sequences, and detects punches using biomechanical pattern matching. It runs on YOLO pose tracking, HSV-based attire analysis, robust per-track pose smoothing, and validation heuristics to minimize false positives

Architecture

•	Inference: YOLO pose tracking outputs boxes, key points (xy, conf), and track IDs; falls back to single-frame predict on tracking errors.
•	Fighter validation: Filters detections via key point visibility ratio, core-body visibility, ROI containment, and upper/lower completeness.
•	Referee exclusion: Clothing coverage heuristic flags low-skin-percentage subjects as referees, short-circuiting fighter logic.
•	Identity assignment: Color-first assignment of Player 1/2 using stabilized HSV shorts color, with separation thresholds and activity-based fallback.
•	Pose history and smoothing: Confidence-weighted EMA per key point; invalid or low-confidence points stick to the previous filtered value.
•	Punch detection: Wrist kinematics, extension, elbow angle, and direction features score against templates via normalized correlation after resampling; validated for velocity, direction, and elbow-angle range.
•	Visualization: Boxes, labels, key points, ROI, HUD stats, and per-player punch counters.

Core classes

•	MMAFighterPipeline: Orchestrates model calls, attire analysis, fighter validation, tracking, punch detection, and drawing per frame. Key methods: setup_roi, process_frame, draw_frame.
•	MMAFighterDetector: Validates fighters with thresholds: keypoint ratio ≥ required_ratio (default 0.65), ≥3 core keypoints visible, ROI inclusion, upper ≥3 and lower ≥2 keypoints.
•	AttireAnalyzer: Extracts shorts color using hip/knee-guided crop or lower bbox fallback; stabilizes color history (median of last 10); detects referees via skin-percent < 15% in HSV.
•	FighterTracker: Ensures exactly two players with color-priority binding, activity fallback, duplicate correction, and stale-track cleanup (3s).
•	RobustPunchDetector: Maintains filtered pose sequences; extracts kinematic and angular features; matches to jab/cross/hook/uppercut templates; enforces cooldown and validation gates; maintains per-track counts.
•	PunchValidator: Enforces minimum velocity per type, directional consistency (jab forward x, hook lateral, uppercut upward), and elbow-angle change > 0.3 rad.
•	ROIManager: Central 80% auto-ROI or interactive polygon input.
•	Visualizer: Status-aware rendering (Player, Pending, Referee, Invalid), punch stats overlay, and HUD.

Data model

•	Keypoints: COCO-17 indices; arrays shaped (17,2) for xy and (17,) for conf; inputs normalized in update_pose to handle (34,), (17,2), and defaults for missing confidence.
•	Track state: Per track_id, stores pose history, filtered poses, punch counts, last punch frame, eligibility/activity, color history/owner, and referee flag
Algorithms
Fighter validation
•	Visibility ratio = keypoints with conf ≥ kp_conf_thresh / total; requires ≥ required_ratio (default 0.65).
•	Core-body visibility: at least three of {L/R shoulders, L/R hips}.
•	ROI inclusion: bbox center within polygon (auto central 80% or user-defined).
•	Completeness: upper ≥3, lower ≥2 confident keypoints.
Referee detection
•	HSV-based skin segmentation across two hue bands; skin percentage < 0.15 marks as referee; referees do not update color history or eligibility.

Color binding
•	Stabilized color = median hue/sat over last 10 samples (when available).
•	Player 1 seeded with first stable color; Player 2 requires hue-sat distance ≥ seed_thresh (30) for separation; assignment uses match_thresh (15) to closest canonical color with circular hue distance.
Pose filtering
•	EMA per keypoint: filtered = alpha * current + (1 - alpha) * prev, where alpha = keypoint confidence; low-confidence (<0.5) freezes to previous filtered value.
Punch detection
•	Features: left/right wrist velocity and acceleration, arm extension ratio (shoulder–wrist / shoulder–elbow), elbow angle, shoulder rotation (demeaned), and movement direction (2-frame step).
•	Template matching: normalize sequences to , resample up to length 20, compute correlation similarity; combine velocity (0.4), extension (0.3), and bonuses for exceeding min_velocity (0.2) and min_extension (0.1). Candidate if score > 0.35.
•	Cooldown: 0.5 s between registered punches per track.
•	Validation: speed threshold by type, direction axis by type, elbow-angle change > 0.3 rad.
CLI usage
•	Webcam: python .py --source 0 --show --save_video
•	Video: python .py --source path/to/fight.mp4 --save_video --save_dir mma_output
•	Options: --model yolo11n-pose.pt, --conf 0.25, --interactive_roi to draw polygon.
Integration snippet
•	Initialize pipeline(model_path, conf_thresh); set ROI on first frame; for each frame i: detections, punches = process_frame(frame, i); annotated = draw_frame(frame, detections, punches, i, total_frames); display or write; on exit, report final mapping and punch stats.
Key parameters to tune
•	kp_conf_thresh and required_ratio for fighter strictness in noisy or occluded footage.
•	Skin threshold (0.15) for referee detection in varying attire and lighting.
•	Color separation seed_thresh/match_thresh for robust Player 1/2 assignment when shorts are similar.
•	Punch model thresholds (min_velocity, min_extension) to match camera scale and fps; velocities scale with px and fps.
Operational notes
•	If tracking fails, fallback predict lacks persistent IDs; indices may reset; expect degraded continuity.
•	Ensure pose-capable YOLO weights compatible with ultralytics Keypoints API.
•	Video writer has codec fallbacks (mp4v → XVID → MJPG) and logs final path.
Troubleshooting
•	Fighters mislabeled or missing: relax/increase kp thresholds and ROI; verify that shorts region is visible for color stabilization.
•	Referee misclassification: adjust skin threshold; increase body completeness requirements.
•	Low punch recall: verify fps setting, wrist visibility, and tune min_velocity/min_extension per scene; consider enlarging history_window.
•	Duplicate Player labels: tracker auto-corrects; ensure at least two eligible tracks exist; force separation kicks in when duplicates detected.
Limitations
•	Similar shorts colors reduce color-based separation; relies more on activity fallback.
•	Correlation-based template matching may miss atypical kinematics; full DTW path could improve robustness.
•	Simple ROI heuristic; complex ring detection not implemented.

