import cv2
import os
import numpy as np

import config
from face.detector import FaceDetector
from face.embedding import FaceEmbedder
from face.matcher import FaceMatcher

from tracking.bytetrack import ByteTracker, iter_track_entries
from tracking.mapper import TrackMapper

from attendance.attendance import AttendanceManager
from database.database import Database
from database.queries import StudentQueries


def main():
    print("🚀 Initializing Professional Tracking Pipeline Core...")

    # Instantiating backend frameworks
    database = Database()
    queries = StudentQueries(database)
    
    detector = FaceDetector()
    embedder = FaceEmbedder()
    matcher = FaceMatcher(queries)
    
    tracker = ByteTracker()
    mapper = TrackMapper()
    attendance = AttendanceManager(queries)
    
    print("✅ Subsystems Synced. Loading Video Interfaces...")

    cap = cv2.VideoCapture(config.VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"CRITICAL FILE ERROR: Cannot access stream destination: {config.VIDEO_PATH}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    os.makedirs(os.path.dirname(config.OUTPUT_VIDEO_PATH), exist_ok=True)
    writer = cv2.VideoWriter(
        config.OUTPUT_VIDEO_PATH, 
        cv2.VideoWriter_fourcc(*"mp4v"), 
        config.FPS, 
        (width, height)
    )

    frame_count = 0
    active_detections = []

    print("📺 Processing Live Frames. Press 'ESC' to exit out manually.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count > config.MAX_FRAMES:
            break

        # Step 1: Detect every frame for stable tracking. This can be optimized later.
        active_detections = detector.detect(frame)

        # Step 2: Feed detections into the Multi-Object Tracking Engine
        tracks = tracker.update(active_detections)

        # Track active IDs across the current frame context
        current_frame_track_ids = []

        # Step 3: Loop through actively verified target tracks
        for track_id, track_xyxy, confidence in iter_track_entries(tracks):
            if track_id is None or track_xyxy is None:
                continue

            current_frame_track_ids.append(track_id)

            x1, y1, x2, y2 = map(int, track_xyxy)

            if not attendance.should_count_confidence(confidence):
                continue

            person_id = None

            # Step 4: Core Optimization Flow — Memory-mapped ID recovery
            if mapper.has_track(track_id):
                person_id = mapper.get_person(track_id)
            else:
                # Track is new! Run recognition once across the active bounding boxes
                matched_face_obj = None
                for face in active_detections:
                    fx1, fy1, fx2, fy2 = map(int, face.bbox)
                    if abs(fx1 - x1) < 15 and abs(fy1 - y1) < 15:
                        matched_face_obj = face
                        break

                if matched_face_obj is not None:
                    # Run heavy feature vector embedding extraction ONLY ONCE per track identity
                    embedding = embedder.get_embedding(matched_face_obj)

                    # Target isolated face crops to avoid panoramic frame footprint inflation
                    x1_c, y1_c = max(0, x1), max(0, y1)
                    x2_c, y2_c = min(width, x2), min(height, y2)
                    face_crop = frame[y1_c:y2_c, x1_c:x2_c]

                    person_id = matcher.match(embedding, face_crop)

                    if person_id is not None:
                        mapper.assign(track_id, person_id)

            # Step 5: Update tracking engine lifecycle parameters
            if person_id is not None:
                attendance.update_track_presence(track_id, person_id)

                # Render visual boundaries overlay
                label_color = attendance.classify_confidence(confidence)
                color = (0, 0, 255) if label_color == "red" else ((0, 255, 255) if label_color == "yellow" else (0, 255, 0))

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    f"TRACK {track_id} | Student ID: {person_id} ({confidence*100:.1f}%)",
                    (x1, max(15, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA
                )

        # Step 6: Evaluate structural dropouts (Process exits dynamically every single frame)
        attendance.process_exit_detection(current_frame_track_ids)

        # Output rendering handles
        writer.write(frame)
        cv2.imshow("Production Student Activity Tracker Pipeline", frame)

        if cv2.waitKey(1) == 27:  # Esc key
            print("🛑 Program halted by active hardware override.")
            break

    # ------------------------------------------------------------------------
    # Pipeline Termination Handlers
    # ------------------------------------------------------------------------
    print("\n🏁 Finalizing data processing logs...")
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    # Flush out remaining entries and safely secure transactions on SQLite
    attendance.save_all_remaining_active_sessions()
    database.commit()
    database.close()
    print("✨ Database locked and closed safely. All tracked sessions successfully logged.")


if __name__ == "__main__":
    main()