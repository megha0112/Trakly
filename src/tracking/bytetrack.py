import supervision as sv
import numpy as np


def iter_track_entries(tracks):
    """Yield track_id, xyxy, confidence values across supervision versions."""
    if tracks is None:
        return

    if hasattr(tracks, "tracker_id") and hasattr(tracks, "xyxy") and hasattr(tracks, "confidence"):
        for index in range(len(tracks.tracker_id)):
            yield int(tracks.tracker_id[index]), tracks.xyxy[index], float(tracks.confidence[index])
        return

    for track in tracks or []:
        track_id = getattr(track, "track_id", None)
        track_xyxy = getattr(track, "xyxy", None)
        confidence = getattr(track, "confidence", None)

        if track_xyxy is None or len(track_xyxy) == 0:
            continue

        if confidence is not None and len(confidence) > 0:
            confidence_value = float(confidence[0])
        else:
            confidence_value = 0.0

        yield int(track_id) if track_id is not None else None, track_xyxy[0], confidence_value


class ByteTracker:

    def __init__(self):
        # Optimized configuration settings for facial tracking stability
        self.tracker = sv.ByteTrack(
            track_activation_threshold=0.55,  # Up from 0.30 to filter transient noise
            lost_track_buffer=60,             # Keep missing tracks alive up to 2 seconds (at 30 FPS)
            minimum_matching_threshold=0.85,  # Prevent high variance ID swapping
            frame_rate=25
        )

    def update(self, faces):
        """
        Processes standard detections through ByteTrack.
        Returns supervision tracking structures containing verified track IDs.
        """
        if len(faces) == 0:
            empty = sv.Detections(
                xyxy=np.empty((0, 4)),
                confidence=np.empty((0,)),
                class_id=np.empty((0,), dtype=int)
            )
            return self.tracker.update_with_detections(empty)

        boxes = []
        scores = []

        for face in faces:
            boxes.append(face.bbox)
            scores.append(face.det_score)

        boxes = np.asarray(boxes)
        scores = np.asarray(scores)

        detections = sv.Detections(
            xyxy=boxes,
            confidence=scores,
            class_id=np.zeros(len(boxes), dtype=int)
        )

        return self.tracker.update_with_detections(detections)