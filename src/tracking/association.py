import numpy as np


def iou(boxA, boxB):
    """
    Calculate Intersection over Union.
    box = [x1, y1, x2, y2]
    """

    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])

    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter = max(0, xB - xA) * max(0, yB - yA)

    areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])

    union = areaA + areaB - inter

    if union == 0:
        return 0

    return inter / union


def center_distance(boxA, boxB):
    """
    Euclidean distance between box centers.
    """

    ax = (boxA[0] + boxA[2]) / 2
    ay = (boxA[1] + boxA[3]) / 2

    bx = (boxB[0] + boxB[2]) / 2
    by = (boxB[1] + boxB[3]) / 2

    return np.sqrt((ax - bx) ** 2 + (ay - by) ** 2)


def match(track_box, faces):
    """
    Match ByteTrack box to SCRFD face.
    """

    best_face = None
    best_score = -999

    for face in faces:

        face_box = face.bbox.astype(int)

        overlap = iou(track_box, face_box)

        distance = center_distance(track_box, face_box)

        # Normalize distance
        distance_score = 1 / (1 + distance)

        # Hybrid score
        score = 0.7 * overlap + 0.3 * distance_score

        if score > best_score:
            best_score = score
            best_face = face

    return best_face