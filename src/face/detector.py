from insightface.app import 


class FaceDetector:

    def __init__(self):

        print("Loading Face Detector...")

        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"]
        )                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  
        self.app.prepare(
            ctx_id=0,
            det_size=(512, 512),      # Faster for development
            det_thresh=0.20
        )

        print("Face Detector Loaded!")

    def detect(self, frame):
        return self.app.get(frame)