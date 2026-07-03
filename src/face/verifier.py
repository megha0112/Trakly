from scipy.spatial.distance import cosine


class FaceVerifier:

    def __init__(self, threshold=0.6):

        self.threshold = threshold

    def verify(self, emb1, emb2):

        similarity = 1 - cosine(emb1, emb2)

        return similarity > self.threshold, similarity