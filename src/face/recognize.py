import pickle
from scipy.spatial.distance import cosine


class FaceRecognizer:

    def __init__(self, queries, threshold=0.6):

        self.queries = queries
        self.threshold = threshold

    def recognize(self, embedding):

        students = self.queries.get_all_students()

        best_name = None
        best_score = 0

        for student in students:

            _, name, emb_blob = student

            stored_embedding = pickle.loads(emb_blob)

            score = 1 - cosine(
                embedding,
                stored_embedding
            )

            if score > best_score:

                best_score = score
                best_name = name

        if best_score > self.threshold:

            return best_name, best_score

        return None, best_score