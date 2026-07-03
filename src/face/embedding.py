import numpy as np


class FaceEmbedder:

    def get_embedding(self, face):

        return np.array(face.embedding)