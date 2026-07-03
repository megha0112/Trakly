import numpy as np


class FaceMatcher:

    def __init__(self, queries):

        self.queries = queries

    def match(self, embedding, face_image):

        """
        Returns an existing person_id if found.
        Otherwise registers a new student.
        """

        person_id = self.queries.find_student(
            embedding
        )

        if person_id is not None:

            self.queries.update_last_seen(
                person_id
            )

            return person_id

        person_id = self.queries.register_student(
            embedding,
            face_image
        )

        return person_id