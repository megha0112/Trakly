import pickle
from database.queries import StudentQueries


class FaceRegister:

    def __init__(self, queries):
        self.queries = queries

    def register(self, name, embedding):

        self.queries.insert_student(
            name,
            embedding
        )

        print(f"{name} registered successfully.")