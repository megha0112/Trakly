import os
import csv
import cv2
import numpy as np
from datetime import datetime


class StudentQueries:

    def __init__(self, database):
        self.db = database

        os.makedirs("data/faces", exist_ok=True)
        os.makedirs("data/output", exist_ok=True)

        # Cache arrays for lightning-fast vectorized math
        self.person_ids = []
        self.embedding_matrix = None  # Will be a 2D array of shape (N, 512)
        self.load_embeddings()

    # ----------------------------------------------------
    # Load all embeddings from SQLite into RAM
    # ----------------------------------------------------
    def load_embeddings(self):
        self.person_ids = []
        embeddings_list = []

        self.db.cursor.execute(
            """
            SELECT person_id, embedding
            FROM students
            """
        )
        rows = self.db.cursor.fetchall()

        for person_id, blob in rows:
            embedding = np.frombuffer(blob, dtype=np.float32)
            # Normalize embedding immediately on load for faster cosine similarity later
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            
            self.person_ids.append(person_id)
            embeddings_list.append(embedding)

        if embeddings_list:
            self.embedding_matrix = np.vstack(embeddings_list)
        else:
            self.embedding_matrix = np.empty((0, 512), dtype=np.float32)

    # ----------------------------------------------------
    # Find Existing Student via Vectorized Matrix Operations
    # ----------------------------------------------------
    def find_student(self, embedding, threshold=0.75):
        if self.embedding_matrix.shape[0] == 0:
            return None

        # Normalize the incoming probe embedding
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        # Compute cosine similarity across all rows at once using matrix-vector multiplication
        # Since both matrix rows and probe are normalized, dot product equals cosine similarity
        similarities = np.dot(self.embedding_matrix, embedding)
        
        best_index = np.argmax(similarities)
        best_score = similarities[best_index]

        if best_score >= threshold:
            return self.person_ids[best_index]

        return None

    # ----------------------------------------------------
    # Register a new student
    # ----------------------------------------------------
    def register_student(self, embedding, face_image):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        self.db.cursor.execute(
            """
            INSERT INTO students(
                embedding,
                first_seen,
                last_seen
            )
            VALUES(?,?,?)
            """,
            (
                embedding.astype(np.float32).tobytes(),
                now,
                now
            )
        )
        
        person_id = self.db.cursor.lastrowid
        face_path = f"data/faces/Person_{person_id}.jpg"

        # Save cropped face image securely 
        cv2.imwrite(face_path, face_image)

        self.db.cursor.execute(
            """
            UPDATE students
            SET face_path=?
            WHERE person_id=?
            """,
            (face_path, person_id)
        )
        self.db.connection.commit()

        # Update in-memory arrays to immediately include this new student without reload
        norm = np.linalg.norm(embedding)
        norm_emb = embedding / norm if norm > 0 else embedding
        
        self.person_ids.append(person_id)
        if self.embedding_matrix.shape[0] == 0:
            self.embedding_matrix = norm_emb.reshape(1, -1)
        else:
            self.embedding_matrix = np.vstack([self.embedding_matrix, norm_emb])

        return person_id

    # ----------------------------------------------------
    # Update last seen
    # ----------------------------------------------------
    def update_last_seen(self, person_id):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.db.cursor.execute(
            """
            UPDATE students
            SET last_seen=?
            WHERE person_id=?
            """,
            (now, person_id)
        )
        # Deferred commit: Main loop handles commits smoothly to prevent disk lag

    # ----------------------------------------------------
    # Smart Save Attendance (No Duplicates Up-sert Engine)
    # ----------------------------------------------------
    def save_attendance(self, person_id, first_seen, last_seen, duration):
        today = datetime.now().strftime("%Y-%m-%d")

        # Verify if an entry already exists for this person today
        self.db.cursor.execute(
            """
            SELECT id, duration FROM attendance 
            WHERE person_id = ? AND date = ?
            """,
            (person_id, today)
        )
        existing_record = self.db.cursor.fetchone()

        if existing_record:
            # Update existing record duration and tracking interval
            record_id = existing_record[0]
            self.db.cursor.execute(
                """
                UPDATE attendance
                SET last_seen = ?, duration = duration + ?
                WHERE id = ?
                """,
                (last_seen, duration, record_id)
            )
        else:
            # First appearance today; log initial entry details
            self.db.cursor.execute(
                """
                INSERT INTO attendance(
                    person_id, date, first_seen, last_seen, duration, present
                )
                VALUES(?,?,?,?,?,?)
                """,
                (person_id, today, first_seen, last_seen, duration, 1)
            )

    # ----------------------------------------------------
    # Save Emotion Logs
    # ----------------------------------------------------
    def save_emotion(self, person_id, emotion, confidence):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.db.cursor.execute(
            """
            INSERT INTO emotions(person_id, emotion, confidence, timestamp)
            VALUES(?,?,?,?)
            """,
            (person_id, emotion, confidence, now)
        )

    # ----------------------------------------------------
    # Export Attendance CSV
    # ----------------------------------------------------
    def export_csv(self):
        self.db.cursor.execute("SELECT * FROM attendance")
        rows = self.db.cursor.fetchall()

        with open("data/output/attendance.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["ID", "Person ID", "Date", "First Seen", "Last Seen", "Duration", "Present"])
            writer.writerows(rows)