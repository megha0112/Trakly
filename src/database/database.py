import sqlite3
import os


class Database:

    def __init__(self):

        os.makedirs("data/database", exist_ok=True)

        self.connection = sqlite3.connect(
            "data/database/students.db",
            check_same_thread=False
        )

        self.cursor = self.connection.cursor()

        self.create_tables()

    def create_tables(self):

        # -----------------------------
        # STUDENTS
        # -----------------------------

        self.cursor.execute("""
        CREATE TABLE IF NOT EXISTS students(

            person_id INTEGER PRIMARY KEY AUTOINCREMENT,

            embedding BLOB NOT NULL,

            face_path TEXT,

            first_seen TEXT,

            last_seen TEXT,

            total_duration REAL DEFAULT 0

        )
        """)

        # -----------------------------
        # ATTENDANCE
        # -----------------------------

        self.cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance(

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            person_id INTEGER,

            date TEXT,

            first_seen TEXT,

            last_seen TEXT,

            duration REAL,

            present INTEGER,

            FOREIGN KEY(person_id)
            REFERENCES students(person_id)

        )
        """)

        # -----------------------------
        # EMOTIONS
        # -----------------------------

        self.cursor.execute("""
        CREATE TABLE IF NOT EXISTS emotions(

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            person_id INTEGER,

            emotion TEXT,

            confidence REAL,

            timestamp TEXT,

            FOREIGN KEY(person_id)
            REFERENCES students(person_id)

        )
        """)

        self.connection.commit()

    def commit(self):

        self.connection.commit()

    def close(self):

        self.connection.close()