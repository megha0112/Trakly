import logging
from datetime import datetime, timedelta
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("AttendanceManager")


class AttendanceManager:
    """
    State machine managing real-time session tracking, entry/exit bounds, 
    and dead-track pruning for CCTV stream feeds.
    """
    def __init__(self, queries):
        self.queries = queries
        # Registry Structure: 
        # { 
        #   track_id: { "person_id": int, "entry_time": datetime, "last_seen": datetime, "status": str } 
        # }
        self.active_tracks = {}

    @staticmethod
    def classify_confidence(confidence: float) -> str:
        """Categorizes raw detector score bands into strict operational alerts."""
        confidence = float(confidence)
        if confidence < config.RED_THRESHOLD:
            return "red"
        if confidence <= config.GREEN_THRESHOLD:
            return "yellow"
        return "green"

    @staticmethod
    def should_count_confidence(confidence: float) -> bool:
        """Determines if a bounding box meets structural requirements for tracking."""
        return AttendanceManager.classify_confidence(confidence) != "red"

    def update_track_presence(self, track_id: int, person_id: int):
        """
        Updates an existing tracking lifecycle or registers an initial entry window.
        Replaces the primitive frame-increment loop with continuous timeline delta tracking.
        """
        now = datetime.now()

        if track_id not in self.active_tracks:
            # Lifecycle Phase: ENTRY DETECTED
            logger.info(f"⏱️ Track {track_id} (Student {person_id}) initialized entry event state.")
            self.active_tracks[track_id] = {
                "person_id": person_id,
                "entry_time": now,
                "last_seen": now,
                "status": "ACTIVE"
            }
        else:
            # Lifecycle Phase: SUSTAINED TRACK WITHIN FIELD OF VIEW
            self.active_tracks[track_id]["last_seen"] = now
            # Handle track recovery if a student re-enters before being formally purged
            if self.active_tracks[track_id]["status"] == "LOST":
                self.active_tracks[track_id]["status"] = "ACTIVE"

    def process_exit_detection(self, currently_tracked_ids: list):
        """
        Monitors structural tracking state dropouts.
        Flags missing IDs, validates sliding windows, and flushes finalized sessions to SQLite.
        """
        now = datetime.now()
        timeout_delta = timedelta(seconds=config.TRACK_TIMEOUT)

        # 1. Flag active tracks missing from the current frame sequence
        for track_id, track_meta in self.active_tracks.items():
            if track_id not in currently_tracked_ids and track_meta["status"] == "ACTIVE":
                track_meta["status"] = "LOST"
                logger.warning(f"⚠️ Track {track_id} dropped out of frame matrix. Initiating countdown window.")

        # 2. Evaluate timeout windows for tracks stuck in 'LOST' status
        purged_track_ids = []
        for track_id, track_meta in self.active_tracks.items():
            if track_meta["status"] == "LOST":
                time_since_last_seen = now - track_meta["last_seen"]
                
                if time_since_last_seen >= timeout_delta:
                    # Lifecycle Phase: EXIT DETECTED & FORMALLY VERIFIED
                    purged_track_ids.append(track_id)
                    self._commit_session_to_db(track_id, track_meta)

        # 3. Clean processed entities out of memory to save RAM
        for track_id in purged_track_ids:
            del self.active_tracks[track_id]

    def _commit_session_to_db(self, track_id: int, track_meta: dict):
        """Calculates precise metrics for a completed session and saves them to the database."""
        entry_str = track_meta["entry_time"].strftime("%Y-%m-%d %H:%M:%S")
        exit_str = track_meta["last_seen"].strftime("%Y-%m-%d %H:%M:%S")
        
        # Calculate real elapsed duration in seconds
        elapsed_seconds = (track_meta["last_seen"] - track_meta["entry_time"]).total_seconds()
        duration_minutes = round(elapsed_seconds / 60.0, 2)

        logger.info(f"💾 Track {track_id} EXITED. Duration: {duration_minutes} min. Writing to SQLite database.")
        
        self.queries.save_attendance(
            person_id=track_meta["person_id"],
            first_seen=entry_str,
            last_seen=exit_str,
            duration=duration_minutes
        )

    def save_all_remaining_active_sessions(self):
        """Flushes all lingering active tracking tracks to disk upon manual stream termination."""
        logger.info("⏳ Processing remaining open tracks during system shutdown shutdown procedures...")
        for track_id, track_meta in list(self.active_tracks.items()):
            # Force close out sessions using the last known frame tracking coordinates
            track_meta["last_seen"] = datetime.now()
            self._commit_session_to_db(track_id, track_meta)
        self.active_tracks.clear()