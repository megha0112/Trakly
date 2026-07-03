import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("TrackMapper")

class TrackMapper:
    """
    In-memory registry mapping runtime Track IDs to verified Student Database IDs.
    Crucial optimization block that drops face recognition calls by up to 90%.
    """
    def __init__(self):
        self._track_to_person = {}

    def has_track(self, track_id: int) -> bool:
        """Checks if this object track has already undergone facial recognition."""
        return track_id in self._track_to_person

    def get_person(self, track_id: int) -> int:
        """Retrieves the mapped database student ID for the active track."""
        return self._track_to_person.get(track_id, None)

    def assign(self, track_id: int, person_id: int):
        """Binds a track ID to a verified student record."""
        self._track_to_person[track_id] = person_id
        logger.info(f"🧬 Associated Track ID {track_id} to Database Student ID {person_id}")

    def remove_track(self, track_id: int):
        """Evicts a dead track tracking instance from local memory maps."""
        if track_id in self._track_to_person:
            del self._track_to_person[track_id]

    def clear(self):
        """Resets registry maps entirely."""
        self._track_to_person.clear()