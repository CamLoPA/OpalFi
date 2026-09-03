import os
import re


def parse_filename(filename):
    """Parse a Widar3 or XRF55 sample filename.

    Args:
        filename (str): The filename (without extension). Supported formats are
                        ``user-gesture-location-orientation-repetition-antennaPair``
                        for Widar3 and ``user-gesture-repetition-antennaPair``
                        for XRF55.

    Returns:
        dict: A dictionary containing the integer indices for each part,
              or None if the filename format is incorrect.
              Keys: 'user', 'gesture', 'location', 'orientation', 'repetition', 'antenna_pair'
    """
    widar_match = re.fullmatch(r'(\d+)-(\d+)-(\d+)-(\d+)-(\d+)-(\d+)', filename)
    if widar_match:
        parts = widar_match.groups()
        try:
            return {
                'user': int(parts[0]),
                'gesture': int(parts[1]),
                'location': int(parts[2]),
                'orientation': int(parts[3]),
                'repetition': int(parts[4]),
                'antenna_pair': int(parts[5]),
            }
        except ValueError:
            return None # Should not happen with regex but good practice

    xrf55_match = re.fullmatch(r'(\d+)-(\d+)-(\d+)-(\d+)', filename)
    if xrf55_match:
        user, gesture, repetition, antenna_pair = xrf55_match.groups()
        try:
            # XRF55 has no per-sample location or orientation labels.  Fixed
            # sentinels keep the synchronized-event key compatible with the
            # Widar loader without pretending these are measured variables.
            return {
                'user': int(user),
                'gesture': int(gesture),
                'location': 1,
                'orientation': 1,
                'repetition': int(repetition),
                'antenna_pair': int(antenna_pair),
            }
        except ValueError:
            return None
    return None
