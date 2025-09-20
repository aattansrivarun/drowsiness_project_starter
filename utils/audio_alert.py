import winsound

def play_alert_sound():
    """Plays a simple alert sound when drowsiness is detected."""
    duration = 1000  # milliseconds
    freq = 1000      # Hz
    winsound.Beep(freq, duration)