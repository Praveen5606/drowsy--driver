# ============================================================
# generate_alarm.py
# ============================================================

import wave
import math
import struct
import os

OUTPUT_FILE   = "alarm.wav"
SAMPLE_RATE   = 44100        # Hz  
NUM_CHANNELS  = 1            # mono
SAMPLE_WIDTH  = 2            # bytes per sample (16-bit)
BEEP_FREQ     = 880          # Hz  – high-pitch tone
BEEP_DURATION = 0.4          # seconds of tone per beep
GAP_DURATION  = 0.15         # seconds of silence between beeps
NUM_BEEPS     = 4            # how many beep–gap cycles


def generate_tone(frequency, duration, sample_rate, amplitude=28000):
    """
    Generate a sine-wave tone as a list of 16-bit PCM samples.

    Parameters:
        frequency   – Pitch in Hz.
        duration    – Length in seconds.
        sample_rate – Samples per second.
        amplitude   – Peak amplitude (max 32767 for 16-bit).

    Returns:
        bytes – Raw PCM audio data (little-endian, signed 16-bit).
    """
    num_samples = int(sample_rate * duration)
    samples = []

    for i in range(num_samples):
        t      = i / sample_rate
        sample = int(amplitude * math.sin(2 * math.pi * frequency * t))
        # Apply a tiny fade-in / fade-out envelope to avoid clicks
        fade   = min(i, num_samples - i, int(sample_rate * 0.01))
        fade   = max(fade, 0)
        scale  = min(fade / max(int(sample_rate * 0.01), 1), 1.0)
        sample = int(sample * scale)
        samples.append(struct.pack("<h", sample))  
        
    return b"".join(samples)


def generate_silence(duration, sample_rate):
    """Generate silent (zero) PCM samples for the given duration."""
    num_samples = int(sample_rate * duration)
    return struct.pack("<h", 0) * num_samples


def main():
    print(f"Generating alarm file: {OUTPUT_FILE}")

    audio_data = b""
    for _ in range(NUM_BEEPS):
        audio_data += generate_tone(BEEP_FREQ,    BEEP_DURATION, SAMPLE_RATE)
        audio_data += generate_silence(GAP_DURATION, SAMPLE_RATE)

    with wave.open(OUTPUT_FILE, "wb") as wf:
        wf.setnchannels(NUM_CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio_data)

    size_kb = os.path.getsize(OUTPUT_FILE) / 1024
    print(f"Done!  '{OUTPUT_FILE}' created  ({size_kb:.1f} KB)")
    print("You can now run:  python main.py")


if __name__ == "__main__":
    main()
