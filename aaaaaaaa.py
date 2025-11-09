import pygame
import sounddevice as sd
import numpy as np
import threading
import multiprocessing
import tempfile
from scipy.io.wavfile import write
import whisper
import queue
import transformers
from transformers import pipeline
from nltk import pos_tag, word_tokenize
from nltk.corpus import stopwords
import os
import time

STOP_WORDS = set(stopwords.words('english'))

# Quiet logging
transformers.utils.logging.set_verbosity_error()

# Settings
WIDTH, HEIGHT = 250, 455
FPS = 60
SAMPLE_RATE = 44100
COLOR1 = (250, 160, 0)
COLOR2 = (232, 91, 30)
BG_COLOR = (10, 10, 20)
BASE_RADIUS = 75
INPUT_DEVICE_INDEX = None
AUDIO_SENSITIVITY = 5
RECORD_AREA_RADIUS = BASE_RADIUS + 50
HOLD_THRESHOLD_MS = 200

# Globals
volume_level = 0.0
recording = False
audio_data = []
audio_q = queue.Queue()

# Playback
LAST_AUDIO_PATH = None

# MODIFIED: Timing and State Flags for Hold Detection (Space Bar)
space_down_time = 0.0
is_space_down = False

# Multiprocessing and Display
result_q = multiprocessing.Queue()
DISPLAY_TEXT = ""  # For Interests/Status message
TRANSCRIPTION_TEXT = ""  # NEW: For the raw transcription text
DISPLAY_EXPIRY_TIME = 0
TEXT_DISPLAY_DURATION = 3 * FPS

APP_STATE = None
STATUS_EXPIRY_TIME = 0
STATUS_DISPLAY_DURATION = 2 * FPS

# Load Models
print("Loading Whisper model...")
model = whisper.load_model("base")

print("Loading interest tagger...")
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")


# Audio Input
def audio_callback(indata, frames, time, status):
    global volume_level
    volume_level = np.linalg.norm(indata) * AUDIO_SENSITIVITY
    if recording:
        audio_q.put(indata.copy())


def start_audio_stream():
    try:
        stream = sd.InputStream(
            callback=audio_callback,
            channels=1,
            samplerate=SAMPLE_RATE,
            device=INPUT_DEVICE_INDEX
        )
        stream.start()
    except sd.PortAudioError as e:
        print(f"\n❌ Oops, PortAudio Error: {e}")
        global running
        running = False


# Interest Tagging
def tag_interests(user_text):
    words = word_tokenize(user_text)

    accepted_pos_prefixes = ('NN', 'VB')

    nouns = [w for w, pos in pos_tag(words) if pos.startswith(accepted_pos_prefixes) and len(w) > 2]

    if not nouns:
        return []

    filtered_nouns = [w for w in nouns if w.lower() not in STOP_WORDS]

    if not filtered_nouns:
        return []

    candidate_labels = ["hobby", "interest", "sport", "activity", "general object"]
    hypothesis_template = "This text is about {}."

    confirmed = []

    for noun in filtered_nouns:
        result = classifier(
            noun,
            candidate_labels,
            hypothesis_template=hypothesis_template
        )

        top_label = result["labels"][0]
        top_score = result["scores"][0]

        if top_label in ["hobby", "interest", "sport", "activity"] and top_score > 0.5:
            confirmed.append(noun.lower())

    return list(dict.fromkeys(confirmed))


# Transcription Process (MODIFIED to return a tuple of (transcript, status_text))
def transcribe_audio(path, result_queue):
    try:
        print("Transcribing in background process...")
        result = model.transcribe(path, fp16=False)
        text = result["text"].strip()

        # NEW: The status text for interests/errors
        display_text_for_tags = ""

        if text:
            print(f"🗣️ You said: {text}")

            tags = tag_interests(text)
            if tags:
                display_text_for_tags = f"Interests: {', '.join(tags)}"
                print(f"🏷️ Tagged interests: {', '.join(tags)}")
            else:
                display_text_for_tags = "No clear interests detected."
                print("🏷️ No clear interests detected.")
        else:
            display_text_for_tags = "No speech detected"
            print("No Speech detected.")

        # NEW: Put both the raw transcript and the status text onto the queue
        result_queue.put((text, display_text_for_tags))

    except Exception as e:
        print("❌ Transcription failed:", e)
        # NEW: Put a blank transcript and an error status text
        result_queue.put(("", "ERROR: Transcription failed."))


def start_transcription(path, result_queue):
    p = multiprocessing.Process(target=transcribe_audio, args=(path, result_queue,))
    p.start()


# Recording
def start_recording():
    global recording, audio_data, APP_STATE
    recording = True
    audio_data = []
    APP_STATE = "LISTENING"
    print("🎙️ Recording started...")


def stop_recording():
    global recording, audio_data, APP_STATE, LAST_AUDIO_PATH

    if LAST_AUDIO_PATH and os.path.exists(LAST_AUDIO_PATH):
        os.remove(LAST_AUDIO_PATH)

    recording = False
    print("🛑 Recording stopped.")

    collected_audio = []
    while not audio_q.empty():
        collected_audio.append(audio_q.get())

    if not collected_audio:
        print("No detected audio")
        APP_STATE = None
        return

    APP_STATE = "THINKING"

    audio = np.concatenate(collected_audio, axis=0)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    write(tmp.name, SAMPLE_RATE, audio)

    LAST_AUDIO_PATH = tmp.name

    print("Starting background transcription...")
    start_transcription(tmp.name, result_q)


# Drawing
THICKNESS_OFFSET = 3


# -----------------------------------------------------------------

# NEW: Function to draw the static header text
def draw_header_text(screen, font_header):
    header_text = "What are your interests?"

    # Use a slightly brighter color for the header
    header_color = (200, 200, 200)

    text_surface = font_header.render(header_text, True, header_color)

    # Position it near the top of the window
    text_rect = text_surface.get_rect(midtop=(WIDTH // 2, 30))
    screen.blit(text_surface, text_rect)


# Drawing
def draw_circle(surface, volume, frame, is_recording):
    num_points = 120
    points_inner = []
    points_outer = []

    volume_effect = volume * 50 if is_recording else 0

    for i in range(num_points):
        angle = 2 * np.pi * i / num_points

        # Calculate the dynamic radius
        r_dynamic = BASE_RADIUS + np.sin(angle * 6 + frame * 0.1) * 10 + volume_effect

        # Determine inner and outer radii based on the new offset
        r_inner = r_dynamic - THICKNESS_OFFSET
        r_outer = r_dynamic + THICKNESS_OFFSET

        # Inner Points
        x_inner = WIDTH // 2 + r_inner * np.cos(angle)
        y_inner = HEIGHT // 2 + r_inner * np.sin(angle)
        points_inner.append((x_inner, y_inner))

        # Outer Points
        x_outer = WIDTH // 2 + r_outer * np.cos(angle)
        y_outer = HEIGHT // 2 + r_outer * np.sin(angle)
        points_outer.append((x_outer, y_outer))

    color_mix = [
        int(COLOR1[i] + (COLOR2[i] - COLOR1[i]) * abs(np.sin(frame * 0.02)))
        for i in range(3)
    ]

    # 1. Create a combined list of points for the filled polygon (outer ring + reversed inner ring)
    # Reversing the inner points ensures the polygon connects correctly without crossing lines.
    polygon_points = points_outer + points_inner[::-1]

    # 2. Draw the filled polygon (the "thickness")
    pygame.draw.polygon(surface, color_mix, polygon_points)

    # 3. Draw an anti-aliased line over the outer and inner edges for smoothness (optional, but looks better)
    pygame.draw.aalines(surface, color_mix, True, points_outer, 1)
    pygame.draw.aalines(surface, color_mix, True, points_inner, 1)


def draw_status_text(screen, frame, color_mix, font_status):
    global APP_STATE, STATUS_EXPIRY_TIME

    if APP_STATE in ["LISTENING", "THINKING", "ERROR"]:
        status_message = ""
        status_color = color_mix
        current_font = font_status

        if APP_STATE == "LISTENING":
            status_message = "LISTENING..."
            pulse_scale = int(np.sin(frame * 0.1) * 3)
            current_font = pygame.font.SysFont('calibri', 17 + pulse_scale)

        elif APP_STATE == "THINKING":
            status_message = "THINKING..."

        elif APP_STATE == "ERROR" and frame < STATUS_EXPIRY_TIME:
            status_message = "❌ ERROR!"
            status_color = (255, 50, 50)
        else:
            APP_STATE = None

        if APP_STATE:
            status_surface = current_font.render(status_message, True, status_color)
            status_rect = status_surface.get_rect(center=(WIDTH // 2, HEIGHT // 2))
            screen.blit(status_surface, status_rect)


# NEW: Function to draw the raw transcribed text (above the interests text)
def draw_transcription_text(screen, frame, color_mix, font_main):
    global TRANSCRIPTION_TEXT, DISPLAY_EXPIRY_TIME

    if TRANSCRIPTION_TEXT and frame < DISPLAY_EXPIRY_TIME:
        text_surface = font_main.render(TRANSCRIPTION_TEXT, True, color_mix)
        # Position it slightly above the result text
        text_rect = text_surface.get_rect(midbottom=(WIDTH // 2, HEIGHT - 45))
        screen.blit(text_surface, text_rect)
    else:
        TRANSCRIPTION_TEXT = ""


# MODIFIED: Function to draw the interest tags/status message (at the very bottom)
def draw_result_text(screen, frame, color_mix, font_main):
    global DISPLAY_TEXT

    if DISPLAY_TEXT and frame < DISPLAY_EXPIRY_TIME:
        text_surface = font_main.render(DISPLAY_TEXT, True, color_mix)
        # Position it at the very bottom
        text_rect = text_surface.get_rect(midbottom=(WIDTH // 2, HEIGHT - 20))
        screen.blit(text_surface, text_rect)
    else:
        DISPLAY_TEXT = ""


# Utility for Click Area Check (No longer used for input, but kept for context of circle draw)
def is_in_record_area(pos):
    center_x, center_y = WIDTH // 2, HEIGHT // 2
    mouse_x, mouse_y = pos
    distance = np.sqrt((mouse_x - center_x) ** 2 + (mouse_y - center_y) ** 2)
    return distance <= RECORD_AREA_RADIUS


# Playback Logic
def play_last_audio():
    # This function is called for quick taps (now quick space bar press)
    if APP_STATE is not None or not LAST_AUDIO_PATH or not os.path.exists(LAST_AUDIO_PATH):
        return

    if pygame.mixer.get_busy():
        pygame.mixer.stop()

    try:
        pygame.mixer.music.load(LAST_AUDIO_PATH)
        pygame.mixer.music.play()
        print(f"▶️ Playing back audio from: {LAST_AUDIO_PATH}")
    except pygame.error as e:
        print(f"❌ Playback Error: {e}")


def play_audio_outside_area(mouse_pos):
    # This function is called for taps OUTSIDE the center area (left for mouse click outside the circle)
    if APP_STATE is not None or not LAST_AUDIO_PATH or not os.path.exists(LAST_AUDIO_PATH):
        return

    # Restrict playback to a general center area, excluding bottom text
    x, y = mouse_pos
    if (WIDTH * 0.25 < x < WIDTH * 0.75 and
            HEIGHT * 0.25 < y < HEIGHT * 0.75):

        if pygame.mixer.get_busy():
            pygame.mixer.stop()

        try:
            pygame.mixer.music.load(LAST_AUDIO_PATH)
            pygame.mixer.music.play()
            print(f"▶️ Playing back audio from: {LAST_AUDIO_PATH}")
        except pygame.error as e:
            print(f"❌ Playback Error: {e}")


# MODIFIED: Event Handling
def handle_input_events(events):
    global running, recording, space_down_time, is_space_down
    for event in events:
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            running = False

        # --- KEYBOARD LOGIC (Space Bar) ---
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
            # 1. Key Down (Start tracking)
            if not recording and not is_space_down:
                # Record time and intent to record, DO NOT start recording yet
                space_down_time = time.time()
                is_space_down = True

        elif event.type == pygame.KEYUP and event.key == pygame.K_SPACE:
            # 2. Key Up (Stop tracking/playback/recording)
            if is_space_down:
                # Calculate the duration of the press
                duration_ms = (time.time() - space_down_time) * 1000

                # Reset the intent flag
                is_space_down = False

                if recording:
                    # If recording was active, stop it immediately regardless of duration
                    stop_recording()
                elif duration_ms < HOLD_THRESHOLD_MS:
                    # Quick tap (short press): Playback
                    play_last_audio()
                else:
                    # Button was held down past threshold, but recording never started (e.g., if we were in THINKING state)
                    pass

        # --- MOUSE LOGIC (For playback outside the circle - kept original functionality) ---
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if not recording and not is_in_record_area(event.pos):
                # Click outside the circle: execute playback immediately
                play_audio_outside_area(event.pos)

    return running


# NEW: Continuous Check for Hold Duration to START recording
def check_keyboard_state():
    global recording, space_down_time, is_space_down

    # Check if a press started and we haven't started recording yet
    if is_space_down and not recording and APP_STATE is None:
        elapsed_time_ms = (time.time() - space_down_time) * 1000

        if elapsed_time_ms >= HOLD_THRESHOLD_MS:
            # The hold threshold has been passed, now start recording
            start_recording()


# AI Result Check (MODIFIED to unpack the tuple result)
def check_ai_results(frame):
    global APP_STATE, DISPLAY_TEXT, TRANSCRIPTION_TEXT, DISPLAY_EXPIRY_TIME, STATUS_EXPIRY_TIME
    try:
        # NEW: Unpack the tuple: (raw_transcription, interests_or_status_message)
        new_transcript, new_status_text = result_q.get_nowait()

        if new_transcript or new_status_text:
            if APP_STATE == "THINKING":
                APP_STATE = None

            if new_status_text.startswith("ERROR:"):
                APP_STATE = "ERROR"
                DISPLAY_TEXT = new_status_text.replace("ERROR: ", "")  # "Transcription failed."
                TRANSCRIPTION_TEXT = ""  # Clear the transcript on error
                STATUS_EXPIRY_TIME = frame + STATUS_DISPLAY_DURATION
            else:
                TRANSCRIPTION_TEXT = new_transcript  # NEW: Set the raw transcription
                DISPLAY_TEXT = new_status_text  # Set the Interests/No interests message
                DISPLAY_EXPIRY_TIME = frame + TEXT_DISPLAY_DURATION

    except queue.Empty:
        pass
    except NameError:
        pass


# Main Game Loop
def main():
    global DISPLAY_TEXT, TRANSCRIPTION_TEXT, DISPLAY_EXPIRY_TIME, running, APP_STATE, STATUS_EXPIRY_TIME, LAST_AUDIO_PATH

    multiprocessing.set_start_method('spawn', force=True)
    pygame.init()

    # Initialize mixer for sound playback
    pygame.mixer.init(SAMPLE_RATE, -16, 1)

    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Prototype")
    clock = pygame.time.Clock()

    # Font Setup
    BASE_FONT_SIZE = 15
    FONT_NAME = 'calibri'

    try:
        font_main = pygame.font.SysFont(FONT_NAME, BASE_FONT_SIZE)
        font_status = pygame.font.SysFont(FONT_NAME, 17)
        # NEW: Font for the header text
        font_header = pygame.font.SysFont(FONT_NAME, 20, bold=True)
    except:
        font_main = pygame.font.SysFont(pygame.font.get_default_font(), BASE_FONT_SIZE)
        font_status = pygame.font.SysFont(pygame.font.get_default_font(), 17)
        # NEW: Font for the header text fallback
        font_header = pygame.font.SysFont(pygame.font.get_default_font(), 20, bold=True)

    global running
    running = True

    threading.Thread(target=start_audio_stream, daemon=True).start()

    frame = 0

    while running:
        # 1. Input Check (Sets the state flags)
        running = handle_input_events(pygame.event.get())
        if not running:
            break

        # 1b. Check Hold Time (Decides if recording should START based on space bar hold)
        check_keyboard_state()

        # 2. Check for AI Results
        check_ai_results(frame)

        # 3. DRAWING
        screen.fill(BG_COLOR)

        # NEW: Draw the static header
        draw_header_text(screen, font_header)

        color_mix = [
            int(COLOR1[i] + (COLOR2[i] - COLOR1[i]) * abs(np.sin(frame * 0.02)))
            for i in range(3)
        ]

        draw_circle(screen, min(volume_level, 3.0), frame, recording)
        draw_status_text(screen, frame, color_mix, font_status)

        # Draw the transcription text
        draw_transcription_text(screen, frame, color_mix, font_main)

        draw_result_text(screen, frame, color_mix, font_main)

        pygame.display.flip()
        frame += 1
        clock.tick(FPS)

    # Cleanup
    if LAST_AUDIO_PATH and os.path.exists(LAST_AUDIO_PATH):
        os.remove(LAST_AUDIO_PATH)

    result_q.close()
    result_q.join_thread()
    pygame.quit()


if __name__ == "__main__":
    main()