"""
Air Keyboard — Dwell-to-type virtual keyboard with extras.

CONTROLS
  - Point your index finger at a key and hold still to type (dwell).
  - Left hand (optional) = modifiers: hold over SHIFT/CTRL zone to toggle.
  - Hover a suggestion chip to autocomplete the current word.
  - Hover COPY to copy output to clipboard.
  - Hover MIC to toggle voice dictation mode.
  - Hover 123 to toggle the number/symbol layer.
  - Drag the on-screen DWELL slider to change hold time.
  - Press Q to quit.

INSTALL
  pip install opencv-python mediapipe pyperclip

  Voice dictation (optional):
    macOS:    brew install portaudio && pip install SpeechRecognition pyaudio
    Linux:    sudo apt install portaudio19-dev && pip install SpeechRecognition pyaudio
    Windows:  pip install SpeechRecognition pyaudio
  Voice dictation also requires an internet connection (uses Google's
  free speech API) and a working microphone the OS has granted access to.

  Clipboard (optional, COPY key):
    pyperclip works out of the box on macOS/Windows.
    On Linux it needs a system clipboard tool — install ONE of:
      sudo apt install xclip
      sudo apt install xsel
    If neither pyperclip nor xclip/xsel is found, COPY prints the text
    to the console instead, and the on-screen banner will say so.

TROUBLESHOOTING
  - MIC shows "No microphone found": check OS privacy settings have
    granted this terminal/IDE microphone access, and that a mic is
    actually connected.
  - MIC shows "Recognition service error": no internet connection, or
    the Google speech API is temporarily unreachable.
  - COPY shows "No clipboard tool found": install xclip (see above).
"""

import cv2
import mediapipe as mp
import math
import sys
import time
import threading

# Optional deps — degrade gracefully if missing
try:
    import pyperclip
    HAS_CLIPBOARD = True
except ImportError:
    HAS_CLIPBOARD = False

try:
    import speech_recognition as sr
    HAS_VOICE = True
except ImportError:
    HAS_VOICE = False


# ════════════════════════════════════════════════════════════════
# CONSTANTS
# ════════════════════════════════════════════════════════════════

W, H = 1280, 720

BG          = (22, 18, 16)
KEY_IDLE    = (38, 33, 30)
KEY_DWELL   = (50, 44, 40)
KEY_FLASH   = (70, 210, 110)
KEY_ACTIVE  = (70, 150, 230)      # toggled modifier / active state
BORDER_IDLE = (70, 65, 60)
BORDER_HOV  = (100, 210, 255)
ACCENT      = (80, 190, 255)
TEXT_IDLE   = (190, 180, 170)
TEXT_HOV    = (255, 255, 255)
TEXT_FLASH  = (10, 10, 10)
WHITE       = (255, 255, 255)
DIM         = (90, 85, 80)
PURPLE      = (220, 130, 230)     # left-hand / suggestion accent

FONT  = cv2.FONT_HERSHEY_SIMPLEX
FONTB = cv2.FONT_HERSHEY_DUPLEX

KW, KH, GAP = 88, 74, 9

DWELL_MIN, DWELL_MAX, DWELL_DEFAULT = 0.3, 2.0, 0.85
COOLDOWN  = 0.40
FLASH_DUR = 0.20
MOVE_THRESH = 18

# Small built-in word list for prediction (kept short and dependency-free)
WORD_LIST = [
    "the","and","you","that","have","for","not","with","this","but",
    "his","from","they","say","her","she","will","one","all","would",
    "there","their","what","out","about","who","get","which","when","make",
    "can","like","time","just","know","take","people","into","year","your",
    "good","some","could","them","see","other","than","then","now","look",
    "only","come","its","over","think","also","back","after","use","two",
    "how","our","work","first","well","way","even","new","want","because",
    "any","these","give","day","most","hello","thanks","please","great","help",
]


# ════════════════════════════════════════════════════════════════
# KEY MODEL
# ════════════════════════════════════════════════════════════════

class Key:
    def __init__(self, x, y, label, display=None, w=KW, h=KH, kind="char"):
        self.x, self.y   = x, y
        self.w, self.h   = w, h
        self.label       = label
        self.display     = display or label
        self.kind        = kind        # char | action | modifier | suggestion
        self.hover_t     = 0.0
        self.dwell_start = None
        self.flash_at    = 0.0
        self.cooldown_at = 0.0
        self.toggled     = False       # for modifiers (shift/ctrl) and mic

    def hit(self, px, py):
        return self.x < px < self.x + self.w and self.y < py < self.y + self.h

    def dwell_progress(self, dwell_sec):
        if self.dwell_start is None:
            return 0.0
        return min(1.0, (time.time() - self.dwell_start) / dwell_sec)


class Particle:
    """Tiny burst dot for the keypress visual effect."""
    __slots__ = ("x","y","vx","vy","born","color")
    def __init__(self, x, y, vx, vy, color):
        self.x, self.y, self.vx, self.vy = x, y, vx, vy
        self.born = time.time()
        self.color = color

    def alive(self):
        return (time.time() - self.born) < 0.45


# ════════════════════════════════════════════════════════════════
# LAYOUT BUILDERS
# ════════════════════════════════════════════════════════════════

def build_letter_keys():
    rows = [
        list("QWERTYUIOP"),
        list("ASDFGHJKL") + ["⌫"],
        list("ZXCVBNM")   + ["SPACE", "CLR"],
    ]
    offsets_x = [0, (KW + GAP) // 2, KW + GAP]
    ox = (W - (10 * (KW + GAP) - GAP)) // 2
    oy = 290

    keys = []
    for r, row in enumerate(rows):
        cx = ox + offsets_x[r]
        cy = oy + r * (KH + GAP)
        for ch in row:
            if ch == "SPACE":
                sw = KW * 3 + GAP * 2
                keys.append(Key(cx, cy, " ", "SPACE", sw, KH, "action"))
                cx += sw + GAP
            elif ch == "CLR":
                sw = KW * 2 + GAP
                keys.append(Key(cx, cy, "CLEAR", "CLEAR", sw, KH, "action"))
                cx += sw + GAP
            elif ch == "⌫":
                keys.append(Key(cx, cy, "⌫", "⌫", KW, KH, "action"))
                cx += KW + GAP
            else:
                keys.append(Key(cx, cy, ch, kind="char"))
                cx += KW + GAP
    return keys, ox, oy


def build_symbol_keys(ox, oy):
    """Number/symbol layer — same footprint as letters, toggled via 123 key."""
    rows = [
        list("1234567890"),
        list("!@#$%^&*()") ,
        list("-_=+/?.,;:") + ["SPACE", "CLR"],
    ]
    offsets_x = [0, 0, 0]
    keys = []
    for r, row in enumerate(rows[:2]):
        cx = ox
        cy = oy + r * (KH + GAP)
        for ch in row:
            keys.append(Key(cx, cy, ch, kind="char"))
            cx += KW + GAP
    # third row: punctuation + space + clear
    cx = ox
    cy = oy + 2 * (KH + GAP)
    for ch in rows[2][:-2]:
        keys.append(Key(cx, cy, ch, kind="char"))
        cx += KW + GAP
    sw = KW * 3 + GAP * 2
    keys.append(Key(cx, cy, " ", "SPACE", sw, KH, "action")); cx += sw + GAP
    sw2 = KW * 2 + GAP
    keys.append(Key(cx, cy, "CLEAR", "CLEAR", sw2, KH, "action"))
    return keys


def build_top_bar(ox, oy):
    """Modifier + utility row above the main keyboard: SHIFT, CTRL, 123, MIC, COPY."""
    bar_y = oy - KH - GAP - 8
    bw = 130
    gap = 12
    labels = [
        ("SHIFT", "modifier"),
        ("CTRL",  "modifier"),
        ("123",   "action"),
        ("MIC",   "action"),
        ("COPY",  "action"),
    ]
    total_w = len(labels) * bw + (len(labels)-1) * gap
    start_x = (W - total_w) // 2
    keys = []
    for i, (lbl, kind) in enumerate(labels):
        x = start_x + i * (bw + gap)
        keys.append(Key(x, bar_y, lbl, lbl, bw, 48, kind))
    return keys


def build_dwell_slider():
    """Returns slider geometry dict; drawn/handled separately from Key grid."""
    sx, sy, sw, sh = W - 230, H - 160, 170, 18
    return {"x": sx, "y": sy, "w": sw, "h": sh}


# ════════════════════════════════════════════════════════════════
# DRAW HELPERS
# ════════════════════════════════════════════════════════════════

def lerp(a, b, t): return int(a + (b - a) * t)
def lc(c1, c2, t): return (lerp(c1[0],c2[0],t), lerp(c1[1],c2[1],t), lerp(c1[2],c2[2],t))

def rrect(img, x, y, w, h, r, color, thick=-1):
    if thick == -1:
        cv2.rectangle(img, (x+r, y),   (x+w-r, y+h), color, -1)
        cv2.rectangle(img, (x,   y+r), (x+w,   y+h-r), color, -1)
        for cx, cy in [(x+r,y+r),(x+w-r,y+r),(x+r,y+h-r),(x+w-r,y+h-r)]:
            cv2.circle(img, (cx,cy), r, color, -1)
    else:
        cv2.rectangle(img, (x+r, y),   (x+w-r, y),   color, thick)
        cv2.rectangle(img, (x+r, y+h), (x+w-r, y+h), color, thick)
        cv2.rectangle(img, (x,   y+r), (x,   y+h-r), color, thick)
        cv2.rectangle(img, (x+w, y+r), (x+w, y+h-r), color, thick)
        for cx, cy in [(x+r,y+r),(x+w-r,y+r),(x+r,y+h-r),(x+w-r,y+h-r)]:
            cv2.ellipse(img, (cx,cy), (r,r), 0, 0, 360, color, thick)


def draw_key(layer, key, dwell_sec):
    now  = time.time()
    t    = key.hover_t
    dp   = key.dwell_progress(dwell_sec)
    flash = (now - key.flash_at) < FLASH_DUR
    r    = 8

    if flash:
        bg, tc, bc, bw = KEY_FLASH, TEXT_FLASH, KEY_FLASH, 2
    elif key.toggled:
        bg, tc, bc, bw = KEY_ACTIVE, WHITE, KEY_ACTIVE, 2
    elif t > 0:
        bg = lc(KEY_IDLE, KEY_DWELL, t)
        tc = lc(TEXT_IDLE, TEXT_HOV, t)
        bc = lc(BORDER_IDLE, BORDER_HOV, t)
        bw = 2
    else:
        bg, tc, bc, bw = KEY_IDLE, TEXT_IDLE, BORDER_IDLE, 1

    rrect(layer, key.x, key.y, key.w, key.h, r, bg)
    rrect(layer, key.x, key.y, key.w, key.h, r, bc, bw)

    if dp > 0 and not flash:
        cx, cy = key.x + key.w//2, key.y + key.h//2
        radius = min(key.w, key.h)//2 - 6
        angle  = int(360 * dp)
        cv2.ellipse(layer, (cx,cy), (radius,radius), -90, 0, 360, BORDER_IDLE, 2)
        arc_color = lc(ACCENT, KEY_FLASH, dp)
        cv2.ellipse(layer, (cx,cy), (radius,radius), -90, 0, angle, arc_color, 3)

    fs  = 0.52 if len(key.display) == 1 else 0.38
    thk = 2 if t > 0.5 or flash or key.toggled else 1
    ts, _ = cv2.getTextSize(key.display, FONTB, fs, thk)
    tx = key.x + (key.w - ts[0]) // 2
    ty = key.y + (key.h + ts[1]) // 2
    cv2.putText(layer, key.display, (tx, ty), FONTB, fs, tc, thk, cv2.LINE_AA)


def draw_output_box(layer, text, wpm):
    bx, by, bw, bh = 55, 28, W-110, 110
    rrect(layer, bx, by, bw, bh, 12, BG)
    rrect(layer, bx, by, bw, bh, 12, BORDER_IDLE, 1)
    cv2.line(layer, (bx+12, by), (bx+bw-12, by), ACCENT, 2)
    cv2.putText(layer, "OUTPUT", (bx+16, by+22), FONT, 0.36, ACCENT, 1, cv2.LINE_AA)
    cv2.putText(layer, f"{wpm} WPM", (bx+bw-100, by+22), FONT, 0.36, PURPLE, 1, cv2.LINE_AA)

    blink  = "_" if int(time.time()*2)%2==0 else " "
    shown  = (text if text else "") + blink
    if len(shown) > 50:
        shown = "…" + shown[-49:]
    cv2.putText(layer, shown, (bx+16, by+78), FONTB, 1.0, WHITE, 2, cv2.LINE_AA)


def draw_suggestions(layer, suggestions, oy_top):
    """Suggestion chips just above the letter grid."""
    if not suggestions:
        return []
    chip_h = 38
    y = oy_top - chip_h - 10
    x = (W - (len(suggestions) * 160 + (len(suggestions)-1) * 10)) // 2
    chips = []
    for word, hover_t, dwell_p in suggestions:
        cw = 150
        bg = lc((34,28,38), (60,46,64), hover_t)
        rrect(layer, x, y, cw, chip_h, 10, bg)
        rrect(layer, x, y, cw, chip_h, 10, PURPLE if hover_t>0 else (70,60,75), 2 if hover_t>0 else 1)
        if dwell_p > 0:
            fill_w = int(cw * dwell_p)
            rrect(layer, x, y+chip_h-4, fill_w, 4, 2, PURPLE)
        ts,_ = cv2.getTextSize(word, FONT, 0.45, 1)
        cv2.putText(layer, word, (x+(cw-ts[0])//2, y+chip_h//2+5), FONT, 0.45, WHITE, 1, cv2.LINE_AA)
        chips.append((x, y, cw, chip_h, word))
        x += cw + 10
    return chips


def draw_dwell_slider(layer, slider, dwell_sec, hover_t):
    x,y,w,h = slider["x"], slider["y"], slider["w"], slider["h"]
    cv2.putText(layer, "DWELL SPEED", (x, y-10), FONT, 0.36, DIM, 1, cv2.LINE_AA)
    rrect(layer, x, y, w, h, h//2, (34,30,28))
    pct = (dwell_sec - DWELL_MIN) / (DWELL_MAX - DWELL_MIN)
    fill_w = max(h, int(w * pct))
    color = lc(ACCENT, PURPLE, hover_t)
    rrect(layer, x, y, fill_w, h, h//2, color)
    rrect(layer, x, y, w, h, h//2, BORDER_IDLE, 1)
    cv2.putText(layer, f"{dwell_sec:.1f}s", (x+w+10, y+14), FONT, 0.4, WHITE, 1, cv2.LINE_AA)


def draw_pointer(frame, ix, iy, color=ACCENT):
    cv2.circle(frame, (ix, iy), 14, color, 2, cv2.LINE_AA)
    cv2.circle(frame, (ix, iy),  4, WHITE, -1, cv2.LINE_AA)
    for dx, dy in [(-20,0,),(16,0)]:
        cv2.line(frame, (ix+dx, iy), (ix+dx+4, iy), color, 1, cv2.LINE_AA)
    for dx, dy in [(0,-20),(0,16)]:
        cv2.line(frame, (ix, iy+dy), (ix, iy+dy+4), color, 1, cv2.LINE_AA)


def draw_dwell_hint(frame, key, dwell_sec):
    dp = key.dwell_progress(dwell_sec)
    if dp <= 0 or dp >= 1.0:
        return
    label = f"Hold {max(0,(1-dp)*dwell_sec):.1f}s"
    ts,_ = cv2.getTextSize(label, FONT, 0.5, 1)
    cv2.putText(frame, label, (key.x+(key.w-ts[0])//2, key.y-10), FONT, 0.5, ACCENT, 1, cv2.LINE_AA)


def draw_footer(frame, hand_on, voice):
    fy = H - 34
    msg = "Point at a key and HOLD to type" if hand_on else "Show your index finger to the camera"
    color = ACCENT if hand_on else DIM
    cv2.putText(frame, msg, (60, fy), FONT, 0.4, color, 1, cv2.LINE_AA)

    # Mic status line — shows listening state or the actual error
    if voice.enabled and voice.listening:
        cv2.putText(frame, "MIC LISTENING", (60, fy-22), FONT, 0.4, (90,220,255), 1, cv2.LINE_AA)
    elif voice.enabled and not voice.listening:
        cv2.putText(frame, "MIC STARTING...", (60, fy-22), FONT, 0.4, DIM, 1, cv2.LINE_AA)
    elif voice.error:
        cv2.putText(frame, f"MIC: {voice.error}", (60, fy-22), FONT, 0.38, (90,90,230), 1, cv2.LINE_AA)

    cv2.putText(frame, "Q  quit", (W-90, fy), FONT, 0.36, DIM, 1, cv2.LINE_AA)


def draw_clip_status(frame, status):
    if not status:
        return
    msg, ts = status
    age = time.time() - ts
    if age > 2.5:
        return
    alpha = 1.0 if age < 2.0 else (2.5 - age) / 0.5
    ts_size,_ = cv2.getTextSize(msg, FONTB, 0.5, 1)
    x = (W - ts_size[0]) // 2 - 16
    y = 195
    overlay = frame.copy()
    rrect(overlay, x, y-26, ts_size[0]+32, 38, 10, (40,90,60))
    cv2.addWeighted(overlay, alpha*0.9, frame, 1-alpha*0.9, 0, frame)
    cv2.putText(frame, msg, (x+16, y), FONTB, 0.5, WHITE, 1, cv2.LINE_AA)


def draw_particles(frame, particles):
    now = time.time()
    for p in particles:
        if not p.alive():
            continue
        age = now - p.born
        x = int(p.x + p.vx * age * 60)
        y = int(p.y + p.vy * age * 60)
        alpha = max(0.0, 1 - age/0.45)
        r = max(1, int(4 * alpha))
        cv2.circle(frame, (x,y), r, p.color, -1, cv2.LINE_AA)


# ════════════════════════════════════════════════════════════════
# VOICE DICTATION (runs in background thread, fails silently if unavailable)
# ════════════════════════════════════════════════════════════════

class VoiceListener:
    """
    Background voice dictation. Designed to never take down the app:
    - One bad phrase or timeout just loops again, it does NOT disable mic.
    - Real failures (no mic hardware, no internet) set self.error so the
      HUD can show *why* it's not working instead of failing silently.
    """
    def __init__(self):
        self.enabled   = False
        self.listening = False      # true once the mic thread is actually up
        self.text_out  = []
        self._thread   = None
        self._stop     = False
        self.available = HAS_VOICE
        self.error     = None

    def toggle(self):
        if not self.available:
            self.error = "SpeechRecognition/pyaudio not installed"
            return
        self.enabled = not self.enabled
        self.error = None
        if self.enabled:
            self._stop = False
            self._thread = threading.Thread(target=self._listen_loop, daemon=True)
            self._thread.start()
        else:
            self._stop = True
            self.listening = False

    def _listen_loop(self):
        try:
            r = sr.Recognizer()
            mic = sr.Microphone()
        except OSError as e:
            self.error = f"No microphone found ({e})"
            self.enabled = False
            return
        except Exception as e:
            self.error = f"Mic init failed ({e})"
            self.enabled = False
            return

        try:
            with mic as source:
                r.adjust_for_ambient_noise(source, duration=0.6)
        except Exception as e:
            self.error = f"Mic calibration failed ({e})"
            self.enabled = False
            return

        self.listening = True
        consecutive_errors = 0

        while not self._stop:
            try:
                with mic as source:
                    audio = r.listen(source, timeout=4, phrase_time_limit=6)
                phrase = r.recognize_google(audio)
                if phrase:
                    self.text_out.append(phrase + " ")
                consecutive_errors = 0
            except sr.WaitTimeoutError:
                continue                              # no speech yet — keep listening
            except sr.UnknownValueError:
                continue                              # heard noise, couldn't parse — keep listening
            except sr.RequestError as e:
                # Network/API problem — show it, but keep retrying a few times
                self.error = f"Recognition service error ({e})"
                consecutive_errors += 1
                if consecutive_errors > 3:
                    self.enabled = False
                    self.listening = False
                    return
                time.sleep(1)
            except Exception as e:
                self.error = f"Mic error ({e})"
                consecutive_errors += 1
                if consecutive_errors > 3:
                    self.enabled = False
                    self.listening = False
                    return

        self.listening = False

    def pop_text(self):
        if self.text_out:
            return self.text_out.pop(0)
        return None


# ════════════════════════════════════════════════════════════════
# WORD PREDICTION
# ════════════════════════════════════════════════════════════════

def current_word(text):
    if not text or text.endswith(" "):
        return ""
    return text.split(" ")[-1]

def get_suggestions(partial, limit=3):
    if not partial:
        return []
    partial_l = partial.lower()
    matches = [w for w in WORD_LIST if w.startswith(partial_l)]
    return matches[:limit]


# ════════════════════════════════════════════════════════════════
# MAIN APP
# ════════════════════════════════════════════════════════════════

class AirKeyboard:
    def __init__(self):
        self.typed = ""
        self.letter_keys, self.ox, self.oy = build_letter_keys()
        self.symbol_keys = build_symbol_keys(self.ox, self.oy)
        self.top_bar = build_top_bar(self.ox, self.oy)
        self.slider  = build_dwell_slider()

        self.symbol_mode = False
        self.shift_on    = False
        self.ctrl_on     = False
        self.dwell_sec   = DWELL_DEFAULT

        self.particles   = []
        self.voice = VoiceListener()
        self.clip_status = None   # (message, timestamp) shown briefly after COPY

        # WPM tracking
        self.char_timestamps = []

        # Right-hand (primary, types) tracking
        self.prev_ix, self.prev_iy = 0, 0
        self.stable_since = None

        # Slider drag state
        self.slider_dwell_start = None
        self.slider_hover_t = 0.0

        self.mp_hands = mp.solutions.hands
        self.tracker  = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,                 # track up to 2 hands now
            model_complexity=0,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )

    # ── active key set based on mode ──
    def active_keys(self):
        return self.symbol_keys if self.symbol_mode else self.letter_keys

    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        if not cap.isOpened():
            sys.exit("Cannot open webcam.")

        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)

            dark = frame.copy()
            cv2.rectangle(dark, (0,0), (W,H), BG, -1)
            cv2.addWeighted(dark, 0.60, frame, 0.40, 0, frame)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = self.tracker.process(rgb)

            ix = iy = 0
            lx = ly = 0
            hand_on = False
            left_hand_on = False

            if results.multi_hand_landmarks:
                handedness = results.multi_handedness if results.multi_handedness else []
                for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    label = "Right"
                    if i < len(handedness):
                        label = handedness[i].classification[0].label
                    lm = hand_landmarks.landmark
                    tip = lm[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
                    px, py = int(tip.x * W), int(tip.y * H)
                    # NOTE: frame is flipped, so MediaPipe's "Right" label
                    # corresponds to the user's right hand as seen on screen.
                    if label == "Left":
                        lx, ly = px, py
                        left_hand_on = True
                    else:
                        ix, iy = px, py
                        hand_on = True

            now = time.time()

            # Pull any new voice text in
            phrase = self.voice.pop_text()
            if phrase:
                self.typed += phrase
                self.char_timestamps.append(now)

            # ── Left hand: modifier zone (hover top-bar SHIFT/CTRL only) ──
            if left_hand_on:
                draw_pointer_later = True
                for key in self.top_bar:
                    if key.kind == "modifier" and key.hit(lx, ly):
                        if key.dwell_start is None:
                            key.dwell_start = now
                        if key.dwell_progress(self.dwell_sec) >= 1.0 and (now-key.cooldown_at) > COOLDOWN:
                            key.cooldown_at = now
                            key.flash_at = now
                            key.dwell_start = None
                            if key.label == "SHIFT":
                                self.shift_on = not self.shift_on
                            elif key.label == "CTRL":
                                self.ctrl_on = not self.ctrl_on
                    else:
                        key.dwell_start = None
                self.top_bar[0].toggled = self.shift_on
                self.top_bar[1].toggled = self.ctrl_on

            # ── Right hand: main dwell-to-type logic ──
            all_keys = self.active_keys() + self.top_bar

            suggestions = get_suggestions(current_word(self.typed)) if not self.symbol_mode else []
            sugg_chip_geom = []  # filled in during render

            if hand_on:
                moved = math.hypot(ix - self.prev_ix, iy - self.prev_iy)
                if moved > MOVE_THRESH:
                    self.stable_since = now
                    for k in all_keys:
                        k.dwell_start = None
                    self.slider_dwell_start = None
                else:
                    if self.stable_since is None:
                        self.stable_since = now
                self.prev_ix, self.prev_iy = ix, iy

                for key in all_keys:
                    if key.kind == "modifier":
                        continue  # left hand only
                    hovered = key.hit(ix, iy)
                    key.hover_t = min(1.0, key.hover_t+0.25) if hovered else max(0.0, key.hover_t-0.25)
                    if hovered:
                        if key.dwell_start is None and self.stable_since and (now-self.stable_since) > 0.05:
                            key.dwell_start = now
                        if key.dwell_progress(self.dwell_sec) >= 1.0 and (now-key.cooldown_at) > COOLDOWN:
                            key.flash_at = now
                            key.cooldown_at = now
                            key.dwell_start = None
                            self._activate(key)
                            self._spawn_particles(key.x+key.w//2, key.y+key.h//2)
                    else:
                        key.dwell_start = None

                # Slider drag-by-dwell: hovering anywhere on the bar adjusts in real time
                sx, sy, sw, sh = self.slider["x"], self.slider["y"], self.slider["w"], self.slider["h"]
                slider_hot = sx-10 < ix < sx+sw+10 and sy-14 < iy < sy+sh+14
                self.slider_hover_t = min(1.0, self.slider_hover_t+0.25) if slider_hot else max(0.0, self.slider_hover_t-0.25)
                if slider_hot:
                    pct = max(0.0, min(1.0, (ix - sx) / sw))
                    self.dwell_sec = DWELL_MIN + pct * (DWELL_MAX - DWELL_MIN)

            else:
                self.stable_since = None
                for k in all_keys:
                    k.hover_t = max(0.0, k.hover_t-0.25)
                    k.dwell_start = None
                self.slider_hover_t = max(0.0, self.slider_hover_t-0.25)

            # ── Render ──
            hud = frame.copy()
            wpm = self._calc_wpm()
            draw_output_box(hud, self.typed, wpm)

            for key in self.top_bar:
                if key.label == "MIC":
                    key.toggled = self.voice.enabled
                draw_key(hud, key, self.dwell_sec)
            for key in self.active_keys():
                draw_key(hud, key, self.dwell_sec)

            hovered_key = None
            for key in all_keys:
                if hand_on and key.kind != "modifier" and key.hit(ix, iy):
                    hovered_key = key
                if left_hand_on and key.kind == "modifier" and key.hit(lx, ly):
                    hovered_key = key

            # Suggestion chips (right hand only, letters mode)
            if not self.symbol_mode and suggestions:
                chip_h = 38
                y = self.oy - KH - GAP - 8 - chip_h - 10
                x0 = (W - (len(suggestions)*160 + (len(suggestions)-1)*10)) // 2
                cx = x0
                rendered = []
                for word in suggestions:
                    cw = 150
                    hit = hand_on and cx < ix < cx+cw and y < iy < y+chip_h
                    if hit:
                        if not hasattr(self, '_chip_dwell') or self._chip_dwell.get(word) is None:
                            if not hasattr(self, '_chip_dwell'):
                                self._chip_dwell = {}
                            self._chip_dwell[word] = now
                        dp = min(1.0, (now - self._chip_dwell.get(word, now)) / self.dwell_sec)
                        ht = 1.0
                    else:
                        if hasattr(self, '_chip_dwell'):
                            self._chip_dwell[word] = None
                        dp = 0.0
                        ht = 0.0
                    rendered.append((word, ht, dp))
                    if hit and dp >= 1.0:
                        self._accept_suggestion(word)
                        self._chip_dwell[word] = None
                    cx += cw + 10
                draw_suggestions(hud, rendered, self.oy - KH - GAP - 8)

            draw_dwell_slider(hud, self.slider, self.dwell_sec, self.slider_hover_t)

            cv2.addWeighted(hud, 0.90, frame, 0.10, 0, frame)

            if hand_on:
                draw_pointer(frame, ix, iy, ACCENT)
                if hovered_key:
                    draw_dwell_hint(frame, hovered_key, self.dwell_sec)
            if left_hand_on:
                draw_pointer(frame, lx, ly, PURPLE)

            self.particles = [p for p in self.particles if p.alive()]
            draw_particles(frame, self.particles)

            draw_footer(frame, hand_on, self.voice)
            draw_clip_status(frame, self.clip_status)

            cv2.imshow("Air Keyboard", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

    # ── Actions ──
    def _activate(self, key):
        if key.kind == "modifier":
            return
        lbl = key.label
        if lbl == "⌫":
            self.typed = self.typed[:-1]
        elif lbl == "CLEAR":
            self.typed = ""
        elif lbl == "123":
            self.symbol_mode = not self.symbol_mode
        elif lbl == "MIC":
            self.voice.toggle()
        elif lbl == "COPY":
            self._copy_to_clipboard()
        elif lbl == "SPACE":
            self.typed += " "
            self.char_timestamps.append(time.time())
        else:
            ch = lbl.upper() if self.shift_on else lbl
            self.typed += ch
            self.char_timestamps.append(time.time())
            if self.shift_on:
                self.shift_on = False
                self.top_bar[0].toggled = False

    def _accept_suggestion(self, word):
        parts = self.typed.split(" ")
        parts[-1] = word
        self.typed = " ".join(parts) + " "
        self.char_timestamps.append(time.time())

    def _copy_to_clipboard(self):
        """
        Try pyperclip first; if that backend isn't available (common on
        Linux without xclip/xsel installed), fall back to calling xclip
        or xsel directly via subprocess. Always sets self.clip_status so
        the HUD can show what actually happened.
        """
        text = self.typed
        if not text:
            self.clip_status = ("Nothing to copy", time.time())
            return

        if HAS_CLIPBOARD:
            try:
                pyperclip.copy(text)
                self.clip_status = ("Copied to clipboard", time.time())
                return
            except Exception:
                pass  # fall through to manual backends below

        import subprocess
        for cmd in (["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]):
            try:
                subprocess.run(cmd, input=text.encode(), check=True, timeout=2)
                self.clip_status = ("Copied to clipboard", time.time())
                return
            except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
                continue

        print("[Air Keyboard] No clipboard backend available. Text:", text)
        self.clip_status = ("No clipboard tool found — install xclip", time.time())

    def _spawn_particles(self, x, y):
        import random
        for _ in range(10):
            angle = random.uniform(0, 2*math.pi)
            speed = random.uniform(1, 3)
            self.particles.append(Particle(
                x, y, math.cos(angle)*speed, math.sin(angle)*speed, KEY_FLASH
            ))

    def _calc_wpm(self):
        now = time.time()
        self.char_timestamps = [t for t in self.char_timestamps if now - t < 10]
        chars = len(self.char_timestamps)
        words = chars / 5.0
        return round(words * 6)  # scale 10s window to per-minute


if __name__ == "__main__":
    if not HAS_CLIPBOARD:
        print("[Air Keyboard] pyperclip not found — COPY will print to console. Install with: pip install pyperclip")
    if not HAS_VOICE:
        print("[Air Keyboard] SpeechRecognition not found — MIC will be disabled. Install with: pip install SpeechRecognition pyaudio")
    AirKeyboard().run()