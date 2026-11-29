"""
Air Keyboard — Dwell-to-type virtual keyboard.
HOW TO USE: Point your index finger at a key and hold still for 1 second → it types.
Press Q to quit.

Requirements:
    pip install opencv-python mediapipe
"""

import cv2
import mediapipe as mp
import math
import sys
import time

# ── Window size ──────────────────────────────────────────────────
W, H = 1280, 720

# ── Palette (BGR) ────────────────────────────────────────────────
BG          = (22, 18, 16)
KEY_IDLE    = (38, 33, 30)
KEY_DWELL   = (50, 44, 40)
KEY_FLASH   = (70, 210, 110)      # green confirmation
BORDER_IDLE = (70, 65, 60)
BORDER_HOV  = (100, 210, 255)     # cyan-white
ACCENT      = (80, 190, 255)
TEXT_IDLE   = (190, 180, 170)
TEXT_HOV    = (255, 255, 255)
TEXT_FLASH  = (10, 10, 10)
WHITE       = (255, 255, 255)
DIM         = (90, 85, 80)

FONT  = cv2.FONT_HERSHEY_SIMPLEX
FONTB = cv2.FONT_HERSHEY_DUPLEX

# ── Key geometry ─────────────────────────────────────────────────
KW, KH, GAP = 92, 80, 10

# ── Dwell settings ───────────────────────────────────────────────
DWELL_SEC   = 0.85    # seconds to hold before firing
COOLDOWN    = 0.40    # seconds before same key can fire again
FLASH_DUR   = 0.20    # green flash duration
MOVE_THRESH = 18      # px — movement > this resets dwell timer


# ════════════════════════════════════════════════════════════════
class Key:
    def __init__(self, x, y, label, display=None, w=KW, h=KH):
        self.x, self.y   = x, y
        self.w, self.h   = w, h
        self.label       = label
        self.display     = display or label
        self.hover_t     = 0.0       # 0..1 smooth hover animation
        self.dwell_start = None      # when hover began (stable)
        self.flash_at    = 0.0
        self.cooldown_at = 0.0

    def hit(self, px, py):
        return self.x < px < self.x + self.w and self.y < py < self.y + self.h

    def dwell_progress(self):
        if self.dwell_start is None:
            return 0.0
        return min(1.0, (time.time() - self.dwell_start) / DWELL_SEC)


# ════════════════════════════════════════════════════════════════
def build_keys():
    rows = [
        list("QWERTYUIOP"),
        list("ASDFGHJKL") + ["⌫"],
        list("ZXCVBNM")   + ["SPACE", "CLR"],
    ]
    offsets_x = [0, (KW + GAP) // 2, KW + GAP]
    ox = (W - (10 * (KW + GAP) - GAP)) // 2
    oy = 210

    keys = []
    for r, row in enumerate(rows):
        cx = ox + offsets_x[r]
        cy = oy + r * (KH + GAP)
        for ch in row:
            if ch == "SPACE":
                sw = KW * 3 + GAP * 2
                keys.append(Key(cx, cy, " ", "SPACE", sw, KH))
                cx += sw + GAP
            elif ch == "CLR":
                sw = KW * 2 + GAP
                keys.append(Key(cx, cy, "CLEAR", "CLEAR", sw, KH))
                cx += sw + GAP
            else:
                keys.append(Key(cx, cy, ch))
                cx += KW + GAP
    return keys


# ── Drawing helpers ──────────────────────────────────────────────
def lerp(a, b, t):      return int(a + (b - a) * t)
def lc(c1, c2, t):      return (lerp(c1[0],c2[0],t), lerp(c1[1],c2[1],t), lerp(c1[2],c2[2],t))

def rrect(img, x, y, w, h, r, color, thick=-1):
    """Rounded rectangle, filled or outlined."""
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


def draw_key(layer, key):
    now  = time.time()
    t    = key.hover_t
    dp   = key.dwell_progress()
    flash = (now - key.flash_at) < FLASH_DUR
    r    = 9

    # Background colour
    if flash:
        bg, tc, bc, bw = KEY_FLASH, TEXT_FLASH, KEY_FLASH, 2
    elif t > 0:
        bg = lc(KEY_IDLE, KEY_DWELL, t)
        tc = lc(TEXT_IDLE, TEXT_HOV, t)
        bc = lc(BORDER_IDLE, BORDER_HOV, t)
        bw = 2
    else:
        bg, tc, bc, bw = KEY_IDLE, TEXT_IDLE, BORDER_IDLE, 1

    rrect(layer, key.x, key.y, key.w, key.h, r, bg)
    rrect(layer, key.x, key.y, key.w, key.h, r, bc, bw)

    # Dwell progress arc drawn inside key
    if dp > 0 and not flash:
        cx = key.x + key.w // 2
        cy = key.y + key.h // 2
        radius = min(key.w, key.h) // 2 - 6
        angle  = int(360 * dp)
        # Background circle
        cv2.ellipse(layer, (cx,cy), (radius,radius), -90, 0, 360, BORDER_IDLE, 2)
        # Progress arc
        arc_color = lc(ACCENT, KEY_FLASH, dp)
        cv2.ellipse(layer, (cx,cy), (radius,radius), -90, 0, angle, arc_color, 3)

    # Label text
    fs  = 0.56 if len(key.display) == 1 else 0.42
    thk = 2 if t > 0.5 or flash else 1
    ts, _ = cv2.getTextSize(key.display, FONTB, fs, thk)
    tx = key.x + (key.w - ts[0]) // 2
    ty = key.y + (key.h + ts[1]) // 2
    cv2.putText(layer, key.display, (tx, ty), FONTB, fs, tc, thk, cv2.LINE_AA)


def draw_output_box(layer, text):
    bx, by, bw, bh = 55, 28, W-110, 130
    rrect(layer, bx, by, bw, bh, 12, BG)
    rrect(layer, bx, by, bw, bh, 12, BORDER_IDLE, 1)
    cv2.line(layer, (bx+12, by), (bx+bw-12, by), ACCENT, 2)
    cv2.putText(layer, "OUTPUT", (bx+16, by+22), FONT, 0.38, ACCENT, 1, cv2.LINE_AA)

    blink  = "_" if int(time.time()*2)%2==0 else " "
    shown  = (text if text else "") + blink
    if len(shown) > 50:
        shown = "…" + shown[-49:]
    cv2.putText(layer, shown, (bx+16, by+92), FONTB, 1.1, WHITE, 2, cv2.LINE_AA)


def draw_pointer(frame, ix, iy):
    """Simple clean pointer — just a dot + crosshair."""
    cv2.circle(frame, (ix, iy), 14, ACCENT, 2, cv2.LINE_AA)
    cv2.circle(frame, (ix, iy),  4, WHITE,  -1, cv2.LINE_AA)
    cv2.line(frame, (ix-20, iy), (ix-16, iy), ACCENT, 1, cv2.LINE_AA)
    cv2.line(frame, (ix+16, iy), (ix+20, iy), ACCENT, 1, cv2.LINE_AA)
    cv2.line(frame, (ix, iy-20), (ix, iy-16), ACCENT, 1, cv2.LINE_AA)
    cv2.line(frame, (ix, iy+16), (ix, iy+20), ACCENT, 1, cv2.LINE_AA)


def draw_footer(frame, hand_on):
    fy = H - 34
    if hand_on:
        msg   = "Point at a key and HOLD to type"
        color = ACCENT
    else:
        msg   = "Show your index finger to the camera"
        color = DIM
    cv2.putText(frame, msg,       (60,    fy), FONT, 0.42, color, 1, cv2.LINE_AA)
    cv2.putText(frame, "Q  quit", (W-90,  fy), FONT, 0.38, DIM,   1, cv2.LINE_AA)


def draw_dwell_hint(frame, key):
    """Show 'Hold...' label above the hovered key."""
    dp = key.dwell_progress()
    if dp <= 0 or dp >= 1.0:
        return
    label = f"Hold {int((1-dp)*DWELL_SEC*10)/10:.1f}s"
    ts, _ = cv2.getTextSize(label, FONT, 0.5, 1)
    tx = key.x + (key.w - ts[0]) // 2
    ty = key.y - 10
    cv2.putText(frame, label, (tx, ty), FONT, 0.5, ACCENT, 1, cv2.LINE_AA)


# ════════════════════════════════════════════════════════════════
class AirKeyboard:
    def __init__(self):
        self.typed   = ""
        self.keys    = build_keys()

        # Dwell tracking
        self.prev_ix = 0
        self.prev_iy = 0
        self.stable_since = None   # when pointer stopped moving

        self.mp_hands = mp.solutions.hands
        self.tracker  = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )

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

            # Darken camera feed
            dark = frame.copy()
            cv2.rectangle(dark, (0,0), (W,H), BG, -1)
            cv2.addWeighted(dark, 0.60, frame, 0.40, 0, frame)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = self.tracker.process(rgb)

            ix = iy = 0
            hand_on = False

            if results.multi_hand_landmarks:
                hand_on = True
                lm  = results.multi_hand_landmarks[0].landmark
                tip = lm[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
                ix  = int(tip.x * W)
                iy  = int(tip.y * H)

            now = time.time()

            # ── Dwell / stability logic ──────────────────────────
            if hand_on:
                moved = math.hypot(ix - self.prev_ix, iy - self.prev_iy)
                if moved > MOVE_THRESH:
                    self.stable_since = now
                    # Reset dwell on all keys when pointer moves
                    for k in self.keys:
                        k.dwell_start = None
                else:
                    if self.stable_since is None:
                        self.stable_since = now

                self.prev_ix, self.prev_iy = ix, iy

                for key in self.keys:
                    hovered = key.hit(ix, iy)
                    # Smooth hover animation
                    key.hover_t = min(1.0, key.hover_t + 0.25) if hovered \
                                  else max(0.0, key.hover_t - 0.25)

                    if hovered:
                        # Start dwell timer only when pointer is stable
                        if key.dwell_start is None and \
                           self.stable_since and (now - self.stable_since) > 0.05:
                            key.dwell_start = now

                        # Fire when dwell completes + cooldown elapsed
                        if key.dwell_progress() >= 1.0 and \
                           (now - key.cooldown_at) > COOLDOWN:
                            key.flash_at    = now
                            key.cooldown_at = now
                            key.dwell_start = None   # reset so it won't keep firing
                            self._activate(key)
                    else:
                        key.dwell_start = None
            else:
                self.stable_since = None
                for k in self.keys:
                    k.hover_t     = max(0.0, k.hover_t - 0.25)
                    k.dwell_start = None

            # ── Render ──────────────────────────────────────────
            hud = frame.copy()
            draw_output_box(hud, self.typed)
            hovered_key = None
            for key in self.keys:
                draw_key(hud, key)
                if hand_on and key.hit(ix, iy):
                    hovered_key = key
            cv2.addWeighted(hud, 0.90, frame, 0.10, 0, frame)

            if hand_on:
                draw_pointer(frame, ix, iy)
                if hovered_key:
                    draw_dwell_hint(frame, hovered_key)

            draw_footer(frame, hand_on)

            cv2.imshow("Air Keyboard", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

    def _activate(self, key):
        if key.label == "⌫":
            self.typed = self.typed[:-1]
        elif key.label == "CLEAR":
            self.typed = ""
        else:
            self.typed += key.label


if __name__ == "__main__":
    AirKeyboard().run()