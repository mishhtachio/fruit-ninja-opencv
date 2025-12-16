import cv2
import mediapipe as mp
import math
import time
import random

UI_TEXT = (240, 240, 240)
UI_ACCENT = (255, 200, 0)
UI_SHADOW = (20, 20, 20)

SWIPE_DISTANCE = 40
SMOOTHING = 0.6
BLADE_SPEED_THRESHOLD = 800
BLADE_RADIUS = 12 

GRAVITY = 0.5
FRUIT_RADIUS = 25
SPAWN_INTERVAL = 1.2  

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)

cap = cv2.VideoCapture(0)


prev_x, prev_y = None, None
smooth_x, smooth_y = None, None
prev_time = time.time()

fruits = []
FRUIT_TYPES = [
    {"name": "apple",  "color": (255, 60, 60),  "radius": 22, "points": 1},
    {"name": "orange", "color": (255, 165, 0),  "radius": 24, "points": 2},
    {"name": "kiwi",   "color": (80, 200, 120), "radius": 20, "points": 3},
    {"name": "melon",  "color": (120, 220, 200), "radius": 28, "points": 4},
]
fruit_halves = []
juice_particles = []
last_spawn = time.time()
score = 0

def point_line_distance(px, py, x1, y1, x2, y2):
    # Distance from point P to line segment AB
    line_mag = math.hypot(x2 - x1, y2 - y1)
    if line_mag < 0.0001:
        return math.hypot(px - x1, py - y1)

    u = ((px - x1)*(x2 - x1) + (py - y1)*(y2 - y1)) / (line_mag**2)
    u = max(0, min(1, u))

    ix = x1 + u*(x2 - x1)
    iy = y1 + u*(y2 - y1)

    return math.hypot(px - ix, py - iy)


while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

   
    if results.multi_hand_landmarks:
        lm = results.multi_hand_landmarks[0].landmark

        raw_x = lm[8].x * w
        raw_y = lm[8].y * h

        if smooth_x is None:
            smooth_x, smooth_y = raw_x, raw_y
        else:
            smooth_x = smooth_x * SMOOTHING + raw_x * (1 - SMOOTHING)
            smooth_y = smooth_y * SMOOTHING + raw_y * (1 - SMOOTHING)

        ix, iy = int(smooth_x), int(smooth_y)

        if prev_x is not None:
            dx = ix - prev_x
            dy = iy - prev_y
            dist = math.hypot(dx, dy)

            now = time.time()
            dt = now - prev_time
            prev_time = now
            speed = dist / max(dt, 0.001)

            if dist > SWIPE_DISTANCE and speed > BLADE_SPEED_THRESHOLD:
                cv2.line(frame, (prev_x, prev_y), (ix, iy),
                         (0, 0, 255), 4)
                
                for fruit in fruits[:]:
                    fx, fy, r = fruit["x"], fruit["y"], fruit["r"]

                    d = point_line_distance(
                        fx, fy,
                        prev_x, prev_y,
                        ix, iy
                    )
                    if d < r + BLADE_RADIUS:
                        fruits.remove(fruit)
                        score += fruit["points"]


                        for direction in [-1, 1]:
                            fruit_halves.append({
                                "x": fx,
                                "y": fy,
                                "vx": direction * random.uniform(4, 7),
                                "vy": random.uniform(-8, -4),
                                "r": r // 2,
                                "life" : 30,
                                "color" : fruit["color"]
                            })

                        for _ in range(10):
                            juice_particles.append({
                                "x": fx,
                                "y": fy,
                                "vx": random.uniform(-4, 4),
                                "vy": random.uniform(-4, 4),
                                "life": 18,
                                "color" : fruit["color"]
                            })

        prev_x, prev_y = ix, iy
        cv2.circle(frame, (ix, iy), 6, (255, 255, 255), -1)

    #fruits spawn
    if time.time() - last_spawn > SPAWN_INTERVAL:
        ft = random.choice(FRUIT_TYPES)

        fruit = {
            "type": ft["name"],
            "x": random.randint(50, w - 50),
            "y": random.randint(h - 150, h - 50),
            "vx": random.uniform(-3, 3),
            "vy": random.uniform(-20, -15),
            "r": ft["radius"],
            "color": ft["color"],
            "points": ft["points"]
        }
        fruits.append(fruit)
        last_spawn = time.time()

    #update and draw fruits
    for fruit in fruits[:]:
        fruit["x"] += fruit["vx"]
        fruit["y"] += fruit["vy"]
        fruit["vy"] += GRAVITY

        # Remove if off screen
        if fruit["y"] > h + FRUIT_RADIUS:
            fruits.remove(fruit)
            continue

        cv2.circle(
            frame,
            (int(fruit["x"]), int(fruit["y"])),
            fruit["r"],
            fruit["color"],
            -1
        )

    #update and draw fruit halves and juice particles
    for half in fruit_halves[:]:
        half["x"] += half["vx"]
        half["y"] += half["vy"]
        half["vy"] += GRAVITY
        half["life"] -= 1

        if half["life"] <= 0:
            fruit_halves.remove(half)
            continue

        cv2.circle(frame,
                   (int(half["x"]), int(half["y"])),
                   half["r"],
                   half["color"],
                   -1)
        
    for p in juice_particles[:]:
        p["x"] += p["vx"]
        p["y"] += p["vy"]
        p["life"] -= 1

        if p["life"] <= 0:
            juice_particles.remove(p)
            continue

        cv2.circle(frame,
                   (int(p["x"]), int(p["y"])),
                   2,
                   p["color"],
                   -1)

    score_text = f"SCORE {score}"
    (text_w, text_h), _ = cv2.getTextSize(
        score_text,
        cv2.FONT_HERSHEY_DUPLEX,
        1.1,
        2
    )   

    x = w - text_w - 20
    y = 40

    # Shadow
    cv2.putText(frame, score_text, (x+2, y+2),
                cv2.FONT_HERSHEY_DUPLEX, 1.1, UI_SHADOW, 3)

    # Main
    cv2.putText(frame, score_text, (x, y),
                cv2.FONT_HERSHEY_DUPLEX, 1.1, UI_TEXT, 2)


    cv2.imshow("Fruit Ninja", frame)

    key = cv2.waitKey(1)
    if key == 27:   
        break


cap.release()
cv2.destroyAllWindows()
