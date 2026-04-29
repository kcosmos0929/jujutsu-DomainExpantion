import csv
import os
import time

import cv2
import mediapipe as mp

try:
    import joblib
except ImportError:
    joblib = None


# Mediapipe 설정
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# 데이터/모델 경로
DATA_DIR = "data"
DATASET_PATH = os.path.join(DATA_DIR, "gesture_dataset.csv")
MODEL_PATH = os.path.join(DATA_DIR, "gesture_model.pkl")

# 수집용 라벨 단축키
LABEL_KEYS = {
    ord("0"): "None",
    ord("1"): "Muryokusho",
    ord("2"): "Fukuma Mizushi",
    ord("3"): "Furube Yurayura",
}


def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


# 손가락 상태 판단 함수
# 주의: 이 함수는 규칙 기반 fallback용이다. 최종 인식은 모델 기반으로 바꿔갈 예정.
def get_finger_state(hand_landmarks):
    finger_state = []
    # 엄지
    if hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP].x < hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_IP].x:
        finger_state.append(1)  # 펴짐
    else:
        finger_state.append(0)  # 접힘
    # 검지
    if hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP].y < hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP].y:
        finger_state.append(1)  # 펴짐
    else:
        finger_state.append(0)  # 접힘
    # 중지
    if hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP].y < hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_PIP].y:
        finger_state.append(1)  # 펴짐
    else:
        finger_state.append(0)  # 접힘
    # 약지
    if hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP].y < hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_PIP].y:
        finger_state.append(1)  # 펴짐
    else:
        finger_state.append(0)  # 접힘
    # 새끼손가락
    if hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP].y < hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_PIP].y:
        finger_state.append(1)  # 펴짐
    else:
        finger_state.append(0)  # 접힘
    return finger_state


# 두 점 사이 거리 계산 함수
def landmark_distance(lm1, lm2):
    dx = lm1.x - lm2.x
    dy = lm1.y - lm2.y
    return (dx ** 2 + dy ** 2) ** 0.5


# 손 landmark를 모델 입력 feature로 변환한다.
# 항상 2손 기준 126차원: 2 hands * 21 landmarks * xyz
# 한 손만 잡히면 나머지 손은 0으로 padding한다.
def extract_landmark_features(hand_landmarks_list):
    sorted_hands = sorted(
        hand_landmarks_list[:2],
        key=lambda hand: hand.landmark[mp_hands.HandLandmark.WRIST].x,
    )

    features = []
    for hand_landmarks in sorted_hands:
        lm = hand_landmarks.landmark
        wrist = lm[mp_hands.HandLandmark.WRIST]
        middle_mcp = lm[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
        scale = landmark_distance(wrist, middle_mcp)
        if scale < 1e-6:
            scale = 1.0

        # 손목을 원점으로 두고 손 크기로 정규화한다.
        # 손 위치보다 손 모양을 더 잘 배우게 하기 위한 처리다.
        for point in lm:
            features.extend([
                (point.x - wrist.x) / scale,
                (point.y - wrist.y) / scale,
                (point.z - wrist.z) / scale,
            ])

    # 한 손만 인식된 경우 두 번째 손 feature를 0으로 채운다.
    while len(features) < 126:
        features.append(0.0)

    return features[:126]


# 데이터셋 CSV에 현재 프레임의 feature와 label 저장
def save_sample(label, features):
    ensure_data_dir()
    file_exists = os.path.exists(DATASET_PATH)

    with open(DATASET_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            header = ["label"] + [f"f{i}" for i in range(len(features))]
            writer.writerow(header)
        writer.writerow([label] + features)


# 학습된 모델 불러오기
def load_model():
    if joblib is None:
        return None
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


# 모델 기반 제스처 예측
def predict_with_model(model, features, confidence_threshold=0.65):
    if model is None:
        return "", 0.0

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([features])[0]
        best_index = probabilities.argmax()
        confidence = float(probabilities[best_index])
        label = model.classes_[best_index]
        if confidence >= confidence_threshold and label != "None":
            return label, confidence
        return "", confidence

    label = model.predict([features])[0]
    if label == "None":
        return "", 0.0
    return label, 1.0


# 한 손 제스처 판단 함수: 무량공처 / Taishakuten
# 모델이 없을 때 임시로 쓰는 fallback 규칙이다.
def detect_taishakuten(hand_landmarks):
    lm = hand_landmarks.landmark

    def finger_extended(tip, pip, mcp):
        return lm[tip].y < lm[pip].y < lm[mcp].y

    def finger_folded(tip, pip, mcp):
        return lm[tip].y > lm[pip].y or lm[pip].y > lm[mcp].y

    index_up = finger_extended(
        mp_hands.HandLandmark.INDEX_FINGER_TIP,
        mp_hands.HandLandmark.INDEX_FINGER_PIP,
        mp_hands.HandLandmark.INDEX_FINGER_MCP,
    )
    middle_up = finger_extended(
        mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_PIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_MCP,
    )
    ring_down = finger_folded(
        mp_hands.HandLandmark.RING_FINGER_TIP,
        mp_hands.HandLandmark.RING_FINGER_PIP,
        mp_hands.HandLandmark.RING_FINGER_MCP,
    )
    pinky_down = finger_folded(
        mp_hands.HandLandmark.PINKY_TIP,
        mp_hands.HandLandmark.PINKY_PIP,
        mp_hands.HandLandmark.PINKY_MCP,
    )

    index_tip = lm[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    middle_tip = lm[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    index_pip = lm[mp_hands.HandLandmark.INDEX_FINGER_PIP]
    middle_pip = lm[mp_hands.HandLandmark.MIDDLE_FINGER_PIP]

    index_middle_tips_close = landmark_distance(index_tip, middle_tip) < 0.065
    index_middle_pips_close = landmark_distance(index_pip, middle_pip) < 0.085

    return (
        index_up
        and middle_up
        and ring_down
        and pinky_down
        and index_middle_tips_close
        and index_middle_pips_close
    )


# 두 손 제스처 판단 함수: 복마어주자
# 모델이 없을 때 임시로 쓰는 fallback 규칙이다.
def detect_two_hand_skill(hand_landmarks_list):
    if len(hand_landmarks_list) < 2:
        return ""

    hand1 = hand_landmarks_list[0]
    hand2 = hand_landmarks_list[1]

    h1_middle_tip = hand1.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    h2_middle_tip = hand2.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]

    h1_ring_tip = hand1.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
    h2_ring_tip = hand2.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]

    h1_wrist = hand1.landmark[mp_hands.HandLandmark.WRIST]
    h2_wrist = hand2.landmark[mp_hands.HandLandmark.WRIST]

    middle_tips_close = landmark_distance(h1_middle_tip, h2_middle_tip) < 0.11
    ring_tips_close = landmark_distance(h1_ring_tip, h2_ring_tip) < 0.11
    wrists_apart = landmark_distance(h1_wrist, h2_wrist) > 0.10

    # 엄지는 방향에 따라 오인식이 많으므로 제외한다.
    # 복마어주자: [검지, 중지, 약지, 새끼] = [굽힘, 펴짐, 펴짐, 굽힘]
    hand1_fingers = get_finger_state(hand1)
    hand2_fingers = get_finger_state(hand2)
    hand1_shape = hand1_fingers[1:] == [0, 1, 1, 0]
    hand2_shape = hand2_fingers[1:] == [0, 1, 1, 0]

    if middle_tips_close and ring_tips_close and wrists_apart and hand1_shape and hand2_shape:
        return "Fukuma Mizushi"

    return ""


# 두 손 제스처 판단 함수: 마허라 소환 / Furube Yurayura
# 기준: 양손 주먹을 쥐고, 아래위로 닿지 않게 앞으로 살짝 뻗는 형태
# 모델이 없을 때 임시로 쓰는 fallback 규칙이다.
def detect_mahoraga_summon(hand_landmarks_list):
    if len(hand_landmarks_list) < 2:
        return ""

    hand1 = hand_landmarks_list[0]
    hand2 = hand_landmarks_list[1]

    hand1_fingers = get_finger_state(hand1)
    hand2_fingers = get_finger_state(hand2)

    # [검지, 중지, 약지, 새끼]가 모두 접힌 상태 = 주먹
    # 엄지는 방향에 따라 오인식이 많으므로 제외한다.
    hand1_fist = hand1_fingers[1:] == [0, 0, 0, 0]
    hand2_fist = hand2_fingers[1:] == [0, 0, 0, 0]

    if not (hand1_fist and hand2_fist):
        return ""

    h1 = hand1.landmark
    h2 = hand2.landmark

    h1_wrist = h1[mp_hands.HandLandmark.WRIST]
    h2_wrist = h2[mp_hands.HandLandmark.WRIST]
    h1_middle_mcp = h1[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
    h2_middle_mcp = h2[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]

    wrist_distance = landmark_distance(h1_wrist, h2_wrist)
    mcp_distance = landmark_distance(h1_middle_mcp, h2_middle_mcp)

    # 두 주먹이 가까우나 완전히 붙지는 않은 거리
    fists_close_but_not_touching = 0.07 < mcp_distance < 0.38

    # 원작 제스처처럼 두 주먹이 약간 위아래로 놓일 수 있으므로 y 차이를 어느 정도 허용한다.
    wrists_not_too_far_vertically = abs(h1_wrist.y - h2_wrist.y) < 0.28

    # 두 손이 화면에서 어느 정도 분리되어 있어야 한다.
    wrists_separated = wrist_distance > 0.08

    # 손이 카메라 쪽으로 가까워지면 손목-중지 MCP 거리가 비교적 크게 잡히는 경향이 있다.
    h1_hand_size = landmark_distance(h1_wrist, h1_middle_mcp)
    h2_hand_size = landmark_distance(h2_wrist, h2_middle_mcp)
    hands_visible_size = h1_hand_size > 0.07 and h2_hand_size > 0.07

    if (
        fists_close_but_not_touching
        and wrists_not_too_far_vertically
        and wrists_separated
        and hands_visible_size
        and wrist_distance < 0.50
    ):
        return "Furube Yurayura"

    return ""


# 모델이 없을 때 사용할 규칙 기반 fallback
def detect_skill_by_rules(hand_landmarks_list):
    if len(hand_landmarks_list) >= 2:
        mahoraga_skill = detect_mahoraga_summon(hand_landmarks_list)
        if mahoraga_skill:
            return mahoraga_skill

        two_hand_skill = detect_two_hand_skill(hand_landmarks_list)
        if two_hand_skill:
            return two_hand_skill

    for hand_landmarks in hand_landmarks_list:
        if detect_taishakuten(hand_landmarks):
            return "Muryokusho"

    return ""


def draw_status(frame, model_loaded, sample_count, last_saved_label, confidence):
    mode_text = "MODEL" if model_loaded else "COLLECT/RULE"
    cv2.putText(
        frame,
        f"Mode: {mode_text}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        "Save: 0=None 1=Muryokusho 2=Fukuma 3=Furube | R=reload model | ESC=quit",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        f"Samples saved this run: {sample_count}",
        (20, 88),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )
    if last_saved_label:
        cv2.putText(
            frame,
            f"Last saved: {last_saved_label}",
            (20, 116),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
        )
    if model_loaded:
        cv2.putText(
            frame,
            f"Confidence: {confidence:.2f}",
            (20, 144),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )


def main():
    cap = cv2.VideoCapture(1)
    model = load_model()
    sample_count = 0
    last_saved_label = ""
    last_save_time = 0.0

    with mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    ) as hands:
        while cap.isOpened():
            skill = ""
            confidence = 0.0
            hand_landmarks_list = []

            ret, frame = cap.read()
            if not ret:
                break

            # 이미지 좌우 반전
            frame = cv2.flip(frame, 1)
            # BGR을 RGB로 변환
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # 손 인식
            results = hands.process(rgb_frame)

            features = None
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    hand_landmarks_list.append(hand_landmarks)
                    mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                    )

                features = extract_landmark_features(hand_landmarks_list)

                # 모델이 있으면 모델 예측을 우선 사용하고, 없으면 규칙 기반 fallback 사용
                if model is not None:
                    skill, confidence = predict_with_model(model, features)
                else:
                    skill = detect_skill_by_rules(hand_landmarks_list)

            if skill:
                cv2.putText(
                    frame,
                    skill,
                    (50, 210),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.8,
                    (255, 0, 0),
                    3,
                )

            draw_status(
                frame,
                model_loaded=model is not None,
                sample_count=sample_count,
                last_saved_label=last_saved_label,
                confidence=confidence,
            )

            cv2.imshow("Jujutsu Kaisen Hand Sign Detection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break

            # R 키: 학습된 모델 다시 불러오기
            if key in [ord("r"), ord("R")]:
                model = load_model()
                last_saved_label = "Model reloaded" if model is not None else "No model found"

            # 0/1/2/3 키: 현재 landmark를 라벨과 함께 CSV에 저장
            if key in LABEL_KEYS and features is not None:
                now = time.time()
                # 키가 오래 눌렸을 때 너무 많이 저장되는 것을 약간 방지
                if now - last_save_time > 0.08:
                    label = LABEL_KEYS[key]
                    save_sample(label, features)
                    sample_count += 1
                    last_saved_label = label
                    last_save_time = now

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()