import cv2
import os
import numpy as p

TEMPLATE_DIR = "Data/templates"
REAL_IMAGE = "Data/capture.bmp"
DEBUG_DIR = "Debug"

os.makedirs(DEBUG_DIR, exist_ok=True)


def extrac_main_object_feature(img, debug_name=""):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(gray, 125, 255, cv2.THRESH_BINARY)
    cv2.imwrite(f"{DEBUG_DIR}/01_{debug_name}_thresh.png", thresh)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    cv2.imwrite(f"{DEBUG_DIR}/02_{debug_name}_closed.png", closed)

    contours, _ = cv2.findContours(
        closed,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contour_img = img.copy()
    cv2.drawContours(contour_img, contours, -1, (0, 255, 0), 2)
    cv2.imwrite(f"{DEBUG_DIR}/03_{debug_name}_contour.png", contour_img)

    if not contours:
        return None

    cnt = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(cnt)
    x, y, w, h = cv2.boundingRect(cnt)
    cv2.rectangle(contour_img, (x, y), (x+w, y+h), (0,255,255), 2)
    cv2.imwrite(f"{DEBUG_DIR}/05_{debug_name}_contour.png", contour_img)

    if w == 0 or h == 0:
        return None

    aspect_ratio = h / w
    extent = area / (w * h)

    return {
        "contour": cnt,
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "area": area,
        "aspect_ratio": aspect_ratio,
        "extent": extent
    }

def load_templat_features():
    features = []

    for filename in os.listdir(TEMPLATE_DIR):
        if not filename.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        path = os.path.join(TEMPLATE_DIR, filename)
        img = cv2.imread(path)

        if img is None:
            print("[SKIP] Cannot read:", path)
            continue

        feature = extrac_main_object_feature(img, debug_name=f"tpl_{filename}")

        if feature is None:
            print("[FAIL TEMPLATE]", filename)
            continue

        feature["name"] = filename
        features.append(feature)

        print(
            f"[TEMPLATE] {filename} | "
            f"aspect={feature['aspect_ratio']:.3f}, "
            f"extent={feature['extent']:.3f}"
        )

    return features

def detect_in_real_image(template_features):
    img = cv2.imread(REAL_IMAGE)
    if img is None:
        raise FileNotFoundError(f"Cannot Read Image: {REAL_IMAGE}")
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    _, thresh = cv2.threshold(gray, 125, 255, cv2.THRESH_BINARY)
    cv2.imwrite(f"{DEBUG_DIR}/01_capture_thresh.png", thresh)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    cv2.imwrite(f"{DEBUG_DIR}/02_capture_closed.png", closed)

    contours, _ = cv2.findContours(
        closed,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    result_img = img.copy()
    found = False
    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)

        if area < 500:
            continue

        x, y, w, h = cv2.boundingRect(cnt)

        if w == 0 or h == 0:
            continue

        aspect_ratio = h/w
        extent = area / (w * h)

        print(
            f"[REAL OBJ {i}] x={x}, y={y}, w={w}, h={h}, "
            f"area={area:.1f}, aspect={aspect_ratio:.3f}, extent={extent:.3f}"
        )

        for tpl in template_features:
            aspect_diff = abs(aspect_ratio - tpl["aspect_ratio"])
            extent_diff = abs(extent - tpl["extent"])

            aspect_ok = aspect_diff <= 0.5
            extent_ok = extent_diff <= 0.15 

            if aspect_ok and extent_ok:
                found = True

            cv2.rectangle(
                    result_img,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
            )    

            cv2.putText(
                result_img,
                f"PASS: {tpl['name']}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            print(
                f"[MATCH] Real object {i} matches template {tpl['name']} | "
                f"aspect_diff={aspect_diff:.3f}, extent_diff={extent_diff:.3f}"
            )   
    
    cv2.imwrite(f"{DEBUG_DIR}/03_real_result.png", result_img)
    return found

template_features = load_templat_features()

if not template_features:
    print("FAIL - No valid template feature found")
else:
    detected = detect_in_real_image(template_features)

    if detected:
        print("Found object matching template feature - PASS")
    else:
        print("No matching object found - FAIL")
