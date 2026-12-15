
"""
CS 5660 Shape Reconstruction Project

Real-world extraction extension — Version 1.1

The original Version 1.0 extraction and classification
functions are preserved.

Additional fallback methods are used only when the
original extraction fails.
"""

import cv2
import numpy as np

from PIL import Image, ImageOps


def classify_shape(contour):

    # Calculate area and perimeter
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    if area == 0 or perimeter == 0:
        return "unknown"

    # Count vertices
    approx = cv2.approxPolyDP(
        contour, 0.02 * perimeter, True
    )

    vertices = len(approx)

    # Calculate circularity
    circularity = (4 * np.pi * area) / (perimeter ** 2)

    # Calculate aspect ratio
    rect = cv2.minAreaRect(contour)
    width, height = rect[1]

    aspect_ratio = min(width, height) / max(width, height)

    # Classify the shape
    if vertices == 3:
        return "triangle"

    elif vertices == 4:

        if aspect_ratio >= 0.95:
            return "square"
        else:
            return "rectangle"

    elif vertices >= 7 and circularity >= 0.80:
        return "circle"

    elif vertices >= 5:
        return "polygon"

    else:
        return "unknown"

def extract_shape_properties(image, mask, contour):

    # Get the bounding box
    x, y, w, h = cv2.boundingRect(contour)

    # Calculate area and perimeter
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    # Count vertices
    approx = cv2.approxPolyDP(
        contour, 0.02 * perimeter, True
    )

    # Calculate circularity
    circularity = 0

    if perimeter > 0:
        circularity = (4 * np.pi * area) / perimeter**2

    # Calculate aspect ratio
    rect_width, rect_height = cv2.minAreaRect(contour)[1]

    aspect_ratio = 0

    if max(rect_width, rect_height) > 0:
        aspect_ratio = (
            min(rect_width, rect_height) /
            max(rect_width, rect_height)
        )

    # Calculate the center point
    moments = cv2.moments(contour)

    if moments["m00"] != 0:
        center_x = int(moments["m10"] / moments["m00"])
        center_y = int(moments["m01"] / moments["m00"])
    else:
        center_x = x + w // 2
        center_y = y + h // 2

    # Calculate average RGB color
    mean_color = cv2.mean(image, mask=mask)

    color = [
        round(mean_color[0]),
        round(mean_color[1]),
        round(mean_color[2])
    ]

    # Store shape properties
    properties = {
        "predicted_type": classify_shape(contour),
        "bounding_box": [x, y, w, h],
        "width": w,
        "height": h,
        "area": round(area, 2),
        "perimeter": round(perimeter, 2),
        "vertices": len(approx),
        "circularity": round(circularity, 4),
        "aspect_ratio": round(aspect_ratio, 4),
        "center": [center_x, center_y],
        "color_rgb": color
    }

    return properties

def create_shape_cutout(image, contour):

    # Create a clean mask
    mask = np.zeros(image.shape[:2], dtype=np.uint8)

    cv2.drawContours(
        mask, [contour], -1, 255, cv2.FILLED
    )

    # Add transparency
    rgba = cv2.cvtColor(image, cv2.COLOR_RGB2RGBA)
    rgba[:, :, 3] = mask

    # Crop the shape
    x, y, w, h = cv2.boundingRect(contour)
    cutout = rgba[y:y+h, x:x+w]

    return cutout, mask

def resize_real_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image = ImageOps.contain(image, (256, 256))

    # Create a white background
    canvas = Image.new("RGB", (256, 256), "white")

    # Place the image in the center
    x = (256 - image.width) // 2
    y = (256 - image.height) // 2

    canvas.paste(image, (x, y))

    return np.array(canvas)

def extract_real_shape(image):

    # Convert image to grayscale and HSV
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    saturation = hsv[:, :, 1]

    # Reduce noise
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
    sat_blur = cv2.GaussianBlur(saturation, (5, 5), 0)

    # Create grayscale mask
    _, gray_mask = cv2.threshold(
        gray_blur, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Create color mask
    _, sat_mask = cv2.threshold(
        sat_blur, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    kernel = np.ones((5, 5), np.uint8)

    height, width = gray.shape

    candidates = []

    # Check both masks
    for method, mask in [
        ("color", sat_mask),
        ("grayscale", gray_mask)
    ]:

        # Close small gaps
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, kernel
        )

        # Find shape boundaries
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:

            area = cv2.contourArea(contour)
            area_ratio = area / (height * width)

            # Ignore very small or large regions
            if area_ratio < 0.005 or area_ratio > 0.80:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            # Ignore regions touching image edges
            if (x <= 1 or y <= 1 or
                x + w >= width - 1 or
                y + h >= height - 1):
                continue

            candidates.append((area, contour, method))

    # Check if a valid shape was found
    if not candidates:
        return None, None, "failed"

    # Prefer a valid color mask
    color_candidates = [
        item for item in candidates
        if item[2] == "color"
    ]

    # Use grayscale if no color mask is available
    if color_candidates:
        candidates = color_candidates

    # Select the largest valid shape
    area, contour, method = max(
        candidates, key=lambda item: item[0]
    )

    # Create a filled mask
    clean_mask = np.zeros_like(gray)

    cv2.drawContours(
        clean_mask,
        [contour],
        -1,
        255,
        cv2.FILLED
    )

    return clean_mask, contour, method

def refine_with_grabcut(image, mask):

    kernel = np.ones((5, 5), np.uint8)

    # Find sure foreground and background
    sure_fg = cv2.erode(mask, kernel, iterations=1)
    expanded_mask = cv2.dilate(mask, kernel, iterations=2)

    # Check for valid regions
    if not np.any(sure_fg) or not np.any(expanded_mask == 0):
        return mask, "original"

    # Set GrabCut regions
    gc_mask = np.full(
        mask.shape, cv2.GC_PR_BGD, dtype=np.uint8
    )

    gc_mask[expanded_mask == 0] = cv2.GC_BGD
    gc_mask[mask > 0] = cv2.GC_PR_FGD
    gc_mask[sure_fg > 0] = cv2.GC_FGD

    # Create GrabCut models
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)

    # Refine the mask
    try:
        cv2.grabCut(
            image,
            gc_mask,
            None,
            bg_model,
            fg_model,
            5,
            cv2.GC_INIT_WITH_MASK
        )
    except cv2.error:
        return mask, "original"

    # Create a binary mask
    refined_mask = np.where(
        (gc_mask == cv2.GC_FGD) |
        (gc_mask == cv2.GC_PR_FGD),
        255,
        0
    ).astype(np.uint8)

    # Compare both masks
    intersection = np.logical_and(
        mask > 0, refined_mask > 0
    ).sum()

    union = np.logical_or(
        mask > 0, refined_mask > 0
    ).sum()

    iou = intersection / union if union > 0 else 0

    # Keep the original if the change is too large
    if iou < 0.85:
        return mask, "original"

    return refined_mask, "grabcut"

def extract_real_shape_final(image):

    # Extract the initial shape
    mask, contour, method = extract_real_shape(image)

    if contour is None:
        return None, None, "failed"

    # Refine the mask
    refined_mask, refinement = refine_with_grabcut(
        image, mask
    )

    # Find the final contour
    contours, _ = cv2.findContours(
        refined_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return mask, contour, method

    final_contour = max(contours, key=cv2.contourArea)

    # Keep the original if classification changes
    if classify_shape(final_contour) != classify_shape(contour):
        return mask, contour, method + " + original"

    # Fill the final shape
    final_mask = np.zeros_like(mask)

    cv2.drawContours(
        final_mask,
        [final_contour],
        -1,
        255,
        cv2.FILLED
    )

    return final_mask, final_contour, method + " + " + refinement

def enhance_real_image(image):

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Estimate uneven background illumination
    background = cv2.GaussianBlur(
        gray, (0, 0), sigmaX=15
    )

    # Correct illumination
    normalized = cv2.divide(
        gray, background, scale=220
    )

    # Enhance local contrast
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(normalized)

    # Reduce small amounts of noise
    enhanced = cv2.GaussianBlur(
        enhanced, (3, 3), 0
    )

    return gray, normalized, enhanced

def extract_with_enhancement(image):

    gray, normalized, enhanced = enhance_real_image(image)

    # Local thresholding
    adaptive_mask = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        7
    )

    # Close gaps in shape boundaries
    kernel = np.ones((5, 5), np.uint8)

    closed_mask = cv2.morphologyEx(
        adaptive_mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        closed_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    height, width = gray.shape
    candidates = []

    for contour in contours:

        area = cv2.contourArea(contour)
        area_ratio = area / (height * width)

        if not 0.005 < area_ratio < 0.80:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        if (
            x <= 2 or y <= 2
            or x + w >= width - 2
            or y + h >= height - 2
        ):
            continue

        hull_area = cv2.contourArea(
            cv2.convexHull(contour)
        )

        solidity = (
            area / hull_area if hull_area > 0 else 0
        )

        if solidity < 0.65:
            continue

        candidates.append(contour)

    if not candidates:
        return None, None, "failed"

    contour = max(candidates, key=cv2.contourArea)

    mask = np.zeros_like(gray)

    cv2.drawContours(
        mask, [contour], -1, 255, cv2.FILLED
    )

    return mask, contour, "enhanced_adaptive"

def extract_real_shape_improved(image):

    # Attempt the existing method first
    mask, contour, method = extract_real_shape_final(
        image
    )

    if contour is not None:
        return mask, contour, method

    # Use enhanced preprocessing if it fails
    return extract_with_enhancement(image)

def extract_color_fallback(rgb):

    h, w = rgb.shape[:2]

    # Convert to LAB color space
    lab = cv2.cvtColor(
        rgb, cv2.COLOR_RGB2LAB
    ).astype(np.float32)

    # Estimate background color from image borders
    border_size = max(2, int(min(h, w) * 0.03))

    border = np.concatenate([
        lab[:border_size, :, :].reshape(-1, 3),
        lab[-border_size:, :, :].reshape(-1, 3),
        lab[:, :border_size, :].reshape(-1, 3),
        lab[:, -border_size:, :].reshape(-1, 3)
    ])

    background = np.median(border, axis=0)

    # Calculate foreground-background distance
    distance = np.linalg.norm(
        lab - background, axis=2
    )

    distance = cv2.normalize(
        distance, None, 0, 255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    distance = cv2.GaussianBlur(distance, (5, 5), 0)

    # Automatically separate foreground
    _, mask = cv2.threshold(
        distance, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Remove noise and close small gaps
    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    # Find external contours
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:

        area = cv2.contourArea(contour)
        area_ratio = area / (h * w)

        if not 0.005 < area_ratio < 0.90:
            continue

        x, y, cw, ch = cv2.boundingRect(contour)

        # Reject contours covering the full image
        if cw >= 0.98 * w or ch >= 0.98 * h:
            continue

        candidates.append(contour)

    if not candidates:
        return None, None

    contour = max(candidates, key=cv2.contourArea)

    final_mask = np.zeros((h, w), dtype=np.uint8)

    cv2.drawContours(
        final_mask, [contour], -1, 255, -1
    )

    return final_mask, contour


def assess_mask_quality(mask, contour):

    h, w = mask.shape[:2]

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)

    x, y, cw, ch = cv2.boundingRect(contour)

    solidity = area / max(hull_area, 1)
    extent = area / max(cw * ch, 1)

    circularity = (
        4 * np.pi * area /
        max(perimeter ** 2, 1)
    )

    area_ratio = area / (h * w)

    # Check whether the candidate touches image edges
    touches_border = (
        x <= 2 or
        y <= 2 or
        x + cw >= w - 2 or
        y + ch >= h - 2
    )

    approx = cv2.approxPolyDP(
        contour,
        0.02 * perimeter,
        True
    )

    return {
        "solidity": round(solidity, 4),
        "extent": round(extent, 4),
        "circularity": round(circularity, 4),
        "area_ratio": round(area_ratio, 4),
        "vertices": len(approx),
        "touches_border": touches_border
    }


def accept_color_candidate(metrics):

    return bool(
        metrics["solidity"] >= 0.95
        and metrics["extent"] >= 0.40
        and 0.005 <= metrics["area_ratio"] <= 0.90
        and not metrics["touches_border"]
        and metrics["vertices"] >= 3
    )


def extract_edge_fallback(rgb):

    h, w = rgb.shape[:2]

    gray = cv2.cvtColor(
        rgb, cv2.COLOR_RGB2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    blurred = cv2.GaussianBlur(
        enhanced, (5, 5), 0
    )

    edges = cv2.Canny(
        blurred, 50, 150
    )

    kernel = np.ones((5, 5), np.uint8)

    closed = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    contours, _ = cv2.findContours(
        closed,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if not 0.005 < area / (h * w) < 0.90:
            continue

        mask = np.zeros((h, w), dtype=np.uint8)

        cv2.drawContours(
            mask, [contour], -1, 255, -1
        )

        quality = assess_mask_quality(
            mask, contour
        )

        if accept_color_candidate(quality):

            candidates.append({
                "mask": mask,
                "contour": contour,
                "quality": quality
            })

    if not candidates:
        return None, None

    best = max(
        candidates,
        key=lambda item: cv2.contourArea(
            item["contour"]
        )
    )

    return best["mask"], best["contour"]


def extract_dark_object_fallback(rgb):

    h, w = rgb.shape[:2]

    gray = cv2.cvtColor(
        rgb, cv2.COLOR_RGB2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray, (7, 7), 0
    )

    # Separate darker objects from lighter backgrounds
    _, mask = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel,
        iterations=2
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:

        candidate_mask = np.zeros(
            (h, w), dtype=np.uint8
        )

        cv2.drawContours(
            candidate_mask,
            [contour], -1, 255, -1
        )

        quality = assess_mask_quality(
            candidate_mask, contour
        )

        if accept_color_candidate(quality):
            candidates.append({
                "mask": candidate_mask,
                "contour": contour
            })

    if not candidates:
        return None, None

    best = max(
        candidates,
        key=lambda item: cv2.contourArea(
            item["contour"]
        )
    )

    return best["mask"], best["contour"]



def extract_shape_v1_1(image_path):

    # Preserve the original extraction method.
    rgb = resize_real_image(image_path)

    mask, contour, method = (
        extract_real_shape_improved(rgb)
    )

    if contour is not None:

        return {
            "rgb": rgb,
            "mask": mask,
            "contour": contour,
            "method": method
        }

    # Prepare the higher-resolution fallback image.
    with Image.open(image_path) as image:

        rgb = np.array(image.convert("RGB"))

    h, w = rgb.shape[:2]

    scale = 512 / max(h, w)

    rgb = cv2.resize(
        rgb,
        (
            max(1, int(w * scale)),
            max(1, int(h * scale))
        )
    )

    fallbacks = [
        ("lab_color_fallback", extract_color_fallback),
        ("edge_fallback", extract_edge_fallback),
        ("dark_object_fallback", extract_dark_object_fallback)
    ]

    for method, fallback in fallbacks:

        mask, contour = fallback(rgb)

        if mask is None or contour is None:
            continue

        quality = assess_mask_quality(mask, contour)

        if not accept_color_candidate(quality):
            continue

        return {
            "rgb": rgb,
            "mask": mask,
            "contour": contour,
            "method": method
        }

    return None
