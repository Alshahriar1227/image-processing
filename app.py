import cv2
import numpy as np
import gradio as gr

from skimage.metrics import structural_similarity as ssim

# =====================================================
# METRIC FUNCTIONS
# =====================================================

def calculate_entropy(img):

    hist = cv2.calcHist([img], [0], None, [256], [0, 256])

    hist = hist.ravel() / hist.sum()

    entropy = -np.sum(hist * np.log2(hist + 1e-7))

    return entropy


def calculate_brightness(img):

    return np.mean(img)


def calculate_contrast(img):

    return np.std(img)


def normalize(values):

    values = np.array(values)

    return (values - values.min()) / (values.max() - values.min() + 1e-7)


# =====================================================
# RGB TO CMYK
# =====================================================

def rgb_to_cmyk(image):

    rgb = image.astype(np.float32) / 255

    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    k = 1 - np.max(rgb, axis=2)

    c = (1 - r - k) / (1 - k + 1e-7)
    m = (1 - g - k) / (1 - k + 1e-7)
    y = (1 - b - k) / (1 - k + 1e-7)

    c = (c * 255).astype(np.uint8)
    m = (m * 255).astype(np.uint8)
    y = (y * 255).astype(np.uint8)
    k = (k * 255).astype(np.uint8)

    return c, m, y, k


# =====================================================
# DYNAMIC THEORY / EXPLANATION
# =====================================================

def generate_reason(best_model, results):

    metrics = results[best_model]

    reason = f"""
{best_model} is selected as the BEST color model because:

"""

    # =====================================================
    # ENTROPY THEORY
    # =====================================================

    if metrics["Entropy"] > 5.5:

        reason += """
• High Entropy:
The image contains rich information, texture, and detail.
This color model preserves more useful visual information.

"""

    else:

        reason += """
• Moderate Entropy:
The image has simpler intensity distribution with less randomness.

"""

    # =====================================================
    # CONTRAST THEORY
    # =====================================================

    if metrics["Contrast"] > 40:

        reason += """
• Strong Contrast:
Objects are more clearly separated from the background.
Edge visibility and segmentation become easier.

"""

    else:

        reason += """
• Smooth Contrast:
Intensity variation is softer and visually smoother.

"""

    # =====================================================
    # SSIM THEORY
    # =====================================================

    if metrics["SSIM"] > 0.70:

        reason += """
• High Structural Similarity:
Important image structure and patterns are preserved effectively.

"""

    else:

        reason += """
• Lower Structural Similarity:
Some structural information is lost in this representation.

"""

    # =====================================================
    # BRIGHTNESS THEORY
    # =====================================================

    if 80 < metrics["Brightness"] < 180:

        reason += """
• Balanced Brightness:
The image intensity is neither too dark nor too bright.

"""

    else:

        reason += """
• Unbalanced Brightness:
The representation may contain overexposed or underexposed regions.

"""

    # =====================================================
    # MODEL SPECIFIC THEORY
    # =====================================================

    if best_model == "HSV":

        reason += """
WHY HSV IS BETTER:

HSV separates color information from brightness.

H (Hue) represents actual color,
S (Saturation) represents color intensity,
V (Value) represents brightness.

HSV works extremely well for:
✔ colorful images
✔ flower images
✔ fruit detection
✔ object segmentation
✔ color tracking

Because hue information is separated, color detection becomes easier.

"""

    elif best_model == "LAB":

        reason += """
WHY LAB IS BETTER:

LAB is based on human visual perception.

L = Lightness
A = Green ↔ Red
B = Blue ↔ Yellow

LAB separates brightness from color very effectively.

LAB works well for:
✔ low contrast images
✔ medical images
✔ shadowed images
✔ enhancement tasks
✔ perceptual color analysis

It preserves perceptual color differences better than RGB/HSV.

"""

    elif best_model == "GRAY":

        reason += """
WHY GRAY IS BETTER:

GRAY focuses only on intensity information.

Color information is removed,
so structure and edges become dominant.

GRAY works well for:
✔ MRI
✔ CT scan
✔ X-ray
✔ document processing
✔ edge detection

When color is not important, grayscale becomes more efficient.

"""

    elif best_model == "CMYK":

        reason += """
WHY CMYK IS BETTER:

CMYK is a print-oriented color model.

C = Cyan
M = Magenta
Y = Yellow
K = Black

CMYK emphasizes ink-based color separation.

CMYK works well for:
✔ printing systems
✔ magazine images
✔ publishing
✔ packaging design
✔ print quality analysis

Black (K) improves depth and shadow representation.

"""

    return reason


# =====================================================
# MAIN ANALYSIS FUNCTION
# =====================================================

def analyze_image(input_image):

    # Convert PIL image → numpy
    image_rgb = np.array(input_image)

    # =====================================================
    # CREATE COLOR MODELS
    # =====================================================

    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)

    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    c, m, y, k = rgb_to_cmyk(image_rgb)

    # =====================================================
    # IMPORTANT CHANNELS
    # =====================================================

    models = {

        "HSV": hsv[:, :, 0],

        "LAB": lab[:, :, 0],

        "GRAY": gray,

        "CMYK": k
    }

    # =====================================================
    # EVALUATION
    # =====================================================

    results = {}

    for name, img in models.items():

        entropy = calculate_entropy(img)

        brightness = calculate_brightness(img)

        contrast = calculate_contrast(img)

        similarity = ssim(gray, img)

        results[name] = {

            "Entropy": entropy,

            "Brightness": brightness,

            "Contrast": contrast,

            "SSIM": similarity
        }

    # =====================================================
    # NORMALIZATION
    # =====================================================

    entropy_vals = [results[k]["Entropy"] for k in results]

    contrast_vals = [results[k]["Contrast"] for k in results]

    ssim_vals = [results[k]["SSIM"] for k in results]

    brightness_vals = [results[k]["Brightness"] for k in results]

    entropy_norm = normalize(entropy_vals)

    contrast_norm = normalize(contrast_vals)

    ssim_norm = normalize(ssim_vals)

    brightness_norm = normalize(brightness_vals)

    # =====================================================
    # FINAL SCORE
    # =====================================================

    final_scores = {}

    keys = list(results.keys())

    for i, k in enumerate(keys):

        score = (

            0.35 * entropy_norm[i] +

            0.30 * contrast_norm[i] +

            0.25 * ssim_norm[i] +

            0.10 * brightness_norm[i]

        )

        final_scores[k] = score

    # =====================================================
    # BEST MODEL
    # =====================================================

    best_model = max(final_scores, key=final_scores.get)

    # =====================================================
    # THEORY
    # =====================================================

    theory = generate_reason(best_model, results)

    # =====================================================
    # RESULT TEXT
    # =====================================================

    result_text = f"""

==============================
BEST COLOR MODEL : {best_model}
==============================

"""

    result_text += theory

    result_text += "\n\n==============================\n"
    result_text += "DETAILED METRIC ANALYSIS\n"
    result_text += "==============================\n\n"

    for k, v in results.items():

        result_text += f"{k}\n\n"

        for metric, val in v.items():

            result_text += f"{metric}: {val:.4f}\n"

        result_text += f"Final Score: {final_scores[k]:.4f}\n"

        result_text += "\n-----------------------------------\n\n"

    # =====================================================
    # RETURN VISUALIZATION
    # =====================================================

    hsv_vis = models["HSV"]

    lab_vis = models["LAB"]

    gray_vis = models["GRAY"]

    cmyk_vis = models["CMYK"]

    return result_text, hsv_vis, lab_vis, gray_vis, cmyk_vis


# =====================================================
# MODERN UI DESIGN
# =====================================================

custom_css = """

body {
    background: #f8fafc;
}

.gradio-container {

    background: linear-gradient(to right, #ffffff, #f1f5f9);

    color: #111827;

    font-family: Arial, sans-serif;
}

/* Main Textbox */

textarea {

    font-size: 16px !important;

    background: #ffffff !important;

    color: #111827 !important;

    border-radius: 12px !important;

    border: 2px solid #cbd5e1 !important;
}

/* Input / Output Boxes */

.block {

    border-radius: 18px !important;

    border: 1px solid #dbeafe !important;

    box-shadow: 0px 4px 15px rgba(0,0,0,0.08);

    background: white !important;
}

/* Buttons */

button {

    background: linear-gradient(to right, #3b82f6, #06b6d4) !important;

    color: white !important;

    border-radius: 12px !important;

    border: none !important;

    font-size: 16px !important;

    font-weight: bold !important;

    padding: 10px !important;
}

/* Title */

h1 {

    text-align: center;

    font-size: 40px !important;

    color: #2563eb !important;

    font-weight: bold;
}

/* Description */

p {

    color: #334155 !important;

    font-size: 16px !important;
}

/* Remove Footer */

footer {

    display: none !important;
}

"""

# =====================================================
# INTERFACE
# =====================================================

interface = gr.Interface(

    fn=analyze_image,

    inputs=gr.Image(type="pil", label="📤 Upload Image"),

    outputs=[

        gr.Textbox(label="📊 Analysis Result", lines=30),

        gr.Image(label="HSV Channel"),

        gr.Image(label="LAB Channel"),

        gr.Image(label="GRAY Image"),

        gr.Image(label="CMYK (K Channel)")
    ],

    title="🎨 AI Color Model Recommendation System",

    description="""
Upload an image and the system will analyze:

✔ HSV
✔ LAB
✔ GRAY
✔ CMYK

The AI-based scoring system evaluates:
• Entropy
• Contrast
• Brightness
• Structural Similarity (SSIM)

Then it predicts the BEST color model for that image.
""",

    css=custom_css
)

# =====================================================
# RUN
# =====================================================

interface.launch()