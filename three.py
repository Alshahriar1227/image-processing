
import cv2
import numpy as np
import gradio as gr
import tempfile

# =====================================================
# IMAGE CHANGE DETECTION
# =====================================================

def detect_change(image1, image2):

    img1 = np.array(image1)
    img2 = np.array(image2)

    img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

    gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)

    # Difference
    diff = cv2.absdiff(gray1, gray2)

    # Threshold
    _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

    # Noise removal
    kernel = np.ones((5,5), np.uint8)

    thresh = cv2.morphologyEx(
        thresh,
        cv2.MORPH_OPEN,
        kernel
    )

    # Contours
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    result = img2.copy()

    change_count = 0

    for cnt in contours:

        area = cv2.contourArea(cnt)

        if area > 100:

            x, y, w, h = cv2.boundingRect(cnt)

            cv2.rectangle(
                result,
                (x,y),
                (x+w, y+h),
                (255,0,0),
                3
            )

            change_count += 1

    text = f'''
IMAGE CHANGE DETECTION RESULT

Total Changed Regions: {change_count}

Theory:
- Image differencing detects changed pixels
- Thresholding isolates changed regions
- Morphological operations remove noise
- Contours identify object boundaries
- Bounding boxes highlight changed objects
'''

    return diff, thresh, result, text


# =====================================================
# VIDEO MOTION DETECTION
# =====================================================



import cv2
import numpy as np
import tempfile
from moviepy import VideoFileClip

def motion_detection(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        return None, "Cannot open video."

    # Read first frame
    ret, frame1 = cap.read()

    if not ret:

        return None, "Cannot read video."

    frame1 = cv2.resize(frame1, (640, 480))

    prev_gray = cv2.cvtColor(
        frame1,
        cv2.COLOR_BGR2GRAY
    )

    # ==========================================
    # TEMP AVI OUTPUT
    # ==========================================

    temp_avi = tempfile.NamedTemporaryFile(
        suffix=".avi",
        delete=False
    ).name

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 20

    fourcc = cv2.VideoWriter_fourcc(*'XVID')

    out = cv2.VideoWriter(
        temp_avi,
        fourcc,
        fps,
        (640, 480)
    )

    motion_count = 0

    # ==========================================
    # PROCESS VIDEO
    # ==========================================

    while True:

        ret, frame2 = cap.read()

        if not ret:
            break

        frame2 = cv2.resize(frame2, (640, 480))

        gray = cv2.cvtColor(
            frame2,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.GaussianBlur(
            gray,
            (5,5),
            0
        )

        # Difference
        diff = cv2.absdiff(prev_gray, gray)

        # Threshold
        _, thresh = cv2.threshold(
            diff,
            25,
            255,
            cv2.THRESH_BINARY
        )

        # Dilate
        thresh = cv2.dilate(
            thresh,
            None,
            iterations=2
        )

        # Contours
        contours, _ = cv2.findContours(
            thresh,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for cnt in contours:

            area = cv2.contourArea(cnt)

            if area > 700:

                x, y, w, h = cv2.boundingRect(cnt)

                cv2.rectangle(
                    frame2,
                    (x,y),
                    (x+w, y+h),
                    (0,255,0),
                    2
                )

                cv2.putText(
                    frame2,
                    "Motion Detected",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0,255,0),
                    2
                )

                motion_count += 1

        out.write(frame2)

        prev_gray = gray

    cap.release()
    out.release()

    # ==========================================
    # CONVERT AVI → MP4
    # ==========================================

    final_mp4 = tempfile.NamedTemporaryFile(
        suffix=".mp4",
        delete=False
    ).name

    clip = VideoFileClip(temp_avi)

    clip.write_videofile(
        final_mp4,
        codec="libx264",
        audio=False
    )

    # ==========================================
    # RESULT TEXT
    # ==========================================

    analysis = f"""
VIDEO MOTION DETECTION RESULT

Motion Regions Detected: {motion_count}

Theory:
- Frame differencing detects motion
- Threshold separates moving pixels
- Contours identify moving objects
- Bounding boxes highlight movement
"""

    return final_mp4, analysis


# =====================================================
# X-RAY IMAGE ENHANCEMENT
# =====================================================

def enhance_xray(image):

    img = np.array(image)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8,8)
    )

    enhanced = clahe.apply(gray)

    # Sharpening
    kernel = np.array([
        [0,-1,0],
        [-1,5,-1],
        [0,-1,0]
    ])

    sharpened = cv2.filter2D(
        enhanced,
        -1,
        kernel
    )

    text = '''
X-RAY ENHANCEMENT RESULT

Techniques Used:
1. Grayscale conversion
2. CLAHE enhancement
3. Image sharpening

Theory:
- CLAHE improves local contrast
- Sharpening enhances edges and structures
- Noise visibility is reduced
- Bone structures become clearer
- Medical details become more visible
'''

    return gray, enhanced, sharpened, text


# =====================================================
# MODERN LIGHT UI DESIGN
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

textarea {

    font-size: 16px !important;

    background: #ffffff !important;

    color: #111827 !important;

    border-radius: 12px !important;

    border: 2px solid #cbd5e1 !important;
}

.block {

    border-radius: 18px !important;

    border: 1px solid #dbeafe !important;

    box-shadow: 0px 4px 15px rgba(0,0,0,0.08);

    background: white !important;
}

button {

    background: linear-gradient(to right, #3b82f6, #06b6d4) !important;

    color: white !important;

    border-radius: 12px !important;

    border: none !important;

    font-size: 16px !important;

    font-weight: bold !important;

    padding: 10px !important;
}

h1 {

    text-align: center;

    font-size: 42px !important;

    color: #2563eb !important;

    font-weight: bold;
}

footer {
    display: none !important;
}

"""


# =====================================================
# MAIN APP UI
# =====================================================

with gr.Blocks() as demo:

    gr.Markdown(
        """
        # 🧠 Advanced Image Processing Suite

        ### Multi Functional AI-Based Image Processing System
        """
    )

    # =====================================================
    # TAB 1
    # =====================================================

    with gr.Tab("📸 Image Change Detection"):

        gr.Markdown(
            "Upload two images to detect changed regions."
        )

        with gr.Row():

            img1 = gr.Image(type="pil", label="First Image")

            img2 = gr.Image(type="pil", label="Second Image")

        detect_btn = gr.Button("Detect Changes")

        with gr.Row():

            diff_output = gr.Image(label="Difference Map")

            thresh_output = gr.Image(label="Threshold Image")

        result_output = gr.Image(label="Detected Changes")

        analysis_output = gr.Textbox(
            label="Analysis",
            lines=10
        )

        detect_btn.click(
            fn=detect_change,
            inputs=[img1, img2],
            outputs=[
                diff_output,
                thresh_output,
                result_output,
                analysis_output
            ]
        )


    # =====================================================
    # TAB 2
    # =====================================================

    with gr.Tab("🎥 Video Motion Detection"):

        gr.Markdown(
            "Upload a video to detect moving objects."
        )

        video_input = gr.Video(label="Upload Video")

        motion_btn = gr.Button("Detect Motion")

        video_output = gr.Video(
            label="Motion Detection Output",
            format="mp4"
        )

        motion_analysis = gr.Textbox(
            label="Analysis",
            lines=10
        )

        motion_btn.click(
            fn=motion_detection,
            inputs=video_input,
            outputs=[
                video_output,
                motion_analysis
            ]
        )


    # =====================================================
    # TAB 3
    # =====================================================

    with gr.Tab("🩻 X-Ray Enhancement"):

        gr.Markdown(
            "Upload an X-ray image for enhancement."
        )

        xray_input = gr.Image(
            type="pil",
            label="Upload X-Ray"
        )

        enhance_btn = gr.Button(
            "Enhance X-Ray"
        )

        with gr.Row():

            gray_output = gr.Image(
                label="Gray Image"
            )

            clahe_output = gr.Image(
                label="CLAHE Enhanced"
            )

            sharp_output = gr.Image(
                label="Sharpened X-Ray"
            )

        xray_analysis = gr.Textbox(
            label="Analysis",
            lines=12
        )

        enhance_btn.click(
            fn=enhance_xray,
            inputs=xray_input,
            outputs=[
                gray_output,
                clahe_output,
                sharp_output,
                xray_analysis
            ]
        )


# =====================================================
# RUN APP
# =====================================================

demo.launch(css=custom_css)

