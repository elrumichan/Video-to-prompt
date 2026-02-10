import streamlit as st
import cv2
import replicate
import os
from PIL import Image

# Pengaturan Keamanan API (Membaca dari Streamlit Secrets)
if "REPLICATE_API_TOKEN" in st.secrets:
    os.environ["REPLICATE_API_TOKEN"] = st.secrets["REPLICATE_API_TOKEN"]

st.set_page_config(page_title="Video2Prompt AI", page_icon="🎬", layout="centered")

# --- UI STYLE ---
st.markdown("""
    <style>
    .main { background-color: #0e1117; color: white; }
    .stButton>button { width: 100%; border-radius: 20px; height: 3em; background-color: #FF4B4B; color: white; }
    </style>
    """, unsafe_allow_html=True)

st.title("🎬 Video to AI Prompt")
st.write("Ekstrak DNA visual video menjadi prompt detail untuk Sora, Kling, atau Runway.")

# --- SIDEBAR CONFIG ---
st.sidebar.header("🎨 Output Settings")
style_choice = st.sidebar.selectbox(
    "Visual Style Preset:",
    ["Cinematic Realistic", "Anime Studio", "3D Animation", "Cyberpunk Neon", "Vintage Film"]
)

STYLE_CONFIG = {
    "Cinematic Realistic": "8k resolution, highly detailed, cinematic lighting, shot on 35mm lens, masterwork.",
    "Anime Studio": "Studio Ghibli style, vibrant watercolor, clean line art, whimsical atmosphere.",
    "3D Animation": "Pixar-style 3D, octane render, stylized characters, expressive lighting.",
    "Cyberpunk Neon": "Neon-drenched, high contrast, rainy night, futuristic, moody.",
    "Vintage Film": "16mm film grain, 1970s aesthetic, nostalgic, light leaks, desaturated colors."
}

# --- CORE LOGIC ---
def extract_best_frame(video_path):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2) # Ambil frame tengah
    success, frame = cap.read()
    if success:
        path = "keyframe.jpg"
        cv2.imwrite(path, frame)
        return path
    return None

def get_ai_analysis(image_path, style):
    # Menggunakan model LLaVA-v1.5 melalui API Replicate
    model_id = "yorickvp/llava-13b:b5fce91c13f6e8000694f23340c92039d579543f89372f61db1bc36bc00022cd"
    
    with open(image_path, "rb") as img_file:
        output = replicate.run(
            model_id,
            input={
                "image": img_file,
                "prompt": "Analyze this video frame. Describe the character, their clothes, their action, and the environment in a highly detailed paragraph for a video generation prompt."
            }
        )
    
    description = "".join(output)
    return f"{description} Style: {STYLE_CONFIG[style]}"

# --- APP INTERFACE ---
uploaded_video = st.file_uploader("Upload video kamu di sini", type=["mp4", "mov", "avi"])

if uploaded_video:
    # Save temp video
    with open("input_video.mp4", "wb") as f:
        f.write(uploaded_video.getbuffer())
    
    st.video(uploaded_video)
    
    if st.button("Generate Master Prompt ✨"):
        if "REPLICATE_API_TOKEN" not in os.environ:
            st.error("API Token belum dikonfigurasi! Masukkan di Secrets.")
        else:
            with st.spinner("Menganalisis visual..."):
                frame_path = extract_best_frame("input_video.mp4")
                if frame_path:
                    final_prompt = get_ai_analysis(frame_path, style_choice)
                    
                    st.subheader("🚀 Hasil Prompt Detail:")
                    st.code(final_prompt, language="text")
                    st.success("Salin prompt di atas ke AI Video Generator favoritmu!")
                else:
                    st.error("Gagal memproses video.")

st.divider()
st.caption("Ditenagai oleh LLaVA-13B & Streamlit Cloud")
