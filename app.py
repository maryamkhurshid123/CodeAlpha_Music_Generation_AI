import gradio as gr
from transformers import pipeline
import scipy.io.wavfile
import numpy as np
import os

# 1. Load the MusicGen Model
synthesizer = pipeline("text-to-audio", model="facebook/musicgen-small")

def generate_music(text_prompt):
    if not text_prompt:
        return None, "⚠️ Please describe the music first!"
    
    # Music Generation
    music_output = synthesizer(text_prompt, forward_params={"do_sample": True})
    audio_data = music_output["audio"]
    sampling_rate = music_output["sampling_rate"]
    
    output_filename = "ai_composition.wav"
    scipy.io.wavfile.write(output_filename, rate=sampling_rate, data=audio_data.T)
    
    return output_filename, f"✅ Successfully composed: {text_prompt}"

# 2. Professional Dark Music Studio CSS
custom_css = """
#main-container {
    background-color: #050505; 
    padding: 30px; 
    border-radius: 20px;
    border: 1px solid #222;
}
#title {
    color: #BB86FC; 
    font-size: 35px; 
    font-weight: bold; 
    text-shadow: 0 0 15px #BB86FC;
}
.gr-button-primary {
    background: linear-gradient(135deg, #6200EE 0%, #03DAC6 100%) !important; 
    border: none !important;
    color: black !important;
    font-weight: bold !important;
}
.gr-button-primary:hover {
    transform: scale(1.03); 
    box-shadow: 0 0 20px #6200EE;
    transition: 0.3s;
}
#status-box textarea, #input-box textarea {
    background-color: #121212 !important;
    color: #03DAC6 !important;
    border: 1px solid #333 !important;
}
label { color: #BB86FC !important; }
"""

# 3. UI Setup
with gr.Blocks(css=custom_css, theme=gr.themes.Default()) as demo:
    with gr.Column(elem_id="main-container"):
        # Header Section
        gr.HTML("""
            <div style='text-align: center; margin-bottom: 25px;'>
                <h1 id='title'>🎼 CODEALPHA DARK STUDIO 🎧</h1>
                <p style='font-size: 18px; color: #BB86FC; font-weight: bold;'>
                    Official Internship Task 3 | AI Music Composer 🎵
                </p>
            </div>
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                music_input = gr.Textbox(
                    label="🎹 Composition Prompt", 
                    placeholder="Describe your sound... (e.g., Synthwave with heavy bass)",
                    lines=4,
                    elem_id="input-box"
                )
                
                gr.Examples(
                    examples=["Lofi hip hop beat", "Dark cinematic synth", "Cyberpunk techno", "Relaxing piano melody"],
                    inputs=music_input
                )
                
                generate_btn = gr.Button("START COMPOSITION ✨", variant="primary")
            
            with gr.Column(scale=1):
                audio_output = gr.Audio(
                    label="🎧 Mastered Audio", 
                    type="filepath"
                )
                status_msg = gr.Textbox(
                    label="📡 Studio Status", 
                    interactive=False, 
                    elem_id="status-box"
                )

        # Updated Footer with High Visibility Branding
        gr.HTML("""
            <div style='text-align: center; margin-top: 40px; padding: 20px; border-top: 1px solid #333;'>
                <p style='font-family: monospace; font-size: 14px; color: #666; margin-bottom: 8px;'>
                    [ SYSTEM STATUS: <span style='color: #03DAC6;'>READY</span> ]
                </p>
                <p style='font-family: Arial, sans-serif; font-size: 20px; color: #FFFFFF; font-weight: bold; letter-spacing: 3px; text-shadow: 0 0 10px rgba(187, 134, 252, 0.5);'>
                    POWERED BY CODEALPHA AI LABS
                </p>
                <p style='color: #03DAC6; font-family: "Courier New", monospace; font-size: 15px; margin-top: 10px; font-weight: bold;'>
                    CORE ARCHITECTURE BY: MARYAM KHURSHID
                </p>
                <p style='color: #444; font-size: 12px; margin-top: 12px;'>Official Internship Task 3 • 2026 Studio Edition</p>
            </div>
        """)

    # FIXED: show_progress="hidden" parameter add kar diya gaya hai
    generate_btn.click(
        fn=generate_music, 
        inputs=music_input, 
        outputs=[audio_output, status_msg],
        show_progress="hidden"
    )

if __name__ == "__main__":
    demo.launch()