import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array
from PIL import Image, ImageOps
import numpy as np
import os
import groq
import time

# ==========================================
# CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="PlantCare AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Session State
if 'prediction' not in st.session_state:
    st.session_state['prediction'] = None

# Constants
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
MODEL_PATH = "plant_model.h5"
DATASET_PATH = "New Plant Diseases Dataset(Augmented)" 
GROQ_API_KEY = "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"

# Class Labels
CLASS_NAMES = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight',
    'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy',
    'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

# ==========================================
# CUSTOM CSS & STYLING
# ==========================================
def inject_custom_css(page_bg_url=None):
    
    # Theme Defaults
    if page_bg_url is None:
        # Default Forest Theme
        page_bg_url = "https://images.unsplash.com/photo-1542273917363-3b1817f69a2d?ixlib=rb-1.2.1&auto=format&fit=crop&w=1950&q=80"
    
    st.markdown(f"""
    <style>
    /* Dynamic Background Image */
    .stApp {{
        background-image: url("{page_bg_url}");
        background-attachment: fixed;
        background-size: cover;
    }}
    
    /* Overlay Container - Make it distinctly White */
    .main .block-container {{
        max-width: 95%;
        padding-top: 2rem;
        padding-bottom: 2rem;
        background-color: rgba(255, 255, 255, 0.95); /* Nearly Opaque White */
        border-radius: 20px;
        margin-top: 20px;
        margin-bottom: 20px;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
        backdrop-filter: blur(5px);
    }}
    
    /* Horizontal Header Box Styling (Top Bar) - Pure White */
    header {{
        background-color: #ffffff !important;
    }}
    
    /* Headings */
    h1, h2, h3, h4 {{
        color: #000000; /* Force Black Headings */
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-weight: 800;
        text-shadow: 1px 1px 2px rgba(255,255,255,0.8);
    }}
    
    /* Global Text */
    .stMarkdown, .stText, p, li, span, div {{
        color: #000000 !important;
    }}
    
    /* Sidebar */
    [data-testid="stSidebar"] {{
        background-color: #ffffff;
        border-right: 2px solid #000000; /* Black Border */
    }}
    [data-testid="stSidebar"] * {{
        color: #000000 !important;
        font-weight: bold;
    }}
    
    /* Buttons */
    .stButton>button {{
        background-color: #00695c;
        color: white !important;
        border-radius: 25px;
        padding: 12px 30px;
        font-weight: bold;
        border: none;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        transition: transform 0.2s;
    }}
    .stButton>button:hover {{
        transform: scale(1.05);
        background-color: #004d40;
    }}

    /* --- UPLOAD BOX STYLING (White Text Request) --- */
    [data-testid="stFileUploader"] {{
        background-color: #004d40; /* Dark Green Background */
        border: 2px dashed #ffffff;
        border-radius: 15px;
        padding: 20px;
    }}
    /* Force White Text Inside Upload Box */
    [data-testid="stFileUploader"] section > div > div > small,
    [data-testid="stFileUploader"] section > div > div > span,
    [data-testid="stFileUploader"] p {{
        color: #ffffff !important;
        font-weight: bold;
    }}
    /* Browse Button Inside Uploader */
    [data-testid="stFileUploader"] button {{
        background-color: #ffffff !important;
        color: #004d40 !important; /* Dark Green Text */
        border: none !important;
    }}
    
    /* --- EXPANDER STYLING (Completely Fixed Interactions) --- */
    
    /* 1. Base State (Closed) */
    .streamlit-expanderHeader {{
        background-color: #ffffff !important;
        color: #000000 !important;
        border: 1px solid #000000 !important;
        border-radius: 8px !important;
    }}
    
    /* 2. Hover State */
    .streamlit-expanderHeader:hover {{
        background-color: #f1f8e9 !important; /* Very Light Green */
        color: #004d40 !important; /* Dark Green Text on Hover */
        border-color: #004d40 !important;
    }}
    
    /* 3. Clicked / Focused / Active State - Prevent Default Black/Blue */
    .streamlit-expanderHeader:focus,
    .streamlit-expanderHeader:focus-visible,
    .streamlit-expanderHeader:active {{
        background-color: #e8f5e9 !important; /* Light Agriculture Green */
        color: #1b5e20 !important; /* Dark Green Text */
        outline: none !important; /* Remove focus outline */
        box-shadow: none !important;
        border-color: #1b5e20 !important;
    }}
    
    /* 4. While Expanded (Open) */
    .streamlit-expanderHeader[aria-expanded="true"] {{
        background-color: #e8f5e9 !important; /* Keep Light Green when open */
        color: #1b5e20 !important; /* Dark Green Text */
        border-color: #1b5e20 !important;
    }}
    
    /* Ensure Icon & Text inherit correct color */
    .streamlit-expanderHeader p, 
    .streamlit-expanderHeader span {{
        color: inherit !important;
    }}
    .streamlit-expanderHeader svg {{
        fill: currentColor !important;
    }}

    /* Content Area */
    .streamlit-expanderContent {{
        background-color: #ffffff !important;
        border: 1px solid #1b5e20 !important; /* Match active header border */
        border-top: none;
        border-radius: 0 0 10px 10px;
        color: #000000 !important;
    }}
    
    /* Global Elements inside Expander */
    .streamlit-expanderContent p, 
    .streamlit-expanderContent li, 
    .streamlit-expanderContent span, 
    .streamlit-expanderContent div {{
        color: #000000 !important;
    }}
    
    /* Feature Cards */
    .feature-card {{
        background-color: white;
        padding: 20px;
        border-radius: 20px;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.15);
        text-align: center;
        transition: transform 0.3s;
        margin-bottom: 20px;
        border: 1px solid rgba(0,0,0,0.1);
    }}
    .feature-card:hover {{
        transform: translateY(-5px);
        box-shadow: 0 8px 20px rgba(0,0,0,0.2);
    }}
    .feature-card h4 {{
        color: #000000 !important;
        margin-bottom: 5px;
    }}
    
    /* Result Box */
    .diagnosis-box {{
        background-color: #ffffff; 
        padding: 25px; 
        border-radius: 15px;
        border-left: 8px solid #ff9800;
        box-shadow: 0 4px 10px rgba(0,0,0,0.15);
    }}
    
    .stProgress > div > div > div > div {{
        background-color: #2e7d32;
    }}
    
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# AI MODEL SECTIONS
# ==========================================

def build_model():
    base_model = MobileNetV2(
        weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    base_model.trainable = False
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.2)(x)
    predictions = Dense(38, activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def load_trained_model():
    if os.path.exists(MODEL_PATH):
        try:
            return load_model(MODEL_PATH)
        except:
            return None
    return None

def preprocess_image(image):
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = ImageOps.fit(image, (IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
    img_array = img_to_array(image)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    return img_array

def get_groq_explanation(plant_name, disease_name, mode="diagnosis"):
    """
    Robust API call with fallback content & Multi-Links.
    """
    # Create multi-links string to append
    search_links = f"""
    ### 🔗 Helpful Resources
    1.  [🔍 **Google Search**: Cure for {plant_name} {disease_name}](https://www.google.com/search?q=how+to+cure+{plant_name}+{disease_name})
    2.  [📖 **Gardening Know How**: Guide on {disease_name}](https://www.gardeningknowhow.com/search?q={disease_name})
    3.  [🌿 **RHS Gardening**: Plant Advice](https://www.rhs.org.uk/search?query={plant_name})
    """
    
    fallback_diagnosis = f"""
    ### ⚠️ Automated Analysis (AI Offline)
    **Plant**: {plant_name}
    **Condition**: {disease_name}
    
    **General Advice**:
    1.  **Isolation**: Separate this plant from healthy ones immediately.
    2.  **Pruning**: Remove affected leaves carefully.
    3.  **Treatment**: Consider a copper-based fungicide or neem oil.
    
    {search_links}
    """
    
    fallback_cultivation = f"""
    ### ⚠️ Automated Guide (AI Offline)
    **Cultivation Tips for {plant_name}**:
    
    -   **Soil**: Well-draining, nutrient-rich soil is usually best.
    -   **Water**: Water when top inch of soil is dry. Avoid overwatering.
    -   **Sunlight**: Most fruit-bearing plants need 6-8 hours of sun.
    
    {search_links}
    """

    try:
        client = groq.Client(api_key=GROQ_API_KEY)
        
        if mode == "diagnosis":
            prompt = f"""
            Act as a professional botanist.
            Plant: {plant_name}
            Condition: {disease_name}
            
            Provide a response in Markdown with these EXACT headers:
            ### 🌱 About the Plant 
            (1 sentence summary)

            ### 🤒 Why did this happen?
            (Identify cause: virus, bacteria, fungus, or pest)

            ### 💊 Cure & Solutions
            (3 bullet points on how to fix it immediately)
            """
        else: # cultivation
             prompt = f"""
            Provide a detailed cultivation guide for **{plant_name}**.
            Focus on:
            1. 🧪 **Soil Type**: optimal pH and texture.
            2. 💧 **Watering**: Frequency and amount.
            3. ☀️ **Sunlight**: Hours of direct/indirect light.
            4. 🌡️ **Climate**: Temperature range.
            5. 🐛 **Common Pests**: What to watch out for.
            
            Format as a clean Markdown list.
            """
            
        completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}], model="llama3-8b-8192"
        )
        # Append links to the AI response
        return completion.choices[0].message.content + "\n" + search_links
        
    except Exception as e:
        return fallback_diagnosis if mode == "diagnosis" else fallback_cultivation

# ==========================================
# MAIN APP
# ==========================================

def main():
    
    st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3024/3024476.png", width=120)
    st.sidebar.title("PlantCare AI")
    st.sidebar.markdown("**Your Digital Plant Doctor** 🩺")
    
    menu = ["Home", "Diagnose Plant", "Cultivation Guide", "About & Solutions", "Future Applications"]
    choice = st.sidebar.radio("Navigation", menu)

    # --- DYNAMIC BACKGROUND LOGIC ---
    if choice in ["Cultivation Guide", "About & Solutions"]:
        # Vibrant Flower Field Background (Multi-colored)
        inject_custom_css("https://images.unsplash.com/photo-1533038590840-1cde6e668a91?ixlib=rb-1.2.1&auto=format&fit=crop&w=1950&q=80")
    else:
        # Default Forest/Tree Background
        inject_custom_css("https://images.unsplash.com/photo-1542273917363-3b1817f69a2d?ixlib=rb-1.2.1&auto=format&fit=crop&w=1950&q=80")

    # --- HOME PAGE ---
    if choice == "Home":
        st.markdown("<h1 style='text-align: center; font-size: 3em;'>🌿 PlantCare AI</h1>", unsafe_allow_html=True)
        st.markdown("<h3 style='text-align: center; color: #333;'>Detect. Diagnose. Cure.</h3>", unsafe_allow_html=True)
        
        st.write("") 
        st.write("") 
        
        c_left, c_right = st.columns([1, 1])
        
        with c_left:
            st.write("") 
        
        with c_right:
            st.markdown("### ✨ Key Features")
            
            st.markdown("""
            <div class="feature-card">
                <img src="https://cdn-icons-png.flaticon.com/512/2928/2928892.png" width="60">
                <h4>Snap a Photo</h4>
                <p>Upload a clear <b>leaf image</b>.</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="feature-card">
                <img src="https://cdn-icons-png.flaticon.com/512/2103/2103633.png" width="60">
                <h4>AI Diagnosis</h4>
                <p>Instant disease detection.</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="feature-card">
                <img src="https://cdn-icons-png.flaticon.com/512/3063/3063822.png" width="60">
                <h4>Get Solutions</h4>
                <p>Receive expert treatment advice.</p>
            </div>
            """, unsafe_allow_html=True)

    # --- DIAGNOSE PAGE ---
    elif choice == "Diagnose Plant":
        st.markdown("## 🔍 Plant Doctor")
        
        col1, col2 = st.columns([1, 1], gap="medium")
        
        with col1:
            st.info("📸 **Upload Image Here**")
            uploaded_file = st.file_uploader("Select Image", type=["jpg", "png", "jpeg"])
            if uploaded_file:
                image = Image.open(uploaded_file)
                st.image(image, caption="Your Plant", use_container_width=True)
        
        with col2:
            st.markdown("### 🧠 Analysis Result")
            if uploaded_file:
                if st.button("Run Diagnosis"):
                    with st.spinner("Analyzing Leaf Texture..."):
                        
                        model = load_trained_model()
                        
                        if model:
                            processed_img = preprocess_image(image)
                            predictions = model.predict(processed_img)
                            idx = np.argmax(predictions)
                            conf = np.max(predictions)
                            label = CLASS_NAMES[idx]
                            
                            if "___" in label:
                                plant, disease = label.split("___")
                            else:
                                plant, disease = "Unknown", label
                            
                            plant = plant.replace("_", " ")
                            disease = disease.replace("_", " ")
                            
                            st.session_state['prediction'] = {'plant': plant, 'disease': disease, 'conf': conf}
                        else:
                            time.sleep(1.5)
                            plant = "Tomato"
                            disease = "Bacterial Spot"
                            conf = 0.94
                            st.session_state['prediction'] = {'plant': plant, 'disease': disease, 'conf': conf}
                            st.warning("⚠️ Using Demo Mode")

                        prediction = st.session_state['prediction']
                        st.markdown(f"""
                        <div class="diagnosis-box">
                            <h2 style="margin:0;">{prediction['plant']}</h2>
                            <h4 style="margin:0;">{prediction['disease']}</h4>
                            <p style="margin-top:10px;"><b>Confidence:</b> {int(prediction['conf']*100)}%</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.progress(int(prediction['conf']*100))
                        
                        st.markdown("### 📝 Doctor's Note")
                        with st.spinner("Consulting AI Specialist..."):
                            advice = get_groq_explanation(prediction['plant'], prediction['disease'], mode="diagnosis")
                            st.markdown(advice)

    # --- CULTIVATION GUIDE ---
    elif choice == "Cultivation Guide":
        st.markdown("## 🌱 Cultivation Guide")
        
        prediction = st.session_state.get('prediction')
        
        if prediction:
            st.success(f"Showing cultivation tips for **{prediction['plant']}**.")
            
            with st.spinner("Fetching Growing Conditions..."):
                advice = get_groq_explanation(prediction['plant'], prediction['disease'], mode="cultivation")
                st.markdown(advice)
            
        else:
            st.info("⚠️ Please upload and diagnose a plant image first.")
            st.image("https://images.unsplash.com/photo-1591857177580-dc82b9e4e1aa?ixlib=rb-1.2.1&auto=format&fit=crop&w=1350&q=80", use_container_width=True)

    # --- ABOUT & SOLUTIONS ---
    elif choice == "About & Solutions":
        st.markdown("## ℹ️ About & Solutions")
        st.write("**PlantCare AI** provides immediate solutions to agricultural problems.")
        
        st.markdown("### 📚 Top Questions & Answers")
        
        # NOTE: CSS styling forces these expanders to be white bg/black text
        with st.expander("1. My plant leaves are turning yellow. Why?"):
            st.write("This often indicates **overwatering**, **nutrient deficiency** (Nitrogen), or insufficient sunlight. Check your soil moisture first.")
            st.markdown("[See Nitrogen Deficiency Guide](https://www.google.com/search?q=nitrogen+deficiency+in+plants)")

        with st.expander("2. What are those black spots on my tomatoes?"):
            st.write("Likely 'Bacterial Spot' or 'Early Blight'. Treatment involves copper fungicides and removing affected leaves.")
            
        with st.expander("3. How do I prevent fungal infections?"):
            st.write("Avoid overhead watering. Water at the base of the plant early in the morning so leaves dry quickly. Ensure good air circulation.")

        with st.expander("4. When is the best time to water my garden?"):
            st.write("**Early Morning (5 AM - 9 AM)** is best. It reduces evaporation and allows leaves to dry before nightfall, preventing fungus.")

        with st.expander("5. How do I get rid of aphids naturally?"):
            st.write("Spray with a mixture of **water and dish soap**, or introduce **ladybugs** to your garden.")

    # --- FUTURE APPLICATIONS ---
    elif choice == "Future Applications":
        st.markdown("## 🚀 Future Applications")
        st.write("Integrating AI with modern and traditional farming.")
        
        prediction = st.session_state.get('prediction')
        plant_context = prediction['plant'] if prediction else "crops"
        
        c1, c2 = st.columns(2)
        
        with c1:
            st.markdown(f"""
            <div class="feature-card">
                <h3 style="color:#2e7d32;">🚜 Smart Auto-Farming</h3>
                <p>
                In large-scale {plant_context} farming, automated rovers can scan thousands of acres. 
                Applying this AI allows for 'Precision Agriculture'—spraying pesticides only on the specific 
                plants that show symptoms like {prediction['disease'] if prediction else 'disease'}, reducing chemical usage by 90%.
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
            <div class="feature-card">
                <h3 style="color:#2e7d32;">🌾 Traditional Farming</h3>
                <p>
                For traditional farmers without high-tech gear, this app serves as a pocket expert. 
                Instead of waiting days for an agricultural extension officer, a farmer can instantly identify 
                threats to their {plant_context} yield and use organic remedies immediately.
                </p>
            </div>
            """, unsafe_allow_html=True)
            
        with c2:
            st.markdown(f"""
            <div class="feature-card">
                <h3 style="color:#2e7d32;">🏡 Urban Smart Gardens</h3>
                <p>
                Urban gardening is growing. Integrating this AI into IoT watering systems allows your 
                balcony garden to self-diagnose. If your {plant_context} needs more sun or less water, 
                the system can alert you or adjust irrigation automatically.
                </p>
            </div>
            """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
