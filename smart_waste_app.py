import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import joblib
import os
from PIL import Image
from google import genai

# --------------------------------
# 1. Streamlit Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Smart Waste Management System",
    page_icon="♻️",
    layout="wide"
)


# ==========================================
# BEAUTIFUL WEBSITE DESIGN
# ==========================================

st.markdown("""
<style>

/* Main page background */
.stApp {
    background: linear-gradient(
        135deg,
        #e8f5e9 0%,
        #f1f8e9 50%,
        #e0f2f1 100%
    );
}

/* Main content width */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Main headings */
h1 {
    color: #14532d !important;
    font-weight: 800 !important;
}

h2 {
    color: #166534 !important;
    font-weight: 750 !important;
}

h3 {
    color: #15803d !important;
    font-weight: 700 !important;
}

/* Normal text */
p, label, li {
    color: #264b36;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(
        90deg,
        #15803d,
        #16a34a
    );
    color: white !important;
    border: none;
    border-radius: 12px;
    padding: 0.65rem 1.2rem;
    font-weight: 700;
    transition: all 0.3s ease;
    box-shadow: 0 4px 12px rgba(22, 101, 52, 0.18);
}

.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #166534,
        #15803d
    );
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(22, 101, 52, 0.28);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #dceddf;
    border-radius: 14px;
    padding: 7px;
    gap: 8px;
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 10px;
    color: #166534;
    font-weight: 700;
    padding: 10px 18px;
}

.stTabs [aria-selected="true"] {
    background: #15803d !important;
    color: white !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #f0fdf4;
    border: 2px dashed #22a06b;
    border-radius: 15px;
    padding: 15px;
}

/* Metrics */
[data-testid="stMetric"] {
    background: linear-gradient(
        135deg,
        #dcfce7,
        #bbf7d0
    );
    border: 1px solid #86c99c;
    border-radius: 15px;
    padding: 18px;
    box-shadow: 0 4px 12px rgba(20, 83, 45, 0.08);
}

[data-testid="stMetricValue"] {
    color: #166534;
    font-weight: 800;
}

/* Success messages */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #bbd9c3;
    border-radius: 12px;
    overflow: hidden;
}

/* Select boxes and text inputs */
[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-baseweb="textarea"] > div {
    border-radius: 10px;
    border-color: #86b99a;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: #f0fdf4;
    border: 1px solid #c6e7cf;
    border-radius: 14px;
    padding: 12px;
    margin-bottom: 10px;
}

/* Dividers */
hr {
    border-color: #b7d9c0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #dcfce7,
        #ecfdf5
    );
}

/* Images */
.stImage img {
    border-radius: 15px;
}

/* Captions */
.stCaption {
    color: #52745d;
}

</style>
""", unsafe_allow_html=True)



st.title("♻️ Smart Waste Management System")

st.write(
    "An AI-powered system for waste identification, "
    "recycling and waste reduction."
)

# --------------------------------
# 2. File Paths
# --------------------------------

# --------------------------------
# 2. File Paths
# --------------------------------

BASE_PATH = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_PATH, "RealWaste_cnn.keras")

ENCODER_PATH = os.path.join(BASE_PATH, "label_encoder.pkl")

CSV_PATH = os.path.join(BASE_PATH, "Waste.csv")

# --------------------------------
# 3. Load CNN Model
# --------------------------------

@st.cache_resource
def load_cnn_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_cnn_model()

# --------------------------------
# 4. Load Label Encoder
# --------------------------------

@st.cache_resource
def load_label_encoder():
    return joblib.load(ENCODER_PATH)

label_encoder = load_label_encoder()

# --------------------------------
# 5. Load Waste CSV
# --------------------------------


@st.cache_data
def load_waste_csv():
    return pd.read_csv(CSV_PATH)

waste_df = load_waste_csv()

# Check whether CSV loaded successfully
st.success("Waste CSV loaded successfully!")


# --------------------------------
# 6. Display Loading Status
# --------------------------------

st.success("CNN model loaded successfully!")

st.success("Label encoder loaded successfully!")

st.success("Waste CSV loaded successfully!")

st.subheader("Waste Dataset Preview")

st.dataframe(waste_df.head())

st.write("Total waste categories:", len(label_encoder.classes_))


# --------------------------------
# 7. AI Waste Identification
# --------------------------------

st.header("🔍 AI Waste Identification")

st.write("Upload a waste image to identify its category.")

uploaded_file = st.file_uploader(
    "Choose a waste image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Display uploaded image
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Waste Image", width=300)

    # Preprocess image
    resized_image = image.resize((224, 224))

    image_array = np.array(resized_image) / 255.0

    image_array = np.expand_dims(image_array, axis=0)

    # Predict waste category
    prediction = model.predict(image_array, verbose=0)

    predicted_class = np.argmax(prediction, axis=1)[0]

    predicted_category = label_encoder.inverse_transform(
        [predicted_class]
    )[0]

    confidence = float(np.max(prediction)) * 100

    # Display prediction
    st.success(f"Predicted Waste Category: {predicted_category}")

    st.metric("Prediction Confidence", f"{confidence:.2f}%")

    # --------------------------------
    # 8. Waste CSV Information
    # --------------------------------

    matched_row = waste_df[
        waste_df["Category"].str.lower() ==
        predicted_category.lower()
    ]

    if not matched_row.empty:

        weight = matched_row.iloc[0]["Weight_grams"]

        material_code = matched_row.iloc[0]["Material_Code"]

        st.subheader("Waste Reference Information")

        st.write("Reference Weight:", weight, "grams")

        st.write("Material Code:", material_code)

        st.caption(
            "Note: Reference weight is taken from your CSV. "
            "It is not the actual weight of the uploaded image."
        )

    # --------------------------------
    # 9. Smart Waste Sorting Priority
    # --------------------------------

    st.subheader("♻️ Smart Waste Sorting Priority")

    sorting_guidance = {
        "Plastic": [
            "Separate plastic from other waste.",
            "Keep recyclable plastic clean and dry.",
            "Send suitable plastic to an authorized recycler."
        ],

        "Glass": [
            "Separate glass from general waste.",
            "Handle broken glass carefully.",
            "Send recyclable glass to a glass recycling facility."
        ],

        "Paper": [
            "Keep paper clean and dry.",
            "Separate paper from wet waste.",
            "Send recyclable paper for recycling."
        ],

        "Cardboard": [
            "Flatten cardboard boxes.",
            "Keep cardboard dry.",
            "Send clean cardboard for recycling."
        ],

        "Metal": [
            "Separate metal waste.",
            "Keep recyclable metal separate from general waste.",
            "Send it to an authorized metal recycler."
        ],

        "Miscellaneous Trash": [
            "Separate this waste from recyclable materials.",
            "Check whether any parts can be reused.",
            "Dispose of non-recyclable waste appropriately."
        ],

        "Textile Trash": [
            "Separate textile waste from other waste.",
            "Reuse or donate wearable clothes.",
            "Send suitable textile waste to textile recyclers."
        ],

        "Vegetation": [
            "Separate leaves and plant waste.",
            "Use suitable garden waste for composting.",
            "Avoid mixing it with plastic and other dry waste."
        ],

        "Food Organics": [
            "Separate food waste from dry waste.",
            "Use suitable food waste for composting.",
            "Avoid mixing food waste with recyclable materials."
        ]
    }

    instructions = sorting_guidance.get(
        predicted_category,
        ["Separate the waste and check local disposal guidelines."]
    )

    st.write("Sorting instructions:")

    for instruction in instructions:
        st.write("✅", instruction)




# --------------------------------
# 10. Waste-to-Business Idea Generator
# --------------------------------

st.header("💡 Waste-to-Business Idea Generator")

st.write(
    "Generate creative business ideas by reusing "
    "waste materials with the help of Gemini AI."
)

# Gemini API configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-3.5-flash-lite"


# Function to generate business ideas
def generate_business_ideas(waste_category):

    if not GEMINI_API_KEY:
        raise ValueError("Gemini API key is not configured.")

    client = genai.Client(api_key=GEMINI_API_KEY)

    prompt = f"""
    You are an expert in waste management and sustainable businesses.

    Generate 3 practical and creative business ideas using:

    Waste Category: {waste_category}

    For each business idea, provide:

    1. Business Name
    2. Business Concept
    3. Raw Materials Required
    4. How the Waste is Converted into a Product
    5. Target Customers
    6. Environmental Benefits
    7. Potential Revenue Opportunities

    Keep the explanation simple and suitable for beginners.
    Suggest realistic ideas and avoid unsupported profit guarantees.
    """

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    return response.text


# Create two tabs
image_tab, text_tab = st.tabs(
    ["📷 Image-Based Ideas", "✍️ Text-Based Ideas"]
)


# --------------------------------
# Image-Based Business Ideas
# --------------------------------

with image_tab:

    st.subheader("Generate Ideas from Waste Image")

    business_image = st.file_uploader(
        "Upload a waste image",
        type=["jpg", "jpeg", "png"],
        key="business_image"
    )

    if business_image is not None:

        image = Image.open(business_image).convert("RGB")

        st.image(
            image,
            caption="Uploaded Waste Image",
            width=250
        )

        if st.button("Generate Business Ideas from Image"):

            with st.spinner("Identifying waste and generating ideas..."):

                try:

                    resized_image = image.resize((224, 224))

                    image_array = np.array(resized_image) / 255.0

                    image_array = np.expand_dims(image_array, axis=0)

                    prediction = model.predict(
                        image_array,
                        verbose=0
                    )

                    predicted_class = np.argmax(
                        prediction, axis=1
                    )[0]

                    predicted_category = label_encoder.inverse_transform(
                        [predicted_class]
                    )[0]

                    st.success(
                        f"Identified Waste: {predicted_category}"
                    )

                    ideas = generate_business_ideas(
                        predicted_category
                    )

                    st.subheader("Generated Business Ideas")

                    st.markdown(ideas)

                except Exception as e:

                    st.error(f"Error: {e}")


# --------------------------------
# Text-Based Business Ideas
# --------------------------------


# Text-Based Business Ideas

with text_tab:

    st.subheader("Generate Ideas from Waste Material")

    waste_category_input = st.selectbox(
        "Select Waste Category",
        sorted(waste_df["Category"].dropna().unique())
    )

    if st.button("Generate Business Ideas from Text"):

        with st.spinner("Generating business ideas..."):

            try:
                ideas = generate_business_ideas(
                    waste_category_input
                )

                st.subheader("Generated Business Ideas")

                st.markdown(ideas)

            except Exception as e:
                st.error(f"Error: {e}")
                
                
                
                
                
# ==========================================
# 11. AI-POWERED WASTE ASSISTANT (CHATBOT)
# ==========================================

st.header("🤖 AI-Powered Waste Assistant")

st.write(
    "Ask questions about waste segregation, recycling, "
    "reuse and waste management."
)


def generate_waste_answer(user_question):

    if not GEMINI_API_KEY:
        raise ValueError("Gemini API key is not configured.")

    client = genai.Client(api_key=GEMINI_API_KEY)

    # Get waste category information from CSV
    csv_information = waste_df.to_string(index=False)

    prompt = f"""
    You are a helpful AI Waste Management Assistant.

    Use the following waste dataset information:

    {csv_information}

    Answer the user's question in simple language.

    Explain waste segregation, recycling, reuse,
    composting and waste reduction where relevant.

    Do not invent actual measurements from the CSV.
    The weight values are illustrative reference values.

    User Question: {user_question}
    """

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    return response.text


# Store chatbot conversation
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# Display previous messages
for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat input
user_question = st.chat_input(
    "Ask me anything about waste management..."
)


if user_question:

    # Display user message
    st.session_state.chat_history.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.markdown(user_question)

    # Generate AI answer
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                answer = generate_waste_answer(user_question)

                st.markdown(answer)

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:

                st.error(f"Error: {e}")


# Clear conversation button
if st.button("Clear Chat"):

    st.session_state.chat_history = []

    st.rerun()





# ==========================================
# 12. WASTE REDUCTION RECOMMENDATIONS
# ==========================================

st.header("🌱 Waste Reduction Recommendations")

st.write(
    "Select a waste category to receive practical "
    "recommendations for reducing and managing waste."
)


# Recommendations for each waste category
waste_recommendations = {

    "Plastic": [
        "Use reusable shopping bags instead of plastic bags.",
        "Avoid single-use plastic bottles and containers.",
        "Reuse plastic containers whenever safe and suitable.",
        "Separate recyclable plastic and send it to authorized recyclers."
    ],

    "Glass": [
        "Reuse glass jars and bottles for storage.",
        "Avoid throwing reusable glass containers away.",
        "Separate glass from other waste.",
        "Send recyclable glass to appropriate recycling facilities."
    ],

    "Paper": [
        "Use both sides of paper before discarding it.",
        "Prefer digital documents when possible.",
        "Reuse old newspapers for packaging.",
        "Recycle clean and dry paper."
    ],

    "Cardboard": [
        "Reuse cardboard boxes for storage and packaging.",
        "Flatten cardboard boxes to save storage space.",
        "Avoid allowing cardboard to become wet.",
        "Send clean cardboard for recycling."
    ],

    "Metal": [
        "Reuse suitable metal containers.",
        "Avoid unnecessary disposable metal products.",
        "Separate metal waste from general waste.",
        "Send recyclable metal to authorized recyclers."
    ],

    "Miscellaneous Trash": [
        "Check whether items can be repaired or reused.",
        "Avoid unnecessary disposable products.",
        "Separate recyclable materials before disposal.",
        "Follow local waste disposal guidelines."
    ],

    "Textile Trash": [
        "Donate wearable clothes.",
        "Repair damaged clothes instead of discarding them.",
        "Reuse old fabrics as cleaning cloths.",
        "Send unsuitable textile waste to textile recycling facilities."
    ],

    "Vegetation": [
        "Convert suitable leaves and garden waste into compost.",
        "Use dry leaves as garden mulch.",
        "Avoid burning garden waste.",
        "Separate plant waste from plastic and other materials."
    ],

    "Food Organics": [
        "Plan meals to reduce food wastage.",
        "Store food properly to prevent spoilage.",
        "Convert suitable food scraps into compost.",
        "Donate safe surplus food whenever possible."
    ]
}


# Select waste category
selected_waste = st.selectbox(
    "Choose Waste Category",
    sorted(waste_df["Category"].dropna().unique()),
    key="recommendation_category"
)


# Display recommendations
if st.button("Get Waste Reduction Recommendations"):

    st.subheader(
        f"Recommendations for {selected_waste}"
    )

    recommendations = waste_recommendations.get(
        selected_waste,
        ["Follow local waste management guidelines."]
    )

    for recommendation in recommendations:

        st.write("✅", recommendation)

    st.success(
        "Recommendations generated successfully!"
    )
