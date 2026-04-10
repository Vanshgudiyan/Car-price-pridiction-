import streamlit as st
import pickle
import pandas as pd
import os
import sys

# =====================================
# RENDER UI IMMEDIATELY (before loading model)
# This prevents blank page if model fails to load
# =====================================

st.set_page_config(page_title="Car Price Predictor", layout="wide")
st.title("🚗 Car Price Prediction App")
st.markdown("---")

# =====================================
# DEBUG: Show current working directory
# =====================================
current_dir = os.getcwd()
st.sidebar.write(f"**Debug Info:**")
st.sidebar.write(f"Working Directory: `{current_dir}`")
st.sidebar.write(f"Python Version: `{sys.version.split()[0]}`")

# =====================================
# LOAD MODEL WITH ERROR HANDLING
# =====================================
model = None
model_error = None

try:
    model_path = "model.pkl"
    
    # Check if file exists
    if not os.path.exists(model_path):
        model_error = f"❌ Model file not found at: {os.path.abspath(model_path)}"
        st.error(model_error)
        st.sidebar.error(f"Missing: {model_path}")
    else:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        st.sidebar.success(f"✅ Model loaded successfully")
        
except Exception as e:
    model_error = f"Failed to load model: {str(e)}"
    st.error(model_error)
    st.sidebar.error(f"Model Error: {str(e)}")

# =====================================
# LOAD DATASET WITH ERROR HANDLING
# =====================================
df = None
data_error = None

try:
    csv_path = "data/cars.csv"
    
    # Check if file exists
    if not os.path.exists(csv_path):
        data_error = f"❌ CSV file not found at: {os.path.abspath(csv_path)}"
        st.error(data_error)
        st.sidebar.error(f"Missing: {csv_path}")
    else:
        df = pd.read_csv(csv_path)
        st.sidebar.success(f"✅ Dataset loaded successfully ({len(df)} rows)")
        
        # Clean minimal (same as training)
        df = df[df['Price'] != 'Ask For Price']
        
        # CRITICAL: Clean kms_driven BEFORE using it
        df['kms_driven'] = df['kms_driven'].astype(str).str.replace(' kms', '', regex=False)
        df['kms_driven'] = df['kms_driven'].str.replace(',', '', regex=False)
        df['kms_driven'] = pd.to_numeric(df['kms_driven'], errors='coerce')
        
        df = df.dropna()
        
except Exception as e:
    data_error = f"Failed to load dataset: {str(e)}"
    st.error(data_error)
    st.sidebar.error(f"Data Error: {str(e)}")

# =====================================
# SHOW MESSAGE IF CRITICAL FILES MISSING
# =====================================
if model_error or data_error:
    st.warning("⚠️ **App is in fallback mode. Some features may not work.**")
    if model_error:
        st.write(f"Model Error: {model_error}")
    if data_error:
        st.write(f"Data Error: {data_error}")

# =====================================
# PREDICTION INTERFACE (only show if data loaded)
# =====================================
if df is not None and len(df) > 0:
    st.markdown("---")
    st.subheader("📊 Make a Prediction")
    
    col1, col2 = st.columns(2)
    
    with col1:
        name = st.selectbox("Car Name", sorted(df['name'].unique()))
        company = st.selectbox("Company", sorted(df['company'].unique()))
        year = st.selectbox("Year", sorted(df['year'].unique(), reverse=True))
    
    with col2:
        kms_driven = st.number_input("KMs Driven", min_value=0, max_value=int(df['kms_driven'].max()), step=1000)
        fuel_type = st.selectbox("Fuel Type", sorted(df['fuel_type'].unique()))
    
    # =====================================
    # PREDICTION BUTTON
    # =====================================
    if st.button("🔮 Predict Price", use_container_width=True):
        if model is None:
            st.error("❌ Model is not loaded. Cannot make predictions.")
        else:
            try:
                input_data = pd.DataFrame(
                    [[name, company, year, kms_driven, fuel_type]],
                    columns=['name', 'company', 'year', 'kms_driven', 'fuel_type']
                )
                
                prediction = model.predict(input_data)
                predicted_price = int(prediction[0])
                
                # Show result
                st.success(f"💰 **Estimated Price: ₹ {predicted_price:,}**")
                
                # Show input summary
                with st.expander("📋 Prediction Details"):
                    st.write(f"**Car:** {name}")
                    st.write(f"**Company:** {company}")
                    st.write(f"**Year:** {year}")
                    st.write(f"**KMs Driven:** {kms_driven:,}")
                    st.write(f"**Fuel Type:** {fuel_type}")
                
            except Exception as e:
                st.error(f"❌ Prediction failed: {str(e)}")
                st.info(f"Debug: {type(e).__name__} - {str(e)}")

else:
    st.error("❌ No data available. Please check the dataset.")