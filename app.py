import streamlit as st
import pickle
import numpy as np

# --- 1. LOAD MODEL & SCALER ---
with open('model_linear_regression.pkl', 'rb') as f:
    model_lr = pickle.load(f)
with open('scaler_lr.pkl', 'rb') as f:
    scaler_lr = pickle.load(f)

with open('model_naive_bayes_smote.pkl', 'rb') as f:
    model_nb = pickle.load(f)
with open('scaler_nb.pkl', 'rb') as f:
    scaler_nb = pickle.load(f)

# --- 2. SIDEBAR NAVIGASI ---
st.sidebar.title("Navigasi Aplikasi")
halaman = st.sidebar.selectbox("Pilih Halaman:", ["Prediksi Glucose", "Klasifikasi Diabetes"])

# Urutan kolom input disesuaikan persis dengan urutan saat training (X.columns)
fitur_regresi = ['Age', 'Pregnancies', 'BMI', 'BloodPressure', 'HbA1c', 'LDL', 'HDL', 
                 'Triglycerides', 'WaistCircumference', 'HipCircumference', 'WHR', 
                 'FamilyHistory', 'DietType', 'Hypertension', 'MedicationUse', 'Outcome']

fitur_klasifikasi = ['Age', 'Pregnancies', 'BMI', 'Glucose', 'BloodPressure', 'HbA1c', 'LDL', 'HDL', 
                     'Triglycerides', 'WaistCircumference', 'HipCircumference', 'WHR', 
                     'FamilyHistory', 'DietType', 'Hypertension', 'MedicationUse']

# --- 3. HALAMAN PREDIKSI GLUCOSE (LINEAR REGRESSION) ---
if halaman == "Prediksi Glucose":
    st.title("Prediksi Kadar Glucose (Linear Regression)")
    st.write("Masukkan data klinis pasien sesuai urutan berikut:")
    
    input_data = []
    cols = st.columns(4) 
    for i, fitur in enumerate(fitur_regresi):
        with cols[i % 4]:
            val = st.number_input(f"{fitur}", value=0.0, key=f"lr_{fitur}")
            input_data.append(val)
            
    if st.button("Hitung Prediksi Glucose"):
        input_array = np.array(input_data).reshape(1, -1)
        input_scaled = scaler_lr.transform(input_array) # Proses standarisasi input
        prediksi = model_lr.predict(input_scaled)
        st.success(f"Hasil Prediksi Kadar Glucose: {prediksi[0]:.2f}")

# --- 4. HALAMAN KLASIFIKASI DIABETES (NAIVE BAYES) ---
elif halaman == "Klasifikasi Diabetes":
    st.title("Klasifikasi Risiko Diabetes (Naive Bayes)")
    st.write("Masukkan data klinis pasien sesuai urutan berikut:")
    
    input_data = []
    cols = st.columns(4)
    for i, fitur in enumerate(fitur_klasifikasi):
        with cols[i % 4]:
            val = st.number_input(f"{fitur}", value=0.0, key=f"nb_{fitur}")
            input_data.append(val)
            
    if st.button("Jalankan Klasifikasi Risiko"):
        input_array = np.array(input_data).reshape(1, -1)
        input_scaled = scaler_nb.transform(input_array) # Proses standarisasi input
        prediksi = model_nb.predict(input_scaled)
        
        if prediksi[0] == 1:
            st.error("Hasil Klasifikasi: Pasien Berisiko DIABETES (1)")
        else:
            st.success("Hasil Klasifikasi: Pasien NON-DIABETES (0)")
