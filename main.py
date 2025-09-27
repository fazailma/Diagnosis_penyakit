# app.py - Diagnosis Penyakit dengan Decision Tree (Streamlit Tabs)
import streamlit as st
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

st.set_page_config(page_title="Diagnosis Penyakit", layout="wide")
st.title("Aplikasi Diagnosis Penyakit — Decision Tree")

# ------------------- TAB LAYOUT -------------------
tabs = st.tabs([
    "Data",
    "Grouping",
    "Decision Tree",
    "Prediksi Input"
])

# ------------------- TAB: Data -------------------
with tabs[0]:
    st.subheader("Data")

    df = pd.read_csv("diagnosis_dummy.csv")   
    st.session_state["df"] = df
    st.success("Dataset berhasil dimuat dari file lokal.")

    st.dataframe(df.head(10))

# ------------------- TAB: Grouping -------------------
with tabs[1]:
    st.subheader("Grouping")
    if "df" in st.session_state:
        df = st.session_state["df"]
        if "diagnosis" in df.columns:
            counts = df["diagnosis"].value_counts()
            st.bar_chart(counts)
            st.dataframe(counts)
        else:
            st.warning("Kolom 'diagnosis' tidak ditemukan.")
    else:
        st.error("Data belum dimuat.")

# ------------------- TAB: Decision Tree -------------------
with tabs[2]:
    st.subheader("Decision Tree - Training & Evaluasi")
    if "df" in st.session_state:
        df = st.session_state["df"]
        features = [c for c in df.columns if c != "diagnosis"]
        selected = st.multiselect("Pilih fitur", features, default=features)
        test_size = st.slider("Test size (%)", 10, 50, 20)

        if selected:
            X = df[selected].copy()
            for col in X.columns:
                if X[col].dtype == "object":
                    X[col] = LabelEncoder().fit_transform(X[col].astype(str))

            if "diagnosis" in df.columns:
                y = df["diagnosis"].astype(str)
                le = LabelEncoder()
                y_enc = le.fit_transform(y)

                stratify = y_enc if pd.Series(y_enc).value_counts().min() >= 2 else None
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y_enc, test_size=test_size/100, random_state=42, stratify=stratify
                )

                max_depth = st.number_input("Max depth", 1, 20, 5)
                criterion = st.selectbox("Criterion", ["gini", "entropy"])
                if st.button("Train Model"):
                    clf = DecisionTreeClassifier(max_depth=max_depth, criterion=criterion, random_state=42)
                    clf.fit(X_train, y_train)

                    st.session_state.update({
                        "clf": clf, "features": selected, "label_encoder": le
                    })

                    # Evaluasi
                    y_pred = clf.predict(X_test)
                    acc = accuracy_score(y_test, y_pred)
                    st.metric("Accuracy", f"{acc:.4f}")

                    # Classification report
                    report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
                    st.dataframe(pd.DataFrame(report).transpose())

                    # Confusion Matrix
                    cm = confusion_matrix(y_test, y_pred)
                    fig, ax = plt.subplots()
                    im = ax.imshow(cm, cmap="Blues")
                    ax.set_xticks(range(len(le.classes_)))
                    ax.set_yticks(range(len(le.classes_)))
                    ax.set_xticklabels(le.classes_, rotation=45)
                    ax.set_yticklabels(le.classes_)
                    for i in range(len(le.classes_)):
                        for j in range(len(le.classes_)):
                            ax.text(j, i, cm[i, j], ha="center", va="center", color="red")
                    st.pyplot(fig)

                    # Visualisasi pohon
                    fig2, ax2 = plt.subplots(figsize=(12,6))
                    plot_tree(clf, feature_names=selected, class_names=le.classes_, filled=True, rounded=True, ax=ax2)
                    st.pyplot(fig2)
            else:
                st.error("Tidak ada kolom 'diagnosis' di dataset.")
        else:
            st.warning("Pilih minimal 1 fitur.")
    else:
        st.error("Data belum dimuat.")

# ------------------- TAB: Prediksi Input -------------------
with tabs[3]:
    st.subheader("Prediksi Diagnosis dari Gejala")
    if "clf" in st.session_state:
        clf = st.session_state["clf"]
        features = st.session_state["features"]
        le = st.session_state["label_encoder"]

        input_vals = {}
        pertanyaan = {
            "demam": "Apakah Anda merasa demam?",
            "batuk": "Apakah Anda batuk?",
            "nyeri_kepala": "Apakah Anda merasa nyeri kepala?",
            "lemas": "Apakah Anda merasa lemas?",
            "nyeri_otot": "Apakah Anda merasa nyeri otot?"
        }

        for feat in features:
            q = pertanyaan.get(feat, feat)
            jawaban = st.radio(q, ["Tidak", "Ya"], horizontal=True, key=f"inp_{feat}")
            input_vals[feat] = 1 if jawaban == "Ya" else 0

        if st.button("Prediksi"):
            X_input = pd.DataFrame([input_vals])[features]
            pred = clf.predict(X_input)
            label = le.inverse_transform(pred)[0]
            st.success(f"Hasil Prediksi: {label}")

            if hasattr(clf, "predict_proba"):
                probs = clf.predict_proba(X_input)[0]
                prob_df = pd.DataFrame({"Class": le.classes_, "Probability": probs})
                st.dataframe(prob_df.sort_values("Probability", ascending=False))
    else:
        st.warning("Model belum dilatih. Silakan latih model di tab Decision Tree.")
