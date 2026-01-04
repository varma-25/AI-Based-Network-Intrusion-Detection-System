import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="AI NIDS Dashboard", layout="wide")

st.title("AI-Powered Network Intrusion Detection System")
st.markdown("""
This system uses **Machine Learning (Random Forest)** to detect malicious network traffic.
""")

@st.cache_data
def load_data():
    np.random.seed(42)
    n = 5000
    data = {
        "Destination_Port": np.random.randint(1, 65535, n),
        "Flow_Duration": np.random.randint(1, 100000, n),
        "Total_Fwd_Packets": np.random.randint(1, 200, n),
        "Packet_Length_Mean": np.random.uniform(10, 1500, n),
        "Active_Mean": np.random.uniform(0, 1000, n),
        "Label": np.random.choice([0, 1], n, p=[0.7, 0.3])
    }
    df = pd.DataFrame(data)
    df.loc[df["Label"] == 1, "Total_Fwd_Packets"] += 100
    df.loc[df["Label"] == 1, "Flow_Duration"] = np.random.randint(1, 1000)
    return df

df = load_data()

st.sidebar.header("Model Controls")
split = st.sidebar.slider("Training Data %", 60, 90, 80)
trees = st.sidebar.slider("No. of Trees", 10, 200, 100)

X = df.drop("Label", axis=1)
y = df["Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=(100 - split) / 100, random_state=42
)

if st.button("Train Model"):
    model = RandomForestClassifier(n_estimators=trees)
    model.fit(X_train, y_train)
    st.session_state["model"] = model
    st.success("Model trained successfully")

if "model" in st.session_state:
    model = st.session_state["model"]
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    st.metric("Accuracy", f"{acc * 100:.2f}%")

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", ax=ax)
    st.pyplot(fig)

st.divider()
st.subheader("Live Traffic Simulation")

c1, c2, c3, c4 = st.columns(4)
fd = c1.number_input("Flow Duration", 0, 100000, 500)
pk = c2.number_input("Total Packets", 0, 500, 120)
pl = c3.number_input("Packet Length Mean", 0, 1500, 400)
am = c4.number_input("Active Mean", 0, 1000, 60)

if st.button("Analyze"):
    if "model" in st.session_state:
        pred = model.predict([[80, fd, pk, pl, am]])
        if pred[0] == 1:
            st.error("Malicious Traffic Detected")
        else:
            st.success("Normal Traffic")
    else:
        st.warning("Train the model first")
