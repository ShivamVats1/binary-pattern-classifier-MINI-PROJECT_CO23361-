"""
Binary Pattern Classifier — Streamlit app.(CO23361-SHIVAM VATS)

Run with:
    streamlit run app.py
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

from gate_model import GATES, INPUTS, build_model, get_weights_bias

st.set_page_config(page_title="Binary Pattern Classifier", page_icon="", layout="wide")


if "model" not in st.session_state:
    st.session_state.model = None
    st.session_state.losses = []
    st.session_state.gate = None

st.title(" Binary Pattern Classifier")
st.caption("A single-layer perceptron, trained live in your browser, on a logic gate of your choice.")


# Sidebar — training controls

with st.sidebar:
    st.header("1. Train the perceptron")
    gate = st.selectbox("Logic gate", list(GATES.keys()), index=1)
    epochs = st.slider("Epochs", 100, 3000, 1000, step=100)
    lr = st.select_slider("Learning rate", options=[0.01, 0.05, 0.1, 0.3, 0.5], value=0.1)
    animate = st.checkbox("Animate training (slower, but you can watch it learn)", value=True)

    train_clicked = st.button(" Train / Retrain", use_container_width=True)

    st.divider()
    st.caption(
        "Changing the gate or hyperparameters doesn't retrain automatically — "
        "hit the button so you can watch the effect of each change on convergence."
    )

# Training 
if train_clicked:
    model = build_model(seed=0)
    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    x, y = INPUTS, GATES[gate]

    losses = []
    chart_placeholder = st.empty()
    progress = st.progress(0)

    update_every = max(1, epochs // 40)  # cap redraws for speed

    for epoch in range(epochs):
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        if animate and epoch % update_every == 0:
            chart_placeholder.line_chart(losses)
            progress.progress((epoch + 1) / epochs)

    chart_placeholder.line_chart(losses)
    progress.progress(1.0)
    progress.empty()

    st.session_state.model = model
    st.session_state.losses = losses
    st.session_state.gate = gate
    st.success(f"Trained on {gate} for {epochs} epochs — final loss {losses[-1]:.5f}")


if st.session_state.model is None:
    st.info(" Choose a gate and hit **Train / Retrain** in the sidebar to get started.")
    st.stop()

model = st.session_state.model
losses = st.session_state.losses
trained_gate = st.session_state.gate
w1, w2, b = get_weights_bias(model)

col_predict, col_boundary = st.columns([1, 1.2])


# Left column: interactive prediction

with col_predict:
    st.header("2. Try it")
    st.caption(f"Model currently trained on the **{trained_gate}** gate.")

    c1, c2 = st.columns(2)
    x1 = c1.toggle("Input x1", value=False)
    x2 = c2.toggle("Input x2", value=False)
    x1, x2 = float(x1), float(x2)

    with torch.no_grad():
        z = w1 * x1 + w2 * x2 + b
        prob = model(torch.tensor([[x1, x2]])).item()
    predicted_class = 1 if prob >= 0.5 else 0

    st.metric("Predicted class", predicted_class)
    st.progress(prob, text=f"Sigmoid probability = {prob:.4f}")

    with st.expander("Show the actual math for this prediction"):
        st.latex(
            rf"z = w_1x_1 + w_2x_2 + b = ({w1:.3f})({x1:.0f}) + ({w2:.3f})({x2:.0f}) + ({b:.3f}) = {z:.3f}"
        )
        st.latex(rf"\hat{{y}} = \sigma(z) = \dfrac{{1}}{{1+e^{{-z}}}} = {prob:.4f}")

    st.subheader("Learned parameters")
    m1, m2, m3 = st.columns(3)
    m1.metric("w1", f"{w1:.4f}")
    m2.metric("w2", f"{w2:.4f}")
    m3.metric("bias", f"{b:.4f}")

    st.subheader("Neuron diagram")
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.axis("off")

    # input nodes
    ax.scatter([0, 0], [1, 0], s=900, color="#4C72B0", zorder=3)
    ax.text(0, 1, "x1", ha="center", va="center", color="white", fontsize=11, zorder=4)
    ax.text(0, 0, "x2", ha="center", va="center", color="white", fontsize=11, zorder=4)

    # summation node
    ax.scatter([1.2], [0.5], s=1400, color="#DD8452", zorder=3)
    ax.text(1.2, 0.5, "Σ + b", ha="center", va="center", color="white", fontsize=10, zorder=4)

    # output node
    ax.scatter([2.4], [0.5], s=1000, color="#55A868", zorder=3)
    ax.text(2.4, 0.5, "σ", ha="center", va="center", color="white", fontsize=13, zorder=4)

    # edges labeled with real learned weights
    ax.plot([0, 1.2], [1, 0.5], color="gray", lw=1 + 3 * abs(w1))
    ax.plot([0, 1.2], [0, 0.5], color="gray", lw=1 + 3 * abs(w2))
    ax.plot([1.2, 2.4], [0.5, 0.5], color="gray", lw=2)

    ax.text(0.55, 0.82, f"w1={w1:.2f}", fontsize=9)
    ax.text(0.55, 0.15, f"w2={w2:.2f}", fontsize=9)
    ax.text(1.75, 0.58, f"→ ŷ={prob:.2f}", fontsize=9)

    ax.set_xlim(-0.5, 3)
    ax.set_ylim(-0.3, 1.3)
    st.pyplot(fig)


#  decision boundary &  training curve

with col_boundary:
    st.header("3. Decision boundary")
    fig2, ax2 = plt.subplots(figsize=(5, 5))

    xs = INPUTS.numpy()
    ys = GATES[trained_gate].numpy().flatten()
    colors = ["#C44E52" if v == 0 else "#55A868" for v in ys]
    ax2.scatter(xs[:, 0], xs[:, 1], c=colors, s=200, edgecolors="black", zorder=3, label="truth table")

    for (px, py), v in zip(xs, ys):
        ax2.annotate(int(v), (px, py), textcoords="offset points", xytext=(10, 10), fontsize=10)

    # decision boundary line: w1*x1 + w2*x2 + b = 0  ->  x2 = -(w1*x1 + b)/w2
    xx = np.linspace(-0.5, 1.5, 100)
    if abs(w2) > 1e-6:
        yy = -(w1 * xx + b) / w2
        ax2.plot(xx, yy, color="#4C72B0", lw=2, label="decision boundary")
        ax2.fill_between(xx, yy, 1.5, color="#55A868", alpha=0.08)
        ax2.fill_between(xx, yy, -0.5, color="#C44E52", alpha=0.08)

    # current user input, highlighted
    ax2.scatter([x1], [x2], marker="*", s=500, color="gold", edgecolors="black", zorder=4, label="your input")

    ax2.set_xlim(-0.5, 1.5)
    ax2.set_ylim(-0.5, 1.5)
    ax2.set_xlabel("x1")
    ax2.set_ylabel("x2")
    ax2.set_title(f"{trained_gate} gate — perceptron boundary")
    ax2.legend(loc="upper right", fontsize=8)
    st.pyplot(fig2)

    st.header("4. Training curve")
    st.line_chart(losses)
    st.caption(f"Final loss after {len(losses)} epochs: {losses[-1]:.6f}")
