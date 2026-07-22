# Binary Pattern Classifier(CO23361 - SHIVAM VATS)

A single-layer perceptron (Linear(2,1) + Sigmoid) trained on the AND or OR
logic gate, wrapped in an interactive Streamlit app.

## Files

- `gate_model.py` — shared model definition, gate datasets, and training function (imported by both scripts below, so training and inference can never drift out of sync).
- `train.py` — standalone script: trains a perceptron and saves it to a `.pt` file.
- `app.py` — the Streamlit interface.
- `requirements.txt` — dependencies.

## What makes the app more than "two dropdowns and a predict button"

- **Live training**, watched in the browser: pick a gate, epochs, and learning
  rate, hit Train, and watch the loss curve draw itself epoch by epoch.
- **Decision boundary plot**: the four truth-table points plotted in 2D, the
  perceptron's actual learned separating line drawn on top, and your current
  input marked with a star so you can see exactly which side of the line it
  falls on.
- **Neuron diagram wired to real numbers**: input nodes, weighted edges (edge
  thickness scales with the weight's magnitude), the summation node, and the
  sigmoid — all labeled with the actual learned `w1`, `w2`, `b` and the live
  probability for whatever input you toggle.
- **Step-by-step math**, shown on demand: an expander reveals the exact
  arithmetic (`z = w1*x1 + w2*x2 + b`, then `σ(z)`) for the current prediction.

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

This opens the app at `http://localhost:8501`.

## Running from Google Colab

Streamlit apps aren't served directly in a Colab cell — you need a tunnel.
The simplest option is `localtunnel`:

```python
!pip install streamlit -q
!npm install -g localtunnel -q

!streamlit run app.py &>/content/logs.txt &
!npx localtunnel --port 8501
```

Colab will print a public URL — open it, and if prompted for a "tunnel
password," run this in another cell and paste the output IP:

```python
!curl https://loca.lt/mytunnelpassword
```

## Using train.py standalone (deliverable: "a trained model saved after training")

```bash
python train.py --gate OR --epochs 1000 --lr 0.1
```

This trains and saves `perceptron_OR.pt` (state dict + gate name + hyperparameters),
which you can reload independently of the Streamlit app with:

```python
import torch
from gate_model import build_model

checkpoint = torch.load("perceptron_OR.pt")
model = build_model()
model.load_state_dict(checkpoint["state_dict"])
```
