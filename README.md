# PancreaShield — Setup & Run Guide

## Folder Structure
```
pancreashield/
├── app.py              ← Flask backend (ML model lives here)
├── requirements.txt    ← Python packages needed
├── model.pkl           ← Auto-created when you first run
└── templates/
    └── index.html      ← Your HTML dashboard
```

## Step 1 — Install Python packages
Open terminal/command prompt INSIDE the pancreashield folder:
```
pip install -r requirements.txt
```

## Step 2 — Run the app
```
python app.py
```
You will see:
```
Training model...
✅ Model trained | Test accuracy: 96.XX%
✅ model.pkl saved
🚀 PancreaShield running at http://127.0.0.1:5000
```

## Step 3 — Open the dashboard
Open your browser and go to:
```
http://127.0.0.1:5000
```
The HTML page will load and the PREDICT button now calls the real ML model.

## Using your real dataset
In app.py, find this line in generate_synthetic_data() and replace:
```python
# Replace this synthetic block with:
df = pd.read_csv('pcdata.csv')
```
Then delete model.pkl and restart app.py to retrain.

## How it works (integration explained)
1. User fills form in browser (index.html)
2. JavaScript sends data to /predict using fetch()
3. Flask receives it in app.py, runs the ML model
4. Python returns JSON with prediction + probabilities
5. JavaScript displays the result in the browser
