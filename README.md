# smell-ai

A smell model that reads a molecule and predicts what it smells like, plus a simulated electronic nose that tells smells apart.

Needs Python 3.10 or newer. Run these in the project folder:

    python -m venv .venv
    .venv\Scripts\activate          (Mac/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    python smell_model.py           downloads the dataset, trains the smell model
    python train_nose.py            trains the nose
    python test_app.py              checks everything without a browser
    streamlit run app.py            opens the app

Files: smell_model.py (molecule to smell words), sensor.py (8 simulated gas sensors), train_nose.py (random forest that names the smell), samples.json (six smells and their molecules), app.py (the Streamlit app).
