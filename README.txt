MOTOR CLAIM PREDICTOR - STREAMLIT APP
Case Study 31 | Machine Learning Fundamentals

FILES
- app.py: Streamlit user interface and prediction code
- gradient_boosting_model.joblib: trained model and saved preprocessing metadata
- requirements.txt: Python package versions

RUN LOCALLY
1. Install Python 3.10 or 3.11.
2. Open a terminal in this folder.
3. Run: pip install -r requirements.txt
4. Run: streamlit run app.py
5. Open the local URL shown in the terminal.

DEPLOY ON STREAMLIT COMMUNITY CLOUD
1. Upload app.py, requirements.txt and gradient_boosting_model.joblib to the root of a GitHub repository.
2. In Streamlit Community Cloud, create a new app and select that repository.
3. Set the main file path to app.py and deploy.

IMPORTANT
The app uses the exact feature list, rare-category mapping and thresholds stored in the uploaded .joblib file.
The prediction is for the selected exposure period, not a guaranteed future outcome.
The model file was serialized with scikit-learn 1.6.1; keep that version in requirements.txt.
