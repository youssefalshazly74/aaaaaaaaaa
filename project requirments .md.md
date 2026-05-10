project requirments :

Final Project Guidelines
📢 Intelligent Systems & Business Analytics - Final Project Guidelines & Registration

Listen up, everyone. Welcome to your final project. For this assignment, you are not just writing basic machine learning scripts; you are engineering a fully autonomous Agentic AI system. Specifically, you will build a Sense-Reason-Act (SRA) Pipeline that can sense data, reason through forecasting and explainability, and execute real-world actions independently.

Read these rules and pipeline requirements carefully. We expect high-quality work, and your final grade depends on adhering to this exact architecture.

👉 ACTION REQUIRED: There are two mandatory Google Forms at the bottom of this announcement with strict upcoming deadlines. Do not miss them.

1. Team Formation & Project Selection
Team Size: Projects must be completed in teams of exactly 5 students.

Project Ideas: You must formulate and submit your own custom industry idea.

TA Support: If you are facing challenges choosing a viable idea, figuring out the pipeline, or finding a high-quality dataset, do not panic. Reach out to us (your TAs) immediately. We are here to help you brainstorm, find the right data, and answer any technical questions you have along the way.

2. The 5-Step Technical Pipeline (Strict Rules)
Your system must be built chronologically using the following modules. Skipping a step or breaking the data flow will result in severe point deductions.

Step 1: Automated Data Ingestion: You must automate the input of your raw data. Use Streamlit or Web Scraping. (Do not use Google Forms for your data ingestion; it will cause integration failures).

Step 2: Unsupervised Clustering (The Labeler): Pass your unlabeled data through DBSCAN then FCM (Fuzzy C-Means) to discover hidden segments and generate labels.

Step 3: Supervised Classification (The State Detector): Feed your labeled data into an SVM (Support Vector Machine) using an RBF kernel. This will act as your real-time classifier for incoming live data.

Step 4: The Agentic Brain (Parallel Reasoning): The SVM output must split into two simultaneous paths:

Explainable AI (XAI): Use SHAP to calculate why the SVM made its decision and generate a score (Score = Confidence x Importance).

Forecasting: Use S-ARIMA to forecast the future time-series trend. (If SARIMA detects massive data drift, your system should trigger a "Dynamic Reclustering" to rebuild the models).

Step 5: API Action & Live Dashboard: * The Action: Your system must calculate a "Total Action" score based on Steps 3 and 4. If conditions are met, the AI must autonomously execute at least one real-world task via API (e.g., automated email, Slack alert, database update).

The Dashboard (Mandatory): Your system must include a live UI dashboard (e.g., Streamlit, Dash). Every data input, SVM classification, SHAP explanation, and API action must reflect here dynamically in real-time. We need to see inside the "black box."

3. Advanced Enhancements (Optional)
If you want to push your system to the next level, you may integrate a Large Language Model (LLM) in one of two ways:

Front-End Parser (At Step 1): Use the LLM to read messy, natural human text and extract/format it into the strict numerical data your models require.

Back-End Communicator (At Step 5): Use the LLM to read the mathematical outputs of your models and dynamically write a highly personalized, human-sounding report or email for your final API Action.