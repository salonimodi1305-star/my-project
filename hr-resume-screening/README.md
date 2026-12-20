# HR Resume Screening Dashboard

Python + Streamlit + NLP project by **Saloni Modi** (Ahmedabad).

![Dashboard Preview](dashboard-preview.svg)

## What it does
HR uploads one or more job descriptions and multiple candidate CVs.
The app ranks candidates and shows the Top Applicant.

## Features
- Multiple JD upload (PDF/DOCX/TXT) or paste JD text
- Multiple CV upload with name/email extraction
- NLP: text cleaning, tokenisation, stopword removal, TF-IDF, cosine similarity
- Skill matching with matched/missing skills
- Gap Analysis with learn-tips for missing skills
- Shortlist email: sends mail to shortlisted candidates whose CV has an email ID
- Sample Demo button for instant try
- CSV report download

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py
```

Note: For shortlist email, HR enters their own email and App Password in the app.
No password is stored in this code.

## Connect
- LinkedIn: https://www.linkedin.com/in/saloni-modi-data-analyst
