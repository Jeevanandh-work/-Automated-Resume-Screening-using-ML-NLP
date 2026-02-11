import os
import re
import string
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns        # FIX: Corrected seaborn import
import docx2txt
from PyPDF2 import PdfReader  # FIX: Use new PdfReader for PyPDF2 v3+
from wordcloud import WordCloud
from nltk.tokenize import TweetTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn import metrics

class ResumeAnalysis:
    def __init__(self, resumedata=os.path.abspath('cvdata/UpdatedResumeDataSet.csv'),
                 result="results/",
                 rank="ranking/",
                 models_path=os.path.abspath('model'),
                 jobapplicationfolder=os.path.abspath('jobs')):
        self.resumedata = resumedata
        self.result = result
        self.rank = rank
        self.models_path = models_path
        self.jobapplicationfolder = jobapplicationfolder

    # Load dataset
    def loaddataset(self):
        self.df_CV = pd.read_csv(self.resumedata)

    # Clean text
    def process_text(self, text, stopwords_english):
        text2 = re.sub(r'https://.*[\r\n]*', '', text)
        text3 = re.sub(r'[^\w\s]', '', text2)
        tokenizer = TweetTokenizer()
        text_mots = tokenizer.tokenize(text3)
        text_mots_lower = [word.lower() for word in text_mots]
        text_clean = [word for word in text_mots_lower if (word not in stopwords_english and len(word) > 2)]
        return text_clean

    # Vectorize and prepare ML
    def wordvectorizer(self):
        df_ml = self.df_CV
        df_ml['CV_clean'] = df_ml['Resume'].apply(lambda x: ' '.join(self.process_text(x, [])))
        requiredTarget = df_ml['Category'].values
        requiredText = df_ml['CV_clean'].values
        word_vectorizer = TfidfVectorizer(sublinear_tf=True, stop_words='english', max_features=266)
        word_vectorizer.fit(requiredText)
        WordFeatures = word_vectorizer.transform(requiredText)
        self.df_CVml = df_ml
        self.requiredTarget = requiredTarget
        self.WordFeatures = WordFeatures

    # Train/test split
    def datatranformation(self):
        X_train, X_test, y_train, y_test = train_test_split(
            self.WordFeatures, self.requiredTarget,
            random_state=42, test_size=0.2, shuffle=True, stratify=self.requiredTarget)
        self.X_train, self.X_test, self.y_train, self.y_test = X_train, X_test, y_train, y_test

    # Train KNN model
    def Modeltraining(self):
        model = OneVsRestClassifier(KNeighborsClassifier())
        model.fit(self.X_train, self.y_train)
        self.model = model
        joblib.dump(model, os.path.join(self.models_path, "model_knn.sav"))

    # Predict resume text
    def predicttext(self, text):
        loaded_model = joblib.load(os.path.join(self.models_path, "model_knn.sav"))
        input_text = np.array([text])
        return loaded_model.predict(input_text)

    # Extract text from PDF (updated)
    def pdftotext(self, filepath):
        text = ""
        with open(filepath, 'rb') as pdfFileObj:
            pdfReader = PdfReader(pdfFileObj)
            for page in pdfReader.pages:
                text += page.extract_text() or ""
        return text

    # Extract text from DOCX
    def extract_text_from_docx(self, docx_path):
        txt = docx2txt.process(docx_path)
        return txt.replace('\t', ' ') if txt else None

    # Convert resume file to text
    def convertresumefileToText(self, filepath):
        fileExtension = filepath.split(".")[-1]
        if fileExtension == "docx":
            return self.extract_text_from_docx(filepath)
        elif fileExtension == "pdf":
            return self.pdftotext(filepath)
        return ""

    # Score resume by keywords with total score
    def scoreresume(self, resumetext, resultpath):
        text = resumetext.lower()
        text = re.sub(r'\d+', '', text)
        text = text.translate(str.maketrans('', '', string.punctuation))

        # Expanded keyword dictionary
        terms = {
            'Quality/Six Sigma': ['black belt', 'lean', 'six sigma', 'tqm'],
            'Operations management': ['automation', 'production', 'safety'],
            'Supply chain': ['inventory', 'logistic', 'warehouse'],
            'Project management': ['agile', 'scrum', 'pmp'],
            'Data analytics': ['python', 'machine learning', 'data science', 'sql', 'nlp'],
            'Healthcare': ['clinic', 'hospital', 'patient'],
            'Software Development': ['java', 'c++', 'c#', 'javascript', 'html', 'css', 'react', 'django', 'spring'],
            'Cloud and DevOps': ['aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'ci/cd', 'terraform'],
            'Cybersecurity': ['security', 'network', 'firewall', 'encryption', 'penetration testing', 'vulnerability'],
            'Artificial Intelligence': ['deep learning', 'tensorflow', 'pytorch', 'neural network', 'ai', 'llm'],
            'Business Analysis': ['business analysis', 'requirement gathering', 'stakeholder', 'documentation']
        }

        # Calculate scores for each category
        scores = [sum(word in text for word in words) for words in terms.values()]
        summary = pd.DataFrame(scores, index=terms.keys(), columns=['score']).sort_values(by='score', ascending=False)

        # Calculate final total score
        total_score = sum(scores)
        print(f"\nFinal Total Score for Resume: {total_score}\n")

        # Pie chart visualization
        pie = plt.figure(figsize=(10, 10))
        plt.pie(summary['score'], labels=summary.index, autopct='%1.0f%%', startangle=90)
        plt.title('Candidate - Resume Decomposition by Areas')
        plt.axis('equal')
        pie.savefig(resultpath)

        return summary['score'], total_score


# CV Analysis wrapper
def cvanalysis(filepath, resultpath):   
    ResumeAnalysisob = ResumeAnalysis()
    text = ResumeAnalysisob.convertresumefileToText(filepath)
    result, total_score = ResumeAnalysisob.scoreresume(text, resultpath)
    return filepath, text, list(result.index), result, total_score

# Import the function
from resume_analyzer import cvanalysis

# Path to the resume you want to analyze
filepath = r"C:\Users\jeeva\Downloads\Resume-Screening-Using-NLP-main\Resume-Screening-Using-NLP-main\uploads\Jeevanandh M.pdf"  

# Path to save the generated pie chart visualization
resultpath = r"C:\Users\jeeva\Downloads\Resume-Screening-Using-NLP-main\Resume-Screening-Using-NLP-main\uploads\Jeevanandh M.png"  

# Run the analysis
file, text, categories, scores, total_score = cvanalysis(filepath, resultpath)

# Display the results
print("\n--- Resume Analysis ---")
print(f"Analyzed File: {file}")
print(f"Categories: {categories}")
print(f"Scores by Category:\n{scores}")
print(f"Final Total Score: {total_score}")
print(f"Pie chart saved at: {resultpath}")
