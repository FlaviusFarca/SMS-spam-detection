import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
import joblib

def load_data(filepath):
    try:
        df = pd.read_csv(filepath, encoding='latin1')
        dropColumns = ["col1", "col2", "col3"]
        newdf = df.drop(dropColumns, axis='columns')
        print("Datele au fost incarcate cu succes!")
        print(newdf.head())
        
        before = len(newdf)
        
        newdf = newdf.dropna(subset=["sms_text"])
        newdf = newdf[newdf["sms_text"].str.strip() != ""]
        
        after = len(newdf)
        
        print(f"Au fost sterse {before-after} randuri care nu contineau text!")
        
        print("Procentajul datelor in procente:")
        print(newdf["label"].value_counts(normalize=True) * 100)
        
        return newdf
    except FileNotFoundError:
        print(f"Fisierul .csv nu a fost gasit in {filepath} !")
        return None
    except Exception as e:
        print(f"A aparut o eroare la incarcarea fisierului .csv {e}")
        return None

def sanitize_text(sms, stopWordsPath):
    try:
        text = str(sms)
        
        text = text.lower()
        
        text = re.sub(r'http[s]?://\S+|www\.\S+|[^\w\s]', '', text)
        
        tokenizeList = []
        tokenizeList = text.split()
        
        with open(stopWordsPath, 'r', encoding='utf-8') as file:
            stopWords = {line.strip() for line in file.readlines()}
        
        filtered = [word for word in tokenizeList if word not in stopWords]
        
        cleaned_text = " ".join(filtered)
        
        return cleaned_text
    except FileNotFoundError:
        print(f"Fisierul stopwords nu a fost gasit in {stopWordsPath} !")
        return None
    except Exception as e:
        print(f"A aparut o eroare la sanitizarea textului {e}")
        return None

def vectorizerFunc(texts):
    vectorizer = TfidfVectorizer(ngram_range=(1,1))
    X = vectorizer.fit_transform(texts)
    print("n_samples: %d, n_features: %d" % X.shape)
    feat = vectorizer.get_feature_names_out()
    print("Exemple de feature-uri:", feat[:10].tolist())
    
    return X, vectorizer

def main():
    filepath = r'D:\smsDetection\spam.csv'
    stop_WordsPath = r'D:\smsDetection\stopwords.txt'
    
    data_df = load_data(filepath)
    if data_df is None:
        return
    
    print("Programul functioneaza!")
    
    data_df["sms_text"] = data_df["sms_text"].apply(lambda x: sanitize_text(x, stop_WordsPath))
    
    before_sanitize = len(data_df)
    data_df = data_df[data_df["sms_text"].str.strip() != ""].reset_index(drop=True)
    after_sanitize = len(data_df)
    print(f"Au fost sterse {before_sanitize-after_sanitize} randuri goale dupa sanitizare.")
    
    print("\nPrimele 5 mesaje dupa sanitizare:")
    print(data_df["sms_text"].head().to_list())
    
    texts = data_df["sms_text"].astype(str).tolist()
    X_tfidf, vectorizer = vectorizerFunc(texts)
    
    data_df.label = data_df.label.map({
        "ham": 0,
        "spam": 1
    })
    
    X = X_tfidf
    y = data_df["label"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.2, shuffle=True)
    
    # Naive Bayes -------------
    nb_model = MultinomialNB()
    nb_model.fit(X_train, y_train)
    
    y_pred_nb = nb_model.predict(X_test)
    
    print("\n" + "="*70)
    print("NAIVE BAYES RESULTS")
    print("="*70)
    print("Accuracy score (Naive Bayes):", accuracy_score(y_test, y_pred_nb))
    print("\nConfusion Matrix (Naive Bayes)")
    print(confusion_matrix(y_test, y_pred_nb))
    print("\nClassification Report (Naive Bayes)")
    print(classification_report(y_test, y_pred_nb, target_names=["Ham (0)", "Spam (1)"]))
    
    # Logistic Regression -------------
    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train, y_train)
    
    y_pred_lr = lr_model.predict(X_test)
    
    print("\n" + "="*70)
    print("LOGISTIC REGRESSION RESULTS")
    print("="*70)
    print("Accuracy score (Logistic Regression):", accuracy_score(y_test, y_pred_lr))
    print("\nConfusion Matrix (Logistic Regression)")
    print(confusion_matrix(y_test, y_pred_lr))
    print("\nClassification Report (Logistic Regression)")
    print(classification_report(y_test, y_pred_lr, target_names=["Ham (0)", "Spam (1)"]))
    
    # Support Vector Classification -------------
    sv_model = LinearSVC(max_iter=3000)
    param_grid = {'C': [0.1, 1, 10, 100]}
    grid_search = GridSearchCV(sv_model, param_grid, cv=5, scoring='f1')
    grid_search.fit(X_train, y_train)
    
    print(grid_search.best_params_)
    print(grid_search.best_score_)
    
    y_pred_sv = grid_search.predict(X_test)
    
    print("\n" + "="*70)
    print("SUPPORT VECTOR CLASSIFICATION RESULTS")
    print("="*70)
    print("Accuracy Score (Support Vector Classification):", accuracy_score(y_test, y_pred_sv))
    print("\nConfusion Matrix (Support Vector Classification)")
    print(confusion_matrix(y_test, y_pred_sv))
    print("\nClassification Report (Support Vector Classification)")
    print(classification_report(y_test, y_pred_sv, target_names=["Ham (0)", "Spam (1)"]))

    joblib.dump(vectorizer, 'tfidf_vectorizer.joblib')

    joblib.dump(grid_search.best_estimator_, 'spam_model.joblib')

print("\nModelul și Vectorizatorul au fost salvate!")

if __name__ == "__main__":
    main()