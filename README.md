# Amazon Review Sentiment Analysis

A machine learning project that cleans, analyzes, and predicts sentiment from Amazon product reviews.  
Built to demonstrate an end-to-end NLP workflow, from raw data processing to model inference.

## Objective

The goal of this project is to classify Amazon product reviews into sentiment categories such as **Positive**, **Negative**, or **Neutral**.  
This helps in understanding customer feedback and extracting actionable insights from large-scale review data.

## Project Structure
```
Amzon_review/
│
├── data/
│ └── amazon_reviews_cleaned.xlsx         # Cleaned dataset used for training
│
├── models/
│ └── sentiment_model.pkl             # Trained ML model
│
├── Amazon_Dataset_cleaning_&_save_the_data.ipynb   # Notebook for data cleaning, preprocessing, and saving the dataset
│                                
│
├── app.py     # Main application file for sentiment prediction
│                    
│
├── config.py      # Configuration file for paths and model settings
│                   
│
├── requirementss.txt     # Project dependencie
```


## Tech Stack

- Python  
- Pandas, NumPy  
- Scikit-learn  
- NLP techniques (text cleaning, vectorization)  
- Jupyter Notebook  

## Setup Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/Praveen23-kk/Amzon_review.git
cd Amzon_review
```

### 2.Create Virtual Environment (Recommended)
```
python -m venv venv
source venv/bin/activate     # On Windows: venv\Scripts\activate
```
### 3.Install Dependencies
```
pip install -r requirementss.txt
```

### 4.Data Preprocessing

Open and run the notebook:
```
jupyter notebook Amazon_Dataset_cleaning_&_save_the_data.ipynb
```

### 5.Running the Application

After installing dependencies and preparing the data:

```
python app.py
```
