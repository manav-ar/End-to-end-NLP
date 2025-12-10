import joblib
import nltk
import string
from nltk.corpus import stopwords
from sklearn import svm

ps = nltk.stem.PorterStemmer()
stopwords_list = stopwords.words('english')
                                                   
trained_model = joblib.load('Group34_svmPredict.sav')
trained_vectorizer = joblib.load('Group34_vectorizer.plk')
loop = 1

print('|----------------------------- Group 34 -----------------------------|')
while(loop):
    action = input("Enter a sentence to be analysed(Type x to exit):")
    if(action == 'x'):
        break
    else:
        user_input = action

        # tokenised user input
        tokenised_user_input = nltk.word_tokenize(user_input)
        tokenised_user_input = [x.lower() for x in tokenised_user_input]
        tokenised_user_input = [y for y in  tokenised_user_input if y not in string.punctuation] 
        tokenised_user_input = [y for y in  tokenised_user_input if not y in stopwords_list]
        tokenised_user_input = [y for y in  tokenised_user_input if not y.isdigit()] 

        # stemmed tokenised user input
        stemmed_user_input = [ps.stem(y) for y in  tokenised_user_input]

        # clean the stemmed user input
        cleaned_user_input = ""
        for y in range(len(stemmed_user_input)):
            cleaned_user_input += stemmed_user_input[y]
            cleaned_user_input += " "
        
        wrap = []
        wrap.append(cleaned_user_input)

        # vectorize and predict
        test_vector = trained_vectorizer.transform(wrap)
        result = trained_model.predict(test_vector)

        if result == 0:
            print("Result is negative")
        else:
            print("Result is positive")