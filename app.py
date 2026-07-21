import streamlit as st
import pandas as pd
from tensorflow.keras.models import load_model
import pickle
import pandas as pd 
import tensorflow as tf


st.title('Passanger Survival Chance in Titanic Journey')

pclass = st.slider('Enter the Passanger class for the user', 1,3)

sex = st.selectbox('Enter Gender',['male', 'female'])

sibsp = st.slider('Enter the Sibling Spouce',1,8)
parch = st.slider('Enter the Parents Child', 0,6)
fare = st.number_input('Enter the Fare of passenger')
embarked = st.selectbox('Enter the boarding station',['S','Q','C'])

data = pd.DataFrame([{'Pclass':pclass, 'Sex': sex, 'SibSp' :sibsp, 'Parch':parch, 'Fare':fare, 'Embarked':embarked}])

with open('le.pkl', 'rb') as file:
    label = pickle.load(file)

with open('oh.pkl', 'rb') as file:
    oh = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

model = load_model('model.h5')



user = data

user['Sex'] = label.transform(user['Sex'])

embarked = oh.transform(user[['Embarked']])

embarked = pd.DataFrame(embarked, columns = oh.get_feature_names_out())

data = pd.concat([user.drop(columns = ['Embarked']), embarked], axis = 1)

col = ['Pclass', 'SibSp', 'Parch', 'Fare']

data[col] = scaler.transform(data[col])

y = model.predict(data.drop(columns = ['Embarked_nan']))

y = y[0][0]
def Chance(y):
    if y>0.5:
        st.write('Passenger is likely to be survived')
    else : 
        st.write('Passenger is likely to not survived')

if st.button('Pridict Survival Chance'):
    st.write(y)
    Chance(y)