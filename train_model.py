import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

#load the cleaned dataset
data = "Diabetes_Cleaned_data.csv"
df = pd.read_csv(data)

#split the dataset into x and y
x = df.drop('Outcome', axis = 1)
y = df['Outcome']

#Train the model
model = RandomForestClassifier()
model.fit(x,y)

#save the model
joblib.dump(model,'diabetes_app_new.pkl')
print("The model is saved successfully")