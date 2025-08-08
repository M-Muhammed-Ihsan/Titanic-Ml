import pandas as pd
import sklearn.neighbors as knn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
le= LabelEncoder()
mydata= pd.read_csv("titanic.csv")
mydata["sex_encoded"]=le.fit_transform(mydata[["Sex"]])
x=mydata[["PassengerId","sex_encoded","SibSp","Parch"]]
y=mydata[["Survived"]]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)
print(x_test)
print(y_test)
model=knn.KNeighborsClassifier(n_neighbors=3)
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
print("accuracy_score=",accuracy_score(y_test,y_pred)*100)
passergerid=float(input("enter the value:"))
Sex=float(input("enter the value:"))

SibSp=float(input("enter the value:"))
Parch=float(input("enter the value:"))
result=model.predict([[passergerid,Sex,SibSp,Parch]])
print(result)
if(result==1):
    print("The person survived")
else:
    print("The person does not survived")