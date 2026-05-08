import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix,accuracy_score,classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn import tree

#load dataset

data=pd.read_csv('loan.csv')
data['LoanAmount']=data['LoanAmount'].fillna(data['LoanAmount'].median())
data=data.drop(columns=['Loan_ID','Dependents','CoapplicantIncome'])
print(data.head(5))

#label encoding
encoder=LabelEncoder()

string_columns=['Gender','Married','Education','Self_Employed','Property_Area','Loan_Status']
for col in string_columns:
    data[col]=encoder.fit_transform(data[col])

#fearturing data

X=data[['Gender','Married','Education','Self_Employed','ApplicantIncome','LoanAmount','Loan_Amount_Term','Credit_History','Property_Area']]
y=data['Loan_Status']

#train test split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

#model selection
model=DecisionTreeClassifier(
    criterion='gini',
    max_depth=3,
    random_state=42
)

#training data
model.fit(X_train,y_train)
print("model trained sucessfullly")

#make predictions
y_pred=model.predict(X_test)
print("prediction is :",y_pred)

#accuracy
accuracy=accuracy_score(y_test,y_pred)
print("accuracy is :",accuracy)

#confusion matrix 
print("\nCONFUSION MATRIX")

print(confusion_matrix(y_test, y_pred))

#classification report
print("\nCLASSIFICATION REPORT")

print(classification_report(y_test, y_pred))


# #new prediction
# new_data=pd.DataFrame([1,1,0,0,5000,150,360,1,2])

# prediction=model.predict(new_data)

# print("the new prediction is:")
# print(prediction)

# if prediction[0]==1:
#     print("Loan approved")
# else:
#     print("loan Rejected")


#feature importance
importance=model.feature_importances_

feature_names=X.columns

for feature,score in zip(feature_names,importance):
    print(feature, ":" ,score)

plt.figure(figsize=(20,12))
plt.bar(feature_names,importance)
plt.xlabel("features")
plt.ylabel("importance")
plt.title("importance for loan approval")
plt.show()
#visualization 

plt.figure(figsize=(30,15))

tree.plot_tree(
    model,
    feature_names=feature_names,
    class_names=["Not Approved","Approved"],
    filled=True
)

plt.title("loan approval")
plt.show()


#check overfitting

training_accuracy=model.score(X_train,y_train)
testing_accuracy=model.score(X_test,y_test)

print("training accuracy is:", training_accuracy)
print("testing accuracy is:", testing_accuracy)


