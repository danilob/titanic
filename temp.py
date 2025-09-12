# -*- coding: utf-8 -*-
import warnings

import pandas as pd
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from skopt import gp_minimize

pd.set_option('future.no_silent_downcasting', True)


#baseline 76%

#%% Abrir o dataset de treino e teste

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

#%% pré-processamento dos dados

# descrição estatistica das features numericas
est = train.describe()

print(train.info())

print(train.isnull().sum())

print(test.isnull().sum())

#mapear as colunas
col = pd.Series(list(train.columns))

X_train = train.drop(['PassengerId'], axis = 1)

X_test = test.drop(['PassengerId'], axis = 1)


#%% Criar features

def criar_features(X):
    subs = {'female': 1, 'male': 0}
    
    treatment = {}
    
    X['mulher'] = X['Sex'].replace(subs).infer_objects(copy=False)
    
    X['Fare'] = X['Fare'].fillna(X['Fare'].mean())
    
    X['Age'] = X['Age'].fillna(X['Age'].mean())
    
    X['Embarked'] = X['Embarked'].fillna('S')
    
    subs = {'S': 1, 'C': 2, 'Q': 3}
    X['porto'] = X['Embarked'].replace(subs).infer_objects(copy=False)
    
    X['crianca'] = np.where(X['Age']< 10, 1, 0)
    
    X['idoso'] = np.where(X['Age']> 65, 1, 0)
    
    X['expensive'] = np.where(X['Fare']> 10, 1, 0)
    
    X["Deck"] = X["Cabin"].apply(lambda x: x[0] if pd.notna(x) else "M")

    
    X["Title"] = X["Name"].str.extract(r",\s*([^\.]+)\.")  # pega texto entre vírgula e ponto
    # Exemplo de mapeamento (reduzindo títulos raros a grupos)
    title_mapping = {
        "Mr": "Mr",
        "Mrs": "Mrs",
        "Miss": "Miss",
        "Master": "Master",
        "Dr": "Rare",
        "Don": "Rare",
        "Dona": "Rare",
        "Rev": "Rare",
        "Col": "Rare",
        "Major": "Rare",
        "Mlle": "Miss",
        "Ms": "Ms",
        "Lady": "Rare",
        "Countess": "Rare",
        "Capt": "Rare",
        "Jonkheer": "Rare",
        "Sir": "Rare"
    }
    # X["Deck"] = X["Cabin"].astype(str).str[0]
    # X.loc[X["Cabin"].isna(), "Deck"] = "M"
    X["FamilySize"] = X["SibSp"] + X["Parch"]
    # X["IsAlone"] = (X["FamilySize"] == 1).astype(int)
    
    X["Title"] = X["Title"].str.strip()
    X["Title"] = X["Title"].map(title_mapping).fillna("Rare")
    

    
    return X


X_train = criar_features(X_train)
X_test= criar_features(X_test)

#%% Analise de correlação

import seaborn as sns
import matplotlib.pyplot as plt

X_train = X_train.drop(['Name','Ticket','Cabin'], axis = 1)

df_dummies = pd.get_dummies(X_train, drop_first=True)
corr_survived = df_dummies.corr(numeric_only=True)["Survived"].sort_values(ascending=False)
print(corr_survived)

sns.heatmap(df_dummies.corr(numeric_only=True)[["Survived"]].sort_values(by="Survived", ascending=False),
            annot=True, cmap="coolwarm")
plt.show()

#%% Selecionar as features

features = ['Pclass',  "FamilySize",'Title',
         'Fare', 'mulher', 'porto', 'crianca', 'idoso',  'expensive']

X_train = X_train[features]
X_test = X_test[features]

# X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
#X_train = X_train.reindex(columns=X_test.columns, fill_value=0)

y_train = train['Survived']


#%% Visualização

import matplotlib.pyplot as plt

# for i in X_train.columns:
#     plt.hist(X_train[i])
#     plt.title(i)
#     plt.show()
    
#%% Groupby
type(train)
gp = train.groupby(['Survived']).count()

#%% Pivot_table

table = pd.pivot_table(train, index = [ 'Survived'], columns=['Embarked'], values='PassengerId', aggfunc ='count')


#%% Padronização das variaveis

# scaler = StandardScaler() #media 0 e desvio padrão 1

# num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns

# print(num_cols)

# X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
# X_test[num_cols]= scaler.transform(X_test[num_cols])




from sklearn.preprocessing import OneHotEncoder

# Exemplo separando numéricas e categóricas
num_features = ["Fare", "FamilySize","porto","crianca", "idoso", "mulher", 'expensive']
cat_features = ["Pclass",  "Title"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features)
    ]
)

X_train = preprocessor.fit_transform(X_train[num_features + cat_features])
X_test = preprocessor.fit_transform(X_test[num_features + cat_features])



#%% Modelo e validação cruzada

#Logistic Regression
model_lr = LogisticRegression(random_state=0, max_iter=1000)

score1 = cross_val_score(model_lr, X_train, y_train, cv=10)

print("Logistic", np.mean(score1))

def treinar_modelo_lr(parametros):
  try:
      
      model_rf = LogisticRegression(C = parametros[0], penalty = parametros[1], solver = parametros[2], max_iter = 1000)
      
      score = cross_val_score(model_rf, X_train, y_train, cv = 10, error_score=np.nan)
      
      mean_score = np.mean(score)
    
      return -mean_score
  except Exception as e:
      print(f"[ERRO ignorado] {e} | Params: {parametros}")
      return 1e6

parametros = [(0.01, 10),
              ('l1', 'l2'), 
              ('lbfgs', 'liblinear')]

otimos = gp_minimize(treinar_modelo_lr, parametros, random_state = 0,  n_calls = 40, n_random_starts = 5  )
# print(otimos.fun, otimos.x)

model_lr = LogisticRegression(C = otimos.x[0], penalty = otimos.x[1], solver = otimos.x[2], max_iter = 1000)

score = cross_val_score(model_lr, X_train, y_train, cv = 10)

print("SVC Otimo", np.mean(score), "Anterior", np.mean(score1))
#%% Naive Bayes para classificação

from sklearn.naive_bayes import GaussianNB

model_nb = GaussianNB()

score = cross_val_score(model_nb, X_train, y_train, cv=10) 
print("Naive Bayes",np.mean(score))




#%% KNN para classificação
from sklearn.neighbors import KNeighborsClassifier

model_knn = KNeighborsClassifier(n_neighbors= 5, p = 2)

score = cross_val_score(model_knn, X_train, y_train, cv = 10)

print("KNN", np.mean(score))




#%% SVM para classificação
from sklearn.svm import SVC

model_svc = SVC(C = 3, kernel = 'rbf', degree = 2, gamma = 0.1)

score = cross_val_score(model_svc, X_train, y_train, cv = 10)

print("SVC", np.mean(score))

def treinar_modelo_svc(parametros):
  
  model_rf = SVC(C = parametros[0], kernel = 'rbf', degree = parametros[1], gamma = parametros[2])
  
  score = cross_val_score(model_rf, X_train, y_train, cv = 10, error_score=np.nan)
  
  mean_score = np.mean(score)

  return -mean_score

parametros = [(1, 5),
              (2,10), 
              (0.1, 0.6)]


otimos = gp_minimize(treinar_modelo_svc, parametros, random_state = 0,  n_calls = 40, n_random_starts = 5  )
# print(otimos.fun, otimos.x)

model_svc = SVC(C = otimos.x[0], kernel = 'rbf', degree = otimos.x[1], gamma = otimos.x[2])

score = cross_val_score(model_svc, X_train, y_train, cv = 10)

print("SVC Otimo", np.mean(score))

#%% Decision Tree

from sklearn.tree import DecisionTreeClassifier

model_dt = DecisionTreeClassifier(criterion = 'entropy', max_depth = 3, min_samples_split = 2, min_samples_leaf = 1, random_state = 0)

score1 = cross_val_score(model_dt, X_train, y_train, cv = 10)

print("DecisionTreeClassifier", np.mean(score1))

def treinar_modelo_dt(parametros):
  
  model_dt = DecisionTreeClassifier(criterion = parametros[0],  max_depth = parametros[1], 
                                    min_samples_split = parametros[2], min_samples_leaf = parametros[3], random_state = 0 )
  
  score = cross_val_score(model_dt, X_train, y_train, cv = 10)
  
  mean_score = np.mean(score)
  

  return -mean_score

parametros = [('entropy', 'gini'), 
              (3, 20),
              (2, 10),
              (1, 10)]


otimos = gp_minimize(treinar_modelo_dt, parametros, random_state = 0, n_calls = 30, n_random_starts = 10  )

model_dt = DecisionTreeClassifier(criterion = otimos.x[0],  max_depth = otimos.x[1], min_samples_split = otimos.x[2], min_samples_leaf = otimos.x[3], random_state = 0)

score = cross_val_score(model_dt, X_train, y_train, cv = 10)

print("DecisionTreeClassifier Otimo",np.mean(score), np.mean(score1))


#%% Random Forest

from sklearn.ensemble import RandomForestClassifier

model_rf = RandomForestClassifier(criterion = 'entropy', n_estimators = 100, max_depth = 5, min_samples_split = 2, min_samples_leaf = 1, random_state = 0)

score1 = cross_val_score(model_rf, X_train, y_train, cv = 10)

print("RandomForestClassifier",np.mean(score))


def treinar_modelo_forest(parametros):
  
  model_rf = RandomForestClassifier(criterion = parametros[0], n_estimators = parametros[1], max_depth = parametros[2], 
                                    min_samples_split = parametros[3], min_samples_leaf = parametros[4], random_state = 0, n_jobs = -1 )
  
  score = cross_val_score(model_rf, X_train, y_train, cv = 10)
  
  mean_score = np.mean(score)
  

  return -mean_score

parametros = [('entropy', 'gini'), 
              (100, 1000), 
              (3, 20),
              (2, 10),
              (1, 10)]


otimos = gp_minimize(treinar_modelo_forest, parametros, random_state = 0, n_calls = 30, n_random_starts = 10  )

model_rf = RandomForestClassifier(criterion = otimos.x[0], n_estimators = otimos.x[1], max_depth = otimos.x[2], min_samples_split = otimos.x[3], min_samples_leaf = otimos.x[4], random_state = 0)

score = cross_val_score(model_rf, X_train, y_train, cv = 10)

print("RandomForestClassifier Otimo",np.mean(score), np.mean(score1))
# #print(otimos.fun, otimos.x)

#%% Ensanble model (Voting)
from sklearn.ensemble import VotingClassifier

model_voting = VotingClassifier(estimators = [('LR', model_lr),('KNN', model_knn), ('DT', model_dt), ('SVC', model_svc), ('RF', model_rf)], voting = 'hard')

model_voting.fit(X_train, y_train)

score = cross_val_score(model_voting, X_train, y_train, cv = 10)

print("Voting", np.mean(score))


#%% modelo final

def verify_final_model_prediction(model, X_train, y_train, X_test, filename):

    model.fit(X_train, y_train)
    # y_pred = model.predict(X_train)
    score = model.score(X_train, y_train)
    print("Score de treinamento", score)
    # mc = confusion_matrix(y_train, y_pred)
    y_pred =model.predict(X_test)

    submission = pd.DataFrame(test['PassengerId'])

    submission['Survived'] = y_pred

    submission.to_csv(f'{filename}.csv', index=False)
    
verify_final_model_prediction(model_voting, X_train, y_train, X_test, "voting")
verify_final_model_prediction(model_knn, X_train, y_train, X_test, "model_knn")
verify_final_model_prediction(model_lr, X_train, y_train, X_test, "model_lr")
verify_final_model_prediction(model_dt, X_train, y_train, X_test, "model_dt")
verify_final_model_prediction(model_rf, X_train, y_train, X_test, "model_rf")
verify_final_model_prediction(model_svc, X_train, y_train, X_test, "model_svc")

#%% predição nos dados de teste

# y_pred =model_svc.predict(X_test)

# submission = pd.DataFrame(test['PassengerId'])

# submission['Survived'] = y_pred

# submission.to_csv('submission_svc.csv', index=False)

#Somente svc socre de 0.8473 --> kaggle 0.77751
#Somente logist regression socre de 0.8327 --> kaggle 0.77751


























































