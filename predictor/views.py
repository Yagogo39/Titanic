from django.shortcuts import render
import numpy as np
import pickle

# Cargar el modelo
with open('model.pkl', 'rb') as f:
    data = pickle.load(f)
model = data['model']
feature_names = data['feature_names']

def index(request):
    prediction = None

    if request.method == 'POST':
        age = float(request.POST['age'])
        pclass = int(request.POST['pclass'])
        sex = request.POST['sex']
        sibsp = int(request.POST['sibsp'])
        parch = int(request.POST['parch'])
        fare = float(request.POST['fare'])
        embarked = request.POST['embarked']

        # ---- Simplificación ----
        # Como no tenemos todos los tickets y codificaciones aquí,
        # usaremos 0s para las columnas que faltan
        user_data = np.zeros(len(feature_names))

        # Rellenar con lo básico
        # Busca los nombres exactos en feature_names y colócalos
        if 'Age' in feature_names:
            user_data[feature_names.index('Age')] = age
        if 'SibSp' in feature_names:
            user_data[feature_names.index('SibSp')] = sibsp
        if 'Parch' in feature_names:
            user_data[feature_names.index('Parch')] = parch
        if 'Fare' in feature_names:
            user_data[feature_names.index('Fare')] = fare

        # Pclass
        if pclass == 1 and 'Pclass0' in feature_names:
            user_data[feature_names.index('Pclass0')] = 1
        elif pclass == 2 and 'Pclass1' in feature_names:
            user_data[feature_names.index('Pclass1')] = 1
        elif pclass == 3 and 'Pclass2' in feature_names:
            user_data[feature_names.index('Pclass2')] = 1

        # Sex
        if sex.lower() == 'male' and 'Male' in feature_names:
            user_data[feature_names.index('Male')] = 1
        elif sex.lower() == 'female' and 'Female' in feature_names:
            user_data[feature_names.index('Female')] = 1

        # Embarked
        if embarked.upper() == 'C' and 'Embarked0' in feature_names:
            user_data[feature_names.index('Embarked0')] = 1
        elif embarked.upper() == 'Q' and 'Embarked1' in feature_names:
            user_data[feature_names.index('Embarked1')] = 1
        elif embarked.upper() == 'S' and 'Embarked2' in feature_names:
            user_data[feature_names.index('Embarked2')] = 1

        # Predicción
        X_user = user_data.reshape(1, -1)
        prediction = int(model.predict(X_user)[0])

    return render(request, 'predictor/index.html', {'prediction': prediction})
