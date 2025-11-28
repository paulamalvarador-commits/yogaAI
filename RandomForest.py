import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder 
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import numpy as np
#from joblib import dump # Para guardar el modelo

# 1. Cargar el dataset
df = pd.read_csv("Training_Dataset_With_Errors.csv")

# 2. Definir Features (X) y Target (y)
angle_columns = [
    'left_elbow_angle', 'right_elbow_angle', 'left_shoulder_angle',
    'right_shoulder_angle', 'left_knee_angle', 'right_knee_angle',
    'angle_for_ardhaChandrasana1', 'angle_for_ardhaChandrasana2',
    'hand_angle', 'left_hip_angle', 'right_hip_angle', 'neck_angle_uk',
    'left_wrist_angle_bk', 'right_wrist_angle_bk'
]

X = df[angle_columns]

# Target (y): Clasificación Global (0 = Correcta, 1 = Incorrecta)
# Mapeo: 'good' -> 0, 'subtle'/'obvious' -> 1
le = LabelEncoder()
y = le.fit_transform(df['Error_Type'])
target_names = le.classes_

# 3. Dividir el dataset (80% entrenamiento, 20% prueba)
# stratify=y asegura que la proporción de clases se mantenga en ambos sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Entrenar el modelo RandomForestClassifier
# class_weight='balanced' ayuda a manejar la descompensación de datos (más 'bad' que 'good')
#model = RandomForestClassifier(n_estimators=100, random_state=42,min_samples_leaf=2, class_weight='balanced')
#model = SVC(class_weight='balanced', kernel='rbf', C=5, gamma='scale')

scale = len(y_train[y_train==0]) / len(y_train[y_train==1])

model = XGBClassifier(
    scale_pos_weight=scale,
    n_estimators=200,
    learning_rate=0.05,
    max_depth=6
)

model.fit(X_train, y_train)

# 5. Evaluar el modelo
y_pred = model.predict(X_test)

accuracy_train = model.score(X_train, y_train) # Exactitud entrenamiento
accuracy = model.score(X_test, y_test) # Exactitud test
print("Accuracy train:", accuracy_train)
print("Accuracy:", accuracy)
report = classification_report(y_test, y_pred, target_names=target_names)
print("Reporte de Clasificación:\n")
print(report)

# 6. Guardar el modelo entrenado
#dump(model, 'pose_classifier_rf.pkl')
