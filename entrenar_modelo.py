import pandas as pd
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Cargar datos oficiales
df = pd.read_csv(
    "s190_becas_2s_2025.csv",
    low_memory=False
)

# 2. Definir variables de entrada y salida
variables = [
    "institucion",
    "pais",
    "entidad",
    "area_conocimiento",
    "modalidad",
    "programa"
]
objetivo = "nivel_estudios"

# 3. Limpieza de datos
df = df[variables + [objetivo, "cvu"]].copy()
df = df.dropna()

for columna in variables + [objetivo]:
    df[columna] = df[columna].astype(str).str.strip()

# Conservar categorias con suficientes registros
frecuencias = df[objetivo].value_counts()
categorias = frecuencias[frecuencias >= 100].index
df = df[df[objetivo].isin(categorias)]

df["programa"] = df["programa"].str.replace(
    r"\b(maestr[ií]as?|doctorados?|especialidades|especialidad|posdoctorados?|postdoctorados?|posdoctoral|postdoctoral|licenciaturas?|masters?|ph\.?d\.?)\b",
    "",
    case=False,
    regex=True
).str.strip()

X = df[variables]
y = df[objetivo]

# 4. Dividir datos sin repetir beneficiarios
division = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train, test = next(
    division.split(X, y, groups=df["cvu"].astype(str))
)

X_train = X.iloc[train]
X_test = X.iloc[test]
y_train = y.iloc[train]
y_test = y.iloc[test]

# 5. Transformar variables categoricas
preprocesador = ColumnTransformer([
    (
        "categoricas",
        OneHotEncoder(handle_unknown="ignore"),
        variables
    )
])

# 6. Crear modelo predictivo
modelo = Pipeline([
    ("preprocesamiento", preprocesador),
    ("clasificador", RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1
    ))
])

# 7. Entrenar modelo
print("Entrenando OrionScienceIA...")
modelo.fit(X_train, y_train)

# 8. Evaluar precision
predicciones = modelo.predict(X_test)
precision = accuracy_score(y_test, predicciones)

print("\nRESULTADOS DE ORION SCIENCE IA")
print("Registros utilizados:", len(df))
print(f"Precision: {precision * 100:.2f}%")

print("\nReporte de clasificacion:")
print(classification_report(
    y_test,
    predicciones,
    zero_division=0
))

# 9. Exportar modelo
joblib.dump(modelo, "modelo_becas.pkl", compress=3)

# 10. Guardar datos anonimos para el dashboard
df[variables + [objetivo]].to_csv(
    "datos_limpios.csv",
    index=False
)

# 11. Guardar precision
joblib.dump(precision, "precision.pkl")

print("\nModelo guardado correctamente.")
