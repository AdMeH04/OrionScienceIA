import streamlit as st
import pandas as pd
import joblib
import plotly.express as px


# CONFIGURACION DE PAGINA
st.set_page_config(
    page_title="OrionScienceIA",
    page_icon="🔬",
    layout="wide"
)

# ESTILO VISUAL
st.markdown("""
<style>
.stApp {
    background-color: #0B1120;
    color: #FFFFFF;
}
[data-testid="stSidebar"] {
    background-color: #111827;
}
[data-testid="stMetric"] {
    background-color: #1E293B;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #334155;
}
[data-testid="stMetricLabel"] {
    color: #CBD5E1;
}
[data-testid="stMetricValue"] {
    color: #A78BFA;
}
h1, h2, h3 {
    color: #E2E8F0;
}
.stButton > button {
    background-color: #6366F1;
    color: white;
    border: none;
    border-radius: 10px;
    width: 100%;
    font-weight: bold;
}
.stButton > button:hover {
    background-color: #4F46E5;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# CARGAR MODELO Y DATOS
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_becas.pkl")

@st.cache_data
def cargar_datos():
    return pd.read_csv("datos_limpios.csv")

modelo = cargar_modelo()
df = cargar_datos()
precision = joblib.load("precision.pkl")

# MENU LATERAL
with st.sidebar:
    st.title("🔬 OrionScienceIA")
    st.caption("Inteligencia cientifica y tecnologica")

    opcion = st.radio(
        "Menu principal",
        [
            "Inicio",
            "Analisis estadistico",
            "Simulador predictivo",
            "Asistente IA",
            "Acerca del proyecto"
        ]
    )

    st.divider()
    st.markdown("**Categoria:** Ciencia y tecnologia")
    st.markdown("**Fuente:** datos.gob.mx")
    st.markdown("**Modelo:** Random Forest")

# PAGINA DE INICIO
if opcion == "Inicio":

    st.title("🔬 OrionScienceIA")

    st.subheader(
        "Sistema inteligente de analisis y prediccion "
        "de becas cientificas en Mexico"
    )

    st.write(
        "Plataforma basada en datos abiertos, "
        "Machine Learning e inteligencia artificial "
        "para el analisis de becas academicas."
    )

    st.divider()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Registros analizados", f"{len(df):,}")
    c2.metric("Precision del modelo", f"{precision*100:.2f}%")
    c3.metric("Instituciones", df["institucion"].nunique())
    c4.metric("Areas de conocimiento", df["area_conocimiento"].nunique())

    st.divider()

    st.subheader("Distribucion de becas por nivel academico")

    niveles = (
        df["nivel_estudios"]
        .value_counts()
        .reset_index()
    )

    niveles.columns = ["Nivel academico", "Becas"]

    fig = px.bar(
        niveles,
        x="Nivel academico",
        y="Becas",
        color="Nivel academico",
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Los datos corresponden al conjunto oficial "
        "de personas beneficiarias de becas S190, "
        "segundo semestre de 2025."
    )

# ANALISIS ESTADISTICO
elif opcion == "Analisis estadistico":

    st.title("📊 Analisis estadistico")

    area = st.selectbox(
        "Filtrar por area de conocimiento",
        ["Todas"] +
        sorted(df["area_conocimiento"].dropna().unique().tolist())
    )

    datos = df.copy()

    if area != "Todas":
        datos = datos[
            datos["area_conocimiento"] == area
        ]

    c1, c2 = st.columns(2)

    c1.metric("Registros", f"{len(datos):,}")
    c2.metric(
        "Instituciones",
        datos["institucion"].nunique()
    )

    st.subheader("Distribucion por nivel de estudios")

    fig1 = px.pie(
        datos,
        names="nivel_estudios",
        hole=0.45,
        template="plotly_dark"
    )

    st.plotly_chart(fig1, use_container_width=True)

    st.subheader("Instituciones con mas registros")

    instituciones = (
        datos["institucion"]
        .value_counts()
        .head(10)
        .reset_index()
    )

    instituciones.columns = ["Institucion", "Becas"]

    fig2 = px.bar(
        instituciones,
        x="Becas",
        y="Institucion",
        orientation="h",
        color="Becas",
        color_continuous_scale="Purples",
        template="plotly_dark"
    )

    fig2.update_layout(
        yaxis={"categoryorder": "total ascending"}
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Distribucion por area de conocimiento")

    areas = (
        datos["area_conocimiento"]
        .value_counts()
        .reset_index()
    )

    areas.columns = ["Area", "Becas"]

    fig3 = px.bar(
        areas,
        x="Area",
        y="Becas",
        color="Area",
        template="plotly_dark"
    )

    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Vista de datos procesados")
    st.dataframe(
        datos.head(100),
        use_container_width=True
    )

# SIMULADOR PREDICTIVO
elif opcion == "Simulador predictivo":

    st.title("🧠 Simulador predictivo")

    st.write(
        "Selecciona las caracteristicas de una beca "
        "para predecir su nivel academico."
    )

    col1, col2 = st.columns(2)

    with col1:

        institucion = st.selectbox(
            "Institucion",
            sorted(df["institucion"].dropna().unique())
        )

        pais = st.selectbox(
            "Pais",
            sorted(df["pais"].dropna().unique())
        )

        entidad = st.selectbox(
            "Entidad federativa",
            sorted(df["entidad"].dropna().unique())
        )

    with col2:

        area = st.selectbox(
            "Area de conocimiento",
            sorted(df["area_conocimiento"].dropna().unique())
        )

        modalidad = st.selectbox(
            "Modalidad de beca",
            sorted(df["modalidad"].dropna().unique())
        )

        programa = st.selectbox(
            "Programa academico",
            sorted(df["programa"].dropna().unique())
        )

    if st.button("Generar prediccion"):

        entrada = pd.DataFrame([{
            "institucion": institucion,
            "pais": pais,
            "entidad": entidad,
            "area_conocimiento": area,
            "modalidad": modalidad,
            "programa": programa
        }])

        prediccion = modelo.predict(entrada)[0]
        probabilidades = modelo.predict_proba(entrada)[0]

        confianza = max(probabilidades) * 100

        st.session_state["prediccion"] = prediccion
        st.session_state["confianza"] = confianza
        st.session_state["area"] = area
        st.session_state["institucion"] = institucion

        st.divider()

        st.subheader("Resultado de la prediccion")

        c1, c2 = st.columns(2)

        c1.metric("Nivel academico predicho", prediccion)

        c2.metric(
            "Probabilidad estimada",
            f"{confianza:.2f}%"
        )

        resultados = pd.DataFrame({
            "Nivel academico": modelo.classes_,
            "Probabilidad": probabilidades * 100
        })

        resultados = resultados.sort_values(
            "Probabilidad",
            ascending=False
        )

        fig = px.bar(
            resultados,
            x="Nivel academico",
            y="Probabilidad",
            color="Nivel academico",
            template="plotly_dark"
        )

        fig.update_yaxes(range=[0, 100])

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "La prediccion es una estimacion estadistica. "
            "No determina la elegibilidad ni garantiza "
            "la obtencion de una beca."
        )


# ASISTENTE DE INTELIGENCIA ARTIFICIAL
elif opcion == "Asistente IA":

    st.title("🤖 Asistente de inteligencia artificial")

    if "prediccion" not in st.session_state:

        st.warning("Primero realiza una prediccion.")

    else:

        prediccion = st.session_state["prediccion"]
        confianza = st.session_state["confianza"]
        area = st.session_state["area"]
        institucion = st.session_state["institucion"]

        c1, c2 = st.columns(2)

        c1.metric("Nivel academico", prediccion)
        c2.metric("Probabilidad", f"{confianza:.2f}%")

        enfoque = st.selectbox(
            "Enfoque de las recomendaciones",
            [
                "Desarrollo cientifico",
                "Innovacion tecnologica",
                "Impacto social",
                "Distribucion de becas",
                "Desarrollo regional"
            ]
        )

        if st.button("Generar recomendaciones con IA"):

            try:

                client = Groq(
                    api_key=st.secrets["GROQ_API_KEY"]
                )

                disponibles = [
                    m.id
                    for m in client.models.list().data
                    if getattr(m, "active", True)
                ]

                preferidos = [
                    "llama-3.3-70b-versatile",
                    "llama-3.1-8b-instant",
                    "openai/gpt-oss-20b",
                    "openai/gpt-oss-120b"
                ]

                candidatos = [
                    m for m in preferidos
                    if m in disponibles
                ]

                candidatos += [
                    m for m in disponibles
                    if m not in candidatos
                    and any(
                        x in m.lower()
                        for x in ["llama", "gpt-oss", "qwen"]
                    )
                    and not any(
                        x in m.lower()
                        for x in ["guard", "audio", "embed"]
                    )
                ]

                prompt = f"""
                Analiza estos resultados de becas
                cientificas y tecnologicas en Mexico.

                Institucion: {institucion}
                Area: {area}
                Nivel academico: {prediccion}
                Probabilidad: {confianza:.2f}%
                Precision del modelo: {precision*100:.2f}%
                Enfoque: {enfoque}

                Genera en español:

                1. Interpretacion del resultado.
                2. Problematicas potenciales.
                3. Cinco recomendaciones estrategicas.
                4. Impacto social esperado.
                5. Propuesta de implementacion.
                6. Conclusion.

                No inventes estadisticas.
                No determines la elegibilidad de personas.
                Distingue los hechos de las hipotesis.
                """

                respuesta = None

                with st.spinner("Generando recomendaciones..."):

                    for modelo_activo in candidatos:

                        try:

                            resultado = client.chat.completions.create(
                                model=modelo_activo,
                                messages=[
                                    {
                                        "role": "system",
                                        "content": "Eres un especialista en ciencia, tecnologia y analisis de datos."
                                    },
                                    {
                                        "role": "user",
                                        "content": prompt
                                    }
                                ],
                                temperature=0.4,
                                max_completion_tokens=1500
                            )

                            respuesta = resultado.choices[0].message.content

                            if respuesta:
                                break

                        except Exception:
                            continue

                if respuesta:

                    st.session_state["informe_ia"] = respuesta
                    st.session_state["modelo_ia"] = modelo_activo

                else:

                    st.error("No hay modelos disponibles en este momento.")

            except Exception:

                st.error("Verifica tu API Key, conexion y limites de Groq.")

        if "informe_ia" in st.session_state:

            st.success("Recomendaciones generadas correctamente")

            st.caption(
                "Modelo utilizado: "
                + st.session_state["modelo_ia"]
            )

            st.markdown(st.session_state["informe_ia"])

            st.download_button(
                "Descargar informe",
                data=st.session_state["informe_ia"],
                file_name="Informe_OrionScienceIA.txt",
                mime="text/plain"
            )

            st.caption("Recomendaciones orientativas sujetas a revision humana.")



# INFORMACION DEL PROYECTO
elif opcion == "Acerca del proyecto":

    st.title("ℹ️ Acerca de OrionScienceIA")

    st.markdown("""
    ### Objetivo general

    Desarrollar una herramienta inteligente para analizar
    y clasificar becas academicas mediante datos oficiales
    y algoritmos de Machine Learning.

    ### Tecnologias utilizadas

    - Python
    - Pandas
    - Scikit-learn
    - Random Forest
    - Streamlit
    - Plotly
    - Joblib

    ### Variables de entrada

    1. Institucion
    2. Pais
    3. Entidad federativa
    4. Area de conocimiento
    5. Modalidad
    6. Programa academico

    ### Variable objetivo

    Nivel de estudios.

    ### Impacto social

    Facilitar el analisis de la distribucion de becas,
    identificar patrones academicos y apoyar la toma
    de decisiones en ciencia y tecnologia.
    """)

    st.metric(
        "Precision del modelo",
        f"{precision*100:.2f}%"
    )

    st.markdown(
        "[Consultar fuente oficial]"
        "(https://www.datos.gob.mx/dataset/"
        "personas_beneficiarias_becas_s190)"
    )

st.divider()
st.caption(
    "OrionScienceIA | Ciencia y Tecnologia | Proyecto Final"
)
