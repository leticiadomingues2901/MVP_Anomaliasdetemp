import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

caminho_csv = "/content/country_annual.csv"

# Tradução
traducao_colunas = {
    "iso3": "codigo_iso3",
    "country": "pais",
    "continent": "continente",
    "year": "ano",
    "anomaly": "anomalia_termica",
    "coverage": "cobertura_espacial",
}

traducao_valores = {
    "BRA": "BRA",
    "Brazil": "Brasil",
    "South America": "América do Sul",
}

# Leitura da base bruta 
df_bruto = pd.read_csv(caminho_csv)

# Anos completos (1880-2025)
df_brasil_total = df_bruto[df_bruto["country"] == "Brazil"].copy()
df_brasil_total["year"] = pd.to_numeric(df_brasil_total["year"], errors="coerce")
df_brasil_total = df_brasil_total.dropna(subset=["year"]).copy()
df_brasil_total["year"] = df_brasil_total["year"].astype("int64")
df_brasil_total = df_brasil_total.sort_values("year").reset_index(drop=True)

# Recorte dos últimos 50 anos 
ano_maximo = int(df_brasil_total["year"].max())
ano_minimo_50 = ano_maximo - 49

df_brasil_50_orig = (
    df_brasil_total[df_brasil_total["year"] >= ano_minimo_50]
    .sort_values("year")
    .reset_index(drop=True)
)

# Tradução 
df_brasil_50_pt = df_brasil_50_orig.copy()
for coluna in df_brasil_50_pt.select_dtypes(include=["object", "string"]).columns:
  df_brasil_50_pt[coluna] = df_brasil_50_pt[coluna].replace(traducao_valores)

df_brasil_50_pt = df_brasil_50_pt.rename(columns=traducao_colunas)
df_brasil_50_pt["ano"] = df_brasil_50_pt["ano"].astype("int64")

print(
    f"Recorte: Brasil ({ano_minimo_50}–{ano_maximo}) | Linhas:"
    f" {len(df_brasil_50_pt)} | Colunas: {df_brasil_50_pt.shape[1]}"
)
print("Colunas traduzidas:", df_brasil_50_pt.columns.tolist())

# Tabela completa 
pd.set_option("display.max_rows", 60)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)
display(df_brasil_50_pt)

# Verificação de qualidade e outliers (1.5 * IQR)
print("\nAusências:", df_brasil_50_pt.isna().sum().to_dict())
print("Duplicatas completas:", int(df_brasil_50_pt.duplicated().sum()))
print("Anos duplicados:", int(df_brasil_50_pt["ano"].duplicated().sum()))
print(
    "Sequência anual contínua:",
    bool((df_brasil_50_pt["ano"].diff().dropna() == 1).all()),
)

serie_anom = df_brasil_50_pt["anomalia_termica"]
q1, q3 = serie_anom.quantile([0.25, 0.75])
iqr = q3 - q1
lim_inf, lim_sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print(
    f"Q1={q1:.3f} | Q3={q3:.3f} | IQR={iqr:.3f} | Limites"
    f" 1.5*IQR=[{lim_inf:.3f}, {lim_sup:.3f}]"
)
print(
    "Fora de 1.5*IQR:",
    int(((serie_anom < lim_inf) | (serie_anom > lim_sup)).sum()),
)

# Resumo estatístico
col_resumo = "anomalia_termica"
tabela_resumo_pt = pd.DataFrame({
    "variavel": [col_resumo],
    "minimo": [df_brasil_50_pt[col_resumo].min()],
    "maximo": [df_brasil_50_pt[col_resumo].max()],
    "media": [df_brasil_50_pt[col_resumo].mean()],
    "mediana": [df_brasil_50_pt[col_resumo].median()],
    "desvio_padrao": [df_brasil_50_pt[col_resumo].std()],
    "ausencias": [df_brasil_50_pt[col_resumo].isna().sum()],
})
print("\nResumo:")
display(tabela_resumo_pt)

# Frequências das variáveis 
for col_cat in ["codigo_iso3", "pais", "continente"]:
  print(f"\nFrequências - {col_cat}:")
  display(df_brasil_50_pt[col_cat].value_counts(dropna=False))

# Dicionário de dados traduzidos
dicionario_pt = pd.DataFrame([
    {
        "variavel_original": "iso3",
        "variavel_traduzida": "codigo_iso3",
        "significado": "Código alfabético de 3 letras do país segundo a norma ISO 3166-1 alpha-3",
        "tipo_python": str(df_brasil_50_pt["codigo_iso3"].dtype),
        "tipo_analitico": "Categórica nominal (identificador)",
        "unidade": "Adimensional (código)",
        "codigos_e_ausencias": (
            "Valor fixo 'BRA' no recorte; verificar ausências/nulos (0 no recorte)"
        ),
    },
    {
        "variavel_original": "country",
        "variavel_traduzida": "pais",
        "significado": "Nome do país de referência (traduzido de 'Brazil' para 'Brasil')",
        "tipo_python": str(df_brasil_50_pt["pais"].dtype),
        "tipo_analitico": "Categórica nominal",
        "unidade": "Adimensional (texto)",
        "codigos_e_ausencias": (
            "Valor fixo 'Brasil' após filtragem e tradução; 0 ausências no recorte"
        ),
    },
    {
        "variavel_original": "continent",
        "variavel_traduzida": "continente",
        "significado": "Continente associado ao país (traduzido de 'South America' para 'América do Sul')",
        "tipo_python": str(df_brasil_50_pt["continente"].dtype),
        "tipo_analitico": "Categórica nominal",
        "unidade": "Adimensional (texto)",
        "codigos_e_ausencias": (
            "Valor fixo 'América do Sul' no recorte; 0 ausências no recorte"
        ),
    },
    {
        "variavel_original": "year",
        "variavel_traduzida": "ano",
        "significado": "Ano civil de referência da observação anual",
        "tipo_python": str(df_brasil_50_pt["ano"].dtype),
        "tipo_analitico": "Numérica discreta (chave temporal)",
        "unidade": "Ano",
        "codigos_e_ausencias": (
            "Inteiros de 1976 a 2025 no recorte; sem duplicatas e sem ausências"
        ),
    },
    {
        "variavel_original": "anomaly",
        "variavel_traduzida": "anomalia_termica",
        "significado": (
            "Desvio anual de temperatura em relação à linha de base de referência da série"
        ),
        "tipo_python": str(df_brasil_50_pt["anomalia_termica"].dtype),
        "tipo_analitico": "Numérica contínua",
        "unidade": "°C (graus Celsius — conforme convenção de anomalias térmicas)",
        "codigos_e_ausencias": (
            "Valores positivos indicam aquecimento acima da linha de base e negativos,"
            " abaixo; 0 ausências no recorte"
        ),
    },
    {
        "variavel_original": "coverage",
        "variavel_traduzida": "cobertura_espacial",
        "significado": (
            "Proporção de cobertura espacial/de dados válida no ano para o país"
        ),
        "tipo_python": str(df_brasil_50_pt["cobertura_espacial"].dtype),
        "tipo_analitico": "Numérica contínua (proporção)",
        "unidade": "Proporção (0,0 a 1,0)",
        "codigos_e_ausencias": (
            "Igual a 1.0 em todos os 50 anos do recorte; valores próximos de 0 ou"
            " nulos indicariam cobertura reduzida/ausente"
        ),
    },
])
print("\nDicionário de variáveis traduzidas:")
display(dicionario_pt)

# Figura 1
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(
    df_brasil_50_pt["ano"],
    df_brasil_50_pt["anomalia_termica"],
    marker="o",
    markersize=4,
    linewidth=1.8,
    label="Anomalia térmica (°C)",
)
ax.axhline(0, color="gray", linestyle="--", linewidth=1, label="Zero")
ax.axhline(
    df_brasil_50_pt["anomalia_termica"].mean(),
    color="tab:orange",
    linestyle=":",
    linewidth=1.5,
    label=f"Média ({df_brasil_50_pt['anomalia_termica'].mean():.2f} °C)",
)
ax.set_title("Anomalia térmica anual no Brasil (1976–2025)")
ax.set_xlabel("Ano")
ax.set_ylabel("Anomalia térmica (°C)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Figura 2
g1 = df_brasil_50_pt[df_brasil_50_pt["ano"] <= 2000]["anomalia_termica"]
g2 = df_brasil_50_pt[df_brasil_50_pt["ano"] >= 2001]["anomalia_termica"]

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.boxplot([g1, g2], tick_labels=["1976–2000", "2001–2025"], patch_artist=True)
ax.set_title("Anomalia térmica por subperíodo (Brasil)")
ax.set_ylabel("Anomalia térmica (°C)")
ax.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# Comparação D1
comparacao_janelas = pd.DataFrame({
    "cenario": ["1976–2025 (n=50)", "1880–2025 (n=146)"],
    "min": [
        df_brasil_50_pt["anomalia_termica"].min(),
        df_brasil_total["anomaly"].min(),
    ],
    "max": [
        df_brasil_50_pt["anomalia_termica"].max(),
        df_brasil_total["anomaly"].max(),
    ],
    "media": [
        df_brasil_50_pt["anomalia_termica"].mean(),
        df_brasil_total["anomaly"].mean(),
    ],
    "dp": [
        df_brasil_50_pt["anomalia_termica"].std(),
        df_brasil_total["anomaly"].std(),
    ],
})
print("\nComparação de janelas (D1):")
display(comparacao_janelas)

# Verificações finais 
df_final = df_brasil_50_pt.copy()
assert df_final.shape == (50, 6)
assert df_final.isna().sum().sum() == 0
assert df_final["ano"].dtype == np.dtype("int64")
assert (df_final["ano"].diff().dropna() == 1).all()
print("\nOK:", df_final.shape)
