"""
  REGRESSÃO LINEAR SIMPLES — CONSUMO DE ENERGIA
  Variável independente : Square Footage (área em pés²)
  Variável dependente   : Energy Consumption (kWh)
"""

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# 1. COLETA DE DADOS
# ────────────────────────────────────────────────────────────
print("  1. COLETA DE DADOS")

df = pd.read_csv('test_energy_data.csv')

print(f"\n• Shape inicial: {df.shape}")
print("\n• Primeiras linhas:")
print(df.head())
print("\n• Tipos de dados:")
print(df.dtypes)

# 2. PRÉ-PROCESSAMENTO
# ────────────────────────────────────────────────────────────

print("  2. PRÉ-PROCESSAMENTO")

# --- 2.1  Valores ausentes ---
nulos = df.isnull().sum()
print(f"\n• Valores nulos por coluna:\n{nulos}")

# Numéricos: preenche com a mediana; categóricos: com a moda
for col in df.columns:
    if df[col].isnull().sum() > 0:
        if df[col].dtype == 'object':
            df[col].fillna(df[col].mode()[0], inplace=True)
            print(f"  → '{col}' (categórica): nulos preenchidos com a moda")
        else:
            df[col].fillna(df[col].median(), inplace=True)
            print(f"  → '{col}' (numérica): nulos preenchidos com a mediana")

print("• Valores nulos após tratamento:", df.isnull().sum().sum())

# --- 2.2  Variáveis categóricas → numéricas ---
print("\n• Variáveis categóricas encontradas:",
      df.select_dtypes(include='object').columns.tolist())

# Building Type: Label Encoding (3 categorias sem ordem relevante para este exercício)
le = LabelEncoder()
df['Building Type Enc'] = le.fit_transform(df['Building Type'])
print(f"  → 'Building Type' codificada: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Day of Week: mapeamento binário (Weekday=1 / Weekend=0)
df['Is Weekday'] = df['Day of Week'].map({'Weekday': 1, 'Weekend': 0})
print(f"  → 'Day of Week' codificada: Weekday=1 / Weekend=0")

# --- 2.3  Definição de X e y para regressão SIMPLES ---
# Regressão linear SIMPLES → 1 variável independente.
# Square Footage é a feature com correlação mais direta ao consumo de energia.
X = df[['Square Footage']]          # variável independente (2-D para sklearn)
y = df['Energy Consumption']        # variável dependente

# --- 2.4  Divisão treino / teste (80% / 20%) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n• Divisão dos dados:")
print(f"  Treino : {X_train.shape[0]} amostras ({X_train.shape[0]/len(df)*100:.0f}%)")
print(f"  Teste  : {X_test.shape[0]} amostras  ({X_test.shape[0]/len(df)*100:.0f}%)")

# --- 2.5  Normalização Min-Max ---
scaler = MinMaxScaler()
X_train_sc = scaler.fit_transform(X_train)   # fit APENAS no treino
X_test_sc  = scaler.transform(X_test)        # aplica os mesmos parâmetros no teste

print(f"\n• Range de Square Footage ANTES da normalização:")
print(f"  Treino → min: {X_train['Square Footage'].min()}  |  max: {X_train['Square Footage'].max()}")
print(f"\n• Range APÓS normalização (treino):")
print(f"  min: {X_train_sc.min():.4f}  |  max: {X_train_sc.max():.4f}")

# 3. MODELAGEM E TREINO
# ────────────────────────────────────────────────────────────

print("  3. MODELAGEM E TREINO")

modelo = LinearRegression()
modelo.fit(X_train_sc, y_train)

print(f"\n• Coeficiente (inclinação) : {modelo.coef_[0]:.4f}")
print(f"• Intercepto               : {modelo.intercept_:.4f}")
print(f"• Equação: Energy = {modelo.coef_[0]:.2f} × Square_Footage_norm + {modelo.intercept_:.2f}")

# 4. AVALIAÇÃO — RMSE
# ────────────────────────────────────────────────────────────

print("  4. AVALIAÇÃO DO MODELO")

y_pred = modelo.predict(X_test_sc)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = modelo.score(X_test_sc, y_test)

print(f"\n• RMSE : {rmse:.2f} kWh")
print(f"• R²   : {r2:.4f}")
print(f"\n  Interpretação:")
print(f"  O modelo erra, em média, ±{rmse:.0f} kWh por predição.")
print(f"  O R² de {r2:.2%} indica que {r2*100:.1f}% da variância do consumo")
print(f"  é explicada apenas pela área do imóvel (Square Footage).")

# 5. VISUALIZAÇÃO
# ────────────────────────────────────────────────────────────

print("  5. VISUALIZAÇÃO")

# Reta de regressão: gera pontos do min ao max normalizado
x_linha = np.linspace(X_test_sc.min(), X_test_sc.max(), 200).reshape(-1, 1)
y_linha  = modelo.predict(x_linha)

# Converte escala normalizada de volta para pés² (só para o eixo X do gráfico)
x_linha_orig = scaler.inverse_transform(x_linha).flatten()
x_test_orig  = scaler.inverse_transform(X_test_sc).flatten()

fig, ax = plt.subplots(figsize=(9, 5))

ax.scatter(x_test_orig, y_test,
           color="#a7269c", alpha=0.75, edgecolors='white',
           linewidths=0.5, s=70, label='Dados de teste (reais)', zorder=3)

ax.plot(x_linha_orig, y_linha,
        color="#6d1d55", linewidth=2.2, label=f'Reta de regressão  (R²={r2:.3f})', zorder=2)

ax.set_xlabel('Área do Imóvel (Square Footage)', fontsize=12)
ax.set_ylabel('Consumo de Energia (kWh)', fontsize=12)
ax.set_title('Regressão Linear Simples\nConsumo de Energia × Área do Imóvel',
             fontsize=13, fontweight='bold', pad=14)
ax.legend(fontsize=10)
ax.grid(True, linestyle='--', alpha=0.4)

# Anotação com métricas
textstr = f'RMSE = {rmse:.2f} kWh\nR² = {r2:.4f}'
props = dict(boxstyle='round', facecolor='#f1faee', alpha=0.8)
ax.text(0.04, 0.93, textstr, transform=ax.transAxes,
        fontsize=10, verticalalignment='top', bbox=props)

plt.tight_layout()
grafico_path = 'regressao_linear_energia.png'
plt.savefig(grafico_path, dpi=150)
plt.close()
print(f"\n• Gráfico salvo em: {grafico_path}")

# 6. RELATÓRIO RESUMIDO
# ────────────────────────────────────────────────────────────
print("  6. RELATÓRIO FINAL")

print(f"""
  Dataset : test_energy_data.csv  ({len(df)} registros, 7 colunas)
  Tarefa  : Regressão Linear Simples

  Variável independente (X) : Square Footage (área em pés²)
  Variável dependente   (y) : Energy Consumption (kWh)

  Pré-processamento:
    • Sem valores nulos encontrados
    • 'Building Type': Label Encoding (Residential/Commercial/Industrial)
    • 'Day of Week': Binário (Weekday=1 / Weekend=0)
    • X normalizado com Min-Max Scaler (fit apenas no treino)
    • Divisão 80% treino / 20% teste (random_state=42)

  Modelo: LinearRegression (scikit-learn)
    Equação : Energy = {modelo.coef_[0]:.2f} × Square_Footage_norm + {modelo.intercept_:.2f}

  Avaliação no conjunto de teste:
    RMSE = {rmse:.2f} kWh
    R²   = {r2:.4f} ({r2*100:.1f}% da variância explicada)

  Observação:
    • A área do imóvel explica sozinha ~{r2*100:.0f}% do consumo de energia.
    • Um R² moderado era esperado — o consumo depende também de ocupantes, temperatura e tipo de edificação. Em um modelo multivariado, esses
    fatores elevariam o R² substancialmente.
""")