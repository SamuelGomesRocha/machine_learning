# Análise Habitacional — Predição de Preços Imobiliários na Califórnia

![Status](https://img.shields.io/badge/status-conclu%C3%ADdo-brightgreen)
![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Regress%C3%A3o-orange)

Modelo de aprendizado de máquina de ponta a ponta para estimar o valor médio de imóveis por região no estado da Califórnia a partir de indicadores do Censo dos EUA, servindo de insumo para decisões de investimento imobiliário.

📓 **Notebook principal:** [`Machine Learning - Analise Habitacional.ipynb`](./Machine%20Learning%20-%20Analise%20Habitacional.ipynb)  
📊 **Base versionada:** [`Bases de Dados/housing.csv`](./Bases%20de%20Dados/housing.csv)

---

## Panorama Geral e Objetivos

- **Objetivo Geral:** Aprender com indicadores demográficos, geográficos e habitacionais para prever o preço médio dos imóveis (`median_house_value`) em qualquer região.
- **Objetivo de Negócio:** Compreender quais regiões oferecem melhor potencial para investimento imobiliário.

### Pipeline de ML para Investimentos Imobiliários

```mermaid
flowchart LR
    A[Componentes Upstream] --> B[Dados da Região]
    B --> C[Preço da Região - Modelo ML]
    C --> D[Preços da Região - Base de Dados]
    D --> E[Análise de Investimentos + Outros Sinais]
    E --> F[Investimentos]
```

---

## Enquadramento do Problema e Hipóteses

| Aspecto | Definição | Justificativa |
| :--- | :--- | :--- |
| **Tipo de Aprendizado** | Supervisionado | Os dados são rotulados com a saída esperada (`entrada + saída → regra`). |
| **Tarefa** | Regressão Múltipla e Univariada | Usa múltiplos atributos preditores para estimar um único valor numérico por região. |
| **Regime de Treinamento** | Aprendizado em Lote (*Batch*) | Não há fluxo contínuo de entrada em tempo real; o conjunto é estático e compacto (`~1,6 MB`). |
| **Métrica de Performance** | **RMSE** (*Root Mean Squared Error*) | Quantifica a magnitude típica dos erros de predição na mesma escala do valor dos imóveis. |
| **Verificação de Hipóteses** | Variável-alvo contínua | Os preços são números reais, e não classes discretas — confirmando regressão em vez de classificação. |

---

## Sobre os Dados

Cada linha representa um **grupo de bairros** (chamado aqui de **Região**), a menor unidade geográfica para a qual o Departamento do Censo dos Estados Unidos publica dados amostrais — tipicamente entre **600 e 3.000 habitantes**.

- **Origem:** [`housing.tgz`](https://github.com/ageron/data/raw/main/housing.tgz) (referência: [`02_end_to_end_machine_learning_project.ipynb`](http://homl.info/colab3))
- **Dimensões:** `20.640` instâncias e `10` colunas

### Dicionário de Atributos

| Coluna | Tipo | Não Nulos | Observação |
| :--- | :--- | :---: | :--- |
| `longitude` | `float64` | 20.640 | Coordenada geográfica oeste-leste |
| `latitude` | `float64` | 20.640 | Coordenada geográfica norte-sul |
| `housing_median_age` | `float64` | 20.640 | Idade mediana das moradias na região |
| `total_rooms` | `float64` | 20.640 | Total de cômodos na região |
| `total_bedrooms` | `float64` | **20.433** | Total de quartos (**207 valores ausentes**) |
| `population` | `float64` | 20.640 | População residente na região |
| `households` | `float64` | 20.640 | Número total de domicílios |
| `median_income` | `float64` | 20.640 | Renda média dos moradores |
| `median_house_value` | `float64` | 20.640 | **Alvo:** preço médio dos imóveis na região (teto em `$500.001`) |
| `ocean_proximity` | `object` | 20.640 | Proximidade do oceano (`<1H OCEAN`: 9.136; `INLAND`: 6.551; `NEAR OCEAN`: 2.658; `NEAR BAY`: 2.290; `ISLAND`: 5) |

---

## Desenvolvimento e Metodologia

### 1. Obtenção, Inspeção e Particionamento Estratificado
- Coleta automatizada via `carrega_dados_do_dataset()` (`datasets/housing/housing.csv`) e inspeção inicial (`head()`, `info()`, `describe()`, `value_counts()` e histogramas).
- Comparação prática entre amostragem aleatória simples, particionamento determinístico por hash (`crc32` via índice e chave geográfica `longitude * 1000 + latitude`) e **amostragem estratificada por faixas de renda** (`StratifiedShuffleSplit`, `test_size=0.2`, `random_state=42` → `16.512` amostras de treino e `4.128` de teste), adotada no fluxo principal.

### 2. Análise Exploratória e Correlações
- Mapas de dispersão espacial (`longitude` × `latitude`) destacando adensamento populacional (`alpha=0.2`) e concentração de imóveis mais valorizados nas áreas costeiras.
- **Correlação de Pearson (`r`) com `median_house_value`:** `median_income` apresentou-se como o preditor individual mais forte (**`+0,688`**), seguida por `latitude` (`-0,140`), `total_rooms` (`+0,137`) e `housing_median_age` (`+0,102`).

### 3. Preparação dos Dados e Pipeline de Pré-processamento
Após testes isolados com `SimpleImputer`, `OrdinalEncoder`, `OneHotEncoder`, `MinMaxScaler` e `FunctionTransformer(np.log)`, foi estruturado um **`ColumnTransformer` unificado** com transformador geográfico customizado (`ClusterSimilarity` via `KMeans` + `rbf_kernel`):

| Bloco do Pipeline | Atributos de Entrada | Transformações Aplicadas |
| :--- | :--- | :--- |
| `bedrooms`, `rooms_per_house`, `people_per_house` | Pares habitacionais e populacionais | `SimpleImputer(median)` → razão entre colunas (`FunctionTransformer`) → `StandardScaler` |
| `log` | `total_bedrooms`, `total_rooms`, `population`, `households`, `median_income` | `SimpleImputer(median)` → `np.log` (tratamento de cauda longa) → `StandardScaler` |
| `geo` | `latitude`, `longitude` | `ClusterSimilarity` (`KMeans` + `rbf_kernel`, `gamma=1.0`, `n_clusters` ajustável — 10 no baseline, 45 no modelo final) |
| `cat` | `ocean_proximity` | `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore")` |
| `remainder` | `housing_median_age` | `SimpleImputer(median)` → `StandardScaler` |

---

## Resultados e Avaliação

### Comparação dos Modelos e Otimização

| Etapa / Modelo | Estratégia de Avaliação | Métrica Registrada | RMSE Equivalente | Diagnóstico |
| :--- | :--- | :--- | :---: | :--- |
| `LinearRegression` | Treino completo | RMSE = `68.972,89` | `68.972,89` | *Underfitting* (subajuste) |
| `DecisionTreeRegressor` | Treino completo | MSE = `0,0` | `0,00` | *Overfitting* severo |
| `DecisionTreeRegressor` | Validação Cruzada (`cv=10`) | MSE médio = `4,43 × 10⁹` | `~66.559` | Alta variância em dados não vistos |
| `RandomForestRegressor` (base) | Validação Cruzada (`cv=10`) | MSE médio = `2,21 × 10⁹` | `~47.062` | Melhor desempenho entre os modelos base |
| `RandomForestRegressor` (`GridSearchCV`) | 15 combinações × `cv=5` (75 ajustes) | MSE médio = `1,85 × 10⁹` (`n_clusters=15`, `max_features=6`) | `~43.054` | Ganho consistente com ajuste de hiperparâmetros |
| **`RandomForestRegressor` (`RandomizedSearchCV` — `final_model`)** | **Conjunto de Teste Estratificado (`4.128` amostras)** | **MSE = `1.717.732.227,92`** | **`41.445,53`** | **Modelo final validado** |

### Ajuste Fino e Importância dos Atributos (`final_model`)
- O `RandomizedSearchCV` (`n_iter=10`, `cv=3`, `scoring="neg_root_mean_squared_error"`, `random_state=42`) explorou `n_clusters ∈ [3, 50)` e `max_features ∈ [2, 20)`, selecionando um pipeline final com **45 clusters geográficos**.
- A inspeção de `feature_importances_` evidenciou o peso da **renda média transformada**, da condição de região interiorana (`cat__ocean_proximity_INLAND`: **`0,0734`**), das **razões criadas na engenharia de atributos** (`bedrooms__ratio`: **`0,0656`**; `rooms_per_house__ratio`: **`0,0536`**; `people_per_house__ratio`: **`0,0460`**) e dos principais clusters geográficos (como `geo__Cluster 30 similarity`: **`0,0418`**).
- As demais categorias de proximidade com o oceano apresentaram contribuição residual (`<1H OCEAN`: `0,0018`; `NEAR OCEAN`: `0,0015`; `NEAR BAY`: `0,0004`; `ISLAND`: `0,00003`), indicando que os clusters espaciais e o indicador `INLAND` já capturam quase toda a informação de localização relevante.

### Intervalo de Confiança (Conjunto de Testes)
Aplicando a distribuição *t* de Student (`scipy.stats.t.interval`) sobre os erros quadráticos das predições em `strat_test_set`, o **intervalo de confiança de 95% para o RMSE final** é:

```text
RMSE final: 41.445,53
IC 95%:     [39.293,56 ; 43.491,16]
```

---

## Possíveis Evoluções Futuras

- [ ] Testar a remoção das categorias menos informativas de `ocean_proximity` para simplificar o modelo mantendo o desempenho.
- [ ] Serializar o `final_model` com `joblib` para reutilização fora do notebook.
- [ ] Expor as predições via API ou rotina em lote para integração com o componente de análise de investimentos.

---

## Como Executar

1. Instale as dependências:
   ```bash
   pip install pandas numpy matplotlib scikit-learn scipy jupyter
   ```
2. Abra [`Machine Learning - Analise Habitacional.ipynb`](./Machine%20Learning%20-%20Analise%20Habitacional.ipynb) no Jupyter Notebook, VS Code ou Google Colab.
3. Execute as células em sequência.

> **Nota sobre os dados:** a célula de carregamento baixa automaticamente o arquivo para `datasets/housing/housing.csv`. Caso prefira trabalhar totalmente offline, basta apontar `pd.read_csv()` para `Bases de Dados/housing.csv`.

---

## Referência Bibliográfica

GÉRON, Aurélien. **Mãos à obra: aprendizado de máquina com Scikit-Learn, Keras & TensorFlow**: conceitos, ferramentas e técnicas para a construção de sistemas inteligentes. 3. ed. Rio de Janeiro: Alta Books, 2025. p. 28-77.