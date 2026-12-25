# Análise Habitacional — Predição de Preços Imobiliários na Califórnia

![Status](https://img.shields.io/badge/status-em%20andamento-yellow)
![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Regress%C3%A3o-orange)

Modelo de aprendizado de máquina para estimar o valor médio de imóveis por região no estado da Califórnia a partir de indicadores do Censo dos EUA, servindo de insumo para decisões de investimento imobiliário.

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
| `median_house_value` | `float64` | 20.640 | **Alvo:** preço médio dos imóveis na região |
| `ocean_proximity` | `object` | 20.640 | Proximidade do oceano (`<1H OCEAN`: 9.136; `INLAND`: 6.551; `NEAR OCEAN`: 2.658; `NEAR BAY`: 2.290; `ISLAND`: 5) |

---

## Etapas Concluídas e Resultados

### 1. Obtenção, Inspeção e Particionamento Estratificado
- Coleta automatizada via `carrega_dados_do_dataset()` (`datasets/housing/housing.csv`) e análise exploratória inicial (`info()`, `describe()`, `value_counts()` e histogramas).
- Comparação entre amostragem aleatória simples, particionamento por hash (`crc32` com índice e chave geográfica `longitude * 1000 + latitude`) e **amostragem estratificada por faixas de renda** (`StratifiedShuffleSplit`, 80% treino / 20% teste → `16.512` e `4.128` instâncias), adotada no fluxo principal.

### 2. Análise Geográfica e Correlações
- Mapas de dispersão espacial (`longitude` × `latitude`) evidenciando densidade populacional (`alpha=0.2`) e concentração de maiores valores imobiliários próximos à costa.
- **Correlação de Pearson (`r`) com `median_house_value`:** `median_income` destacou-se como o preditor mais forte (**`+0,688`**), seguida por `latitude` (`-0,140`), `total_rooms` (`+0,137`) e `housing_median_age` (`+0,102`).

### 3. Preparação dos Dados e Pipeline de Pré-processamento
Após experimentação individual com `SimpleImputer`, `OrdinalEncoder`, `OneHotEncoder`, `MinMaxScaler` e `FunctionTransformer(np.log)`, foi construído um **`ColumnTransformer` unificado** que transforma os dados brutos em **24 atributos prontos para modelagem**:

| Bloco do Pipeline | Atributos de Entrada | Transformações Aplicadas | Saída |
| :--- | :--- | :--- | :---: |
| `bedrooms`, `rooms_per_house`, `people_per_house` | Pares de colunas habitacionais/populacionais | `SimpleImputer(median)` → razão entre colunas (`FunctionTransformer`) → `StandardScaler` | 3 atributos de proporção |
| `log` | `total_bedrooms`, `total_rooms`, `population`, `households`, `median_income` | `SimpleImputer(median)` → `np.log` (tratamento de cauda longa) → `StandardScaler` | 5 atributos log-padronizados |
| `geo` | `latitude`, `longitude` | Transformador customizado `ClusterSimilarity` (`KMeans` + `rbf_kernel`, `n_clusters=10`, `gamma=1.0`) | 10 similaridades de cluster |
| `cat` | `ocean_proximity` | `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore")` | 5 colunas binárias |
| `remainder` | `housing_median_age` | `SimpleImputer(median)` → `StandardScaler` | 1 atributo padronizado |

### 4. Treinamento, Validação Cruzada e Aperfeiçoamento
Os modelos foram avaliados de forma incremental em pipelines completos (`preprocessing` + estimador):

| Modelo | Avaliação | Resultado Obtido | Diagnóstico |
| :--- | :--- | :--- | :--- |
| `LinearRegression` | Treino completo | **RMSE = `68.972,89`** | *Underfitting* (subajuste) |
| `DecisionTreeRegressor` | Treino completo | **MSE = `0,0`** | *Overfitting* severo |
| `DecisionTreeRegressor` | Validação Cruzada (`cv=10`) | **MSE médio = `4,43 × 10⁹`** *(RMSE equiv. ≈ `66.559`)* | Alta variância em dados não vistos |
| `RandomForestRegressor` | Validação Cruzada (`cv=10`) | **MSE médio = `2,21 × 10⁹`** *(RMSE equiv. ≈ `47.062`)* | Melhor desempenho entre os candidatos |

#### Otimização de Hiperparâmetros
- **`GridSearchCV`:** busca em duas grades sobre `preprocessing__geo__n_clusters` (`[5, 8, 10, 15]`) e `random_forest__max_features` (`[4, 6, 8, 10]`), totalizando **15 combinações × 5 folds (75 ajustes)**. Melhor configuração encontrada:
  - `preprocessing__geo__n_clusters = 15`
  - `random_forest__max_features = 6`
- **`RandomizedSearchCV`:** busca aleatória (`n_iter=10`, `cv=3`, `scoring="neg_root_mean_squared_error"`) com distribuições `randint` em `n_clusters ∈ [3, 50)` e `max_features ∈ [2, 20)`, com o melhor estimador salvo em `final_model`.

---

## Roadmap e Próximos Passos

O notebook encontra-se atualmente na etapa de **Análise dos Melhores Modelos e seus Erros**:

- [x] Enquadramento do problema, hipóteses e métrica (RMSE)
- [x] Coleta automatizada, inspeção exploratória e visualização geográfica
- [x] Divisão estratificada em treino e teste baseada em faixas de renda
- [x] Preparação de dados, engenharia de atributos e pipeline `ColumnTransformer` (24 features)
- [x] Treinamento e validação cruzada (`LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor`)
- [x] Ajuste fino de hiperparâmetros (`GridSearchCV` e `RandomizedSearchCV`)
- [ ] **Análise dos melhores modelos e seus erros (etapa atual):**
  - Inspeção da importância relativa de cada atributo (`feature_importances_`)
  - Diagnóstico de erros específicos e oportunidade de descartar atributos pouco úteis
- [ ] **Avaliação no conjunto de teste estratificado:** medição do RMSE final e cálculo do intervalo de confiança de 95%
- [ ] **Persistência e entrega:** serialização do pipeline treinado (ex.: `joblib`) para consumo na etapa de análise de investimentos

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