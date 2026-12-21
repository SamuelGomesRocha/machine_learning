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
| `ocean_proximity` | `object` | 20.640 | Categoria de proximidade com o oceano (`<1H OCEAN`: 9.136; `INLAND`: 6.551; `NEAR OCEAN`: 2.658; `NEAR BAY`: 2.290; `ISLAND`: 5) |

---

## Etapas Concluídas e Principais Achados

### 1. Obtenção e Inspeção Inicial
- Implementação da função `carrega_dados_do_dataset()` para download e extração automática de `housing.tgz` em `datasets/housing/housing.csv` (além da cópia já disponível em `Bases de Dados/housing.csv`).
- Inspeção de estrutura, estatísticas descritivas (`info()`, `describe()`, `value_counts()`) e histogramas de distribuição.

### 2. Criação do Conjunto de Teste (80% Treino / 20% Teste)
Comparação prática de três estratégias sobre as `20.640` instâncias (`16.512` treino / `4.128` teste):
1. **Amostragem aleatória simples** com permutação via `numpy`.
2. **Particionamento determinístico por hash (`crc32`)** usando índice da linha e identificador geográfico composto (`longitude * 1000 + latitude`).
3. **Amostragem estratificada por renda (adotada):** discretização de `median_income` em 5 faixas (`incoming_cat` com `pd.cut` nos limites `[0, 1.5, 3.0, 4.5, 6.0, ∞]`) e divisão via `StratifiedShuffleSplit` (`test_size=0.2`, `random_state=42`), removendo `incoming_cat` após o particionamento.

### 3. Visualização Geográfica e Correlações
- **Dispersão espacial (`longitude` × `latitude`):** identificação de áreas de alta densidade (`alpha=0.2`) e sobreposição de população (tamanho dos marcadores) com preço médio dos imóveis (mapa de cores `jet`).
- **Correlação de Pearson (`r`) com `median_house_value`:**
  - `median_income`: **`+0,688`** (atributo mais promissor, validado via `scatter_matrix` e dispersão dedicada)
  - `total_rooms`: `+0,137`
  - `housing_median_age`: `+0,102`
  - `households`: `+0,071`
  - `total_bedrooms`: `+0,055`
  - `population`: `-0,020`
  - `longitude`: `-0,051`
  - `latitude`: `-0,140`

---

## Roadmap e Próximos Passos

O notebook encontra-se na abertura da etapa de **Preparação dos Dados**:

- [x] Enquadramento do problema, hipóteses e definição da métrica (RMSE)
- [x] Coleta automatizada e inspeção exploratória inicial
- [x] Divisão estratificada em conjuntos de treino e teste
- [x] Análise geográfica e estudo de correlações
- [ ] **Preparação dos dados (etapa atual):**
  - Imputação dos 207 valores ausentes em `total_bedrooms`
  - Codificação da variável categórica `ocean_proximity`
  - Engenharia de atributos (razões entre cômodos, quartos, domicílios e população)
  - Escalonamento numérico e encadeamento em `Pipeline` / `ColumnTransformer` do `scikit-learn`
- [ ] **Treinamento e seleção de modelos:** comparação de algoritmos de regressão por validação cruzada (RMSE)
- [ ] **Ajuste fino (*fine-tuning*):** busca de hiperparâmetros e avaliação final no conjunto de teste estratificado

---

## Como Executar

1. Instale as dependências:
   ```bash
   pip install pandas numpy matplotlib scikit-learn jupyter
   ```
2. Abra [`Machine Learning - Analise Habitacional.ipynb`](./Machine%20Learning%20-%20Analise%20Habitacional.ipynb) no Jupyter Notebook, VS Code ou Google Colab.
3. Execute as células em sequência.

> **Nota sobre os dados:** a célula de carregamento baixa automaticamente o arquivo para `datasets/housing/housing.csv`. Caso prefira trabalhar totalmente offline, basta apontar `pd.read_csv()` para `Bases de Dados/housing.csv`.

---

## Referência Bibliográfica

GÉRON, Aurélien. **Mãos à obra: aprendizado de máquina com Scikit-Learn, Keras & TensorFlow**: conceitos, ferramentas e técnicas para a construção de sistemas inteligentes. 3. ed. Rio de Janeiro: Alta Books, 2025. p. 28-77.