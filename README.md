# Machine Learning — Estudos e Projetos Práticos

![Status](https://img.shields.io/badge/status-em%20desenvolvimento-yellow)
![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![Keras & TensorFlow](https://img.shields.io/badge/Keras%20%7C%20TensorFlow-DL-red)

Repositório de estudos práticos, anotações e implementações de projetos de *Machine Learning* e *Deep Learning*. Combina projetos guiados pelo livro **Mãos à Obra: Aprendizado de Máquina com Scikit-Learn, Keras & TensorFlow (3ª edição)** com aplicações independentes em bases reais (como datasets do Kaggle e OpenML).

---

## Projetos

### Regressão

| Projeto | Base / Origem | Abordagem e Destaques | Status |
| :--- | :--- | :--- | :---: |
| [**Análise Habitacional**](./Regress%C3%A3o/An%C3%A1lise%20Habitacional/README.md) | California Housing *(Livro — Cap. 2)* | Pipeline completo (`ColumnTransformer`, `ClusterSimilarity`), `RandomForestRegressor`, `GridSearchCV` e `RandomizedSearchCV` — **RMSE final: `41.445,53`** *(IC 95%: `[39.293,56 ; 43.491,16]`)* | ✅ Concluído |
| [**Análise Veicular**](./Regress%C3%A3o/An%C3%A1lise%20Veicular/Machine%20Learning%20-%20An%C3%A1lise%20Veicular.ipynb) | Vehicle Dataset from CarDekho *(Kaggle)* | Predição de preço de venda (`selling_price`), deduplicação (`6.926` registros), divisão estratificada por ano, correlações e imputação (`SimpleImputer`) | 🚧 Em andamento *(preparação de dados)* |

### Classificação

| Projeto | Base / Origem | Abordagem e Destaques | Status |
| :--- | :--- | :--- | :---: |
| [**Classificação com MNIST**](./Classifica%C3%A7%C3%A3o/Machine%20Learning%20-%20Classifica%C3%A7%C3%A3o%20com%20MNIST.ipynb) | MNIST 784 *(OpenML / Livro — Cap. 3)* | Classificação binária (`SGDClassifier` F1 `0,747` vs. `RandomForestClassifier` F1 `0,936`), curva *Precision-Recall*, multiclasse (`SVC`, `OneVsRestClassifier`, `SGDClassifier`) e análise de erros | 🚧 Em andamento *(análise de erros)* |

> *Próximos módulos planejados: Treinamento de Modelos, SVMs, Árvores de Decisão, Ensembles, Redução de Dimensionalidade e Redes Neurais.*

---

## Estrutura do Repositório

```text
machine_learning/
├── README.md
├── Classificação/
│   └── Machine Learning - Classificação com MNIST.ipynb
└── Regressão/
    ├── Análise Habitacional/
    │   ├── README.md
    │   ├── Machine Learning - Analise Habitacional.ipynb
    │   └── Bases de Dados/
    │       └── housing.csv
    └── Análise Veicular/
        ├── Machine Learning - Análise Veicular.ipynb
        └── Base de Dados/
            └── Car details v3.csv  (+ arquivos auxiliares da base CarDekho)
```

Os projetos são organizados por **tipo de tarefa** (`Regressão/`, `Classificação/`, etc.). Projetos concluídos contam com um `README.md` próprio detalhando enquadramento do problema, hipóteses, pipeline, métricas e resultados.

---

## Stack e Como Executar

- **Linguagem:** Python 3
- **Manipulação e Visualização:** `pandas`, `numpy`, `matplotlib`
- **Modelagem e Estatística:** `scikit-learn`, `scipy` *(e `keras` / `tensorflow` nos módulos de Deep Learning)*
- **Acesso a Datasets:** `kagglehub`, `sklearn.datasets` (OpenML)
- **Ambiente:** Jupyter Notebook / Google Colab

Para instalar as dependências principais localmente:

```bash
pip install pandas numpy matplotlib scikit-learn scipy kagglehub jupyter
```

---

## Referências

- **Livro base:** GÉRON, Aurélien. **Mãos à obra: aprendizado de máquina com Scikit-Learn, Keras & TensorFlow**: conceitos, ferramentas e técnicas para a construção de sistemas inteligentes. 3. ed. Rio de Janeiro: Alta Books, 2025.
- **Bases externas:** [OpenML (`mnist_784`)](https://www.openml.org/) e [Kaggle — Vehicle Dataset from CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho).