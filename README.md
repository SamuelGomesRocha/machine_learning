# Machine Learning — Estudos e Projetos Práticos

![Status](https://img.shields.io/badge/status-em%20andamento-yellow)
![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![Keras & TensorFlow](https://img.shields.io/badge/Keras%20%7C%20TensorFlow-DL-red)

Repositório de estudos práticos, anotações e implementações de projetos de *Machine Learning* e *Deep Learning* desenvolvidos a partir do livro **Mãos à Obra: Aprendizado de Máquina com Scikit-Learn, Keras & TensorFlow (3ª edição)**.

---

## Projetos

| Diretório | Projeto | Abordagem e Técnicas | Status |
| :--- | :--- | :--- | :---: |
| [`Análise Habitacional/`](./An%C3%A1lise%20Habitacional/README.md) | Predição de Preços Imobiliários na Califórnia | Regressão Supervisionada, Pipelines (`ColumnTransformer`), `RandomForestRegressor`, `GridSearchCV` e `RandomizedSearchCV` | 🚧 Em andamento *(análise de erros e teste final)* |
| *Próximos projetos...* | *Classificação, Treinamento de Modelos, Redes Neurais, etc.* | — | 📌 Planejado |

---

## Estrutura do Repositório

```text
machine_learning/
├── README.md
└── Análise Habitacional/
    ├── README.md
    ├── Machine Learning - Analise Habitacional.ipynb
    └── Bases de Dados/
        └── housing.csv
```

Cada diretório de projeto reúne seu próprio `README.md` (enquadramento do problema, hipóteses, pipeline, métricas e resultados), o notebook de desenvolvimento e os arquivos auxiliares necessários.

---

## Stack Principal

- **Linguagem:** Python 3
- **Análise e Visualização:** `pandas`, `numpy`, `matplotlib`
- **Modelagem e Estatística:** `scikit-learn`, `scipy` *(e `keras` / `tensorflow` nos módulos de Deep Learning)*
- **Ambiente:** Jupyter Notebook / Google Colab

---

## Referência Bibliográfica

GÉRON, Aurélien. **Mãos à obra: aprendizado de máquina com Scikit-Learn, Keras & TensorFlow**: conceitos, ferramentas e técnicas para a construção de sistemas inteligentes. 3. ed. Rio de Janeiro: Alta Books, 2025.