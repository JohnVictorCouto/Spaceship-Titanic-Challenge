# Spaceship Titanic Challenge

Pipeline de machine learning para prever quais passageiros foram transportados
na competição **Spaceship Titanic**. O projeto prepara os dados, compara modelos,
realiza validação cruzada e gera uma submissão pronta.

## Visão geral

O conjunto de treino contém 8.693 passageiros e o conjunto de teste contém 4.279.
O objetivo é prever a variável binária `Transported` a partir de atributos pessoais,
da viagem e das informações da cabine.

O pipeline combina:

- Gradient Boosted Trees e Random Forest do YDF;
- três configurações de CatBoost;
- validação estratificada em cinco partes;
- ajuste de limiar de classificação;
- geração automática da submissão.

## Dados

Os arquivos originais estão em `data/raw/`:

- `train.csv`: dados rotulados usados no treinamento e na validação;
- `test.csv`: dados sem o alvo usados para produzir a submissão.

Durante a preparação, o projeto:

- separa `PassengerId` em identificador de grupo e número do passageiro;
- separa `Cabin` em deck, número da cabine e lado;
- separa `Name` em nome e sobrenome;
- cria indicadores para valores ausentes;
- calcula características agregadas por grupo e sobrenome;
- converte categorias e valores nulos em um formato adequado aos modelos.

## Instalação

Recomenda-se Python 3.12 no Windows.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install catboost
```

O YDF é utilizado porque o TensorFlow Decision Forests não fornece uma instalação
pip diretamente compatível com Windows. YDF mantém os algoritmos de Gradient
Boosted Trees e Random Forest usados neste projeto.

## Execução

Execute todo o pipeline:

```powershell
python src\run_all.py
```

Ou execute as etapas separadamente:

```powershell
python src\explore.py
python src\cross_validate.py
python src\tune_model.py
python src\benchmark_catboost.py
python src\train_model.py
python src\make_submission.py
```

## Estrutura do projeto

```text
data/raw/       Dados de treino e teste
src/            Scripts de preparação, análise e treinamento
reports/        Métricas, tabelas e gráficos gerados
models/         Modelos YDF treinados
submissions/    Arquivo final enviado ao Kaggle
```

## Scripts

- `src/data.py`: carrega os dados e cria os atributos derivados;
- `src/explore.py`: gera resumos estatísticos e gráficos;
- `src/cross_validate.py`: avalia YDF com validação cruzada estratificada;
- `src/tune_model.py`: compara configurações de YDF e ajusta limiares;
- `src/benchmark_catboost.py`: avalia diferentes configurações de CatBoost;
- `src/train_model.py`: cria o modelo YDF e o relatório de validação;
- `src/make_submission.py`: monta o ensemble final e gera a submissão;
- `src/run_all.py`: executa todas as etapas em sequência.

## Resultado da validação

Os principais resultados registrados pelo projeto são:

| Modelo | Avaliação | Acurácia |
|---|---|---:|
| YDF GBT + Random Forest | Validação cruzada, limiar 0,470 | 81,17% |
| YDF GBT | Holdout 80/20 | 80,79% |
| CatBoost | Holdout separado | 81,60% |
| CatBoost | Validação cruzada, limiar 0,515 | 81,53% |

A acurácia exata pode variar após a alteração dos dados ou dos parâmetros.
Considere a validação cruzada como a estimativa principal de generalização.

## Ensemble final

A submissão combina as probabilidades dos modelos treinados:

- 40%: média entre YDF Gradient Boosted Trees e YDF Random Forest;
- 60%: média de três configurações de CatBoost.

O limiar final utilizado é **0,515**, identificado pelo benchmark CatBoost em
validação cruzada. O arquivo gerado contém `PassengerId` e `Transported`.

## Arquivos gerados

### Relatórios

- `reports/dataset_summary.csv`: resumo das variáveis;
- `reports/missing_values.csv`: valores ausentes por atributo;
- `reports/target_counts.csv`: distribuição da variável alvo;
- `reports/exploration.png`: gráficos exploratórios;
- `reports/cross_validation.json`: métricas e limiares da validação cruzada;
- `reports/catboost_benchmark.json`: resultados do benchmark CatBoost;
- `reports/tuning_results.json`: comparação das configurações YDF;
- `reports/metrics.json`: métricas do modelo YDF no holdout;
- `reports/feature_importance.csv`: importância das variáveis;
- `reports/validation_predictions.csv`: previsões da divisão de validação;
- `reports/test_probabilities.csv`: probabilidades calculadas para o teste;
- `reports/model_summary.txt`: descrição detalhada do modelo YDF.

### Modelos e submissão

- `models/spaceship_titanic_gbt/`: modelo YDF avaliado no holdout;
- `models/spaceship_titanic_gbt_full/`: modelo YDF treinado com todos os dados;
- `submissions/submission.csv`: submissão final.
