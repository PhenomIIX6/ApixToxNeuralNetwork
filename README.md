# ApixToxNeuralNetwork

Нейросетевое приложения для анализа токсичных веществ агрохимикатов в отношении медоносных пчёл на основе структурных формул SMILES

---

## Обучение модели

```bash
jupyter nbconvert --to notebook --execute --inplace ./train/src/train_model.ipynb
```

## Запуск приложения

```bash
docker-compose build && docker-compose up
```