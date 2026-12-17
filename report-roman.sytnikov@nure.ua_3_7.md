# Лабораторна робота 3.7. Налаштування гіперпараметрів моделі (Hyperparameter Tuning)

**Студент:** Ситніков Р. С., група ТСМм-26-1  
**Email:** roman.sytnikov@nure.ua  
**Дисципліна:** Машинне навчання та штучний інтелект  
**Середовище виконання:** AWS Management Console, Amazon SageMaker AI, JupyterLab / Colab  

---


### Звіт з практичної роботи 3.7

#### Мета та гіпотеза дослідження
Оцінити вихідні метрики базової моделі XGBoost на тестовій вибірці (`31` запис), виконати автоматизований пошук гіперпараметрів через `HyperparameterTuner` у Amazon SageMaker (`sagemaker-xgboost-261124-1709`, цільова метрика `validation:error` з метою `Minimize`), прикріпитися до найкращого тренувального завдання та порівняти якість базової й налаштованої моделей на відкладеній тестовій вибірці. [`3_7-machinelearning.ipynb`, `3_7-machinelearning (1).ipynb`]

*Гіпотеза дослідження:* Запуск `HyperparameterTuner` із цільовою метрикою мінімізації `validation:error` (`error@.40`) змінить конфігурацію гіперпараметрів (`alpha`, `min_child_weight`, `subsample`, `eta`, `num_round`) і вплине на баланс помилок I/II роду на тестовій вибірці (`31` запис), при цьому спрощений діапазон/бюджет пошуку (`max_jobs=10`, `max_parallel_jobs=1`) може не гарантувати одночасного зростання всіх метрик (`AUC`, `Sensitivity`, `Accuracy`) порівняно з базовою моделлю.

#### Опис набору даних та хід експерименту
*Використаний набір даних:* Vertebral Column Dataset (310 спостережень, розбиті на `train` — 248, `validate` — 31 та `test` — 31 запис: `21` класу `1` та `10` класу `0`; бакет `c231587a5823862l18670825t1w436799740419-labbucket-88wiivn8fiax`, префікс `lab3`).

*Етапи роботи в блокнотах:*
1. **Базова модель і первинна оцінка:** Навчено `xgb_model` (`xgboost` `1.0-1`, `ml.m5.2xlarge`, `num_round="42"`, `eval_metric="auc"`, `objective="binary: logistic"`; у консолі зафіксовано запуски `sagemaker-xgboost-2026-11-24-17-36-18-723` — `94` с та `sagemaker-xgboost-2026-11-24-17-45-38-501` — `91` с, статус `Completed`), (шлях у AWS Management Console: Amazon SageMaker AI → Training & tuning → Training jobs → sagemaker-xgboost-2026-11-24-17-45-38-501) виконано пакетне прогнозування на `batch-in.csv` (у консолі зафіксовано завдання `sagemaker-xgboost-2026-11-24-17-38-40-626` та `sagemaker-xgboost-2026-11-24-17-48-05-553` на `ml.m5.2xlarge`, статус `Completed`) (шлях у AWS Management Console: Amazon SageMaker AI → Deployments & inference → Batch transform jobs → sagemaker-xgboost-2026-11-24-17-48-05-553) і розраховано метрики на `test` (`threshold = 0.5`): `TN=7, FP=3, FN=2, TP=19`; `Sensitivity = 90.48%`, `Specificity = 70.00%`, `Precision = 86.36%`, `NPV = 77.78%`, `FPR = 30.00%`, `FNR = 9.52%`, `FDR = 13.64%`, `Accuracy = 83.87%`, `Validation AUC = 0.8024` (`area = 0.80`). [Lab setup, Крок 1]
2. **Налаштування та запуск `HyperparameterTuner`:** Задано оцінювач `xgb` (`ml.m4.xlarge`, `eval_metric='error@.40'`, `objective='binary:logistic'`, `num_round=42`), діапазони `alpha=ContinuousParameter(0, 100)`, `min_child_weight=ContinuousParameter(1, 5)`, `subsample=ContinuousParameter(0.5, 1)`, `eta=ContinuousParameter(0.1, 0.3)`, `num_round=IntegerParameter(1, 50)`, `objective_metric_name='validation:error'`, `objective_type='Minimize'`, `max_jobs=10`, `max_parallel_jobs=1`, `early_stopping_type='Auto'`; завдання `sagemaker-xgboost-261124-1709` завершилося зі статусом `'Completed'` (9 завдань `Completed`, 1 `Stopped`; у консолі видно дочірні спроби `sagemaker-xgboost-261124-1709-007-03a78af6`..`-010-15cfe0e9` із `Tuning job source/parent = sagemaker-xgboost-261124-1709`) (шлях у AWS Management Console: Amazon SageMaker AI → Training & tuning jobs → Hyperparameter tuning jobs → sagemaker-xgboost-261124-1709 та Training & tuning jobs → Training jobs →  Hyperparameter tuning jobs → sagemaker-xgboost-261124-1709-010-15cfe0e9). [Крок 2]
3. **Аналіз результатів тюнінгу та оцінка `best_training_job()`:** Через `HyperparameterTuningJobAnalytics` переглянуто таблицю спроб, отримано `best_training_job()`, створено `best_algo_model`, виконано `Batch Transform` (`ml.m4.xlarge`) на `batch-in.csv` і обчислено метрики на `test` (`threshold = 0.5`): `TN=8, FP=2, FN=5, TP=16`; `Sensitivity = 76.19%`, `Specificity = 80.00%`, `Precision = 88.89%`, `NPV = 61.54%`, `FPR = 20.00%`, `FNR = 23.81%`, `FDR = 11.11%`, `Accuracy = 77.42%`, `Validation AUC = 0.7810` (`area = 0.78`). [Крок 3]

*Ідентифікатори хмарних ресурсів AWS (ARN) та ключові параметри запусків:*
- **Training job ARN:** `arn:aws:sagemaker:us-east-1:436799740419:training-job/sagemaker-xgboost-2026-11-24-17-45-38-501` (статус `Completed`, `91` с, інстанс `ml.m5.2xlarge`, гіперпараметри `eval_metric: auc`, `num_round: 42`, `objective: binary:logistic`, `silent: 1`, артефакт `s3://c231587a5823862l18670825t1w436799740419-labbucket-88wiivn8fiax/lab3/output/sagemaker-xgboost-2026-11-24-17-45-38-501/output/model.tar.gz`).
- **Batch transform job ARN:** `arn:aws:sagemaker:us-east-1:436799740419:transform-job/sagemaker-xgboost-2026-11-24-17-48-05-553` (статус `Completed`, модель `sagemaker-xgboost-2026-11-24-17-48-05-175`, інстанс `ml.m5.2xlarge`, `MultiRecord`, вхід `s3://c231587a5823862l18670825t1w436799740419-labbucket-88wiivn8fiax/lab3/batch-in/batch-in.csv`, вихід `s3://c231587a5823862l18670825t1w436799740419-labbucket-88wiivn8fiax/lab3/batch-out/`).
- **Приклад дочірнього Training job ARN у межах тюнінгу `sagemaker-xgboost-261124-1709`:** `arn:aws:sagemaker:us-east-1:436799740419:training-job/sagemaker-xgboost-261124-1709-010-15cfe0e9` (створено `Nov 24, 2026 17:22 UTC`, `39` с, `Completed`, інстанс `ml.m4.xlarge`, `_tuning_objective_metric: validation:error`, `eval_metric: error@.40`, `alpha: 0.0`, `eta: 0.177208641584285`, `min_child_weight: 3.0730831177273648`, `num_round: 1`, `subsample: 0.8288263121564743`).
- **IAM role ARN:** `arn:aws:iam::436799740419:role/c231587a5823862l18670825t1w4-SageMakerExecutionRole-4NWITgP1cYBr`

*Інформація про ML-конвеєр (Pipeline) та збереження моделей:*
- Кожне завдання тренування в межах `HyperparameterTuningJob` (`sagemaker-xgboost-261124-1709`) запускається SageMaker на тимчасовому інстансі та зберігає власний артефакт `model.tar.gz` у бакеті S3 (`s3://c231587a5823862l18670825t1w436799740419-labbucket-88wiivn8fiax/lab3/output`), а метрики спроб фіксуються SageMaker Training / JobAnalytics.
- Після завершення тюнінгу через `HyperparameterTuner.attach(...)` і `best_training_job()` створюється модель `best_algo_model` на основі артефакту найкращого завдання в S3, після чого під час `xgb_transformer.transform(...)` SageMaker підіймає інстанс `ml.m4.xlarge`, завантажує модель із S3, виконує пакетні передбачення на `batch-in.csv` і записує результат у `.../lab3/batch-out/batch-in.csv.out`.
- У цих блокнотах тюнінг, вибір `best_training_job()` і пакетна оцінка викликаються послідовно через Python SDK. 

#### Висновки
Гіпотеза підтвердилася: після тюнінгу за `validation:error` (`max_jobs=10`, `max_parallel_jobs=1`, `sagemaker-xgboost-261124-1709`) найкраща модель на тестовій вибірці (`31` запис) показала вищу специфічність (`80.00%` проти `70.00%`) і точність позитивних передбачень `Precision` (`88.89%` проти `86.36%`), але знизила `Sensitivity` (`76.19%` проти `90.48%`), `Accuracy` (`77.42%` проти `83.87%`) і `AUC` (`0.7810` проти `0.8024`), збільшивши кількість пропущених позитивних випадків `FN` з `2` до `5`. Це показує, що обмежений бюджет пошуку та цільова метрика `validation:error` при фіксованому порозі `0.5` не гарантують кращої повноти виявлення патологій без додаткового підбору порогу або розширення пошуку.

#### Самооцінка результатів роботи
**Отриманий рівень за критерієм Problem Solving:** **4**  
**Обґрунтування:** Налаштовано та виконано завдання оптимізації гіперпараметрів XGBoost у SageMaker (`sagemaker-xgboost-261124-1709`), здійснено пакетний інференс найкращої моделі та проведено порівняльний аналіз її показників із базовою моделлю, що відповідає 4-му рівню.