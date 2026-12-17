# Лабораторна робота 3.6. Генерація та аналіз метрик ефективності моделі (Model Evaluation & Metrics)

**Студент:** Ситніков Р. С., група ТСМм-26-1  
**Email:** roman.sytnikov@nure.ua  
**Дисципліна:** Машинне навчання та штучний інтелект  
**Середовище виконання:** AWS Management Console, Amazon SageMaker AI, JupyterLab / Colab  

---


### Звіт з практичної роботи 3.6

#### Мета та гіпотеза дослідження
Виконати пакетний інференс (Batch Transform) навченої моделі XGBoost на тестовій вибірці (`31` запис), побудувати матрицю плутанини (Confusion Matrix), розрахувати метрики класифікації та ROC-AUC і дослідити вплив порогу бінаризації ймовірностей (τ) та типу прогнозів (`target_predicted` проти `target_predicted_binary`) на результати оцінки. [`3_6-machinelearning.ipynb`, `3_6-machinelearning (Challenge task Step 3_0_25).ipynb`, `3_6-machinelearning (Challenge task Step 3_0_75).ipynb`, `3_6-machinelearning (Challenge task Step 4_ROC).ipynb`]

*Гіпотеза дослідження:* Підвищення порогу бінаризації ймовірностей (τ = 0.75) зробить класифікацію консервативнішою щодо класу `1` (Abnormal), збільшивши частку пропущених патологій (`FN` / `FNR`) і знизивши чутливість (`Sensitivity`/`TPR`) та точність (`Accuracy`), тоді як нижчі пороги (τ = 0.25–0.30) зберігатимуть вищу повноту виявлення патологій, а оцінка ROC-AUC на неперервних імовірностях (`target_predicted`) дасть інформативнішу криву, ніж на бінаризованих мітках (`target_predicted_binary`).

#### Опис набору даних та хід експерименту
*Використаний набір даних:* Vertebral Column Dataset (310 спостережень; тестова вибірка `test` — 31 запис: `21` класу `1` — Abnormal і `10` класу `0` — Normal; вхідні ознаки для пакетного прогнозування передано у `batch-in.csv` без першого цільового стовпця).

*Етапи роботи в блокнотах:*
1. **Підготовка даних, навчання XGBoost та Batch Transform:** Виконано розбиття на `train` (248), `validate` (31) і `test` (31), завантажено файли у бакет `c231587a5823860l18665996t1w131616835528-labbucket-4ymlmnsndzjd` (префікс `lab3`), навчено модель XGBoost (`1.0-1`, `ml.m4.xlarge`, задача `sagemaker-xgboost-2026-11-24-12-52-27-361`, створена `Nov 24, 2026 12:52 UTC`, тривалість `119` с, статус `Completed`, гіперпараметри `num_round: "42"`, `eval_metric: "auc"`, `objective: "binary:logistic"`) (шлях у AWS Management Console: Amazon SageMaker AI → Training & tuning jobs → Training jobs → sagemaker-xgboost-2026-11-24-12-52-27-361) та виконано пакетне прогнозування через `xgb_model.transformer(...)` (`ml.m4.xlarge`, задача `sagemaker-xgboost-2026-11-24-12-55-34-671`, створена `Nov 24, 2026 12:55 UTC`, орієнтовна тривалість трансформації — `2` хв, модель `sagemaker-xgboost-2026-11-24-12-55-34-252`, `MultiRecord`, статус `Completed`) (шлях у AWS Management Console: Amazon SageMaker AI → Deployments & inference → Batch transform jobs → sagemaker-xgboost-2026-11-24-12-55-34-671) із читанням результату з `s3://c231587a5823860l18665996t1w131616835528-labbucket-4ymlmnsndzjd/lab3/batch-out/batch-in.csv.out`. [Lab setup]
2. **Бінаризація прогнозів та матриця плутанини:** Перетворено ймовірності `target_predicted['class']` на бінарні мітки через `binary_convert(x)` при різних порогах (`0.3`, `0.25`, `0.75`) та побудовано `confusion_matrix` і теплову карту `sns.heatmap`. [Кроки 1–2]
3. **Розрахунок метрик і порівняння порогів:** Обчислено `Sensitivity` (`TPR`), `Specificity` (`TNR`), `Precision`, `NPV`, `FPR`, `FNR`, `FDR` та `Accuracy` для кожного порогу:
   - при `threshold = 0.3` (`3_6-machinelearning.ipynb`): `TN=7, FP=3, FN=2, TP=19`; `Sensitivity = 90.48%`, `Specificity = 70.00%`, `Precision = 86.36%`, `NPV = 77.78%`, `FPR = 30.00%`, `FNR = 9.52%`, `FDR = 13.64%`, `Accuracy = 83.87%`;
   - при `threshold = 0.25` (`Challenge task Step 3_0_25`): `TN=6, FP=4, FN=2, TP=19`; `Sensitivity = 90.48%`, `Specificity = 60.00%`, `Precision = 82.61%`, `NPV = 75.00%`, `FPR = 40.00%`, `FNR = 9.52%`, `FDR = 17.39%`, `Accuracy = 80.65%`;
   - при `threshold = 0.75` (`Challenge task Step 3_0_75`): `TN=7, FP=3, FN=5, TP=16`; `Sensitivity = 76.19%`, `Specificity = 70.00%`, `Precision = 84.21%`, `NPV = 58.33%`, `FPR = 30.00%`, `FNR = 23.81%`, `FDR = 15.79%`, `Accuracy = 74.19%`. [Крок 3]
4. **Аналіз ROC та AUC:** Для неперервних імовірностей `target_predicted` отримано `roc_auc_score` = `0.8905` (`AUC ≈ 0.89` на графіку ROC), тоді як для бінарних передбачень `target_predicted_binary` у завданні `Step 4_ROC` крива ROC побудована за бінарними точками з `AUC = 0.62`. [Крок 4]

*Ідентифікатори хмарних ресурсів AWS (ARN) та ключові параметри запусків:*
- **Training job ARN:** `arn:aws:sagemaker:us-east-1:131616835528:training-job/sagemaker-xgboost-2026-11-24-12-52-27-361` (статус `Completed`, `119` с, інстанс `ml.m4.xlarge`, артефакт `s3://c231587a5823860l18665996t1w131616835528-labbucket-4ymlmnsndzjd/lab3/output/sagemaker-xgboost-2026-11-24-12-52-27-361/output/model.tar.gz`).
- **IAM role ARN:** `arn:aws:iam::131616835528:role/c231587a5823860l18665996t1w1-SageMakerExecutionRole-BDnZ4gdoA72c`
- **Batch transform job ARN:** `arn:aws:sagemaker:us-east-1:131616835528:transform-job/sagemaker-xgboost-2026-11-24-12-55-34-671` (модель `sagemaker-xgboost-2026-11-24-12-55-34-252`, інстанс `ml.m4.xlarge`, `MultiRecord`, вхід `s3://c231587a5823860l18665996t1w131616835528-labbucket-4ymlmnsndzjd/lab3/batch-in/batch-in.csv`, вихід `s3://c231587a5823860l18665996t1w131616835528-labbucket-4ymlmnsndzjd/lab3/batch-out/`, статус `Completed`).

*Інформація про ML-конвеєр (Pipeline), тренування, завантаження та збереження моделі:*
- Модель XGBoost (`1.0-1`, образ `683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:1.0-1-cpu-py3`) тренується в задачі SageMaker Training Job на інстансі `ml.m4.xlarge` (`sagemaker-xgboost-2026-11-24-12-52-27-361`) і зберігає артефакт `model.tar.gz` у бакеті S3 (`s3://c231587a5823860l18665996t1w131616835528-labbucket-4ymlmnsndzjd/lab3/output/sagemaker-xgboost-2026-11-24-12-52-27-361/output/model.tar.gz`).
- Під час виклику `xgb_transformer.transform(...)` SageMaker створює модель (`sagemaker-xgboost-2026-11-24-12-55-34-252`) на основі артефакту `model.tar.gz` з S3 та завантажує її на інстанс пакетної трансформації (`ml.m4.xlarge`, задача `sagemaker-xgboost-2026-11-24-12-55-34-671`), який зчитує вхідні дані з `.../lab3/batch-in/batch-in.csv` і записує ймовірнісні прогнози у `.../lab3/batch-out/batch-in.csv.out`.
- У цих блокнотах оцінка і пакетний інференс виконуються інтерактивно через SDK SageMaker/boto3. У повноцінному автоматизованому конвеєрі SageMaker Pipelines подібний крок оцінки оформлюється як `EvaluationStep` із вивантаженням звіту метрик в S3 (наприклад, для подальшої логіки реєстрації моделі в Model Registry).

#### Висновки
Гіпотеза підтвердилася: зміна порогу бінаризації суттєво впливає на практичні метрики класифікації на тестовій вибірці (`31` запис). Зокрема, при збільшенні порогу до `0.75` чутливість (`Sensitivity`) падає з `90.48%` (при `0.25` та `0.3`) до `76.19%`, а частка пропущених патологій (`FNR`) зростає з `9.52%` до `23.81%` (`FN` збільшується з `2` до `5`), що в медичній діагностиці є небажаним. Водночас ймовірнісна оцінка `target_predicted` забезпечує `AUC = 0.8905` (`0.89`), тоді як перехід до бінарних прогнозів `target_predicted_binary` у `Step 4_ROC` звужує ROC-криву до `AUC = 0.62`, що підтверджує вищу інформативність неперервних імовірностей для побудови ROC-кривої.

#### Самооцінка результатів роботи
**Отриманий рівень за критерієм Problem Solving:** **4**  
**Обґрунтування:** Проведено кількісний аналіз результатів пакетного інференсу моделі XGBoost на тестовій вибірці Vertebral Column, зіставлено метрики для різних порогів бінаризації та проаналізовано поведінку ROC-AUC для ймовірнісних і бінарних прогнозів, що відповідає 4-му рівню.