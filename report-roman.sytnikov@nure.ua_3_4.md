# Лабораторна робота 3.4. Навчання моделі машинного навчання (XGBoost)

**Студент:** Ситніков Р. С., група ТСМм-26-1  
**Email:** roman.sytnikov@nure.ua  
**Дисципліна:** Машинне навчання та штучний інтелект  
**Середовище виконання:** AWS Management Console, Amazon SageMaker AI, JupyterLab / Colab  

---

### Звіт з практичної роботи 3.4

#### Мета та гіпотеза дослідження
Навчитися виконувати поділ даних на три вибірки (`train`, `validate`, `test`) зі збереженням балансу класів, формувати CSV-файли без заголовків та індексів із цільовою змінною на першій позиції, завантажувати їх у Amazon S3 і навчати модель градієнтного бустингу XGBoost в Amazon SageMaker. [3_4-machinelearning.ipynb]

*Гіпотеза дослідження:* Стратифікований поділ датасету зі збереженням співвідношення класів у поєднанні з перенесенням стовпця `class` у першу позицію та вивантаженням CSV-даних через буфер у пам'яті (`io.StringIO`) в Amazon S3 забезпечить коректне зчитування даних контейнером SageMaker XGBoost (`1.0-1`) і навчання моделі бінарної класифікації без витоку даних із тестової вибірки.

#### Опис набору даних та хід експерименту
*Використаний набір даних:* Vertebral Column Dataset (310 спостережень, 6 біомеханічних ознак і цільовий стовпець `class`: `1` — Abnormal, `0` — Normal).

*Етапи роботи в блокноті (`3_4-machinelearning.ipynb`):*
1. **Імпорт даних і підготовка цільової змінної:** Завантажено архів `vertebral_column_data.zip`, зчитано `column_2C_weka.arff` у `pandas.DataFrame` та перекодовано мітки класів (`b'Abnormal': 1`, `b'Normal': 0`). [Крок 1]
2. **Перенесення цільового стовпця та стратифікований поділ:** Стовпець `class` переміщено на початок таблиці (`cols = cols[-1:] + cols[:-1]`). За допомогою `train_test_split(..., stratify=..., random_state=42)` дані спочатку поділено з `test_size=0.2`, а потім отриману вибірку `test_and_validate` поділено навпіл (`test_size=0.5`), що дало:
   - `train`: 248 записів (80%, із них `1` — 168, `0` — 80);
   - `test`: 31 запис (10%, із них `1` — 21, `0` — 10);
   - `validate`: 31 запис (10%, із них `1` — 21, `0` — 10). [Крок 2]
3. **Завантаження CSV у Amazon S3:** Через `io.StringIO()` та `dataframe.to_csv(csv_buffer, header=False, index=False)` сформовано CSV-потоки та завантажено у бакет `c231587a5823856l18663479t1w514092315501-labbucket-tfhgzmtmeaho` (префікс `lab3`) як `vertebral_train.csv` (`.../lab3/train/`), `vertebral_test.csv` (`.../lab3/test/`) та `vertebral_validate.csv` (`.../lab3/validate/`) (шлях AWS Management Console → Amazon S3 → Buckets → c231587a5823856l18663479t1w514092315501-labbucket-tfhgzmtmeaho → lab3/).
4. **Конфігурація та запуск навчання XGBoost:** Отримано URI контейнера `xgboost` версії `1.0-1` (`683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:1.0-1-cpu-py3`) через `sagemaker.image_uris.retrieve(...)`, задано гіперпараметри (`num_round: "42"`, `eval_metric: "auc"`, `objective: "binary:logistic"`), створено `sagemaker.estimator.Estimator` на інстансі `ml.m5.4xlarge` (`instance_count=1`, додатковий диск `30 GB`) із `output_path` у `s3://c231587a5823856l18663479t1w514092315501-labbucket-tfhgzmtmeaho/lab3/output/`, налаштовано канали `train` і `validation` (`ContentType: text/csv`, `FullyReplicated`) та запущено `xgb_model.fit(inputs=data_channels, logs=False)`. Задача тренування `sagemaker-xgboost-2026-11-24-11-01-22-568` виконувалася з `11:01 UTC` до `11:04 UTC` (`92` с білінгового часу навчання) і завершилася статусом `Completed`(шлях у AWS Management Console: Amazon SageMaker AI → Training & tuning jobs → Training jobs → sagemaker-xgboost-2026-11-24-11-01-22-568). [Крок 3].

*Ідентифікатори хмарних ресурсів AWS (ARN) та технічні параметри :*
- **Training job ARN:** `arn:aws:sagemaker:us-east-1:514092315501:training-job/sagemaker-xgboost-2026-11-24-11-01-22-568` 
- **IAM role ARN:** `arn:aws:iam::514092315501:role/c231587a5823856l18663479t1w5-SageMakerExecutionRole-9yt6l8s9ks4C`
- **Training image:** `683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:1.0-1-cpu-py3` (регіон `us-east-1`)

*Інформація про ML-конвеєр (Pipeline)*
- Навчання виконується на окремому тренувальному інстансі (`ml.m5.4xlarge`), який SageMaker автоматично підіймає під час виконання `xgb_model.fit(...)` (у наскрізному SageMaker Pipelines цей етап відповідає кроку `TrainingStep`). Інстанс завантажує дані з S3, запускає контейнер XGBoost і завершує роботу після тренування.
- Після завершення задачі тренування артефакт навченої моделі (`model.tar.gz`) записується в Amazon S3 за шляхом `s3://c231587a5823856l18663479t1w514092315501-labbucket-tfhgzmtmeaho/lab3/output/`.
- У межах цієї лабораторної роботи модель тренується і зберігається в S3, але ще не розгортається на endpoint і не завантажується для оцінки/інференсу. 

#### Висновки
Гіпотеза підтвердилася: стратифікований поділ на вибірки `train` (248 записів), `validate` (31 запис) і `test` (31 запис), розміщення мітки `class` першим стовпцем і вивантаження CSV-даних без заголовків та індексів у S3 дозволили успішно запустити та завершити задачу тренування моделі XGBoost (`1.0-1`) в Amazon SageMaker (`arn:aws:sagemaker:us-east-1:514092315501:training-job/sagemaker-xgboost-2026-11-24-11-01-22-568`) за 92 с зі статусом `Completed` та збереженням артефакту моделі в S3.

#### Самооцінка результатів роботи
**Отриманий рівень за критерієм Problem Solving:** **4**  
**Обґрунтування:** У ході роботи підготовлено дані у форматі, сумісному з контейнером SageMaker XGBoost, виконано вивантаження вибірок до Amazon S3 та успішно завершено хмарне тренування моделі на інстансі `ml.m5.4xlarge` зі збереженням результатів у S3, що відповідає 4-му рівню.