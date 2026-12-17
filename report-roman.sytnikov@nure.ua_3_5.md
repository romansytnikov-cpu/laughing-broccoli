# Лабораторна робота 3.5. Конвеєр машинного навчання у SageMaker (Real-time Endpoint та Batch Transform)

**Студент:** Ситніков Р. С., група ТСМм-26-1  
**Email:** roman.sytnikov@nure.ua  
**Дисципліна:** Машинне навчання та штучний інтелект  
**Середовище виконання:** AWS Management Console, Amazon SageMaker AI, JupyterLab / Colab  

---


### Звіт з практичної роботи 3.5

#### Мета та гіпотеза дослідження
Опанувати розгортання навченої моделі XGBoost у вигляді endpoint реального часу для одиночних прогнозів, коректне видалення endpoint та endpoint configuration після тестування, а також виконання пакетного прогнозування (`Batch Transform`) на тестовому наборі даних у Amazon SageMaker. [`3_5-machinelearning (1).ipynb`, `3_5-machinelearning (2).ipynb`]

*Гіпотеза дослідження:* Використання `Batch Transform` для оцінки тестової вибірки є зручнішим і економічно вигіднішим за постійно утримуваний endpoint реального часу під час експериментів, оскільки SageMaker автоматично підіймає інстанс на час трансформації, завантажує туди модель із S3, записує результати в S3 та звільняє обчислювальний ресурс після завершення задачі.

#### Опис набору даних та хід експерименту
*Використаний набір даних:* Vertebral Column Dataset (310 спостережень, поділених на `train` — 248, `validate` — 31 та `test` — 31 запис із 7 стовпцями: цільова змінна `class` та 6 біомеханічних ознак).

*Етапи роботи в блокнотах:*
1. **Підготовка даних і навчання XGBoost:** Завантажено та підготовлено вибірки у бакеті `c231587a5823858l18664436t1w879659410247-labbucket-rgwpnws3wjay` (префікс `lab3`) і навчено модель `xgb_model` (`xgboost` `1.0-1`, інстанс `ml.m4.xlarge`; у консолі зафіксовано серію запусків, зокрема тренування `sagemaker-xgboost-2026-11-24-11-34-22-651` — `115` с та `sagemaker-xgboost-2026-11-24-12-12-50-185` — `2` хв); (шлях у AWS Management Console: Amazon SageMaker AI → Training & tuning jobs → Training jobs → sagemaker-xgboost-2026-11-24-11-34-22-651). [Lab setup]
2. **Розгортання endpoint та одиночний прогноз:** Викликано `xgb_model.deploy(initial_instance_count=1, serializer=sagemaker.serializers.CSVSerializer(), instance_type='ml.m4.xlarge')` (`sagemaker-xgboost-2026-11-24-11-37-09-314`), (шлях у AWS Management Console: Amazon SageMaker AI → Inference → Endpoints → sagemaker-xgboost-2026-11-24-11-37-09-314) підготовлено перший рядок тестових ознак без `class` через `io.StringIO()` (`header=False, index=False`) та отримано прогноз `xgb_predictor.predict(test_row)` у вигляді ймовірності (`b'0.9966071844100952'`). [Кроки 1–2]
3. **Видалення endpoint:** Для уникнення зайвих витрат виконано `xgb_predictor.delete_endpoint(delete_endpoint_config=True)`, видаливши як endpoint, так і його конфігурацію; (шлях у AWS Management Console: Amazon SageMaker AI → Inference → Endpoints та Endpoint configurations). [Крок 3]
4. **Пакетне прогнозування (Batch Transform):** Сформовано `batch_X = test.iloc[:, 1:]`, завантажено у `.../lab3/batch-in/batch-in.csv`, створено `xgb_transformer = xgb_model.transformer(instance_count=1, instance_type='ml.m4.xlarge', strategy='MultiRecord', assemble_with='Line', output_path=batch_output)` та запущено пакетне перетворення (у консолі зафіксовано завдання `sagemaker-xgboost-2026-11-24-11-46-50-961` та завдання `sagemaker-xgboost-2026-11-24-12-20-32-339`, створене `Nov 24, 2026 12:20 UTC`, статус `Completed`, модель `sagemaker-xgboost-2026-11-24-12-20-31-950`, інстанс `ml.m4.xlarge`, вихідний шлях `.../lab3/batch-out/`) (шлях у AWS Management Console: Amazon SageMaker AI → Deployments & inference → Batch transform jobs → sagemaker-xgboost-2026-11-24-12-20-32-339 та sagemaker-xgboost-2026-11-24-11-46-50-961), зчитано результати з `.../lab3/batch-out/batch-in.csv.out` і перевірено бінаризацію ймовірностей (`binary_convert`). [Крок 4]

*Ідентифікатори хмарних ресурсів AWS (ARN) та ключові параметри запусків:*
- **Batch transform job ARN:** `arn:aws:sagemaker:us-east-1:879659410247:transform-job/sagemaker-xgboost-2026-11-24-12-20-32-339` (модель `sagemaker-xgboost-2026-11-24-12-20-31-950`, інстанс `ml.m4.xlarge`, `MultiRecord`, вхід `s3://c231587a5823858l18664436t1w879659410247-labbucket-rgwpnws3wjay/lab3/batch-in/batch-in.csv`, вихід `s3://c231587a5823858l18664436t1w879659410247-labbucket-rgwpnws3wjay/lab3/batch-out/`, статус `Completed`).
- **Training job ARN:** `arn:aws:sagemaker:us-east-1:879659410247:training-job/sagemaker-xgboost-2026-11-24-11-34-22-651` (статус `Completed`, `115` с, інстанс `ml.m4.xlarge`, гіперпараметри `num_round: "42"`, `eval_metric: "auc"`, `objective: "binary:logistic"`).
- **IAM role ARN:** `arn:aws:iam::879659410247:role/c231587a5823858l18664436t1w8-SageMakerExecutionRole-NL1sW2wVfEXJ` (у пізнішому прогоні використано артефакт моделі `s3://c231587a5823858l18664436t1w879659410247-labbucket-rgwpnws3wjay/lab3/output/sagemaker-xgboost-2026-11-24-12-12-50-185/output/model.tar.gz`).

*Інформація про ML-конвеєр (Pipeline)*
- Модель тренується у задачі SageMaker Training Job на інстансі `ml.m4.xlarge` (`xgb_model.fit(...)`), а артефакт моделі (`model.tar.gz`) зберігається в S3 за шляхом `s3://c231587a5823858l18664436t1w879659410247-labbucket-rgwpnws3wjay/lab3/output/`.
- Модель завантажується:**
  1) **Endpoint реального часу (`xgb_model.deploy(...)`):** SageMaker створює модель на основі артефакту з S3, підіймає інстанс `ml.m4.xlarge` і завантажує модель у контейнер для обслуговування запитів `xgb_predictor.predict(...)` із низькою затримкою.
  2) **Пакетний трансформер (`xgb_transformer.transform(...)`):** SageMaker створює модель із артефакту `model.tar.gz` у S3, підіймає інстанс трансформації `ml.m4.xlarge`, завантажує туди модель, опрацьовує файл `batch-in.csv`, записує ймовірнісні прогнози у `batch-out/batch-in.csv.out` і завершує роботу інстансу.
- У цих блокнотах розгортання, видалення endpoint та пакетна трансформація викликаються інтерактивно через SageMaker Python SDK.

#### Висновки
Гіпотеза підтвердилася: пакетне прогнозування через `Batch Transform` (зокрема задача `arn:aws:sagemaker:us-east-1:879659410247:transform-job/sagemaker-xgboost-2026-11-24-12-20-32-339`, статус `Completed`) дозволило отримати ймовірності для всього тестового набору (`31` запис) зі збереженням результатів у S3 та автоматичним звільненням інстансу після завершення задачі, тоді як endpoint реального часу зручний для оперативних запитів, але потребує явного видалення після перевірки, щоб не витрачати ресурси.

#### Самооцінка результатів роботи
**Отриманий рівень за критерієм Problem Solving:** **4**  
**Обґрунтування:** Практично реалізовано розгортання моделі XGBoost для онлайнового прогнозування, виконано очищення endpoint та конфігурації і проведено пакетну трансформацію тестових даних через Amazon S3, що відповідає 4-му рівню.