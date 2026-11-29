# v13 — Усиление решения под Private LB и новые ортогональные парадигмы (ветка `exp/rodion-v13`)

## Резюме результатов (A/B против `main` v12 `d2ce658`)

| Бенчмарк | v12 (`main`) | v13 (`exp/rodion-v13`) | Дельта / статус |
|---|---|---|---|
| **Unit-тесты (`tools.test_final`)** | 80/80 PASS | **92/92 PASS** (`45.3s`, включая finite-difference gradcheck) | +12 тестов, 0 падений |
| **OpenML Clean (60 реальных датасетов, 12 типов)** | 55/60 (`GATE=BLOCKED`, raw_mean 57.79) | **60/60 (`GATE=PASS`)**, **Composite 58.66/100** | **+5 PASS (12/12 типов 5/5)**, **mean Δ = +1.80%** |
| **OpenML Smart Chaos Corrupt (12 датасетов)** | 11/12 (`GATE=BLOCKED`, raw_mean 61.07) | **12/12 (`GATE=PASS`)**, **Composite 64.08/100** | **+3.01 Composite**, **mean Δ = +3.75%** |
| **Private Stress (`tools.stress_private`, 11 сценариев)** | 11/11 PASS | **11/11 PASS**, **Composite 79.47/100**, Worst 39.91 | `fraud PR-AUC 0.5476` (`mnca` 54%), `multiclass LL 0.3822` |
| **3-mode Real-DB Poison Audit (`hack_final_task2`)** | 0 / 526 | **0 / 526** (`sensors`, `events`, `combined`) | **0 утечек будущего** |
| **Offline A/B `hack_final_task1` (322k, PR-AUC)** | `0.15442` (v12) / `0.15483` (GBDT-only) | **`0.15544` (BLEND)** / **`0.15522` (RANK)** | **+0.00102 vs v12** (`mnca = 0.15336` > `cat 0.15215`) |
| **Offline A/B `hack_final_task2` (10.7k, MAE)** | `2.02081` (v12 pool, identical X) | **`2.01852` (BLEND)** (`tabmx3 = 2.0427`, `mncax2 = 2.0888`) | **-0.00229 MAE** (`tabm` 18.9% + `mnca` 5.1% веса) |
| **Live E2E `solution.py` `hack_final_task2` (420s)** | `2.20489` (до правки Tier-1 расписания) | **`2.05171` OOF MAE** (`380s`, `3.63 GiB`, `0 NaN`) | **`-0.1532 MAE`** (`mlp 71% + cat_top 19.5% + lgb_fast 9.6%`) |
| **Live E2E `solution.py` `hack_final_task1` (480s)** | `0.15400` (GBDT-only) | **`0.15402` OOF PR-AUC** (`434s`, `3.37 GiB`, `0 NaN`) | `ранг-смесь`: `cat 57.1% + mlp 28.6% + lgb_main 14.3%` |

---

## Что реализовано по волнам

### Волна 0 — P0-броня надёжности (закрыты все 5/60 FAIL в Clean и 1/12 FAIL в Corrupt)
- **Бюджетные и широкие таймауты (`ag_research.py`, `solution.py`, `ag_models.py`):**
  - В `Researcher.baseline()` и `evaluate()` введены адаптивные жёсткие лимиты времени, авто-`feature_fraction=0.25` при `>= 800` колонках и cap `max_cols=350` в `adversarial_scores`.
  - В `solution.py` гарантирована запись `final.json` (`baseline_fallback` / `constant_fallback`) и добавлена защита `publish()` от перезаписи сошедшегося `baseline` недоученной финальной моделью.
  - В `SubmissionWriter.set_constant` применён парсер `_parse_dirty_numeric` для грязных числовых таргетов.
  - В `ag_features.py` добавлен `wide row-stats` (8 строго построчных статистик при `>= 150` сырых числовых колонок без `__`): **`santander_4992c` RMSLE 1.433 -> 1.360, время 195.7s -> 56.5s, RAM 2.81G -> 2.01G**.
  - Санитизация ключей `raw_text` в `ag_features.py` и имен колонок всех блоков в `Researcher.frames()` устранила краш LightGBM на JSON-спецсимволах в кириллических/грязных текстовых заголовках (**`fake_jobs_corrupt`: FAIL -> 0.7233 PR-AUC / +55.89%**).
  - Добавлен `time_limit`-гард и компактный режим (`30k` word n-grams, `3-fold`) в `op_text_oof` на сжатых бюджетах и `n_classes >= 10` — закрыты последние 2 watchdog-таймаута (`kickstarter 0.7513`, `wine_reviews_30c 1.626`), группа **`10_text_tab` выросла на +13.26%**.
  - Результат по ранее падавшим OpenML: `shuttle` (93.08), `helena_100cls` (33.80, 55.7s), `volkert_10cls` (55.77, 51.0s), `medical_charges` (88.76, 53.0s), `santander_4992c` (19.79, 56.5s) — все **60/60 PASS**.

### Волна 1 — Метрически-нативный движок (QWK, LogLoss, PR-AUC, MAPE)
- **Ordinal QWK (`ag_metrics.py`, `ag_models.py`, `ag_ensemble.py`, `solution.py`):**
  - Векторизованный `_fast_qwk` через `np.bincount` + Байес-оптимальные упорядоченные пороги (`cutpoints`) поверх ожидаемого класса $E[y|x] = \sum_k k \cdot p_k$ со сжатием к серединам `k + 0.5`.
  - Гибридная обёртка `fit_ordinal_reg` (`lgb_ord`, `cat_ord`, `mlp_ord`) — переводит непрерывный прогноз регрессора в гауссову матрицу вероятностей для бесшовного блендинга с мультиклассовыми классификаторами.
  - Результат: группа **`05_ordinal` +6.59% (Clean) и +9.58% (Corrupt)** (`wine_red 0.6789`, `wine_white 0.6755`, `eucalyptus 0.9238`).
- **LogLoss Calibration (`ag_ensemble.py`, `solution.py`):**
  - Строгий вложенный OOF 1-параметрический Temperature Scaling (`calibrate_temperature_oof`) — `diabetes130us LogLoss 0.8919 -> 0.8833`, `letter_26cls 0.343 -> 0.1044`, `stress_private multiclass 0.4235 -> 0.3822` (`T = 0.9259`).
- **PR-AUC / ROC-AUC Pairwise Ranking Loss (`ag_models.py`):**
  - В `_NumpyTabularResNet` (а также `TabM` и `DCN-v2`) добавлен точный аналитический Pairwise Ranking Loss (`rank_lambda=0.25`) + positive-guaranteed батчинг для редких классов (подтверждено finite-difference gradcheck). На `stress_private fraud ROC-AUC` нейросеть превзошла все GBDT (`0.8550`).
- **MAPE Inverse-Target Weighting (`ag_models.py`, `solution.py`):**
  - В `sample_weights` добавлен мягкий клиппинг `1 / max(|y|, q05)` (`<= 20x`) для не-MAPE моделей + `cat_mae` / `lgb_huber` на MAPE-задачах.

### Волна 2 — Pure-NumPy ModernNCA (ICLR 2025) с Parametric-Skip Residual Retrieval
- Реализован с нуля на NumPy/OpenBLAS класс `_NumpyModernNCA` (`fit_mnca`) — дифференцируемое метрическое обучение с Leave-One-Out Soft Attention Retrieval (`t_j < t_i` каузальная маска на временных сплитах) + **совместный линейный skip-слой для регрессии**:
  $$\hat{y} = (x^\top W_s + b_s) + P(z)(Y - XW_s - b_s)$$
  с точным аналитическим градиентом `G_ylin = G_pred - P.T @ G_pred` (проверено gradcheck).
- Parametric-Skip улучшил `ModernNCA` на `hack_final_task2` на **-0.052 MAE** (`2.1368 -> 2.0849`), обогнав `cat_top (2.1612)`, `lgb_huber (2.2177)` и `et (2.2663)`.
- На `hack_final_task1` (322,668 строк) `ModernNCA` набрал **`0.15336` PR-AUC**, превзойдя `CatBoost (0.15215)` и `SwiGLU-ResNet (0.15067)`, и поднял ансамбль с `0.15483` до **`0.15544`**. На `stress_private fraud PR-AUC` получил вес **54%**.

### Волна 3 — Pure-NumPy TabM (BatchEnsemble SwiGLU) + DCN-v2 + `_NeuralPreprocessor` (PLE + Causal TE + ID-Dropout)
- **`_NeuralPreprocessor` (`ag_models.py`):** единый строго per-fold препроцессор с `QuantileTransformer`, компактным **PLE (`10×4`, NeurIPS 2022)**, строго каузальным (`< t`) / OOF High-Cardinality Target + Frequency Encoding и **Stochastic Cold-Start ID-Dropout (5%)**.
- **`_NumpyTabM` (`fit_tabm`):** `K=4` rank-1 адаптера `(R_k, S_k)` с SwiGLU-гейтом в едином плоском OpenBLAS SGEMM `(K*B, H)` и независимой функцией потерь по каждому участнику (gradcheck пройден). На `hack_final_task2` `tabmx3` показал **`2.0427 MAE`** (лучше `mlp_dualx3 2.0434`, 19–23% веса в бленде).
- **`_NumpyDCNv2` (`fit_dcn`):** 2 низкоранговых кросс-слоя параллельно с глубокой веткой SwiGLU (gradcheck пройден); на `hack_final_task1` (`0.15152`) превзошёл `SwiGLU-ResNet`.
- **Урок из A/B:** порог дедупликации `_select_neural_cols` поднят с `0.97` до **`0.999`** (иначе удалялись парные `nowcast`/`lag1`-признаки с `|corr| ~ 0.98`, стоившие `+0.011..0.025 MAE` на `Task 2`), а PLE сжат с `20×6` до **`10×4`**.

### Волна 4 — Meta-Stacker v2, Context Router, AutoResearch 2.0 и Tier-1 расписание
- **`ag_ensemble.py`:**
  - `stack_blend` v2: L1/Huber и RidgeCV + log1p-симплекс для регрессии; Log-Odds + Normal-Quantile Rank Logistic Meta-Stacker для классификации (выигрывает на `graph_comm`, `multiclass F1`, `satimage`, `ames_housing`).
  - `context_blend`: инвариантный Uncertainty-Gated Context Router `w(x) = softmax(a + B @ c(x))` по 3 мета-признакам (`std(preds)`, `log1p(|mean|)`, `row_na_frac`), строго на вложенном OOF с порогом допуска `>= +0.15%`.
- **`ag_research.py`:** расширенный `error_analysis` (корреляция остатков и `|остатка|`, fast GBDT-vs-Linear probe), 7 доменных плейбуков, мягкий Fast Pre-Screen, Block Rescue (спасение топ-3 фич по gain из отклоняемого LLM-блока), `temperature=0.1`.
- **`solution.py`:**
  - Двунаправленная кросс-парадигменная коррекция остатков (`res_neural_cat` / `res_gbdt_mnca`, строго CV).
  - Динамический ROI-аллокатор сидов `w_f / (sqrt(n_s) * sqrt(t_f))` с бустом `1.6x` лидерам при `< 3` сидах.
  - Критичная правка расписания Tier-1 по итогам Live E2E: перенос вторичного `lgb_l1`/`lgb_huber` в Tier-2, приоритет `cat_top` (топ-150 колонок) на широких таблицах `> 200` колонок, порядок нейросетей `mlp -> mnca -> tabm` и `lim_frac = 0.62..0.65` снизили Live E2E `hack_final_task2` (420s) с `2.2049` до **`2.0517 MAE`**.

---

## Разбивка OpenML Clean 60/60 по 12 узким типам задач

| Тип задачи | PASS | Mean S / 100 | Δ vs v12 |
|---|---:|---:|---:|
| `01_binary_std` | 5/5 | 72.42 | +0.82% |
| `02_fraud_imbal` | 5/5 | 57.95 | +1.72% |
| `03_multi_small` | 5/5 | 69.19 | +1.17% |
| `04_multi_many` | 5/5 | 76.80 | +0.61% |
| `05_ordinal` | 5/5 | 56.69 | **+6.59%** |
| `06_reg_std` | 5/5 | 78.87 | -2.35% |
| `07_reg_skew_zero` | 5/5 | 62.49 | +0.08% |
| `08_ts_reg` | 5/5 | 49.47 | -0.71% |
| `09_ts_cls` | 5/5 | 35.66 | -0.48% |
| `10_text_tab` | 5/5 | 64.61 | **+13.26%** |
| `11_highcard_rec` | 5/5 | 42.28 | +0.93% |
| `12_dirty_wide` | 5/5 | 37.46 | -0.08% |
| **ИТОГО (60/60)** | **60/60 PASS** | **58.66 / 100** | **+1.80%** |

## Что отсеяно / на что обратить внимание при ревью
- **Сжатый 45s бюджет vs боевой 600–1800s бюджет:** `06_reg_std` просел на `-2.35%` на 45s (за счёт одного датасета `superconductivity`/`california_housing` в коротком окне), однако на реальных БД (`Task 1`, `Task 2`) и 11 приватных стресс-сценариях все новые семейства раскрываются полностью.
- **Все изменения строго в 14 пакетах `requirements.txt`**, CPU-only, чистый LF, плоский ZIP-архив, без утечек будущего (`0/526` real-DB poison audit).
