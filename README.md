# FINN: оценка и хеджирование опционов (GBM, Merton, delta–gamma)

Проект ВКР по нейронным сетям с финансовыми ограничениями (FINN) для оценки европейских call-опционов и расчета греков ($\Delta$, $\Gamma$) в трех постановках:

1. **GBM (delta-хеджирование)** — [ipynb/01_finn_gbm.ipynb](ipynb/01_finn_gbm.ipynb), эталон Black–Scholes–Merton (BSM).
2. **Merton (delta-хеджирование)** — [ipynb/02_finn_merton.ipynb](ipynb/02_finn_merton.ipynb), модель со скачками, эталон Merton.
3. **Merton (delta–gamma-хеджирование)** — [ipynb/03_finn_merton_gamma.ipynb](ipynb/03_finn_merton_gamma.ipynb), модель со скачками и хеджирующим опционом, эталон Merton.

Во всех трех экспериментах используется риск-нейтральная мера ($\mu = r = 0$), лучший чекпоинт `best_model.pt` выбирается автоматически по минимуму validation loss, а итоговые метрики усредняются по 10 seed (`42..51`) и уровням волатильности $\sigma \in \{0.125, 0.15, 0.175\}$.

---

## Рабочие файлы моделей

### Ноутбуки экспериментов (`ipynb/`)

В ноутбуках задаются параметры серии, запускается обучение/оценка и строятся итоговые графики и таблицы:

| Файл | Назначение |
|---|---|
| `ipynb/00_finn_gbm_grid_search.ipynb` | Подбор гиперпараметров FINN (BSM GBM): валидационный протокол, `(batch_size, steps_per_epoch)`, `lr_final_ratio`, объём пула `train_paths` и `patience` |
| `ipynb/01_finn_gbm.ipynb` | Эксперимент GBM: delta-хеджирование, сравнение с BSM и Table 9 статьи |
| `ipynb/02_finn_merton.ipynb` | Эксперимент Merton: delta-хеджирование при скачках по сетке интенсивностей $\lambda$ |
| `ipynb/02_finn_merton_loss.ipynb` | Сравнение модификаций функции потерь FINN в модели Мертона ($\sigma = 0.150$, $\lambda = 0.1$): 4 односетевых и 2 двухсетевых варианта, точность $C/\Delta/\Gamma$, динамическое хеджирование (`P&L`), диагностика сходимости и градиентов на `val_sel` |
| `ipynb/03_finn_merton_gamma.ipynb` | Эксперимент Merton: delta–gamma-хеджирование с дополнительным опционом |

### Исполняемый код моделей (`PY/`)

Исполняемая логика вынесена из ноутбуков в модули `PY/`. При импорте модули не запускают обучение автоматически.

| Файл | Назначение |
|---|---|
| `PY/01_finn_gbm_train.py` | Конфигурация `BaseConfig`, аналитика BSM и точка запуска обучения GBM (`10` workers по умолчанию) |
| `PY/02_finn_merton_train.py` | Конфигурация `MertonConfig`, delta-loss и точка запуска обучения Merton delta (`10` workers) |
| `PY/03_finn_merton_gamma_train.py` | Конфигурация delta–gamma (`hedge_tau = 0.12`), аналитика цены/$\Delta$/$\Gamma$ и точка запуска (`6` workers) |
| `PY/finn_common.py` | Архитектура сети `FINN`, `BaseConfig`, цикл обучения, loss delta-хеджирования, выборки, метрики (`RMAD`, `RMSE_relative`, `NMAD`, `MAD`, `MSE`), I/O и графики loss |
| `PY/finn_merton.py` | Общая динамика Мертона: `MertonConfig`, калибровка `diffusion_sigma`, переходы с коротким шагом $h = \min(dt, \tau)$ (винеровский и пуассоновский мосты) |
| `PY/finn_runner.py` | Идентификация серии, снимок исходников `training_source.json`, очередь изолированных `spawn`-процессов и продолжение серии |
| `PY/finn_evaluation.py` | Оценка `best_model.pt`, расчет метрик по срокам до экспирации и графики отдельного запуска |
| `PY/finn_reports.py` | Подготовка `study.json`, усреднение метрик по seed (с выборочным `std`, `ddof=1`), сводные графики и таблицы сравнения со статьей |
| `PY/paper_benchmarks.json` | Эталонные метрики статьи (сводные и поячеечные Table 1 / Table 9 для `01_finn_gbm.ipynb`) |

> Для запуска обучения на ВМ требуется вся папка `PY/` — команда `sync` передает все модули и проверяет их SHA-256.

### Статьи и локальные тесты

| Файл / папка | Назначение |
|---|---|
| `2412.12213v1.pdf`, `2412.12213v2.pdf` | Обе версии исходной статьи (табличные ориентиры для сравнения метрик используются из обеих версий) |
| `tests/test_gbm_parallel_structure.py` | Локальные AST/mock-проверки структуры модулей и параллельного запуска (без PyTorch/NumPy и обучения) |
| `tests/test_result_sync.py` | Локальные проверки выгрузки, проверки SHA-256 и архивации результатов с ВМ |

---

## Вычислительный конвейер и гиперпараметры (GBM)

Ниже описан ход базового эксперимента [ipynb/01_finn_gbm.ipynb](ipynb/01_finn_gbm.ipynb) от формирования сетки запусков до графиков, с привязкой всех 42 гиперпараметров к этапам и функциям (в экспериментах Мертона поверх этой же схемы добавляются параметры скачков и хеджирующего опциона).

### 1. Сетка запусков

В `ipynb/01_finn_gbm.ipynb` собирается список `study_configs` из 30 конфигураций `Config`, каждая из которых выполняется изолированно в `run_job` (`PY/finn_runner.py`).

- `volatility_levels = [0.125, 0.15, 0.175]` задаёт уровни $\sigma$ для генератора траекторий GBM, лог-броуновского моста и эталона Блэка-Шоулза.
- `run_seeds = [42..51]` записывается в `seed` (инициализация весов через `random`, `numpy`, `torch`) и `data_seed` (вход `SeedSequence` для независимых потоков обучения, валидации и теста).

### 2. Генерация траекторий базового актива

Траектории GBM строятся отдельно для обучения и валидации с шагом в один торговый день.

- `spot = 100.0` задаёт стартовую цену $S_0$ всех траекторий при $t = 0$.
- `mu = 0.0` и `dt = 1 / 250` входят в точный дневной переход $S_{t+\Delta t} = S_t \exp\big((\mu - \frac{1}{2}\sigma^2)\Delta t + \sigma\sqrt{\Delta t}\,Z_t\big)$, $Z_t \sim \mathcal{N}(0, 1)$; кроме того, `dt` ограничивает сверху шаг до экспирации $h = \min(\Delta t, \tau_t)$.
- `path_horizon = 2.0` вместе с `dt` задаёт число шагов на траекторию (`BaseConfig.path_steps = 500`).
- `train_paths = 5000` в `make_train_spot_pool` (`PY/01_finn_gbm_train.py`) формирует обучающий пул из $5000 \times 500 = 2\,500\,000$ однодневных пар $(S_t, S_{t+\Delta t})$.
- `validation_paths = 2500` и `transitions_per_path = 100` в `fixed_dataset` и `make_dataset` отбирают по 100 переходов с каждой из 2500 отдельных траекторий, образуя фиксированную валидацию из $250\,000$ примеров (на динамический обучающий пул `transitions_per_path` не действует).

### 3. Сборка контрактов и мини-батчей

На каждом шаге пары $(S_t, S_{t+\Delta t})$ дополняются параметрами опционных контрактов $(K, \tau_t)$ и конечной точкой шага.

- `train_sampling = dynamic_contracts` включает динамическую генерацию свежих пар $(K, \tau_t)$ на каждом шаге обучения в `sample_dynamic_batch` поверх фиксированного пула переходов.
- `batch_size = 5000` задаёт размер обучающего батча и размер порции при проходе в `validation` и `predict` (`PY/finn_common.py`).
- `m_min = 0.5`, `m_max = 2.0` и `atm_fraction = 0.0` задают равномерное распределение денежности $m_t \sim \mathcal{U}(0.5, 2.0)$ без сгущения около ATM.
- `sampling = spot_over_strike` определяет расчёт страйка по формуле $K = S_t / m_t$.
- `min_tau = 0.0` и `max_tau = 1.0` задают равномерное распределение срока до экспирации $\tau_t \sim \mathcal{U}(0.0, 1.0)$ без добавленной массы в нуле.
- `transition_protocol = uniform_tau_short_step_v1` вычисляет эффективный шаг $h = \min(\Delta t, \tau_t)$ и новый срок $\tau_{t+h} = \max(\tau_t - h, 0)$. При $h < \Delta t$ промежуточная цена $S_{t+h}$ строится по условному лог-броуновскому мосту между $S_t$ и $S_{t+\Delta t}$, иначе берётся $S_{t+\Delta t}$. В результате формируется батч $(S_t, S_{\text{next}}, K, \tau_t, \tau_{t+h})$.

### 4. Архитектура и прямой проход FINN

Класс `FINN` (`PY/finn_common.py`) отображает безразмерный вход $(m_t, \tau_t)$ в нормированную цену $y_t = C_\theta / K$.

- `architecture = [2, 50, 50, 1]` и `weight_init = pytorch_default` задают три слоя `nn.Linear` со стандартной инициализацией PyTorch.
- `hidden_activation = tanh` и `output_activation = softplus` обеспечивают гладкость класса $C^\infty$ и положительность выхода $y_t = C_\theta / K > 0$. Метод `FINN.price` возвращает $K \cdot y_t$ при $\tau > 0$ и точную выплату $(S - K)^+$ при $\tau \le 0$.

### 5. Функция потерь, обучение и ранняя остановка

Обучение выполняется в `train`, а расчёт функции потерь в `delta_loss` (`PY/finn_common.py`).

- `r = 0.0` обнуляет безрисковое дисконтирование в денежности $m_t = S_t / (K e^{-r\tau_t})$ и в портфельном остатке. В `delta_loss` вычисляются $C_t$, $\Delta_t = \partial C_t / \partial S_t$ (через `autograd`) и $C_{\text{next}}$, после чего минимизируется средний квадрат денежной ошибки хеджирования

$$\mathcal{L}(\theta) = \frac{1}{B}\sum_{i=1}^{B} \big(\Delta_{t,i}(S_{\text{next},i} - S_{t,i}) - (C_{\text{next},i} - C_{t,i})\big)^2.$$

- `optimizer = Adam`, `learning_rate = 5e-4` и `adam_eps = 1e-8` задают параметры оптимизатора PyTorch.
- `steps_per_epoch = 500` и `epochs = 250` определяют бюджет обучения (500 батчей на эпоху, до 250 эпох).
- `lr_scheduler = ExponentialLR` и `lr_final_ratio = 0.02` экспоненциально снижают шаг обучения после каждой эпохи с множителем $\gamma = 0.02^{1/249}$ (с $5 \times 10^{-4}$ до $10^{-5}$ к 250-й эпохе).
- `patience = 40` задаёт число эпох без улучшения `val_loss` на фиксированной валидации (`250 000` примеров) для ранней остановки; при каждом новом минимуме `val_loss` веса сохраняются в `best_model.pt`.

### 6. Независимое тестирование и метрики

После обучения `run_job` загружает `best_model.pt` и вызывает `evaluate` (`PY/finn_evaluation.py`).

- `test_sampling = uniform_spot_discrete_strike_1` и `test_samples = 10000` формируют в `test_contracts` выборку из 10 000 пар $(S, K)$ без моделирования траекторий GBM.
- `test_spot_min = 75.0` и `test_spot_max = 125.0` задают границы непрерывного равномерного сэмплирования $S \sim \mathcal{U}[75, 125]$.
- `test_strike_min = 90.0` и `test_strike_max = 110.0` задают дискретное множество страйков $\{90, 91, \dots, 110\}$ с шагом 1.
- `table_maturities = [0.24, 0.28, 0.32, 0.36, 0.40, 0.44, 0.48]` определяет 7 сроков $\tau$, на каждом из которых для тех же 10 000 пар $(S, K)$ сравниваются прогнозы `predict` и эталон Блэка-Шоулза по цене и $\Delta$.
- `price_mask = 0.1` и `delta_mask = 0.01` задают пороги маски $|y_{\text{BSM}}| \ge \delta$ в `paper_metrics` для `RMAD`, относительной `RMSE` и `NMAD`, тогда как `MAD` и `MSE` считаются по всем 10 000 точкам. Итоги сохраняются в `metrics.json` и `metrics_by_maturity.csv`.

### 7. Построение поверхностей и срезов

Итоговые графики формируются в `evaluate` и `build_mean_plots` (`PY/finn_reports.py`).

- `surface_sigma = 0.15` отбирает из 30 запусков 10 моделей с $\sigma = 0.15$ для усреднения поверхностей, кривых обучения (`history.csv`) и распределений (`train_samples.npz`).
- `surface_tau = 0.36` фиксирует срок до экспирации в `prediction_grid` на 2D-сетке ($41 \times 21 = 861$ узел по $S \in [80, 120]$, $K \in [90, 110]$) и срезе денежности (301 точка $m \in [0.5, 2.0]$ при $K = 100$). По этим точкам `draw_prediction_plots` сохраняет `surfaces.png` и `comparison.png` со средним прогнозом, стандартным отклонением по 10 сидам и ошибкой $y_{\text{BSM}} - y_{\text{FINN}}$.

---

## Окружение и работа с удаленной ВМ

Обучение и численные вычисления моделей выполняются на удаленной GPU-ВМ в Yandex Cloud (локально на CPU модели не обучаются).

### Параметры ВМ и Python-окружения

- **Инстанс ВМ**: Yandex Cloud GPU `cv-dz3-t4` (NVIDIA T4), пользователь `yc-user`.
- **Рабочая директория на ВМ**: `/content/VKR`.
- **Виртуальное окружение**: `/home/yc-user/.venvs/vkr` (Python: `/home/yc-user/.venvs/vkr/bin/python`).
- **Зависимости** (`requirements.txt` и `setup_vm.sh`):
  - `torch==2.11.0` (сборка CUDA 12.6, индекс `cu126`)
  - `numpy==2.2.6`, `scipy==1.15.3`, `matplotlib==3.10.8`, `tensorboard`, `plotly`, `nbformat`
  - `ipykernel` (устанавливается автоматически при подключении ядра)
- **Удаленное ядро Jupyter**: `vkr-t4` (`Python (VKR, Yandex T4)`), настроено с `PYTHONPATH=/content/VKR/PY` и стартовой директорией `/content/VKR`.
- **SSH-туннели**: Jupyter — `127.0.0.1:8888`, TensorBoard — `127.0.0.1:6006`.
- **Локальные зависимости для управления ВМ**: `python3`, `ssh`, `rsync`, Yandex Cloud CLI (`~/yandex-cloud/bin/yc`) и SSH-ключ (`~/.ssh/id_ed25519_yc_cv`).

### Файлы управления ВМ

| Файл / папка | Назначение |
|---|---|
| `setup_vm.sh` | Создание `~/.venvs/vkr`, установка PyTorch (CUDA 12.6) и пакетов из `requirements.txt`, проверка окружения |
| `requirements.txt` | Зафиксированные версии Python-пакетов для ВМ |
| `vm.py` | Основной CLI управления ВМ: запуск/остановка, обновление IP в security group, SSH-туннели, `sync`, `run`, `progress`, `download` с проверкой SHA-256 |
| `vm_job.py` | Обертка фонового запуска `.py`-скриптов на ВМ с сохранением статуса и кода возврата |
| `vkr.command` | Интерактивное меню (двойной щелчок на macOS) и CLI-обертка над `vm.py` |
| `vscode_kernel/` | Исходники расширения VS Code (`package.json`, `extension.js`) для автоматического выбора удаленного ядра `vkr-t4` при запуске `vm.py notebook` |

### Основные команды

Все команды выполняются из папки `VKR` через `./vkr.command` (либо напрямую `python3 vm.py ...`). Двойной щелчок по `vkr.command` открывает интерактивное меню.

```bash
./vkr.command url        # Запустить ВМ, синхронизировать код, поднять туннели и скопировать URL Jupyter
./vkr.command notebook   # Подключить ВМ и выбрать ядро vkr-t4 в VS Code через расширение vscode_kernel
./vkr.command setup      # Установить или обновить виртуальное окружение ~/.venvs/vkr по setup_vm.sh
./vkr.command sync       # Передать PY/*.py, рабочие ноутбуки и скрипты ВМ с проверкой SHA-256
./vkr.command download   # Скачать завершенные серии в outputs/ с проверкой SHA-256 и копией в archive/
./vkr.command status     # Проверить статус ВМ без ее запуска
./vkr.command progress   # Показать прогресс обучения и активные процессы на ВМ
./vkr.command stop       # Остановить ВМ и закрыть управляющий SSH-сокет
```

Подключение к ядру в VS Code вручную (после `./vkr.command url`):
**Select Kernel → Select Another Kernel → Existing Jupyter Server** → вставить скопированный URL → выбрать **Python (VKR, Yandex T4)**. После правки `.py` или `.ipynb` выполните `./vkr.command sync`, перезапустите удаленное ядро и запустите ноутбук сверху вниз.

### Фоновый запуск обучения скриптами

Для запуска отдельного скрипта требуется папка серии с `study.json` (создается ноутбуком или передается через `upload`):

```bash
./vkr.command upload outputs/<ИМЯ_СЕРИИ>
./vkr.command run PY/01_finn_gbm_train.py --study outputs/<ИМЯ_СЕРИИ> --workers 10
./vkr.command run PY/01_finn_gbm_train.py --study outputs/<ИМЯ_СЕРИИ> --workers 10 --evaluate
./vkr.command jobs
./vkr.command logs <ID_ЗАДАНИЯ> --follow
```

Для остальных экспериментов используются `PY/02_finn_merton_train.py` (`--workers 10`) и `PY/03_finn_merton_gamma_train.py` (`--workers 6`). Команда `run` сохраняет снимок исходников и выполняет задачу в фоне; отключение от логов ее не прерывает.

---

## Результаты и локальные проверки

Локальные артефакты исключены из Git (`.gitignore`):
- `outputs/` — рабочие результаты серий, чекпоинты и таблицы (хеш серии и `training_source.json` фиксируют исходники и конфигурацию; повторный запуск пропускает уже готовые обучения и оценки).
- `archive/` и `downloads_from_vm/` — резервные ZIP-архивы и временные директории выгрузки (`download` проверяет SHA-256 и при конфликте не перезаписывает существующие результаты в `outputs/`).
- `.vm_notebook/` — локальное приватное состояние подключения расширения `vscode_kernel`.
- `ipynb/*_interactive.ipynb` — локальные ноутбуки с интерактивными Plotly-графиками и таблицами перебора порогов маски (исключены из Git, чтобы основные ноутбуки `01–03` всегда отображались на GitHub).

### Локальные тесты

```bash
python3 -m unittest discover -s tests -p test_gbm_parallel_structure.py -v
python3 -m unittest discover -s tests -p test_result_sync.py -v
```
