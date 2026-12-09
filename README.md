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
| `ipynb/01_finn_gbm.ipynb` | Эксперимент GBM: delta-хеджирование, сравнение с BSM и Table 9 статьи |
| `ipynb/02_finn_merton.ipynb` | Эксперимент Merton: delta-хеджирование при скачках по сетке интенсивностей $\lambda$ |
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
