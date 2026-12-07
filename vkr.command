#!/bin/bash
# Двойной щелчок — меню; из терминала доступны все аргументы vm.py.
set -e
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ "$#" -eq 0 ]; then
    printf '%s\n' '1 — Подключить ядро (URL в буфер обмена)' \
        '2 — Обновить исходники на ВМ' '3 — Скачать результаты' \
        '4 — Состояние ВМ' '5 — Прогресс обучения' '6 — Остановить ВМ' '0 — Выход'
    read -r -p 'Выбор: ' choice
    case "$choice" in
        1) set -- url ;; 2) set -- sync ;; 3) set -- download ;;
        4) set -- status ;; 5) set -- progress ;; 6) set -- stop ;;
        *) exit 0 ;;
    esac
    python3 "$PROJECT_DIR/vm.py" "$@"
    read -r -p 'Нажмите Enter, чтобы закрыть окно.'
else
    exec python3 "$PROJECT_DIR/vm.py" "$@"
fi
