# Автономный мониторинг ЛЭП на базе Клевер 5 (ROS 2 Jazzy + Gazebo)

Решение задачи **A. «Почти как на финале»** (НТО 26/27, Этап 2, КЗ, профиль «Летающая робототехника»).
## Видео прохождения миссии

- Запись выполнения автономного обследования ЛЭП: https://disk.yandex.ru/d/l4OC7aTg2Y7PMA
## Структура репозитория

```text
.
├── scripts/
│   ├── setup_simulator.sh          # Скрипт настройки симулятора и сборки ROS 2 пакетов
│   ├── setup_simulator.py          # Расширение карты ArUco (17x17 м), настройка 2-й камеры, установка моделей
│   ├── generate_world.sh           # Скрипт случайной генерации мира ЛЭП
│   └── generate_world.py           # Генерация 3 опор, 12 изоляторов, 2 пролётов проводов + эталонного описания
├── src/
│   ├── lep_interfaces/             # ROS 2 сообщения для топика /insulators (InsulatorRecord, InsulatorReport)
│   └── lep_inspection/             # Основной ROS 2 пакет (launch, модели, CV/триангуляция, полёт, веб-GUI)
│       ├── launch/sim_lep.launch.py
│       ├── lep_inspection/
│       │   ├── model_builder.py        # Процедурная генерация 3D-моделей опоры, изоляторов и пролётов
│       │   ├── aruco_map_builder.py    # Генерация 17x17 карты ArUco (DICT_4X4_1000, 289 маркеров)
│       │   ├── vision_geometry.py      # Компьютерное зрение и 3D-триангуляция (без чтения эталона)
│       │   ├── inspect_lep.py          # Полётная ROS 2 нода обследования ЛЭП
│       │   └── web_app.py              # Веб-сервер управления миссией и 2D-карты
│       ├── web/                        # HTML/CSS/JS интерфейс оператора
│       └── test/test_geometry_and_models.py
├── models/                         # Готовые 3D-модели Gazebo SDF 1.9
├── worlds/                         # Сгенерированный мир Gazebo (`lep_world.sdf`)
└── config/                         # Карта ArUco (`lep_aruco_map.yaml`) и эталон мира (`world_ground_truth.*`)
```

---

## Пошаговая инструкция по установке и запуску

### Шаг 1. Подготовка симулятора Клевер 5

Установите готовый образ симулятора Клевер 5 (**VMware Workstation Pro** для Windows, **UTM** для macOS или **Dev Container** для Linux) по официальной инструкции:
https://klever-doc.tech/ru/p/simulator

В готовом образе VMware/UTM рабочее пространство уже находится по пути `~/clover2-dev`.

### Шаг 2. Клонирование репозитория

Откройте терминал внутри виртуальной машины VMware/UTM (или Dev Container) и выполните:

```bash
cd ~/clover2-dev/src
git clone https://github.com/nikola-ctrl/lep-inspection.git lep_inspection_repo
```

### Шаг 3. Настройка симулятора и сборка ROS 2 пакетов

Запустите скрипт настройки. Он автоматически:
1. Создаст и установит расширенную карту ArUco-маркеров **17 × 17 м** (289 маркеров `DICT_4X4_1000`, размер `0,36 м`, шаг `1,0 м`) в Gazebo (`lep_aruco_plane`) и `clover2_map` (`lep_aruco_map.yaml` / `simulation.yaml`) с точным 1:1 совпадением ID, размеров и координат.
2. Установит 3D-модели опоры ЛЭП (`lep_pylon`), подвесных изоляторов трёх цветов (`lep_insulator_black`, `lep_insulator_brown`, `lep_insulator_red`) и пролёта из четырёх проводов (`lep_wire_span`).
3. Включит вторую, фронтальную камеру (`front_camera`) одновременно с нижней камерой навигации (`main_camera`) с раздельными ROS-топиками (`/main_camera/camera/image_raw`, `/main_camera/camera/camera_info`, `/front_camera/camera/image_raw`, `/front_camera/camera/camera_info`) и корректными TF (`main_camera_link`, `front_camera_link`).
4. Сгенерирует случайный мир ЛЭП и соберёт ROS 2 пакеты `lep_interfaces` и `lep_inspection`.

```bash
bash ~/clover2-dev/src/lep_inspection_repo/scripts/setup_simulator.sh
```

Подключите собранное окружение в каждом новом терминале:

```bash
source /opt/ros/jazzy/setup.bash
source ~/clover2-dev/install/setup.bash
```

### Шаг 4. Случайная генерация нового мира ЛЭП (по желанию перед каждым запуском)

```bash
bash ~/clover2-dev/src/lep_inspection_repo/scripts/generate_world.sh
```

Скрипт случайным образом генерирует:
- направление линии и положения 3 опор (длина линии `5,2–9,8 м`, шаг между соседними опорами `≥ 1,3 м`, все элементы внутри `aruco_map`, безопасный отступ от точки взлёта `(0, 0)`);
- 12 изоляторов случайных цветов (чёрный / коричневый / красный) с гарантированным наличием всех трёх цветов;
- 2 пролёта по 4 провода (`1–1`, `2–2`, `3–3`, `4–4`);
- эталонное описание мира в `config/world_ground_truth.json` и `config/world_ground_truth.yaml` (полётная нода **не читает** эти файлы).

### Шаг 5. Запуск симулятора Gazebo с макетом ЛЭП и обеими камерами

**Терминал 1:**
```bash
source ~/clover2-dev/install/setup.bash
ros2 launch lep_inspection sim_lep.launch.py
```

*(Если в виртуальной машине VMware требуется программный рендеринг GUI, предварительно выполните `export CLOVER2_GZ_SIM_RENDER_ENGINE=ogre`.)*

Проверка работы обеих камер и TF:
```bash
ros2 topic list | grep camera
ros2 run tf2_ros tf2_echo base_link front_camera_link
```

### Шаг 6. Запуск веб-приложения оператора

**Терминал 2:**
```bash
source ~/clover2-dev/install/setup.bash
ros2 run lep_inspection web_app
```

Откройте в браузере: **http://localhost:8090**

В интерфейсе доступны:
- **Старт** — запуск автономной ROS-ноды обследования (во время миссии кнопка блокируется);
- **Стоп (Посадка)** — прерывание обследования и выполнение посадки;
- **Kill Switch** — немедленное прерывание миссии и аварийный дизарм дрона;
- **2D-карта (`aruco_map`)** с началом координат, картой маркеров, схемой проводов, положением дрона и обнаруженными опорами/изоляторами из `/insulators`;
- **Автообновляемый список изоляторов** из `/insulators`.

### Шаг 7. Просмотр топика `/insulators` и запуск миссии

**Терминал 3** (вывод топика `/insulators` для проверки и записи видео):
```bash
source ~/clover2-dev/install/setup.bash
ros2 topic echo /insulators lep_interfaces/msg/InsulatorReport
```

Запустите миссию кнопкой **«Старт»** в веб-приложении или напрямую из терминала:
```bash
ros2 run lep_inspection inspect_lep
```

---

## Соответствие цветов и состояний изоляторов

| Цвет в симуляторе | Значение `color` | Значение `state` |
|:---|:---|:---|
| Чёрный | `Чёрный` | `Исправен` |
| Коричневый | `Коричневый` | `Износ` |
| Красный | `Красный` | `Дефект` |

## Проверка автотестами (без запуска Gazebo)

```bash
python3 src/lep_inspection/test/test_geometry_and_models.py
```
