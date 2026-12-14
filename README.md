# Лабораторные работы по компьютерной графике

Код лабораторных работ на C++20 и Vulkan. Основан на стартовом проекте
[vladeemerr/vulkan-starter-app](https://github.com/vladeemerr/vulkan-starter-app)
(окно GLFW, инициализация Vulkan, ImGui).

## Лабораторная работа №1: Основы 3D-графики

**Вариант 12 — правильный гексаэдр.**

Правильный гексаэдр ({4,3}, куб) с длиной ребра 1 строится процедурно,
каждая из 6 граней окрашена своим цветом. Фигура вращается в реальном времени
вокруг осей Y и X и выводится с перспективной проекцией. Камеру можно вращать
вокруг фигуры и приближать мышью. Дополнительные задания не выполнялись.

Отчёт: [reports/lab1](reports/lab1).

### Управление

| Действие | Что происходит |
|---|---|
| ЛКМ + перемещение мыши | облёт камеры вокруг фигуры |
| Колёсико мыши | приближение / отдаление камеры |

### Где что лежит

| Файл | Содержимое |
|---|---|
| `source/application.cpp` | построение гексаэдра, конвейер Vulkan, дескрипторы, отрисовка, интерфейс |
| `source/linalg.hpp` | векторы, матрицы 4×4, повороты, `lookAt`, перспективная проекция |
| `source/graphics.hpp/.cpp` | вспомогательные функции: буферы (VMA), загрузка SPIR-V |
| `shaders/hexahedron.vert/.frag` | вершинный и фрагментный шейдеры (GLSL) |
| `source/main.cpp`, `source/graphics_internal.*` | стартовый код без изменений |

## Сборка

Нужны компилятор C++20 (GCC 10+, Clang 10+ или MSVC 2019+), CMake 3.20+, Ninja
и [Vulkan SDK](https://vulkan.lunarg.com/sdk/home). `glslc` из Vulkan SDK должен
быть в `PATH`: шейдеры компилируются в SPIR-V при сборке. Сторонние библиотеки
(GLFW, vk-bootstrap, VulkanMemoryAllocator, ImGui) CMake скачивает сам.

```bash
cmake --preset debug               # GCC/Clang + Ninja (Linux, MinGW на Windows)
cmake --build build-debug --parallel
```

Для Visual Studio используйте пресет `msvc-debug`, для релизной сборки — `release`.

## Запуск

Рабочей директорией должен быть **корень проекта**: шейдеры загружаются
по относительному пути `shaders/*.spv`.

```bash
./build-debug/vulkan-starter-app      # Linux / MinGW
```

В отладочной сборке включены слои валидации Vulkan: если слой установлен
(входит в Vulkan SDK), ошибки использования API выводятся в консоль.

## Обновление стартового кода

Стартовый репозиторий подключён как remote `upstream`:

```bash
git fetch upstream
git merge upstream/master
```
