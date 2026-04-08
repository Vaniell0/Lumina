# Lumina — Photo→Manga Neural Stylization

## Миссия
Сделать невозможное: модель ~100K параметров, генерирующая настоящую мангу из фотографий. Знает штриховку, заливку, screentone, ink lines, spot blacks — и когда что применять. На ноутбуке, без облака, с ограниченными данными.

Все успешные anime/manga проекты (AnimeGAN, White-box Cartoon, DCT-Net) используют 1-4M params. Наша цель — 10-30× меньше. Путь: эффективная архитектура + максимально умное обучение + distillation на финале.

## Сборка (C++ inference)
```bash
nix develop
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build
./build/lumina_cli manga input.jpg -o output.png
./build/lumina_cli neural input.jpg --mode manga --models models/ -o manga.png
```

## Обучение (Python)
```bash
cd training
python train.py manga --data data/manga --epochs 100 --size 256
python export_weights.py --checkpoint models/manga.pt --model-type manga --output ../models/manga.lmw
```

## Структура
```
src/                       — C++23 inference engine
  main.cpp                 — CLI (lumina_cli)
  coordinator.cpp          — orchestration, mode dispatch
  compositor.cpp           — combines neural outputs → primitives
  analyzer.cpp             — image analysis (quadtree, contrast)
  neural/{tensor,ops,model}.cpp — custom neural inference (no libtorch)
  styles/{ascii,manga}.cpp — algorithmic fallback styles

include/lumina/            — public headers
  core.hpp                 — Primitive, Scene, RenderConfig
  coordinator.hpp          — Mode enum, CoordinatorConfig
  neural/                  — model.hpp, tensor.hpp, ops.hpp, weights.hpp
  lumina_capi.h            — C bindings (shared lib)

training/                  — Python/PyTorch pipeline
  model.py                 — MangaNet (~120K), CharGridNet (~24K), DSUNetSE (~73K)
  train.py                 — training loops + loss functions
  dataset.py               — MangaDataset, CharGridDataset, etc.
  export_weights.py        — PyTorch → .lmw binary format
  prepare_manga_data.py    — pseudo-pair generation (degraded→clean)
  download_manga.py        — Safebooru scraper by category
  infer.py                 — quick inference test
  data/                    — training data (not in git)

models/                    — compiled weights (.lmw binary)
  ascii.lmw (297KB), chargrid.lmw (103KB), manga.lmw (576KB)
```

## MangaNet — текущая архитектура
DSUNetSE с широкими каналами: 3→24→48→96→128(bottleneck+SE)→96→48→24→3
- Depthwise separable convolutions (2× DSConv per block)
- SE block в bottleneck (reduction=4)
- Skip connections (concat + 1×1 reduce)
- ~120K params, вход/выход 256×256×3

## Loss stack (train.py)
1. Weighted L1 — ink lines получают 3× вес (тёмные пиксели дороже)
2. Edge loss (Sobel) — λ=0.8
3. FFT loss — высокие частоты (screentone), λ=0.05
4. Highfreq loss (Laplacian) — anti-blur, λ=0.15

## Формат .lmw
Binary: header(magic+version+n_layers) + per layer(name+shape+float32 data)
Не libtorch — полностью кастомный, минимальный overhead.

## Зависимости
- **C++:** gcc15, cmake, ninja, opencv, fmt, spdlog, nlohmann_json
- **Python:** torch>=2.0, numpy, opencv-python, pillow, tqdm

## Ключевое
- Neural inference полностью кастомный (tensor.cpp + ops.cpp), libtorch только для тренировки
- Веса в `models/*.lmw`, экспорт через `training/export_weights.py`
- Conспект исследования: `Learn/Efficient Neural Training.md` в Obsidian
- Подробное исследование: `Lumina/Manga Model Training Research.md` в Obsidian
