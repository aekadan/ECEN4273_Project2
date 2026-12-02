# Downloading and Building the Image Dataset

The image dataset is not stored in this repository. You build it on your own machine from the public [COCO 2017](https://cocodataset.org/) dataset with `prepare_dataset.py`. The script uses a fixed random seed, so everyone who runs it gets the same 4,000 images.

You need the dataset to train the model, benchmark it on real images, or play challenges with real photos. You **don't** need it to run the unit tests or to try the GUI and benchmark on synthetic tiles.

---

## What you get

| Item | Details |
|------|---------|
| Classes | `bicycle`, `bus`, `hydrant` (COCO "fire hydrant"), `traffic_light` |
| Images | 4,000 crops (1,000 per class), each cut to one object's bounding box |
| Split | 70% train / 15% val / 15% test: 700 / 150 / 150 images per class |
| Size | About 100 MB |

---

## Before you start

- **Disk space:** about 20 GB free. The COCO image archive alone is about 18 GB. You can delete it once the dataset is built.
- **Memory:** at least 8 GB of RAM. The annotation file is about 450 MB of JSON and is loaded all at once.
- **Time:** the download depends on your connection. Building the dataset takes a few minutes.
- **Software:** the project's Python environment, set up as in the main [README](README.md#installation). The script only needs Pillow, which `requirements.txt` installs.

---

## Step 1: Download two files from COCO

Both files come from the official COCO website ([cocodataset.org/#download](https://cocodataset.org/#download)):

| File | Size | Link |
|------|------|------|
| 2017 Train images | ~18 GB | <http://images.cocodataset.org/zips/train2017.zip> |
| 2017 Train/Val annotations | ~241 MB | <http://images.cocodataset.org/annotations/annotations_trainval2017.zip> |

You can download them in a browser, or from the repository root:

```bash
# Windows (PowerShell)
mkdir Image-Data\original
curl.exe -L -o Image-Data\original\train2017.zip http://images.cocodataset.org/zips/train2017.zip
curl.exe -L -o annotations_trainval2017.zip http://images.cocodataset.org/annotations/annotations_trainval2017.zip

# macOS / Linux
mkdir -p Image-Data/original
curl -L -o Image-Data/original/train2017.zip http://images.cocodataset.org/zips/train2017.zip
curl -L -o annotations_trainval2017.zip http://images.cocodataset.org/annotations/annotations_trainval2017.zip
```

If a large download stops partway, `curl -C -` (or `curl.exe -C -` on Windows) resumes it instead of starting over.

---

## Step 2: Put the files in `Image-Data/original/`

The script reads two files at these exact paths:

```
Image-Data/
└── original/
    ├── train2017.zip              # Leave this zipped. The script reads images straight from it
    └── instances_train2017.json   # Taken out of the annotations zip
```

**Leave `train2017.zip` zipped.** The script reads the images from inside the archive.

The annotations zip holds several files. Take out only `annotations/instances_train2017.json` and put it in `Image-Data/original/`:

```bash
# Windows (PowerShell)
Expand-Archive annotations_trainval2017.zip -DestinationPath annotations_tmp
Move-Item annotations_tmp\annotations\instances_train2017.json Image-Data\original\
Remove-Item -Recurse annotations_tmp, annotations_trainval2017.zip

# macOS / Linux
unzip -j annotations_trainval2017.zip annotations/instances_train2017.json -d Image-Data/original
rm annotations_trainval2017.zip
```

`Image-Data/` is in `.gitignore`, so none of these files will be committed by accident.

---

## Step 3: Build the dataset

From the repository root, with the virtual environment active:

```bash
python prepare_dataset.py
```

The script:

1. Checks that both source files exist and that the zip is valid.
2. Writes `category_statistics.csv` (annotation count per COCO category) and `source_licenses.csv` (license and Flickr URL of every COCO photo).
3. For each class, shuffles that class's annotations with seed 42 and crops 1,000 objects. It skips crowd annotations, boxes that run outside the photo, and photos it has already used, so no two crops come from the same photo.
4. Saves the first 700 crops of each class to `train/`, the next 150 to `val/`, and the last 150 to `test/`, and writes `dataset_manifest.csv` recording where every crop came from.
5. Opens every saved image to check it isn't corrupt, and prints the count for each split and class.

The end of the output should look like this:

```
hydrant: 1000/1000 images
bicycle: 1000/1000 images
bus: 1000/1000 images
traffic_light: 1000/1000 images
...
TRAIN
bicycle: 700
bus: 700
hydrant: 700
traffic_light: 700
...
Total prepared images: 4000

Dataset preparation complete.
```

---

## Result

```
Image-Data/
├── original/                  # COCO downloads (can be deleted now)
├── train/                     # 700 images per class
│   ├── bicycle/
│   ├── bus/
│   ├── hydrant/
│   └── traffic_light/
├── val/                       # 150 images per class
├── test/                      # 150 images per class
├── category_statistics.csv
├── dataset_manifest.csv       # split, class, file, COCO image and annotation IDs, license, source URL
└── source_licenses.csv
```

Files are named `<COCO image id>_<COCO annotation id>.jpg`, for example `100331_248254.jpg`, so every crop can be traced back to its COCO photo.

Once the dataset is built, you can delete `Image-Data/original/` to free about 18 GB. Keep it only if you plan to rebuild the dataset.

### Using the dataset

```bash
python -m Library.train --data Image-Data --epochs 10 --out checkpoints/model_10ep.pt
python main.py bench --data Image-Data/test -n 1000 --solver oracle random noisy model
python main.py play --data Image-Data/test
```

Train on `train/`, tune on `val/`, and report results only on `test/`.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `FileNotFoundError: ...\Image-Data\original\train2017.zip` (or `instances_train2017.json`) | The file is missing or in the wrong place. Check the paths in Step 2. A common mistake is leaving the JSON inside an `annotations/` subfolder |
| `ValueError: Invalid ZIP archive.` | The download is incomplete or corrupt. Resume it with `curl -C -`, or download it again. The full file is about 18 GB |
| `MemoryError`, or the script freezes while loading annotations | Close other programs. Loading the annotation JSON takes several GB of RAM |
| A class prints `Warning: Requested sample count was not reached.` | The wrong annotation file was used. Use `instances_train2017.json`, not the val or captions files |
| A rebuild leaves extra images in a class folder | The script adds files but never deletes them. Delete `train/`, `val/`, and `test/` before rebuilding |

---

## License and attribution

- COCO annotations are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Each photo keeps its original Flickr Creative Commons license. `source_licenses.csv` lists the license and source URL of each COCO photo, and `dataset_manifest.csv` gives the license of each crop.
- Some of these licenses are NonCommercial. This dataset is for academic coursework only. Don't redistribute it or use it commercially.

Citation: Lin et al., "Microsoft COCO: Common Objects in Context," ECCV 2014.
