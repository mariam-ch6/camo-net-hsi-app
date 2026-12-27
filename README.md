# Camouflage Net HSI

A small app that looks at a hyperspectral image (156 colour bands per pixel) and
finds camouflage netting hidden under trees. For every pixel, a trained model
estimates how much of it is **tree, soil, water and net**, so even a pixel that
is only partly netting still shows up.

Everything runs on your own computer. No internet is needed after the first start.

**New here? Open `GUIDE.pdf`**: a 15-page picture guide in simple words (how to start it,
every part of the screen, how the frontend and backend talk, and what the results mean).

---

## Start it on Windows

1. Install **Python 3.9 or newer** from <https://www.python.org/downloads/>.
   On the first install screen, tick **"Add python.exe to PATH"**.
2. Unzip this folder anywhere, for example on your Desktop.
3. Double-click **`run.bat`**.

The first start takes a minute or two while it installs 4 small packages
(numpy, scipy, fastapi, uvicorn) into a private `.venv` folder inside this
folder. After that it starts in a few seconds.

Your browser opens at **http://127.0.0.1:8000** by itself. Keep the black
window open while you use the app, and close it to stop.

> If Windows shows "Windows protected your PC", click **More info → Run anyway**.
> It is a plain text script; you can open `run.bat` in Notepad to check it.

## Start it on Mac or Linux

```bash
cd camo-net-hsi-app
./run.sh
```

## Or with Docker (any system)

```bash
docker build -t camo-net-hsi .
docker run -p 8000:8000 camo-net-hsi
```

Then open http://127.0.0.1:8000.

---

## How to use it

| Step | What to do |
|---|---|
| **1. Load scene** | **Training scene** = the exact scene the model learned from (Samson + 2 simulated nets). **Clean Samson** = the original Kaggle scene with no nets. **Upload…** = your own `.npy`/`.npz` cube with 156 bands. |
| **2. Hide test nets** | Set *Clicking the scene will* → **Hide a net there**, then click the input image. Pick the size and strength first. Click your net again to remove it. Or press **Add 3** to drop random nets on trees, soil or water. |
| **3. Unmix materials** | The four maps show what percentage of each pixel is tree, soil, water and net. Hover any map to read the numbers. |
| **4. Find camouflage** | Red shows netting. Each box is a detection with a plain-language explanation. **Missed** marks nets you hid that the model did not find. Move the threshold slider to change how sure the model must be. |
| **5. Check accuracy** | How many hidden net pixels were found, how many normal pixels were wrongly flagged, and how close each material's percentages are to the known answer. |
| **6. Export report** | Saves one HTML file with all pictures, charts and numbers. Open it in any browser, or print it to PDF. |

Click any pixel to see its spectrum next to real leaves, the net, soil and water.

---

## What is in the folder

```
run.bat / run.sh          start the app
GUIDE.pdf                 the simple picture guide
app/server.py             web server (FastAPI)
app/pipeline.py           loads data, hides nets, runs the model, scores it
app/static/               the web page (HTML, CSS, JavaScript; no internet needed)
model/weights.npz         trained model weights, used by the app
model/camo_unmixing_model.pth   the same weights as saved from PyTorch on Kaggle
data/Samson_Dataset/      original Samson dataset from Kaggle (amanzade120/samson-dataset)
data/scene_data.npz       the training scene exported from the notebook
notebook/                 the Kaggle training notebook and the design mockup
tools/evaluate.py         test the model from the command line
tools/convert_weights.py  turn a new .pth into model/weights.npz (needs PyTorch)
```

The app does not need PyTorch. The model is small (156 → 128 → 64 → 4, 29,236
parameters), so it runs with numpy and gives the same answers as PyTorch.

## Test the model from the command line

```bash
# Windows:     .venv\Scripts\python.exe tools\evaluate.py
# Mac/Linux:   .venv/bin/python tools/evaluate.py
```

Result with the included model (8×8 nets at 80% strength, 60% threshold):

| Test | Net pixels found | False alarms |
|---|---|---|
| Training scene (the 2 nets it learned on) | 97.8% | 0.00% |
| Clean Samson, no nets | – | 0.00% |
| New nets on **trees** | 88.5% | 0.00% |
| New nets on **soil** | 14.3% | 0.00% |
| New nets on **water** | 1.2% | 0.00% |

## Things to know

- **The nets are simulated**, exactly as in the notebook: the spectrum of real
  leaves with its near-infrared cut to 55% from 706 nm onward, mixed into the
  pixel as `(1 − strength) × pixel + strength × net`. There is no real netting
  in the Samson data.
- **The model was trained and first scored on the same scene.** The 98% in the
  notebook is on the 2 nets it learned from. Use *Clean Samson* plus your own
  nets for a fair test. It works well for netting over trees (the use case), and
  poorly over soil and water, because it only ever saw nets on trees.
- Uploaded scenes must have the same 156 bands as Samson (401–889 nm). Values
  above 1 are divided by the scene maximum, like in the notebook.

## Troubleshooting

| Problem | Fix |
|---|---|
| "Python 3.9 or newer was not found" | Install Python and tick "Add python.exe to PATH", then run again. |
| Install failed halfway | Delete the `.venv` folder and run `run.bat` again. |
| Port 8000 is busy | `.venv\Scripts\python.exe app\server.py --port 8001` |
| Browser did not open | Open http://127.0.0.1:8000 yourself. |
