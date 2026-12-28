# Face Analysis

A Streamlit app that finds the faces in a photo and matches each one to a folder of known people. If the closest match is too weak, it says "Unknown" instead of guessing a name. It also estimates emotion, age and gender.

Solo project, September to October 2025. [Read the case study](https://arya-borhade.vercel.app/work/face-analysis) on my portfolio.

> This is a learning project. It isn't ready to identify real people.

## What it does

- **Photo upload:** draws a box around each face, with a name or "Unknown" and the main emotion. A side panel lists the match distance, estimated age, estimated gender and emotion scores.
- **Live webcam:** shows emotion, age and gender on the video. It doesn't name anyone in this mode.
- **Adjustable matching:** a slider makes matching stricter.

## How it works

1. **Find:** [DeepFace](https://github.com/serengil/deepface) detects the faces, using OpenCV.
2. **Compare:** ArcFace, a pretrained face model, measures the distance between each face and every photo in the known-people folder.
3. **Decide:** if the closest distance is below the cutoff (0.68 by default), the app shows that person's name. Otherwise it shows "Unknown".
4. **Estimate:** DeepFace's pretrained models estimate emotion, age and gender.

## Why I replaced my own model

I first trained a classifier, using EfficientNetB2, on the [Labeled Faces in the Wild](https://www.kaggle.com/datasets/jessicali9530/lfw-dataset) (LFW) photos. It did well with a small group and badly with a large one:

| Training data | People | Photos | Validation accuracy |
|---|---|---|---|
| People with 15 to 80 photos each | 91 | 2,455 | 87.8% |
| All of LFW, about 2 photos per person | 5,749 | 13,233 | 24.9% |

Each figure is the best epoch on a random 20% of the photos. I used the same photos to pick that epoch, so the figures may be slightly high. They come from my own training logs. The notebook in this repo has an earlier training setup and no saved results, so you won't find these two runs in it.

A classifier like this also has to pick a name from its list, even for a stranger, and needs training again for every new person. Comparing distances with ArcFace avoids both problems, so I moved the app to that.

These figures are for my old model. I haven't measured how accurate the ArcFace version is.

## Run it

Tested with Python 3.12 on Windows. You need about 1.2 GB of free space for the face models, plus room for TensorFlow.

### 1. Install it

On Windows, in PowerShell:

```powershell
git clone https://github.com/arya20072004/face-recognition.git
cd face-recognition
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, use `source .venv/bin/activate` for the fourth line. I haven't tested the app there.

### 2. Add the people it should know

Create a folder called `lfw-subset-large` with one subfolder per person. The app shows the subfolder's name when it finds a match.

```text
lfw-subset-large/
├── First_Person/
│   ├── 1.jpg
│   └── 2.jpg
└── Second_Person/
    └── 1.jpg
```

Use your own photos, with permission from the people in them, or build the 91-person LFW set with the first cells of `AISAnew.ipynb`. The app won't start without this folder.

### 3. Start it

On Windows, in the same PowerShell window:

```powershell
$env:TF_ENABLE_ONEDNN_OPTS = "0"
streamlit run app.py
```

The first line turns off a TensorFlow speed-up that made the app freeze on my PC. You need it again in each new window. On macOS or Linux, try `streamlit run app.py` on its own first.

The app opens at `http://localhost:8501`. The first photo is slow, because DeepFace downloads about 1.2 GB of models to `.deepface` in your home folder and indexes the known faces. After that, it uses the saved copies.

### 4. Check that it works

1. Upload a photo of someone who isn't in the folder. The box should be red and say "Unknown".
2. Add a different photo of that person to the folder, in a subfolder with their name.
3. Reload the page and upload the first photo again. The box should be green and show their name.

### If something goes wrong

| What you see | What to do |
|---|---|
| "Running scripts is disabled on this system" | Skip the `activate` line. Start the other commands with `.venv\Scripts\python -m`, as in `.venv\Scripts\python -m pip install -r requirements.txt` and `.venv\Scripts\python -m streamlit run app.py` |
| It stays on "Analyzing image..." | The first time, wait for the downloads. If it happens again, stop the app with Ctrl+C, run the `$env:TF_ENABLE_ONEDNN_OPTS` line, and start it again |
| "Error" instead of a name, with a message about `'charmap' codec` | Run `$env:PYTHONUTF8 = "1"` before starting the app. I saw this when the app's output was sent to a file |
| "Database path not found" | Create the `lfw-subset-large` folder from step 2, next to `app.py` |

## Known limits

- **No face still gets a result.** If a photo has no face in it, the app treats the whole picture as one.
- **The slider only works downwards.** DeepFace applies its own 0.68 cutoff first, so moving the slider higher changes nothing.
- **Emotion, age and gender are guesses** from a picture. They shouldn't be used to make decisions about anyone.
- **There are no automated tests.**

## Files

| File | What it is |
|---|---|
| `app.py` | The Streamlit app |
| `AISAnew.ipynb` | Training code for my earlier face and emotion models, written for Google Colab |
| `predict.py` | An earlier webcam version. It needs two trained model files that aren't in this repo |
| `haarcascade_frontalface_default.xml` | OpenCV's face detector, used by `predict.py` |

## Built with

Python, Streamlit, DeepFace (ArcFace), TensorFlow, OpenCV

## License

The code is under the [MIT License](LICENSE). `haarcascade_frontalface_default.xml` comes from OpenCV and keeps the licence written at the top of that file. The models DeepFace downloads have their own licences too.
