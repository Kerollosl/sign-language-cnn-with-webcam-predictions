# Fingerspell to type

Spell a word in American Sign Language to your webcam and it types what it reads. Everything runs in the browser and no video leaves your computer.

![The page reading a sample](docs/screenshot.png)

## Run it

```
git clone https://github.com/Kerollosl/sign-language-cnn-with-webcam-predictions
cd sign-language-cnn-with-webcam-predictions
npm start
```

Open http://localhost:8000. There is nothing to install beyond Python 3 and Node, and any static web server pointed at `web/` works too. No camera? Press **Play a sample**.

### Host it

Copy `web/` to any static host. If the host refuses `.bin` or `.task` files, add base64 copies and leave the originals out:

```
base64 -w0 web/model/weights.bin > weights.bin.txt
base64 -w0 web/vendor/mediapipe/hand_landmarker.task > hand_landmarker.task.txt
```

## How it works

```
camera frame ──> hand tracker ──> 21 hand points ──> small neural network ──> letters
                 (MediaPipe)      15 times a second   (1.2M weights, plain JS)
```

The network reads movement as well as shape, so it handles J, Z and letters that flow into each other. It never looks ahead, so letters appear as you spell.

## Results

| Test | Letters read correctly |
|---|---|
| Old model, on its own kind of test photos (single letters) | 77% |
| Old model, same photos with the hand smaller in the frame | 26% |
| **New model, whole words spelled at full speed by 15 people it never saw** | **88%** |

The tests differ, so compare them loosely. The new one uses 700 FSboard video clips and counts wrong, missing and extra characters as errors. By signer it ranges from 73% to 96%, and 34% of clips are read with no mistake at all. The old web page itself no longer ran: it fed the model 28×28 images when the model expected 100×100.

The model learned from 4,256 clips by 94 other signers.

Known limits: it often misses the space between words, it reads letters only (no digits), and it has been tested on phone selfie video, not on many webcams.

## Files

| Path | What it is |
|---|---|
| `web/` | The whole app. `app.js` is the page, `lib/` the tracker, model and letter decoder, `model/` the trained weights |
| `train/prepare.py` | Downloads FSboard clips and keeps only the hand points |
| `train/train.py` | Trains the model on a CPU and exports it to `web/model/` |
| `train/score.mjs` | Tests the exported model with the page's own code |
| `train/demo.py` | Makes the drawn alphabet and the samples |
| `tests/` | `npm test` |

## Train it again

```
pip install -r requirements.txt
python train/prepare.py data 4300     # about 90 minutes on 4 cores; tens of GB pass through, little is kept
python train/train.py data model.pt
node train/score.mjs data
python train/demo.py data model.pt
```

## Data and licenses

- [FSboard](https://www.kaggle.com/datasets/googleai/fsboard) by Georg et al. ([paper](https://arxiv.org/abs/2407.15806)), CC BY 4.0. Commercial use and sharing are allowed with credit. Its authors ask people to blur faces, not identify signers and not make deepfakes. This repo holds hand points from a few clips and no video.
- [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) in `web/vendor/mediapipe/`, Apache 2.0.

Fingerspelling is one small part of ASL. This is not a sign language translator.
