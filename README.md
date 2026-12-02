# Hand Tracking con YOLO Pose

Demo Python che rileva le mani dalla webcam, disegna 21 keypoint per mano e mantiene un ID tra i frame con ByteTrack. Quando chiudi una mano a pugno, compare un «POF!» con stelline. Riapri la mano per riattivare l'effetto.

## Installazione

Configurazione usata su Linux con GPU NVIDIA, driver funzionante e una webcam accessibile come dispositivo 0.

```bash
conda create -n hand-tracking --override-channels -c conda-forge \
  python=3.11 'py-opencv=*=qt6*' 'pytorch=*=cuda*' \
  'torchvision=*=cuda*' ultralytics 'lap>=0.5.12'
conda activate hand-tracking
nvidia-smi
```

Il progetto usa la variante Qt di OpenCV per mostrare il video in una finestra.

## Usa il modello già addestrato

Clona il repository, installa le dipendenze e scarica [best.pt dalla release v0.1.0](https://github.com/Cappetti99/hand-tracking/releases/download/v0.1.0/best.pt). Posizionalo in `runs/pose/hand-pose-pilot/weights/best.pt`. Con GitHub CLI, dalla radice del progetto:

```bash
mkdir -p runs/pose/hand-pose-pilot/weights
gh release download v0.1.0 --repo Cappetti99/hand-tracking \
  --pattern best.pt --dir runs/pose/hand-pose-pilot/weights
python cam.py
```

Il checkpoint basta per l'inferenza. Se il PC non dispone di CUDA, puoi installare le dipendenze in un ambiente Python 3.11 separato con `python -m pip install -r requirements.txt`. Lo script userà la CPU automaticamente, con prestazioni dipendenti dall'hardware.

## Addestramento facoltativo del checkpoint

Dalla radice del progetto, esegui il fine-tuning di YOLO26n Pose. Ultralytics scarica i pesi iniziali e il dataset Hand Keypoints al primo utilizzo.

```bash
yolo settings datasets_dir="$PWD/datasets"
yolo pose train model=yolo26n-pose.pt data=hand-keypoints.yaml \
  device=0 epochs=10 fraction=0.1 imgsz=320 batch=8 \
  project="$PWD/runs/pose" name=hand-pose-pilot
```

Lo script carica `runs/pose/hand-pose-pilot/weights/best.pt`. Il dataset, i checkpoint, i risultati di training e le foto sono esclusi da Git.

## Avvio

```bash
python cam.py
```

Inquadra una mano aperta, chiudila lentamente a pugno e tienila ferma per qualche frame. Premi **q** con la finestra attiva per uscire.

## Come funziona

- **YOLO Pose** stima una bounding box e 21 punti per mano.
- **ByteTrack** associa le box fra frame. Le soglie sono in [bytetrack-hands.yaml](bytetrack-hands.yaml).
- **Riconoscimento del pugno** usa la geometria di indice, medio, anulare e mignolo. Il trigger richiede almeno tre dita piegate per tre frame. Tre frame con al massimo un dito piegato riattivano l'effetto.

Il checkpoint pilota ha raggiunto il **10,9% di mAP50–95 sui keypoint** e il **61,4% sulle bounding box** su 7.847 immagini di validazione. Occlusioni, prospettive insolite e frame corrotti possono far perdere i punti o l'ID. Se l'immagine appare spezzata anche prima dell'overlay, prova a collegare la webcam direttamente a una porta USB del PC.

## Riferimenti

- [Hand Keypoints](https://docs.ultralytics.com/datasets/pose/hand-keypoints/)
- [Tracking con Ultralytics](https://docs.ultralytics.com/modes/track/)
