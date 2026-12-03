# Hand Tracking con YOLO Pose

Demo Python che rileva le mani dalla webcam, collega i 21 keypoint di ogni mano seguendo palmo e dita e mantiene un ID tra i frame con ByteTrack. I gesti di una mano attivano animazioni, mentre un gesto con entrambe le mani mostra la foto di Planko.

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

Clona il repository, installa le dipendenze e scarica il [checkpoint YOLO26n Pose dalla release v0.1.0](https://github.com/Cappetti99/hand-tracking/releases/download/v0.1.0/best.pt). Posizionalo in `runs/pose/hand-pose-pilot/weights/best.pt`. Con GitHub CLI, dalla radice del progetto:

```bash
mkdir -p runs/pose/hand-pose-pilot/weights
gh release download v0.1.0 --repo Cappetti99/hand-tracking \
  --pattern best.pt --dir runs/pose/hand-pose-pilot/weights
python cam.py
```

Il checkpoint basta per l'inferenza. Se il PC non dispone di CUDA, puoi installare le dipendenze in un ambiente Python 3.11 separato con `python -m pip install -r requirements.txt`. Lo script userà la CPU automaticamente, con prestazioni dipendenti dall'hardware.

## Addestramento facoltativo del checkpoint

Dalla radice del progetto, esegui il fine-tuning di YOLO26m Pose. Ultralytics scarica i pesi iniziali e il dataset Hand Keypoints al primo utilizzo.

```bash
yolo settings datasets_dir="$PWD/datasets"
yolo pose train model=yolo26m-pose.pt data=hand-keypoints.yaml \
  device=0 epochs=10 fraction=0.1 imgsz=320 batch=8 \
  project="$PWD/runs/pose" name=hand-pose-medium
```

Lo script carica `runs/pose/hand-pose-medium/weights/best.pt` se presente, altrimenti usa il checkpoint YOLO26n Pose in `runs/pose/hand-pose-pilot/weights/best.pt`. Il dataset, i checkpoint, i risultati di training e gli scatti della webcam sono esclusi da Git.

## Avvio

```bash
python cam.py
```

Tieni ciascun gesto fermo per almeno tre frame. Premi **q** con la finestra attiva per uscire.

| Gesto | Effetto |
|---|---|
| Pugno | Stelline con «POF!» |
| Indice e medio distesi, anulare e mignolo piegati | Stelline con «VITTORIA!» |
| Solo indice disteso | Anello sulla punta con «PING!» |
| Indice e medio distesi su entrambe le mani, con le due coppie di punte vicine | La foto di Planko compare al centro dell'anteprima per 2,5 secondi |

Riapri la mano o passa a un altro gesto per poter ripetere l'effetto.
Per far ricomparire la foto, allontana le due mani per almeno tre frame e avvicinale di nuovo.

## Come funziona

- **YOLO Pose** stima una bounding box e 21 punti per mano.
- **ByteTrack** associa le box fra frame. YOLO accetta rilevamenti dal 5%. ByteTrack può assegnare un nuovo ID dal 10% e usare rilevamenti più deboli per recuperare una traccia esistente. Queste soglie aiutano con le mani ruotate, ma possono aumentare i falsi positivi. [Configurazione ByteTrack](bytetrack-hands.yaml)
- **Riconoscimento dei gesti** usa la geometria di indice, medio, anulare e mignolo. Ogni ID mantiene lo stato della propria mano per evitare effetti ripetuti mentre tieni la posa.

Risultati dei checkpoint pilota sulle stesse 7.847 immagini di validazione:

| Modello | mAP50–95 keypoint | mAP50–95 bounding box |
|---|---:|---:|
| YOLO26n Pose | 10,9% | 61,4% |
| YOLO26m Pose | 8,9% | 55,8% |

Occlusioni, prospettive insolite e frame corrotti possono far perdere i punti o l'ID. Se l'immagine appare spezzata anche prima dell'overlay, prova a collegare la webcam direttamente a una porta USB del PC.

## Riferimenti

- [Hand Keypoints](https://docs.ultralytics.com/datasets/pose/hand-keypoints/)
- [Tracking con Ultralytics](https://docs.ultralytics.com/modes/track/)
- Foto [Planko Looking Goofy](https://commons.wikimedia.org/wiki/File:Planko_Looking_Goofy.png) di Legendary102theofficial, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Il file sorgente in `assets/planko.png` è integro. La demo lo ridimensiona a schermo.
