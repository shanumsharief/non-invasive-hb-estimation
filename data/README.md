# Data

Raw personal recordings are intentionally **not** included in this
repository.

## Public dataset

Abuzairi, T. et al. *Hemoglobin Photoplethysmography Dataset.*
Mendeley Data, DOI: 10.17632/xdrwrh9zbk.2
https://data.mendeley.com/datasets/xdrwrh9zbk/2

Download All, then unzip `Raw dataset per subject.zip`. Place the 68
per-subject CSVs (250 samples, 25 Hz, red/IR + gender, age, reference Hb)
in `raw_public/` beside the training scripts, then:

```
python3 ml/extract_public_raw.py   # -> features16_public_raw.csv
python3 ml/train_waveform.py       # CV evaluation + final model
```

## Volunteer recordings

A small number of recordings were collected with our own ESP32 + MAX30102
device and used only as a held-out external sanity check. They are not
published, to protect participant privacy. To reproduce that check, place
your own recordings locally and register them in a local, uncommitted
`volunteers.json`.
