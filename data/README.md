# Data

Raw recordings are intentionally **not** included in this repository.

## Public dataset

- File expected by the training script: `Final_Dataset_Hb_PPG.csv`
- Columns: `red, ir, gender, age, hb`
- Source: _[add the Mendeley dataset title, authors and DOI/link here]_
- One feature vector is extracted per subject (rows grouped by hb + gender + age).

## Volunteer recordings

A small number of recordings were collected with our own ESP32 + MAX30102
device. They are used only as a held-out external sanity check and are not
published, to protect participant privacy. To reproduce that check, place
your own recordings locally and register them in the `VOLUNTEERS` list in
`ml/train_evaluate.py` (filename, reference Hb, age, gender).
