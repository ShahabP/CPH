# Data directory

No speech corpus or proprietary pretrained checkpoint is included.

- Obtain TIMIT directly from the Linguistic Data Consortium under its licence.
- Run `scripts/build_timit_manifest.py` and archive the resulting CSV.
- Run `scripts/generate_room_grid.py` to create simulated RIR files and `rooms.csv` metadata.
- Generated RIR `.npy` files and corpus data are ignored by `.gitignore` and should not be committed unless redistribution rights are clear.

The example manifest contains only its header. The manuscript does not identify the exact 100 TIMIT utterance IDs, so a new manifest must not be described as the original evaluation sample unless checked.
