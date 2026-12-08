# Utility scripts

* `check_source.py`: standard-library static source/config/link/payload checks; imports no model or torch.
* `check_runtime.py`: explicitly executed target-machine numerical network, loss, tree, labels, metric and tiling checks. **Not executed during preparation.**
* `embed_prediction.py`: embeds an existing image and actual `color.png` into a standalone HTML viewer without neural inference. Requires Pillow.

Root `data_tools.py` performs non-destructive LabelMe/preprocessing operations. Root `prepare_data.py` prepares grouped manifests/splits/tiles and separately labeled procedural data. These target-machine data commands are not the default demo.
