# Real-image demonstration

Download the repository and open `demo.html`. The HTML embeds all five real Figure 9 sonar crops, so the viewer also works without a server or an internet connection. GitHub's file view shows source; download the HTML before opening it as a page.

Choose Aircraft, Ship, Car, Human body or Mine. The right panel initially says **No model prediction loaded**. This is a visual inspection tool; JavaScript does not implement the network and does not estimate metrics. No published mask is presented as a model prediction.

After training on your target machine:

```bash
python gpu.py predict --image assets/real_imagery/aircraft.png
```

Load `artifacts/gpu/prediction/color.png` into the viewer. It must match the input dimensions. Adjust the opacity and use **Export comparison** to save input and overlay side by side. For your own image, select it first, then its matching color result. The default legend is the six-class palette; update it or interpret your config's palette when using another task. Raw index masks such as `labels.png` must be colorized first.

To generate a standalone viewer containing one actual target-machine prediction:

```bash
python demo.py --checkpoint artifacts/gpu/best.pt --image assets/real_imagery/aircraft.png --device cuda:0 --output artifacts/aircraft_demo
```

This command **runs inference** and requires a trained checkpoint. It then embeds that image/result in `artifacts/aircraft_demo/demo.html`. Alternatively embed existing files without running a model:

```bash
python tools/embed_prediction.py --image /data/input.png --color artifacts/prediction/color.png --output artifacts/real_prediction_demo.html
```

Optional local HTTP viewing:

```bash
python demo.py --serve --port 8765
```

Open `http://127.0.0.1:8765/demo.html`; stop with Ctrl+C. The server binds loopback only. A viewer session does not send images or results to an external service. Input crops are publication-resolution examples; no pixel ground truth, original sensor arrays, pretrained weights or complete dataset are included. See [provenance](assets/real_imagery/README.md) for separate image rights.
