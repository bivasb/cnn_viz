# CNN Feature Map Visualizer

See how convolutional layers transform an image into feature-map grids. Two small PyTorch examples explore a single block and a deeper two-block network.

## 👀 Example output

![Convolutional feature-map grid](stitched_features.jpg)

The scripts visualize sample-network activations; they do not demonstrate classification accuracy or a trained production model.

## 🚀 Run locally

```sh
git clone https://github.com/bivasb/cnn_viz.git
cd cnn_viz
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision pillow numpy matplotlib
python cnn-visualizer.py
python deeper-cnn-visualizer.py
```

On Windows, activate with `.venv\Scripts\activate`. Both examples read `input.jpg` from the working directory. Replace it with an image you are permitted to use.

## 🧩 Outputs

| Script | Output |
| --- | --- |
| `cnn-visualizer.py` | `stitched_features.jpg` |
| `deeper-cnn-visualizer.py` | `stitched_block1.jpg`, `stitched_block2.jpg` |

## License

Original code is provided under the [MIT license](LICENSE). Third-party components and media retain their own licenses and rights.
