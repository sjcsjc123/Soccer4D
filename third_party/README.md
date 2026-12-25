# Third-party sources

The calibration wrapper imports a subset of [PnLCalib](https://github.com/mguti97/PnLCalib) by Marc Gutiérrez-Pérez. This checkout includes the HRNet definitions, their two configs, inference and geometry helpers and the [GPL-2.0-or-later license](PnLCalib/LICENSE). The original training and evaluation programs are separate.

The NumPy/SciPy [Fit-g implementation](../soccer_recon/reconstruction/ball3d_physics_wrapper.py) follows [ball3d](https://github.com/lukaszgrad/ball3d) by Grad, Czajkowski and Varashylau. The upstream [CC BY-NC-SA 4.0 license](ball3d/LICENSE) is retained for attribution. The standalone benchmark, its simulation models and its Python environment are omitted.

See [distribution boundaries](../docs/DATASETS.md#distribution-boundaries) before sharing code, trained models or media.
